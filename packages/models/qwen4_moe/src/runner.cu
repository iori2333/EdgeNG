#include "edgeng/models/qwen4_moe/runner.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "edgeng/comm/pcie_dual.h"
#include "edgeng/common/cuda_utils.h"
#include "edgeng/common/host_utils.h"
#include "edgeng/spi/model_runner.h"

namespace edgeng::models::qwen4_moe {

namespace {

using namespace edgeng::kernels::sm86;

constexpr int32_t kMaxExchangeTokens = 8;
constexpr int32_t kMaxBatchSlots = 4;
constexpr int32_t kRawIndexerRing = 1024;

// Strongly-typed CUDA Graph key tags replacing legacy magic integer offsets.
enum class Qwen4GraphTag : uint16_t {
  MoeHalf = 1,
  GdnSegment = 2,
  BatchGdnSegment = 3,
  MtpSingleWhole = 4,
  MtpSinglePre = 5,
  MtpSingleTail = 6,
  BatchMtpWhole = 7,
  BatchMtpPre = 8,
  BatchMtpTail = 9,
  DecodeSingleWhole = 10,
  DecodeSingleTail = 11,
  DFlash2SingleDraft = 12,
  MtpSingleWholeK = 13,
  VerifySingleWhole = 14,
  VerifySingleTail = 15,
  DFlash2BatchDraft = 16,
  MtpBatchWholeK = 17,
  VerifyBatchWhole = 18,
  VerifyBatchTail = 19,
};

inline GraphKey make_graph_key(StepKind kind, Qwen4GraphTag tag,
                               int32_t batch_size, int32_t num_tokens,
                               int32_t sub_id = 0, uint32_t variant_id = 0) {
  return GraphKey{kind,       static_cast<uint16_t>(tag),
                  batch_size, num_tokens,
                  sub_id,     variant_id};
}

// ============================================================================
// Graph-Safe Dual-GPU LocalTopKPacket Exchange (Pinned-Mapped Release/Acquire)
// ============================================================================
struct alignas(64) PktSignal {
  uint32_t val;
  uint32_t pad[15];
};

struct alignas(64) PacketExchangeSlot {
  LocalTopKPacket pkts[2][kMaxExchangeTokens];
  PktSignal flags[2];
};

__device__ __forceinline__ uint32_t ld_cv_u32(const uint32_t *ptr) {
  uint32_t v;
  asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_rel_sys_u32(uint32_t *ptr, uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(ptr), "r"(val)
               : "memory");
}

__device__ __forceinline__ uint32_t ld_acq_sys_u32(const uint32_t *ptr) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
               : "=r"(v)
               : "l"(ptr)
               : "memory");
  return v;
}

__global__ void exchange_topk_packets_kernel(
    const LocalTopKPacket *__restrict__ local_pkts,
    LocalTopKPacket *__restrict__ out_pkt0,
    LocalTopKPacket *__restrict__ out_pkt1, PacketExchangeSlot *__restrict__ s0,
    PacketExchangeSlot *__restrict__ s1, uint32_t *__restrict__ d_seq,
    int32_t num_tokens, int32_t rank) {
  const uint32_t seq = (*d_seq) + 1u;
  PacketExchangeSlot *slot = ((seq & 1u) == 0u) ? s0 : s1;
  const int32_t peer = 1 - rank;
  const int32_t n_u32 = static_cast<int32_t>(
      (static_cast<size_t>(num_tokens) * sizeof(LocalTopKPacket)) / 4);

  const auto *src_u32 = reinterpret_cast<const uint32_t *>(local_pkts);
  auto *dst_my = reinterpret_cast<uint32_t *>(slot->pkts[rank]);
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < n_u32;
       i += static_cast<int32_t>(blockDim.x)) {
    dst_my[i] = src_u32[i];
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    __threadfence_system();
    st_rel_sys_u32(&slot->flags[rank].val, seq);
    while (ld_acq_sys_u32(&slot->flags[peer].val) < seq) {
#if __CUDA_ARCH__ >= 700
      __nanosleep(32);
#endif
    }
  }
  __syncthreads();

  auto *out0_u32 = reinterpret_cast<uint32_t *>(out_pkt0);
  auto *out1_u32 = reinterpret_cast<uint32_t *>(out_pkt1);
  const auto *src0_u32 = reinterpret_cast<const uint32_t *>(slot->pkts[0]);
  const auto *src1_u32 = reinterpret_cast<const uint32_t *>(slot->pkts[1]);
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < n_u32;
       i += static_cast<int32_t>(blockDim.x)) {
    out0_u32[i] = (rank == 0) ? src_u32[i] : ld_cv_u32(src0_u32 + i);
    out1_u32[i] = (rank == 1) ? src_u32[i] : ld_cv_u32(src1_u32 + i);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    *d_seq = seq;
  }
}

__global__ void fill_empty_packet_kernel(LocalTopKPacket *__restrict__ pkt,
                                         int32_t num_tokens) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= num_tokens)
    return;
  if (threadIdx.x == 0) {
    pkt[t].log_sum_exp = -1e30f;
    pkt[t].max_logit = -1e30f;
  }
  if (threadIdx.x < kTp2TopK) {
    pkt[t].topk_logits[threadIdx.x] = -1e30f;
    pkt[t].topk_ids[threadIdx.x] = -1;
  }
}

// Extracts exact draft probability q(draft_tok) from merged TP2 packets for
// mathematically unbiased stochastic rejection sampling (temperature > 0),
// matching tp2_merge_and_mtp_sample_kernel's sorted Top-64 + top_k/top_p
// filtering and reading optional device-side (temp, top_p, top_k) overrides for
// temperature-agnostic CUDA Graphs.
__global__ void extract_draft_prob_kernel(
    const LocalTopKPacket *__restrict__ pkt0,
    const LocalTopKPacket *__restrict__ pkt1,
    const int32_t *__restrict__ d_sampled_tok, float temperature,
    const float *__restrict__ d_temperature, const float *__restrict__ d_top_p,
    const int32_t *__restrict__ d_top_k, float *__restrict__ d_draft_prob_out) {
  if (threadIdx.x != 0)
    return;
  const float temp = (d_temperature != nullptr) ? *d_temperature : temperature;
  if (temp <= 0.0f) {
    *d_draft_prob_out = 1.0f;
    return;
  }
  const float top_p = (d_top_p != nullptr) ? *d_top_p : 1.0f;
  const int32_t top_k = (d_top_k != nullptr) ? *d_top_k : 0;
  const bool use_top_k = (top_k > 0);
  const bool use_top_p = (top_p > 0.0f && top_p < 1.0f - 1e-6f);

  const int32_t tok = *d_sampled_tok;
  const float inv_temp = 1.0f / fmaxf(temp, 1e-5f);
  const LocalTopKPacket &p0 = pkt0[0];
  const LocalTopKPacket &p1 = pkt1[0];

  int32_t ids[2 * kTp2TopK];
  float logits[2 * kTp2TopK];
  int32_t i0 = 0, i1 = 0, n_valid = 0;
  while (n_valid < 2 * kTp2TopK) {
    const bool v0 = (i0 < kTp2TopK && p0.topk_ids[i0] >= 0);
    const bool v1 = (i1 < kTp2TopK && p1.topk_ids[i1] >= 0);
    if (!v0 && !v1)
      break;
    bool take0 = false;
    if (v0 && v1) {
      const float l0 = p0.topk_logits[i0];
      const float l1 = p1.topk_logits[i1];
      take0 = (l0 > l1) || (l0 == l1 && p0.topk_ids[i0] <= p1.topk_ids[i1]);
    } else {
      take0 = v0;
    }
    if (take0) {
      ids[n_valid] = p0.topk_ids[i0];
      logits[n_valid] = p0.topk_logits[i0];
      ++i0;
    } else {
      ids[n_valid] = p1.topk_ids[i1];
      logits[n_valid] = p1.topk_logits[i1];
      ++i1;
    }
    ++n_valid;
  }
  if (n_valid == 0) {
    *d_draft_prob_out = 1.0f;
    return;
  }

  const float g_max = logits[0];
  float w[2 * kTp2TopK];
  float sum_w = 0.0f;
  for (int32_t i = 0; i < n_valid; ++i) {
    w[i] = __expf((logits[i] - g_max) * inv_temp);
    sum_w += w[i];
  }

  float denom_full = sum_w;
  if (fabsf(temp - 1.0f) < 1e-5f) {
    const float lse_max = fmaxf(p0.log_sum_exp, p1.log_sum_exp);
    const float global_lse = lse_max + logf(__expf(p0.log_sum_exp - lse_max) +
                                            __expf(p1.log_sum_exp - lse_max));
    denom_full = fmaxf(sum_w, __expf(global_lse - g_max));
  }

  int32_t n_keep = n_valid;
  float denom = denom_full;
  if (use_top_k || use_top_p) {
    if (use_top_k && top_k < n_keep)
      n_keep = top_k;
    float sum_k = 0.0f;
    for (int32_t i = 0; i < n_keep; ++i)
      sum_k += w[i];
    if (use_top_p) {
      const float base_sum = use_top_k ? sum_k : denom_full;
      const float p_thresh = top_p * base_sum;
      float cum_w = 0.0f;
      int32_t cut = 0;
      for (int32_t i = 0; i < n_keep; ++i) {
        cum_w += w[i];
        cut = i + 1;
        if (cum_w >= p_thresh)
          break;
      }
      n_keep = max(1, cut);
      sum_k = cum_w;
    }
    denom = sum_k;
  }

  float tok_w = 0.0f;
  for (int32_t i = 0; i < n_keep; ++i) {
    if (ids[i] == tok) {
      tok_w = w[i];
      break;
    }
  }
  *d_draft_prob_out = (denom > 1e-30f) ? (tok_w / denom) : 1.0f;
}

__global__ void
copy_strided_qkv_rows_kernel(const __nv_bfloat16 *__restrict__ src,
                             __nv_bfloat16 *__restrict__ dst, int32_t T,
                             int32_t src_stride, int32_t width) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t vec_w = width >> 3;
  const auto *s_row = reinterpret_cast<const uint4 *>(
      src + static_cast<size_t>(tok) * src_stride);
  auto *d_row =
      reinterpret_cast<uint4 *>(dst + static_cast<size_t>(tok) * width);
  for (int32_t i = tid; i < vec_w; i += static_cast<int32_t>(blockDim.x)) {
    d_row[i] = s_row[i];
  }
}

// Populates `verify_embed_dev [B * W, H]` directly on GPU from pinned Host UVA
// `embed_tokens [V, H]` using `[d_anchor_tokens[b], d_draft_tokens[b*K..]]`.
__global__ void dflash2_fill_verify_embeds_kernel(
    const uint16_t *__restrict__ d_embed_uva,
    const int32_t *__restrict__ d_anchor_tokens,
    const int32_t *__restrict__ d_draft_tokens, int32_t W, int32_t H,
    __nv_bfloat16 *__restrict__ verify_embed_dev) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t b = row / W;
  const int32_t j = row - b * W;
  const int32_t K = W - 1;
  const int32_t tok =
      (j == 0) ? d_anchor_tokens[b] : d_draft_tokens[b * K + (j - 1)];
  const int32_t vec_h = H >> 3;
  const auto *src = reinterpret_cast<const uint4 *>(
      d_embed_uva + static_cast<size_t>(tok) * H);
  auto *dst = reinterpret_cast<uint4 *>(verify_embed_dev +
                                        static_cast<size_t>(row) * H);
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < vec_h;
       i += static_cast<int32_t>(blockDim.x)) {
    dst[i] = src[i];
  }
}

struct DualRankPacketExchange final : public IDFlash2PacketExchanger {
  PinnedHostBuffer<PacketExchangeSlot> h_slots;
  std::array<PacketExchangeSlot *, 2> dev_slots = {nullptr, nullptr};
  mutable std::array<DeviceBuffer<uint32_t>, 2> d_seq;
  std::array<int, 2> dev_ids = {-1, -1};
  int world_size = 1;

  void release() {
    for (auto &seq : d_seq) {
      seq.reset();
    }
    h_slots.reset();
  }

  Status init(const std::vector<int> &devices) {
    world_size = static_cast<int>(devices.size());
    if (world_size <= 1)
      return Status::ok();
    dev_ids[0] = devices[0];
    dev_ids[1] = devices[1];
    EDGENG_TRY(
        h_slots.allocate(2, cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(h_slots.data(), 0, h_slots.bytes());
    for (int r = 0; r < 2; ++r) {
      EDGENG_TRY(h_slots.device_ptr(dev_ids[r], dev_slots[r]));
      EDGENG_TRY(d_seq[r].allocate_zeroed(dev_ids[r], 1));
    }
    return Status::ok();
  }

  Status exchange_local_only(const LocalTopKPacket *local_pkts,
                             LocalTopKPacket *out_pkt0,
                             LocalTopKPacket *out_pkt1, int32_t num_tokens,
                             cudaStream_t stream) const {
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(out_pkt0, local_pkts,
                                      static_cast<size_t>(num_tokens) *
                                          sizeof(LocalTopKPacket),
                                      cudaMemcpyDeviceToDevice, stream));
    fill_empty_packet_kernel<<<num_tokens, 32, 0, stream>>>(out_pkt1,
                                                            num_tokens);
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }

  Status exchange(const LocalTopKPacket *local_pkts, LocalTopKPacket *out_pkt0,
                  LocalTopKPacket *out_pkt1, int32_t num_tokens, int32_t rank,
                  cudaStream_t stream) const override {
    if (world_size == 1) {
      return exchange_local_only(local_pkts, out_pkt0, out_pkt1, num_tokens,
                                 stream);
    }
    exchange_topk_packets_kernel<<<1, 256, 0, stream>>>(
        local_pkts, out_pkt0, out_pkt1, &dev_slots[rank][0],
        &dev_slots[rank][1], d_seq[rank].data(), num_tokens, rank);
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }
};

// ============================================================================
// Per-GPU Static Runtime State (Weights, Caches, Workspaces, Graphs)
// ============================================================================
struct GdnVerifyCommitBuf {
  __nv_bfloat16 *qkv_raw = nullptr; // [max_W, D_qkv_l]
  float *q_f32 = nullptr;           // [max_W, H_k_l, 128]
  float *k_f32 = nullptr;           // [max_W, H_k_l, 128]
  float *v_f32 = nullptr;           // [max_W, H_v_l, 128]
  float *alpha_f32 = nullptr;       // [max_W, H_v_l]
  float *beta_f32 = nullptr;        // [max_W, H_v_l]
};

struct FullAttnCacheSlot {
  PagedInt8KvCache kv;
  int8_t *k_comp_i8 = nullptr;   // [max_comp_blocks, 128]
  float *k_comp_scale = nullptr; // [max_comp_blocks]
  float *k_raw_ring = nullptr;   // [kRawIndexerRing, 128]
  int32_t *k_pos_ring = nullptr; // [kRawIndexerRing, 3]
};

struct RankSeqSlot {
  std::vector<float *> gdn_states;                // 30 x [H_v_l, 128, 128] FP32
  std::vector<__nv_bfloat16 *> gdn_convs;         // 30 x [D_qkv_l, 3] BF16
  __nv_bfloat16 *ple_conv_state = nullptr;        // [8192, 9] BF16
  __nv_bfloat16 *last_hc = nullptr;               // [1, 8192] BF16
  __nv_bfloat16 *mtp_hc_save = nullptr;           // [1, 8192] BF16
  std::vector<FullAttnCacheSlot> attn_kv;         // shared KV + per-slot rings
  FullAttnCacheSlot mtp_kv;                       // shared KV + per-slot ring
  std::vector<GdnVerifyCommitBuf> gdn_verify_buf; // 30 layers x max_W
  int32_t *d_page_table = nullptr;                // [max_logical_pages]
};

struct RankRuntime {
  int rank = 0;
  int device_id = 0;
  int32_t active_slot_id = 0;

  // Read-only per-rank sharding descriptor & component comm subgroups
  // compiled once during init() for zero hot-path overhead.
  Qwen4RankShardDesc shard;
  const CommGroup *gdn_comm = nullptr;
  const CommGroup *attn_comm = nullptr;
  const CommGroup *moe_comm = nullptr;
  const CommGroup *lm_comm = nullptr;
  const CommGroup *dflash_comm = nullptr;

  // RAII resource declaration order guarantees reverse teardown:
  //   graph_pool -> dflash2 -> stream -> pinned host buffers -> device arenas.
  StaticArena weight_arena;
  StaticArena scratch_arena;
  StaticArena kv_arena;
  Qwen4RankWeights weights;

  // Multi-slot persistent sequence states (1..kMaxBatchSlots).
  std::vector<RankSeqSlot> slots;

  // Active slot alias views (bound via bind_slot(slot_id) for single-slot ops).
  std::vector<float *> gdn_states;
  std::vector<__nv_bfloat16 *> gdn_convs;
  __nv_bfloat16 *ple_conv_state = nullptr;
  std::vector<FullAttnCacheSlot> attn_kv;
  FullAttnCacheSlot mtp_kv;
  std::vector<GdnVerifyCommitBuf> gdn_verify_buf;
  int32_t *page_table = nullptr; // alias to active slot's d_page_table

  // Main activations & hidden states (static addresses for Graph safety).
  __nv_bfloat16 *embed_dev = nullptr;   // [max_chunk, 2048]
  __nv_bfloat16 *ple_emb_dev = nullptr; // [max_chunk, 2048]
  __nv_bfloat16 *x_hc = nullptr;        // [max_chunk, 8192]
  __nv_bfloat16 *hc_verify = nullptr;   // [kMaxExchangeTokens, 8192]
  __nv_bfloat16 *last_hc = nullptr;     // alias to active slot's last_hc
  __nv_bfloat16 *mtp_hc = nullptr;      // [max_chunk, 8192]
  __nv_bfloat16 *batch_hc_in = nullptr; // [kMaxExchangeTokens, 8192]

  void bind_slot(int32_t slot_id) {
    active_slot_id = slot_id;
    auto &sl = slots[static_cast<size_t>(slot_id)];
    gdn_states = sl.gdn_states;
    gdn_convs = sl.gdn_convs;
    ple_conv_state = sl.ple_conv_state;
    last_hc = sl.last_hc;
    attn_kv = sl.attn_kv;
    mtp_kv = sl.mtp_kv;
    gdn_verify_buf = sl.gdn_verify_buf;
    page_table = sl.d_page_table;
  }
  __nv_bfloat16 *sub_in_bf16 = nullptr;     // [max_chunk, 2048]
  int8_t *sub_in_i8 = nullptr;              // [max_chunk, 2048]
  float *sub_in_sc = nullptr;               // [max_chunk]
  __nv_bfloat16 *sub_out_local = nullptr;   // [max_chunk, 2048]
  __nv_bfloat16 *sub_out_reduced = nullptr; // [max_chunk, 2048]
  __nv_bfloat16 *shared_out = nullptr;      // [max_chunk, 2048]
  float *shared_gate_logit = nullptr;       // [max_chunk]
  float *alpha_inj = nullptr;               // [max_chunk, 4]
  __nv_bfloat16 *proj_buf = nullptr;        // [max_chunk, qkvzab_dim]
  __nv_bfloat16 *attn_out_bf16 = nullptr;   // [max_chunk, 2048]
  int8_t *attn_out_i8 = nullptr;            // [max_chunk, 2048]
  float *attn_out_sc = nullptr;             // [max_chunk]
  int8_t *q_i8 = nullptr;                   // [max_chunk, H_q_l, 256]
  float *q_sc = nullptr;                    // [max_chunk, H_q_l]
  __nv_bfloat16 *idx_qk_scratch = nullptr;  // [max_chunk, 640]
  int8_t *q_idx_i8 = nullptr;               // [max_chunk, 4, 128]
  float *q_idx_sc = nullptr;                // [max_chunk, 4]

  // Position, slot mapping, and per-slot KV length arrays on device.
  int32_t *d_pos_ids = nullptr;      // [3, max_chunk]
  int32_t *d_slot_mapping = nullptr; // [max_chunk]
  int32_t *d_kv_lens = nullptr;      // [kMaxBatchSlots]

  // LMHead, TopK, and MTP sampling buffers.
  __nv_bfloat16 *lm_logits = nullptr;      // [max_W, vocab_local]
  LocalTopKWorkspace *topk_ws = nullptr;   // [max_W]
  LocalTopKPacket *local_pkts = nullptr;   // [max_W]
  LocalTopKPacket *pkt_rank0 = nullptr;    // [max_W]
  LocalTopKPacket *pkt_rank1 = nullptr;    // [max_W]
  int32_t *d_draft_tokens = nullptr;       // [max_W]
  float *d_draft_probs = nullptr;          // [max_W]
  float *d_rand_u = nullptr;               // [max_W]
  float *d_rand_u_res = nullptr;           // [max_W] independent residual draws
  float *d_temperatures = nullptr;         // [kMaxBatchSlots]
  float *d_top_p = nullptr;                // [kMaxBatchSlots]
  int32_t *d_top_k = nullptr;              // [kMaxBatchSlots]
  int32_t *d_accepted_tokens = nullptr;    // [max_W]
  int32_t *d_num_accept = nullptr;         // [1]
  uint32_t *d_stop_flag = nullptr;         // [1]
  int32_t *d_total_local_assign = nullptr; // [1]

  // Kernel workspaces.
  Int8LinearWorkspace lin_ws;
  Qwen4GatedResidualWorkspace hc_ws;
  Qwen4PleWorkspace ple_ws;
  Qwen4SharedMlpWorkspace shared_ws;
  Qwen4MtpFuseWorkspace mtp_fuse_ws;
  Qwen4MtpMoeWorkspace mtp_moe_ws;
  GdnWorkspace gdn_ws;
  SparseAttnWorkspace attn_ws;
  RouterPermuteWorkspace router_ws;
  MoeWorkspace moe_ws;

  // Pinned host staging buffers for low-latency H2D/D2H transfers.
  PinnedHostBuffer<uint16_t> h_embed_pin;     // [max_chunk, 2048]
  PinnedHostBuffer<uint16_t> h_ple_pin;       // [max_chunk, 2048]
  PinnedHostBuffer<int32_t> h_pos_pin;        // [3, max_chunk]
  PinnedHostBuffer<int32_t> h_slot_pin;       // [max_chunk]
  PinnedHostBuffer<int32_t> h_mtp_pos_pin;    // [3, max_chunk]
  PinnedHostBuffer<int32_t> h_mtp_slot_pin;   // [max_chunk]
  PinnedHostBuffer<int32_t> h_sample_out_pin; // [max_W + 2]
  PinnedHostBuffer<int32_t> h_draft_tok_pin;  // [max_W]
  PinnedHostBuffer<float> h_rand_u_pin;       // [max_W]
  PinnedHostBuffer<float> h_rand_u_res_pin;   // [max_W]
  PinnedHostBuffer<float> h_temps_pin;        // [kMaxBatchSlots]
  PinnedHostBuffer<float> h_top_p_pin;        // [kMaxBatchSlots]
  PinnedHostBuffer<int32_t> h_top_k_pin;      // [kMaxBatchSlots]
  PinnedHostBuffer<int32_t> h_kv_lens_pin;    // [kMaxBatchSlots]
  PinnedHostBuffer<int32_t> h_page_table_pin; // [num_slots * max_logical_pages]
  int32_t max_logical_pages = 0;

  // Per-rank hardware events for async layer-wise Tier-2 Host restore.
  LayerRestoreEvents async_restore_evts;

  // Device-accessible UVA pointer to pinned Host embed_tokens [vocab, 2048].
  const uint16_t *d_embed_uva = nullptr;

  // Cached static kernel configs.
  GdnConfig gdn_cfg;
  SparseAttnConfig attn_cfg;

  CudaStream stream;
  // Optional external DFlash2 parallel draft runtime.
  DFlash2RankRuntime dflash2;
  CudaGraphPool graph_pool;
};

// Allocates ONE shared physical KV + compressed-key layer buffer in `arena`.
Status alloc_shared_attn_kv_layer(StaticArena &arena, int32_t total_phys_pages,
                                  int32_t h_kv_l, int32_t head_dim,
                                  FullAttnCacheSlot &out) {
  const size_t kv_elems =
      static_cast<size_t>(total_phys_pages) * h_kv_l * kKvPageSize * head_dim;
  const size_t sc_elems =
      static_cast<size_t>(total_phys_pages) * h_kv_l * kKvPageSize;
  const size_t total_comp_blocks = static_cast<size_t>(total_phys_pages) * 4;
  out.kv.num_pages = total_phys_pages;
  out.kv.k_cache = arena.alloc<int8_t>(kv_elems);
  out.kv.k_scales = arena.alloc<float>(sc_elems);
  out.kv.v_cache = arena.alloc<int8_t>(kv_elems);
  out.kv.v_scales = arena.alloc<float>(sc_elems);
  out.k_comp_i8 = arena.alloc<int8_t>(total_comp_blocks * 128);
  out.k_comp_scale = arena.alloc<float>(total_comp_blocks);
  if (!out.kv.k_cache || !out.kv.k_scales || !out.kv.v_cache ||
      !out.kv.v_scales || !out.k_comp_i8 || !out.k_comp_scale) {
    return Status::oom("KV arena OOM allocating unified FullAttn KV");
  }
  return Status::ok();
}

Status alloc_slot_indexer_rings(StaticArena &arena, FullAttnCacheSlot &slot) {
  slot.k_raw_ring =
      arena.alloc<float>(static_cast<size_t>(kRawIndexerRing) * 128);
  slot.k_pos_ring =
      arena.alloc<int32_t>(static_cast<size_t>(kRawIndexerRing) * 3);
  if (!slot.k_raw_ring || !slot.k_pos_ring) {
    return Status::oom("KV arena OOM allocating indexer ring");
  }
  return Status::ok();
}

} // namespace

// ============================================================================
// Engine Implementation Details
// ============================================================================
struct Qwen4DualGpuEngine::Impl {
  SafetensorsArchive archive;
  SafetensorsArchive dflash_archive;
  PinnedHostBuffer<uint16_t> h_embed_uva; // Pinned UVA embed_tokens (~970 MiB)
  DFlash2HostCodebooks dflash_codebooks;
  Qwen4HostTables host_tables;
  Qwen4VisionEncoder vision_encoder;
  DualRankPacketExchange pkt_exchange;
  WorkerGroup workers;
  std::vector<std::unique_ptr<RankRuntime>> ranks;
  Qwen4PrefixCache prefix_cache;

  DFlash2PacketExchanger make_dflash2_exchanger(const RankRuntime &rt) {
    DFlash2PacketExchanger ex;
    if (rt.shard.lm_out_op == TransitionOp::TpTopKPacket) {
      ex.exchanger = &pkt_exchange;
      ex.lm_rank = rt.shard.lm_tp_rank;
    }
    return ex;
  }

  ~Impl() { prefix_cache.synchronize_async_transfers(); }

  // Random uniform float in (0, 1) using SplitMix64.
  static float next_uniform(uint64_t &state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<float>((z >> 40) + 1ULL) * (1.0f / 16777217.0f);
  }

  // Phase 1: Fixed compute/activation workspaces (independent of max_seq_len).
  Status init_rank_fixed_scratch(RankRuntime &rt, const Qwen4Config &cfg,
                                 const Qwen4EngineConfig &ecfg) {
    CudaDeviceGuard guard(rt.device_id);
    const int32_t H = cfg.hidden_size;
    const int32_t hc_dim = cfg.hc_hidden_size();
    const int32_t max_T = ecfg.max_chunk_tokens;
    const int32_t max_W = kMaxExchangeTokens;
    const int32_t max_assign = max_T * cfg.num_experts_per_tok;

    const int32_t hk_l = rt.shard.gdn_k_head_count;
    const int32_t hv_l = rt.shard.gdn_v_head_count;
    const int32_t dk_l = hk_l * cfg.linear_key_head_dim;
    const int32_t dv_l = hv_l * cfg.linear_value_head_dim;
    const int32_t dqkv_l = 2 * dk_l + dv_l;
    const int32_t qkvzab_dim = dqkv_l + dv_l + 2 * hv_l;

    const int32_t hq_l = rt.shard.attn_q_head_count;
    const int32_t hkv_l = rt.shard.attn_kv_head_count;
    const int32_t qgkv_dim = (2 * hq_l + 2 * hkv_l) * cfg.head_dim;
    const int32_t proj_dim = std::max(qkvzab_dim, qgkv_dim);

    // Fixed compute scratch (~205 MiB base + optional ~40 MiB DFlash2) with
    // headroom for replicated LMHead/Attn workspaces when configured.
    const size_t lm_extra =
        (rt.shard.lm_tp_size == 1 && rt.shard.world_size > 1)
            ? (64ULL * 1024 * 1024)
            : 0ULL;
    const size_t kFixedScratchBytes =
        (ecfg.draft_model_dir.empty() ? (384ULL * 1024 * 1024)
                                      : (432ULL * 1024 * 1024)) +
        lm_extra;
    auto &a = rt.scratch_arena;
    auto st = a.init(rt.device_id, kFixedScratchBytes);
    if (!st.is_ok())
      return st;

    // 5. Activations & HC buffers.
    rt.embed_dev = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
    rt.ple_emb_dev = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
    rt.x_hc = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * hc_dim);
    rt.hc_verify = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_W) * hc_dim);
    rt.mtp_hc = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * hc_dim);
    rt.batch_hc_in =
        a.alloc<__nv_bfloat16>(static_cast<size_t>(max_W) * hc_dim);
    rt.sub_in_bf16 = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
    rt.sub_in_i8 = a.alloc<int8_t>(static_cast<size_t>(max_T) * H);
    rt.sub_in_sc = a.alloc<float>(static_cast<size_t>(max_T));
    rt.sub_out_local = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
    rt.sub_out_reduced = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
    rt.shared_out = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
    rt.shared_gate_logit = a.alloc<float>(static_cast<size_t>(max_T));
    rt.alpha_inj = a.alloc<float>(static_cast<size_t>(max_T) * 4);
    rt.proj_buf = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * proj_dim);
    rt.attn_out_bf16 = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
    rt.attn_out_i8 = a.alloc<int8_t>(static_cast<size_t>(max_T) * H);
    rt.attn_out_sc = a.alloc<float>(static_cast<size_t>(max_T));
    rt.q_i8 = a.alloc<int8_t>(static_cast<size_t>(max_T) * hq_l * cfg.head_dim);
    rt.q_sc = a.alloc<float>(static_cast<size_t>(max_T) * hq_l);
    rt.idx_qk_scratch = a.alloc<__nv_bfloat16>(
        static_cast<size_t>(max_T) *
        (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim);
    rt.q_idx_i8 = a.alloc<int8_t>(static_cast<size_t>(max_T) *
                                  cfg.indexer_n_heads * cfg.indexer_head_dim);
    rt.q_idx_sc =
        a.alloc<float>(static_cast<size_t>(max_T) * cfg.indexer_n_heads);

    rt.d_pos_ids = a.alloc<int32_t>(static_cast<size_t>(max_T) * 3);
    rt.d_slot_mapping = a.alloc<int32_t>(static_cast<size_t>(max_T));
    rt.d_kv_lens = a.alloc<int32_t>(kMaxBatchSlots);

    // 6. LMHead & Sampling buffers.
    rt.lm_logits = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_W) *
                                          rt.weights.vocab_local);
    rt.topk_ws = a.alloc<LocalTopKWorkspace>(static_cast<size_t>(max_W));
    rt.local_pkts = a.alloc<LocalTopKPacket>(static_cast<size_t>(max_W));
    rt.pkt_rank0 = a.alloc<LocalTopKPacket>(static_cast<size_t>(max_W));
    rt.pkt_rank1 = a.alloc<LocalTopKPacket>(static_cast<size_t>(max_W));
    rt.d_draft_tokens = a.alloc<int32_t>(static_cast<size_t>(max_W));
    rt.d_draft_probs = a.alloc<float>(static_cast<size_t>(max_W));
    rt.d_rand_u = a.alloc<float>(static_cast<size_t>(max_W));
    rt.d_rand_u_res = a.alloc<float>(static_cast<size_t>(max_W));
    rt.d_temperatures = a.alloc<float>(kMaxBatchSlots);
    rt.d_top_p = a.alloc<float>(kMaxBatchSlots);
    rt.d_top_k = a.alloc<int32_t>(kMaxBatchSlots);
    rt.d_accepted_tokens = a.alloc<int32_t>(static_cast<size_t>(max_W));
    rt.d_num_accept = a.alloc<int32_t>(kMaxBatchSlots);
    rt.d_stop_flag = a.alloc<uint32_t>(kMaxBatchSlots);
    rt.d_total_local_assign = a.alloc<int32_t>(1);

    // 7. Kernel Workspaces.
    rt.lin_ws.splitk_acc_elems =
        static_cast<size_t>(max_W) * rt.weights.vocab_local * 8;
    rt.lin_ws.splitk_acc = a.alloc<float>(rt.lin_ws.splitk_acc_elems);

    rt.hc_ws.x_norm_bf16 =
        a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * hc_dim);
    rt.hc_ws.x_norm_int8 = a.alloc<int8_t>(static_cast<size_t>(max_T) * hc_dim);
    rt.hc_ws.x_norm_scales = a.alloc<float>(static_cast<size_t>(max_T));
    rt.hc_ws.down_bf16 =
        a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * cfg.hc_lowrank);
    rt.hc_ws.down_int8 =
        a.alloc<int8_t>(static_cast<size_t>(max_T) * cfg.hc_lowrank);
    rt.hc_ws.down_scales = a.alloc<float>(static_cast<size_t>(max_T));
    rt.hc_ws.up_bf16 =
        a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * hc_dim);

    rt.ple_ws.emb_int8 = a.alloc<int8_t>(static_cast<size_t>(max_T) * H);
    rt.ple_ws.emb_scales = a.alloc<float>(static_cast<size_t>(max_T));
    rt.ple_ws.k_bf16 =
        a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * hc_dim);
    rt.ple_ws.v_bf16 = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
    rt.ple_ws.gv_bf16 =
        a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * hc_dim);
    rt.ple_ws.gv_normed =
        a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * hc_dim);

    rt.shared_ws.gate_up_bf16 = a.alloc<__nv_bfloat16>(
        static_cast<size_t>(max_T) * 2 * cfg.shared_expert_intermediate_size);
    rt.shared_ws.act_int8 = a.alloc<int8_t>(
        static_cast<size_t>(max_T) * cfg.shared_expert_intermediate_size);
    rt.shared_ws.act_scales = a.alloc<float>(static_cast<size_t>(max_T));

    rt.mtp_fuse_ws.emb_int8 = a.alloc<int8_t>(static_cast<size_t>(max_T) * H);
    rt.mtp_fuse_ws.emb_scales = a.alloc<float>(static_cast<size_t>(max_T));
    rt.mtp_fuse_ws.e_proj =
        a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
    rt.mtp_fuse_ws.h_int8 =
        a.alloc<int8_t>(static_cast<size_t>(max_T) * hc_dim);
    rt.mtp_fuse_ws.h_scales = a.alloc<float>(static_cast<size_t>(max_T) * 4);

    rt.mtp_moe_ws.inter_f32 = a.alloc<float>(static_cast<size_t>(max_assign) *
                                             cfg.moe_intermediate_size);
    rt.mtp_moe_ws.inter_i8 = a.alloc<int8_t>(static_cast<size_t>(max_assign) *
                                             cfg.moe_intermediate_size);
    rt.mtp_moe_ws.inter_scales =
        a.alloc<float>(static_cast<size_t>(max_assign));
    rt.mtp_moe_ws.pair_to_expert =
        a.alloc<int32_t>(static_cast<size_t>(max_assign));
    rt.mtp_moe_ws.out_f32 = a.alloc<float>(static_cast<size_t>(max_T) * H);

    // GDN Chunk-32 Prefill & Recurrence workspace.
    const int32_t max_chunks32 = (max_T + 31) / 32;
    rt.gdn_ws.q_f32 = a.alloc<float>(static_cast<size_t>(max_T) * dk_l);
    rt.gdn_ws.k_f32 = a.alloc<float>(static_cast<size_t>(max_T) * dk_l);
    rt.gdn_ws.v_f32 = a.alloc<float>(static_cast<size_t>(max_T) * dv_l);
    rt.gdn_ws.alpha_f32 = a.alloc<float>(static_cast<size_t>(max_T) * hv_l);
    rt.gdn_ws.beta_f32 = a.alloc<float>(static_cast<size_t>(max_T) * hv_l);
    rt.gdn_ws.o_f32 = a.alloc<float>(static_cast<size_t>(max_T) * dv_l);
    rt.gdn_ws.chunk_w_bf16 =
        a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * dv_l);
    rt.gdn_ws.chunk_u_bf16 =
        a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * dv_l);
    rt.gdn_ws.chunk_l_bf16 = a.alloc<__nv_bfloat16>(
        static_cast<size_t>(max_chunks32) * hv_l * 32 * 32);
    rt.gdn_ws.chunk_g_f32 = a.alloc<float>(static_cast<size_t>(max_T) * hv_l);

    // SparseAttn Split-KV fixed buffers (idx_scores & page_table allocated in
    // Phase 2 once effective_max_seq_len is finalized).
    rt.attn_ws.max_splits = 64;
    rt.attn_ws.max_comp_blocks = 0;
    rt.attn_ws.split_o = a.alloc<float>(static_cast<size_t>(max_W) * hq_l *
                                        rt.attn_ws.max_splits * cfg.head_dim);
    rt.attn_ws.split_m = a.alloc<float>(static_cast<size_t>(max_W) * hq_l *
                                        rt.attn_ws.max_splits);
    rt.attn_ws.split_l = a.alloc<float>(static_cast<size_t>(max_W) * hq_l *
                                        rt.attn_ws.max_splits);
    rt.attn_ws.combine_bf16 =
        a.alloc<__nv_bfloat16>(static_cast<size_t>(max_W) * H);
    rt.attn_ws.combine_sync = a.alloc<uint32_t>(static_cast<size_t>(max_W) * 2);
    rt.attn_ws.selected_blocks =
        a.alloc<int32_t>(static_cast<size_t>(max_W) * (cfg.indexer_budget / 4));
    rt.attn_ws.idx_scratch =
        a.alloc<uint32_t>(static_cast<size_t>(max_W) * 272);
    EDGENG_CUDA_CHECK(cudaMemsetAsync(
        rt.attn_ws.combine_sync, 0,
        static_cast<size_t>(max_W) * 2 * sizeof(uint32_t), rt.stream.get()));
    EDGENG_CUDA_CHECK(cudaMemsetAsync(
        rt.attn_ws.idx_scratch, 0,
        static_cast<size_t>(max_W) * 272 * sizeof(uint32_t), rt.stream.get()));

    // Router + NVFP4 MoE workspace (sized from RankShardDesc.expert_count).
    const int32_t e_local = rt.shard.expert_count;
    rt.router_ws.router_logits = a.alloc<float>(16ULL * cfg.num_experts);
    rt.router_ws.top8_ids = a.alloc<int32_t>(static_cast<size_t>(max_T) * 8);
    rt.router_ws.top8_weights = a.alloc<float>(static_cast<size_t>(max_T) * 8);
    rt.router_ws.expert_counts = a.alloc<int32_t>(static_cast<size_t>(e_local));
    rt.router_ws.expert_cursors =
        a.alloc<int32_t>(static_cast<size_t>(e_local));

    rt.moe_ws.expert_offsets =
        a.alloc<int32_t>(static_cast<size_t>(e_local + 1));
    rt.moe_ws.permuted_tok_ids =
        a.alloc<int32_t>(static_cast<size_t>(max_assign));
    rt.moe_ws.permuted_weights =
        a.alloc<float>(static_cast<size_t>(max_assign));
    rt.moe_ws.schedule = a.alloc<MoeScheduleMeta>(1);
    rt.moe_ws.x_int8 = a.alloc<int8_t>(static_cast<size_t>(max_T) * H);
    rt.moe_ws.x_scales = a.alloc<float>(static_cast<size_t>(max_T));
    rt.moe_ws.gate_up_f32_acc = a.alloc<float>(static_cast<size_t>(max_assign) *
                                               2 * cfg.moe_intermediate_size);
    rt.moe_ws.inter_bf16 = a.alloc<__nv_bfloat16>(
        static_cast<size_t>(max_assign) * cfg.moe_intermediate_size);
    rt.moe_ws.inter_int8 = a.alloc<int8_t>(static_cast<size_t>(max_assign) *
                                           cfg.moe_intermediate_size);
    rt.moe_ws.inter_scales = a.alloc<float>(static_cast<size_t>(max_assign));
    rt.moe_ws.out_f32_acc = a.alloc<float>(static_cast<size_t>(max_T) * H);

    // Verify all scratch pointers succeeded.
    if (!rt.moe_ws.out_f32_acc || !rt.lin_ws.splitk_acc ||
        !rt.attn_ws.idx_scratch) {
      return Status::error(-1, "Scratch arena OOM during Qwen4 runtime init");
    }

    // 8. Pinned host buffers for fast async transfers.
    EDGENG_TRY(rt.h_embed_pin.allocate(static_cast<size_t>(max_T) * H));
    EDGENG_TRY(rt.h_ple_pin.allocate(static_cast<size_t>(max_T) * H));
    EDGENG_TRY(rt.h_pos_pin.allocate(static_cast<size_t>(max_T) * 3));
    EDGENG_TRY(rt.h_slot_pin.allocate(static_cast<size_t>(max_T)));
    EDGENG_TRY(rt.h_mtp_pos_pin.allocate(static_cast<size_t>(max_T + 2) * 3));
    EDGENG_TRY(rt.h_mtp_slot_pin.allocate(static_cast<size_t>(max_T + 2)));
    EDGENG_TRY(rt.h_sample_out_pin.allocate(
        static_cast<size_t>(max_W + 2 * kMaxBatchSlots)));
    EDGENG_TRY(rt.h_draft_tok_pin.allocate(static_cast<size_t>(max_W)));
    EDGENG_TRY(rt.h_rand_u_pin.allocate(static_cast<size_t>(max_W)));
    EDGENG_TRY(rt.h_rand_u_res_pin.allocate(static_cast<size_t>(max_W)));
    EDGENG_TRY(rt.h_temps_pin.allocate(static_cast<size_t>(kMaxBatchSlots)));
    EDGENG_TRY(rt.h_top_p_pin.allocate(static_cast<size_t>(kMaxBatchSlots)));
    EDGENG_TRY(rt.h_top_k_pin.allocate(static_cast<size_t>(kMaxBatchSlots)));
    EDGENG_TRY(rt.h_kv_lens_pin.allocate(static_cast<size_t>(kMaxBatchSlots)));

    // 9. Pre-populate static kernel configs.
    rt.gdn_cfg.num_k_heads = hk_l;
    rt.gdn_cfg.num_v_heads = hv_l;
    rt.gdn_cfg.head_dim = cfg.linear_key_head_dim;
    rt.gdn_cfg.conv_kernel_size = cfg.linear_conv_kernel_dim;
    rt.gdn_cfg.rms_norm_eps = cfg.rms_norm_eps;
    rt.gdn_cfg.l2_norm_eps = 1e-6f;
    rt.gdn_cfg.q_scale =
        1.0f / std::sqrt(static_cast<float>(cfg.linear_key_head_dim));
    rt.gdn_cfg.output_gate_sigmoid = cfg.output_gate_sigmoid;
    rt.gdn_cfg.force_fp32_verify = ecfg.force_fp32_gdn_verify;
    rt.gdn_cfg.qkv_row_stride = qkvzab_dim;
    rt.gdn_cfg.z_row_stride = qkvzab_dim;
    rt.gdn_cfg.ab_row_stride = qkvzab_dim;

    rt.attn_cfg.num_q_heads = hq_l;
    rt.attn_cfg.num_kv_heads = hkv_l;
    rt.attn_cfg.head_dim = cfg.head_dim;
    rt.attn_cfg.rotary_dim = cfg.rotary_dim();
    rt.attn_cfg.mrope_section[0] = cfg.mrope_section[0];
    rt.attn_cfg.mrope_section[1] = cfg.mrope_section[1];
    rt.attn_cfg.mrope_section[2] = cfg.mrope_section[2];
    rt.attn_cfg.rope_theta = cfg.rope_theta;
    rt.attn_cfg.rms_norm_eps = cfg.rms_norm_eps;
    rt.attn_cfg.rms_weight_offset = 1.0f;
    rt.attn_cfg.softmax_scale =
        1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    rt.attn_cfg.indexer_n_heads = cfg.indexer_n_heads;
    rt.attn_cfg.indexer_head_dim = cfg.indexer_head_dim;
    rt.attn_cfg.indexer_compress_ratio = cfg.indexer_compress_ratio;
    rt.attn_cfg.indexer_budget = cfg.indexer_budget;
    rt.attn_cfg.q_row_stride = qgkv_dim;
    rt.attn_cfg.kv_row_stride = qgkv_dim;
    rt.attn_cfg.gate_row_stride = qgkv_dim;

    rt.graph_pool.set_device(rt.device_id);
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(rt.stream.get()));
    return Status::ok();
  }

  // Phase 2: Pre-allocate ONE unified shared physical KV Cache Pool across all
  // batch slots + per-slot recurrent states, per-slot page tables, and indexer
  // score workspace.
  Status init_rank_kv_pool(RankRuntime &rt, const Qwen4Config &cfg,
                           const Qwen4EngineConfig &ecfg,
                           int32_t total_phys_pages, int32_t max_logical_pages,
                           bool has_mtp) {
    CudaDeviceGuard guard(rt.device_id);
    const int32_t hc_dim = cfg.hc_hidden_size();
    const int32_t max_W = kMaxExchangeTokens;
    const int32_t num_slots =
        std::clamp(ecfg.max_batch_slots, 1, kMaxBatchSlots);

    const int32_t hk_l = rt.shard.gdn_k_head_count;
    const int32_t hv_l = rt.shard.gdn_v_head_count;
    const int32_t dqkv_l = (2 * hk_l + hv_l) * cfg.linear_key_head_dim;
    const int32_t hkv_l = rt.shard.attn_kv_head_count;
    const int32_t max_comp_blocks = max_logical_pages * 4;

    int32_t num_gdn = 0, num_attn = 0;
    for (auto lt : cfg.layer_types) {
      if (lt == LayerType::LinearAttention)
        ++num_gdn;
      else
        ++num_attn;
    }
    const int32_t total_kv_layers = num_attn + (has_mtp ? 1 : 0);

    const size_t gdn_per_slot =
        static_cast<size_t>(num_gdn) *
            (static_cast<size_t>(hv_l) * 128 * 128 * sizeof(float) +
             static_cast<size_t>(dqkv_l) * 3 * sizeof(__nv_bfloat16) +
             static_cast<size_t>(max_W) * dqkv_l * sizeof(__nv_bfloat16) +
             static_cast<size_t>(max_W) * (2 * hk_l + hv_l) * 128 *
                 sizeof(float) +
             static_cast<size_t>(max_W) * 2 * hv_l * sizeof(float) + 4096ULL) +
        static_cast<size_t>(hc_dim) * (cfg.ple_conv_state_len() + 2) *
            sizeof(__nv_bfloat16);

    const size_t ring_per_slot =
        static_cast<size_t>(total_kv_layers) *
        (static_cast<size_t>(kRawIndexerRing) *
             (128 * sizeof(float) + 3 * sizeof(int32_t)) +
         1024ULL);

    const size_t shared_kv_per_layer =
        static_cast<size_t>(total_phys_pages) *
            (static_cast<size_t>(hkv_l) * kKvPageSize *
                 (2ULL * cfg.head_dim + 2ULL * sizeof(float)) +
             4ULL * (128ULL + sizeof(float))) +
        4096ULL;

    const size_t needed_kv_arena =
        static_cast<size_t>(total_kv_layers) * shared_kv_per_layer +
        static_cast<size_t>(num_slots) *
            (gdn_per_slot + ring_per_slot +
             static_cast<size_t>(max_logical_pages) * sizeof(int32_t) +
             4096ULL) +
        static_cast<size_t>(max_W) * max_comp_blocks * sizeof(float) +
        8ULL * 1024 * 1024;

    auto &a = rt.kv_arena;
    auto st = a.init(rt.device_id, needed_kv_arena);
    if (!st.is_ok())
      return st;

    // 1. Allocate ONE unified physical KV pool shared across ALL slots & prefix
    //    cache on this GPU rank.
    std::vector<FullAttnCacheSlot> shared_attn(static_cast<size_t>(num_attn));
    for (int32_t i = 0; i < num_attn; ++i) {
      st = alloc_shared_attn_kv_layer(a, total_phys_pages, hkv_l, cfg.head_dim,
                                      shared_attn[static_cast<size_t>(i)]);
      if (!st.is_ok())
        return st;
    }
    FullAttnCacheSlot shared_mtp;
    if (has_mtp) {
      st = alloc_shared_attn_kv_layer(a, total_phys_pages, hkv_l, cfg.head_dim,
                                      shared_mtp);
      if (!st.is_ok())
        return st;
    }

    // 2. Allocate per-slot recurrent states, per-slot tiny indexer rings, and
    //    fixed-address per-slot device page tables (Graph-safe!).
    rt.slots.resize(static_cast<size_t>(num_slots));
    for (int32_t s = 0; s < num_slots; ++s) {
      auto &sl = rt.slots[static_cast<size_t>(s)];
      sl.gdn_states.resize(static_cast<size_t>(num_gdn));
      sl.gdn_convs.resize(static_cast<size_t>(num_gdn));
      sl.gdn_verify_buf.resize(static_cast<size_t>(num_gdn));
      for (int32_t i = 0; i < num_gdn; ++i) {
        sl.gdn_states[i] =
            a.alloc<float>(static_cast<size_t>(hv_l) * 128 * 128);
        sl.gdn_convs[i] =
            a.alloc<__nv_bfloat16>(static_cast<size_t>(dqkv_l) * 3);
        auto &vb = sl.gdn_verify_buf[i];
        vb.qkv_raw =
            a.alloc<__nv_bfloat16>(static_cast<size_t>(max_W) * dqkv_l);
        vb.q_f32 = a.alloc<float>(static_cast<size_t>(max_W) * hk_l * 128);
        vb.k_f32 = a.alloc<float>(static_cast<size_t>(max_W) * hk_l * 128);
        vb.v_f32 = a.alloc<float>(static_cast<size_t>(max_W) * hv_l * 128);
        vb.alpha_f32 = a.alloc<float>(static_cast<size_t>(max_W) * hv_l);
        vb.beta_f32 = a.alloc<float>(static_cast<size_t>(max_W) * hv_l);
      }
      sl.ple_conv_state = a.alloc<__nv_bfloat16>(static_cast<size_t>(hc_dim) *
                                                 cfg.ple_conv_state_len());
      sl.last_hc = a.alloc<__nv_bfloat16>(static_cast<size_t>(hc_dim));
      sl.mtp_hc_save = a.alloc<__nv_bfloat16>(static_cast<size_t>(hc_dim));
      sl.d_page_table =
          a.alloc<int32_t>(static_cast<size_t>(max_logical_pages));
      if (!sl.d_page_table) {
        return Status::error(-1, "KV arena OOM allocating slot page_table");
      }
      EDGENG_CUDA_CHECK(cudaMemsetAsync(sl.d_page_table, 0,
                                        static_cast<size_t>(max_logical_pages) *
                                            sizeof(int32_t),
                                        rt.stream.get()));

      sl.attn_kv = shared_attn;
      for (int32_t i = 0; i < num_attn; ++i) {
        st = alloc_slot_indexer_rings(a, sl.attn_kv[static_cast<size_t>(i)]);
        if (!st.is_ok())
          return st;
      }
      if (has_mtp) {
        sl.mtp_kv = shared_mtp;
        st = alloc_slot_indexer_rings(a, sl.mtp_kv);
        if (!st.is_ok())
          return st;
      }
    }
    rt.bind_slot(0);

    rt.max_logical_pages = max_logical_pages;
    EDGENG_TRY(rt.h_page_table_pin.allocate(static_cast<size_t>(num_slots) *
                                            max_logical_pages));

    rt.attn_ws.max_comp_blocks = max_comp_blocks;
    rt.attn_ws.idx_scores =
        a.alloc<float>(static_cast<size_t>(max_W) * max_comp_blocks);
    if (!rt.attn_ws.idx_scores) {
      return Status::oom("KV pool arena OOM allocating indexer buf");
    }

    EDGENG_TRY(rt.stream.synchronize());
    return Status::ok();
  }

  // Coarse context-length bucket for device-length Whole-Step CUDA Graphs.
  struct DevKvBucket {
    bool active = false;
    bool is_sparse[kMaxBatchSlots] = {};
    int32_t dense_kv_bucket = 0;
    int32_t sparse_comp_bucket = 0;
    int32_t bucket_key = 0;
  };

  static DevKvBucket make_dev_kv_bucket(const int32_t *kv_lens_before,
                                        int32_t B, int32_t W,
                                        int32_t indexer_budget,
                                        int32_t max_comp_blocks) {
    DevKvBucket bkt;
    int32_t sparse_mask = 0;
    int32_t max_dense = 0;
    int32_t max_sparse_comp = 0;
    int32_t sparse_code = 0;
    for (int32_t b = 0; b < B; ++b) {
      const int32_t total_kv = kv_lens_before[b] + W;
      if (total_kv > indexer_budget) {
        bkt.is_sparse[b] = true;
        sparse_mask |= (1 << b);
        const int32_t comp = (total_kv + 3) / 4;
        // Logarithmic buckets (4K, 8K, 16K, 32K, 64K, 128K, 256K, 512K, 1M)
        // -> 4 bits (codes 1..9)!
        int32_t code = 1;
        int32_t cap = 1024;
        while (cap < comp && code < 9) {
          cap <<= 1;
          ++code;
        }
        if (cap < comp) {
          bkt.active = false;
          return bkt;
        }
        const int32_t clamped = std::min(max_comp_blocks, cap);
        if (code > sparse_code) {
          sparse_code = code;
          max_sparse_comp = clamped;
        }
      } else {
        bkt.is_sparse[b] = false;
        const int32_t rounded =
            std::min(indexer_budget, ((total_kv + 255) / 256) * 256);
        max_dense = std::max(max_dense, rounded);
      }
    }
    const int32_t dense_code = max_dense / 256;
    if (dense_code > 8 || sparse_code > 9) {
      bkt.active = false;
      return bkt;
    }
    bkt.active = true;
    bkt.dense_kv_bucket = max_dense;
    bkt.sparse_comp_bucket = max_sparse_comp;
    bkt.bucket_key = (sparse_mask & 15) | ((dense_code & 15) << 4) |
                     ((sparse_code & 15) << 8);
    return bkt;
  }

  // Runs a single Full Attention + QSA Indexer + TP2 o_proj + AllReduce block.
  Status run_full_attn_sublayer(RankRuntime &rt,
                                const Qwen4FullAttnLayerWeights &aw,
                                FullAttnCacheSlot &cache, int32_t kv_len_before,
                                int32_t T, const Qwen4Config &cfg,
                                cudaStream_t stream,
                                const DevKvBucket *dev_bkt = nullptr) {
    const int32_t hq_l = rt.attn_cfg.num_q_heads;
    const int32_t hkv_l = rt.attn_cfg.num_kv_heads;
    const int32_t D = cfg.head_dim;
    const int32_t q_off = 0;
    const int32_t gate_off = hq_l * D;
    const int32_t k_off = 2 * hq_l * D;
    const int32_t v_off = (2 * hq_l + hkv_l) * D;
    const bool use_dev = (dev_bkt != nullptr && dev_bkt->active && T <= 8);
    const int32_t *d_kv_ptr = use_dev ? rt.d_kv_lens : nullptr;

    // 1. Fused Q/Gate/K/V W8A8 projection -> [T, 4608]
    auto st = launch_int8_linear(rt.sub_in_i8, rt.sub_in_sc, rt.proj_buf,
                                 nullptr, T, aw.qgkv_proj, &rt.lin_ws, stream);
    if (!st.is_ok())
      return st;

    // 2. Q/K (1+w) RMSNorm + 25% MRoPE + INT8 KV Cache Append.
    st = launch_qknorm_mrope_int8_kv_append({.q_in = rt.proj_buf + q_off,
                                             .k_in = rt.proj_buf + k_off,
                                             .v_in = rt.proj_buf + v_off,
                                             .q_norm_w = aw.q_norm_w,
                                             .k_norm_w = aw.k_norm_w,
                                             .pos_ids = rt.d_pos_ids,
                                             .slot_mapping = rt.d_slot_mapping,
                                             .q_i8_out = rt.q_i8,
                                             .q_scales_out = rt.q_sc,
                                             .kv = &cache.kv,
                                             .num_tokens = T,
                                             .cfg = &rt.attn_cfg},
                                            stream);
    if (!st.is_ok())
      return st;

    // 3. Always update Indexer Q/K and 4-token compressed keys.
    st = launch_qwen4_indexer_prep({.x_int8 = rt.sub_in_i8,
                                    .x_scales = rt.sub_in_sc,
                                    .index_qk_proj = &aw.index_qk_proj,
                                    .qk_scratch = rt.idx_qk_scratch,
                                    .lin_ws = &rt.lin_ws,
                                    .prep = {.q_ln_w = aw.idx_q_ln_w,
                                             .k_ln_w = aw.idx_k_ln_w,
                                             .pos_ids = rt.d_pos_ids,
                                             .kv_len_before = kv_len_before,
                                             .num_tokens = T,
                                             .eps = cfg.rms_norm_eps,
                                             .rope_theta = cfg.rope_theta,
                                             .mrope_sec0 = cfg.mrope_section[0],
                                             .mrope_sec1 = cfg.mrope_section[1],
                                             .mrope_sec2 = cfg.mrope_section[2],
                                             .q_idx_i8 = rt.q_idx_i8,
                                             .q_idx_scales = rt.q_idx_sc,
                                             .k_raw_cache = cache.k_raw_ring,
                                             .k_pos_cache = cache.k_pos_ring,
                                             .k_comp_i8 = cache.k_comp_i8,
                                             .k_comp_scale = cache.k_comp_scale,
                                             .d_kv_len_before = d_kv_ptr,
                                             .page_table = rt.page_table}},
                                   stream);
    if (!st.is_ok())
      return st;

    // 4. Attention (Prefill TC FA2 vs Dense/Sparse Split-KV FlashDecode).
    const int32_t total_kv = kv_len_before + T;
    if (T > 8) {
      st = launch_int8_kv_prefill_attn(rt.q_i8, rt.q_sc, rt.proj_buf + gate_off,
                                       cache.kv, rt.page_table, total_kv, T,
                                       rt.attn_out_bf16, rt.attn_out_i8,
                                       rt.attn_out_sc, rt.attn_cfg, stream);
    } else if (use_dev ? !dev_bkt->is_sparse[0]
                       : (total_kv <= cfg.indexer_budget)) {
      const int32_t kv_arg = use_dev ? dev_bkt->dense_kv_bucket : total_kv;
      st = launch_int8_kv_flash_decode({.q_i8 = rt.q_i8,
                                        .q_scales = rt.q_sc,
                                        .q_gate = rt.proj_buf + gate_off,
                                        .kv = &cache.kv,
                                        .page_table = rt.page_table,
                                        .kv_len = kv_arg,
                                        .num_tokens = T,
                                        .out_bf16 = rt.attn_out_bf16,
                                        .out_int8 = rt.attn_out_i8,
                                        .out_scales = rt.attn_out_sc,
                                        .ws = &rt.attn_ws,
                                        .cfg = &rt.attn_cfg,
                                        .d_kv_len_before = d_kv_ptr},
                                       stream);
    } else {
      const int32_t num_comp_blocks =
          use_dev ? dev_bkt->sparse_comp_bucket : ((total_kv + 3) / 4);
      const int32_t kv_arg =
          use_dev ? (dev_bkt->sparse_comp_bucket * 4) : total_kv;
      const int32_t top_k_blocks = cfg.indexer_budget / 4;
      const int32_t local_keep = 32;
      const bool shared = (T > 1);
      st = launch_indexer_topk_blocks({.q_idx_i8 = rt.q_idx_i8,
                                       .q_idx_scales = rt.q_idx_sc,
                                       .k_comp_i8 = cache.k_comp_i8,
                                       .k_comp_scale = cache.k_comp_scale,
                                       .num_tokens = T,
                                       .num_comp_blocks = num_comp_blocks,
                                       .top_k_blocks = top_k_blocks,
                                       .local_keep_blocks = local_keep,
                                       .ws = &rt.attn_ws,
                                       .cfg = &rt.attn_cfg,
                                       .shared_across_tokens = shared,
                                       .d_kv_len_before = d_kv_ptr,
                                       .page_table = rt.page_table},
                                      stream);
      if (!st.is_ok())
        return st;
      st = launch_int8_kv_flash_decode(
          {.q_i8 = rt.q_i8,
           .q_scales = rt.q_sc,
           .q_gate = rt.proj_buf + gate_off,
           .kv = &cache.kv,
           .page_table = rt.page_table,
           .kv_len = kv_arg,
           .selected_blocks = rt.attn_ws.selected_blocks,
           .num_selected_blocks = top_k_blocks,
           .num_tokens = T,
           .out_bf16 = rt.attn_out_bf16,
           .out_int8 = rt.attn_out_i8,
           .out_scales = rt.attn_out_sc,
           .ws = &rt.attn_ws,
           .cfg = &rt.attn_cfg,
           .shared_selected_blocks = shared,
           .d_kv_len_before = d_kv_ptr},
          stream);
    }
    if (!st.is_ok())
      return st;

    // 5. Column-parallel o_proj + component-scoped boundary transition.
    const bool do_ar =
        (rt.shard.attn_out_op == TransitionOp::AllReduce &&
         rt.attn_comm != nullptr && rt.attn_comm->comm != nullptr);
    __nv_bfloat16 *o_dst = do_ar ? rt.sub_out_local : rt.sub_out_reduced;
    st = launch_int8_linear(rt.attn_out_i8, rt.attn_out_sc, o_dst, nullptr, T,
                            aw.o_proj, &rt.lin_ws, stream);
    if (!st.is_ok())
      return st;
    if (do_ar) {
      st = rt.attn_comm->comm->all_reduce_sum(
          rt.sub_out_local, rt.sub_out_reduced,
          static_cast<size_t>(T) * cfg.hidden_size, DType::BF16,
          rt.shard.attn_tp_rank, stream);
    }
    return st;
  }

  // Runs a single GDN sublayer (with Read-Only Verify support + Verify buffer
  // recording for zero-recompute MTP Fast Commit!).
  Status run_gdn_sublayer(RankRuntime &rt, const Qwen4GdnLayerWeights &gw,
                          int32_t gdn_idx, int32_t T, bool update_state,
                          bool force_fp32_verify, const Qwen4Config &cfg,
                          cudaStream_t stream) {
    GdnConfig gcfg = rt.gdn_cfg;
    gcfg.force_fp32_verify = force_fp32_verify;
    const int32_t dk_l = gcfg.num_k_heads * gcfg.head_dim;
    const int32_t dv_l = gcfg.num_v_heads * gcfg.head_dim;
    const int32_t dqkv_l = 2 * dk_l + dv_l;
    const int32_t z_off = dqkv_l;
    const int32_t a_off = dqkv_l + dv_l;
    const int32_t b_off = a_off + gcfg.num_v_heads;

    // 1. Fused QKVZAB W8A8 projection -> [T, 6176]
    auto st =
        launch_int8_linear(rt.sub_in_i8, rt.sub_in_sc, rt.proj_buf, nullptr, T,
                           gw.qkvzab_proj, &rt.lin_ws, stream);
    if (!st.is_ok())
      return st;

    // Choose workspace: during read-only MTP Verify, write directly into this
    // layer's tiny Verify Commit buffer so Fast Commit needs ZERO recompute!
    GdnWorkspace ws = rt.gdn_ws;
    if (!update_state) {
      auto &vb = rt.gdn_verify_buf[static_cast<size_t>(gdn_idx)];
      ws.q_f32 = vb.q_f32;
      ws.k_f32 = vb.k_f32;
      ws.v_f32 = vb.v_f32;
      ws.alpha_f32 = vb.alpha_f32;
      ws.beta_f32 = vb.beta_f32;
      // Save compact qkv_raw [T, dqkv_l] for Graph-safe conv_state commit!
      copy_strided_qkv_rows_kernel<<<T, 256, 0, stream>>>(
          rt.proj_buf, vb.qkv_raw, T, gcfg.qkv_row_stride, dqkv_l);
      EDGENG_CUDA_CHECK(cudaGetLastError());
    }

    // 2. Causal Conv1D + SiLU + L2Norm(Q, K) + Alpha/Beta Gate.
    st = launch_gdn_conv_l2norm_gates(
        rt.proj_buf, rt.proj_buf + a_off, rt.proj_buf + b_off,
        rt.gdn_convs[static_cast<size_t>(gdn_idx)], gw.conv1d_w, nullptr,
        gw.A_log, gw.dt_bias, ws, T, nullptr, update_state, gcfg, stream);
    if (!st.is_ok())
      return st;

    // 3. Delta-Rule Recurrence (Chunk-32 WY Prefill / Decode / Read-Only
    // Verify).
    st = launch_gdn_recurrence(ws, rt.gdn_states[static_cast<size_t>(gdn_idx)],
                               T, nullptr, update_state, true, gcfg, stream);
    if (!st.is_ok())
      return st;

    // 4. Per-Head RMSNorm(o) * Sigmoid(z) + INT8 Quant.
    st = launch_gdn_rmsnorm_gated_quant(
        ws.o_f32, rt.proj_buf + z_off, gw.norm_w, rt.attn_out_i8,
        rt.attn_out_sc, nullptr, T, gcfg, stream);
    if (!st.is_ok())
      return st;

    // 5. Column-parallel out_proj + component-scoped boundary transition.
    const bool do_ar = (rt.shard.gdn_out_op == TransitionOp::AllReduce &&
                        rt.gdn_comm != nullptr && rt.gdn_comm->comm != nullptr);
    __nv_bfloat16 *o_dst = do_ar ? rt.sub_out_local : rt.sub_out_reduced;
    st = launch_int8_linear(rt.attn_out_i8, rt.attn_out_sc, o_dst, nullptr, T,
                            gw.out_proj, &rt.lin_ws, stream);
    if (!st.is_ok())
      return st;
    if (do_ar) {
      st = rt.gdn_comm->comm->all_reduce_sum(
          rt.sub_out_local, rt.sub_out_reduced,
          static_cast<size_t>(T) * cfg.hidden_size, DType::BF16,
          rt.shard.gdn_tp_rank, stream);
    }
    return st;
  }

  // Runs MoE Router + slice-filtered NVFP4 Experts + boundary transition
  // (Split-Phase AllReduce overlapped with Shared Expert MLP when EP > 1).
  Status run_nvfp4_moe_and_shared(RankRuntime &rt,
                                  const Qwen4DecoderLayerWeights &lw, int32_t T,
                                  const Qwen4Config &cfg, cudaStream_t stream) {
    const bool do_split_ar =
        (rt.shard.moe_out_op == TransitionOp::SplitPushOverlapWait &&
         rt.moe_comm != nullptr && rt.moe_comm->comm != nullptr);
    const bool do_sync_ar =
        (rt.shard.moe_out_op == TransitionOp::AllReduce &&
         rt.moe_comm != nullptr && rt.moe_comm->comm != nullptr);
    const bool needs_ar = do_split_ar || do_sync_ar;

    // 1. FP32 Router + Top-8 + slice [expert_begin, +expert_count) permute.
    auto st = launch_moe_router_slice_permute(
        rt.sub_in_bf16, lw.moe_common.router_w, T, cfg.hidden_size,
        cfg.num_experts, rt.shard.expert_begin, rt.shard.expert_count,
        cfg.norm_topk_prob, rt.moe_ws.expert_offsets,
        rt.moe_ws.permuted_tok_ids, rt.moe_ws.permuted_weights,
        rt.d_total_local_assign, rt.router_ws, stream);
    if (!st.is_ok())
      return st;

    // 2. Persistent NVFP4 -> INT8 TC Routed Experts (upper bound T*8, 0 sync!).
    __nv_bfloat16 *moe_dst = needs_ar ? rt.sub_out_local : rt.sub_out_reduced;
    st = launch_nvfp4_moe_ffn(rt.sub_in_bf16, moe_dst, T, T * 8,
                              lw.nvfp4_experts, rt.moe_ws,
                              Nvfp4ComputeMode::Int8TensorCore, stream);
    if (!st.is_ok())
      return st;

    // 3. Split-Phase AllReduce Push -> hides PCIe transfer behind Shared MLP!
    if (do_split_ar) {
      st = rt.moe_comm->comm->all_reduce_push(
          rt.sub_out_local, static_cast<size_t>(T) * cfg.hidden_size,
          DType::BF16, rt.shard.moe_ep_rank, stream);
      if (!st.is_ok())
        return st;
    }

    // 4. Shared Expert SwiGLU MLP + Sigmoid Gate Logit (overlaps with PCIe!).
    st = launch_qwen4_shared_mlp(
        rt.sub_in_i8, rt.sub_in_sc, rt.sub_in_bf16,
        lw.moe_common.shared_gate_up, lw.moe_common.shared_down,
        lw.moe_common.shared_gate_w, rt.shared_out, rt.shared_gate_logit, T,
        rt.shared_ws, &rt.lin_ws, stream);
    if (!st.is_ok())
      return st;

    // 5. Split-Phase AllReduce Wait + Reduce (or synchronous AllReduce).
    if (do_split_ar) {
      st = rt.moe_comm->comm->all_reduce_wait_reduce(
          rt.sub_out_local, nullptr, rt.sub_out_reduced,
          static_cast<size_t>(T) * cfg.hidden_size, DType::BF16,
          rt.shard.moe_ep_rank, stream);
    } else if (do_sync_ar) {
      st = rt.moe_comm->comm->all_reduce_sum(
          rt.sub_out_local, rt.sub_out_reduced,
          static_cast<size_t>(T) * cfg.hidden_size, DType::BF16,
          rt.shard.moe_ep_rank, stream);
    }
    return st;
  }

  // Runs a contiguous range of layers [l_begin .. l_end) (used eagerly,
  // inside piecewise graphs, or across all 0..40 layers in Whole-Step Graphs!).
  Status run_main_layer_range(RankRuntime &rt, int32_t l_begin, int32_t l_end,
                              int32_t T, int32_t kv_len_before,
                              bool update_state, bool force_fp32_verify,
                              bool &pending_mlp_inject, const Qwen4Config &cfg,
                              cudaStream_t stream,
                              const DevKvBucket *dev_bkt = nullptr,
                              const LayerRestoreEvents *layer_wait = nullptr) {
    for (int32_t l = l_begin; l < l_end; ++l) {
      const auto &lw = rt.weights.layers[static_cast<size_t>(l)];

      // Layer 1 PLE must see the fully updated x_hc BEFORE running PLE!
      if (lw.ple.present) {
        if (pending_mlp_inject) {
          auto st = launch_mhc_post_inject(
              rt.x_hc, rt.sub_out_reduced, nullptr, rt.shared_out,
              rt.shared_gate_logit, rt.alpha_inj, T, cfg.hidden_size, stream);
          if (!st.is_ok())
            return st;
          pending_mlp_inject = false;
        }
        if (layer_wait && layer_wait->active && layer_wait->meta_ready) {
          EDGENG_CUDA_CHECK(
              cudaStreamWaitEvent(stream, layer_wait->meta_ready, 0));
        }
        auto st = launch_qwen4_ple_layer({.x_hc = rt.x_hc,
                                          .ple_emb_bf16 = rt.ple_emb_dev,
                                          .key_proj = &lw.ple.key_proj,
                                          .value_proj = &lw.ple.value_proj,
                                          .norm_key_w = lw.ple.norm_key_w,
                                          .norm_query_w = lw.ple.norm_query_w,
                                          .norm_conv_w = lw.ple.norm_conv_w,
                                          .conv1d_w = lw.ple.conv1d_w,
                                          .ple_conv_state = rt.ple_conv_state,
                                          .num_tokens = T,
                                          .eps = cfg.rms_norm_eps,
                                          .update_conv_state = update_state,
                                          .ws = &rt.ple_ws,
                                          .lin_ws = &rt.lin_ws},
                                         stream);
        if (!st.is_ok())
          return st;
      }

      // Attn GatedResidual (fused with previous layer's MLP PostInject!).
      auto st = launch_qwen4_gated_residual(
          {.x_hc = rt.x_hc,
           .prev_sub_out = pending_mlp_inject ? rt.sub_out_reduced : nullptr,
           .prev_shared_out = pending_mlp_inject ? rt.shared_out : nullptr,
           .prev_shared_gate_logit =
               pending_mlp_inject ? rt.shared_gate_logit : nullptr,
           .prev_alpha_inj = pending_mlp_inject ? rt.alpha_inj : nullptr,
           .hc_norm_w = lw.attn_hc.hc_norm_w,
           .block_inject_w = lw.attn_hc.block_inject_w,
           .down_w = &lw.attn_hc.down,
           .up_w = &lw.attn_hc.up,
           .out_bf16 = rt.sub_in_bf16,
           .out_int8 = rt.sub_in_i8,
           .out_scales = rt.sub_in_sc,
           .next_alpha_inj = rt.alpha_inj,
           .num_tokens = T,
           .eps = cfg.rms_norm_eps,
           .ws = &rt.hc_ws,
           .lin_ws = &rt.lin_ws},
          stream);
      if (!st.is_ok())
        return st;
      pending_mlp_inject = false;
      if (rt.dflash2.active) {
        const int32_t tap_idx = rt.dflash2.cfg.tap_index_for_layer(l);
        if (tap_idx >= 0) {
          st = launch_dflash2_pack_aux_tap(
              rt.sub_in_bf16, rt.dflash2.aux_hidden, T, tap_idx,
              rt.dflash2.cfg.num_taps(), cfg.hidden_size, stream);
          if (!st.is_ok())
            return st;
        }
      }

      // Attention or GDN sublayer (with per-layer hardware wait when async
      // Tier-2 Host H2D prefetch is active on `h2d_stream`!).
      if (lw.type == LayerType::LinearAttention) {
        if (layer_wait && layer_wait->active && (lw.gdn_idx % 3 == 0)) {
          const int32_t grp = lw.gdn_idx / 3;
          if (grp < layer_wait->num_gdn_groups &&
              layer_wait->gdn_grp_ready[grp]) {
            EDGENG_CUDA_CHECK(
                cudaStreamWaitEvent(stream, layer_wait->gdn_grp_ready[grp], 0));
          }
        }
        st = run_gdn_sublayer(rt, lw.gdn, lw.gdn_idx, T, update_state,
                              force_fp32_verify, cfg, stream);
      } else {
        if (layer_wait && layer_wait->active) {
          if (layer_wait->meta_ready) {
            EDGENG_CUDA_CHECK(
                cudaStreamWaitEvent(stream, layer_wait->meta_ready, 0));
          }
          if (lw.attn_idx < layer_wait->num_attn_layers &&
              layer_wait->attn_ready[lw.attn_idx]) {
            EDGENG_CUDA_CHECK(cudaStreamWaitEvent(
                stream, layer_wait->attn_ready[lw.attn_idx], 0));
          }
        }
        st = run_full_attn_sublayer(
            rt, lw.attn, rt.attn_kv[static_cast<size_t>(lw.attn_idx)],
            kv_len_before, T, cfg, stream, dev_bkt);
      }
      if (!st.is_ok())
        return st;

      // MLP GatedResidual (ALWAYS fused with Attn/GDN PostInject!).
      st = launch_qwen4_gated_residual(
          {.x_hc = rt.x_hc,
           .prev_sub_out = rt.sub_out_reduced,
           .prev_alpha_inj = rt.alpha_inj,
           .hc_norm_w = lw.mlp_hc.hc_norm_w,
           .block_inject_w = lw.mlp_hc.block_inject_w,
           .down_w = &lw.mlp_hc.down,
           .up_w = &lw.mlp_hc.up,
           .out_bf16 = rt.sub_in_bf16,
           .out_int8 = rt.sub_in_i8,
           .out_scales = rt.sub_in_sc,
           .next_alpha_inj = rt.alpha_inj,
           .num_tokens = T,
           .eps = cfg.rms_norm_eps,
           .ws = &rt.hc_ws,
           .lin_ws = &rt.lin_ws},
          stream);
      if (!st.is_ok())
        return st;

      // Routed NVFP4 Experts + Overlapped Shared Expert MLP + AllReduce.
      st = run_nvfp4_moe_and_shared(rt, lw, T, cfg, stream);
      if (!st.is_ok())
        return st;
      pending_mlp_inject = true;
    }
    return Status::ok();
  }

  // Runs the full 40-layer Main Transformer forward (supporting piecewise CUDA
  // Graph capture of the 10 kv_len-invariant GDN triplets when enabled!).
  Status run_main_40_layers(RankRuntime &rt, int32_t T, int32_t kv_len_before,
                            bool update_state, const Qwen4EngineConfig &ecfg,
                            const Qwen4Config &cfg,
                            const LayerRestoreEvents *layer_wait = nullptr) {
    cudaStream_t stream = rt.stream.get();

    // Init 4-stream x_hc [T, 8192] from embed_dev [T, 2048].
    auto st =
        launch_qwen4_init_hc(rt.embed_dev, rt.x_hc, T, cfg.hidden_size, stream);
    if (!st.is_ok())
      return st;

    const bool has_async_wait = (layer_wait != nullptr && layer_wait->active);
    const bool use_graph =
        ecfg.use_cuda_graph && (T <= kMaxExchangeTokens) && !has_async_wait;
    bool pending_mlp_inject = false;

    int32_t l = 0;
    const int32_t n_layers = cfg.num_hidden_layers;
    while (l < n_layers) {
      if (cfg.layer_types[static_cast<size_t>(l)] == LayerType::FullAttention) {
        const auto &lw = rt.weights.layers[static_cast<size_t>(l)];
        // 1. Attn GatedResidual + Full Attention (kv_len-dependent!).
        st = launch_qwen4_gated_residual(
            {.x_hc = rt.x_hc,
             .prev_sub_out = pending_mlp_inject ? rt.sub_out_reduced : nullptr,
             .prev_shared_out = pending_mlp_inject ? rt.shared_out : nullptr,
             .prev_shared_gate_logit =
                 pending_mlp_inject ? rt.shared_gate_logit : nullptr,
             .prev_alpha_inj = pending_mlp_inject ? rt.alpha_inj : nullptr,
             .hc_norm_w = lw.attn_hc.hc_norm_w,
             .block_inject_w = lw.attn_hc.block_inject_w,
             .down_w = &lw.attn_hc.down,
             .up_w = &lw.attn_hc.up,
             .out_bf16 = rt.sub_in_bf16,
             .out_int8 = rt.sub_in_i8,
             .out_scales = rt.sub_in_sc,
             .next_alpha_inj = rt.alpha_inj,
             .num_tokens = T,
             .eps = cfg.rms_norm_eps,
             .ws = &rt.hc_ws,
             .lin_ws = &rt.lin_ws},
            stream);
        if (!st.is_ok())
          return st;
        pending_mlp_inject = false;
        if (rt.dflash2.active) {
          const int32_t tap_idx = rt.dflash2.cfg.tap_index_for_layer(l);
          if (tap_idx >= 0) {
            st = launch_dflash2_pack_aux_tap(
                rt.sub_in_bf16, rt.dflash2.aux_hidden, T, tap_idx,
                rt.dflash2.cfg.num_taps(), cfg.hidden_size, stream);
            if (!st.is_ok())
              return st;
          }
        }

        if (has_async_wait) {
          if (layer_wait->meta_ready) {
            EDGENG_CUDA_CHECK(
                cudaStreamWaitEvent(stream, layer_wait->meta_ready, 0));
          }
          if (lw.attn_idx < layer_wait->num_attn_layers &&
              layer_wait->attn_ready[lw.attn_idx]) {
            EDGENG_CUDA_CHECK(cudaStreamWaitEvent(
                stream, layer_wait->attn_ready[lw.attn_idx], 0));
          }
        }
        st = run_full_attn_sublayer(
            rt, lw.attn, rt.attn_kv[static_cast<size_t>(lw.attn_idx)],
            kv_len_before, T, cfg, stream);
        if (!st.is_ok())
          return st;

        // 2. MLP GatedResidual + NVFP4 MoE + SharedMLP + AllReduce (100%
        //    kv_len-invariant -> CUDA Graph capturable across all 10 layers!).
        auto run_moe_half = [&](cudaStream_t s) -> Status {
          auto ms = launch_qwen4_gated_residual(
              {.x_hc = rt.x_hc,
               .prev_sub_out = rt.sub_out_reduced,
               .prev_alpha_inj = rt.alpha_inj,
               .hc_norm_w = lw.mlp_hc.hc_norm_w,
               .block_inject_w = lw.mlp_hc.block_inject_w,
               .down_w = &lw.mlp_hc.down,
               .up_w = &lw.mlp_hc.up,
               .out_bf16 = rt.sub_in_bf16,
               .out_int8 = rt.sub_in_i8,
               .out_scales = rt.sub_in_sc,
               .next_alpha_inj = rt.alpha_inj,
               .num_tokens = T,
               .eps = cfg.rms_norm_eps,
               .ws = &rt.hc_ws,
               .lin_ws = &rt.lin_ws},
              s);
          if (!ms.is_ok())
            return ms;
          ms = run_nvfp4_moe_and_shared(rt, lw, T, cfg, s);
          if (!ms.is_ok())
            return ms;
          if (l == n_layers - 1) {
            ms = launch_mhc_post_inject(rt.x_hc, rt.sub_out_reduced, nullptr,
                                        rt.shared_out, rt.shared_gate_logit,
                                        rt.alpha_inj, T, cfg.hidden_size, s);
          }
          return ms;
        };

        if (use_graph) {
          const GraphKey gk = make_graph_key(StepKind::DecodeVerify,
                                             Qwen4GraphTag::MoeHalf, 1, T, l);
          st = rt.graph_pool.launch_or_capture(gk, stream, run_moe_half);
        } else {
          st = run_moe_half(stream);
        }
        if (!st.is_ok())
          return st;
        pending_mlp_inject = (l != n_layers - 1);
        ++l;
      } else {
        // Find contiguous run of GDN layers (typically 3 layers!).
        int32_t r = l;
        while (r < n_layers && cfg.layer_types[static_cast<size_t>(r)] ==
                                   LayerType::LinearAttention) {
          ++r;
        }
        if (use_graph) {
          const uint32_t vid = static_cast<uint32_t>(
              (pending_mlp_inject ? 1 : 0) |
              (ecfg.force_fp32_gdn_verify ? 2 : 0) | (rt.active_slot_id << 4));
          const GraphKey gk = make_graph_key(
              update_state ? StepKind::DecodeVerify : StepKind::MtpDraft,
              Qwen4GraphTag::GdnSegment, 1, T, l, vid);
          const bool init_pending = pending_mlp_inject;
          st = rt.graph_pool.launch_or_capture(
              gk, stream, [&](cudaStream_t cap_s) -> Status {
                bool p_flag = init_pending;
                return run_main_layer_range(
                    rt, l, r, T, kv_len_before, update_state,
                    ecfg.force_fp32_gdn_verify, p_flag, cfg, cap_s);
              });
          if (!st.is_ok())
            return st;
          pending_mlp_inject = true;
        } else {
          st = run_main_layer_range(rt, l, r, T, kv_len_before, update_state,
                                    ecfg.force_fp32_gdn_verify,
                                    pending_mlp_inject, cfg, stream, nullptr,
                                    layer_wait);
          if (!st.is_ok())
            return st;
        }
        l = r;
      }
    }

    // Finalize Layer 39 PostInject so `rt.x_hc` holds the exact final HC states
    // (`hc_last [T, 8192]`) required by both `final_mixer` AND MTP!
    if (pending_mlp_inject) {
      st = launch_mhc_post_inject(rt.x_hc, rt.sub_out_reduced, nullptr,
                                  rt.shared_out, rt.shared_gate_logit,
                                  rt.alpha_inj, T, cfg.hidden_size, stream);
      if (!st.is_ok())
        return st;
    }
    return Status::ok();
  }

  // Runs `final_mixer` + TP2 `lm_head` + TP2 Top-32 + Dual-Rank PacketExchange
  // + Device-Side Merge/Sample on `M_logits` rows starting at `hc_src`.
  // Always reads (temperature, top_p, top_k) from device buffers
  // (`d_temperatures[0]`, `d_top_p[0]`, `d_top_k[0]`) so ONE captured CUDA
  // Graph serves both greedy and T>0!
  Status run_lm_head_and_sample(RankRuntime &rt,
                                const Qwen4GatedResidualWeights &mixer,
                                __nv_bfloat16 *hc_src, int32_t M_logits,
                                int32_t num_draft_k, float temperature,
                                bool use_draft_i4, const Qwen4Config &cfg,
                                cudaStream_t stream,
                                int32_t rand_u_offset = 0) {
    auto st = launch_qwen4_gated_residual({.x_hc = hc_src,
                                           .hc_norm_w = mixer.hc_norm_w,
                                           .down_w = &mixer.down,
                                           .up_w = &mixer.up,
                                           .out_bf16 = rt.sub_in_bf16,
                                           .out_int8 = rt.sub_in_i8,
                                           .out_scales = rt.sub_in_sc,
                                           .num_tokens = M_logits,
                                           .eps = cfg.rms_norm_eps,
                                           .ws = &rt.hc_ws,
                                           .lin_ws = &rt.lin_ws},
                                          stream);
    if (!st.is_ok())
      return st;

    if (use_draft_i4 && M_logits == 1 && rt.weights.lm_head_draft_i4.w_q4) {
      st = launch_qwen4_int4_g64_gemv(rt.sub_in_i8, rt.sub_in_sc, rt.lm_logits,
                                      rt.weights.lm_head_draft_i4, stream);
    } else {
      st = launch_int8_linear(rt.sub_in_i8, rt.sub_in_sc, rt.lm_logits, nullptr,
                              M_logits, rt.weights.lm_head, &rt.lin_ws, stream);
    }
    if (!st.is_ok())
      return st;

    st = launch_tp2_local_topk(rt.lm_logits, nullptr, rt.weights.vocab_start,
                               M_logits, rt.weights.vocab_local, rt.local_pkts,
                               rt.topk_ws, stream);
    if (!st.is_ok())
      return st;

    if (rt.shard.lm_out_op == TransitionOp::TpTopKPacket) {
      st = pkt_exchange.exchange(rt.local_pkts, rt.pkt_rank0, rt.pkt_rank1,
                                 M_logits, rt.shard.lm_tp_rank, stream);
    } else {
      st = pkt_exchange.exchange_local_only(rt.local_pkts, rt.pkt_rank0,
                                            rt.pkt_rank1, M_logits, stream);
    }
    if (!st.is_ok())
      return st;

    Tp2MtpSampleOptions sopts;
    sopts.d_temperature = rt.d_temperatures;
    sopts.d_top_p = rt.d_top_p;
    sopts.d_top_k = rt.d_top_k;
    sopts.rand_u_resample = rt.d_rand_u_res + rand_u_offset;
    if (num_draft_k > 0 && rt.dflash2.active) {
      sopts.draft_cand_ids = rt.dflash2.ws.cand_ids;
      sopts.draft_q_rows = rt.dflash2.ws.q_rows;
      sopts.draft_top_k = rt.dflash2.cfg.selector_top_k;
    }
    return launch_tp2_merge_and_mtp_sample(
        rt.pkt_rank0, rt.pkt_rank1,
        (num_draft_k > 0) ? rt.d_draft_tokens : nullptr,
        (num_draft_k > 0) ? rt.d_draft_probs : nullptr,
        rt.d_rand_u + rand_u_offset, num_draft_k, temperature, cfg.eos_token_id,
        rt.d_accepted_tokens, rt.d_num_accept, rt.d_stop_flag, sopts, stream);
  }

  // Fast KV-only MTP path (used for Prefill MTP KV population & Phase-2 fused
  // MTP KV catch-up when `do_sample == false`). Skips Q-proj/Attention/o_proj/
  // AllReduce/MoE/SharedMLP completely — only writes `mtp_kv` + `indexer_k`!
  Status run_mtp_kv_only(RankRuntime &rt, const __nv_bfloat16 *embed_in,
                         const __nv_bfloat16 *hc_in, int32_t mtp_kv_before,
                         int32_t T, const Qwen4Config &cfg, cudaStream_t stream,
                         const int32_t *d_kv_ptr = nullptr,
                         const int32_t *d_valid_accept = nullptr,
                         int32_t pos_stride = 0, int32_t pos_offset = 0) {
    const auto &mw = rt.weights.mtp;
    const int32_t hq_l = rt.attn_cfg.num_q_heads;
    const int32_t hkv_l = rt.attn_cfg.num_kv_heads;
    const int32_t D = cfg.head_dim;
    const int32_t q_off = 0;
    const int32_t k_off = 2 * hq_l * D;
    const int32_t v_off = (2 * hq_l + hkv_l) * D;

    auto st = launch_qwen4_mtp_input_fuse(
        embed_in, hc_in, mw.pre_fc_norm_emb_w, mw.pre_fc_norm_hid_w,
        mw.fc_embedding, mw.fc_hidden, rt.mtp_hc, T, cfg.rms_norm_eps,
        rt.mtp_fuse_ws, &rt.lin_ws, stream);
    if (!st.is_ok())
      return st;
    st = launch_qwen4_gated_residual(
        {.x_hc = rt.mtp_hc,
         .hc_norm_w = mw.attn_hc.hc_norm_w,
         .block_inject_w = mw.attn_hc.block_inject_w,
         .down_w = &mw.attn_hc.down,
         .up_w = &mw.attn_hc.up,
         .out_bf16 = rt.sub_in_bf16,
         .out_int8 = rt.sub_in_i8,
         .out_scales = rt.sub_in_sc,
         .num_tokens = T,
         .eps = cfg.rms_norm_eps,
         .ws = &rt.hc_ws,
         .lin_ws = &rt.lin_ws},
        stream);
    if (!st.is_ok())
      return st;
    st = launch_int8_linear(rt.sub_in_i8, rt.sub_in_sc, rt.proj_buf, nullptr, T,
                            mw.attn.qgkv_proj, &rt.lin_ws, stream);
    if (!st.is_ok())
      return st;
    st = launch_qknorm_mrope_int8_kv_append({.q_in = rt.proj_buf + q_off,
                                             .k_in = rt.proj_buf + k_off,
                                             .v_in = rt.proj_buf + v_off,
                                             .q_norm_w = mw.attn.q_norm_w,
                                             .k_norm_w = mw.attn.k_norm_w,
                                             .pos_ids = rt.d_pos_ids,
                                             .slot_mapping = rt.d_slot_mapping,
                                             .q_i8_out = rt.q_i8,
                                             .q_scales_out = rt.q_sc,
                                             .kv = &rt.mtp_kv.kv,
                                             .num_tokens = T,
                                             .cfg = &rt.attn_cfg,
                                             .kv_only = true,
                                             .d_valid_accept = d_valid_accept,
                                             .pos_stride = pos_stride,
                                             .pos_offset = pos_offset},
                                            stream);
    if (!st.is_ok())
      return st;
    return launch_qwen4_indexer_prep(
        {.x_int8 = rt.sub_in_i8,
         .x_scales = rt.sub_in_sc,
         .index_qk_proj = &mw.attn.index_qk_proj,
         .qk_scratch = rt.idx_qk_scratch,
         .lin_ws = &rt.lin_ws,
         .prep = {.q_ln_w = mw.attn.idx_q_ln_w,
                  .k_ln_w = mw.attn.idx_k_ln_w,
                  .pos_ids = rt.d_pos_ids,
                  .kv_len_before = mtp_kv_before,
                  .num_tokens = T,
                  .eps = cfg.rms_norm_eps,
                  .rope_theta = cfg.rope_theta,
                  .mrope_sec0 = cfg.mrope_section[0],
                  .mrope_sec1 = cfg.mrope_section[1],
                  .mrope_sec2 = cfg.mrope_section[2],
                  .q_idx_i8 = rt.q_idx_i8,
                  .q_idx_scales = rt.q_idx_sc,
                  .k_raw_cache = rt.mtp_kv.k_raw_ring,
                  .k_pos_cache = rt.mtp_kv.k_pos_ring,
                  .k_comp_i8 = rt.mtp_kv.k_comp_i8,
                  .k_comp_scale = rt.mtp_kv.k_comp_scale,
                  .d_kv_len_before = d_kv_ptr,
                  .page_table = rt.page_table,
                  .kv_only = true,
                  .d_valid_accept = d_valid_accept,
                  .pos_stride = pos_stride,
                  .pos_offset = pos_offset}},
        stream);
  }

  // Capturable single-step MTP Draft body on an explicit stream `s` (used both
  // standalone and inside the fused Whole-Draft K-step CUDA Graph!).
  Status run_mtp_draft_step_on_stream(RankRuntime &rt,
                                      const __nv_bfloat16 *embed_in,
                                      const __nv_bfloat16 *hc_in,
                                      int32_t mtp_kv_before, float temperature,
                                      int32_t draft_prob_slot,
                                      const Qwen4Config &cfg, cudaStream_t s,
                                      const DevKvBucket *dev_bkt) {
    const auto &mw = rt.weights.mtp;
    const bool do_split_ar =
        (rt.shard.moe_out_op == TransitionOp::SplitPushOverlapWait &&
         rt.moe_comm != nullptr && rt.moe_comm->comm != nullptr);
    const int32_t e_local = rt.shard.expert_count;

    auto st = launch_qwen4_mtp_input_fuse(
        embed_in, hc_in, mw.pre_fc_norm_emb_w, mw.pre_fc_norm_hid_w,
        mw.fc_embedding, mw.fc_hidden, rt.mtp_hc, 1, cfg.rms_norm_eps,
        rt.mtp_fuse_ws, &rt.lin_ws, s);
    if (!st.is_ok())
      return st;
    st = launch_qwen4_gated_residual(
        {.x_hc = rt.mtp_hc,
         .hc_norm_w = mw.attn_hc.hc_norm_w,
         .block_inject_w = mw.attn_hc.block_inject_w,
         .down_w = &mw.attn_hc.down,
         .up_w = &mw.attn_hc.up,
         .out_bf16 = rt.sub_in_bf16,
         .out_int8 = rt.sub_in_i8,
         .out_scales = rt.sub_in_sc,
         .next_alpha_inj = rt.alpha_inj,
         .num_tokens = 1,
         .eps = cfg.rms_norm_eps,
         .ws = &rt.hc_ws,
         .lin_ws = &rt.lin_ws},
        s);
    if (!st.is_ok())
      return st;
    st = run_full_attn_sublayer(rt, mw.attn, rt.mtp_kv, mtp_kv_before, 1, cfg,
                                s, dev_bkt);
    if (!st.is_ok())
      return st;
    st =
        launch_qwen4_gated_residual({.x_hc = rt.mtp_hc,
                                     .prev_sub_out = rt.sub_out_reduced,
                                     .prev_alpha_inj = rt.alpha_inj,
                                     .hc_norm_w = mw.mlp_hc.hc_norm_w,
                                     .block_inject_w = mw.mlp_hc.block_inject_w,
                                     .down_w = &mw.mlp_hc.down,
                                     .up_w = &mw.mlp_hc.up,
                                     .out_bf16 = rt.sub_in_bf16,
                                     .out_int8 = rt.sub_in_i8,
                                     .out_scales = rt.sub_in_sc,
                                     .next_alpha_inj = rt.alpha_inj,
                                     .num_tokens = 1,
                                     .eps = cfg.rms_norm_eps,
                                     .ws = &rt.hc_ws,
                                     .lin_ws = &rt.lin_ws},
                                    s);
    if (!st.is_ok())
      return st;
    st = launch_moe_router_slice_permute(
        rt.sub_in_bf16, mw.moe_common.router_w, 1, cfg.hidden_size,
        cfg.num_experts, rt.shard.expert_begin, e_local, cfg.norm_topk_prob,
        rt.moe_ws.expert_offsets, rt.moe_ws.permuted_tok_ids,
        rt.moe_ws.permuted_weights, rt.d_total_local_assign, rt.router_ws, s);
    if (!st.is_ok())
      return st;
    __nv_bfloat16 *moe_dst =
        do_split_ar ? rt.sub_out_local : rt.sub_out_reduced;
    st = launch_qwen4_mtp_w8a8_experts(
        {.x_int8 = rt.sub_in_i8,
         .x_scales = rt.sub_in_sc,
         .gate_up_i8 = mw.experts_gate_up_i8,
         .gate_up_scales = mw.experts_gate_up_scales,
         .down_i8 = mw.experts_down_i8,
         .down_scales = mw.experts_down_scales,
         .expert_offsets = rt.moe_ws.expert_offsets,
         .permuted_tok_ids = rt.moe_ws.permuted_tok_ids,
         .permuted_weights = rt.moe_ws.permuted_weights,
         .d_total_local_assignments = rt.d_total_local_assign,
         .out_bf16 = moe_dst,
         .ws = &rt.mtp_moe_ws,
         .num_tokens = 1,
         .num_local_experts = e_local},
        s);
    if (!st.is_ok())
      return st;
    if (do_split_ar) {
      st = rt.moe_comm->comm->all_reduce_push(
          rt.sub_out_local, static_cast<size_t>(cfg.hidden_size), DType::BF16,
          rt.shard.moe_ep_rank, s);
      if (!st.is_ok())
        return st;
    }
    st = launch_qwen4_shared_mlp(
        rt.sub_in_i8, rt.sub_in_sc, rt.sub_in_bf16,
        mw.moe_common.shared_gate_up, mw.moe_common.shared_down,
        mw.moe_common.shared_gate_w, rt.shared_out, rt.shared_gate_logit, 1,
        rt.shared_ws, &rt.lin_ws, s);
    if (!st.is_ok())
      return st;
    if (do_split_ar) {
      st = rt.moe_comm->comm->all_reduce_wait_reduce(
          rt.sub_out_local, nullptr, rt.sub_out_reduced,
          static_cast<size_t>(cfg.hidden_size), DType::BF16,
          rt.shard.moe_ep_rank, s);
      if (!st.is_ok())
        return st;
    }
    st = launch_mhc_post_inject(rt.mtp_hc, rt.sub_out_reduced, nullptr,
                                rt.shared_out, rt.shared_gate_logit,
                                rt.alpha_inj, 1, cfg.hidden_size, s);
    if (!st.is_ok())
      return st;
    st = run_lm_head_and_sample(rt, mw.final_mixer, rt.mtp_hc, 1, 0,
                                temperature, /*use_draft_i4=*/true, cfg, s,
                                /*rand_u_offset=*/std::max(0, draft_prob_slot));
    if (!st.is_ok())
      return st;
    if (draft_prob_slot >= 0) {
      extract_draft_prob_kernel<<<1, 32, 0, s>>>(
          rt.pkt_rank0, rt.pkt_rank1, rt.d_accepted_tokens, temperature,
          rt.d_temperatures, rt.d_top_p, rt.d_top_k,
          rt.d_draft_probs + draft_prob_slot);
      EDGENG_CUDA_CHECK(cudaGetLastError());
    }
    return Status::ok();
  }

  // Runs the 1-layer MTP module on `T` tokens:
  //   inputs: `embed_in [T, 2048]` + `hc_in [T, 8192]` -> writes `rt.mtp_hc [T,
  //   8192]`. If `do_sample == true` (T == 1 during Draft rollout), also runs
  //   `mtp.final_mixer` + fast INT4-G64 draft TP2 `lm_head` + sampling!
  Status run_mtp_layer(RankRuntime &rt, const __nv_bfloat16 *embed_in,
                       const __nv_bfloat16 *hc_in, int32_t mtp_kv_before,
                       int32_t T, bool do_sample, float temperature,
                       int32_t draft_prob_slot, bool use_graph,
                       const Qwen4Config &cfg,
                       const DevKvBucket *dev_bkt = nullptr) {
    cudaStream_t stream = rt.stream.get();
    const auto &mw = rt.weights.mtp;
    const bool do_split_ar =
        (rt.shard.moe_out_op == TransitionOp::SplitPushOverlapWait &&
         rt.moe_comm != nullptr && rt.moe_comm->comm != nullptr);
    const int32_t e_local = rt.shard.expert_count;

    auto run_mtp_pre = [&](cudaStream_t s) -> Status {
      auto ps = launch_qwen4_mtp_input_fuse(
          embed_in, hc_in, mw.pre_fc_norm_emb_w, mw.pre_fc_norm_hid_w,
          mw.fc_embedding, mw.fc_hidden, rt.mtp_hc, T, cfg.rms_norm_eps,
          rt.mtp_fuse_ws, &rt.lin_ws, s);
      if (!ps.is_ok())
        return ps;
      return launch_qwen4_gated_residual(
          {.x_hc = rt.mtp_hc,
           .hc_norm_w = mw.attn_hc.hc_norm_w,
           .block_inject_w = mw.attn_hc.block_inject_w,
           .down_w = &mw.attn_hc.down,
           .up_w = &mw.attn_hc.up,
           .out_bf16 = rt.sub_in_bf16,
           .out_int8 = rt.sub_in_i8,
           .out_scales = rt.sub_in_sc,
           .next_alpha_inj = rt.alpha_inj,
           .num_tokens = T,
           .eps = cfg.rms_norm_eps,
           .ws = &rt.hc_ws,
           .lin_ws = &rt.lin_ws},
          s);
    };

    auto run_mtp_tail = [&](cudaStream_t s) -> Status {
      auto ts = launch_qwen4_gated_residual(
          {.x_hc = rt.mtp_hc,
           .prev_sub_out = rt.sub_out_reduced,
           .prev_alpha_inj = rt.alpha_inj,
           .hc_norm_w = mw.mlp_hc.hc_norm_w,
           .block_inject_w = mw.mlp_hc.block_inject_w,
           .down_w = &mw.mlp_hc.down,
           .up_w = &mw.mlp_hc.up,
           .out_bf16 = rt.sub_in_bf16,
           .out_int8 = rt.sub_in_i8,
           .out_scales = rt.sub_in_sc,
           .next_alpha_inj = rt.alpha_inj,
           .num_tokens = T,
           .eps = cfg.rms_norm_eps,
           .ws = &rt.hc_ws,
           .lin_ws = &rt.lin_ws},
          s);
      if (!ts.is_ok())
        return ts;

      ts = launch_moe_router_slice_permute(
          rt.sub_in_bf16, mw.moe_common.router_w, T, cfg.hidden_size,
          cfg.num_experts, rt.shard.expert_begin, e_local, cfg.norm_topk_prob,
          rt.moe_ws.expert_offsets, rt.moe_ws.permuted_tok_ids,
          rt.moe_ws.permuted_weights, rt.d_total_local_assign, rt.router_ws, s);
      if (!ts.is_ok())
        return ts;

      __nv_bfloat16 *moe_dst =
          do_split_ar ? rt.sub_out_local : rt.sub_out_reduced;
      ts = launch_qwen4_mtp_w8a8_experts(
          {.x_int8 = rt.sub_in_i8,
           .x_scales = rt.sub_in_sc,
           .gate_up_i8 = mw.experts_gate_up_i8,
           .gate_up_scales = mw.experts_gate_up_scales,
           .down_i8 = mw.experts_down_i8,
           .down_scales = mw.experts_down_scales,
           .expert_offsets = rt.moe_ws.expert_offsets,
           .permuted_tok_ids = rt.moe_ws.permuted_tok_ids,
           .permuted_weights = rt.moe_ws.permuted_weights,
           .d_total_local_assignments = rt.d_total_local_assign,
           .out_bf16 = moe_dst,
           .ws = &rt.mtp_moe_ws,
           .num_tokens = T,
           .num_local_experts = e_local},
          s);
      if (!ts.is_ok())
        return ts;

      if (do_split_ar) {
        ts = rt.moe_comm->comm->all_reduce_push(
            rt.sub_out_local, static_cast<size_t>(T) * cfg.hidden_size,
            DType::BF16, rt.shard.moe_ep_rank, s);
        if (!ts.is_ok())
          return ts;
      }

      ts = launch_qwen4_shared_mlp(
          rt.sub_in_i8, rt.sub_in_sc, rt.sub_in_bf16,
          mw.moe_common.shared_gate_up, mw.moe_common.shared_down,
          mw.moe_common.shared_gate_w, rt.shared_out, rt.shared_gate_logit, T,
          rt.shared_ws, &rt.lin_ws, s);
      if (!ts.is_ok())
        return ts;

      if (do_split_ar) {
        ts = rt.moe_comm->comm->all_reduce_wait_reduce(
            rt.sub_out_local, nullptr, rt.sub_out_reduced,
            static_cast<size_t>(T) * cfg.hidden_size, DType::BF16,
            rt.shard.moe_ep_rank, s);
        if (!ts.is_ok())
          return ts;
      }

      ts = launch_mhc_post_inject(rt.mtp_hc, rt.sub_out_reduced, nullptr,
                                  rt.shared_out, rt.shared_gate_logit,
                                  rt.alpha_inj, T, cfg.hidden_size, s);
      if (!ts.is_ok())
        return ts;

      if (do_sample) {
        ts = run_lm_head_and_sample(rt, mw.final_mixer, rt.mtp_hc, 1, 0,
                                    temperature, /*use_draft_i4=*/true, cfg, s);
        if (!ts.is_ok())
          return ts;
        if (draft_prob_slot >= 0) {
          extract_draft_prob_kernel<<<1, 32, 0, s>>>(
              rt.pkt_rank0, rt.pkt_rank1, rt.d_accepted_tokens, temperature,
              rt.d_temperatures, rt.d_top_p, rt.d_top_k,
              rt.d_draft_probs + draft_prob_slot);
          EDGENG_CUDA_CHECK(cudaGetLastError());
        }
      }
      return Status::ok();
    };

    // Whole-Step Single CUDA Graph for B=1 MTP Draft (Pre + FullAttn + Tail),
    // serving both greedy and T>0 via device-side (d_temperatures, d_top_p,
    // d_top_k)!
    if (use_graph && dev_bkt != nullptr && dev_bkt->active && T == 1 &&
        do_sample) {
      const uint32_t vid = static_cast<uint32_t>(
          dev_bkt->bucket_key | (((hc_in == rt.last_hc) ? 0 : 1) << 12) |
          ((std::max(0, draft_prob_slot) & 7) << 13));
      const GraphKey gk =
          make_graph_key(StepKind::MtpDraft, Qwen4GraphTag::MtpSingleWhole, 1,
                         1, rt.active_slot_id, vid);
      return rt.graph_pool.launch_or_capture(
          gk, stream, [&](cudaStream_t cap_s) -> Status {
            auto ws = run_mtp_pre(cap_s);
            if (!ws.is_ok())
              return ws;
            ws = run_full_attn_sublayer(rt, mw.attn, rt.mtp_kv, mtp_kv_before,
                                        T, cfg, cap_s, dev_bkt);
            if (!ws.is_ok())
              return ws;
            return run_mtp_tail(cap_s);
          });
    }

    Status st;
    if (use_graph && T == 1 && do_sample) {
      const uint32_t vid = static_cast<uint32_t>(
          ((hc_in == rt.last_hc) ? 0 : 1) | (rt.active_slot_id << 4));
      const GraphKey gk = make_graph_key(
          StepKind::MtpDraft, Qwen4GraphTag::MtpSinglePre, 1, 1, 0, vid);
      st = rt.graph_pool.launch_or_capture(gk, stream, run_mtp_pre);
    } else {
      st = run_mtp_pre(stream);
    }
    if (!st.is_ok())
      return st;

    st = run_full_attn_sublayer(rt, mw.attn, rt.mtp_kv, mtp_kv_before, T, cfg,
                                stream, nullptr);
    if (!st.is_ok())
      return st;

    if (use_graph && T == 1 && do_sample) {
      const GraphKey gk =
          make_graph_key(StepKind::MtpDraft, Qwen4GraphTag::MtpSingleTail, 1, 1,
                         std::max(0, draft_prob_slot));
      return rt.graph_pool.launch_or_capture(gk, stream, run_mtp_tail);
    }
    return run_mtp_tail(stream);
  }

  // Commits `d_num_accept` (1..K+1) accepted tokens across Layer 1 PLE + all 30
  // GDN layers + updates `last_hc` from `hc_verify[*d_num_accept - 1]`.
  // 100% Graph-capturable!
  Status run_fast_commit_on_rank(RankRuntime &rt, int32_t verify_W,
                                 const Qwen4Config &cfg, cudaStream_t stream) {
    // 1. Layer 1 PLE conv state commit.
    if (host_tables.has_ple()) {
      auto st = launch_qwen4_ple_commit_conv_state(
          rt.ple_ws.gv_normed, rt.ple_conv_state, rt.d_num_accept, verify_W,
          stream);
      if (!st.is_ok())
        return st;
    }

    // 2. All 30 GDN layers: commit conv_state + commit FP32 delta-rule state!
    GdnConfig commit_cfg = rt.gdn_cfg;
    commit_cfg.qkv_row_stride =
        (2 * commit_cfg.num_k_heads + commit_cfg.num_v_heads) *
        commit_cfg.head_dim;
    commit_cfg.force_fp32_verify = false;

    const int32_t num_gdn = static_cast<int32_t>(rt.gdn_states.size());
    for (int32_t i = 0; i < num_gdn; ++i) {
      const auto &vb = rt.gdn_verify_buf[static_cast<size_t>(i)];
      auto st = launch_gdn_commit_conv_state(
          vb.qkv_raw, rt.gdn_convs[static_cast<size_t>(i)], rt.d_num_accept,
          commit_cfg, stream);
      if (!st.is_ok())
        return st;

      GdnWorkspace cws{};
      cws.q_f32 = vb.q_f32;
      cws.k_f32 = vb.k_f32;
      cws.v_f32 = vb.v_f32;
      cws.alpha_f32 = vb.alpha_f32;
      cws.beta_f32 = vb.beta_f32;
      cws.o_f32 = rt.gdn_ws.o_f32;
      st = launch_gdn_recurrence(
          cws, rt.gdn_states[static_cast<size_t>(i)], verify_W, rt.d_num_accept,
          /*write_state=*/true, /*write_output=*/false, commit_cfg, stream);
      if (!st.is_ok())
        return st;
    }

    // 3. Select `last_hc = hc_verify[*d_num_accept - 1]` on device.
    return launch_qwen4_select_row(rt.hc_verify, rt.last_hc, rt.d_num_accept, 0,
                                   cfg.hc_hidden_size(), stream);
  }

  // ==========================================================================
  // Multi-Slot Batched Execution Helpers (B = 2..4, total tokens T <= 8)
  // ==========================================================================
  Status run_full_attn_sublayer_batch(
      RankRuntime &rt, const Qwen4FullAttnLayerWeights &aw,
      const int32_t *slot_ids, const int32_t *kv_lens_before,
      const int32_t *tok_counts, int32_t B, int32_t T, bool is_mtp_layer,
      int32_t attn_idx, const Qwen4Config &cfg, cudaStream_t stream,
      const DevKvBucket *dev_bkt = nullptr) {
    const int32_t hq_l = rt.attn_cfg.num_q_heads;
    const int32_t hkv_l = rt.attn_cfg.num_kv_heads;
    const int32_t D = cfg.head_dim;
    const int32_t H = cfg.hidden_size;
    const int32_t qgkv_dim = rt.attn_cfg.q_row_stride;
    const int32_t q_off = 0;
    const int32_t gate_off = hq_l * D;
    const int32_t k_off = 2 * hq_l * D;
    const int32_t v_off = (2 * hq_l + hkv_l) * D;
    const bool use_dev = (dev_bkt != nullptr && dev_bkt->active);

    // 1. Batched W8A8 Q/Gate/K/V AND Indexer Q/K projections across ALL T toks!
    auto st = launch_int8_linear(rt.sub_in_i8, rt.sub_in_sc, rt.proj_buf,
                                 nullptr, T, aw.qgkv_proj, &rt.lin_ws, stream);
    if (!st.is_ok())
      return st;
    st = launch_int8_linear(rt.sub_in_i8, rt.sub_in_sc, rt.idx_qk_scratch,
                            nullptr, T, aw.index_qk_proj, &rt.lin_ws, stream);
    if (!st.is_ok())
      return st;

    // 2. Check if all B slots have uniform W and uniform dense/sparse regime ->
    //    TRUE batched 1-launch Indexer + Split-KV FlashDecode + Combine across
    //    all B slots in parallel on the unified physical KV pool!
    bool uniform_w = (B >= 2 && B <= 4 && tok_counts[0] > 0);
    const int32_t w0 = tok_counts[0];
    bool all_sparse = true;
    bool all_dense = true;
    int32_t max_total_kv = 0;
    for (int32_t b = 0; b < B; ++b) {
      if (tok_counts[b] != w0)
        uniform_w = false;
      const int32_t tkv = kv_lens_before[b] + tok_counts[b];
      max_total_kv = std::max(max_total_kv, tkv);
      const bool sp =
          use_dev ? dev_bkt->is_sparse[b] : (tkv > cfg.indexer_budget);
      all_sparse = all_sparse && sp;
      all_dense = all_dense && !sp;
    }

    if (uniform_w && (all_sparse || all_dense)) {
      SparseAttnBatchDesc bdesc{};
      bdesc.batch_size = B;
      bdesc.score_row_stride = rt.attn_ws.max_comp_blocks;
      for (int32_t b = 0; b < B; ++b) {
        const int32_t tok_off = b * w0;
        auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
        auto &cache = is_mtp_layer ? sl.mtp_kv
                                   : sl.attn_kv[static_cast<size_t>(attn_idx)];
        const int32_t kv_before = kv_lens_before[b];
        const int32_t *d_kv_b = use_dev ? (rt.d_kv_lens + b) : nullptr;
        const __nv_bfloat16 *p_b =
            rt.proj_buf + static_cast<size_t>(tok_off) * qgkv_dim;
        const int32_t *pos_b = rt.d_pos_ids + static_cast<size_t>(tok_off) * 3;
        const int32_t *slot_b = rt.d_slot_mapping + tok_off;
        int8_t *q_i8_b = rt.q_i8 + static_cast<size_t>(tok_off) * hq_l * D;
        float *q_sc_b = rt.q_sc + static_cast<size_t>(tok_off) * hq_l;
        int8_t *q_idx_b = rt.q_idx_i8 + static_cast<size_t>(tok_off) * 4 * 128;
        float *q_idx_sc_b = rt.q_idx_sc + static_cast<size_t>(tok_off) * 4;

        st = launch_qknorm_mrope_int8_kv_append({.q_in = p_b + q_off,
                                                 .k_in = p_b + k_off,
                                                 .v_in = p_b + v_off,
                                                 .q_norm_w = aw.q_norm_w,
                                                 .k_norm_w = aw.k_norm_w,
                                                 .pos_ids = pos_b,
                                                 .slot_mapping = slot_b,
                                                 .q_i8_out = q_i8_b,
                                                 .q_scales_out = q_sc_b,
                                                 .kv = &cache.kv,
                                                 .num_tokens = w0,
                                                 .cfg = &rt.attn_cfg},
                                                stream);
        if (!st.is_ok())
          return st;

        st = launch_qwen4_indexer_prep_from_proj(
            {.qk_proj_bf16 =
                 rt.idx_qk_scratch + static_cast<size_t>(tok_off) * 640,
             .q_ln_w = aw.idx_q_ln_w,
             .k_ln_w = aw.idx_k_ln_w,
             .pos_ids = pos_b,
             .kv_len_before = kv_before,
             .num_tokens = w0,
             .eps = cfg.rms_norm_eps,
             .rope_theta = cfg.rope_theta,
             .mrope_sec0 = cfg.mrope_section[0],
             .mrope_sec1 = cfg.mrope_section[1],
             .mrope_sec2 = cfg.mrope_section[2],
             .q_idx_i8 = q_idx_b,
             .q_idx_scales = q_idx_sc_b,
             .k_raw_cache = cache.k_raw_ring,
             .k_pos_cache = cache.k_pos_ring,
             .k_comp_i8 = cache.k_comp_i8,
             .k_comp_scale = cache.k_comp_scale,
             .d_kv_len_before = d_kv_b,
             .page_table = sl.d_page_table},
            stream);
        if (!st.is_ok())
          return st;

        bdesc.page_tables[b] = sl.d_page_table;
        bdesc.kv_lens[b] = kv_before + w0;
        bdesc.num_comp_blocks[b] = (kv_before + w0 + 3) / 4;
      }

      auto &sl0 = rt.slots[static_cast<size_t>(slot_ids[0])];
      auto &cache0 = is_mtp_layer ? sl0.mtp_kv
                                  : sl0.attn_kv[static_cast<size_t>(attn_idx)];
      const int32_t *d_kv_all = use_dev ? rt.d_kv_lens : nullptr;
      if (all_dense) {
        const int32_t kv_arg =
            use_dev ? dev_bkt->dense_kv_bucket : max_total_kv;
        st =
            launch_int8_kv_flash_decode_batch({.q_i8 = rt.q_i8,
                                               .q_scales = rt.q_sc,
                                               .q_gate = rt.proj_buf + gate_off,
                                               .kv = &cache0.kv,
                                               .batch = &bdesc,
                                               .kv_len_bucket = kv_arg,
                                               .tokens_per_slot = w0,
                                               .out_bf16 = rt.attn_out_bf16,
                                               .out_int8 = rt.attn_out_i8,
                                               .out_scales = rt.attn_out_sc,
                                               .ws = &rt.attn_ws,
                                               .cfg = &rt.attn_cfg,
                                               .d_kv_lens_before = d_kv_all},
                                              stream);
        if (!st.is_ok())
          return st;
      } else {
        const int32_t num_comp_bucket =
            use_dev ? dev_bkt->sparse_comp_bucket : ((max_total_kv + 3) / 4);
        const int32_t kv_arg =
            use_dev ? (dev_bkt->sparse_comp_bucket * 4) : max_total_kv;
        const int32_t top_k_blocks = cfg.indexer_budget / 4;
        const int32_t local_keep = 32;
        st = launch_indexer_topk_blocks_batch(
            {.q_idx_i8 = rt.q_idx_i8,
             .q_idx_scales = rt.q_idx_sc,
             .k_comp_i8 = cache0.k_comp_i8,
             .k_comp_scale = cache0.k_comp_scale,
             .tokens_per_slot = w0,
             .max_comp_blocks_bucket = num_comp_bucket,
             .top_k_blocks = top_k_blocks,
             .local_keep_blocks = local_keep,
             .batch = &bdesc,
             .ws = &rt.attn_ws,
             .cfg = &rt.attn_cfg,
             .d_kv_lens_before = d_kv_all},
            stream);
        if (!st.is_ok())
          return st;
        st = launch_int8_kv_flash_decode_batch(
            {.q_i8 = rt.q_i8,
             .q_scales = rt.q_sc,
             .q_gate = rt.proj_buf + gate_off,
             .kv = &cache0.kv,
             .batch = &bdesc,
             .kv_len_bucket = kv_arg,
             .selected_blocks = rt.attn_ws.selected_blocks,
             .num_selected_blocks = top_k_blocks,
             .tokens_per_slot = w0,
             .out_bf16 = rt.attn_out_bf16,
             .out_int8 = rt.attn_out_i8,
             .out_scales = rt.attn_out_sc,
             .ws = &rt.attn_ws,
             .cfg = &rt.attn_cfg,
             .d_kv_lens_before = d_kv_all},
            stream);
        if (!st.is_ok())
          return st;
      }
    } else {
      // Fallback per-sequence loop (mixed dense/sparse or variable tok_counts).
      int32_t tok_off = 0;
      for (int32_t b = 0; b < B; ++b) {
        const int32_t w_b = tok_counts[b];
        if (w_b <= 0)
          continue;
        auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
        auto &cache = is_mtp_layer ? sl.mtp_kv
                                   : sl.attn_kv[static_cast<size_t>(attn_idx)];
        const int32_t kv_before = kv_lens_before[b];
        const int32_t *d_kv_b = use_dev ? (rt.d_kv_lens + b) : nullptr;
        const __nv_bfloat16 *p_b =
            rt.proj_buf + static_cast<size_t>(tok_off) * qgkv_dim;
        const int32_t *pos_b = rt.d_pos_ids + static_cast<size_t>(tok_off) * 3;
        const int32_t *slot_b = rt.d_slot_mapping + tok_off;
        int8_t *q_i8_b = rt.q_i8 + static_cast<size_t>(tok_off) * hq_l * D;
        float *q_sc_b = rt.q_sc + static_cast<size_t>(tok_off) * hq_l;

        st = launch_qknorm_mrope_int8_kv_append({.q_in = p_b + q_off,
                                                 .k_in = p_b + k_off,
                                                 .v_in = p_b + v_off,
                                                 .q_norm_w = aw.q_norm_w,
                                                 .k_norm_w = aw.k_norm_w,
                                                 .pos_ids = pos_b,
                                                 .slot_mapping = slot_b,
                                                 .q_i8_out = q_i8_b,
                                                 .q_scales_out = q_sc_b,
                                                 .kv = &cache.kv,
                                                 .num_tokens = w_b,
                                                 .cfg = &rt.attn_cfg},
                                                stream);
        if (!st.is_ok())
          return st;

        st = launch_qwen4_indexer_prep_from_proj(
            {.qk_proj_bf16 =
                 rt.idx_qk_scratch + static_cast<size_t>(tok_off) * 640,
             .q_ln_w = aw.idx_q_ln_w,
             .k_ln_w = aw.idx_k_ln_w,
             .pos_ids = pos_b,
             .kv_len_before = kv_before,
             .num_tokens = w_b,
             .eps = cfg.rms_norm_eps,
             .rope_theta = cfg.rope_theta,
             .mrope_sec0 = cfg.mrope_section[0],
             .mrope_sec1 = cfg.mrope_section[1],
             .mrope_sec2 = cfg.mrope_section[2],
             .q_idx_i8 = rt.q_idx_i8,
             .q_idx_scales = rt.q_idx_sc,
             .k_raw_cache = cache.k_raw_ring,
             .k_pos_cache = cache.k_pos_ring,
             .k_comp_i8 = cache.k_comp_i8,
             .k_comp_scale = cache.k_comp_scale,
             .d_kv_len_before = d_kv_b,
             .page_table = sl.d_page_table},
            stream);
        if (!st.is_ok())
          return st;

        const int32_t total_kv = kv_before + w_b;
        __nv_bfloat16 *ao_bf =
            rt.attn_out_bf16 + static_cast<size_t>(tok_off) * H;
        int8_t *ao_i8 = rt.attn_out_i8 + static_cast<size_t>(tok_off) * H;
        float *ao_sc = rt.attn_out_sc + tok_off;
        const bool slot_sparse =
            use_dev ? dev_bkt->is_sparse[b] : (total_kv > cfg.indexer_budget);
        if (!slot_sparse) {
          const int32_t kv_arg = use_dev ? dev_bkt->dense_kv_bucket : total_kv;
          st = launch_int8_kv_flash_decode({.q_i8 = q_i8_b,
                                            .q_scales = q_sc_b,
                                            .q_gate = p_b + gate_off,
                                            .kv = &cache.kv,
                                            .page_table = sl.d_page_table,
                                            .kv_len = kv_arg,
                                            .num_tokens = w_b,
                                            .out_bf16 = ao_bf,
                                            .out_int8 = ao_i8,
                                            .out_scales = ao_sc,
                                            .ws = &rt.attn_ws,
                                            .cfg = &rt.attn_cfg,
                                            .d_kv_len_before = d_kv_b},
                                           stream);
        } else {
          const int32_t num_comp_blocks =
              use_dev ? dev_bkt->sparse_comp_bucket : ((total_kv + 3) / 4);
          const int32_t kv_arg =
              use_dev ? (dev_bkt->sparse_comp_bucket * 4) : total_kv;
          const int32_t top_k_blocks = cfg.indexer_budget / 4;
          const int32_t local_keep = 32;
          const bool shared = (w_b > 1);
          st = launch_indexer_topk_blocks({.q_idx_i8 = rt.q_idx_i8,
                                           .q_idx_scales = rt.q_idx_sc,
                                           .k_comp_i8 = cache.k_comp_i8,
                                           .k_comp_scale = cache.k_comp_scale,
                                           .num_tokens = w_b,
                                           .num_comp_blocks = num_comp_blocks,
                                           .top_k_blocks = top_k_blocks,
                                           .local_keep_blocks = local_keep,
                                           .ws = &rt.attn_ws,
                                           .cfg = &rt.attn_cfg,
                                           .shared_across_tokens = shared,
                                           .d_kv_len_before = d_kv_b,
                                           .page_table = sl.d_page_table},
                                          stream);
          if (!st.is_ok())
            return st;
          st = launch_int8_kv_flash_decode(
              {.q_i8 = q_i8_b,
               .q_scales = q_sc_b,
               .q_gate = p_b + gate_off,
               .kv = &cache.kv,
               .page_table = sl.d_page_table,
               .kv_len = kv_arg,
               .selected_blocks = rt.attn_ws.selected_blocks,
               .num_selected_blocks = top_k_blocks,
               .num_tokens = w_b,
               .out_bf16 = ao_bf,
               .out_int8 = ao_i8,
               .out_scales = ao_sc,
               .ws = &rt.attn_ws,
               .cfg = &rt.attn_cfg,
               .shared_selected_blocks = shared,
               .d_kv_len_before = d_kv_b},
              stream);
        }
        if (!st.is_ok())
          return st;
        tok_off += w_b;
      }
    }

    // 3. Batched o_proj + component-scoped boundary transition across ALL T!
    const bool do_ar =
        (rt.shard.attn_out_op == TransitionOp::AllReduce &&
         rt.attn_comm != nullptr && rt.attn_comm->comm != nullptr);
    __nv_bfloat16 *o_dst = do_ar ? rt.sub_out_local : rt.sub_out_reduced;
    st = launch_int8_linear(rt.attn_out_i8, rt.attn_out_sc, o_dst, nullptr, T,
                            aw.o_proj, &rt.lin_ws, stream);
    if (!st.is_ok())
      return st;
    if (do_ar) {
      st = rt.attn_comm->comm->all_reduce_sum(
          rt.sub_out_local, rt.sub_out_reduced, static_cast<size_t>(T) * H,
          DType::BF16, rt.shard.attn_tp_rank, stream);
    }
    return st;
  }

  Status run_gdn_sublayer_batch(RankRuntime &rt, const Qwen4GdnLayerWeights &gw,
                                int32_t gdn_idx, const int32_t *slot_ids,
                                int32_t B, int32_t W, bool update_state,
                                bool force_fp32_verify, const Qwen4Config &cfg,
                                cudaStream_t stream) {
    GdnConfig gcfg = rt.gdn_cfg;
    gcfg.force_fp32_verify = force_fp32_verify;
    const int32_t T = B * W;
    const int32_t dk_l = gcfg.num_k_heads * gcfg.head_dim;
    const int32_t dv_l = gcfg.num_v_heads * gcfg.head_dim;
    const int32_t dqkv_l = 2 * dk_l + dv_l;
    const int32_t z_off = dqkv_l;
    const int32_t a_off = dqkv_l + dv_l;
    const int32_t b_off = a_off + gcfg.num_v_heads;

    // 1. Batched W8A8 QKVZAB projection across ALL T = B*W tokens!
    auto st =
        launch_int8_linear(rt.sub_in_i8, rt.sub_in_sc, rt.proj_buf, nullptr, T,
                           gw.qkvzab_proj, &rt.lin_ws, stream);
    if (!st.is_ok())
      return st;

    // 2. Batched causal conv (with fused qkv_raw save) + batched delta-rule
    //    recurrence across ALL B slots in TWO launches instead of 3*B launches!
    GdnBatchSlots gslots;
    gslots.batch_size = B;
    for (int32_t b = 0; b < B; ++b) {
      auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
      gslots.conv_state[b] = sl.gdn_convs[static_cast<size_t>(gdn_idx)];
      gslots.state_s[b] = sl.gdn_states[static_cast<size_t>(gdn_idx)];
      gslots.o_f32[b] = rt.gdn_ws.o_f32 + static_cast<size_t>(b) * W * dv_l;
      if (!update_state) {
        auto &vb = sl.gdn_verify_buf[static_cast<size_t>(gdn_idx)];
        gslots.qkv_raw_save[b] = vb.qkv_raw;
        gslots.q_f32[b] = vb.q_f32;
        gslots.k_f32[b] = vb.k_f32;
        gslots.v_f32[b] = vb.v_f32;
        gslots.alpha_f32[b] = vb.alpha_f32;
        gslots.beta_f32[b] = vb.beta_f32;
      } else {
        gslots.qkv_raw_save[b] = nullptr;
        gslots.q_f32[b] = rt.gdn_ws.q_f32 + static_cast<size_t>(b) * W * dk_l;
        gslots.k_f32[b] = rt.gdn_ws.k_f32 + static_cast<size_t>(b) * W * dk_l;
        gslots.v_f32[b] = rt.gdn_ws.v_f32 + static_cast<size_t>(b) * W * dv_l;
        gslots.alpha_f32[b] =
            rt.gdn_ws.alpha_f32 + static_cast<size_t>(b) * W * gcfg.num_v_heads;
        gslots.beta_f32[b] =
            rt.gdn_ws.beta_f32 + static_cast<size_t>(b) * W * gcfg.num_v_heads;
      }
    }
    st = launch_gdn_conv_l2norm_gates_batch(
        rt.proj_buf, rt.proj_buf + a_off, rt.proj_buf + b_off, gslots,
        gw.conv1d_w, nullptr, gw.A_log, gw.dt_bias, W, nullptr, update_state,
        gcfg, stream);
    if (!st.is_ok())
      return st;

    st = launch_gdn_recurrence_batch(gslots, W, nullptr, update_state, true,
                                     gcfg, stream);
    if (!st.is_ok())
      return st;

    // 3. Batched RMSNorm*Sigmoid(z) + INT8 quant + out_proj + AllReduce!
    st = launch_gdn_rmsnorm_gated_quant(
        rt.gdn_ws.o_f32, rt.proj_buf + z_off, gw.norm_w, rt.attn_out_i8,
        rt.attn_out_sc, nullptr, T, gcfg, stream);
    if (!st.is_ok())
      return st;

    const bool do_ar = (rt.shard.gdn_out_op == TransitionOp::AllReduce &&
                        rt.gdn_comm != nullptr && rt.gdn_comm->comm != nullptr);
    __nv_bfloat16 *o_dst = do_ar ? rt.sub_out_local : rt.sub_out_reduced;
    st = launch_int8_linear(rt.attn_out_i8, rt.attn_out_sc, o_dst, nullptr, T,
                            gw.out_proj, &rt.lin_ws, stream);
    if (!st.is_ok())
      return st;
    if (do_ar) {
      st = rt.gdn_comm->comm->all_reduce_sum(
          rt.sub_out_local, rt.sub_out_reduced,
          static_cast<size_t>(T) * cfg.hidden_size, DType::BF16,
          rt.shard.gdn_tp_rank, stream);
    }
    return st;
  }

  Status run_main_layer_range_batch(
      RankRuntime &rt, int32_t l_begin, int32_t l_end, const int32_t *slot_ids,
      const int32_t *kv_lens_before, const int32_t *tok_counts, int32_t B,
      int32_t W, bool update_state, bool force_fp32_verify,
      bool &pending_mlp_inject, const Qwen4Config &cfg, cudaStream_t stream,
      const DevKvBucket *dev_bkt = nullptr) {
    const int32_t T = B * W;
    const int32_t H = cfg.hidden_size;
    const int32_t hc_dim = cfg.hc_hidden_size();
    for (int32_t l = l_begin; l < l_end; ++l) {
      const auto &lw = rt.weights.layers[static_cast<size_t>(l)];

      if (lw.ple.present) {
        if (pending_mlp_inject) {
          auto st = launch_mhc_post_inject(rt.x_hc, rt.sub_out_reduced, nullptr,
                                           rt.shared_out, rt.shared_gate_logit,
                                           rt.alpha_inj, T, H, stream);
          if (!st.is_ok())
            return st;
          pending_mlp_inject = false;
        }
        for (int32_t b = 0; b < B; ++b) {
          auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
          Qwen4PleWorkspace pws = rt.ple_ws;
          pws.gv_normed =
              rt.ple_ws.gv_normed + static_cast<size_t>(b) * W * hc_dim;
          auto st = launch_qwen4_ple_layer(
              {.x_hc = rt.x_hc + static_cast<size_t>(b) * W * hc_dim,
               .ple_emb_bf16 = rt.ple_emb_dev + static_cast<size_t>(b) * W * H,
               .key_proj = &lw.ple.key_proj,
               .value_proj = &lw.ple.value_proj,
               .norm_key_w = lw.ple.norm_key_w,
               .norm_query_w = lw.ple.norm_query_w,
               .norm_conv_w = lw.ple.norm_conv_w,
               .conv1d_w = lw.ple.conv1d_w,
               .ple_conv_state = sl.ple_conv_state,
               .num_tokens = W,
               .eps = cfg.rms_norm_eps,
               .update_conv_state = update_state,
               .ws = &pws,
               .lin_ws = &rt.lin_ws},
              stream);
          if (!st.is_ok())
            return st;
        }
      }

      auto st = launch_qwen4_gated_residual(
          {.x_hc = rt.x_hc,
           .prev_sub_out = pending_mlp_inject ? rt.sub_out_reduced : nullptr,
           .prev_shared_out = pending_mlp_inject ? rt.shared_out : nullptr,
           .prev_shared_gate_logit =
               pending_mlp_inject ? rt.shared_gate_logit : nullptr,
           .prev_alpha_inj = pending_mlp_inject ? rt.alpha_inj : nullptr,
           .hc_norm_w = lw.attn_hc.hc_norm_w,
           .block_inject_w = lw.attn_hc.block_inject_w,
           .down_w = &lw.attn_hc.down,
           .up_w = &lw.attn_hc.up,
           .out_bf16 = rt.sub_in_bf16,
           .out_int8 = rt.sub_in_i8,
           .out_scales = rt.sub_in_sc,
           .next_alpha_inj = rt.alpha_inj,
           .num_tokens = T,
           .eps = cfg.rms_norm_eps,
           .ws = &rt.hc_ws,
           .lin_ws = &rt.lin_ws},
          stream);
      if (!st.is_ok())
        return st;
      pending_mlp_inject = false;
      if (rt.dflash2.active) {
        const int32_t tap_idx = rt.dflash2.cfg.tap_index_for_layer(l);
        if (tap_idx >= 0) {
          st = launch_dflash2_pack_aux_tap(
              rt.sub_in_bf16, rt.dflash2.aux_hidden, T, tap_idx,
              rt.dflash2.cfg.num_taps(), cfg.hidden_size, stream);
          if (!st.is_ok())
            return st;
        }
      }

      if (lw.type == LayerType::LinearAttention) {
        st = run_gdn_sublayer_batch(rt, lw.gdn, lw.gdn_idx, slot_ids, B, W,
                                    update_state, force_fp32_verify, cfg,
                                    stream);
      } else {
        st = run_full_attn_sublayer_batch(
            rt, lw.attn, slot_ids, kv_lens_before, tok_counts, B, T,
            /*is_mtp_layer=*/false, lw.attn_idx, cfg, stream, dev_bkt);
      }
      if (!st.is_ok())
        return st;

      st = launch_qwen4_gated_residual(
          {.x_hc = rt.x_hc,
           .prev_sub_out = rt.sub_out_reduced,
           .prev_alpha_inj = rt.alpha_inj,
           .hc_norm_w = lw.mlp_hc.hc_norm_w,
           .block_inject_w = lw.mlp_hc.block_inject_w,
           .down_w = &lw.mlp_hc.down,
           .up_w = &lw.mlp_hc.up,
           .out_bf16 = rt.sub_in_bf16,
           .out_int8 = rt.sub_in_i8,
           .out_scales = rt.sub_in_sc,
           .next_alpha_inj = rt.alpha_inj,
           .num_tokens = T,
           .eps = cfg.rms_norm_eps,
           .ws = &rt.hc_ws,
           .lin_ws = &rt.lin_ws},
          stream);
      if (!st.is_ok())
        return st;

      st = run_nvfp4_moe_and_shared(rt, lw, T, cfg, stream);
      if (!st.is_ok())
        return st;
      pending_mlp_inject = true;
    }
    return Status::ok();
  }

  Status run_main_40_layers_batch(RankRuntime &rt, const int32_t *slot_ids,
                                  const int32_t *kv_lens_before, int32_t B,
                                  int32_t W, bool update_state,
                                  const Qwen4EngineConfig &ecfg,
                                  const Qwen4Config &cfg) {
    cudaStream_t stream = rt.stream.get();
    const int32_t T = B * W;
    const int32_t H = cfg.hidden_size;
    std::array<int32_t, kMaxBatchSlots> tok_counts{};
    int32_t slot_mask = 0;
    for (int32_t b = 0; b < B; ++b) {
      tok_counts[static_cast<size_t>(b)] = W;
      slot_mask |= ((slot_ids[b] & 3) << (2 * b));
    }

    auto st = launch_qwen4_init_hc(rt.embed_dev, rt.x_hc, T, H, stream);
    if (!st.is_ok())
      return st;

    const bool use_graph = ecfg.use_cuda_graph && (T <= kMaxExchangeTokens);
    bool pending_mlp_inject = false;
    const int32_t n_layers = cfg.num_hidden_layers;

    int32_t l = 0;
    while (l < n_layers) {
      if (cfg.layer_types[static_cast<size_t>(l)] == LayerType::FullAttention) {
        const auto &lw = rt.weights.layers[static_cast<size_t>(l)];
        st = launch_qwen4_gated_residual(
            {.x_hc = rt.x_hc,
             .prev_sub_out = pending_mlp_inject ? rt.sub_out_reduced : nullptr,
             .prev_shared_out = pending_mlp_inject ? rt.shared_out : nullptr,
             .prev_shared_gate_logit =
                 pending_mlp_inject ? rt.shared_gate_logit : nullptr,
             .prev_alpha_inj = pending_mlp_inject ? rt.alpha_inj : nullptr,
             .hc_norm_w = lw.attn_hc.hc_norm_w,
             .block_inject_w = lw.attn_hc.block_inject_w,
             .down_w = &lw.attn_hc.down,
             .up_w = &lw.attn_hc.up,
             .out_bf16 = rt.sub_in_bf16,
             .out_int8 = rt.sub_in_i8,
             .out_scales = rt.sub_in_sc,
             .next_alpha_inj = rt.alpha_inj,
             .num_tokens = T,
             .eps = cfg.rms_norm_eps,
             .ws = &rt.hc_ws,
             .lin_ws = &rt.lin_ws},
            stream);
        if (!st.is_ok())
          return st;
        pending_mlp_inject = false;
        if (rt.dflash2.active) {
          const int32_t tap_idx = rt.dflash2.cfg.tap_index_for_layer(l);
          if (tap_idx >= 0) {
            st = launch_dflash2_pack_aux_tap(
                rt.sub_in_bf16, rt.dflash2.aux_hidden, T, tap_idx,
                rt.dflash2.cfg.num_taps(), cfg.hidden_size, stream);
            if (!st.is_ok())
              return st;
          }
        }

        st = run_full_attn_sublayer_batch(
            rt, lw.attn, slot_ids, kv_lens_before, tok_counts.data(), B, T,
            /*is_mtp_layer=*/false, lw.attn_idx, cfg, stream);
        if (!st.is_ok())
          return st;

        auto run_moe_half = [&](cudaStream_t s) -> Status {
          auto ms = launch_qwen4_gated_residual(
              {.x_hc = rt.x_hc,
               .prev_sub_out = rt.sub_out_reduced,
               .prev_alpha_inj = rt.alpha_inj,
               .hc_norm_w = lw.mlp_hc.hc_norm_w,
               .block_inject_w = lw.mlp_hc.block_inject_w,
               .down_w = &lw.mlp_hc.down,
               .up_w = &lw.mlp_hc.up,
               .out_bf16 = rt.sub_in_bf16,
               .out_int8 = rt.sub_in_i8,
               .out_scales = rt.sub_in_sc,
               .next_alpha_inj = rt.alpha_inj,
               .num_tokens = T,
               .eps = cfg.rms_norm_eps,
               .ws = &rt.hc_ws,
               .lin_ws = &rt.lin_ws},
              s);
          if (!ms.is_ok())
            return ms;
          ms = run_nvfp4_moe_and_shared(rt, lw, T, cfg, s);
          if (!ms.is_ok())
            return ms;
          if (l == n_layers - 1) {
            ms = launch_mhc_post_inject(rt.x_hc, rt.sub_out_reduced, nullptr,
                                        rt.shared_out, rt.shared_gate_logit,
                                        rt.alpha_inj, T, H, s);
          }
          return ms;
        };
        if (use_graph) {
          const GraphKey gk = make_graph_key(StepKind::DecodeVerify,
                                             Qwen4GraphTag::MoeHalf, 1, T, l);
          st = rt.graph_pool.launch_or_capture(gk, stream, run_moe_half);
        } else {
          st = run_moe_half(stream);
        }
        if (!st.is_ok())
          return st;
        pending_mlp_inject = (l != n_layers - 1);
        ++l;
      } else {
        int32_t r = l;
        while (r < n_layers && cfg.layer_types[static_cast<size_t>(r)] ==
                                   LayerType::LinearAttention) {
          ++r;
        }
        if (use_graph) {
          const uint32_t vid = static_cast<uint32_t>(
              slot_mask | ((B & 7) << 8) |
              (pending_mlp_inject ? (1 << 11) : 0) |
              (ecfg.force_fp32_gdn_verify ? (1 << 12) : 0));
          const GraphKey gk = make_graph_key(
              update_state ? StepKind::DecodeVerify : StepKind::MtpDraft,
              Qwen4GraphTag::BatchGdnSegment, B, T, l, vid);
          const bool init_pending = pending_mlp_inject;
          st = rt.graph_pool.launch_or_capture(
              gk, stream, [&](cudaStream_t cap_s) -> Status {
                bool p_flag = init_pending;
                return run_main_layer_range_batch(
                    rt, l, r, slot_ids, kv_lens_before, tok_counts.data(), B, W,
                    update_state, ecfg.force_fp32_gdn_verify, p_flag, cfg,
                    cap_s);
              });
          if (!st.is_ok())
            return st;
          pending_mlp_inject = true;
        } else {
          st = run_main_layer_range_batch(rt, l, r, slot_ids, kv_lens_before,
                                          tok_counts.data(), B, W, update_state,
                                          ecfg.force_fp32_gdn_verify,
                                          pending_mlp_inject, cfg, stream);
          if (!st.is_ok())
            return st;
        }
        l = r;
      }
    }
    if (pending_mlp_inject) {
      st = launch_mhc_post_inject(rt.x_hc, rt.sub_out_reduced, nullptr,
                                  rt.shared_out, rt.shared_gate_logit,
                                  rt.alpha_inj, T, H, stream);
      if (!st.is_ok())
        return st;
    }
    return Status::ok();
  }

  // Batched 1-layer MTP execution across B slots with per-slot `tok_counts[b]`.
  Status run_mtp_layer_batch(RankRuntime &rt, const __nv_bfloat16 *embed_in,
                             const __nv_bfloat16 *hc_in,
                             const int32_t *slot_ids,
                             const int32_t *mtp_kv_before,
                             const int32_t *tok_counts, int32_t B, int32_t T,
                             bool do_sample, const float *temps,
                             int32_t draft_step, int32_t K_total,
                             bool use_graph, const Qwen4Config &cfg,
                             const DevKvBucket *dev_bkt = nullptr) {
    cudaStream_t stream = rt.stream.get();
    const auto &mw = rt.weights.mtp;
    const bool do_split_ar =
        (rt.shard.moe_out_op == TransitionOp::SplitPushOverlapWait &&
         rt.moe_comm != nullptr && rt.moe_comm->comm != nullptr);
    const int32_t e_local = rt.shard.expert_count;
    const int32_t hc_dim = cfg.hc_hidden_size();

    int32_t slot_mask = 0;
    for (int32_t b = 0; b < B; ++b) {
      slot_mask |= ((slot_ids[b] & 3) << (2 * b));
    }

    auto run_pre = [&](cudaStream_t s) -> Status {
      auto ps = launch_qwen4_mtp_input_fuse(
          embed_in, hc_in, mw.pre_fc_norm_emb_w, mw.pre_fc_norm_hid_w,
          mw.fc_embedding, mw.fc_hidden, rt.mtp_hc, T, cfg.rms_norm_eps,
          rt.mtp_fuse_ws, &rt.lin_ws, s);
      if (!ps.is_ok())
        return ps;
      return launch_qwen4_gated_residual(
          {.x_hc = rt.mtp_hc,
           .hc_norm_w = mw.attn_hc.hc_norm_w,
           .block_inject_w = mw.attn_hc.block_inject_w,
           .down_w = &mw.attn_hc.down,
           .up_w = &mw.attn_hc.up,
           .out_bf16 = rt.sub_in_bf16,
           .out_int8 = rt.sub_in_i8,
           .out_scales = rt.sub_in_sc,
           .next_alpha_inj = rt.alpha_inj,
           .num_tokens = T,
           .eps = cfg.rms_norm_eps,
           .ws = &rt.hc_ws,
           .lin_ws = &rt.lin_ws},
          s);
    };

    auto run_tail = [&](cudaStream_t s) -> Status {
      auto ts = launch_qwen4_gated_residual(
          {.x_hc = rt.mtp_hc,
           .prev_sub_out = rt.sub_out_reduced,
           .prev_alpha_inj = rt.alpha_inj,
           .hc_norm_w = mw.mlp_hc.hc_norm_w,
           .block_inject_w = mw.mlp_hc.block_inject_w,
           .down_w = &mw.mlp_hc.down,
           .up_w = &mw.mlp_hc.up,
           .out_bf16 = rt.sub_in_bf16,
           .out_int8 = rt.sub_in_i8,
           .out_scales = rt.sub_in_sc,
           .next_alpha_inj = rt.alpha_inj,
           .num_tokens = T,
           .eps = cfg.rms_norm_eps,
           .ws = &rt.hc_ws,
           .lin_ws = &rt.lin_ws},
          s);
      if (!ts.is_ok())
        return ts;

      ts = launch_moe_router_slice_permute(
          rt.sub_in_bf16, mw.moe_common.router_w, T, cfg.hidden_size,
          cfg.num_experts, rt.shard.expert_begin, e_local, cfg.norm_topk_prob,
          rt.moe_ws.expert_offsets, rt.moe_ws.permuted_tok_ids,
          rt.moe_ws.permuted_weights, rt.d_total_local_assign, rt.router_ws, s);
      if (!ts.is_ok())
        return ts;

      __nv_bfloat16 *moe_dst =
          do_split_ar ? rt.sub_out_local : rt.sub_out_reduced;
      ts = launch_qwen4_mtp_w8a8_experts(
          {.x_int8 = rt.sub_in_i8,
           .x_scales = rt.sub_in_sc,
           .gate_up_i8 = mw.experts_gate_up_i8,
           .gate_up_scales = mw.experts_gate_up_scales,
           .down_i8 = mw.experts_down_i8,
           .down_scales = mw.experts_down_scales,
           .expert_offsets = rt.moe_ws.expert_offsets,
           .permuted_tok_ids = rt.moe_ws.permuted_tok_ids,
           .permuted_weights = rt.moe_ws.permuted_weights,
           .d_total_local_assignments = rt.d_total_local_assign,
           .out_bf16 = moe_dst,
           .ws = &rt.mtp_moe_ws,
           .num_tokens = T,
           .num_local_experts = e_local},
          s);
      if (!ts.is_ok())
        return ts;

      if (do_split_ar) {
        ts = rt.moe_comm->comm->all_reduce_push(
            rt.sub_out_local, static_cast<size_t>(T) * cfg.hidden_size,
            DType::BF16, rt.shard.moe_ep_rank, s);
        if (!ts.is_ok())
          return ts;
      }

      ts = launch_qwen4_shared_mlp(
          rt.sub_in_i8, rt.sub_in_sc, rt.sub_in_bf16,
          mw.moe_common.shared_gate_up, mw.moe_common.shared_down,
          mw.moe_common.shared_gate_w, rt.shared_out, rt.shared_gate_logit, T,
          rt.shared_ws, &rt.lin_ws, s);
      if (!ts.is_ok())
        return ts;

      if (do_split_ar) {
        ts = rt.moe_comm->comm->all_reduce_wait_reduce(
            rt.sub_out_local, nullptr, rt.sub_out_reduced,
            static_cast<size_t>(T) * cfg.hidden_size, DType::BF16,
            rt.shard.moe_ep_rank, s);
        if (!ts.is_ok())
          return ts;
      }

      ts = launch_mhc_post_inject(rt.mtp_hc, rt.sub_out_reduced, nullptr,
                                  rt.shared_out, rt.shared_gate_logit,
                                  rt.alpha_inj, T, cfg.hidden_size, s);
      if (!ts.is_ok())
        return ts;

      if (do_sample) {
        for (int32_t b = 0; b < B; ++b) {
          auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(
              sl.mtp_hc_save, rt.mtp_hc + static_cast<size_t>(b) * hc_dim,
              static_cast<size_t>(hc_dim) * sizeof(__nv_bfloat16),
              cudaMemcpyDeviceToDevice, s));
        }

        ts = launch_qwen4_gated_residual({.x_hc = rt.mtp_hc,
                                          .hc_norm_w = mw.final_mixer.hc_norm_w,
                                          .down_w = &mw.final_mixer.down,
                                          .up_w = &mw.final_mixer.up,
                                          .out_bf16 = rt.sub_in_bf16,
                                          .out_int8 = rt.sub_in_i8,
                                          .out_scales = rt.sub_in_sc,
                                          .num_tokens = B,
                                          .eps = cfg.rms_norm_eps,
                                          .ws = &rt.hc_ws,
                                          .lin_ws = &rt.lin_ws},
                                         s);
        if (!ts.is_ok())
          return ts;
        if (rt.weights.lm_head_draft_i4.w_q4 && B >= 1 && B <= 4) {
          ts = launch_qwen4_int4_g64_gemv(rt.sub_in_i8, rt.sub_in_sc,
                                          rt.lm_logits,
                                          rt.weights.lm_head_draft_i4, s, B);
        } else {
          ts =
              launch_int8_linear(rt.sub_in_i8, rt.sub_in_sc, rt.lm_logits,
                                 nullptr, B, rt.weights.lm_head, &rt.lin_ws, s);
        }
        if (!ts.is_ok())
          return ts;
        ts = launch_tp2_local_topk(
            rt.lm_logits, nullptr, rt.weights.vocab_start, B,
            rt.weights.vocab_local, rt.local_pkts, rt.topk_ws, s);
        if (!ts.is_ok())
          return ts;
        if (rt.shard.lm_out_op == TransitionOp::TpTopKPacket) {
          ts = pkt_exchange.exchange(rt.local_pkts, rt.pkt_rank0, rt.pkt_rank1,
                                     B, rt.shard.lm_tp_rank, s);
        } else {
          ts = pkt_exchange.exchange_local_only(rt.local_pkts, rt.pkt_rank0,
                                                rt.pkt_rank1, B, s);
        }
        if (!ts.is_ok())
          return ts;

        for (int32_t b = 0; b < B; ++b) {
          Tp2MtpSampleOptions sopts;
          sopts.d_temperature = rt.d_temperatures + b;
          sopts.d_top_p = rt.d_top_p + b;
          sopts.d_top_k = rt.d_top_k + b;
          sopts.rand_u_resample = rt.d_rand_u_res + b;
          ts = launch_tp2_merge_and_mtp_sample(
              rt.pkt_rank0 + b, rt.pkt_rank1 + b, nullptr, nullptr,
              rt.d_rand_u + b, 0, temps[b], cfg.eos_token_id,
              rt.d_accepted_tokens + b, rt.d_num_accept + b, rt.d_stop_flag + b,
              sopts, s);
          if (!ts.is_ok())
            return ts;
          extract_draft_prob_kernel<<<1, 32, 0, s>>>(
              rt.pkt_rank0 + b, rt.pkt_rank1 + b, rt.d_accepted_tokens + b,
              temps[b], rt.d_temperatures + b, rt.d_top_p + b, rt.d_top_k + b,
              rt.d_draft_probs + b * K_total + draft_step);
          EDGENG_CUDA_CHECK(cudaGetLastError());
        }
      }
      return Status::ok();
    };

    // Whole-Step Single CUDA Graph for Batched MTP Draft (Pack+Pre+Attn+Tail),
    // serving both greedy and T>0 via device-side sampling buffers!
    if (use_graph && dev_bkt != nullptr && dev_bkt->active && do_sample) {
      const GraphKey gk = make_graph_key(
          StepKind::MtpDraft, Qwen4GraphTag::BatchMtpWhole, B, T,
          ((K_total & 7) << 3) | (draft_step & 7),
          static_cast<uint32_t>(slot_mask | (dev_bkt->bucket_key << 8)));
      return rt.graph_pool.launch_or_capture(
          gk, stream, [&](cudaStream_t cap_s) -> Status {
            for (int32_t b = 0; b < B; ++b) {
              const auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
              const __nv_bfloat16 *src =
                  (draft_step == 0) ? sl.last_hc : sl.mtp_hc_save;
              EDGENG_CUDA_CHECK(cudaMemcpyAsync(
                  rt.batch_hc_in + static_cast<size_t>(b) * hc_dim, src,
                  static_cast<size_t>(hc_dim) * sizeof(__nv_bfloat16),
                  cudaMemcpyDeviceToDevice, cap_s));
            }
            auto ws = run_pre(cap_s);
            if (!ws.is_ok())
              return ws;
            ws = run_full_attn_sublayer_batch(
                rt, mw.attn, slot_ids, mtp_kv_before, tok_counts, B, T,
                /*is_mtp_layer=*/true, 0, cfg, cap_s, dev_bkt);
            if (!ws.is_ok())
              return ws;
            return run_tail(cap_s);
          });
    }

    if (do_sample) {
      for (int32_t b = 0; b < B; ++b) {
        const auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
        const __nv_bfloat16 *src =
            (draft_step == 0) ? sl.last_hc : sl.mtp_hc_save;
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(
            rt.batch_hc_in + static_cast<size_t>(b) * hc_dim, src,
            static_cast<size_t>(hc_dim) * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream));
      }
    }

    Status st;
    if (use_graph && do_sample) {
      const GraphKey gk =
          make_graph_key(StepKind::MtpDraft, Qwen4GraphTag::BatchMtpPre, B, T);
      st = rt.graph_pool.launch_or_capture(gk, stream, run_pre);
    } else {
      st = run_pre(stream);
    }
    if (!st.is_ok())
      return st;

    st = run_full_attn_sublayer_batch(rt, mw.attn, slot_ids, mtp_kv_before,
                                      tok_counts, B, T, /*is_mtp_layer=*/true,
                                      0, cfg, stream, nullptr);
    if (!st.is_ok())
      return st;

    if (use_graph && do_sample) {
      const uint32_t vid = static_cast<uint32_t>(
          slot_mask | ((draft_step & 7) << 8) | ((K_total & 7) << 11));
      const GraphKey gk = make_graph_key(
          StepKind::MtpDraft, Qwen4GraphTag::BatchMtpTail, B, T, 0, vid);
      return rt.graph_pool.launch_or_capture(gk, stream, run_tail);
    }
    return run_tail(stream);
  }

  // Batched KV-only MTP path (used by fused Phase-2 Verify Catch-Up across B
  // slots!). Skips Attention/o_proj/AllReduce/MoE/SharedMLP completely.
  Status run_mtp_kv_only_batch(RankRuntime &rt, const __nv_bfloat16 *embed_in,
                               const __nv_bfloat16 *hc_in,
                               const int32_t *slot_ids,
                               const int32_t *kv_lens_before, int32_t B,
                               int32_t K, int32_t W, const Qwen4Config &cfg,
                               cudaStream_t stream,
                               const int32_t *d_kv_lens = nullptr,
                               const int32_t *d_valid_accept = nullptr,
                               int32_t pos_offset = 0) {
    const int32_t T = B * K;
    if (T <= 0)
      return Status::ok();
    const auto &mw = rt.weights.mtp;
    const int32_t hq_l = rt.attn_cfg.num_q_heads;
    const int32_t hkv_l = rt.attn_cfg.num_kv_heads;
    const int32_t D = cfg.head_dim;
    const int32_t qgkv_dim = rt.attn_cfg.q_row_stride;
    const int32_t q_off = 0;
    const int32_t k_off = 2 * hq_l * D;
    const int32_t v_off = (2 * hq_l + hkv_l) * D;

    auto st = launch_qwen4_mtp_input_fuse(
        embed_in, hc_in, mw.pre_fc_norm_emb_w, mw.pre_fc_norm_hid_w,
        mw.fc_embedding, mw.fc_hidden, rt.mtp_hc, T, cfg.rms_norm_eps,
        rt.mtp_fuse_ws, &rt.lin_ws, stream);
    if (!st.is_ok())
      return st;
    st = launch_qwen4_gated_residual(
        {.x_hc = rt.mtp_hc,
         .hc_norm_w = mw.attn_hc.hc_norm_w,
         .block_inject_w = mw.attn_hc.block_inject_w,
         .down_w = &mw.attn_hc.down,
         .up_w = &mw.attn_hc.up,
         .out_bf16 = rt.sub_in_bf16,
         .out_int8 = rt.sub_in_i8,
         .out_scales = rt.sub_in_sc,
         .num_tokens = T,
         .eps = cfg.rms_norm_eps,
         .ws = &rt.hc_ws,
         .lin_ws = &rt.lin_ws},
        stream);
    if (!st.is_ok())
      return st;
    st = launch_int8_linear(rt.sub_in_i8, rt.sub_in_sc, rt.proj_buf, nullptr, T,
                            mw.attn.qgkv_proj, &rt.lin_ws, stream);
    if (!st.is_ok())
      return st;
    st = launch_int8_linear(rt.sub_in_i8, rt.sub_in_sc, rt.idx_qk_scratch,
                            nullptr, T, mw.attn.index_qk_proj, &rt.lin_ws,
                            stream);
    if (!st.is_ok())
      return st;

    for (int32_t b = 0; b < B; ++b) {
      auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
      const __nv_bfloat16 *p_b =
          rt.proj_buf + static_cast<size_t>(b * K) * qgkv_dim;
      const int32_t *pos_b = rt.d_pos_ids + static_cast<size_t>(b * W) * 3;
      const int32_t *slot_b = rt.d_slot_mapping + b * W;
      const int32_t *d_kv_b =
          (d_kv_lens != nullptr) ? (d_kv_lens + b) : nullptr;
      const int32_t *d_acc_b =
          (d_valid_accept != nullptr) ? (d_valid_accept + b) : nullptr;

      st = launch_qknorm_mrope_int8_kv_append({.q_in = p_b + q_off,
                                               .k_in = p_b + k_off,
                                               .v_in = p_b + v_off,
                                               .q_norm_w = mw.attn.q_norm_w,
                                               .k_norm_w = mw.attn.k_norm_w,
                                               .pos_ids = pos_b,
                                               .slot_mapping = slot_b,
                                               .q_i8_out = rt.q_i8,
                                               .q_scales_out = rt.q_sc,
                                               .kv = &sl.mtp_kv.kv,
                                               .num_tokens = K,
                                               .cfg = &rt.attn_cfg,
                                               .kv_only = true,
                                               .d_valid_accept = d_acc_b,
                                               .pos_stride = W,
                                               .pos_offset = pos_offset},
                                              stream);
      if (!st.is_ok())
        return st;
      st = launch_qwen4_indexer_prep_from_proj(
          {.qk_proj_bf16 = rt.idx_qk_scratch + static_cast<size_t>(b * K) * 640,
           .q_ln_w = mw.attn.idx_q_ln_w,
           .k_ln_w = mw.attn.idx_k_ln_w,
           .pos_ids = pos_b,
           .kv_len_before = kv_lens_before[b],
           .num_tokens = K,
           .eps = cfg.rms_norm_eps,
           .rope_theta = cfg.rope_theta,
           .mrope_sec0 = cfg.mrope_section[0],
           .mrope_sec1 = cfg.mrope_section[1],
           .mrope_sec2 = cfg.mrope_section[2],
           .q_idx_i8 = rt.q_idx_i8,
           .q_idx_scales = rt.q_idx_sc,
           .k_raw_cache = sl.mtp_kv.k_raw_ring,
           .k_pos_cache = sl.mtp_kv.k_pos_ring,
           .k_comp_i8 = sl.mtp_kv.k_comp_i8,
           .k_comp_scale = sl.mtp_kv.k_comp_scale,
           .d_kv_len_before = d_kv_b,
           .page_table = sl.d_page_table,
           .kv_only = true,
           .d_valid_accept = d_acc_b,
           .pos_stride = W,
           .pos_offset = pos_offset},
          stream);
      if (!st.is_ok())
        return st;
    }
    return Status::ok();
  }

  // Capturable single-step Batched MTP Draft body on an explicit stream `s`.
  Status run_mtp_draft_step_batch_on_stream(
      RankRuntime &rt, const __nv_bfloat16 *embed_in, const int32_t *slot_ids,
      const int32_t *mtp_kv_before, const int32_t *tok_counts, int32_t B,
      const float *temps, int32_t draft_step, int32_t K_total,
      const Qwen4Config &cfg, cudaStream_t s, const DevKvBucket *dev_bkt) {
    const auto &mw = rt.weights.mtp;
    const bool do_split_ar =
        (rt.shard.moe_out_op == TransitionOp::SplitPushOverlapWait &&
         rt.moe_comm != nullptr && rt.moe_comm->comm != nullptr);
    const int32_t e_local = rt.shard.expert_count;
    const int32_t hc_dim = cfg.hc_hidden_size();

    for (int32_t b = 0; b < B; ++b) {
      const auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
      const __nv_bfloat16 *src =
          (draft_step == 0) ? sl.last_hc : sl.mtp_hc_save;
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.batch_hc_in + static_cast<size_t>(b) * hc_dim, src,
                          static_cast<size_t>(hc_dim) * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToDevice, s));
    }
    auto st = launch_qwen4_mtp_input_fuse(
        embed_in, rt.batch_hc_in, mw.pre_fc_norm_emb_w, mw.pre_fc_norm_hid_w,
        mw.fc_embedding, mw.fc_hidden, rt.mtp_hc, B, cfg.rms_norm_eps,
        rt.mtp_fuse_ws, &rt.lin_ws, s);
    if (!st.is_ok())
      return st;
    st = launch_qwen4_gated_residual(
        {.x_hc = rt.mtp_hc,
         .hc_norm_w = mw.attn_hc.hc_norm_w,
         .block_inject_w = mw.attn_hc.block_inject_w,
         .down_w = &mw.attn_hc.down,
         .up_w = &mw.attn_hc.up,
         .out_bf16 = rt.sub_in_bf16,
         .out_int8 = rt.sub_in_i8,
         .out_scales = rt.sub_in_sc,
         .next_alpha_inj = rt.alpha_inj,
         .num_tokens = B,
         .eps = cfg.rms_norm_eps,
         .ws = &rt.hc_ws,
         .lin_ws = &rt.lin_ws},
        s);
    if (!st.is_ok())
      return st;
    st = run_full_attn_sublayer_batch(rt, mw.attn, slot_ids, mtp_kv_before,
                                      tok_counts, B, B, /*is_mtp_layer=*/true,
                                      0, cfg, s, dev_bkt);
    if (!st.is_ok())
      return st;
    st =
        launch_qwen4_gated_residual({.x_hc = rt.mtp_hc,
                                     .prev_sub_out = rt.sub_out_reduced,
                                     .prev_alpha_inj = rt.alpha_inj,
                                     .hc_norm_w = mw.mlp_hc.hc_norm_w,
                                     .block_inject_w = mw.mlp_hc.block_inject_w,
                                     .down_w = &mw.mlp_hc.down,
                                     .up_w = &mw.mlp_hc.up,
                                     .out_bf16 = rt.sub_in_bf16,
                                     .out_int8 = rt.sub_in_i8,
                                     .out_scales = rt.sub_in_sc,
                                     .next_alpha_inj = rt.alpha_inj,
                                     .num_tokens = B,
                                     .eps = cfg.rms_norm_eps,
                                     .ws = &rt.hc_ws,
                                     .lin_ws = &rt.lin_ws},
                                    s);
    if (!st.is_ok())
      return st;
    st = launch_moe_router_slice_permute(
        rt.sub_in_bf16, mw.moe_common.router_w, B, cfg.hidden_size,
        cfg.num_experts, rt.shard.expert_begin, e_local, cfg.norm_topk_prob,
        rt.moe_ws.expert_offsets, rt.moe_ws.permuted_tok_ids,
        rt.moe_ws.permuted_weights, rt.d_total_local_assign, rt.router_ws, s);
    if (!st.is_ok())
      return st;
    __nv_bfloat16 *moe_dst =
        do_split_ar ? rt.sub_out_local : rt.sub_out_reduced;
    st = launch_qwen4_mtp_w8a8_experts(
        {.x_int8 = rt.sub_in_i8,
         .x_scales = rt.sub_in_sc,
         .gate_up_i8 = mw.experts_gate_up_i8,
         .gate_up_scales = mw.experts_gate_up_scales,
         .down_i8 = mw.experts_down_i8,
         .down_scales = mw.experts_down_scales,
         .expert_offsets = rt.moe_ws.expert_offsets,
         .permuted_tok_ids = rt.moe_ws.permuted_tok_ids,
         .permuted_weights = rt.moe_ws.permuted_weights,
         .d_total_local_assignments = rt.d_total_local_assign,
         .out_bf16 = moe_dst,
         .ws = &rt.mtp_moe_ws,
         .num_tokens = B,
         .num_local_experts = e_local},
        s);
    if (!st.is_ok())
      return st;
    if (do_split_ar) {
      st = rt.moe_comm->comm->all_reduce_push(
          rt.sub_out_local, static_cast<size_t>(B) * cfg.hidden_size,
          DType::BF16, rt.shard.moe_ep_rank, s);
      if (!st.is_ok())
        return st;
    }
    st = launch_qwen4_shared_mlp(
        rt.sub_in_i8, rt.sub_in_sc, rt.sub_in_bf16,
        mw.moe_common.shared_gate_up, mw.moe_common.shared_down,
        mw.moe_common.shared_gate_w, rt.shared_out, rt.shared_gate_logit, B,
        rt.shared_ws, &rt.lin_ws, s);
    if (!st.is_ok())
      return st;
    if (do_split_ar) {
      st = rt.moe_comm->comm->all_reduce_wait_reduce(
          rt.sub_out_local, nullptr, rt.sub_out_reduced,
          static_cast<size_t>(B) * cfg.hidden_size, DType::BF16,
          rt.shard.moe_ep_rank, s);
      if (!st.is_ok())
        return st;
    }
    st = launch_mhc_post_inject(rt.mtp_hc, rt.sub_out_reduced, nullptr,
                                rt.shared_out, rt.shared_gate_logit,
                                rt.alpha_inj, B, cfg.hidden_size, s);
    if (!st.is_ok())
      return st;

    for (int32_t b = 0; b < B; ++b) {
      auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(
          sl.mtp_hc_save, rt.mtp_hc + static_cast<size_t>(b) * hc_dim,
          static_cast<size_t>(hc_dim) * sizeof(__nv_bfloat16),
          cudaMemcpyDeviceToDevice, s));
    }
    st = launch_qwen4_gated_residual({.x_hc = rt.mtp_hc,
                                      .hc_norm_w = mw.final_mixer.hc_norm_w,
                                      .down_w = &mw.final_mixer.down,
                                      .up_w = &mw.final_mixer.up,
                                      .out_bf16 = rt.sub_in_bf16,
                                      .out_int8 = rt.sub_in_i8,
                                      .out_scales = rt.sub_in_sc,
                                      .num_tokens = B,
                                      .eps = cfg.rms_norm_eps,
                                      .ws = &rt.hc_ws,
                                      .lin_ws = &rt.lin_ws},
                                     s);
    if (!st.is_ok())
      return st;
    if (rt.weights.lm_head_draft_i4.w_q4 && B >= 1 && B <= 4) {
      st = launch_qwen4_int4_g64_gemv(rt.sub_in_i8, rt.sub_in_sc, rt.lm_logits,
                                      rt.weights.lm_head_draft_i4, s, B);
    } else {
      st = launch_int8_linear(rt.sub_in_i8, rt.sub_in_sc, rt.lm_logits, nullptr,
                              B, rt.weights.lm_head, &rt.lin_ws, s);
    }
    if (!st.is_ok())
      return st;
    st = launch_tp2_local_topk(rt.lm_logits, nullptr, rt.weights.vocab_start, B,
                               rt.weights.vocab_local, rt.local_pkts,
                               rt.topk_ws, s);
    if (!st.is_ok())
      return st;
    if (rt.shard.lm_out_op == TransitionOp::TpTopKPacket) {
      st = pkt_exchange.exchange(rt.local_pkts, rt.pkt_rank0, rt.pkt_rank1, B,
                                 rt.shard.lm_tp_rank, s);
    } else {
      st = pkt_exchange.exchange_local_only(rt.local_pkts, rt.pkt_rank0,
                                            rt.pkt_rank1, B, s);
    }
    if (!st.is_ok())
      return st;
    for (int32_t b = 0; b < B; ++b) {
      Tp2MtpSampleOptions sopts;
      sopts.d_temperature = rt.d_temperatures + b;
      sopts.d_top_p = rt.d_top_p + b;
      sopts.d_top_k = rt.d_top_k + b;
      sopts.rand_u_resample = rt.d_rand_u_res + draft_step * B + b;
      st = launch_tp2_merge_and_mtp_sample(
          rt.pkt_rank0 + b, rt.pkt_rank1 + b, nullptr, nullptr,
          rt.d_rand_u + draft_step * B + b, 0, temps[b], cfg.eos_token_id,
          rt.d_accepted_tokens + b, rt.d_num_accept + b, rt.d_stop_flag + b,
          sopts, s);
      if (!st.is_ok())
        return st;
      extract_draft_prob_kernel<<<1, 32, 0, s>>>(
          rt.pkt_rank0 + b, rt.pkt_rank1 + b, rt.d_accepted_tokens + b,
          temps[b], rt.d_temperatures + b, rt.d_top_p + b, rt.d_top_k + b,
          rt.d_draft_probs + b * K_total + draft_step);
      EDGENG_CUDA_CHECK(cudaGetLastError());
    }
    return Status::ok();
  }

  // Batched 30L GDN + Layer 1 PLE Fast Commit across all B slots (cuts
  // 240 serialized GDN commit kernels down to 60 full-GPU batched launches!).
  Status run_fast_commit_batch(RankRuntime &rt, const int32_t *slot_ids,
                               int32_t B, int32_t verify_W,
                               const Qwen4Config &cfg, cudaStream_t stream) {
    const int32_t hc_dim = cfg.hc_hidden_size();

    if (host_tables.has_ple()) {
      for (int32_t b = 0; b < B; ++b) {
        auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
        auto st = launch_qwen4_ple_commit_conv_state(
            rt.ple_ws.gv_normed + static_cast<size_t>(b) * verify_W * hc_dim,
            sl.ple_conv_state, rt.d_num_accept + b, verify_W, stream);
        if (!st.is_ok())
          return st;
      }
    }

    GdnConfig commit_cfg = rt.gdn_cfg;
    commit_cfg.qkv_row_stride =
        (2 * commit_cfg.num_k_heads + commit_cfg.num_v_heads) *
        commit_cfg.head_dim;
    commit_cfg.force_fp32_verify = false;

    const int32_t num_gdn = static_cast<int32_t>(rt.slots[0].gdn_states.size());
    for (int32_t i = 0; i < num_gdn; ++i) {
      GdnBatchSlots gslots;
      gslots.batch_size = B;
      for (int32_t b = 0; b < B; ++b) {
        auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
        const auto &vb = sl.gdn_verify_buf[static_cast<size_t>(i)];
        gslots.conv_state[b] = sl.gdn_convs[static_cast<size_t>(i)];
        gslots.qkv_raw_save[b] = vb.qkv_raw;
        gslots.state_s[b] = sl.gdn_states[static_cast<size_t>(i)];
        gslots.q_f32[b] = vb.q_f32;
        gslots.k_f32[b] = vb.k_f32;
        gslots.v_f32[b] = vb.v_f32;
        gslots.alpha_f32[b] = vb.alpha_f32;
        gslots.beta_f32[b] = vb.beta_f32;
        gslots.o_f32[b] = rt.gdn_ws.o_f32;
      }
      auto st = launch_gdn_commit_conv_state_batch(gslots, rt.d_num_accept,
                                                   commit_cfg, stream);
      if (!st.is_ok())
        return st;
      st = launch_gdn_recurrence_batch(gslots, verify_W, rt.d_num_accept,
                                       /*write_state=*/true,
                                       /*write_output=*/false, commit_cfg,
                                       stream);
      if (!st.is_ok())
        return st;
    }

    for (int32_t b = 0; b < B; ++b) {
      auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
      auto st = launch_qwen4_select_row(
          rt.hc_verify + static_cast<size_t>(b) * verify_W * hc_dim, sl.last_hc,
          rt.d_num_accept + b, 0, hc_dim, stream);
      if (!st.is_ok())
        return st;
    }
    return Status::ok();
  }
};

// ============================================================================
// Public Qwen4DualGpuEngine Methods
// ============================================================================
Qwen4DualGpuEngine::Qwen4DualGpuEngine() = default;

Qwen4DualGpuEngine::~Qwen4DualGpuEngine() {
  if (impl_) {
    impl_->workers.stop();
    impl_->ranks.clear();
    impl_->pkt_exchange.release();
    comm_groups_.release();
    impl_.reset();
  }
}

Status Qwen4DualGpuEngine::init(const Qwen4EngineConfig &cfg) {
  eng_cfg_ = cfg;
  mem_plan_ = Qwen4MemoryPlan{};
  parallel_plan_ = Qwen4ResolvedParallelPlan{};
  comm_groups_.release();
  if (eng_cfg_.device_ids.empty() || eng_cfg_.device_ids.size() > 2) {
    return Status::error(-1, "Qwen4DualGpuEngine supports 1 or 2 GPUs");
  }
  eng_cfg_.max_mtp_k =
      std::clamp(eng_cfg_.max_mtp_k, 0, kMaxExchangeTokens - 1);
  eng_cfg_.max_batch_slots =
      std::clamp(eng_cfg_.max_batch_slots, 1, kMaxBatchSlots);
  slots_.assign(static_cast<size_t>(eng_cfg_.max_batch_slots), HostSeqSlot{});

  auto st = load_qwen4_config(eng_cfg_.model_dir, model_cfg_);
  if (!st.is_ok())
    return st;

  impl_ = std::make_unique<Impl>();

  // 1. Open safetensors archive (zero-copy mmap), probe DeviceMesh, and load
  //    optional vision / DFlash2 configs before compiling ParallelPlan.
  st = impl_->archive.open_dir(eng_cfg_.model_dir);
  if (!st.is_ok())
    return st;

  st = DeviceMesh::probe(eng_cfg_.device_ids, device_mesh_);
  if (!st.is_ok())
    return st;

  use_dflash2_ = false;
  if (eng_cfg_.enable_mtp && !eng_cfg_.draft_model_dir.empty()) {
    st = load_dflash2_config(eng_cfg_.draft_model_dir, dflash_cfg_);
    if (!st.is_ok())
      return st;
    st = impl_->dflash_archive.open_dir(eng_cfg_.draft_model_dir);
    if (!st.is_ok())
      return st;
    st = impl_->dflash_codebooks.load(impl_->dflash_archive, dflash_cfg_);
    if (!st.is_ok())
      return st;
    use_dflash2_ = true;
  }

  const bool has_vis_weights =
      eng_cfg_.enable_vision &&
      impl_->archive.has("model.visual.patch_embed.proj.weight");
  if (has_vis_weights) {
    st = load_qwen4_vision_config(eng_cfg_.model_dir, vision_cfg_);
    if (!st.is_ok())
      return st;
  }
  const bool want_builtin_mtp = !use_dflash2_ && eng_cfg_.enable_mtp &&
                                impl_->archive.has("mtp.fc_embedding.weight");

  // 1b. Compile declarative ParallelPlan -> per-rank RankShardDesc (single
  //     source of truth for weights, comm subgroups, vision stages, and KV).
  st = Qwen4ParallelPlanner::resolve(
      device_mesh_, model_cfg_, has_vis_weights ? &vision_cfg_ : nullptr,
      use_dflash2_ ? &dflash_cfg_ : nullptr, has_vis_weights, want_builtin_mtp,
      use_dflash2_, eng_cfg_.parallel_plan, parallel_plan_);
  if (!st.is_ok())
    return st;
  std::fprintf(stderr, "[EdgeNG] Parallel Plan: %s\n",
               parallel_plan_.summary.c_str());

  st = impl_->host_tables.bind(impl_->archive, model_cfg_);
  if (!st.is_ok())
    return st;

  // Pin & UVA-map embed_tokens (~970 MiB) when embed_mode == HostUva so GPUs
  // read draft embeddings directly over PCIe inside Whole-Draft CUDA Graphs.
  if (parallel_plan_.ranks[0].embed_mode == ParallelMode::HostUva &&
      impl_->host_tables.embed_bf16_data() != nullptr) {
    const size_t emb_elems = static_cast<size_t>(model_cfg_.vocab_size) *
                             static_cast<size_t>(model_cfg_.hidden_size);
    if (impl_->h_embed_uva
            .allocate(emb_elems, cudaHostAllocMapped | cudaHostAllocPortable)
            .is_ok()) {
      std::memcpy(impl_->h_embed_uva.data(),
                  impl_->host_tables.embed_bf16_data(),
                  impl_->h_embed_uva.bytes());
      impl_->host_tables.set_embed_bf16_override(impl_->h_embed_uva.data());
    } else {
      cudaGetLastError();
      impl_->h_embed_uva.reset();
    }
  }

  // 2. Materialize deduplicated per-component CommGroups via SPI registry &
  //    optional LMHead TopK packet exchange.
  const int world_size = parallel_plan_.world_size();
  if (CommFactoryRegistry::instance().list_backends().empty()) {
    CommFactoryRegistry::instance().register_backend(
        "pcie_dual", comm::create_pcie_dual_communicator);
  }
  constexpr size_t kCommBufBytes = 32ULL * 1024 * 1024;
  struct RankCommBindings {
    const CommGroup *gdn = nullptr;
    const CommGroup *attn = nullptr;
    const CommGroup *moe = nullptr;
    const CommGroup *lm = nullptr;
    const CommGroup *dflash = nullptr;
  };
  std::vector<RankCommBindings> comm_bindings(static_cast<size_t>(world_size));
  for (int r = 0; r < world_size; ++r) {
    const auto &desc = parallel_plan_.ranks[static_cast<size_t>(r)];
    auto &cb = comm_bindings[static_cast<size_t>(r)];
    st = comm_groups_.get_or_create(desc.gdn_group_ranks, device_mesh_,
                                    kCommBufBytes, eng_cfg_.force_host_shm,
                                    cb.gdn);
    if (!st.is_ok())
      return st;
    st = comm_groups_.get_or_create(desc.attn_group_ranks, device_mesh_,
                                    kCommBufBytes, eng_cfg_.force_host_shm,
                                    cb.attn);
    if (!st.is_ok())
      return st;
    st = comm_groups_.get_or_create(desc.moe_group_ranks, device_mesh_,
                                    kCommBufBytes, eng_cfg_.force_host_shm,
                                    cb.moe);
    if (!st.is_ok())
      return st;
    st = comm_groups_.get_or_create(desc.lm_group_ranks, device_mesh_,
                                    kCommBufBytes, eng_cfg_.force_host_shm,
                                    cb.lm);
    if (!st.is_ok())
      return st;
    if (use_dflash2_) {
      st = comm_groups_.get_or_create(desc.dflash_group_ranks, device_mesh_,
                                      kCommBufBytes, eng_cfg_.force_host_shm,
                                      cb.dflash);
      if (!st.is_ok())
        return st;
    }
  }

  if (parallel_plan_.ranks[0].lm_out_op == TransitionOp::TpTopKPacket) {
    std::vector<int> lm_devs;
    for (int32_t mr : parallel_plan_.ranks[0].lm_group_ranks) {
      lm_devs.push_back(device_mesh_.device_id(mr));
    }
    st = impl_->pkt_exchange.init(lm_devs);
    if (!st.is_ok())
      return st;
  } else {
    st = impl_->pkt_exchange.init({eng_cfg_.device_ids[0]});
    if (!st.is_ok())
      return st;
  }

  // 3. Start 1-thread-per-GPU worker pool.
  st = impl_->workers.start(eng_cfg_.device_ids);
  if (!st.is_ok())
    return st;

  // 4. Phase 1: Parallel weight loading + repacking + fixed compute scratch
  //    strictly driven by each rank's compiled `Qwen4RankShardDesc`.
  impl_->ranks.resize(static_cast<size_t>(world_size));
  st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto rt = std::make_unique<RankRuntime>();
    rt->rank = rank;
    rt->device_id = dev_id;
    rt->shard = parallel_plan_.ranks[static_cast<size_t>(rank)];
    rt->gdn_comm = comm_bindings[static_cast<size_t>(rank)].gdn;
    rt->attn_comm = comm_bindings[static_cast<size_t>(rank)].attn;
    rt->moe_comm = comm_bindings[static_cast<size_t>(rank)].moe;
    rt->lm_comm = comm_bindings[static_cast<size_t>(rank)].lm;
    rt->dflash_comm = comm_bindings[static_cast<size_t>(rank)].dflash;

    EDGENG_TRY(rt->stream.create(dev_id));
    const size_t rank_weight_bytes =
        (eng_cfg_.weight_arena_bytes > 0)
            ? eng_cfg_.weight_arena_bytes
            : Qwen4ParallelPlanner::estimate_rank_weight_arena_bytes(
                  model_cfg_, use_dflash2_ ? &dflash_cfg_ : nullptr, rt->shard,
                  want_builtin_mtp, use_dflash2_,
                  eng_cfg_.dflash2_bf16_backbone);
    EDGENG_TRY(rt->weight_arena.init(dev_id, rank_weight_bytes));

    EDGENG_TRY(load_qwen4_rank_weights(
        impl_->archive, model_cfg_, rt->shard, rt->weight_arena, rt->weights,
        rt->stream.get(), /*load_builtin_mtp=*/want_builtin_mtp));

    if (use_dflash2_) {
      EDGENG_TRY(load_dflash2_rank_weights(
          impl_->dflash_archive, dflash_cfg_, rt->shard.dflash_tp_rank,
          rt->shard.dflash_tp_size, dev_id, eng_cfg_.dflash2_bf16_backbone,
          rt->weight_arena, rt->dflash2.weights, rt->stream.get()));
    }

    EDGENG_TRY(impl_->init_rank_fixed_scratch(*rt, model_cfg_, eng_cfg_));

    if (use_dflash2_) {
      EDGENG_TRY(rt->dflash2.init_runtime(
          dflash_cfg_, dev_id, rt->shard.dflash_tp_rank,
          rt->shard.dflash_tp_size, eng_cfg_.max_batch_slots,
          eng_cfg_.max_chunk_tokens, eng_cfg_.dflash2_bf16_backbone,
          eng_cfg_.dflash2_int4_lm_head, rt->scratch_arena, rt->stream.get()));
    }

    if (impl_->h_embed_uva) {
      uint16_t *dev_emb = nullptr;
      EDGENG_TRY(impl_->h_embed_uva.device_ptr(dev_id, dev_emb));
      rt->d_embed_uva = dev_emb;
    }

    impl_->ranks[static_cast<size_t>(rank)] = std::move(rt);
    return Status::ok();
  });
  if (!st.is_ok())
    return st;

  has_builtin_mtp_ = !use_dflash2_ && eng_cfg_.enable_mtp &&
                     impl_->ranks[0]->weights.mtp.present;
  has_mtp_ = use_dflash2_ || has_builtin_mtp_;
  if (use_dflash2_) {
    const int32_t df_tp = parallel_plan_.ranks[0].dflash_tp_size;
    std::fprintf(
        stderr,
        "[EdgeNG] DFlash2 Draft Enabled: layers=%d block_size=%d "
        "sliding_window=%d backbone=%s lm_head=%s taps=%d "
        "ring_kv=%.1f MiB/slot/GPU codebooks=HostUVA\n",
        dflash_cfg_.num_hidden_layers, dflash_cfg_.block_size,
        dflash_cfg_.sliding_window,
        eng_cfg_.dflash2_bf16_backbone ? "BF16" : "W8A8",
        eng_cfg_.dflash2_int4_lm_head ? "INT4-G64" : "W8A8",
        dflash_cfg_.num_taps(),
        static_cast<double>(dflash2_slot_kv_bytes(dflash_cfg_, df_tp)) /
            (1024.0 * 1024.0));
  }
  has_vision_ = false;
  if (parallel_plan_.vision.enabled) {
    st = impl_->vision_encoder.init_stages(impl_->archive, vision_cfg_,
                                           parallel_plan_.vision.stages,
                                           /*max_patches=*/6400);
    if (!st.is_ok())
      return st;
    has_vision_ = impl_->vision_encoder.is_initialized();
  }

  // 5. Real GPU VRAM probe & Two-Phase KV Pool / Auto max_seq_len planning.
  const size_t runtime_headroom =
      eng_cfg_.use_cuda_graph ? (512ULL * 1024 * 1024) : (192ULL * 1024 * 1024);
  size_t min_total_vram = SIZE_MAX;
  size_t min_target_vram = SIZE_MAX;
  size_t max_fixed_used = 0;
  size_t gpu_kv_budget = SIZE_MAX;

  for (int r = 0; r < world_size; ++r) {
    const int dev_id = eng_cfg_.device_ids[static_cast<size_t>(r)];
    CudaDeviceGuard guard(dev_id);
    size_t free_b = 0;
    size_t total_b = 0;
    EDGENG_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const size_t used_b = total_b - free_b;

    size_t target_b = 0;
    if (static_cast<size_t>(r) < eng_cfg_.max_vram_bytes_per_gpu.size() &&
        eng_cfg_.max_vram_bytes_per_gpu[static_cast<size_t>(r)] > 0) {
      target_b = std::min(
          total_b, eng_cfg_.max_vram_bytes_per_gpu[static_cast<size_t>(r)]);
    } else if (eng_cfg_.max_vram_bytes > 0) {
      target_b = std::min(total_b, eng_cfg_.max_vram_bytes);
    } else {
      const float util =
          std::clamp(eng_cfg_.gpu_memory_utilization, 0.10f, 0.98f);
      target_b = static_cast<size_t>(static_cast<double>(total_b) * util);
    }

    min_total_vram = std::min(min_total_vram, total_b);
    min_target_vram = std::min(min_target_vram, target_b);
    max_fixed_used = std::max(max_fixed_used, used_b);

    if (target_b <= used_b + runtime_headroom) {
      char msg[320];
      std::snprintf(
          msg, sizeof(msg),
          "GPU %d VRAM budget %.2f GiB is insufficient after loading fixed "
          "weights/ViT/scratch (%.2f GiB used + %.2f GiB runtime headroom). "
          "Raise --max-vram / --gpu-memory-utilization or disable vision.",
          dev_id, static_cast<double>(target_b) / (1024.0 * 1024.0 * 1024.0),
          static_cast<double>(used_b) / (1024.0 * 1024.0 * 1024.0),
          static_cast<double>(runtime_headroom) / (1024.0 * 1024.0 * 1024.0));
      return Status::error(-1, msg);
    }
    const size_t budget_from_target = target_b - used_b - runtime_headroom;
    const size_t budget_from_free =
        (free_b > runtime_headroom) ? (free_b - runtime_headroom) : 0;
    gpu_kv_budget =
        std::min(gpu_kv_budget, std::min(budget_from_target, budget_from_free));
  }

  // Exact per-slot & per-page memory math matching `init_rank_kv_pool` and
  // `Qwen4PrefixCache::init_multi_slot`, derived from `RankShardDesc`.
  const int32_t num_slots = eng_cfg_.max_batch_slots;
  const auto &shard0 = parallel_plan_.ranks[0];
  const int32_t hk_l = shard0.gdn_k_head_count;
  const int32_t hv_l = shard0.gdn_v_head_count;
  const int32_t dqkv_l = (2 * hk_l + hv_l) * model_cfg_.linear_key_head_dim;
  const int32_t hkv_l = shard0.attn_kv_head_count;
  const int32_t hc_dim = model_cfg_.hc_hidden_size();

  int32_t num_gdn = 0;
  int32_t num_attn = 0;
  for (auto lt : model_cfg_.layer_types) {
    if (lt == LayerType::LinearAttention)
      ++num_gdn;
    else
      ++num_attn;
  }
  const int32_t total_kv_layers = num_attn + (has_builtin_mtp_ ? 1 : 0);

  const size_t gdn_per_slot =
      static_cast<size_t>(num_gdn) *
          (static_cast<size_t>(hv_l) * 128 * 128 * sizeof(float) +
           static_cast<size_t>(dqkv_l) * 3 * sizeof(__nv_bfloat16) +
           static_cast<size_t>(kMaxExchangeTokens) * dqkv_l *
               sizeof(__nv_bfloat16) +
           static_cast<size_t>(kMaxExchangeTokens) * (2 * hk_l + hv_l) * 128 *
               sizeof(float) +
           static_cast<size_t>(kMaxExchangeTokens) * 2 * hv_l * sizeof(float) +
           4096ULL) +
      static_cast<size_t>(hc_dim) * (model_cfg_.ple_conv_state_len() + 2) *
          sizeof(__nv_bfloat16);

  const size_t fixed_ring_per_slot =
      static_cast<size_t>(total_kv_layers) *
      (static_cast<size_t>(kRawIndexerRing) *
           (128 * sizeof(float) + 3 * sizeof(int32_t)) +
       1024ULL);

  // One physical 16-token KV page across all `total_kv_layers` (shared by ALL
  // active batch slots and GPU prefix cache!).
  const size_t shared_kv_bytes_per_page =
      static_cast<size_t>(total_kv_layers) *
      (static_cast<size_t>(hkv_l) * kKvPageSize *
           (2ULL * model_cfg_.head_dim + 2ULL * sizeof(float)) +
       4ULL * (128ULL + sizeof(float)));

  const size_t raw_layer_page =
      static_cast<size_t>(hkv_l) * kKvPageSize *
          (2ULL * model_cfg_.head_dim + 2ULL * sizeof(float)) +
      4ULL * (128ULL + sizeof(float));
  const size_t layer_page_aligned = (raw_layer_page + 63ULL) & ~63ULL;
  const size_t prefix_kv_page_bytes =
      static_cast<size_t>(total_kv_layers) * layer_page_aligned;

  // Per-snapshot GDN recurrent + conv + PLE + last_hc + rings + 1 tail page
  // (+ fixed 5 MiB DFlash2 sliding KV ring when DFlash2 is enabled).
  const size_t dflash2_ring_bytes =
      use_dflash2_ ? dflash2_slot_kv_bytes(dflash_cfg_, shard0.dflash_tp_size)
                   : 0ULL;
  const size_t raw_rec_snap =
      static_cast<size_t>(num_gdn) *
          (static_cast<size_t>(hv_l) * 128 * 128 * sizeof(float) +
           static_cast<size_t>(dqkv_l) * 3 * sizeof(__nv_bfloat16)) +
      (2ULL * 4 * 2048 * 2) + (4ULL * 2048 * 2) +
      static_cast<size_t>(total_kv_layers) * 3ULL *
          (128ULL * sizeof(float) + 3ULL * sizeof(int32_t)) +
      prefix_kv_page_bytes;
  const size_t rec_dflash2_off = (raw_rec_snap + 255ULL) & ~255ULL;
  const size_t prefix_rec_snap_bytes =
      (rec_dflash2_off + dflash2_ring_bytes + 255ULL) & ~255ULL;

  // Tier-2 Pinned Host RAM KV Pool sizing (independent of GPU max_seq_len!).
  int32_t plan_host_snaps = 0;
  int32_t plan_host_kv_pages = 0;
  if (eng_cfg_.enable_prefix_cache) {
    size_t host_budget_total = 0;
    const size_t avail_host = probe_host_mem_info().avail_bytes;
    if (eng_cfg_.host_kv_cache_bytes == 0) {
      host_budget_total = 0;
    } else if (eng_cfg_.host_kv_cache_bytes > 0) {
      host_budget_total = static_cast<size_t>(eng_cfg_.host_kv_cache_bytes);
      constexpr size_t kMinOsHeadroom = 2ULL * 1024 * 1024 * 1024;
      if (avail_host > 0 && host_budget_total + kMinOsHeadroom > avail_host) {
        char msg[256];
        std::snprintf(
            msg, sizeof(msg),
            "Requested --host-kv-cache-size=%.2f GiB exceeds available Host "
            "RAM (%.2f GiB MemAvailable, need >= 2.00 GiB OS headroom).",
            static_cast<double>(host_budget_total) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(avail_host) / (1024.0 * 1024.0 * 1024.0));
        return Status::error(-1, msg);
      }
    } else {
      // Auto mode: reserve 22 GiB for Host PLE/embed tables + 8 GiB OS margin.
      constexpr size_t kHostReserve = 30ULL * 1024 * 1024 * 1024;
      if (avail_host > kHostReserve + 512ULL * 1024 * 1024) {
        const size_t spare = avail_host - kHostReserve;
        host_budget_total =
            std::min<size_t>(spare / 4, 8ULL * 1024 * 1024 * 1024);
      }
    }

    const size_t host_budget_per_rank =
        host_budget_total / static_cast<size_t>(world_size);
    if (host_budget_per_rank >= prefix_rec_snap_bytes) {
      const int32_t max_h_snaps =
          static_cast<int32_t>(host_budget_per_rank / prefix_rec_snap_bytes);
      if (eng_cfg_.prefix_cache_host_entries > 0) {
        plan_host_snaps =
            std::min(eng_cfg_.prefix_cache_host_entries, max_h_snaps);
      } else {
        const int32_t target_h_snaps = static_cast<int32_t>(
            (host_budget_per_rank / 4) / prefix_rec_snap_bytes);
        plan_host_snaps =
            std::clamp(target_h_snaps, 1, std::min(128, max_h_snaps));
      }
      const size_t rem_h_pages_b =
          host_budget_per_rank -
          static_cast<size_t>(plan_host_snaps) * prefix_rec_snap_bytes;
      const int32_t max_h_pages =
          static_cast<int32_t>(rem_h_pages_b / prefix_kv_page_bytes);
      if (eng_cfg_.prefix_cache_host_kv_pages > 0) {
        plan_host_kv_pages =
            std::min(eng_cfg_.prefix_cache_host_kv_pages, max_h_pages);
      } else {
        plan_host_kv_pages = max_h_pages;
      }
    }
  }

  // Per-slot page tables & shared indexer score workspace sized for the model's
  // full logical context window (e.g. 1M tokens -> 1 MiB page tables + 8 MiB).
  const int32_t max_logical_pages =
      (model_cfg_.max_position_embeddings + kKvPageSize - 1) / kKvPageSize;
  const size_t active_fixed_bytes =
      static_cast<size_t>(num_slots) *
          (gdn_per_slot + fixed_ring_per_slot +
           static_cast<size_t>(max_logical_pages) * sizeof(int32_t) + 4096ULL) +
      static_cast<size_t>(kMaxExchangeTokens) *
          static_cast<size_t>(max_logical_pages) * 4ULL * sizeof(float) +
      static_cast<size_t>(total_kv_layers) * 4096ULL + 8ULL * 1024 * 1024;

  // Small fixed GPU GDN snapshot reservation (default 8 snapshots ~= 247 MiB;
  // GPU KV pages themselves are 100% unified with active requests!).
  const size_t host_stage_gpu_bytes =
      (plan_host_kv_pages > 0) ? (64ULL * prefix_kv_page_bytes + 4096ULL) : 0;
  int32_t plan_gpu_snaps = 0;
  size_t gpu_snap_reserved = 0;
  if (eng_cfg_.enable_prefix_cache &&
      gpu_kv_budget > active_fixed_bytes + host_stage_gpu_bytes +
                          prefix_rec_snap_bytes + 2ULL * 1024 * 1024) {
    const size_t spare_for_snaps = gpu_kv_budget - active_fixed_bytes -
                                   host_stage_gpu_bytes - 2ULL * 1024 * 1024;
    const int32_t max_fit_snaps =
        static_cast<int32_t>(spare_for_snaps / prefix_rec_snap_bytes);
    if (eng_cfg_.prefix_cache_gpu_entries > 0) {
      plan_gpu_snaps =
          std::min(eng_cfg_.prefix_cache_gpu_entries, max_fit_snaps);
    } else {
      // Reserve up to 8 hot GDN snapshots (~247 MiB), or ~6% of KV budget if
      // VRAM is tight, leaving ~94%+ of VRAM for the unified physical KV pool.
      const int32_t auto_snaps =
          static_cast<int32_t>((spare_for_snaps / 16) / prefix_rec_snap_bytes);
      plan_gpu_snaps = std::clamp(auto_snaps, 1, std::min(8, max_fit_snaps));
    }
    gpu_snap_reserved =
        static_cast<size_t>(plan_gpu_snaps) * prefix_rec_snap_bytes +
        host_stage_gpu_bytes + 2ULL * 1024 * 1024;
  }

  if (gpu_kv_budget <= active_fixed_bytes + gpu_snap_reserved +
                           16ULL * shared_kv_bytes_per_page) {
    char msg[320];
    std::snprintf(
        msg, sizeof(msg),
        "Available GPU KV budget (%.2f GiB/GPU) cannot hold per-slot GDN "
        "states for max_batch_size=%d (%.2f GiB) plus minimum 256-token KV "
        "pool. Raise --max-vram or reduce --max-batch-size.",
        static_cast<double>(gpu_kv_budget) / (1024.0 * 1024.0 * 1024.0),
        num_slots,
        static_cast<double>(active_fixed_bytes + gpu_snap_reserved) /
            (1024.0 * 1024.0 * 1024.0));
    return Status::error(-1, msg);
  }

  // 100% of remaining GPU VRAM becomes ONE unified physical KV page pool shared
  // across ALL active batch slots and cached prefixes!
  const size_t avail_for_kv_pages =
      gpu_kv_budget - active_fixed_bytes - gpu_snap_reserved;
  int32_t total_gpu_pages =
      static_cast<int32_t>(avail_for_kv_pages / shared_kv_bytes_per_page);
  if (eng_cfg_.max_gpu_kv_pages_override > 0) {
    total_gpu_pages =
        std::min(total_gpu_pages, eng_cfg_.max_gpu_kv_pages_override);
  }
  const int32_t max_supported_tokens =
      std::min(model_cfg_.max_position_embeddings,
               ((total_gpu_pages * kKvPageSize) / 256) * 256);

  const bool auto_max_seq = (eng_cfg_.max_seq_len <= 0);
  int32_t effective_max_seq = 0;

  if (!auto_max_seq) {
    if (eng_cfg_.max_seq_len > model_cfg_.max_position_embeddings) {
      char msg[256];
      std::snprintf(
          msg, sizeof(msg),
          "Requested --max-seq-len=%d exceeds model max_position_embeddings=%d",
          eng_cfg_.max_seq_len, model_cfg_.max_position_embeddings);
      return Status::error(-1, msg);
    }
    const int32_t req_pages =
        (eng_cfg_.max_seq_len + kKvPageSize - 1) / kKvPageSize;
    if (req_pages > total_gpu_pages) {
      const size_t req_kv_bytes =
          static_cast<size_t>(req_pages) * shared_kv_bytes_per_page;
      const double needed_gib =
          static_cast<double>(max_fixed_used + runtime_headroom +
                              active_fixed_bytes + gpu_snap_reserved +
                              req_kv_bytes) /
          (1024.0 * 1024.0 * 1024.0);
      char msg[384];
      std::snprintf(
          msg, sizeof(msg),
          "Requested max_seq_len=%d requires %d KV pages (%.2f GiB/GPU), but "
          "unified GPU KV pool has %d pages (%.2f GiB/GPU). Reduce "
          "--max-seq-len <= %d, use --max-seq-len auto, or raise --max-vram "
          ">= %.2f GiB.",
          eng_cfg_.max_seq_len, req_pages,
          static_cast<double>(req_kv_bytes) / (1024.0 * 1024.0 * 1024.0),
          total_gpu_pages,
          static_cast<double>(avail_for_kv_pages) / (1024.0 * 1024.0 * 1024.0),
          max_supported_tokens, needed_gib);
      return Status::error(-1, msg);
    }
    effective_max_seq = eng_cfg_.max_seq_len;
  } else {
    if (max_supported_tokens < 256) {
      return Status::error(
          -1, "Insufficient GPU VRAM budget to derive effective max_seq_len");
    }
    effective_max_seq = max_supported_tokens;
  }

  eng_cfg_.max_seq_len = effective_max_seq;

  // 6. Phase 2: Pre-allocate ONE unified physical GPU KV pool + per-slot GDN
  //    states & page tables on all ranks.
  st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
    return impl_->init_rank_kv_pool(rt, model_cfg_, eng_cfg_, total_gpu_pages,
                                    max_logical_pages, has_builtin_mtp_);
  });
  if (!st.is_ok())
    return st;

  // 7. Phase 2b: Bind unified physical GPU KV pool manager & optional Two-Tier
  //    Prefix Cache snapshots + Pinned Host KV spill pool.
  {
    std::vector<std::vector<RankStatePointers>> rptrs(
        static_cast<size_t>(world_size));
    for (int r = 0; r < world_size; ++r) {
      auto &rt = *impl_->ranks[static_cast<size_t>(r)];
      rptrs[static_cast<size_t>(r)].reserve(rt.slots.size());
      for (size_t s = 0; s < rt.slots.size(); ++s) {
        const auto &sl = rt.slots[s];
        RankStatePointers p;
        p.rank = r;
        p.device_id = rt.device_id;
        p.num_gdn_layers = static_cast<int32_t>(sl.gdn_states.size());
        p.gdn_hv_local = rt.gdn_cfg.num_v_heads;
        p.gdn_dqkv_local =
            (2 * rt.gdn_cfg.num_k_heads + rt.gdn_cfg.num_v_heads) *
            rt.gdn_cfg.head_dim;
        p.attn_hkv_local = rt.attn_cfg.num_kv_heads;
        p.attn_head_dim = model_cfg_.head_dim;
        p.has_mtp = has_builtin_mtp_;
        p.gdn_states = sl.gdn_states;
        p.gdn_convs = sl.gdn_convs;
        p.ple_conv_state = sl.ple_conv_state;
        p.last_hc = sl.last_hc;
        for (const auto &kv_slot : sl.attn_kv) {
          p.k_cache.push_back(kv_slot.kv.k_cache);
          p.v_cache.push_back(kv_slot.kv.v_cache);
          p.k_scales.push_back(kv_slot.kv.k_scales);
          p.v_scales.push_back(kv_slot.kv.v_scales);
          p.k_comp_i8.push_back(kv_slot.k_comp_i8);
          p.k_comp_scale.push_back(kv_slot.k_comp_scale);
          p.k_raw_ring.push_back(kv_slot.k_raw_ring);
          p.k_pos_ring.push_back(kv_slot.k_pos_ring);
        }
        if (has_builtin_mtp_) {
          p.k_cache.push_back(sl.mtp_kv.kv.k_cache);
          p.v_cache.push_back(sl.mtp_kv.kv.v_cache);
          p.k_scales.push_back(sl.mtp_kv.kv.k_scales);
          p.v_scales.push_back(sl.mtp_kv.kv.v_scales);
          p.k_comp_i8.push_back(sl.mtp_kv.k_comp_i8);
          p.k_comp_scale.push_back(sl.mtp_kv.k_comp_scale);
          p.k_raw_ring.push_back(sl.mtp_kv.k_raw_ring);
          p.k_pos_ring.push_back(sl.mtp_kv.k_pos_ring);
        }
        p.num_attn_layers = static_cast<int32_t>(p.k_cache.size());
        if (use_dflash2_ && rt.dflash2.active) {
          p.dflash2_kv_ring = rt.dflash2.slot_kv_rings[s];
          p.dflash2_kv_bytes = rt.dflash2.slot_kv_bytes;
        }
        rptrs[static_cast<size_t>(r)].push_back(std::move(p));
      }
    }
    Qwen4PrefixCacheConfig pccfg;
    pccfg.prefix_caching_enabled =
        eng_cfg_.enable_prefix_cache && (plan_gpu_snaps > 0);
    pccfg.total_gpu_kv_pages = total_gpu_pages;
    pccfg.max_gpu_entries = plan_gpu_snaps;
    pccfg.max_host_entries = pccfg.prefix_caching_enabled ? plan_host_snaps : 0;
    pccfg.max_host_kv_pages =
        pccfg.prefix_caching_enabled ? plan_host_kv_pages : 0;
    st = impl_->prefix_cache.init_multi_slot(pccfg, rptrs);
    if (!st.is_ok())
      return st;
    has_prefix_cache_ = impl_->prefix_cache.prefix_caching_enabled();
  }

  // Record finalized memory plan & emit concise startup summary.
  const auto pc_stats = prefix_cache_stats();
  mem_plan_.effective_max_seq_len = effective_max_seq;
  mem_plan_.max_seq_len_auto = auto_max_seq;
  mem_plan_.gpu_total_bytes_min = min_total_vram;
  mem_plan_.gpu_target_bytes_min = min_target_vram;
  mem_plan_.gpu_fixed_used_max = max_fixed_used;
  mem_plan_.gpu_kv_pool_bytes_per_rank =
      impl_->ranks[0]->kv_arena.used_bytes() +
      pc_stats.gpu_snapshot_bytes_per_rank;
  mem_plan_.gpu_total_kv_pages = total_gpu_pages;
  mem_plan_.gpu_prefix_snapshots = has_prefix_cache_ ? plan_gpu_snaps : 0;
  mem_plan_.host_kv_pool_bytes_total = pc_stats.host_bytes_total;
  mem_plan_.host_prefix_snapshots = pc_stats.max_host_entries;
  mem_plan_.host_prefix_kv_pages = pc_stats.max_host_kv_pages;

  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  std::fprintf(
      stderr,
      "[EdgeNG] Qwen4 Memory Plan (%d GPU%s, target=%.2f/%.2f GiB, "
      "fixed=%.2f GiB): effective_max_seq_len=%d (%s) | max_batch=%d | "
      "Unified GPU KV Pool=%.2f GiB/GPU (%d pages / %dK tok shared, %d GDN "
      "snapshots) | Host KV Pool=%.2f GiB (%d snapshots, %d pages / %dK tok)\n",
      world_size, (world_size > 1 ? "s" : ""),
      static_cast<double>(mem_plan_.gpu_target_bytes_min) / kGiB,
      static_cast<double>(mem_plan_.gpu_total_bytes_min) / kGiB,
      static_cast<double>(mem_plan_.gpu_fixed_used_max) / kGiB,
      mem_plan_.effective_max_seq_len,
      (mem_plan_.max_seq_len_auto ? "auto" : "explicit"), num_slots,
      static_cast<double>(mem_plan_.gpu_kv_pool_bytes_per_rank) / kGiB,
      mem_plan_.gpu_total_kv_pages,
      (mem_plan_.gpu_total_kv_pages * kKvPageSize) / 1000,
      mem_plan_.gpu_prefix_snapshots,
      static_cast<double>(mem_plan_.host_kv_pool_bytes_total) / kGiB,
      mem_plan_.host_prefix_snapshots, mem_plan_.host_prefix_kv_pages,
      (mem_plan_.host_prefix_kv_pages * kKvPageSize) / 1000);

  if (eng_cfg_.prefault_host_tables) {
    // Release GPU-resident weight shards from OS page cache while preserving
    // the Host PLE + embed_tokens shard so it stays hot in RAM.
    impl_->archive.advise_dontneed_except({"ple_embedding", "embed_tokens"});
    impl_->host_tables.prefault_tables(8);
  }
  for (int32_t s = 0; s < eng_cfg_.max_batch_slots; ++s) {
    st = reset_sequence(s);
    if (!st.is_ok())
      return st;
  }
  return Status::ok();
}

Status Qwen4DualGpuEngine::warmup(int32_t default_mtp_k) {
  if (!impl_ || slots_.empty()) {
    return Status::error(-1, "Engine must be initialized before warmup");
  }
  const auto t0 = std::chrono::steady_clock::now();
  const bool saved_pc = has_prefix_cache_;
  const uint64_t saved_rng = rng_state_;
  has_prefix_cache_ = false;

  auto cleanup = [&]() {
    (void)reset_sequence(0);
    slots_[0].in_use = false;
    has_prefix_cache_ = saved_pc;
    rng_state_ = saved_rng;
  };

  // 1. Prefill warmup (1 full chunk <= 512 tokens) to trigger lazy CUDA module
  //    loading, dynamic SMEM attributes, PCIe AllReduce paths, and P0 clocks.
  const int32_t warm_prefill = std::min(
      eng_cfg_.max_chunk_tokens, std::max(16, eng_cfg_.max_seq_len - 32));
  std::vector<int32_t> dummy_prompt(static_cast<size_t>(warm_prefill), 1);
  int32_t first_tok = -1;
  auto st = prefill_with_embeds(dummy_prompt.data(), nullptr, nullptr,
                                warm_prefill, 0.0f, first_tok, nullptr, nullptr,
                                /*slot_id=*/0);
  if (!st.is_ok()) {
    cleanup();
    return st;
  }

  // 2. Pre-capture hot B=1 (slot 0) Whole-Step CUDA Graphs:
  //    - Dense buckets: 256 (short prompts <=256) and 512 (257..512)
  //    - Sparse buckets: 4K, 8K, 16K (covering typical 2K..16K agent prompts)
  int32_t graphs_warmed = 0;
  const int32_t max_spec_k =
      use_dflash2_ ? std::min(eng_cfg_.max_mtp_k, dflash_cfg_.block_size - 1)
                   : eng_cfg_.max_mtp_k;
  const int32_t warm_k =
      has_mtp_ ? std::clamp(default_mtp_k, 0, max_spec_k) : 0;
  if (eng_cfg_.use_cuda_graph) {
    auto &sl = slots_[0];
    int32_t next_tok = -1;
    // Short-prompt dense bucket (code 1: <= 256 tokens): K=0 and K=warm_k.
    if (warm_prefill >= 64) {
      sl.main_kv_len = 64;
      sl.mtp_kv_len = has_builtin_mtp_ ? 63 : 0;
      sl.next_text_pos = 64;
      sl.mrope_pos_delta = 0;
      sl.pending_tok = 1;
    }
    st = decode_step(0.0f, next_tok, nullptr, 0);
    if (!st.is_ok()) {
      cleanup();
      return st;
    }
    ++graphs_warmed;

    if (warm_k > 0) {
      std::vector<int32_t> acc;
      st = mtp_step(warm_k, 0.0f, acc, nullptr, 0);
      if (!st.is_ok()) {
        cleanup();
        return st;
      }
      graphs_warmed += 2; // Whole-Draft + Whole-Verify (dense <=256)

      // Medium-prompt dense bucket (code 2: 257..512 tokens) when pref >= 320.
      if (warm_prefill >= 320) {
        sl.main_kv_len = 320;
        sl.mtp_kv_len = has_builtin_mtp_ ? 319 : 0;
        sl.next_text_pos = 320;
        sl.mrope_pos_delta = 0;
        sl.pending_tok = 1;
        st = mtp_step(warm_k, 0.0f, acc, nullptr, 0);
        if (!st.is_ok()) {
          cleanup();
          return st;
        }
        graphs_warmed += 2;
      }
    }

    const int32_t sparse_targets[] = {2064, 4112, 8208}; // 4K, 8K, 16K buckets
    std::vector<int32_t> active_targets;
    int32_t max_needed_pages = 0;
    const int32_t total_free_pages =
        static_cast<int32_t>(sl.page_table.size()) + available_kv_pages();
    for (int32_t tkv : sparse_targets) {
      if (tkv <= model_cfg_.indexer_budget)
        continue;
      const int32_t need_pg =
          (tkv + warm_k + 32 + kKvPageSize - 1) / kKvPageSize;
      if (tkv + warm_k + 32 <= eng_cfg_.max_seq_len &&
          need_pg <= total_free_pages) {
        active_targets.push_back(tkv);
        max_needed_pages = std::max(max_needed_pages, need_pg);
      }
    }

    if (!active_targets.empty()) {
      st = ensure_slot_pages(0, max_needed_pages);
      if (!st.is_ok()) {
        cleanup();
        return st;
      }
      int32_t max_phys = 0;
      for (int32_t p : sl.page_table) {
        max_phys = std::max(max_phys, p);
      }
      const int32_t zero_pages = max_phys + 1;
      const int32_t hkv_l = parallel_plan_.ranks[0].attn_kv_head_count;
      const size_t sc_bytes =
          static_cast<size_t>(zero_pages) * hkv_l * kKvPageSize * sizeof(float);
      const size_t kc_sc_bytes =
          static_cast<size_t>(zero_pages) * 4 * sizeof(float);

      // Zero KV & compressed-key scales for warmup pages so uninitialized VRAM
      // never introduces NaN/Inf during sparse graph capture.
      st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
        CudaDeviceGuard guard(dev_id);
        auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
        auto &rsl = rt.slots[0];
        for (auto &akv : rsl.attn_kv) {
          EDGENG_CUDA_CHECK(
              cudaMemsetAsync(akv.kv.k_scales, 0, sc_bytes, rt.stream.get()));
          EDGENG_CUDA_CHECK(
              cudaMemsetAsync(akv.kv.v_scales, 0, sc_bytes, rt.stream.get()));
          EDGENG_CUDA_CHECK(cudaMemsetAsync(akv.k_comp_scale, 0, kc_sc_bytes,
                                            rt.stream.get()));
        }
        if (has_builtin_mtp_ && rsl.mtp_kv.kv.k_scales != nullptr) {
          EDGENG_CUDA_CHECK(cudaMemsetAsync(rsl.mtp_kv.kv.k_scales, 0, sc_bytes,
                                            rt.stream.get()));
          EDGENG_CUDA_CHECK(cudaMemsetAsync(rsl.mtp_kv.kv.v_scales, 0, sc_bytes,
                                            rt.stream.get()));
          EDGENG_CUDA_CHECK(cudaMemsetAsync(rsl.mtp_kv.k_comp_scale, 0,
                                            kc_sc_bytes, rt.stream.get()));
        }
        return Status::ok();
      });
      if (!st.is_ok()) {
        cleanup();
        return st;
      }

      for (int32_t tkv : active_targets) {
        sl.main_kv_len = tkv;
        sl.mtp_kv_len = has_builtin_mtp_ ? (tkv - 1) : 0;
        sl.next_text_pos = tkv;
        sl.mrope_pos_delta = 0;
        sl.pending_tok = 1;
        if (warm_k > 0) {
          std::vector<int32_t> acc;
          st = mtp_step(warm_k, 0.0f, acc, nullptr, 0);
          if (!st.is_ok()) {
            cleanup();
            return st;
          }
          graphs_warmed += 2;
        } else {
          st = decode_step(0.0f, next_tok, nullptr, 0);
          if (!st.is_ok()) {
            cleanup();
            return st;
          }
          ++graphs_warmed;
        }
      }
    }
  }

  // 3. Minimal ViT warmup (image_hash = 0 bypasses LRU cache) to initialize
  //    cuBLAS handles and vision kernels once before serving.
  bool vision_warmed = false;
  if (has_vision_) {
    const int32_t m = std::max(2, vision_cfg_.spatial_merge_size);
    const std::array<int32_t, 3> g = {1, m, m};
    std::vector<uint16_t> dummy_px(
        static_cast<size_t>(m * m) * vision_cfg_.patch_input_dim(), 0);
    std::vector<uint16_t> vis_emb;
    st = impl_->vision_encoder.encode_image(dummy_px.data(), g,
                                            /*image_hash=*/0, vis_emb);
    if (!st.is_ok()) {
      cleanup();
      return st;
    }
    vision_warmed = true;
  }

  cleanup();
  const auto t1 = std::chrono::steady_clock::now();
  const double warm_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  std::fprintf(stderr,
               "[EdgeNG] Warmup complete in %.1f ms (prefill=%d, graphs=%d, "
               "mtp_k=%d, vision=%d)\n",
               warm_ms, warm_prefill, graphs_warmed, warm_k,
               vision_warmed ? 1 : 0);
  return Status::ok();
}

int32_t Qwen4DualGpuEngine::available_kv_pages() const {
  return impl_ ? impl_->prefix_cache.available_gpu_pages() : 0;
}

Status Qwen4DualGpuEngine::upload_slot_page_table_range(int32_t slot_id,
                                                        int32_t start_lp,
                                                        int32_t count) {
  if (count <= 0)
    return Status::ok();
  const auto &sl = slots_[static_cast<size_t>(slot_id)];
  const int32_t *src = sl.page_table.data() + start_lp;
  const size_t bytes = static_cast<size_t>(count) * sizeof(int32_t);
  return impl_->workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
    int32_t *h_pin = rt.h_page_table_pin.data() +
                     static_cast<size_t>(slot_id) * rt.max_logical_pages +
                     start_lp;
    std::memcpy(h_pin, src, bytes);
    int32_t *dst =
        rt.slots[static_cast<size_t>(slot_id)].d_page_table + start_lp;
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(dst, h_pin, bytes, cudaMemcpyHostToDevice,
                                      rt.stream.get()));
    return Status::ok();
  });
}

Status Qwen4DualGpuEngine::ensure_slot_pages(int32_t slot_id,
                                             int32_t needed_pages) {
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  const int32_t cur = static_cast<int32_t>(sl.page_table.size());
  if (needed_pages <= cur)
    return Status::ok();
  const int32_t add = needed_pages - cur;
  std::vector<int32_t> new_phys;
  auto st = impl_->prefix_cache.allocate_pages(add, new_phys);
  if (!st.is_ok())
    return st;
  sl.page_table.insert(sl.page_table.end(), new_phys.begin(), new_phys.end());
  return upload_slot_page_table_range(slot_id, cur, add);
}

Status Qwen4DualGpuEngine::acquire_slot(int32_t &slot_id_out) {
  for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
    if (!slots_[static_cast<size_t>(s)].in_use) {
      slots_[static_cast<size_t>(s)].in_use = true;
      slot_id_out = s;
      return reset_sequence(s);
    }
  }
  return Status::error(-1, "No free batch slot available");
}

Status Qwen4DualGpuEngine::release_slot(int32_t slot_id) {
  if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) {
    return Status::error(-1, "Invalid slot_id");
  }
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  if (has_prefix_cache_ && sl.main_kv_len >= 32 &&
      static_cast<int32_t>(sl.active_tokens.size()) == sl.main_kv_len) {
    (void)save_prefix_checkpoint(slot_id);
  }
  // Ensure any in-flight async host-prefix restore is synchronized before
  // releasing the slot's physical KV pages or recurrent buffers.
  if (impl_ && sl.pending_prefill.active && sl.pending_prefill.cursor == 0) {
    (void)impl_->prefix_cache.finalize_async_restore(-1);
    for (auto &rt : impl_->ranks) {
      rt->async_restore_evts = LayerRestoreEvents{};
    }
  }
  // Release physical KV pages immediately back to the unified pool (indexed
  // full pages remain hot in GPU VRAM as evictable prefix cache!).
  if (impl_ && !sl.page_table.empty()) {
    impl_->prefix_cache.release_pages(sl.page_table);
    sl.page_table.clear();
  }
  sl.in_use = false;
  sl.lazy_reset_pending = false;
  sl.main_kv_len = 0;
  sl.mtp_kv_len = 0;
  sl.pending_tok = -1;
  sl.active_tokens.clear();
  sl.active_img_sigs.clear();
  sl.pending_prefill.clear();
  return Status::ok();
}

Status Qwen4DualGpuEngine::reset_sequence(int32_t slot_id) {
  if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) {
    return Status::error(-1, "Invalid slot_id in reset_sequence");
  }
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  if (impl_ && !sl.page_table.empty()) {
    impl_->prefix_cache.release_pages(sl.page_table);
    sl.page_table.clear();
  }
  sl.main_kv_len = 0;
  sl.mtp_kv_len = 0;
  sl.next_text_pos = 0;
  sl.mrope_pos_delta = 0;
  sl.pending_tok = -1;
  sl.lazy_reset_pending = false;
  sl.active_tokens.clear();
  sl.active_img_sigs.clear();
  sl.pending_prefill.clear();
  sl.ple_ctx = {model_cfg_.eos_token_id, model_cfg_.eos_token_id};

  return impl_->workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
    rt.bind_slot(slot_id);
    const int32_t hv_l = rt.gdn_cfg.num_v_heads;
    const int32_t dqkv_l =
        (2 * rt.gdn_cfg.num_k_heads + hv_l) * rt.gdn_cfg.head_dim;

    for (size_t i = 0; i < rt.gdn_states.size(); ++i) {
      EDGENG_CUDA_CHECK(
          cudaMemsetAsync(rt.gdn_states[i], 0,
                          static_cast<size_t>(hv_l) * 128 * 128 * sizeof(float),
                          rt.stream.get()));
      EDGENG_CUDA_CHECK(cudaMemsetAsync(rt.gdn_convs[i], 0,
                                        static_cast<size_t>(dqkv_l) * 3 *
                                            sizeof(__nv_bfloat16),
                                        rt.stream.get()));
    }
    EDGENG_CUDA_CHECK(cudaMemsetAsync(
        rt.ple_conv_state, 0,
        static_cast<size_t>(model_cfg_.hc_hidden_size()) *
            model_cfg_.ple_conv_state_len() * sizeof(__nv_bfloat16),
        rt.stream.get()));
    if (rt.dflash2.active) {
      auto dst = rt.dflash2.clear_slot(slot_id, rt.stream.get());
      if (!dst.is_ok())
        return dst;
    }
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(rt.stream.get()));
    return Status::ok();
  });
}

Status Qwen4DualGpuEngine::prepare_next_request_lazy(int32_t slot_id) {
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  if (has_prefix_cache_ && sl.main_kv_len >= 32 &&
      static_cast<int32_t>(sl.active_tokens.size()) == sl.main_kv_len) {
    auto st = save_prefix_checkpoint(slot_id);
    if (!st.is_ok())
      return st;
  }
  return reset_sequence(slot_id);
}

Status Qwen4DualGpuEngine::save_prefix_checkpoint(int32_t slot_id) {
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  if (!has_prefix_cache_ || sl.main_kv_len < 32 ||
      static_cast<int32_t>(sl.active_tokens.size()) != sl.main_kv_len) {
    return Status::ok();
  }
  if (has_builtin_mtp_ && sl.mtp_kv_len != sl.main_kv_len - 1) {
    return Status::ok();
  }
  const int32_t eid = impl_->prefix_cache.begin_save_paged(
      sl.active_tokens.data(), sl.main_kv_len, sl.active_img_sigs,
      sl.page_table, sl.next_text_pos, sl.mrope_pos_delta, sl.ple_ctx);
  if (eid < 0)
    return Status::ok();

  auto st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
    return impl_->prefix_cache.save_rank(rank, eid, rt.stream.get(), slot_id);
  });
  if (!st.is_ok())
    return st;
  // Non-blocking commit: kicks off proactive background D2H on all ranks'
  // `d2h_stream` (ordered in hardware behind `save_rank` via event)!
  impl_->prefix_cache.commit_save(eid);
  return Status::ok();
}

void Qwen4DualGpuEngine::clear_prefix_cache() {
  if (impl_)
    impl_->prefix_cache.clear();
}

Qwen4PrefixCacheStats Qwen4DualGpuEngine::prefix_cache_stats() const {
  return impl_ ? impl_->prefix_cache.stats() : Qwen4PrefixCacheStats{};
}

Status Qwen4DualGpuEngine::prefill(const int32_t *token_ids, int32_t num_tokens,
                                   float temperature, int32_t &first_token_out,
                                   Qwen4StepStats *stats_out, float top_p,
                                   int32_t top_k) {
  static const std::vector<OwnedImageInput> kEmptyImages;
  return prefill_multimodal(token_ids, num_tokens, kEmptyImages, temperature,
                            first_token_out, stats_out, 0, top_p, top_k);
}

Status Qwen4DualGpuEngine::prefill_multimodal(
    const int32_t *token_ids, int32_t num_tokens,
    const std::vector<OwnedImageInput> &images, float temperature,
    int32_t &first_token_out, Qwen4StepStats *stats_out, int32_t slot_id,
    float top_p, int32_t top_k) {
  auto st = begin_prefill_multimodal(token_ids, num_tokens, images, temperature,
                                     slot_id, top_p, top_k);
  if (!st.is_ok())
    return st;
  bool done = false;
  return step_prefill_chunk(slot_id, INT_MAX, done, first_token_out, stats_out);
}

Status Qwen4DualGpuEngine::begin_prefill_multimodal(
    const int32_t *token_ids, int32_t num_tokens,
    const std::vector<OwnedImageInput> &images, float temperature,
    int32_t slot_id, float top_p, int32_t top_k) {
  if (num_tokens <= 0) {
    return Status::error(-1, "prefill_multimodal requires num_tokens > 0");
  }
  if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) {
    return Status::error(-1, "Invalid slot_id in prefill_multimodal");
  }
  if (!images.empty() && !has_vision_) {
    return Status::error(-1, "Multimodal input provided but vision encoder is "
                             "disabled or unavailable");
  }
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  sl.pending_prefill.clear();

  // Sort images by token_offset and construct prefix image signatures.
  std::vector<const OwnedImageInput *> sorted_imgs;
  sorted_imgs.reserve(images.size());
  for (const auto &img : images)
    sorted_imgs.push_back(&img);
  std::sort(sorted_imgs.begin(), sorted_imgs.end(),
            [](const OwnedImageInput *a, const OwnedImageInput *b) {
              return a->token_offset < b->token_offset;
            });

  std::vector<PrefixImageSig> img_sigs;
  img_sigs.reserve(sorted_imgs.size());
  for (const OwnedImageInput *img : sorted_imgs) {
    if (img->token_offset < 0 ||
        img->token_offset + img->num_tokens > num_tokens) {
      return Status::error(-1, "Image token_offset/num_tokens out of bounds");
    }
    img_sigs.push_back(
        PrefixImageSig{img->image_hash, img->token_offset, img->num_tokens});
  }

  // 1. Zero-copy prefix cache lookup when starting a new request.
  int32_t cached_tokens = 0;
  double restore_ms = 0.0;
  const bool fresh_request = (sl.main_kv_len == 0 || sl.lazy_reset_pending);
  if (fresh_request && has_prefix_cache_ && num_tokens > 1) {
    if (!sl.page_table.empty()) {
      impl_->prefix_cache.release_pages(sl.page_table);
      sl.page_table.clear();
    }
    const auto tr0 = std::chrono::steady_clock::now();
    std::vector<int32_t> pinned_full;
    int32_t tail_phys = -1;
    PrefixMatchResult match = impl_->prefix_cache.lookup_and_pin(
        token_ids, num_tokens, img_sigs, pinned_full, tail_phys,
        /*defer_host_h2d=*/true);
    if (match.hit && match.matched_tokens > 0 &&
        match.matched_tokens < num_tokens) {
      const int32_t L = match.matched_tokens;
      std::vector<PrefixImageSig> prefix_imgs;
      for (const auto &s : img_sigs) {
        if (s.token_offset < L)
          prefix_imgs.push_back(s);
      }

      // Bind zero-copy full pages + COW private tail page to this slot!
      sl.page_table = std::move(pinned_full);
      sl.page_table.push_back(tail_phys);
      auto ust = upload_slot_page_table_range(
          slot_id, 0, static_cast<int32_t>(sl.page_table.size()));
      if (!ust.is_ok())
        return ust;

      // For GPU hits, unpacks directly on `rt.stream.get()` (~50 us); for
      // Tier-2 Host hits, streams Meta -> GDN 0..2 -> FullAttn 0 -> ... -> MTP
      // on `h2d_stream` asynchronously with ZERO host sync!
      auto rst = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
        CudaDeviceGuard guard(dev_id);
        auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
        return impl_->prefix_cache.restore_rank_async(
            rank, match.entry_id, tail_phys, rt.stream.get(), slot_id,
            rt.async_restore_evts);
      });
      if (!rst.is_ok())
        return rst;

      sl.main_kv_len = L;
      sl.mtp_kv_len = has_builtin_mtp_ ? (L - 1) : 0;
      sl.next_text_pos = match.next_text_pos;
      sl.mrope_pos_delta = match.mrope_pos_delta;
      sl.ple_ctx = match.ple_ctx;
      sl.pending_tok = -1;
      sl.lazy_reset_pending = false;
      sl.active_tokens.assign(token_ids, token_ids + L);
      sl.active_img_sigs = std::move(prefix_imgs);
      cached_tokens = L;
      const auto tr1 = std::chrono::steady_clock::now();
      restore_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
    } else if (sl.lazy_reset_pending) {
      auto st = reset_sequence(slot_id);
      if (!st.is_ok())
        return st;
    }
  } else if (sl.lazy_reset_pending) {
    auto st = reset_sequence(slot_id);
    if (!st.is_ok())
      return st;
  }

  // 2. Plan smart prefix-cache checkpoints inside the suffix (L .. num_tokens].
  std::vector<int32_t> rel_checkpoints;
  if (has_prefix_cache_) {
    auto inside_image = [&](int32_t pos) -> bool {
      for (const auto &s : img_sigs) {
        if (pos > s.token_offset && pos < s.token_offset + s.num_tokens)
          return true;
      }
      return false;
    };
    int32_t last_bp = cached_tokens;
    constexpr int32_t kImEndId = 248046;
    constexpr int32_t kNewlineId = 198;
    for (int32_t i = cached_tokens; i < num_tokens; ++i) {
      int32_t bp = -1;
      if (token_ids[i] == kImEndId) {
        bp = i + 1;
        if (bp < num_tokens && token_ids[bp] == kNewlineId)
          ++bp;
        if (bp - last_bp < 128)
          bp = -1;
      } else if ((i + 1 - last_bp) >= 2048) {
        bp = i + 1;
      }
      if (bp > last_bp && bp < num_tokens && !inside_image(bp)) {
        rel_checkpoints.push_back(bp - cached_tokens);
        last_bp = bp;
      }
    }
    if (num_tokens >= 32 &&
        (rel_checkpoints.empty() || num_tokens - last_bp >= 64)) {
      rel_checkpoints.push_back(num_tokens - cached_tokens);
    }
  }

  // 3. Collect only images belonging to the uncached suffix [cached_tokens..N).
  std::vector<const OwnedImageInput *> suffix_imgs;
  for (const OwnedImageInput *img : sorted_imgs) {
    if (img->token_offset >= cached_tokens) {
      suffix_imgs.push_back(img);
      sl.active_img_sigs.push_back(
          PrefixImageSig{img->image_hash, img->token_offset, img->num_tokens});
    }
  }

  const int32_t suffix_len = num_tokens - cached_tokens;
  const int32_t *suffix_toks = token_ids + cached_tokens;

  auto &pp = sl.pending_prefill;
  pp.suffix_tokens.assign(suffix_toks, suffix_toks + suffix_len);
  pp.rel_checkpoints =
      has_prefix_cache_ ? std::move(rel_checkpoints) : std::vector<int32_t>{};
  pp.cursor = 0;
  pp.cp_idx = 0;
  pp.temperature = temperature;
  pp.top_p = top_p;
  pp.top_k = top_k;
  pp.cached_tokens = cached_tokens;
  pp.restore_ms = restore_ms;

  if (!suffix_imgs.empty()) {
    const int32_t H = model_cfg_.hidden_size;
    const int32_t merge = vision_cfg_.spatial_merge_size;

    pp.suffix_embeds.resize(static_cast<size_t>(suffix_len) * H);
    impl_->host_tables.lookup_embed(suffix_toks, suffix_len,
                                    pp.suffix_embeds.data());

    std::vector<uint16_t> vis_emb;
    for (const OwnedImageInput *img : suffix_imgs) {
      const int32_t expected_patches =
          img->grid_thw[0] * img->grid_thw[1] * img->grid_thw[2];
      const size_t expected_elems =
          static_cast<size_t>(expected_patches) * vision_cfg_.patch_input_dim();
      if (img->pixels_bf16.size() != expected_elems) {
        pp.clear();
        return Status::error(-1,
                             "Image pixels_bf16 size does not match grid_thw");
      }
      Status vst = impl_->vision_encoder.encode_image(
          img->pixels_bf16.data(), img->grid_thw, img->image_hash, vis_emb);
      if (!vst.is_ok()) {
        pp.clear();
        return vst;
      }
      if (static_cast<int32_t>(vis_emb.size()) != img->num_tokens * H) {
        pp.clear();
        return Status::error(
            -1, "Vision encoder output length != image num_tokens");
      }
      const int32_t rel_off = img->token_offset - cached_tokens;
      std::memcpy(pp.suffix_embeds.data() + static_cast<size_t>(rel_off) * H,
                  vis_emb.data(), vis_emb.size() * sizeof(uint16_t));
    }

    // Exact 3D MRoPE positions [3, suffix_len] starting from
    // `sl.next_text_pos`.
    pp.pos_3xT.assign(static_cast<size_t>(suffix_len) * 3, 0);
    int32_t cur_pos = sl.next_text_pos;
    int32_t cursor = 0;
    for (const OwnedImageInput *img : suffix_imgs) {
      const int32_t rel_off = img->token_offset - cached_tokens;
      if (rel_off < cursor) {
        pp.clear();
        return Status::error(-1, "Overlapping image spans in prompt");
      }
      for (int32_t i = cursor; i < rel_off; ++i) {
        pp.pos_3xT[0 * suffix_len + i] = cur_pos;
        pp.pos_3xT[1 * suffix_len + i] = cur_pos;
        pp.pos_3xT[2 * suffix_len + i] = cur_pos;
        ++cur_pos;
      }
      const int32_t llm_t = img->grid_thw[0];
      const int32_t llm_h = img->grid_thw[1] / merge;
      const int32_t llm_w = img->grid_thw[2] / merge;
      int32_t idx = rel_off;
      for (int32_t t = 0; t < llm_t; ++t) {
        for (int32_t h = 0; h < llm_h; ++h) {
          for (int32_t w = 0; w < llm_w; ++w) {
            pp.pos_3xT[0 * suffix_len + idx] = cur_pos + t;
            pp.pos_3xT[1 * suffix_len + idx] = cur_pos + h;
            pp.pos_3xT[2 * suffix_len + idx] = cur_pos + w;
            ++idx;
          }
        }
      }
      cur_pos += std::max({llm_t, llm_h, llm_w});
      cursor = rel_off + img->num_tokens;
    }
    for (int32_t i = cursor; i < suffix_len; ++i) {
      pp.pos_3xT[0 * suffix_len + i] = cur_pos;
      pp.pos_3xT[1 * suffix_len + i] = cur_pos;
      pp.pos_3xT[2 * suffix_len + i] = cur_pos;
      ++cur_pos;
    }
  }

  pp.active = true;
  return Status::ok();
}

Status Qwen4DualGpuEngine::step_prefill_chunk(int32_t slot_id,
                                              int32_t max_chunks,
                                              bool &done_out,
                                              int32_t &first_token_out,
                                              Qwen4StepStats *stats_out) {
  done_out = false;
  if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) {
    return Status::error(-1, "Invalid slot_id in step_prefill_chunk");
  }
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  auto &pp = sl.pending_prefill;
  if (!pp.active) {
    return Status::error(-1,
                         "step_prefill_chunk called without active prefill");
  }

  const bool is_first_call = (pp.cursor == 0);
  const int32_t suffix_len = static_cast<int32_t>(pp.suffix_tokens.size());
  const uint16_t *emb_ptr =
      pp.suffix_embeds.empty() ? nullptr : pp.suffix_embeds.data();
  const int32_t *pos_ptr = pp.pos_3xT.empty() ? nullptr : pp.pos_3xT.data();
  const std::vector<int32_t> *cp_ptr =
      pp.rel_checkpoints.empty() ? nullptr : &pp.rel_checkpoints;

  auto st = prefill_chunks_impl(pp.suffix_tokens.data(), emb_ptr, pos_ptr,
                                suffix_len, pp.temperature, pp.top_p, pp.top_k,
                                first_token_out, stats_out, cp_ptr, slot_id,
                                pp.cursor, pp.cp_idx, max_chunks, done_out);
  if (!st.is_ok()) {
    pp.clear();
    return st;
  }

  if (stats_out) {
    stats_out->cached_tokens = pp.cached_tokens;
    if (is_first_call) {
      stats_out->prefix_restore_ms = pp.restore_ms;
      stats_out->elapsed_ms += pp.restore_ms;
    }
  }
  if (done_out) {
    pp.clear();
  }
  return Status::ok();
}

Status Qwen4DualGpuEngine::force_tokens(std::span<const int32_t> tokens,
                                        float temperature,
                                        int32_t &next_token_out,
                                        int32_t slot_id, float top_p,
                                        int32_t top_k) {
  if (tokens.empty()) {
    return Status::error(-1, "force_tokens requires non-empty tokens");
  }
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  std::vector<int32_t> seq;
  seq.reserve(tokens.size() + 1);
  if (sl.pending_tok >= 0) {
    seq.push_back(sl.pending_tok);
  }
  seq.insert(seq.end(), tokens.begin(), tokens.end());
  return prefill_with_embeds(
      seq.data(), nullptr, nullptr, static_cast<int32_t>(seq.size()),
      temperature, next_token_out, nullptr, nullptr, slot_id, top_p, top_k);
}

Status Qwen4DualGpuEngine::prefill_with_embeds(
    const int32_t *token_ids, const uint16_t *override_embeds_bf16,
    const int32_t *pos_ids_3xT, int32_t num_tokens, float temperature,
    int32_t &first_token_out, Qwen4StepStats *stats_out,
    const std::vector<int32_t> *checkpoint_ends, int32_t slot_id, float top_p,
    int32_t top_k) {
  int32_t cursor = 0;
  size_t cp_idx = 0;
  bool done = false;
  return prefill_chunks_impl(token_ids, override_embeds_bf16, pos_ids_3xT,
                             num_tokens, temperature, top_p, top_k,
                             first_token_out, stats_out, checkpoint_ends,
                             slot_id, cursor, cp_idx, INT_MAX, done);
}

Status Qwen4DualGpuEngine::prefill_chunks_impl(
    const int32_t *token_ids, const uint16_t *override_embeds_bf16,
    const int32_t *pos_ids_3xT, int32_t num_tokens, float temperature,
    float top_p, int32_t top_k, int32_t &first_token_out,
    Qwen4StepStats *stats_out, const std::vector<int32_t> *checkpoint_ends,
    int32_t slot_id, int32_t &cursor_inout, size_t &cp_idx_inout,
    int32_t max_chunks, bool &done_out) {
  done_out = false;
  if (num_tokens <= 0) {
    return Status::error(-1, "prefill requires num_tokens > 0");
  }
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  if (sl.main_kv_len + (num_tokens - cursor_inout) > eng_cfg_.max_seq_len) {
    return Status::error(-1, "Prompt exceeds configured max_seq_len");
  }

  const auto t0 = std::chrono::steady_clock::now();
  const int32_t H = model_cfg_.hidden_size;
  const int32_t chunk_cap = eng_cfg_.max_chunk_tokens;
  int32_t chunks_done = 0;

  for (int32_t c0 = cursor_inout;
       c0 < num_tokens && chunks_done < max_chunks;) {
    int32_t c_end = std::min(c0 + chunk_cap, num_tokens);
    bool hit_checkpoint = false;
    if (checkpoint_ends != nullptr) {
      while (cp_idx_inout < checkpoint_ends->size() &&
             (*checkpoint_ends)[cp_idx_inout] <= c0) {
        ++cp_idx_inout;
      }
      if (cp_idx_inout < checkpoint_ends->size() &&
          (*checkpoint_ends)[cp_idx_inout] <= c_end) {
        c_end = (*checkpoint_ends)[cp_idx_inout];
        hit_checkpoint = true;
        ++cp_idx_inout;
      }
    }
    const int32_t c_len = c_end - c0;
    const bool is_last_chunk = (c_end == num_tokens);
    const int32_t kv_before = sl.main_kv_len;
    const int32_t pos_before = sl.next_text_pos;
    const bool mtp_synced =
        has_builtin_mtp_ && (kv_before == 0 || sl.mtp_kv_len == kv_before - 1);
    const float u_rand = Impl::next_uniform(rng_state_);

    auto page_st = ensure_slot_pages(
        slot_id, (kv_before + c_len + kKvPageSize - 1) / kKvPageSize);
    if (!page_st.is_ok())
      return page_st;

    auto &r0 = *impl_->ranks[0];
    if (override_embeds_bf16 != nullptr) {
      std::memcpy(r0.h_embed_pin.data(),
                  override_embeds_bf16 + static_cast<size_t>(c0) * H,
                  static_cast<size_t>(c_len) * H * sizeof(uint16_t));
    } else {
      impl_->host_tables.lookup_embed(token_ids + c0, c_len,
                                      r0.h_embed_pin.data());
    }
    if (impl_->host_tables.has_ple()) {
      impl_->host_tables.lookup_ple_ngram(token_ids + c0, c_len, sl.ple_ctx,
                                          r0.h_ple_pin.data());
    }
    int32_t chunk_max_pos = pos_before - 1;
    for (int32_t i = 0; i < c_len; ++i) {
      const int32_t lpos = kv_before + i;
      r0.h_slot_pin[i] =
          sl.page_table[static_cast<size_t>(lpos >> 4)] * kKvPageSize +
          (lpos & 15);
      if (pos_ids_3xT != nullptr) {
        const int32_t p0 = pos_ids_3xT[0 * num_tokens + c0 + i];
        const int32_t p1 = pos_ids_3xT[1 * num_tokens + c0 + i];
        const int32_t p2 = pos_ids_3xT[2 * num_tokens + c0 + i];
        r0.h_pos_pin[0 * c_len + i] = p0;
        r0.h_pos_pin[1 * c_len + i] = p1;
        r0.h_pos_pin[2 * c_len + i] = p2;
        chunk_max_pos = std::max({chunk_max_pos, p0, p1, p2});
      } else {
        const int32_t p = pos_before + i;
        r0.h_pos_pin[0 * c_len + i] = p;
        r0.h_pos_pin[1 * c_len + i] = p;
        r0.h_pos_pin[2 * c_len + i] = p;
        chunk_max_pos = std::max(chunk_max_pos, p);
      }
    }
    r0.h_rand_u_pin[0] = u_rand;
    r0.h_rand_u_res_pin[0] = Impl::next_uniform(rng_state_);
    r0.h_temps_pin[0] = temperature;
    r0.h_top_p_pin[0] = top_p;
    r0.h_top_k_pin[0] = top_k;

    auto st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
      CudaDeviceGuard guard(dev_id);
      auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
      rt.bind_slot(slot_id);
      cudaStream_t stream = rt.stream.get();

      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin.data(),
                          static_cast<size_t>(c_len) * H * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, stream));
      if (impl_->host_tables.has_ple()) {
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.ple_emb_dev, r0.h_ple_pin.data(),
                            static_cast<size_t>(c_len) * H * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, stream));
      }
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                          static_cast<size_t>(c_len) * 3 * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin.data(),
                          static_cast<size_t>(c_len) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));

      const LayerRestoreEvents *lw_evts =
          rt.async_restore_evts.active ? &rt.async_restore_evts : nullptr;
      auto r_st = impl_->run_main_40_layers(rt, c_len, kv_before,
                                            /*update_state=*/true, eng_cfg_,
                                            model_cfg_, lw_evts);
      if (!r_st.is_ok())
        return r_st;

      if (rt.dflash2.active) {
        if (lw_evts != nullptr && lw_evts->all_done != nullptr) {
          EDGENG_CUDA_CHECK(cudaStreamWaitEvent(stream, lw_evts->all_done, 0));
        }
        r_st = rt.dflash2.materialize_context_kv_single(
            slot_id, c_len, kv_before, nullptr, nullptr, &rt.lin_ws, stream);
        if (!r_st.is_ok())
          return r_st;
      }

      if (mtp_synced) {
        if (lw_evts != nullptr) {
          if (lw_evts->meta_ready) {
            EDGENG_CUDA_CHECK(
                cudaStreamWaitEvent(stream, lw_evts->meta_ready, 0));
          }
          if (lw_evts->num_attn_layers > 0 &&
              lw_evts->attn_ready[lw_evts->num_attn_layers - 1]) {
            EDGENG_CUDA_CHECK(cudaStreamWaitEvent(
                stream, lw_evts->attn_ready[lw_evts->num_attn_layers - 1], 0));
          }
        }
        if (kv_before > 0) {
          const int32_t b_slot = sl.mtp_kv_len;
          rt.h_mtp_slot_pin[0] =
              sl.page_table[static_cast<size_t>(b_slot >> 4)] * kKvPageSize +
              (b_slot & 15);
          if (pos_ids_3xT != nullptr && c0 > 0) {
            rt.h_mtp_pos_pin[0] =
                pos_ids_3xT[0 * num_tokens + c0 - 1] + eng_cfg_.mtp_pos_offset;
            rt.h_mtp_pos_pin[1] =
                pos_ids_3xT[1 * num_tokens + c0 - 1] + eng_cfg_.mtp_pos_offset;
            rt.h_mtp_pos_pin[2] =
                pos_ids_3xT[2 * num_tokens + c0 - 1] + eng_cfg_.mtp_pos_offset;
          } else {
            const int32_t b_pos = pos_before - 1 + eng_cfg_.mtp_pos_offset;
            rt.h_mtp_pos_pin[0] = b_pos;
            rt.h_mtp_pos_pin[1] = b_pos;
            rt.h_mtp_pos_pin[2] = b_pos;
          }
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(
              rt.d_pos_ids, rt.h_mtp_pos_pin.data(), 3 * sizeof(int32_t),
              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_slot_mapping, rt.h_mtp_slot_pin.data(),
                              sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          r_st = impl_->run_mtp_kv_only(rt, rt.embed_dev, rt.last_hc, b_slot, 1,
                                        model_cfg_, stream);
          if (!r_st.is_ok())
            return r_st;
        }
        if (c_len > 1) {
          const int32_t m_len = c_len - 1;
          const int32_t m_before = sl.mtp_kv_len + ((kv_before > 0) ? 1 : 0);
          int32_t *slot_dst = rt.h_mtp_slot_pin.data() + 1;
          int32_t *pos_dst = rt.h_mtp_pos_pin.data() + 3;
          for (int32_t i = 0; i < m_len; ++i) {
            const int32_t mpos_l = m_before + i;
            slot_dst[i] =
                sl.page_table[static_cast<size_t>(mpos_l >> 4)] * kKvPageSize +
                (mpos_l & 15);
            if (pos_ids_3xT != nullptr) {
              pos_dst[0 * m_len + i] = pos_ids_3xT[0 * num_tokens + c0 + i] +
                                       eng_cfg_.mtp_pos_offset;
              pos_dst[1 * m_len + i] = pos_ids_3xT[1 * num_tokens + c0 + i] +
                                       eng_cfg_.mtp_pos_offset;
              pos_dst[2 * m_len + i] = pos_ids_3xT[2 * num_tokens + c0 + i] +
                                       eng_cfg_.mtp_pos_offset;
            } else {
              const int32_t p = pos_before + i + eng_cfg_.mtp_pos_offset;
              pos_dst[0 * m_len + i] = p;
              pos_dst[1 * m_len + i] = p;
              pos_dst[2 * m_len + i] = p;
            }
          }
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_pos_ids, pos_dst,
                              static_cast<size_t>(m_len) * 3 * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_slot_mapping, slot_dst,
                              static_cast<size_t>(m_len) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
          r_st = impl_->run_mtp_kv_only(rt, rt.embed_dev + H, rt.x_hc, m_before,
                                        m_len, model_cfg_, stream);
          if (!r_st.is_ok())
            return r_st;
        }
      }

      r_st = launch_qwen4_select_row(rt.x_hc, rt.last_hc, nullptr, c_len - 1,
                                     model_cfg_.hc_hidden_size(), stream);
      if (!r_st.is_ok())
        return r_st;

      if (is_last_chunk) {
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                                          sizeof(float), cudaMemcpyHostToDevice,
                                          stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_rand_u_res, r0.h_rand_u_res_pin.data(),
                            sizeof(float), cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_temperatures,
                                          r0.h_temps_pin.data(), sizeof(float),
                                          cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_p, r0.h_top_p_pin.data(),
                                          sizeof(float), cudaMemcpyHostToDevice,
                                          stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_k, r0.h_top_k_pin.data(),
                                          sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream));
        r_st = impl_->run_lm_head_and_sample(rt, rt.weights.final_mixer,
                                             rt.last_hc, 1, 0, temperature,
                                             false, model_cfg_, stream);
        if (!r_st.is_ok())
          return r_st;
        if (rank == 0) {
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.h_sample_out_pin.data(), rt.d_accepted_tokens,
                              sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.h_sample_out_pin.data() + 1,
                                            rt.d_stop_flag, sizeof(uint32_t),
                                            cudaMemcpyDeviceToHost, stream));
        }
      }
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
      rt.async_restore_evts = LayerRestoreEvents{};
      return Status::ok();
    });
    if (!st.is_ok())
      return st;
    if (c0 == 0) {
      auto fst = impl_->prefix_cache.finalize_async_restore(-1);
      if (!fst.is_ok())
        return fst;
    }

    Qwen4HostTables::advance_ctx(sl.ple_ctx, token_ids + c0, c_len);
    sl.active_tokens.insert(sl.active_tokens.end(), token_ids + c0,
                            token_ids + c0 + c_len);
    sl.main_kv_len += c_len;
    sl.next_text_pos = (pos_ids_3xT != nullptr)
                           ? std::max(sl.next_text_pos, chunk_max_pos + 1)
                           : (pos_before + c_len);
    sl.mrope_pos_delta = sl.next_text_pos - sl.main_kv_len;
    if (mtp_synced) {
      sl.mtp_kv_len += ((kv_before > 0) ? 1 : 0) + (c_len - 1);
    }
    if (hit_checkpoint) {
      auto cst = save_prefix_checkpoint(slot_id);
      if (!cst.is_ok())
        return cst;
    }
    c0 = c_end;
    cursor_inout = c0;
    ++chunks_done;
  }

  done_out = (cursor_inout >= num_tokens);
  if (done_out) {
    first_token_out = impl_->ranks[0]->h_sample_out_pin[0];
    sl.pending_tok = first_token_out;
    const bool hit_eos = (impl_->ranks[0]->h_sample_out_pin[1] != 0);
    if (stats_out) {
      const auto t1 = std::chrono::steady_clock::now();
      stats_out->tokens_emitted = 1;
      stats_out->draft_tokens_proposed = 0;
      stats_out->draft_tokens_accepted = 0;
      stats_out->hit_eos = hit_eos;
      stats_out->elapsed_ms =
          std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
  } else if (stats_out) {
    const auto t1 = std::chrono::steady_clock::now();
    stats_out->tokens_emitted = 0;
    stats_out->elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
  return Status::ok();
}

Status Qwen4DualGpuEngine::decode_step(float temperature,
                                       int32_t &next_token_out,
                                       Qwen4StepStats *stats_out,
                                       int32_t slot_id, float top_p,
                                       int32_t top_k) {
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  if (sl.pending_tok < 0) {
    return Status::error(-1, "decode_step called before prefill");
  }
  if (sl.main_kv_len + 1 > eng_cfg_.max_seq_len) {
    return Status::error(-1, "Sequence reached max_seq_len");
  }

  const auto t0 = std::chrono::steady_clock::now();
  const int32_t H = model_cfg_.hidden_size;
  const int32_t tok = sl.pending_tok;
  const int32_t kv_before = sl.main_kv_len;
  const float u_rand = Impl::next_uniform(rng_state_);

  auto page_st = ensure_slot_pages(slot_id, (kv_before + 1 + kKvPageSize - 1) /
                                                kKvPageSize);
  if (!page_st.is_ok())
    return page_st;

  auto &r0 = *impl_->ranks[0];
  const auto t_ple0 = std::chrono::steady_clock::now();
  impl_->host_tables.lookup_embed(&tok, 1, r0.h_embed_pin.data());
  if (impl_->host_tables.has_ple()) {
    impl_->host_tables.lookup_ple_ngram(&tok, 1, sl.ple_ctx,
                                        r0.h_ple_pin.data());
  }
  const auto t_ple1 = std::chrono::steady_clock::now();
  r0.h_slot_pin[0] =
      sl.page_table[static_cast<size_t>(kv_before >> 4)] * kKvPageSize +
      (kv_before & 15);
  r0.h_pos_pin[0] = sl.next_text_pos;
  r0.h_pos_pin[1] = sl.next_text_pos;
  r0.h_pos_pin[2] = sl.next_text_pos;
  r0.h_rand_u_pin[0] = u_rand;
  r0.h_rand_u_res_pin[0] = Impl::next_uniform(rng_state_);
  r0.h_temps_pin[0] = temperature;
  r0.h_top_p_pin[0] = top_p;
  r0.h_top_k_pin[0] = top_k;
  r0.h_kv_lens_pin[0] = kv_before;

  const auto dev_bkt = Impl::make_dev_kv_bucket(
      &kv_before, 1, 1, model_cfg_.indexer_budget, r0.attn_ws.max_comp_blocks);

  auto st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
    rt.bind_slot(slot_id);
    cudaStream_t stream = rt.stream.get();

    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin.data(),
                                      static_cast<size_t>(H) * sizeof(uint16_t),
                                      cudaMemcpyHostToDevice, stream));
    if (impl_->host_tables.has_ple()) {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.ple_emb_dev, r0.h_ple_pin.data(),
                          static_cast<size_t>(H) * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, stream));
    }
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                                      3 * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin.data(),
                                      sizeof(int32_t), cudaMemcpyHostToDevice,
                                      stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                                      sizeof(float), cudaMemcpyHostToDevice,
                                      stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u_res,
                                      r0.h_rand_u_res_pin.data(), sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_temperatures, r0.h_temps_pin.data(),
                                      sizeof(float), cudaMemcpyHostToDevice,
                                      stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_p, r0.h_top_p_pin.data(),
                                      sizeof(float), cudaMemcpyHostToDevice,
                                      stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_k, r0.h_top_k_pin.data(),
                                      sizeof(int32_t), cudaMemcpyHostToDevice,
                                      stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_kv_lens, r0.h_kv_lens_pin.data(),
                                      sizeof(int32_t), cudaMemcpyHostToDevice,
                                      stream));

    Status r_st;
    if (eng_cfg_.use_cuda_graph && dev_bkt.active) {
      const GraphKey gk = make_graph_key(
          StepKind::DecodeVerify, Qwen4GraphTag::DecodeSingleWhole, 1, 1,
          slot_id, static_cast<uint32_t>(dev_bkt.bucket_key));
      r_st = rt.graph_pool.launch_or_capture(
          gk, stream, [&](cudaStream_t cap_s) -> Status {
            auto ws = launch_qwen4_init_hc(rt.embed_dev, rt.x_hc, 1, H, cap_s);
            if (!ws.is_ok())
              return ws;
            bool p_flag = false;
            ws = impl_->run_main_layer_range(
                rt, 0, model_cfg_.num_hidden_layers, 1, kv_before,
                /*update_state=*/true, eng_cfg_.force_fp32_gdn_verify, p_flag,
                model_cfg_, cap_s, &dev_bkt);
            if (!ws.is_ok())
              return ws;
            if (p_flag) {
              ws = launch_mhc_post_inject(rt.x_hc, rt.sub_out_reduced, nullptr,
                                          rt.shared_out, rt.shared_gate_logit,
                                          rt.alpha_inj, 1, H, cap_s);
              if (!ws.is_ok())
                return ws;
            }
            ws = launch_qwen4_select_row(rt.x_hc, rt.last_hc, nullptr, 0,
                                         model_cfg_.hc_hidden_size(), cap_s);
            if (!ws.is_ok())
              return ws;
            if (rt.dflash2.active) {
              ws = rt.dflash2.materialize_context_kv_single(
                  slot_id, 1, kv_before, rt.d_kv_lens, nullptr, &rt.lin_ws,
                  cap_s);
              if (!ws.is_ok())
                return ws;
            }
            return impl_->run_lm_head_and_sample(rt, rt.weights.final_mixer,
                                                 rt.last_hc, 1, 0, temperature,
                                                 false, model_cfg_, cap_s);
          });
    } else {
      r_st = impl_->run_main_40_layers(rt, 1, kv_before, /*update_state=*/true,
                                       eng_cfg_, model_cfg_);
      if (!r_st.is_ok())
        return r_st;

      auto run_decode_tail = [&](cudaStream_t s) -> Status {
        auto ds = launch_qwen4_select_row(rt.x_hc, rt.last_hc, nullptr, 0,
                                          model_cfg_.hc_hidden_size(), s);
        if (!ds.is_ok())
          return ds;
        if (rt.dflash2.active) {
          ds = rt.dflash2.materialize_context_kv_single(
              slot_id, 1, kv_before, rt.d_kv_lens, nullptr, &rt.lin_ws, s);
          if (!ds.is_ok())
            return ds;
        }
        return impl_->run_lm_head_and_sample(rt, rt.weights.final_mixer,
                                             rt.last_hc, 1, 0, temperature,
                                             false, model_cfg_, s);
      };
      if (eng_cfg_.use_cuda_graph) {
        const GraphKey gk =
            make_graph_key(StepKind::DecodeVerify,
                           Qwen4GraphTag::DecodeSingleTail, 1, 1, slot_id);
        r_st = rt.graph_pool.launch_or_capture(gk, stream, run_decode_tail);
      } else {
        r_st = run_decode_tail(stream);
      }
    }
    if (!r_st.is_ok())
      return r_st;

    if (rank == 0) {
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.h_sample_out_pin.data(),
                                        rt.d_accepted_tokens, sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.h_sample_out_pin.data() + 1,
                                        rt.d_stop_flag, sizeof(uint32_t),
                                        cudaMemcpyDeviceToHost, stream));
    }
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
    return Status::ok();
  });
  if (!st.is_ok())
    return st;

  Qwen4HostTables::advance_ctx(sl.ple_ctx, &tok, 1);
  sl.active_tokens.push_back(tok);
  sl.main_kv_len += 1;
  sl.next_text_pos += 1;
  next_token_out = impl_->ranks[0]->h_sample_out_pin[0];
  sl.pending_tok = next_token_out;
  const bool hit_eos = (impl_->ranks[0]->h_sample_out_pin[1] != 0);

  if (stats_out) {
    const auto t1 = std::chrono::steady_clock::now();
    stats_out->tokens_emitted = 1;
    stats_out->draft_tokens_proposed = 0;
    stats_out->draft_tokens_accepted = 0;
    stats_out->hit_eos = hit_eos;
    stats_out->elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats_out->ple_host_ms =
        std::chrono::duration<double, std::milli>(t_ple1 - t_ple0).count();
    stats_out->verify_ms =
        std::chrono::duration<double, std::milli>(t1 - t_ple1).count();
  }
  return Status::ok();
}

Status Qwen4DualGpuEngine::mtp_step(int32_t num_draft_k, float temperature,
                                    std::vector<int32_t> &accepted_out,
                                    Qwen4StepStats *stats_out, int32_t slot_id,
                                    float top_p, int32_t top_k) {
  if (!has_mtp_ || num_draft_k <= 0) {
    int32_t tok = -1;
    auto st = decode_step(temperature, tok, stats_out, slot_id, top_p, top_k);
    if (st.is_ok())
      accepted_out.push_back(tok);
    return st;
  }
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  if (sl.pending_tok < 0) {
    return Status::error(-1, "mtp_step called before prefill");
  }
  const int32_t max_spec_k =
      use_dflash2_ ? std::min(eng_cfg_.max_mtp_k, dflash_cfg_.block_size - 1)
                   : eng_cfg_.max_mtp_k;
  const int32_t K = std::min(num_draft_k, max_spec_k);
  const int32_t W = K + 1;
  if (sl.main_kv_len + W > eng_cfg_.max_seq_len) {
    return Status::error(-1, "Sequence approaching max_seq_len");
  }
  auto page_st = ensure_slot_pages(
      slot_id, (sl.main_kv_len + W + kKvPageSize - 1) / kKvPageSize);
  if (!page_st.is_ok())
    return page_st;

  const auto t0 = std::chrono::steady_clock::now();
  const int32_t H = model_cfg_.hidden_size;
  auto &r0 = *impl_->ranks[0];

  std::array<int32_t, kMaxExchangeTokens> verify_tokens{};
  verify_tokens[0] = sl.pending_tok;

  bool use_whole_draft = false;
  if (use_dflash2_) {
    // Phase 1 (DFlash2): Single parallel block-diffusion pass proposing all K
    // draft tokens via 5L sliding-window GQA + dynamic conv + Host UVA
    // candidate selector. One captured CUDA Graph covers ALL context lengths!
    use_whole_draft = static_cast<bool>(impl_->h_embed_uva);
    r0.h_draft_tok_pin[0] = sl.pending_tok;
    r0.h_kv_lens_pin[0] = sl.main_kv_len;
    r0.h_temps_pin[0] = temperature;
    for (int32_t s = 0; s < K; ++s) {
      r0.h_rand_u_pin[s] = Impl::next_uniform(rng_state_);
    }

    auto st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
      CudaDeviceGuard guard(dev_id);
      auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
      rt.bind_slot(slot_id);
      cudaStream_t stream = rt.stream.get();

      auto bst =
          rt.dflash2.bind_slots(std::span<const int32_t>{&slot_id, 1}, stream);
      if (!bst.is_ok())
        return bst;
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.dflash2.d_anchor_tokens, r0.h_draft_tok_pin.data(),
                          sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.dflash2.d_prefix_lens, r0.h_kv_lens_pin.data(),
                          sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_temperatures,
                                        r0.h_temps_pin.data(), sizeof(float),
                                        cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                                        static_cast<size_t>(K) * sizeof(float),
                                        cudaMemcpyHostToDevice, stream));

      const auto pkt_ex = impl_->make_dflash2_exchanger(rt);
      ICommunicator *df_comm =
          (rt.shard.dflash_out_op == TransitionOp::AllReduce &&
           rt.dflash_comm != nullptr)
              ? rt.dflash_comm->comm
              : nullptr;

      auto run_dflash_draft = [&](cudaStream_t cap_s) -> Status {
        const auto *emb_uva =
            reinterpret_cast<const __nv_bfloat16 *>(rt.d_embed_uva);
        auto ds = rt.dflash2.draft_step(
            /*batch_size=*/1, /*block_size=*/W, emb_uva,
            impl_->dflash_codebooks, rt.weights.lm_head,
            rt.weights.lm_head_draft_i4, rt.weights.vocab_start,
            rt.weights.vocab_local, rt.lm_logits, rt.topk_ws, rt.local_pkts,
            rt.pkt_rank0, rt.pkt_rank1, pkt_ex, df_comm, &rt.lin_ws,
            rt.d_rand_u, temperature, rt.d_draft_tokens, rt.d_draft_probs,
            cap_s, rt.d_temperatures);
        if (!ds.is_ok())
          return ds;
        if (rt.d_embed_uva != nullptr) {
          dflash2_fill_verify_embeds_kernel<<<W, 256, 0, cap_s>>>(
              rt.d_embed_uva, rt.dflash2.d_anchor_tokens, rt.d_draft_tokens, W,
              H, rt.embed_dev);
          EDGENG_CUDA_CHECK(cudaGetLastError());
        }
        return Status::ok();
      };

      Status r_st;
      if (eng_cfg_.use_cuda_graph && rt.d_embed_uva != nullptr) {
        const GraphKey gk = make_graph_key(
            StepKind::MtpDraft, Qwen4GraphTag::DFlash2SingleDraft, 1, W);
        r_st = rt.graph_pool.launch_or_capture(gk, stream, run_dflash_draft);
      } else {
        r_st = run_dflash_draft(stream);
      }
      if (!r_st.is_ok())
        return r_st;

      if (rank == 0) {
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.h_sample_out_pin.data(), rt.d_draft_tokens,
                            static_cast<size_t>(K) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream));
      }
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
      return Status::ok();
    });
    if (!st.is_ok())
      return st;

    for (int32_t s = 0; s < K; ++s) {
      verify_tokens[static_cast<size_t>(s + 1)] = r0.h_sample_out_pin[s];
    }
  } else {
    // Phase 1: Whole-Draft Single CUDA Graph for all K draft steps via UVA
    // embed_tokens lookup (eliminates K-1 host sync roundtrips & Phase-2 embed
    // H2D!). Falls back to per-step rollout only at the sparse/dense transition
    // boundary or when temperature > 0 / CUDA Graph disabled.
    const int32_t m_kv_end = sl.mtp_kv_len + K - 1;
    const auto whole_d_bkt = Impl::make_dev_kv_bucket(
        &m_kv_end, 1, 1, model_cfg_.indexer_budget, r0.attn_ws.max_comp_blocks);
    const bool same_regime =
        ((sl.mtp_kv_len + 1 <= model_cfg_.indexer_budget) ==
         (sl.mtp_kv_len + K <= model_cfg_.indexer_budget));
    use_whole_draft = eng_cfg_.use_cuda_graph &&
                      static_cast<bool>(impl_->h_embed_uva) &&
                      whole_d_bkt.active && same_regime;

    if (use_whole_draft) {
      const int32_t m_kv0 = sl.mtp_kv_len;
      const int32_t m_pos0 =
          m_kv0 + sl.mrope_pos_delta + eng_cfg_.mtp_pos_offset;
      impl_->host_tables.lookup_embed(&verify_tokens[0], 1,
                                      r0.h_embed_pin.data());
      r0.h_slot_pin[0] =
          sl.page_table[static_cast<size_t>(m_kv0 >> 4)] * kKvPageSize +
          (m_kv0 & 15);
      r0.h_pos_pin[0] = m_pos0;
      r0.h_pos_pin[1] = m_pos0;
      r0.h_pos_pin[2] = m_pos0;
      r0.h_kv_lens_pin[0] = m_kv0;
      r0.h_temps_pin[0] = temperature;
      r0.h_top_p_pin[0] = top_p;
      r0.h_top_k_pin[0] = top_k;
      for (int32_t s = 0; s < K; ++s) {
        r0.h_rand_u_pin[s] = Impl::next_uniform(rng_state_);
        r0.h_rand_u_res_pin[s] = Impl::next_uniform(rng_state_);
      }

      auto st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
        CudaDeviceGuard guard(dev_id);
        auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
        rt.bind_slot(slot_id);
        cudaStream_t stream = rt.stream.get();

        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin.data(),
                            static_cast<size_t>(H) * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                                          3 * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_slot_mapping,
                                          r0.h_slot_pin.data(), sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                            static_cast<size_t>(K) * sizeof(float),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_rand_u_res, r0.h_rand_u_res_pin.data(),
                            static_cast<size_t>(K) * sizeof(float),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_temperatures,
                                          r0.h_temps_pin.data(), sizeof(float),
                                          cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_p, r0.h_top_p_pin.data(),
                                          sizeof(float), cudaMemcpyHostToDevice,
                                          stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_k, r0.h_top_k_pin.data(),
                                          sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_kv_lens, r0.h_kv_lens_pin.data(),
                                          sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream));

        const GraphKey gk = make_graph_key(
            StepKind::MtpDraft, Qwen4GraphTag::MtpSingleWholeK, 1, K, slot_id,
            static_cast<uint32_t>(whole_d_bkt.bucket_key));
        Qwen4DraftUvaSlots uva_slots;
        uva_slots.page_tables[0] = rt.page_table;
        uva_slots.batch_size = 1;

        auto r_st = rt.graph_pool.launch_or_capture(
            gk, stream, [&](cudaStream_t cap_s) -> Status {
              for (int32_t s = 0; s < K; ++s) {
                const __nv_bfloat16 *emb_s =
                    rt.embed_dev + static_cast<size_t>(s) * H;
                const __nv_bfloat16 *hc_s = (s == 0) ? rt.last_hc : rt.mtp_hc;
                auto ds = impl_->run_mtp_draft_step_on_stream(
                    rt, emb_s, hc_s, m_kv_end, temperature, s, model_cfg_,
                    cap_s, &whole_d_bkt);
                if (!ds.is_ok())
                  return ds;
                ds = launch_qwen4_uva_draft_prep(
                    {.d_embed_uva = rt.d_embed_uva,
                     .vocab_size = model_cfg_.vocab_size,
                     .hidden_size = H,
                     .d_sampled_tokens = rt.d_accepted_tokens,
                     .d_draft_tokens = rt.d_draft_tokens,
                     .verify_embed_dev = rt.embed_dev,
                     .d_kv_lens = rt.d_kv_lens,
                     .d_pos_ids = rt.d_pos_ids,
                     .d_slot_mapping = rt.d_slot_mapping,
                     .slots = uva_slots,
                     .draft_step = s,
                     .K = K,
                     .W = W,
                     .advance_state = (s + 1 < K)},
                    cap_s);
                if (!ds.is_ok())
                  return ds;
              }
              return Status::ok();
            });
        if (!r_st.is_ok())
          return r_st;

        if (rank == 0) {
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.h_sample_out_pin.data(), rt.d_draft_tokens,
                              static_cast<size_t>(K) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, stream));
        }
        EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
        return Status::ok();
      });
      if (!st.is_ok())
        return st;

      for (int32_t s = 0; s < K; ++s) {
        verify_tokens[static_cast<size_t>(s + 1)] = r0.h_sample_out_pin[s];
      }
    } else {
      for (int32_t s = 0; s < K; ++s) {
        const int32_t cur_tok = verify_tokens[static_cast<size_t>(s)];
        const int32_t m_kv_before = sl.mtp_kv_len + s;
        const int32_t m_pos =
            m_kv_before + sl.mrope_pos_delta + eng_cfg_.mtp_pos_offset;
        const float u_d = Impl::next_uniform(rng_state_);

        impl_->host_tables.lookup_embed(&cur_tok, 1, r0.h_embed_pin.data());
        r0.h_slot_pin[0] =
            sl.page_table[static_cast<size_t>(m_kv_before >> 4)] * kKvPageSize +
            (m_kv_before & 15);
        r0.h_pos_pin[0] = m_pos;
        r0.h_pos_pin[1] = m_pos;
        r0.h_pos_pin[2] = m_pos;
        r0.h_rand_u_pin[0] = u_d;
        r0.h_rand_u_res_pin[0] = Impl::next_uniform(rng_state_);
        r0.h_temps_pin[0] = temperature;
        r0.h_top_p_pin[0] = top_p;
        r0.h_top_k_pin[0] = top_k;
        r0.h_kv_lens_pin[0] = m_kv_before;
        const auto d_bkt = Impl::make_dev_kv_bucket(&m_kv_before, 1, 1,
                                                    model_cfg_.indexer_budget,
                                                    r0.attn_ws.max_comp_blocks);

        auto st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
          CudaDeviceGuard guard(dev_id);
          auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
          rt.bind_slot(slot_id);
          cudaStream_t stream = rt.stream.get();

          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin.data(),
                              static_cast<size_t>(H) * sizeof(uint16_t),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                                            3 * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin.data(),
                              sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                                            sizeof(float),
                                            cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_rand_u_res, r0.h_rand_u_res_pin.data(),
                              sizeof(float), cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_temperatures, r0.h_temps_pin.data(),
                              sizeof(float), cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_p, r0.h_top_p_pin.data(),
                                            sizeof(float),
                                            cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_k, r0.h_top_k_pin.data(),
                                            sizeof(int32_t),
                                            cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_kv_lens, r0.h_kv_lens_pin.data(),
                              sizeof(int32_t), cudaMemcpyHostToDevice, stream));

          const __nv_bfloat16 *hc_in = (s == 0) ? rt.last_hc : rt.mtp_hc;
          auto r_st = impl_->run_mtp_layer(
              rt, rt.embed_dev, hc_in, m_kv_before, 1, /*do_sample=*/true,
              temperature, s, eng_cfg_.use_cuda_graph, model_cfg_, &d_bkt);
          if (!r_st.is_ok())
            return r_st;

          if (rank == 0) {
            EDGENG_CUDA_CHECK(cudaMemcpyAsync(
                rt.h_sample_out_pin.data(), rt.d_accepted_tokens,
                sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
          }
          EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
          return Status::ok();
        });
        if (!st.is_ok())
          return st;

        verify_tokens[static_cast<size_t>(s + 1)] = r0.h_sample_out_pin[0];
      }
    }
  }
  const auto t_after_draft = std::chrono::steady_clock::now();

  if (!use_whole_draft) {
    impl_->host_tables.lookup_embed(verify_tokens.data(), W,
                                    r0.h_embed_pin.data());
  }
  if (impl_->host_tables.has_ple()) {
    impl_->host_tables.lookup_ple_ngram(verify_tokens.data(), W, sl.ple_ctx,
                                        r0.h_ple_pin.data());
  }
  const auto t_after_ple = std::chrono::steady_clock::now();
  const int32_t kv_before = sl.main_kv_len;
  const bool fuse_mtp_catchup =
      has_builtin_mtp_ && (sl.mtp_kv_len + 1 == sl.main_kv_len);
  for (int32_t i = 0; i < W; ++i) {
    const int32_t lpos = kv_before + i;
    r0.h_slot_pin[i] =
        sl.page_table[static_cast<size_t>(lpos >> 4)] * kKvPageSize +
        (lpos & 15);
    r0.h_pos_pin[0 * W + i] = sl.next_text_pos + i;
    r0.h_pos_pin[1 * W + i] = sl.next_text_pos + i;
    r0.h_pos_pin[2 * W + i] = sl.next_text_pos + i;
    r0.h_rand_u_pin[i] = Impl::next_uniform(rng_state_);
    r0.h_rand_u_res_pin[i] = Impl::next_uniform(rng_state_);
  }
  r0.h_temps_pin[0] = temperature;
  r0.h_top_p_pin[0] = top_p;
  r0.h_top_k_pin[0] = top_k;
  if (!use_whole_draft) {
    for (int32_t j = 0; j < K; ++j) {
      r0.h_draft_tok_pin[j] = verify_tokens[static_cast<size_t>(j + 1)];
    }
  }
  r0.h_kv_lens_pin[0] = kv_before;
  const auto v_bkt = Impl::make_dev_kv_bucket(
      &kv_before, 1, W, model_cfg_.indexer_budget, r0.attn_ws.max_comp_blocks);

  auto st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
    rt.bind_slot(slot_id);
    cudaStream_t stream = rt.stream.get();

    if (!use_whole_draft) {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin.data(),
                          static_cast<size_t>(W) * H * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.d_draft_tokens, r0.h_draft_tok_pin.data(),
                          static_cast<size_t>(K) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));
    }
    if (impl_->host_tables.has_ple()) {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.ple_emb_dev, r0.h_ple_pin.data(),
                          static_cast<size_t>(W) * H * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, stream));
    }
    EDGENG_CUDA_CHECK(
        cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                        static_cast<size_t>(W) * 3 * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin.data(),
                                      static_cast<size_t>(W) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                                      static_cast<size_t>(W) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u_res,
                                      r0.h_rand_u_res_pin.data(),
                                      static_cast<size_t>(W) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_temperatures, r0.h_temps_pin.data(),
                                      sizeof(float), cudaMemcpyHostToDevice,
                                      stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_p, r0.h_top_p_pin.data(),
                                      sizeof(float), cudaMemcpyHostToDevice,
                                      stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_k, r0.h_top_k_pin.data(),
                                      sizeof(int32_t), cudaMemcpyHostToDevice,
                                      stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_kv_lens, r0.h_kv_lens_pin.data(),
                                      sizeof(int32_t), cudaMemcpyHostToDevice,
                                      stream));

    auto run_verify_tail = [&](cudaStream_t s) -> Status {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.hc_verify, rt.x_hc,
                          static_cast<size_t>(W) * model_cfg_.hc_hidden_size() *
                              sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToDevice, s));
      auto vs =
          impl_->run_lm_head_and_sample(rt, rt.weights.final_mixer, rt.x_hc, W,
                                        K, temperature, false, model_cfg_, s);
      if (!vs.is_ok())
        return vs;
      vs = impl_->run_fast_commit_on_rank(rt, W, model_cfg_, s);
      if (!vs.is_ok())
        return vs;
      if (fuse_mtp_catchup) {
        // Fused KV-only MTP catch-up gated on device by `*d_num_accept - 1`:
        // eliminates Phase-3 eager launch + host sync roundtrip completely!
        vs = impl_->run_mtp_kv_only(
            rt, rt.embed_dev + H, rt.hc_verify, kv_before, K, model_cfg_, s,
            /*d_kv_ptr=*/rt.d_kv_lens, /*d_valid_accept=*/rt.d_num_accept,
            /*pos_stride=*/W, /*pos_offset=*/eng_cfg_.mtp_pos_offset);
      } else if (rt.dflash2.active) {
        // Fused device-gated DFlash2 context KV commit inside Verify Graph:
        // materializes exact `d_num_accept` accepted rows into the 5L sliding
        // ring buffer with zero host sync or Phase-3 catch-up!
        vs = rt.dflash2.materialize_context_kv_single(
            slot_id, W, kv_before, /*d_pos_start=*/rt.d_kv_lens,
            /*d_num_valid=*/rt.d_num_accept, &rt.lin_ws, s);
      }
      return vs;
    };

    Status r_st;
    if (eng_cfg_.use_cuda_graph && v_bkt.active) {
      const uint32_t vid = static_cast<uint32_t>(
          v_bkt.bucket_key | (eng_cfg_.force_fp32_gdn_verify ? (1 << 12) : 0) |
          (fuse_mtp_catchup ? (1 << 13) : 0));
      const GraphKey gk =
          make_graph_key(StepKind::DecodeVerify,
                         Qwen4GraphTag::VerifySingleWhole, 1, W, slot_id, vid);
      r_st = rt.graph_pool.launch_or_capture(
          gk, stream, [&](cudaStream_t cap_s) -> Status {
            auto ws = launch_qwen4_init_hc(rt.embed_dev, rt.x_hc, W, H, cap_s);
            if (!ws.is_ok())
              return ws;
            bool p_flag = false;
            ws = impl_->run_main_layer_range(
                rt, 0, model_cfg_.num_hidden_layers, W, kv_before,
                /*update_state=*/false, eng_cfg_.force_fp32_gdn_verify, p_flag,
                model_cfg_, cap_s, &v_bkt);
            if (!ws.is_ok())
              return ws;
            if (p_flag) {
              ws = launch_mhc_post_inject(rt.x_hc, rt.sub_out_reduced, nullptr,
                                          rt.shared_out, rt.shared_gate_logit,
                                          rt.alpha_inj, W, H, cap_s);
              if (!ws.is_ok())
                return ws;
            }
            return run_verify_tail(cap_s);
          });
    } else {
      r_st = impl_->run_main_40_layers(rt, W, kv_before, /*update_state=*/false,
                                       eng_cfg_, model_cfg_);
      if (!r_st.is_ok())
        return r_st;
      if (eng_cfg_.use_cuda_graph) {
        const GraphKey gk = make_graph_key(
            StepKind::DecodeVerify, Qwen4GraphTag::VerifySingleTail, 1, W,
            slot_id, fuse_mtp_catchup ? 1u : 0u);
        r_st = rt.graph_pool.launch_or_capture(gk, stream, run_verify_tail);
      } else {
        r_st = run_verify_tail(stream);
      }
    }
    if (!r_st.is_ok())
      return r_st;

    if (rank == 0) {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.h_sample_out_pin.data(), rt.d_accepted_tokens,
                          static_cast<size_t>(W) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.h_sample_out_pin.data() + W,
                                        rt.d_num_accept, sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.h_sample_out_pin.data() + W + 1,
                                        rt.d_stop_flag, sizeof(uint32_t),
                                        cudaMemcpyDeviceToHost, stream));
    }
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
    return Status::ok();
  });
  if (!st.is_ok())
    return st;

  const auto t_after_verify = std::chrono::steady_clock::now();
  const int32_t n_accept = std::clamp(r0.h_sample_out_pin[W], 1, W);
  const bool hit_eos = (r0.h_sample_out_pin[W + 1] != 0);

  for (int32_t i = 0; i < n_accept; ++i) {
    accepted_out.push_back(r0.h_sample_out_pin[i]);
  }

  Qwen4HostTables::advance_ctx(sl.ple_ctx, verify_tokens.data(), n_accept);
  sl.active_tokens.insert(sl.active_tokens.end(), verify_tokens.data(),
                          verify_tokens.data() + n_accept);
  sl.main_kv_len += n_accept;
  sl.next_text_pos += n_accept;
  sl.pending_tok = r0.h_sample_out_pin[n_accept - 1];

  if (has_builtin_mtp_ && !fuse_mtp_catchup && n_accept > 1) {
    const int32_t catch_n = n_accept - 1;
    const int32_t m_before = sl.mtp_kv_len + 1;
    for (int32_t i = 0; i < catch_n; ++i) {
      const int32_t lpos = m_before + i;
      r0.h_slot_pin[i] =
          sl.page_table[static_cast<size_t>(lpos >> 4)] * kKvPageSize +
          (lpos & 15);
      const int32_t p =
          m_before + i + sl.mrope_pos_delta + eng_cfg_.mtp_pos_offset;
      r0.h_pos_pin[0 * catch_n + i] = p;
      r0.h_pos_pin[1 * catch_n + i] = p;
      r0.h_pos_pin[2 * catch_n + i] = p;
    }
    st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
      CudaDeviceGuard guard(dev_id);
      auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
      rt.bind_slot(slot_id);
      cudaStream_t stream = rt.stream.get();

      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                          static_cast<size_t>(catch_n) * 3 * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin.data(),
                          static_cast<size_t>(catch_n) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));

      auto r_st = impl_->run_mtp_kv_only(rt, rt.embed_dev + H, rt.hc_verify,
                                         m_before, catch_n, model_cfg_, stream);
      if (!r_st.is_ok())
        return r_st;
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
      return Status::ok();
    });
    if (!st.is_ok())
      return st;
  }
  if (has_builtin_mtp_) {
    sl.mtp_kv_len += n_accept;
  }

  if (stats_out) {
    const auto t1 = std::chrono::steady_clock::now();
    stats_out->tokens_emitted = n_accept;
    stats_out->draft_tokens_proposed = K;
    stats_out->draft_tokens_accepted = n_accept - 1;
    stats_out->hit_eos = hit_eos;
    stats_out->elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats_out->draft_ms =
        std::chrono::duration<double, std::milli>(t_after_draft - t0).count();
    stats_out->ple_host_ms =
        std::chrono::duration<double, std::milli>(t_after_ple - t_after_draft)
            .count();
    stats_out->verify_ms =
        std::chrono::duration<double, std::milli>(t_after_verify - t_after_ple)
            .count();
    stats_out->catchup_ms =
        std::chrono::duration<double, std::milli>(t1 - t_after_verify).count();
  }
  return Status::ok();
}

Status Qwen4DualGpuEngine::step_batch(const std::vector<BatchedStepItem> &items,
                                      std::vector<BackendStepOutput> &outs) {
  const int32_t B = static_cast<int32_t>(items.size());
  outs.assign(static_cast<size_t>(B), BackendStepOutput{});
  if (B == 0)
    return Status::ok();

  // Fast single-slot path: preserves 100% full CUDA Graph speed for B == 1!
  if (B == 1) {
    Qwen4StepStats stats;
    Status st;
    if (has_mtp_ && items[0].mtp_k > 0) {
      st = mtp_step(items[0].mtp_k, items[0].temperature, outs[0].token_ids,
                    &stats, items[0].slot_id, items[0].top_p, items[0].top_k);
    } else {
      int32_t tok = -1;
      st = decode_step(items[0].temperature, tok, &stats, items[0].slot_id,
                       items[0].top_p, items[0].top_k);
      if (st.is_ok())
        outs[0].token_ids.push_back(tok);
    }
    if (!st.is_ok())
      return st;
    outs[0].draft_proposed = stats.draft_tokens_proposed;
    outs[0].draft_accepted = stats.draft_tokens_accepted;
    outs[0].hit_eos = stats.hit_eos;
    outs[0].elapsed_ms = stats.elapsed_ms;
    return Status::ok();
  }

  if (B > kMaxBatchSlots) {
    return Status::error(-1, "step_batch exceeds max_batch_slots");
  }

  // Cap uniform K so total batched verify tokens T = B * (K + 1) <= 8!
  const int32_t max_k_for_b = (kMaxExchangeTokens / B) - 1;
  const int32_t max_spec_k =
      use_dflash2_ ? std::min(eng_cfg_.max_mtp_k, dflash_cfg_.block_size - 1)
                   : eng_cfg_.max_mtp_k;
  int32_t K = has_mtp_ ? std::min(max_spec_k, max_k_for_b) : 0;
  for (const auto &it : items) {
    K = std::min(K, std::max(0, it.mtp_k));
  }
  const int32_t W = K + 1;
  const int32_t T = B * W;
  const int32_t H = model_cfg_.hidden_size;
  const int32_t hc_dim = model_cfg_.hc_hidden_size();
  const auto t0 = std::chrono::steady_clock::now();

  std::array<int32_t, kMaxBatchSlots> slot_ids{};
  std::array<int32_t, kMaxBatchSlots> kv_lens{};
  std::array<int32_t, kMaxBatchSlots> mtp_kv_lens{};
  std::array<float, kMaxBatchSlots> temps{};
  std::array<float, kMaxBatchSlots> top_ps{};
  std::array<int32_t, kMaxBatchSlots> top_ks{};
  std::array<std::array<int32_t, kMaxExchangeTokens>, kMaxBatchSlots>
      verify_tokens{};

  for (int32_t b = 0; b < B; ++b) {
    const int32_t sid = items[static_cast<size_t>(b)].slot_id;
    if (sid < 0 || sid >= static_cast<int32_t>(slots_.size())) {
      return Status::error(-1, "Invalid slot_id in step_batch");
    }
    const auto &sl = slots_[static_cast<size_t>(sid)];
    if (sl.pending_tok < 0) {
      return Status::error(-1, "step_batch called on unprefilled slot");
    }
    if (sl.main_kv_len + W > eng_cfg_.max_seq_len) {
      return Status::error(-1, "Sequence reached max_seq_len in step_batch");
    }
    auto page_st = ensure_slot_pages(
        sid, (sl.main_kv_len + W + kKvPageSize - 1) / kKvPageSize);
    if (!page_st.is_ok())
      return page_st;
    slot_ids[static_cast<size_t>(b)] = sid;
    kv_lens[static_cast<size_t>(b)] = sl.main_kv_len;
    mtp_kv_lens[static_cast<size_t>(b)] = sl.mtp_kv_len;
    temps[static_cast<size_t>(b)] = items[static_cast<size_t>(b)].temperature;
    top_ps[static_cast<size_t>(b)] = items[static_cast<size_t>(b)].top_p;
    top_ks[static_cast<size_t>(b)] = items[static_cast<size_t>(b)].top_k;
    verify_tokens[static_cast<size_t>(b)][0] = sl.pending_tok;
  }

  auto &r0 = *impl_->ranks[0];

  int32_t slot_mask = 0;
  bool fuse_mtp_catchup = (has_builtin_mtp_ && K > 0);
  for (int32_t b = 0; b < B; ++b) {
    slot_mask |= ((slot_ids[b] & 3) << (2 * b));
    r0.h_temps_pin[b] = temps[static_cast<size_t>(b)];
    r0.h_top_p_pin[b] = top_ps[static_cast<size_t>(b)];
    r0.h_top_k_pin[b] = top_ks[static_cast<size_t>(b)];
    if (has_builtin_mtp_ &&
        slots_[static_cast<size_t>(slot_ids[b])].mtp_kv_len + 1 !=
            slots_[static_cast<size_t>(slot_ids[b])].main_kv_len) {
      fuse_mtp_catchup = false;
    }
  }

  // ==========================================================================
  // Phase 1: Batched Speculative Draft (DFlash2 parallel OR 1L MTP K steps)
  // ==========================================================================
  bool used_whole_draft = false;
  if (K > 0 && use_dflash2_) {
    used_whole_draft = static_cast<bool>(impl_->h_embed_uva);
    for (int32_t b = 0; b < B; ++b) {
      r0.h_draft_tok_pin[b] = verify_tokens[static_cast<size_t>(b)][0];
      r0.h_kv_lens_pin[b] = kv_lens[static_cast<size_t>(b)];
      for (int32_t s = 0; s < K; ++s) {
        r0.h_rand_u_pin[b * K + s] = Impl::next_uniform(rng_state_);
      }
    }

    auto st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
      CudaDeviceGuard guard(dev_id);
      auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
      cudaStream_t stream = rt.stream.get();

      auto bst = rt.dflash2.bind_slots(
          std::span<const int32_t>{slot_ids.data(), static_cast<size_t>(B)},
          stream);
      if (!bst.is_ok())
        return bst;
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.dflash2.d_anchor_tokens, r0.h_draft_tok_pin.data(),
                          static_cast<size_t>(B) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.dflash2.d_prefix_lens, r0.h_kv_lens_pin.data(),
                          static_cast<size_t>(B) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_temperatures,
                                        r0.h_temps_pin.data(),
                                        static_cast<size_t>(B) * sizeof(float),
                                        cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                          static_cast<size_t>(B * K) * sizeof(float),
                          cudaMemcpyHostToDevice, stream));

      const auto pkt_ex = impl_->make_dflash2_exchanger(rt);
      ICommunicator *df_comm =
          (rt.shard.dflash_out_op == TransitionOp::AllReduce &&
           rt.dflash_comm != nullptr)
              ? rt.dflash_comm->comm
              : nullptr;

      auto run_dflash_batch = [&](cudaStream_t cap_s) -> Status {
        const auto *emb_uva =
            reinterpret_cast<const __nv_bfloat16 *>(rt.d_embed_uva);
        auto ds = rt.dflash2.draft_step(
            B, W, emb_uva, impl_->dflash_codebooks, rt.weights.lm_head,
            rt.weights.lm_head_draft_i4, rt.weights.vocab_start,
            rt.weights.vocab_local, rt.lm_logits, rt.topk_ws, rt.local_pkts,
            rt.pkt_rank0, rt.pkt_rank1, pkt_ex, df_comm, &rt.lin_ws,
            rt.d_rand_u, 0.0f, rt.d_draft_tokens, rt.d_draft_probs, cap_s,
            rt.d_temperatures);
        if (!ds.is_ok())
          return ds;
        if (rt.d_embed_uva != nullptr) {
          dflash2_fill_verify_embeds_kernel<<<T, 256, 0, cap_s>>>(
              rt.d_embed_uva, rt.dflash2.d_anchor_tokens, rt.d_draft_tokens, W,
              H, rt.embed_dev);
          EDGENG_CUDA_CHECK(cudaGetLastError());
        }
        return Status::ok();
      };

      Status r_st;
      if (eng_cfg_.use_cuda_graph && rt.d_embed_uva != nullptr) {
        const GraphKey gk = make_graph_key(
            StepKind::MtpDraft, Qwen4GraphTag::DFlash2BatchDraft, B, T, W);
        r_st = rt.graph_pool.launch_or_capture(gk, stream, run_dflash_batch);
      } else {
        r_st = run_dflash_batch(stream);
      }
      if (!r_st.is_ok())
        return r_st;

      if (rank == 0) {
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.h_sample_out_pin.data(), rt.d_draft_tokens,
                            static_cast<size_t>(B * K) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream));
      }
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
      return Status::ok();
    });
    if (!st.is_ok())
      return st;

    for (int32_t b = 0; b < B; ++b) {
      for (int32_t s = 0; s < K; ++s) {
        verify_tokens[static_cast<size_t>(b)][static_cast<size_t>(s + 1)] =
            r0.h_sample_out_pin[b * K + s];
      }
    }
  } else if (K > 0) {
    std::array<int32_t, kMaxBatchSlots> ones{};
    std::array<int32_t, kMaxBatchSlots> m_kv_end{};
    bool same_regime = true;
    for (int32_t b = 0; b < B; ++b) {
      ones[static_cast<size_t>(b)] = 1;
      const int32_t mkv0 = slots_[static_cast<size_t>(slot_ids[b])].mtp_kv_len;
      m_kv_end[static_cast<size_t>(b)] = mkv0 + K - 1;
      if ((mkv0 + 1 <= model_cfg_.indexer_budget) !=
          (mkv0 + K <= model_cfg_.indexer_budget)) {
        same_regime = false;
      }
    }

    const auto whole_d_bkt = Impl::make_dev_kv_bucket(
        m_kv_end.data(), B, 1, model_cfg_.indexer_budget,
        r0.attn_ws.max_comp_blocks);
    const bool can_whole_draft = eng_cfg_.use_cuda_graph &&
                                 static_cast<bool>(impl_->h_embed_uva) &&
                                 whole_d_bkt.active && same_regime;

    if (can_whole_draft) {
      used_whole_draft = true;
      std::array<int32_t, kMaxBatchSlots> cur_toks{};
      for (int32_t b = 0; b < B; ++b) {
        const auto &sl = slots_[static_cast<size_t>(slot_ids[b])];
        cur_toks[static_cast<size_t>(b)] =
            verify_tokens[static_cast<size_t>(b)][0];
        const int32_t mkv = sl.mtp_kv_len;
        const int32_t mpos = mkv + sl.mrope_pos_delta + eng_cfg_.mtp_pos_offset;
        r0.h_slot_pin[b] =
            sl.page_table[static_cast<size_t>(mkv >> 4)] * kKvPageSize +
            (mkv & 15);
        r0.h_kv_lens_pin[b] = mkv;
        r0.h_pos_pin[b * 3 + 0] = mpos;
        r0.h_pos_pin[b * 3 + 1] = mpos;
        r0.h_pos_pin[b * 3 + 2] = mpos;
        for (int32_t s = 0; s < K; ++s) {
          r0.h_rand_u_pin[s * B + b] = Impl::next_uniform(rng_state_);
          r0.h_rand_u_res_pin[s * B + b] = Impl::next_uniform(rng_state_);
        }
      }
      impl_->host_tables.lookup_embed(cur_toks.data(), B,
                                      r0.h_embed_pin.data());

      auto st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
        CudaDeviceGuard guard(dev_id);
        auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
        cudaStream_t stream = rt.stream.get();

        __nv_bfloat16 *draft_emb_buf =
            rt.embed_dev + static_cast<size_t>(32) * H;
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(draft_emb_buf, r0.h_embed_pin.data(),
                            static_cast<size_t>(B) * H * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                            static_cast<size_t>(B) * 3 * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin.data(),
                            static_cast<size_t>(B) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                            static_cast<size_t>(B * K) * sizeof(float),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_rand_u_res, r0.h_rand_u_res_pin.data(),
                            static_cast<size_t>(B * K) * sizeof(float),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_temperatures, r0.h_temps_pin.data(),
                            static_cast<size_t>(B) * sizeof(float),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_top_p, r0.h_top_p_pin.data(),
                            static_cast<size_t>(B) * sizeof(float),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_top_k, r0.h_top_k_pin.data(),
                            static_cast<size_t>(B) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_kv_lens, r0.h_kv_lens_pin.data(),
                            static_cast<size_t>(B) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream));

        const GraphKey gk = make_graph_key(
            StepKind::MtpDraft, Qwen4GraphTag::MtpBatchWholeK, B, K, 0,
            static_cast<uint32_t>(slot_mask | (whole_d_bkt.bucket_key << 8)));
        Qwen4DraftUvaSlots uva_slots;
        uva_slots.batch_size = B;
        for (int32_t b = 0; b < B; ++b) {
          uva_slots.page_tables[b] =
              rt.slots[static_cast<size_t>(slot_ids[b])].d_page_table;
        }

        auto r_st = rt.graph_pool.launch_or_capture(
            gk, stream, [&](cudaStream_t cap_s) -> Status {
              // Seed verify_embed_dev[b * W + 0] from initial pending_tok
              // embeddings already in draft_emb_buf[b].
              for (int32_t b = 0; b < B; ++b) {
                EDGENG_CUDA_CHECK(cudaMemcpyAsync(
                    rt.embed_dev + static_cast<size_t>(b * W) * H,
                    draft_emb_buf + static_cast<size_t>(b) * H,
                    static_cast<size_t>(H) * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, cap_s));
              }
              for (int32_t s = 0; s < K; ++s) {
                auto ds = impl_->run_mtp_draft_step_batch_on_stream(
                    rt, draft_emb_buf, slot_ids.data(), m_kv_end.data(),
                    ones.data(), B, temps.data(), s, K, model_cfg_, cap_s,
                    &whole_d_bkt);
                if (!ds.is_ok())
                  return ds;
                ds = launch_qwen4_uva_draft_prep(
                    {.d_embed_uva = rt.d_embed_uva,
                     .vocab_size = model_cfg_.vocab_size,
                     .hidden_size = H,
                     .d_sampled_tokens = rt.d_accepted_tokens,
                     .d_draft_tokens = rt.d_draft_tokens,
                     .draft_embed_dev = (s + 1 < K) ? draft_emb_buf : nullptr,
                     .verify_embed_dev = rt.embed_dev,
                     .d_kv_lens = rt.d_kv_lens,
                     .d_pos_ids = rt.d_pos_ids,
                     .d_slot_mapping = rt.d_slot_mapping,
                     .slots = uva_slots,
                     .draft_step = s,
                     .K = K,
                     .W = W,
                     .advance_state = (s + 1 < K)},
                    cap_s);
                if (!ds.is_ok())
                  return ds;
              }
              return Status::ok();
            });
        if (!r_st.is_ok())
          return r_st;

        if (rank == 0) {
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.h_sample_out_pin.data(), rt.d_draft_tokens,
                              static_cast<size_t>(B * K) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, stream));
        }
        EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
        return Status::ok();
      });
      if (!st.is_ok())
        return st;

      for (int32_t b = 0; b < B; ++b) {
        for (int32_t s = 0; s < K; ++s) {
          verify_tokens[static_cast<size_t>(b)][static_cast<size_t>(s + 1)] =
              r0.h_sample_out_pin[b * K + s];
        }
      }
    } else {
      for (int32_t s = 0; s < K; ++s) {
        std::array<int32_t, kMaxBatchSlots> cur_toks{};
        std::array<int32_t, kMaxBatchSlots> m_kv_cur{};
        for (int32_t b = 0; b < B; ++b) {
          const auto &sl = slots_[static_cast<size_t>(slot_ids[b])];
          cur_toks[static_cast<size_t>(b)] =
              verify_tokens[static_cast<size_t>(b)][static_cast<size_t>(s)];
          const int32_t mkv = sl.mtp_kv_len + s;
          const int32_t mpos =
              mkv + sl.mrope_pos_delta + eng_cfg_.mtp_pos_offset;
          m_kv_cur[static_cast<size_t>(b)] = mkv;
          r0.h_slot_pin[b] =
              sl.page_table[static_cast<size_t>(mkv >> 4)] * kKvPageSize +
              (mkv & 15);
          r0.h_kv_lens_pin[b] = mkv;
          // Slot-major [B, 3, 1] layout matches d_pos_ids + tok_off * 3!
          r0.h_pos_pin[b * 3 + 0] = mpos;
          r0.h_pos_pin[b * 3 + 1] = mpos;
          r0.h_pos_pin[b * 3 + 2] = mpos;
          r0.h_rand_u_pin[b] = Impl::next_uniform(rng_state_);
          r0.h_rand_u_res_pin[b] = Impl::next_uniform(rng_state_);
        }
        impl_->host_tables.lookup_embed(cur_toks.data(), B,
                                        r0.h_embed_pin.data());
        const auto d_bkt = Impl::make_dev_kv_bucket(m_kv_cur.data(), B, 1,
                                                    model_cfg_.indexer_budget,
                                                    r0.attn_ws.max_comp_blocks);

        auto st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
          CudaDeviceGuard guard(dev_id);
          auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
          cudaStream_t stream = rt.stream.get();

          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin.data(),
                              static_cast<size_t>(B) * H * sizeof(uint16_t),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                              static_cast<size_t>(B) * 3 * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin.data(),
                              static_cast<size_t>(B) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                              static_cast<size_t>(B) * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_rand_u_res, r0.h_rand_u_res_pin.data(),
                              static_cast<size_t>(B) * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_temperatures, r0.h_temps_pin.data(),
                              static_cast<size_t>(B) * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_top_p, r0.h_top_p_pin.data(),
                              static_cast<size_t>(B) * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_top_k, r0.h_top_k_pin.data(),
                              static_cast<size_t>(B) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_kv_lens, r0.h_kv_lens_pin.data(),
                              static_cast<size_t>(B) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));

          auto r_st = impl_->run_mtp_layer_batch(
              rt, rt.embed_dev, rt.batch_hc_in, slot_ids.data(),
              m_kv_cur.data(), ones.data(), B, B, /*do_sample=*/true,
              temps.data(), s, K, eng_cfg_.use_cuda_graph, model_cfg_, &d_bkt);
          if (!r_st.is_ok())
            return r_st;

          if (rank == 0) {
            EDGENG_CUDA_CHECK(cudaMemcpyAsync(
                rt.h_sample_out_pin.data(), rt.d_accepted_tokens,
                static_cast<size_t>(B) * sizeof(int32_t),
                cudaMemcpyDeviceToHost, stream));
          }
          EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
          return Status::ok();
        });
        if (!st.is_ok())
          return st;

        for (int32_t b = 0; b < B; ++b) {
          verify_tokens[static_cast<size_t>(b)][static_cast<size_t>(s + 1)] =
              r0.h_sample_out_pin[b];
        }
      }
    }
  }

  // ==========================================================================
  // Phase 2: Batched Main 40-Layer Forward (T = B * W tokens in ONE pass!)
  // ==========================================================================
  for (int32_t b = 0; b < B; ++b) {
    const auto &sl = slots_[static_cast<size_t>(slot_ids[b])];
    const int32_t tok_off = b * W;
    if (!used_whole_draft) {
      impl_->host_tables.lookup_embed(
          verify_tokens[static_cast<size_t>(b)].data(), W,
          r0.h_embed_pin.data() + static_cast<size_t>(tok_off) * H);
    }
    if (impl_->host_tables.has_ple()) {
      impl_->host_tables.lookup_ple_ngram(
          verify_tokens[static_cast<size_t>(b)].data(), W, sl.ple_ctx,
          r0.h_ple_pin.data() + static_cast<size_t>(tok_off) * H);
    }
    for (int32_t i = 0; i < W; ++i) {
      const int32_t lpos = sl.main_kv_len + i;
      r0.h_slot_pin[tok_off + i] =
          sl.page_table[static_cast<size_t>(lpos >> 4)] * kKvPageSize +
          (lpos & 15);
      const int32_t p = sl.next_text_pos + i;
      // Slot-major [B, 3, W] so slot b sits cleanly at d_pos_ids + b*3*W!
      r0.h_pos_pin[tok_off * 3 + 0 * W + i] = p;
      r0.h_pos_pin[tok_off * 3 + 1 * W + i] = p;
      r0.h_pos_pin[tok_off * 3 + 2 * W + i] = p;
      r0.h_rand_u_pin[tok_off + i] = Impl::next_uniform(rng_state_);
      r0.h_rand_u_res_pin[tok_off + i] = Impl::next_uniform(rng_state_);
    }
    if (!used_whole_draft) {
      for (int32_t j = 0; j < K; ++j) {
        r0.h_draft_tok_pin[b * K + j] =
            verify_tokens[static_cast<size_t>(b)][static_cast<size_t>(j + 1)];
      }
    }
    r0.h_kv_lens_pin[b] = sl.main_kv_len;
  }

  const bool update_main_in_place = (K == 0);
  const auto v_bkt =
      Impl::make_dev_kv_bucket(kv_lens.data(), B, W, model_cfg_.indexer_budget,
                               r0.attn_ws.max_comp_blocks);
  std::array<int32_t, kMaxBatchSlots> tok_counts_w{};
  for (int32_t b = 0; b < B; ++b) {
    tok_counts_w[static_cast<size_t>(b)] = W;
  }

  auto st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
    cudaStream_t stream = rt.stream.get();

    if (!used_whole_draft) {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin.data(),
                          static_cast<size_t>(T) * H * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, stream));
      if (K > 0) {
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_draft_tokens, r0.h_draft_tok_pin.data(),
                            static_cast<size_t>(B * K) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream));
      }
    }
    if (impl_->host_tables.has_ple()) {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.ple_emb_dev, r0.h_ple_pin.data(),
                          static_cast<size_t>(T) * H * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, stream));
    }
    EDGENG_CUDA_CHECK(
        cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                        static_cast<size_t>(T) * 3 * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin.data(),
                                      static_cast<size_t>(T) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                                      static_cast<size_t>(T) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u_res,
                                      r0.h_rand_u_res_pin.data(),
                                      static_cast<size_t>(T) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_temperatures, r0.h_temps_pin.data(),
                                      static_cast<size_t>(B) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_p, r0.h_top_p_pin.data(),
                                      static_cast<size_t>(B) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_k, r0.h_top_k_pin.data(),
                                      static_cast<size_t>(B) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_kv_lens, r0.h_kv_lens_pin.data(),
                                      static_cast<size_t>(B) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream));
    if (rt.dflash2.active) {
      auto bst = rt.dflash2.bind_slots(
          std::span<const int32_t>{slot_ids.data(), static_cast<size_t>(B)},
          stream);
      if (!bst.is_ok())
        return bst;
    }

    auto run_batch_verify_tail = [&](cudaStream_t s) -> Status {
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.hc_verify, rt.x_hc,
                                        static_cast<size_t>(T) * hc_dim *
                                            sizeof(__nv_bfloat16),
                                        cudaMemcpyDeviceToDevice, s));

      auto vs = launch_qwen4_gated_residual(
          {.x_hc = rt.x_hc,
           .hc_norm_w = rt.weights.final_mixer.hc_norm_w,
           .down_w = &rt.weights.final_mixer.down,
           .up_w = &rt.weights.final_mixer.up,
           .out_bf16 = rt.sub_in_bf16,
           .out_int8 = rt.sub_in_i8,
           .out_scales = rt.sub_in_sc,
           .num_tokens = T,
           .eps = model_cfg_.rms_norm_eps,
           .ws = &rt.hc_ws,
           .lin_ws = &rt.lin_ws},
          s);
      if (!vs.is_ok())
        return vs;
      vs = launch_int8_linear(rt.sub_in_i8, rt.sub_in_sc, rt.lm_logits, nullptr,
                              T, rt.weights.lm_head, &rt.lin_ws, s);
      if (!vs.is_ok())
        return vs;
      vs = launch_tp2_local_topk(rt.lm_logits, nullptr, rt.weights.vocab_start,
                                 T, rt.weights.vocab_local, rt.local_pkts,
                                 rt.topk_ws, s);
      if (!vs.is_ok())
        return vs;
      if (rt.shard.lm_out_op == TransitionOp::TpTopKPacket) {
        vs = impl_->pkt_exchange.exchange(rt.local_pkts, rt.pkt_rank0,
                                          rt.pkt_rank1, T, rt.shard.lm_tp_rank,
                                          s);
      } else {
        vs = impl_->pkt_exchange.exchange_local_only(
            rt.local_pkts, rt.pkt_rank0, rt.pkt_rank1, T, s);
      }
      if (!vs.is_ok())
        return vs;

      for (int32_t b = 0; b < B; ++b) {
        Tp2MtpSampleOptions sopts;
        sopts.d_temperature = rt.d_temperatures + b;
        sopts.d_top_p = rt.d_top_p + b;
        sopts.d_top_k = rt.d_top_k + b;
        sopts.rand_u_resample = rt.d_rand_u_res + b * W;
        if (K > 0 && rt.dflash2.active) {
          const size_t q_off =
              static_cast<size_t>(b * K) * rt.dflash2.cfg.selector_top_k;
          sopts.draft_cand_ids = rt.dflash2.ws.cand_ids + q_off;
          sopts.draft_q_rows = rt.dflash2.ws.q_rows + q_off;
          sopts.draft_top_k = rt.dflash2.cfg.selector_top_k;
        }
        vs = launch_tp2_merge_and_mtp_sample(
            rt.pkt_rank0 + b * W, rt.pkt_rank1 + b * W,
            (K > 0) ? (rt.d_draft_tokens + b * K) : nullptr,
            (K > 0) ? (rt.d_draft_probs + b * K) : nullptr, rt.d_rand_u + b * W,
            K, temps[b], model_cfg_.eos_token_id, rt.d_accepted_tokens + b * W,
            rt.d_num_accept + b, rt.d_stop_flag + b, sopts, s);
        if (!vs.is_ok())
          return vs;
      }

      if (K > 0) {
        vs = impl_->run_fast_commit_batch(rt, slot_ids.data(), B, W, model_cfg_,
                                          s);
        if (!vs.is_ok())
          return vs;
        if (fuse_mtp_catchup) {
          __nv_bfloat16 *emb_packed = rt.embed_dev + static_cast<size_t>(T) * H;
          vs = launch_qwen4_pack_mtp_catchup(rt.embed_dev, rt.hc_verify,
                                             emb_packed, rt.batch_hc_in, B, K,
                                             W, H, hc_dim, s);
          if (!vs.is_ok())
            return vs;
          vs = impl_->run_mtp_kv_only_batch(
              rt, emb_packed, rt.batch_hc_in, slot_ids.data(), kv_lens.data(),
              B, K, W, model_cfg_, s, rt.d_kv_lens, rt.d_num_accept,
              eng_cfg_.mtp_pos_offset);
          if (!vs.is_ok())
            return vs;
        }
      } else {
        for (int32_t b = 0; b < B; ++b) {
          auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(
              sl.last_hc, rt.hc_verify + static_cast<size_t>(b) * hc_dim,
              static_cast<size_t>(hc_dim) * sizeof(__nv_bfloat16),
              cudaMemcpyDeviceToDevice, s));
        }
      }
      if (rt.dflash2.active) {
        vs = rt.dflash2.materialize_context_kv_batch(
            B, W, rt.d_kv_lens, (K > 0) ? rt.d_num_accept : nullptr, &rt.lin_ws,
            s);
        if (!vs.is_ok())
          return vs;
      }
      return Status::ok();
    };

    Status r_st;
    // Whole-Step Single CUDA Graph for ALL 40 layers + Verify Tail + Batched
    // 30L Fast Commit + Fused KV-Only MTP Catch-Up (serves both greedy and T>0
    // via device-side per-slot sampling buffers)!
    if (eng_cfg_.use_cuda_graph && v_bkt.active) {
      const uint32_t vid = static_cast<uint32_t>(
          slot_mask | (v_bkt.bucket_key << 8) |
          (eng_cfg_.force_fp32_gdn_verify ? (1 << 20) : 0) |
          (fuse_mtp_catchup ? (1 << 21) : 0));
      const GraphKey gk =
          make_graph_key(StepKind::DecodeVerify,
                         Qwen4GraphTag::VerifyBatchWhole, B, T, K, vid);
      r_st = rt.graph_pool.launch_or_capture(
          gk, stream, [&](cudaStream_t cap_s) -> Status {
            auto ws = launch_qwen4_init_hc(rt.embed_dev, rt.x_hc, T, H, cap_s);
            if (!ws.is_ok())
              return ws;
            bool p_flag = false;
            ws = impl_->run_main_layer_range_batch(
                rt, 0, model_cfg_.num_hidden_layers, slot_ids.data(),
                kv_lens.data(), tok_counts_w.data(), B, W, update_main_in_place,
                eng_cfg_.force_fp32_gdn_verify, p_flag, model_cfg_, cap_s,
                &v_bkt);
            if (!ws.is_ok())
              return ws;
            if (p_flag) {
              ws = launch_mhc_post_inject(rt.x_hc, rt.sub_out_reduced, nullptr,
                                          rt.shared_out, rt.shared_gate_logit,
                                          rt.alpha_inj, T, H, cap_s);
              if (!ws.is_ok())
                return ws;
            }
            return run_batch_verify_tail(cap_s);
          });
    } else {
      r_st = impl_->run_main_40_layers_batch(
          rt, slot_ids.data(), kv_lens.data(), B, W, update_main_in_place,
          eng_cfg_, model_cfg_);
      if (!r_st.is_ok())
        return r_st;
      if (eng_cfg_.use_cuda_graph) {
        const uint32_t vid = static_cast<uint32_t>(
            slot_mask | (fuse_mtp_catchup ? (1 << 12) : 0));
        const GraphKey gk =
            make_graph_key(StepKind::DecodeVerify,
                           Qwen4GraphTag::VerifyBatchTail, B, T, K, vid);
        r_st =
            rt.graph_pool.launch_or_capture(gk, stream, run_batch_verify_tail);
      } else {
        r_st = run_batch_verify_tail(stream);
      }
    }
    if (!r_st.is_ok())
      return r_st;

    if (rank == 0) {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.h_sample_out_pin.data(), rt.d_accepted_tokens,
                          static_cast<size_t>(T) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.h_sample_out_pin.data() + T, rt.d_num_accept,
                          static_cast<size_t>(B) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.h_sample_out_pin.data() + T + B, rt.d_stop_flag,
                          static_cast<size_t>(B) * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, stream));
    }
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
    return Status::ok();
  });
  if (!st.is_ok())
    return st;

  std::array<int32_t, kMaxBatchSlots> n_accepts{};
  int32_t total_catch = 0;
  std::array<int32_t, kMaxBatchSlots> catch_counts{};
  std::array<int32_t, kMaxBatchSlots> catch_mtp_before{};

  for (int32_t b = 0; b < B; ++b) {
    auto &sl = slots_[static_cast<size_t>(slot_ids[b])];
    const int32_t na =
        (K > 0) ? std::clamp(r0.h_sample_out_pin[T + b], 1, W) : 1;
    const bool eos_hit = (r0.h_sample_out_pin[T + B + b] != 0);
    n_accepts[static_cast<size_t>(b)] = na;

    outs[static_cast<size_t>(b)].token_ids.reserve(static_cast<size_t>(na));
    for (int32_t i = 0; i < na; ++i) {
      outs[static_cast<size_t>(b)].token_ids.push_back(
          r0.h_sample_out_pin[b * W + i]);
    }
    outs[static_cast<size_t>(b)].draft_proposed = K;
    outs[static_cast<size_t>(b)].draft_accepted = na - 1;
    outs[static_cast<size_t>(b)].hit_eos = eos_hit;

    Qwen4HostTables::advance_ctx(
        sl.ple_ctx, verify_tokens[static_cast<size_t>(b)].data(), na);
    sl.active_tokens.insert(sl.active_tokens.end(),
                            verify_tokens[static_cast<size_t>(b)].data(),
                            verify_tokens[static_cast<size_t>(b)].data() + na);
    sl.main_kv_len += na;
    sl.next_text_pos += na;
    sl.pending_tok = r0.h_sample_out_pin[b * W + na - 1];

    catch_counts[static_cast<size_t>(b)] = (K > 0 && na > 1) ? (na - 1) : 0;
    catch_mtp_before[static_cast<size_t>(b)] = sl.mtp_kv_len + 1;
    total_catch += catch_counts[static_cast<size_t>(b)];
  }

  // ==========================================================================
  // Phase 3: Fallback Batched MTP KV Catch-Up (only when not fused in Phase 2)
  // ==========================================================================
  if (has_builtin_mtp_ && K > 0 && !fuse_mtp_catchup && total_catch > 0) {
    std::vector<int32_t> catch_toks;
    catch_toks.reserve(static_cast<size_t>(total_catch));
    int32_t c_off = 0;
    for (int32_t b = 0; b < B; ++b) {
      const auto &sl = slots_[static_cast<size_t>(slot_ids[b])];
      const int32_t cn = catch_counts[static_cast<size_t>(b)];
      const int32_t mb = catch_mtp_before[static_cast<size_t>(b)];
      for (int32_t j = 0; j < cn; ++j) {
        catch_toks.push_back(
            verify_tokens[static_cast<size_t>(b)][static_cast<size_t>(j + 1)]);
        const int32_t lpos = mb + j;
        r0.h_slot_pin[c_off + j] =
            sl.page_table[static_cast<size_t>(lpos >> 4)] * kKvPageSize +
            (lpos & 15);
        const int32_t p = mb + j + sl.mrope_pos_delta + eng_cfg_.mtp_pos_offset;
        r0.h_pos_pin[c_off * 3 + 0 * cn + j] = p;
        r0.h_pos_pin[c_off * 3 + 1 * cn + j] = p;
        r0.h_pos_pin[c_off * 3 + 2 * cn + j] = p;
      }
      c_off += cn;
    }
    impl_->host_tables.lookup_embed(catch_toks.data(), total_catch,
                                    r0.h_embed_pin.data());

    st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
      CudaDeviceGuard guard(dev_id);
      auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
      cudaStream_t stream = rt.stream.get();

      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin.data(),
                                        static_cast<size_t>(total_catch) * H *
                                            sizeof(uint16_t),
                                        cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                                        static_cast<size_t>(total_catch) * 3 *
                                            sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin.data(),
                          static_cast<size_t>(total_catch) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));

      int32_t dst_row = 0;
      for (int32_t b = 0; b < B; ++b) {
        const int32_t cn = catch_counts[static_cast<size_t>(b)];
        if (cn <= 0)
          continue;
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(
            rt.batch_hc_in + static_cast<size_t>(dst_row) * hc_dim,
            rt.hc_verify + static_cast<size_t>(b * W) * hc_dim,
            static_cast<size_t>(cn) * hc_dim * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream));
        dst_row += cn;
      }

      auto r_st = impl_->run_mtp_layer_batch(
          rt, rt.embed_dev, rt.batch_hc_in, slot_ids.data(),
          catch_mtp_before.data(), catch_counts.data(), B, total_catch,
          /*do_sample=*/false, nullptr, -1, 0, false, model_cfg_);
      if (!r_st.is_ok())
        return r_st;
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
      return Status::ok();
    });
    if (!st.is_ok())
      return st;
  }
  if (has_builtin_mtp_ && K > 0) {
    for (int32_t b = 0; b < B; ++b) {
      slots_[static_cast<size_t>(slot_ids[b])].mtp_kv_len +=
          n_accepts[static_cast<size_t>(b)];
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double wall_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  for (int32_t b = 0; b < B; ++b) {
    outs[static_cast<size_t>(b)].elapsed_ms = wall_ms;
  }
  return Status::ok();
}

size_t Qwen4DualGpuEngine::weight_bytes_used(int rank) const {
  if (!impl_ || rank < 0 || rank >= static_cast<int>(impl_->ranks.size()))
    return 0;
  return impl_->ranks[static_cast<size_t>(rank)]->weight_arena.used_bytes();
}

size_t Qwen4DualGpuEngine::scratch_bytes_used(int rank) const {
  if (!impl_ || rank < 0 || rank >= static_cast<int>(impl_->ranks.size()))
    return 0;
  const auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
  return rt.scratch_arena.used_bytes() + rt.kv_arena.used_bytes();
}

CommBackendKind Qwen4DualGpuEngine::comm_backend() const {
  for (size_t i = 0; i < comm_groups_.num_groups(); ++i) {
    const CommGroup *g = comm_groups_.group_by_id(static_cast<int32_t>(i));
    if (g != nullptr && g->comm != nullptr) {
      return g->comm->active_kind();
    }
  }
  return CommBackendKind::Unknown;
}

size_t Qwen4DualGpuEngine::vision_weight_bytes_used(int rank) const {
  if (!impl_)
    return 0;
  if (rank < 0)
    return impl_->vision_encoder.weight_bytes_used(-1);
  if (rank >= static_cast<int>(eng_cfg_.device_ids.size()))
    return 0;
  return impl_->vision_encoder.weight_bytes_for_device(
      eng_cfg_.device_ids[static_cast<size_t>(rank)]);
}

// ============================================================================
// SPI IModelRunner & IServingBackend Registration ("qwen4_moe")
// ============================================================================
namespace {

class Qwen4ServingBackend final : public IServingBackend {
public:
  Status init(const ServingEngineConfig &cfg) override {
    Qwen4EngineConfig qcfg;
    qcfg.model_dir = cfg.model_dir;
    qcfg.device_ids = cfg.device_ids;
    qcfg.max_seq_len = cfg.max_seq_len;
    qcfg.max_batch_slots = std::clamp(cfg.max_batch_size, 1, kMaxBatchSlots);
    qcfg.max_mtp_k = cfg.max_mtp_k;
    qcfg.max_vram_bytes = cfg.max_vram_bytes;
    qcfg.max_vram_bytes_per_gpu = cfg.max_vram_bytes_per_gpu;
    qcfg.gpu_memory_utilization = cfg.gpu_memory_utilization;
    qcfg.host_kv_cache_bytes = cfg.host_kv_cache_bytes;
    qcfg.use_cuda_graph = cfg.use_cuda_graph;
    qcfg.enable_mtp = cfg.enable_mtp;
    qcfg.enable_vision = cfg.enable_vision;
    qcfg.enable_prefix_cache = cfg.enable_prefix_cache;
    qcfg.parallel_plan = cfg.parallel_plan;

    // Strictly parse & validate Qwen4-specific plugin options.
    for (const auto &[k, v] : cfg.model_options) {
      if (k == "prefault_host_tables") {
        bool b = true;
        if (!parse_bool_string(v, b)) {
          return Status::error(-1, "Invalid boolean for qwen4 option "
                                   "'prefault_host_tables': " +
                                       v);
        }
        qcfg.prefault_host_tables = b;
      } else if (k == "force_fp32_gdn_verify") {
        bool b = false;
        if (!parse_bool_string(v, b)) {
          return Status::error(-1, "Invalid boolean for qwen4 option "
                                   "'force_fp32_gdn_verify': " +
                                       v);
        }
        qcfg.force_fp32_gdn_verify = b;
      } else if (k == "force_host_shm") {
        bool b = false;
        if (!parse_bool_string(v, b)) {
          return Status::error(-1, "Invalid boolean for qwen4 option "
                                   "'force_host_shm': " +
                                       v);
        }
        qcfg.force_host_shm = b;
      } else if (k == "mtp_pos_offset") {
        try {
          qcfg.mtp_pos_offset = std::stoi(v);
        } catch (...) {
          return Status::error(-1, "Invalid integer for qwen4 option "
                                   "'mtp_pos_offset': " +
                                       v);
        }
      } else if (k == "gpu_snapshots") {
        try {
          const int32_t n = std::stoi(v);
          if (n < 0)
            throw std::invalid_argument("negative");
          qcfg.prefix_cache_gpu_entries = n;
        } catch (...) {
          return Status::error(-1,
                               "Invalid non-negative integer for qwen4 option "
                               "'gpu_snapshots': " +
                                   v);
        }
      } else if (k == "draft_model_dir") {
        qcfg.draft_model_dir = v;
      } else if (k == "dflash_bf16") {
        bool b = false;
        if (!parse_bool_string(v, b)) {
          return Status::error(-1, "Invalid boolean for qwen4 option "
                                   "'dflash_bf16': " +
                                       v);
        }
        qcfg.dflash2_bf16_backbone = b;
      } else if (k == "dflash_w8a8_head") {
        bool b = false;
        if (!parse_bool_string(v, b)) {
          return Status::error(-1, "Invalid boolean for qwen4 option "
                                   "'dflash_w8a8_head': " +
                                       v);
        }
        qcfg.dflash2_int4_lm_head = !b;
      } else {
        return Status::error(-1, "Unknown qwen4_moe model_option: '" + k + "'");
      }
    }

    default_mtp_k_ = cfg.enable_mtp ? cfg.max_mtp_k : 0;
    return engine_.init(qcfg);
  }

  Status warmup() override { return engine_.warmup(default_mtp_k_); }

  int32_t max_batch_size() const override { return engine_.max_batch_slots(); }

  Status acquire_slot(int32_t &slot_id_out) override {
    return engine_.acquire_slot(slot_id_out);
  }

  void release_slot(int32_t slot_id) override {
    (void)engine_.release_slot(slot_id);
  }

  Status reset_sequence() override {
    return engine_.has_prefix_cache() ? engine_.prepare_next_request_lazy(0)
                                      : engine_.reset_sequence(0);
  }

  Status prefill(const std::vector<int32_t> &prompt_ids,
                 const std::vector<OwnedImageInput> &images, float temperature,
                 uint64_t seed, BackendStepOutput &out) override {
    return prefill_slot(0, prompt_ids, images, temperature, seed, out);
  }

  Status prefill_slot(int32_t slot_id, const std::vector<int32_t> &prompt_ids,
                      const std::vector<OwnedImageInput> &images,
                      float temperature, uint64_t seed, BackendStepOutput &out,
                      float top_p = 1.0f, int32_t top_k = 0) override {
    if (seed != 0)
      engine_.set_rng_seed(seed);
    int32_t first_tok = -1;
    Qwen4StepStats stats;
    auto st = engine_.prefill_multimodal(
        prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), images,
        temperature, first_tok, &stats, slot_id, top_p, top_k);
    if (!st.is_ok())
      return st;
    out.token_ids = {first_tok};
    out.cached_tokens = stats.cached_tokens;
    out.draft_proposed = 0;
    out.draft_accepted = 0;
    out.hit_eos = stats.hit_eos;
    out.elapsed_ms = stats.elapsed_ms;
    return Status::ok();
  }

  bool supports_chunked_prefill() const override { return true; }

  Status begin_prefill_slot(int32_t slot_id,
                            const std::vector<int32_t> &prompt_ids,
                            const std::vector<OwnedImageInput> &images,
                            float temperature, uint64_t seed,
                            float top_p = 1.0f, int32_t top_k = 0) override {
    if (seed != 0)
      engine_.set_rng_seed(seed);
    return engine_.begin_prefill_multimodal(
        prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), images,
        temperature, slot_id, top_p, top_k);
  }

  Status step_prefill_slot(int32_t slot_id, int32_t max_chunks, bool &done_out,
                           BackendStepOutput &out) override {
    int32_t first_tok = -1;
    Qwen4StepStats stats;
    auto st = engine_.step_prefill_chunk(slot_id, max_chunks, done_out,
                                         first_tok, &stats);
    if (!st.is_ok())
      return st;
    out = BackendStepOutput{};
    out.cached_tokens = stats.cached_tokens;
    out.elapsed_ms = stats.elapsed_ms;
    if (done_out) {
      out.token_ids = {first_tok};
      out.hit_eos = stats.hit_eos;
    }
    return Status::ok();
  }

  Status step(int32_t mtp_k, float temperature,
              BackendStepOutput &out) override {
    std::vector<BackendStepOutput> outs;
    auto st =
        engine_.step_batch({BatchedStepItem{0, temperature, mtp_k}}, outs);
    if (st.is_ok() && !outs.empty())
      out = std::move(outs[0]);
    return st;
  }

  Status step_batch(const std::vector<BatchedStepItem> &items,
                    std::vector<BackendStepOutput> &outs) override {
    return engine_.step_batch(items, outs);
  }

  Status force_tokens(const std::vector<int32_t> &tokens, float temperature,
                      BackendStepOutput &out) override {
    return force_tokens_slot(0, tokens, temperature, out);
  }

  Status force_tokens_slot(int32_t slot_id, const std::vector<int32_t> &tokens,
                           float temperature, BackendStepOutput &out,
                           float top_p = 1.0f, int32_t top_k = 0) override {
    int32_t next_tok = -1;
    auto st = engine_.force_tokens(tokens, temperature, next_tok, slot_id,
                                   top_p, top_k);
    if (!st.is_ok())
      return st;
    out.token_ids = {next_tok};
    out.hit_eos = (next_tok == eos_token_id());
    return Status::ok();
  }

  int32_t eos_token_id() const override {
    return engine_.model_config().eos_token_id;
  }
  int32_t think_open_token_id() const override { return 248068; }
  int32_t think_close_token_id() const override { return 248069; }
  int32_t default_mtp_k() const override {
    return engine_.has_mtp() ? default_mtp_k_ : 0;
  }
  int32_t max_mtp_k_for_batch(int32_t batch_size) const override {
    if (engine_.has_dflash2()) {
      return (batch_size <= 1) ? 7 : ((batch_size == 2) ? 3 : 1);
    }
    return (batch_size <= 1) ? 7 : ((batch_size == 2) ? 2 : 1);
  }
  bool has_mtp() const override { return engine_.has_mtp(); }
  bool has_vision() const override { return engine_.has_vision(); }
  bool has_prefix_cache() const override { return engine_.has_prefix_cache(); }
  size_t weight_bytes(int rank) const override {
    return engine_.weight_bytes_used(rank) +
           engine_.vision_weight_bytes_used(rank);
  }
  int32_t effective_max_seq_len() const override {
    return engine_.memory_plan().effective_max_seq_len;
  }
  size_t kv_pool_gpu_bytes() const override {
    return engine_.memory_plan().gpu_kv_pool_bytes_per_rank;
  }
  int32_t kv_pool_gpu_pages() const override {
    return engine_.memory_plan().gpu_total_kv_pages;
  }
  int32_t kv_pool_gpu_tokens() const override {
    return kv_pool_gpu_pages() * kKvPageSize;
  }
  size_t kv_pool_host_bytes() const override {
    return engine_.memory_plan().host_kv_pool_bytes_total;
  }
  int32_t kv_pool_host_entries() const override {
    return engine_.memory_plan().host_prefix_snapshots;
  }
  int32_t kv_pool_host_pages() const override {
    return engine_.memory_plan().host_prefix_kv_pages;
  }
  int32_t available_kv_pages() const override {
    return engine_.available_kv_pages();
  }
  std::string parallel_plan_summary() const override {
    return engine_.parallel_plan_summary();
  }

private:
  Qwen4DualGpuEngine engine_;
  int32_t default_mtp_k_ = 3;
};

class Qwen4ModelRunnerSpi final : public IModelRunner {
public:
  std::string model_type() const override { return "qwen4_moe"; }

  MemoryFootprint estimate_memory(int /*rank*/,
                                  const ModelLoadConfig &cfg) const override {
    MemoryFootprint fp;
    // Plan B per-GPU footprint on TP2+EP2: ~10.96 GB weights, ~0.65 GB scratch.
    fp.weight_bytes = (cfg.world_size >= 2) ? (11ULL * 1024 * 1024 * 1024)
                                            : (21ULL * 1024 * 1024 * 1024);
    fp.scratch_bytes = 768ULL * 1024 * 1024;
    // 10 main + 1 MTP full-attn layers, H_kv_l=1, D=256, K+V INT8 + scales.
    fp.kv_bytes_per_token = 11ULL * (2 * 256 + 8);
    // 30 GDN layers x 16 heads x 128x128 FP32 + conv states.
    fp.recurrent_bytes_per_seq = 32ULL * 1024 * 1024;
    return fp;
  }

  Status load_weights(int /*rank*/, const ModelLoadConfig &cfg,
                      StaticArena & /*weight_arena*/) override {
    cfg_ = cfg;
    return Status::ok();
  }

  Status bind_runtime(int /*rank*/, StaticArena & /*scratch_arena*/,
                      ICommunicator & /*comm*/) override {
    return Status::ok();
  }

  Status forward_step(int /*rank*/, const StepPlan & /*plan*/,
                      cudaStream_t /*stream*/) override {
    return Status::ok();
  }

private:
  ModelLoadConfig cfg_;
};

struct Qwen4ModelRegistrar {
  Qwen4ModelRegistrar() { register_qwen4_moe_model(); }
};

static Qwen4ModelRegistrar g_qwen4_model_registrar;

} // namespace

void register_qwen4_moe_model() {
  ModelFactoryRegistry::instance().register_model(
      "qwen4_moe",
      [](const ModelLoadConfig & /*cfg*/, std::unique_ptr<IModelRunner> &out) {
        out = std::make_unique<Qwen4ModelRunnerSpi>();
        return Status::ok();
      });
  ServingBackendRegistry::instance().register_backend(
      "qwen4_moe", [](std::unique_ptr<IServingBackend> &out) {
        out = std::make_unique<Qwen4ServingBackend>();
        return Status::ok();
      });
}

} // namespace edgeng::models::qwen4_moe
