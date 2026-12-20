#include "edgeng/models/qwen4_moe/runner.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "edgeng/comm/pcie_dual.h"
#include "edgeng/common/cuda_utils.h"
#include "edgeng/spi/model_runner.h"

namespace edgeng::models::qwen4_moe {

namespace {

using namespace edgeng::kernels::sm86;

constexpr int32_t kMaxExchangeTokens = 8;
constexpr int32_t kRawIndexerRing = 1024;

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
// mathematically unbiased stochastic rejection sampling (temperature > 0).
__global__ void
extract_draft_prob_kernel(const LocalTopKPacket *__restrict__ pkt0,
                          const LocalTopKPacket *__restrict__ pkt1,
                          const int32_t *__restrict__ d_sampled_tok,
                          float temperature,
                          float *__restrict__ d_draft_prob_out) {
  if (threadIdx.x != 0)
    return;
  if (temperature <= 0.0f) {
    *d_draft_prob_out = 1.0f;
    return;
  }
  const int32_t tok = *d_sampled_tok;
  const float inv_temp = 1.0f / temperature;
  const LocalTopKPacket &p0 = pkt0[0];
  const LocalTopKPacket &p1 = pkt1[0];
  const float g_max = fmaxf(p0.topk_logits[0], p1.topk_logits[0]);

  float sum_p = 0.0f;
  float tok_p = 0.0f;
  for (int i = 0; i < kTp2TopK; ++i) {
    if (p0.topk_ids[i] >= 0) {
      const float pr = __expf((p0.topk_logits[i] - g_max) * inv_temp);
      sum_p += pr;
      if (p0.topk_ids[i] == tok)
        tok_p = pr;
    }
    if (p1.topk_ids[i] >= 0) {
      const float pr = __expf((p1.topk_logits[i] - g_max) * inv_temp);
      sum_p += pr;
      if (p1.topk_ids[i] == tok)
        tok_p = pr;
    }
  }
  float denom = sum_p;
  if (fabsf(temperature - 1.0f) < 1e-5f) {
    const float lse_max = fmaxf(p0.log_sum_exp, p1.log_sum_exp);
    const float global_lse = lse_max + logf(__expf(p0.log_sum_exp - lse_max) +
                                            __expf(p1.log_sum_exp - lse_max));
    denom = __expf(global_lse - g_max);
  }
  *d_draft_prob_out = (denom > 1e-30f) ? (tok_p / denom) : 1.0f;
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

struct DualRankPacketExchange {
  PacketExchangeSlot *h_slots = nullptr;
  std::array<PacketExchangeSlot *, 2> dev_slots = {nullptr, nullptr};
  std::array<uint32_t *, 2> d_seq = {nullptr, nullptr};
  std::array<int, 2> dev_ids = {-1, -1};
  int world_size = 1;

  ~DualRankPacketExchange() { release(); }

  Status init(const std::vector<int> &devices) {
    world_size = static_cast<int>(devices.size());
    if (world_size <= 1)
      return Status::ok();
    dev_ids[0] = devices[0];
    dev_ids[1] = devices[1];
    EDGENG_CUDA_CHECK(
        cudaHostAlloc(&h_slots, sizeof(PacketExchangeSlot) * 2,
                      cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(h_slots, 0, sizeof(PacketExchangeSlot) * 2);
    for (int r = 0; r < 2; ++r) {
      CudaDeviceGuard guard(dev_ids[r]);
      EDGENG_CUDA_CHECK(cudaHostGetDevicePointer(&dev_slots[r], h_slots, 0));
      EDGENG_CUDA_CHECK(cudaMalloc(&d_seq[r], sizeof(uint32_t)));
      EDGENG_CUDA_CHECK(cudaMemset(d_seq[r], 0, sizeof(uint32_t)));
    }
    return Status::ok();
  }

  Status exchange(const LocalTopKPacket *local_pkts, LocalTopKPacket *out_pkt0,
                  LocalTopKPacket *out_pkt1, int32_t num_tokens, int rank,
                  cudaStream_t stream) const {
    if (world_size == 1) {
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(out_pkt0, local_pkts,
                                        static_cast<size_t>(num_tokens) *
                                            sizeof(LocalTopKPacket),
                                        cudaMemcpyDeviceToDevice, stream));
      fill_empty_packet_kernel<<<num_tokens, 32, 0, stream>>>(out_pkt1,
                                                              num_tokens);
      EDGENG_CUDA_CHECK(cudaGetLastError());
      return Status::ok();
    }
    exchange_topk_packets_kernel<<<1, 256, 0, stream>>>(
        local_pkts, out_pkt0, out_pkt1, &dev_slots[rank][0],
        &dev_slots[rank][1], d_seq[rank], num_tokens, rank);
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }

  void release() {
    for (int r = 0; r < 2; ++r) {
      if (d_seq[r] != nullptr && dev_ids[r] >= 0) {
        CudaDeviceGuard guard(dev_ids[r]);
        cudaFree(d_seq[r]);
        d_seq[r] = nullptr;
      }
    }
    if (h_slots != nullptr) {
      cudaFreeHost(h_slots);
      h_slots = nullptr;
    }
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

struct RankRuntime {
  int rank = 0;
  int device_id = 0;
  cudaStream_t stream = nullptr;

  StaticArena weight_arena;
  StaticArena scratch_arena;
  Qwen4RankWeights weights;
  CudaGraphPool graph_pool;

  // Persistent sequence state (cleared on reset_sequence).
  std::vector<float *> gdn_states;         // 30 x [H_v_l, 128, 128] FP32
  std::vector<__nv_bfloat16 *> gdn_convs;  // 30 x [D_qkv_l, 3] BF16
  __nv_bfloat16 *ple_conv_state = nullptr; // [8192, 9] BF16
  std::vector<FullAttnCacheSlot> attn_kv;  // 10 main full-attn layers
  FullAttnCacheSlot mtp_kv;                // 1 MTP full-attn layer
  int32_t *page_table = nullptr;           // [max_pages] identity mapping

  // Verify-mode GDN commit scratch (30 layers x max_W <= 8 -> ~5.9 MB).
  std::vector<GdnVerifyCommitBuf> gdn_verify_buf;

  // Main activations & hidden states (static addresses for Graph safety).
  __nv_bfloat16 *embed_dev = nullptr;       // [max_chunk, 2048]
  __nv_bfloat16 *ple_emb_dev = nullptr;     // [max_chunk, 2048]
  __nv_bfloat16 *x_hc = nullptr;            // [max_chunk, 8192]
  __nv_bfloat16 *hc_verify = nullptr;       // [max_W, 8192]
  __nv_bfloat16 *last_hc = nullptr;         // [1, 8192]
  __nv_bfloat16 *mtp_hc = nullptr;          // [max_chunk, 8192]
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

  // Position & slot mapping arrays on device.
  int32_t *d_pos_ids = nullptr;      // [3, max_chunk]
  int32_t *d_slot_mapping = nullptr; // [max_chunk]

  // LMHead, TopK, and MTP sampling buffers.
  __nv_bfloat16 *lm_logits = nullptr;      // [max_W, vocab_local]
  LocalTopKWorkspace *topk_ws = nullptr;   // [max_W]
  LocalTopKPacket *local_pkts = nullptr;   // [max_W]
  LocalTopKPacket *pkt_rank0 = nullptr;    // [max_W]
  LocalTopKPacket *pkt_rank1 = nullptr;    // [max_W]
  int32_t *d_draft_tokens = nullptr;       // [max_W]
  float *d_draft_probs = nullptr;          // [max_W]
  float *d_rand_u = nullptr;               // [max_W]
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
  uint16_t *h_embed_pin = nullptr;     // [max_chunk, 2048]
  uint16_t *h_ple_pin = nullptr;       // [max_chunk, 2048]
  int32_t *h_pos_pin = nullptr;        // [3, max_chunk]
  int32_t *h_slot_pin = nullptr;       // [max_chunk]
  int32_t *h_mtp_pos_pin = nullptr;    // [3, max_chunk]
  int32_t *h_mtp_slot_pin = nullptr;   // [max_chunk]
  int32_t *h_sample_out_pin = nullptr; // [max_W + 2] (tokens, n_acc, stop)
  int32_t *h_draft_tok_pin = nullptr;  // [max_W]
  float *h_rand_u_pin = nullptr;       // [max_W]

  // Cached static kernel configs.
  GdnConfig gdn_cfg;
  SparseAttnConfig attn_cfg;

  ~RankRuntime() { release(); }

  void release() {
    graph_pool.clear();
    if (h_embed_pin)
      cudaFreeHost(h_embed_pin);
    if (h_ple_pin)
      cudaFreeHost(h_ple_pin);
    if (h_pos_pin)
      cudaFreeHost(h_pos_pin);
    if (h_slot_pin)
      cudaFreeHost(h_slot_pin);
    if (h_mtp_pos_pin)
      cudaFreeHost(h_mtp_pos_pin);
    if (h_mtp_slot_pin)
      cudaFreeHost(h_mtp_slot_pin);
    if (h_sample_out_pin)
      cudaFreeHost(h_sample_out_pin);
    if (h_draft_tok_pin)
      cudaFreeHost(h_draft_tok_pin);
    if (h_rand_u_pin)
      cudaFreeHost(h_rand_u_pin);
    h_embed_pin = nullptr;
    h_ple_pin = nullptr;
    h_pos_pin = nullptr;
    h_slot_pin = nullptr;
    h_mtp_pos_pin = nullptr;
    h_mtp_slot_pin = nullptr;
    h_sample_out_pin = nullptr;
    h_draft_tok_pin = nullptr;
    h_rand_u_pin = nullptr;

    if (stream != nullptr) {
      CudaDeviceGuard guard(device_id);
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
    scratch_arena.release();
    weight_arena.release();
  }
};

template <typename T> T *arena_alloc(StaticArena &arena, size_t count) {
  return static_cast<T *>(arena.allocate(count * sizeof(T)));
}

Status alloc_attn_cache_slot(StaticArena &arena, int32_t num_pages,
                             int32_t h_kv_l, int32_t head_dim,
                             int32_t max_comp_blocks, FullAttnCacheSlot &out) {
  const size_t kv_elems =
      static_cast<size_t>(num_pages) * h_kv_l * kKvPageSize * head_dim;
  const size_t sc_elems = static_cast<size_t>(num_pages) * h_kv_l * kKvPageSize;
  out.kv.num_pages = num_pages;
  out.kv.k_cache = arena_alloc<int8_t>(arena, kv_elems);
  out.kv.k_scales = arena_alloc<float>(arena, sc_elems);
  out.kv.v_cache = arena_alloc<int8_t>(arena, kv_elems);
  out.kv.v_scales = arena_alloc<float>(arena, sc_elems);
  out.k_comp_i8 =
      arena_alloc<int8_t>(arena, static_cast<size_t>(max_comp_blocks) * 128);
  out.k_comp_scale =
      arena_alloc<float>(arena, static_cast<size_t>(max_comp_blocks));
  out.k_raw_ring =
      arena_alloc<float>(arena, static_cast<size_t>(kRawIndexerRing) * 128);
  out.k_pos_ring =
      arena_alloc<int32_t>(arena, static_cast<size_t>(kRawIndexerRing) * 3);
  if (!out.kv.k_cache || !out.kv.k_scales || !out.kv.v_cache ||
      !out.kv.v_scales || !out.k_comp_i8 || !out.k_comp_scale ||
      !out.k_raw_ring || !out.k_pos_ring) {
    return Status::error(-1, "Scratch arena OOM allocating FullAttn KV slot");
  }
  return Status::ok();
}

} // namespace

// ============================================================================
// Engine Implementation Details
// ============================================================================
struct Qwen4DualGpuEngine::Impl {
  SafetensorsArchive archive;
  Qwen4HostTables host_tables;
  Qwen4VisionEncoder vision_encoder;
  WorkerGroup workers;
  DualRankPacketExchange pkt_exchange;
  std::vector<std::unique_ptr<RankRuntime>> ranks;

  // Random uniform float in (0, 1) using SplitMix64.
  static float next_uniform(uint64_t &state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<float>((z >> 40) + 1ULL) * (1.0f / 16777217.0f);
  }

  Status init_rank_scratch(RankRuntime &rt, const Qwen4Config &cfg,
                           const Qwen4EngineConfig &ecfg) {
    CudaDeviceGuard guard(rt.device_id);
    const int32_t world = static_cast<int32_t>(ecfg.device_ids.size());
    const int32_t H = cfg.hidden_size;
    const int32_t hc_dim = cfg.hc_hidden_size();
    const int32_t max_T = ecfg.max_chunk_tokens;
    const int32_t max_W = std::min(ecfg.max_mtp_k + 1, kMaxExchangeTokens);
    const int32_t max_assign = max_T * cfg.num_experts_per_tok;

    const int32_t hk_l = cfg.linear_num_key_heads / world;
    const int32_t hv_l = cfg.linear_num_value_heads / world;
    const int32_t dk_l = hk_l * cfg.linear_key_head_dim;
    const int32_t dv_l = hv_l * cfg.linear_value_head_dim;
    const int32_t dqkv_l = 2 * dk_l + dv_l;
    const int32_t qkvzab_dim = dqkv_l + dv_l + 2 * hv_l;

    const int32_t hq_l = cfg.num_attention_heads / world;
    const int32_t hkv_l = cfg.num_key_value_heads / world;
    const int32_t qgkv_dim = (2 * hq_l + 2 * hkv_l) * cfg.head_dim;
    const int32_t proj_dim = std::max(qkvzab_dim, qgkv_dim);

    const int32_t num_pages =
        (ecfg.max_seq_len + kKvPageSize - 1) / kKvPageSize;
    const int32_t max_comp_blocks = (ecfg.max_seq_len + 3) / 4;

    auto &a = rt.scratch_arena;
    auto st = a.init(rt.device_id, ecfg.scratch_arena_bytes);
    if (!st.is_ok())
      return st;

    // 1. Count GDN and FullAttn layers.
    int32_t num_gdn = 0, num_attn = 0;
    for (auto lt : cfg.layer_types) {
      if (lt == LayerType::LinearAttention)
        ++num_gdn;
      else
        ++num_attn;
    }

    // 2. Allocate 30L GDN recurrent states, conv states, and Verify Commit
    // bufs.
    rt.gdn_states.resize(static_cast<size_t>(num_gdn));
    rt.gdn_convs.resize(static_cast<size_t>(num_gdn));
    rt.gdn_verify_buf.resize(static_cast<size_t>(num_gdn));
    for (int32_t i = 0; i < num_gdn; ++i) {
      rt.gdn_states[i] =
          arena_alloc<float>(a, static_cast<size_t>(hv_l) * 128 * 128);
      rt.gdn_convs[i] =
          arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(dqkv_l) * 3);
      auto &vb = rt.gdn_verify_buf[i];
      vb.qkv_raw =
          arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_W) * dqkv_l);
      vb.q_f32 = arena_alloc<float>(a, static_cast<size_t>(max_W) * hk_l * 128);
      vb.k_f32 = arena_alloc<float>(a, static_cast<size_t>(max_W) * hk_l * 128);
      vb.v_f32 = arena_alloc<float>(a, static_cast<size_t>(max_W) * hv_l * 128);
      vb.alpha_f32 = arena_alloc<float>(a, static_cast<size_t>(max_W) * hv_l);
      vb.beta_f32 = arena_alloc<float>(a, static_cast<size_t>(max_W) * hv_l);
    }

    // 3. Layer 1 PLE conv state [8192, 9].
    rt.ple_conv_state = arena_alloc<__nv_bfloat16>(
        a, static_cast<size_t>(hc_dim) * cfg.ple_conv_state_len());

    // 4. 10L Main + 1L MTP Paged INT8 KV + Indexer Caches.
    rt.attn_kv.resize(static_cast<size_t>(num_attn));
    for (int32_t i = 0; i < num_attn; ++i) {
      st = alloc_attn_cache_slot(a, num_pages, hkv_l, cfg.head_dim,
                                 max_comp_blocks, rt.attn_kv[i]);
      if (!st.is_ok())
        return st;
    }
    if (rt.weights.mtp.present) {
      st = alloc_attn_cache_slot(a, num_pages, hkv_l, cfg.head_dim,
                                 max_comp_blocks, rt.mtp_kv);
      if (!st.is_ok())
        return st;
    }

    // Identity page table [0..num_pages-1].
    rt.page_table = arena_alloc<int32_t>(a, static_cast<size_t>(num_pages));
    std::vector<int32_t> h_pt(static_cast<size_t>(num_pages));
    for (int32_t p = 0; p < num_pages; ++p)
      h_pt[p] = p;
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.page_table, h_pt.data(),
                                      h_pt.size() * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, rt.stream));

    // 5. Activations & HC buffers.
    rt.embed_dev =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * H);
    rt.ple_emb_dev =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * H);
    rt.x_hc =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * hc_dim);
    rt.hc_verify =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_W) * hc_dim);
    rt.last_hc = arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(hc_dim));
    rt.mtp_hc =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * hc_dim);
    rt.sub_in_bf16 =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * H);
    rt.sub_in_i8 = arena_alloc<int8_t>(a, static_cast<size_t>(max_T) * H);
    rt.sub_in_sc = arena_alloc<float>(a, static_cast<size_t>(max_T));
    rt.sub_out_local =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * H);
    rt.sub_out_reduced =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * H);
    rt.shared_out =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * H);
    rt.shared_gate_logit = arena_alloc<float>(a, static_cast<size_t>(max_T));
    rt.alpha_inj = arena_alloc<float>(a, static_cast<size_t>(max_T) * 4);
    rt.proj_buf =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * proj_dim);
    rt.attn_out_bf16 =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * H);
    rt.attn_out_i8 = arena_alloc<int8_t>(a, static_cast<size_t>(max_T) * H);
    rt.attn_out_sc = arena_alloc<float>(a, static_cast<size_t>(max_T));
    rt.q_i8 = arena_alloc<int8_t>(a, static_cast<size_t>(max_T) * hq_l *
                                         cfg.head_dim);
    rt.q_sc = arena_alloc<float>(a, static_cast<size_t>(max_T) * hq_l);
    rt.idx_qk_scratch = arena_alloc<__nv_bfloat16>(
        a, static_cast<size_t>(max_T) *
               (cfg.indexer_n_heads + cfg.indexer_kv_heads) *
               cfg.indexer_head_dim);
    rt.q_idx_i8 =
        arena_alloc<int8_t>(a, static_cast<size_t>(max_T) *
                                   cfg.indexer_n_heads * cfg.indexer_head_dim);
    rt.q_idx_sc =
        arena_alloc<float>(a, static_cast<size_t>(max_T) * cfg.indexer_n_heads);

    rt.d_pos_ids = arena_alloc<int32_t>(a, static_cast<size_t>(max_T) * 3);
    rt.d_slot_mapping = arena_alloc<int32_t>(a, static_cast<size_t>(max_T));

    // 6. LMHead & Sampling buffers.
    rt.lm_logits = arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_W) *
                                                     rt.weights.vocab_local);
    rt.topk_ws = arena_alloc<LocalTopKWorkspace>(a, static_cast<size_t>(max_W));
    rt.local_pkts = arena_alloc<LocalTopKPacket>(a, static_cast<size_t>(max_W));
    rt.pkt_rank0 = arena_alloc<LocalTopKPacket>(a, static_cast<size_t>(max_W));
    rt.pkt_rank1 = arena_alloc<LocalTopKPacket>(a, static_cast<size_t>(max_W));
    rt.d_draft_tokens = arena_alloc<int32_t>(a, static_cast<size_t>(max_W));
    rt.d_draft_probs = arena_alloc<float>(a, static_cast<size_t>(max_W));
    rt.d_rand_u = arena_alloc<float>(a, static_cast<size_t>(max_W));
    rt.d_accepted_tokens = arena_alloc<int32_t>(a, static_cast<size_t>(max_W));
    rt.d_num_accept = arena_alloc<int32_t>(a, 1);
    rt.d_stop_flag = arena_alloc<uint32_t>(a, 1);
    rt.d_total_local_assign = arena_alloc<int32_t>(a, 1);

    // 7. Kernel Workspaces.
    rt.lin_ws.splitk_acc_elems =
        static_cast<size_t>(max_W) * rt.weights.vocab_local * 8;
    rt.lin_ws.splitk_acc = arena_alloc<float>(a, rt.lin_ws.splitk_acc_elems);

    rt.hc_ws.x_norm_bf16 =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * hc_dim);
    rt.hc_ws.x_norm_int8 =
        arena_alloc<int8_t>(a, static_cast<size_t>(max_T) * hc_dim);
    rt.hc_ws.x_norm_scales = arena_alloc<float>(a, static_cast<size_t>(max_T));
    rt.hc_ws.down_bf16 = arena_alloc<__nv_bfloat16>(
        a, static_cast<size_t>(max_T) * cfg.hc_lowrank);
    rt.hc_ws.down_int8 =
        arena_alloc<int8_t>(a, static_cast<size_t>(max_T) * cfg.hc_lowrank);
    rt.hc_ws.down_scales = arena_alloc<float>(a, static_cast<size_t>(max_T));
    rt.hc_ws.up_bf16 =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * hc_dim);

    rt.ple_ws.emb_int8 = arena_alloc<int8_t>(a, static_cast<size_t>(max_T) * H);
    rt.ple_ws.emb_scales = arena_alloc<float>(a, static_cast<size_t>(max_T));
    rt.ple_ws.k_bf16 =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * hc_dim);
    rt.ple_ws.v_bf16 =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * H);
    rt.ple_ws.gv_bf16 =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * hc_dim);
    rt.ple_ws.gv_normed =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * hc_dim);

    rt.shared_ws.gate_up_bf16 =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * 2 *
                                          cfg.shared_expert_intermediate_size);
    rt.shared_ws.act_int8 = arena_alloc<int8_t>(
        a, static_cast<size_t>(max_T) * cfg.shared_expert_intermediate_size);
    rt.shared_ws.act_scales = arena_alloc<float>(a, static_cast<size_t>(max_T));

    rt.mtp_fuse_ws.emb_int8 =
        arena_alloc<int8_t>(a, static_cast<size_t>(max_T) * H);
    rt.mtp_fuse_ws.emb_scales =
        arena_alloc<float>(a, static_cast<size_t>(max_T));
    rt.mtp_fuse_ws.e_proj =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * H);
    rt.mtp_fuse_ws.h_int8 =
        arena_alloc<int8_t>(a, static_cast<size_t>(max_T) * hc_dim);
    rt.mtp_fuse_ws.h_scales =
        arena_alloc<float>(a, static_cast<size_t>(max_T) * 4);

    rt.mtp_moe_ws.inter_f32 = arena_alloc<float>(
        a, static_cast<size_t>(max_assign) * cfg.moe_intermediate_size);
    rt.mtp_moe_ws.inter_i8 = arena_alloc<int8_t>(
        a, static_cast<size_t>(max_assign) * cfg.moe_intermediate_size);
    rt.mtp_moe_ws.inter_scales =
        arena_alloc<float>(a, static_cast<size_t>(max_assign));
    rt.mtp_moe_ws.pair_to_expert =
        arena_alloc<int32_t>(a, static_cast<size_t>(max_assign));
    rt.mtp_moe_ws.out_f32 =
        arena_alloc<float>(a, static_cast<size_t>(max_T) * H);

    // GDN Chunk-32 Prefill & Recurrence workspace.
    const int32_t max_chunks32 = (max_T + 31) / 32;
    rt.gdn_ws.q_f32 = arena_alloc<float>(a, static_cast<size_t>(max_T) * dk_l);
    rt.gdn_ws.k_f32 = arena_alloc<float>(a, static_cast<size_t>(max_T) * dk_l);
    rt.gdn_ws.v_f32 = arena_alloc<float>(a, static_cast<size_t>(max_T) * dv_l);
    rt.gdn_ws.alpha_f32 =
        arena_alloc<float>(a, static_cast<size_t>(max_T) * hv_l);
    rt.gdn_ws.beta_f32 =
        arena_alloc<float>(a, static_cast<size_t>(max_T) * hv_l);
    rt.gdn_ws.o_f32 = arena_alloc<float>(a, static_cast<size_t>(max_T) * dv_l);
    rt.gdn_ws.chunk_w_bf16 =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * dv_l);
    rt.gdn_ws.chunk_u_bf16 =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_T) * dv_l);
    rt.gdn_ws.chunk_l_bf16 = arena_alloc<__nv_bfloat16>(
        a, static_cast<size_t>(max_chunks32) * hv_l * 32 * 32);
    rt.gdn_ws.chunk_g_f32 =
        arena_alloc<float>(a, static_cast<size_t>(max_T) * hv_l);

    // SparseAttn Split-KV & Indexer workspace.
    rt.attn_ws.max_splits = 64;
    rt.attn_ws.max_comp_blocks = max_comp_blocks;
    rt.attn_ws.split_o =
        arena_alloc<float>(a, static_cast<size_t>(max_W) * hq_l *
                                  rt.attn_ws.max_splits * cfg.head_dim);
    rt.attn_ws.split_m = arena_alloc<float>(
        a, static_cast<size_t>(max_W) * hq_l * rt.attn_ws.max_splits);
    rt.attn_ws.split_l = arena_alloc<float>(
        a, static_cast<size_t>(max_W) * hq_l * rt.attn_ws.max_splits);
    rt.attn_ws.combine_bf16 =
        arena_alloc<__nv_bfloat16>(a, static_cast<size_t>(max_W) * H);
    rt.attn_ws.combine_sync =
        arena_alloc<uint32_t>(a, static_cast<size_t>(max_W) * 2);
    rt.attn_ws.idx_scores =
        arena_alloc<float>(a, static_cast<size_t>(max_W) * max_comp_blocks);
    rt.attn_ws.selected_blocks = arena_alloc<int32_t>(
        a, static_cast<size_t>(max_W) * (cfg.indexer_budget / 4));
    rt.attn_ws.idx_scratch =
        arena_alloc<uint32_t>(a, static_cast<size_t>(max_W) * 272);
    EDGENG_CUDA_CHECK(cudaMemsetAsync(
        rt.attn_ws.combine_sync, 0,
        static_cast<size_t>(max_W) * 2 * sizeof(uint32_t), rt.stream));
    EDGENG_CUDA_CHECK(cudaMemsetAsync(
        rt.attn_ws.idx_scratch, 0,
        static_cast<size_t>(max_W) * 272 * sizeof(uint32_t), rt.stream));

    // Router + NVFP4 MoE workspace.
    const int32_t e_local = cfg.num_experts / world;
    rt.router_ws.router_logits = arena_alloc<float>(a, 16ULL * cfg.num_experts);
    rt.router_ws.top8_ids =
        arena_alloc<int32_t>(a, static_cast<size_t>(max_T) * 8);
    rt.router_ws.top8_weights =
        arena_alloc<float>(a, static_cast<size_t>(max_T) * 8);
    rt.router_ws.expert_counts =
        arena_alloc<int32_t>(a, static_cast<size_t>(e_local));
    rt.router_ws.expert_cursors =
        arena_alloc<int32_t>(a, static_cast<size_t>(e_local));

    rt.moe_ws.expert_offsets =
        arena_alloc<int32_t>(a, static_cast<size_t>(e_local + 1));
    rt.moe_ws.permuted_tok_ids =
        arena_alloc<int32_t>(a, static_cast<size_t>(max_assign));
    rt.moe_ws.permuted_weights =
        arena_alloc<float>(a, static_cast<size_t>(max_assign));
    rt.moe_ws.schedule = arena_alloc<MoeScheduleMeta>(a, 1);
    rt.moe_ws.x_int8 = arena_alloc<int8_t>(a, static_cast<size_t>(max_T) * H);
    rt.moe_ws.x_scales = arena_alloc<float>(a, static_cast<size_t>(max_T));
    rt.moe_ws.gate_up_f32_acc = arena_alloc<float>(
        a, static_cast<size_t>(max_assign) * 2 * cfg.moe_intermediate_size);
    rt.moe_ws.inter_bf16 = arena_alloc<__nv_bfloat16>(
        a, static_cast<size_t>(max_assign) * cfg.moe_intermediate_size);
    rt.moe_ws.inter_int8 = arena_alloc<int8_t>(
        a, static_cast<size_t>(max_assign) * cfg.moe_intermediate_size);
    rt.moe_ws.inter_scales =
        arena_alloc<float>(a, static_cast<size_t>(max_assign));
    rt.moe_ws.out_f32_acc =
        arena_alloc<float>(a, static_cast<size_t>(max_T) * H);

    // Verify all scratch pointers succeeded.
    if (!rt.moe_ws.out_f32_acc || !rt.lin_ws.splitk_acc ||
        !rt.attn_ws.idx_scratch) {
      return Status::error(-1, "Scratch arena OOM during Qwen4 runtime init");
    }

    // 8. Pinned host buffers for fast async transfers.
    EDGENG_CUDA_CHECK(cudaHostAlloc(
        &rt.h_embed_pin, static_cast<size_t>(max_T) * H * sizeof(uint16_t),
        cudaHostAllocDefault));
    EDGENG_CUDA_CHECK(cudaHostAlloc(
        &rt.h_ple_pin, static_cast<size_t>(max_T) * H * sizeof(uint16_t),
        cudaHostAllocDefault));
    EDGENG_CUDA_CHECK(cudaHostAlloc(
        &rt.h_pos_pin, static_cast<size_t>(max_T) * 3 * sizeof(int32_t),
        cudaHostAllocDefault));
    EDGENG_CUDA_CHECK(cudaHostAlloc(
        &rt.h_slot_pin, static_cast<size_t>(max_T) * sizeof(int32_t),
        cudaHostAllocDefault));
    EDGENG_CUDA_CHECK(cudaHostAlloc(
        &rt.h_mtp_pos_pin, static_cast<size_t>(max_T) * 3 * sizeof(int32_t),
        cudaHostAllocDefault));
    EDGENG_CUDA_CHECK(cudaHostAlloc(
        &rt.h_mtp_slot_pin, static_cast<size_t>(max_T) * sizeof(int32_t),
        cudaHostAllocDefault));
    EDGENG_CUDA_CHECK(cudaHostAlloc(
        &rt.h_sample_out_pin, static_cast<size_t>(max_W + 2) * sizeof(int32_t),
        cudaHostAllocDefault));
    EDGENG_CUDA_CHECK(cudaHostAlloc(
        &rt.h_draft_tok_pin, static_cast<size_t>(max_W) * sizeof(int32_t),
        cudaHostAllocDefault));
    EDGENG_CUDA_CHECK(cudaHostAlloc(&rt.h_rand_u_pin,
                                    static_cast<size_t>(max_W) * sizeof(float),
                                    cudaHostAllocDefault));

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
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(rt.stream));
    return Status::ok();
  }

  // Runs a single Full Attention + QSA Indexer + TP2 o_proj + AllReduce block.
  Status run_full_attn_sublayer(RankRuntime &rt,
                                const Qwen4FullAttnLayerWeights &aw,
                                FullAttnCacheSlot &cache, int32_t kv_len_before,
                                int32_t T, ICommunicator *comm,
                                const Qwen4Config &cfg, cudaStream_t stream) {
    const int32_t hq_l = rt.attn_cfg.num_q_heads;
    const int32_t hkv_l = rt.attn_cfg.num_kv_heads;
    const int32_t D = cfg.head_dim;
    const int32_t q_off = 0;
    const int32_t gate_off = hq_l * D;
    const int32_t k_off = 2 * hq_l * D;
    const int32_t v_off = (2 * hq_l + hkv_l) * D;

    // 1. Fused Q/Gate/K/V W8A8 projection -> [T, 4608]
    auto st = launch_int8_linear(rt.sub_in_i8, rt.sub_in_sc, rt.proj_buf,
                                 nullptr, T, aw.qgkv_proj, &rt.lin_ws, stream);
    if (!st.is_ok())
      return st;

    // 2. Q/K (1+w) RMSNorm + 25% MRoPE + INT8 KV Cache Append.
    st = launch_qknorm_mrope_int8_kv_append(
        rt.proj_buf + q_off, rt.proj_buf + k_off, rt.proj_buf + v_off,
        aw.q_norm_w, aw.k_norm_w, rt.d_pos_ids, rt.d_slot_mapping, rt.q_i8,
        rt.q_sc, cache.kv, T, rt.attn_cfg, stream);
    if (!st.is_ok())
      return st;

    // 3. Always update Indexer Q/K and 4-token compressed keys.
    st = launch_qwen4_indexer_prep(
        rt.sub_in_i8, rt.sub_in_sc, aw.index_qk_proj, aw.idx_q_ln_w,
        aw.idx_k_ln_w, rt.d_pos_ids, kv_len_before, T, cfg.rms_norm_eps,
        cfg.rope_theta, cfg.mrope_section[0], cfg.mrope_section[1],
        cfg.mrope_section[2], rt.idx_qk_scratch, rt.q_idx_i8, rt.q_idx_sc,
        cache.k_raw_ring, cache.k_pos_ring, cache.k_comp_i8, cache.k_comp_scale,
        &rt.lin_ws, stream);
    if (!st.is_ok())
      return st;

    // 4. Attention (Prefill TC FA2 vs Dense/Sparse Split-KV FlashDecode).
    const int32_t total_kv = kv_len_before + T;
    if (T > 8) {
      st = launch_int8_kv_prefill_attn(rt.q_i8, rt.q_sc, rt.proj_buf + gate_off,
                                       cache.kv, rt.page_table, total_kv, T,
                                       rt.attn_out_bf16, rt.attn_out_i8,
                                       rt.attn_out_sc, rt.attn_cfg, stream);
    } else if (total_kv <= cfg.indexer_budget) {
      st = launch_int8_kv_flash_decode(
          rt.q_i8, rt.q_sc, rt.proj_buf + gate_off, cache.kv, rt.page_table,
          total_kv, nullptr, 0, T, rt.attn_out_bf16, rt.attn_out_i8,
          rt.attn_out_sc, rt.attn_ws, rt.attn_cfg, stream, false);
    } else {
      // Include trailing incomplete 4-token block via local_keep_blocks=32.
      const int32_t num_comp_blocks = (total_kv + 3) / 4;
      const int32_t top_k_blocks = cfg.indexer_budget / 4;
      const int32_t local_keep = 32;
      const bool shared = (T > 1);
      st = launch_indexer_topk_blocks(rt.q_idx_i8, rt.q_idx_sc, nullptr,
                                      cache.k_comp_i8, cache.k_comp_scale, T,
                                      num_comp_blocks, top_k_blocks, local_keep,
                                      rt.attn_ws, rt.attn_cfg, stream, shared);
      if (!st.is_ok())
        return st;
      st = launch_int8_kv_flash_decode(
          rt.q_i8, rt.q_sc, rt.proj_buf + gate_off, cache.kv, rt.page_table,
          total_kv, rt.attn_ws.selected_blocks, top_k_blocks, T,
          rt.attn_out_bf16, rt.attn_out_i8, rt.attn_out_sc, rt.attn_ws,
          rt.attn_cfg, stream, shared);
    }
    if (!st.is_ok())
      return st;

    // 5. Column-parallel TP2 o_proj + AllReduce.
    const bool multi_gpu = (comm != nullptr && comm->world_size() > 1);
    __nv_bfloat16 *o_dst = multi_gpu ? rt.sub_out_local : rt.sub_out_reduced;
    st = launch_int8_linear(rt.attn_out_i8, rt.attn_out_sc, o_dst, nullptr, T,
                            aw.o_proj, &rt.lin_ws, stream);
    if (!st.is_ok())
      return st;
    if (multi_gpu) {
      st = comm->all_reduce_sum(rt.sub_out_local, rt.sub_out_reduced,
                                static_cast<size_t>(T) * cfg.hidden_size,
                                DType::BF16, rt.rank, stream);
    }
    return st;
  }

  // Runs a single GDN sublayer (with Read-Only Verify support + Verify buffer
  // recording for zero-recompute MTP Fast Commit!).
  Status run_gdn_sublayer(RankRuntime &rt, const Qwen4GdnLayerWeights &gw,
                          int32_t gdn_idx, int32_t T, bool update_state,
                          bool force_fp32_verify, ICommunicator *comm,
                          const Qwen4Config &cfg, cudaStream_t stream) {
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

    // 5. Column-parallel TP2 out_proj + AllReduce.
    const bool multi_gpu = (comm != nullptr && comm->world_size() > 1);
    __nv_bfloat16 *o_dst = multi_gpu ? rt.sub_out_local : rt.sub_out_reduced;
    st = launch_int8_linear(rt.attn_out_i8, rt.attn_out_sc, o_dst, nullptr, T,
                            gw.out_proj, &rt.lin_ws, stream);
    if (!st.is_ok())
      return st;
    if (multi_gpu) {
      st = comm->all_reduce_sum(rt.sub_out_local, rt.sub_out_reduced,
                                static_cast<size_t>(T) * cfg.hidden_size,
                                DType::BF16, rt.rank, stream);
    }
    return st;
  }

  // Runs MoE Router + EP2 NVFP4 Experts + Split-Phase PCIe AllReduce OVERLAPPED
  // with Shared Expert MLP!
  Status run_nvfp4_moe_and_shared(RankRuntime &rt,
                                  const Qwen4DecoderLayerWeights &lw, int32_t T,
                                  ICommunicator *comm, const Qwen4Config &cfg,
                                  cudaStream_t stream) {
    const int32_t world = comm ? comm->world_size() : 1;
    const bool multi_gpu = (world > 1);

    // 1. FP32 Router + Top-8 + EP2 local filter & permute.
    auto st = launch_moe_router_ep2_permute(
        rt.sub_in_bf16, lw.moe_common.router_w, T, cfg.hidden_size,
        cfg.num_experts, rt.rank, world, cfg.norm_topk_prob,
        rt.moe_ws.expert_offsets, rt.moe_ws.permuted_tok_ids,
        rt.moe_ws.permuted_weights, rt.d_total_local_assign, rt.router_ws,
        stream);
    if (!st.is_ok())
      return st;

    // 2. Persistent NVFP4 -> INT8 TC Routed Experts (upper bound T*8, 0 sync!).
    __nv_bfloat16 *moe_dst = multi_gpu ? rt.sub_out_local : rt.sub_out_reduced;
    st = launch_nvfp4_moe_ffn(rt.sub_in_bf16, moe_dst, T, T * 8,
                              lw.nvfp4_experts, rt.moe_ws,
                              Nvfp4ComputeMode::Int8TensorCore, stream);
    if (!st.is_ok())
      return st;

    // 3. Split-Phase AllReduce Push -> hides PCIe transfer behind Shared MLP!
    if (multi_gpu) {
      st = comm->all_reduce_push(rt.sub_out_local,
                                 static_cast<size_t>(T) * cfg.hidden_size,
                                 DType::BF16, rt.rank, stream);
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

    // 5. Split-Phase AllReduce Wait + Reduce.
    if (multi_gpu) {
      st = comm->all_reduce_wait_reduce(
          rt.sub_out_local, nullptr, rt.sub_out_reduced,
          static_cast<size_t>(T) * cfg.hidden_size, DType::BF16, rt.rank,
          stream);
    }
    return st;
  }

  // Runs a contiguous range of layers [l_begin .. l_end) (used both eagerly
  // and inside piecewise CUDA Graphs for kv_len-invariant GDN triplets!).
  Status run_main_layer_range(RankRuntime &rt, int32_t l_begin, int32_t l_end,
                              int32_t T, int32_t kv_len_before,
                              bool update_state, bool force_fp32_verify,
                              bool &pending_mlp_inject, ICommunicator *comm,
                              const Qwen4Config &cfg, cudaStream_t stream) {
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
        auto st = launch_qwen4_ple_layer(
            rt.x_hc, rt.ple_emb_dev, lw.ple.key_proj, lw.ple.value_proj,
            lw.ple.norm_key_w, lw.ple.norm_query_w, lw.ple.norm_conv_w,
            lw.ple.conv1d_w, rt.ple_conv_state, T, cfg.rms_norm_eps,
            update_state, rt.ple_ws, &rt.lin_ws, stream);
        if (!st.is_ok())
          return st;
      }

      // Attn GatedResidual (fused with previous layer's MLP PostInject!).
      auto st = launch_qwen4_gated_residual(
          rt.x_hc, pending_mlp_inject ? rt.sub_out_reduced : nullptr, nullptr,
          pending_mlp_inject ? rt.shared_out : nullptr,
          pending_mlp_inject ? rt.shared_gate_logit : nullptr,
          pending_mlp_inject ? rt.alpha_inj : nullptr, lw.attn_hc.hc_norm_w,
          lw.attn_hc.block_inject_w, lw.attn_hc.down, lw.attn_hc.up,
          rt.sub_in_bf16, rt.sub_in_i8, rt.sub_in_sc, rt.alpha_inj, T,
          cfg.rms_norm_eps, rt.hc_ws, &rt.lin_ws, stream);
      if (!st.is_ok())
        return st;
      pending_mlp_inject = false;

      // Attention or GDN sublayer.
      if (lw.type == LayerType::LinearAttention) {
        st = run_gdn_sublayer(rt, lw.gdn, lw.gdn_idx, T, update_state,
                              force_fp32_verify, comm, cfg, stream);
      } else {
        st = run_full_attn_sublayer(
            rt, lw.attn, rt.attn_kv[static_cast<size_t>(lw.attn_idx)],
            kv_len_before, T, comm, cfg, stream);
      }
      if (!st.is_ok())
        return st;

      // MLP GatedResidual (ALWAYS fused with Attn/GDN PostInject!).
      st = launch_qwen4_gated_residual(
          rt.x_hc, rt.sub_out_reduced, nullptr, nullptr, nullptr, rt.alpha_inj,
          lw.mlp_hc.hc_norm_w, lw.mlp_hc.block_inject_w, lw.mlp_hc.down,
          lw.mlp_hc.up, rt.sub_in_bf16, rt.sub_in_i8, rt.sub_in_sc,
          rt.alpha_inj, T, cfg.rms_norm_eps, rt.hc_ws, &rt.lin_ws, stream);
      if (!st.is_ok())
        return st;

      // Routed NVFP4 Experts + Overlapped Shared Expert MLP + AllReduce.
      st = run_nvfp4_moe_and_shared(rt, lw, T, comm, cfg, stream);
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
                            ICommunicator *comm, const Qwen4Config &cfg) {
    cudaStream_t stream = rt.stream;

    // Init 4-stream x_hc [T, 8192] from embed_dev [T, 2048].
    auto st =
        launch_qwen4_init_hc(rt.embed_dev, rt.x_hc, T, cfg.hidden_size, stream);
    if (!st.is_ok())
      return st;

    const bool use_graph = ecfg.use_cuda_graph && (T <= kMaxExchangeTokens);
    bool pending_mlp_inject = false;

    int32_t l = 0;
    const int32_t n_layers = cfg.num_hidden_layers;
    while (l < n_layers) {
      if (cfg.layer_types[static_cast<size_t>(l)] == LayerType::FullAttention) {
        const auto &lw = rt.weights.layers[static_cast<size_t>(l)];
        // 1. Attn GatedResidual + Full Attention (kv_len-dependent!).
        st = launch_qwen4_gated_residual(
            rt.x_hc, pending_mlp_inject ? rt.sub_out_reduced : nullptr, nullptr,
            pending_mlp_inject ? rt.shared_out : nullptr,
            pending_mlp_inject ? rt.shared_gate_logit : nullptr,
            pending_mlp_inject ? rt.alpha_inj : nullptr, lw.attn_hc.hc_norm_w,
            lw.attn_hc.block_inject_w, lw.attn_hc.down, lw.attn_hc.up,
            rt.sub_in_bf16, rt.sub_in_i8, rt.sub_in_sc, rt.alpha_inj, T,
            cfg.rms_norm_eps, rt.hc_ws, &rt.lin_ws, stream);
        if (!st.is_ok())
          return st;
        pending_mlp_inject = false;

        st = run_full_attn_sublayer(
            rt, lw.attn, rt.attn_kv[static_cast<size_t>(lw.attn_idx)],
            kv_len_before, T, comm, cfg, stream);
        if (!st.is_ok())
          return st;

        // 2. MLP GatedResidual + NVFP4 MoE + SharedMLP + AllReduce (100%
        //    kv_len-invariant -> CUDA Graph capturable across all 10 layers!).
        auto run_moe_half = [&](cudaStream_t s) -> Status {
          auto ms = launch_qwen4_gated_residual(
              rt.x_hc, rt.sub_out_reduced, nullptr, nullptr, nullptr,
              rt.alpha_inj, lw.mlp_hc.hc_norm_w, lw.mlp_hc.block_inject_w,
              lw.mlp_hc.down, lw.mlp_hc.up, rt.sub_in_bf16, rt.sub_in_i8,
              rt.sub_in_sc, rt.alpha_inj, T, cfg.rms_norm_eps, rt.hc_ws,
              &rt.lin_ws, s);
          if (!ms.is_ok())
            return ms;
          ms = run_nvfp4_moe_and_shared(rt, lw, T, comm, cfg, s);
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
          GraphKey gk;
          gk.kind = StepKind::DecodeVerify;
          gk.batch_size = 1000 + l;
          gk.num_tokens = T;
          gk.variant_id = 0;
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
          GraphKey gk;
          gk.kind = update_state ? StepKind::DecodeVerify : StepKind::MtpDraft;
          gk.batch_size = l; // segment start layer
          gk.num_tokens = T;
          gk.variant_id = (pending_mlp_inject ? 1 : 0) |
                          (ecfg.force_fp32_gdn_verify ? 2 : 0);
          const bool init_pending = pending_mlp_inject;
          st = rt.graph_pool.launch_or_capture(
              gk, stream, [&](cudaStream_t cap_s) -> Status {
                bool p_flag = init_pending;
                return run_main_layer_range(
                    rt, l, r, T, kv_len_before, update_state,
                    ecfg.force_fp32_gdn_verify, p_flag, comm, cfg, cap_s);
              });
          if (!st.is_ok())
            return st;
          pending_mlp_inject = true;
        } else {
          st = run_main_layer_range(rt, l, r, T, kv_len_before, update_state,
                                    ecfg.force_fp32_gdn_verify,
                                    pending_mlp_inject, comm, cfg, stream);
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
  Status run_lm_head_and_sample(RankRuntime &rt,
                                const Qwen4GatedResidualWeights &mixer,
                                __nv_bfloat16 *hc_src, int32_t M_logits,
                                int32_t num_draft_k, float temperature,
                                bool use_draft_i4, const Qwen4Config &cfg,
                                cudaStream_t stream) {
    auto st = launch_qwen4_gated_residual(
        hc_src, nullptr, nullptr, nullptr, nullptr, nullptr, mixer.hc_norm_w,
        nullptr, mixer.down, mixer.up, rt.sub_in_bf16, rt.sub_in_i8,
        rt.sub_in_sc, nullptr, M_logits, cfg.rms_norm_eps, rt.hc_ws, &rt.lin_ws,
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

    st = pkt_exchange.exchange(rt.local_pkts, rt.pkt_rank0, rt.pkt_rank1,
                               M_logits, rt.rank, stream);
    if (!st.is_ok())
      return st;

    return launch_tp2_merge_and_mtp_sample(
        rt.pkt_rank0, rt.pkt_rank1,
        (num_draft_k > 0) ? rt.d_draft_tokens : nullptr,
        (num_draft_k > 0) ? rt.d_draft_probs : nullptr, rt.d_rand_u,
        num_draft_k, temperature, cfg.eos_token_id, rt.d_accepted_tokens,
        rt.d_num_accept, rt.d_stop_flag, stream);
  }

  // Runs the 1-layer MTP module on `T` tokens:
  //   inputs: `embed_in [T, 2048]` + `hc_in [T, 8192]` -> writes `rt.mtp_hc [T,
  //   8192]`. If `do_sample == true` (T == 1 during Draft rollout), also runs
  //   `mtp.final_mixer` + fast INT4-G64 draft TP2 `lm_head` + sampling!
  Status run_mtp_layer(RankRuntime &rt, const __nv_bfloat16 *embed_in,
                       const __nv_bfloat16 *hc_in, int32_t mtp_kv_before,
                       int32_t T, bool do_sample, float temperature,
                       int32_t draft_prob_slot, bool use_graph,
                       ICommunicator *comm, const Qwen4Config &cfg) {
    cudaStream_t stream = rt.stream;
    const auto &mw = rt.weights.mtp;
    const int32_t world = comm ? comm->world_size() : 1;
    const bool multi_gpu = (world > 1);
    const int32_t e_local = cfg.num_experts / world;

    // 1. MTP input fusion + Attn GatedResidual (capturable for T==1 Draft!).
    auto run_mtp_pre = [&](cudaStream_t s) -> Status {
      auto ps = launch_qwen4_mtp_input_fuse(
          embed_in, hc_in, mw.pre_fc_norm_emb_w, mw.pre_fc_norm_hid_w,
          mw.fc_embedding, mw.fc_hidden, rt.mtp_hc, T, cfg.rms_norm_eps,
          rt.mtp_fuse_ws, &rt.lin_ws, s);
      if (!ps.is_ok())
        return ps;
      return launch_qwen4_gated_residual(
          rt.mtp_hc, nullptr, nullptr, nullptr, nullptr, nullptr,
          mw.attn_hc.hc_norm_w, mw.attn_hc.block_inject_w, mw.attn_hc.down,
          mw.attn_hc.up, rt.sub_in_bf16, rt.sub_in_i8, rt.sub_in_sc,
          rt.alpha_inj, T, cfg.rms_norm_eps, rt.hc_ws, &rt.lin_ws, s);
    };
    Status st;
    if (use_graph && T == 1 && do_sample) {
      GraphKey gk;
      gk.kind = StepKind::MtpDraft;
      gk.batch_size = 2000;
      gk.num_tokens = 1;
      gk.variant_id = (hc_in == rt.last_hc) ? 0 : 1;
      st = rt.graph_pool.launch_or_capture(gk, stream, run_mtp_pre);
    } else {
      st = run_mtp_pre(stream);
    }
    if (!st.is_ok())
      return st;

    // 2. Full Attention (kv_len-dependent!).
    st = run_full_attn_sublayer(rt, mw.attn, rt.mtp_kv, mtp_kv_before, T, comm,
                                cfg, stream);
    if (!st.is_ok())
      return st;

    // 3..6. Entire kv_len-invariant MTP Tail (MLP GatedResidual + Router +
    //       MTP W8A8 MoE + Overlapped SharedMLP + AllReduce + PostInject +
    //       FinalMixer + INT4-G64 Draft LMHead + TopK + Exchange + Sample!).
    auto run_mtp_tail = [&](cudaStream_t s) -> Status {
      auto ts = launch_qwen4_gated_residual(
          rt.mtp_hc, rt.sub_out_reduced, nullptr, nullptr, nullptr,
          rt.alpha_inj, mw.mlp_hc.hc_norm_w, mw.mlp_hc.block_inject_w,
          mw.mlp_hc.down, mw.mlp_hc.up, rt.sub_in_bf16, rt.sub_in_i8,
          rt.sub_in_sc, rt.alpha_inj, T, cfg.rms_norm_eps, rt.hc_ws, &rt.lin_ws,
          s);
      if (!ts.is_ok())
        return ts;

      ts = launch_moe_router_ep2_permute(
          rt.sub_in_bf16, mw.moe_common.router_w, T, cfg.hidden_size,
          cfg.num_experts, rt.rank, world, cfg.norm_topk_prob,
          rt.moe_ws.expert_offsets, rt.moe_ws.permuted_tok_ids,
          rt.moe_ws.permuted_weights, rt.d_total_local_assign, rt.router_ws, s);
      if (!ts.is_ok())
        return ts;

      __nv_bfloat16 *moe_dst =
          multi_gpu ? rt.sub_out_local : rt.sub_out_reduced;
      ts = launch_qwen4_mtp_w8a8_experts(
          rt.sub_in_i8, rt.sub_in_sc, mw.experts_gate_up_i8,
          mw.experts_gate_up_scales, mw.experts_down_i8, mw.experts_down_scales,
          rt.moe_ws.expert_offsets, rt.moe_ws.permuted_tok_ids,
          rt.moe_ws.permuted_weights, rt.d_total_local_assign, moe_dst,
          rt.mtp_moe_ws, T, e_local, s);
      if (!ts.is_ok())
        return ts;

      if (multi_gpu) {
        ts = comm->all_reduce_push(rt.sub_out_local,
                                   static_cast<size_t>(T) * cfg.hidden_size,
                                   DType::BF16, rt.rank, s);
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

      if (multi_gpu) {
        ts = comm->all_reduce_wait_reduce(
            rt.sub_out_local, nullptr, rt.sub_out_reduced,
            static_cast<size_t>(T) * cfg.hidden_size, DType::BF16, rt.rank, s);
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
              rt.d_draft_probs + draft_prob_slot);
          EDGENG_CUDA_CHECK(cudaGetLastError());
        }
      }
      return Status::ok();
    };

    if (use_graph && T == 1 && do_sample && temperature <= 0.0f) {
      GraphKey gk;
      gk.kind = StepKind::MtpDraft;
      gk.batch_size = 2100 + std::max(0, draft_prob_slot);
      gk.num_tokens = 1;
      gk.variant_id = 0;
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
    comm_.reset();
    impl_.reset();
  }
}

Status Qwen4DualGpuEngine::init(const Qwen4EngineConfig &cfg) {
  eng_cfg_ = cfg;
  if (eng_cfg_.device_ids.empty() || eng_cfg_.device_ids.size() > 2) {
    return Status::error(-1, "Qwen4DualGpuEngine supports 1 or 2 GPUs");
  }
  eng_cfg_.max_mtp_k =
      std::clamp(eng_cfg_.max_mtp_k, 0, kMaxExchangeTokens - 1);

  auto st = load_qwen4_config(eng_cfg_.model_dir, model_cfg_);
  if (!st.is_ok())
    return st;

  impl_ = std::make_unique<Impl>();

  // 1. Open safetensors archive (zero-copy mmap) & bind Host RAM tables.
  st = impl_->archive.open_dir(eng_cfg_.model_dir);
  if (!st.is_ok())
    return st;

  st = impl_->host_tables.bind(impl_->archive, model_cfg_);
  if (!st.is_ok())
    return st;

  // 2. Initialize multi-GPU communicator (`pcie_dual`) & packet exchange.
  const int world_size = static_cast<int>(eng_cfg_.device_ids.size());
  if (world_size == 2) {
    CommConfig ccfg;
    ccfg.device_ids = eng_cfg_.device_ids;
    ccfg.buffer_bytes = 32ULL * 1024 * 1024;
    ccfg.force_host_shm = eng_cfg_.force_host_shm;
    st = comm::create_pcie_dual_communicator(ccfg, comm_);
    if (!st.is_ok())
      return st;
  }
  st = impl_->pkt_exchange.init(eng_cfg_.device_ids);
  if (!st.is_ok())
    return st;

  // 3. Start 1-thread-per-GPU worker pool.
  st = impl_->workers.start(eng_cfg_.device_ids);
  if (!st.is_ok())
    return st;

  // 4. Parallel weight loading + repacking + scratch arena setup across GPUs!
  impl_->ranks.resize(static_cast<size_t>(world_size));
  st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto rt = std::make_unique<RankRuntime>();
    rt->rank = rank;
    rt->device_id = dev_id;
    EDGENG_CUDA_CHECK(
        cudaStreamCreateWithFlags(&rt->stream, cudaStreamNonBlocking));
    auto r_st = rt->weight_arena.init(dev_id, eng_cfg_.weight_arena_bytes);
    if (!r_st.is_ok())
      return r_st;

    r_st = load_qwen4_rank_weights(impl_->archive, model_cfg_, rank, world_size,
                                   dev_id, rt->weight_arena, rt->weights,
                                   rt->stream);
    if (!r_st.is_ok())
      return r_st;

    r_st = impl_->init_rank_scratch(*rt, model_cfg_, eng_cfg_);
    if (!r_st.is_ok())
      return r_st;

    impl_->ranks[static_cast<size_t>(rank)] = std::move(rt);
    return Status::ok();
  });
  if (!st.is_ok())
    return st;

  has_mtp_ = eng_cfg_.enable_mtp && impl_->ranks[0]->weights.mtp.present;
  has_vision_ = false;
  if (eng_cfg_.enable_vision) {
    st = load_qwen4_vision_config(eng_cfg_.model_dir, vision_cfg_);
    if (!st.is_ok())
      return st;
    st = impl_->vision_encoder.init(impl_->archive, vision_cfg_,
                                    eng_cfg_.device_ids[0]);
    if (!st.is_ok())
      return st;
    has_vision_ = impl_->vision_encoder.is_initialized();
  }
  if (eng_cfg_.prefault_host_tables) {
    // Release GPU-resident weight shards from OS page cache while preserving
    // the Host PLE + embed_tokens shard so it stays permanently hot in RAM.
    impl_->archive.advise_dontneed_except({"ple_embedding", "embed_tokens"});
    impl_->host_tables.prefault_tables(8);
  }
  return reset_sequence();
}

Status Qwen4DualGpuEngine::reset_sequence() {
  main_kv_len_ = 0;
  mtp_kv_len_ = 0;
  next_text_pos_ = 0;
  mrope_pos_delta_ = 0;
  pending_tok_ = -1;
  ple_ctx_ = {model_cfg_.eos_token_id, model_cfg_.eos_token_id};

  return impl_->workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
    const int32_t hv_l = rt.gdn_cfg.num_v_heads;
    const int32_t dqkv_l =
        (2 * rt.gdn_cfg.num_k_heads + hv_l) * rt.gdn_cfg.head_dim;

    for (size_t i = 0; i < rt.gdn_states.size(); ++i) {
      EDGENG_CUDA_CHECK(cudaMemsetAsync(
          rt.gdn_states[i], 0,
          static_cast<size_t>(hv_l) * 128 * 128 * sizeof(float), rt.stream));
      EDGENG_CUDA_CHECK(cudaMemsetAsync(
          rt.gdn_convs[i], 0,
          static_cast<size_t>(dqkv_l) * 3 * sizeof(__nv_bfloat16), rt.stream));
    }
    EDGENG_CUDA_CHECK(cudaMemsetAsync(
        rt.ple_conv_state, 0,
        static_cast<size_t>(model_cfg_.hc_hidden_size()) *
            model_cfg_.ple_conv_state_len() * sizeof(__nv_bfloat16),
        rt.stream));
    // Zero compressed indexer keys so trailing incomplete block is clean.
    const size_t comp_bytes =
        static_cast<size_t>(rt.attn_ws.max_comp_blocks) * 128;
    const size_t comp_sc_bytes =
        static_cast<size_t>(rt.attn_ws.max_comp_blocks) * sizeof(float);
    for (auto &slot : rt.attn_kv) {
      EDGENG_CUDA_CHECK(
          cudaMemsetAsync(slot.k_comp_i8, 0, comp_bytes, rt.stream));
      EDGENG_CUDA_CHECK(
          cudaMemsetAsync(slot.k_comp_scale, 0, comp_sc_bytes, rt.stream));
    }
    if (rt.weights.mtp.present) {
      EDGENG_CUDA_CHECK(
          cudaMemsetAsync(rt.mtp_kv.k_comp_i8, 0, comp_bytes, rt.stream));
      EDGENG_CUDA_CHECK(
          cudaMemsetAsync(rt.mtp_kv.k_comp_scale, 0, comp_sc_bytes, rt.stream));
    }
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(rt.stream));
    return Status::ok();
  });
}

Status Qwen4DualGpuEngine::prefill(const int32_t *token_ids, int32_t num_tokens,
                                   float temperature, int32_t &first_token_out,
                                   Qwen4StepStats *stats_out) {
  return prefill_with_embeds(token_ids, nullptr, nullptr, num_tokens,
                             temperature, first_token_out, stats_out);
}

Status Qwen4DualGpuEngine::prefill_multimodal(
    const int32_t *token_ids, int32_t num_tokens,
    const std::vector<OwnedImageInput> &images, float temperature,
    int32_t &first_token_out, Qwen4StepStats *stats_out) {
  if (images.empty()) {
    return prefill(token_ids, num_tokens, temperature, first_token_out,
                   stats_out);
  }
  if (!has_vision_) {
    return Status::error(-1, "Multimodal input provided but vision encoder is "
                             "disabled or unavailable");
  }
  if (num_tokens <= 0) {
    return Status::error(-1, "prefill_multimodal requires num_tokens > 0");
  }

  const int32_t H = model_cfg_.hidden_size;
  const int32_t merge = vision_cfg_.spatial_merge_size;

  // 1. Lookup base text embeddings for the full prompt on host.
  std::vector<uint16_t> full_embeds(static_cast<size_t>(num_tokens) * H);
  impl_->host_tables.lookup_embed(token_ids, num_tokens, full_embeds.data());

  // Sort images by token_offset to construct 3D MRoPE cleanly in linear pass.
  std::vector<const OwnedImageInput *> sorted_imgs;
  sorted_imgs.reserve(images.size());
  for (const auto &img : images)
    sorted_imgs.push_back(&img);
  std::sort(sorted_imgs.begin(), sorted_imgs.end(),
            [](const OwnedImageInput *a, const OwnedImageInput *b) {
              return a->token_offset < b->token_offset;
            });

  // 2. Encode each image via 27L ViT and splice visual embeddings into
  //    `<|image_pad|>` slots.
  std::vector<uint16_t> vis_emb;
  for (const OwnedImageInput *img : sorted_imgs) {
    if (img->token_offset < 0 ||
        img->token_offset + img->num_tokens > num_tokens) {
      return Status::error(-1, "Image token_offset/num_tokens out of bounds");
    }
    const int32_t expected_patches =
        img->grid_thw[0] * img->grid_thw[1] * img->grid_thw[2];
    const size_t expected_elems =
        static_cast<size_t>(expected_patches) * vision_cfg_.patch_input_dim();
    if (img->pixels_bf16.size() != expected_elems) {
      return Status::error(-1,
                           "Image pixels_bf16 size does not match grid_thw");
    }
    auto st = impl_->vision_encoder.encode_image(
        img->pixels_bf16.data(), img->grid_thw, img->image_hash, vis_emb);
    if (!st.is_ok())
      return st;
    if (static_cast<int32_t>(vis_emb.size()) != img->num_tokens * H) {
      return Status::error(-1,
                           "Vision encoder output length != image num_tokens");
    }
    std::memcpy(full_embeds.data() + static_cast<size_t>(img->token_offset) * H,
                vis_emb.data(), vis_emb.size() * sizeof(uint16_t));
  }

  // 3. Build exact 3D MRoPE positions [3, num_tokens] matching
  //    Qwen4MoeModel::get_rope_index.
  std::vector<int32_t> pos_3xT(static_cast<size_t>(num_tokens) * 3, 0);
  int32_t cur_pos = next_text_pos_;
  int32_t cursor = 0;
  for (const OwnedImageInput *img : sorted_imgs) {
    if (img->token_offset < cursor) {
      return Status::error(-1, "Overlapping image spans in prompt");
    }
    // Text span preceding this image.
    for (int32_t i = cursor; i < img->token_offset; ++i) {
      pos_3xT[0 * num_tokens + i] = cur_pos;
      pos_3xT[1 * num_tokens + i] = cur_pos;
      pos_3xT[2 * num_tokens + i] = cur_pos;
      ++cur_pos;
    }
    // 3D spatial-temporal grid for this image.
    const int32_t llm_t = img->grid_thw[0];
    const int32_t llm_h = img->grid_thw[1] / merge;
    const int32_t llm_w = img->grid_thw[2] / merge;
    int32_t idx = img->token_offset;
    for (int32_t t = 0; t < llm_t; ++t) {
      for (int32_t h = 0; h < llm_h; ++h) {
        for (int32_t w = 0; w < llm_w; ++w) {
          pos_3xT[0 * num_tokens + idx] = cur_pos + t;
          pos_3xT[1 * num_tokens + idx] = cur_pos + h;
          pos_3xT[2 * num_tokens + idx] = cur_pos + w;
          ++idx;
        }
      }
    }
    cur_pos += std::max({llm_t, llm_h, llm_w});
    cursor = img->token_offset + img->num_tokens;
  }
  // Trailing text span after the last image.
  for (int32_t i = cursor; i < num_tokens; ++i) {
    pos_3xT[0 * num_tokens + i] = cur_pos;
    pos_3xT[1 * num_tokens + i] = cur_pos;
    pos_3xT[2 * num_tokens + i] = cur_pos;
    ++cur_pos;
  }

  return prefill_with_embeds(token_ids, full_embeds.data(), pos_3xT.data(),
                             num_tokens, temperature, first_token_out,
                             stats_out);
}

Status Qwen4DualGpuEngine::force_tokens(const std::vector<int32_t> &tokens,
                                        float temperature,
                                        int32_t &next_token_out) {
  if (tokens.empty()) {
    return Status::error(-1, "force_tokens requires non-empty tokens");
  }
  std::vector<int32_t> seq;
  seq.reserve(tokens.size() + 1);
  if (pending_tok_ >= 0) {
    seq.push_back(pending_tok_);
  }
  seq.insert(seq.end(), tokens.begin(), tokens.end());
  return prefill_with_embeds(seq.data(), nullptr, nullptr,
                             static_cast<int32_t>(seq.size()), temperature,
                             next_token_out, nullptr);
}

Status Qwen4DualGpuEngine::prefill_with_embeds(
    const int32_t *token_ids, const uint16_t *override_embeds_bf16,
    const int32_t *pos_ids_3xT, int32_t num_tokens, float temperature,
    int32_t &first_token_out, Qwen4StepStats *stats_out) {
  if (num_tokens <= 0) {
    return Status::error(-1, "prefill requires num_tokens > 0");
  }
  if (main_kv_len_ + num_tokens > eng_cfg_.max_seq_len) {
    return Status::error(-1, "Prompt exceeds configured max_seq_len");
  }

  const auto t0 = std::chrono::steady_clock::now();
  const int32_t H = model_cfg_.hidden_size;
  const int32_t chunk_cap = eng_cfg_.max_chunk_tokens;

  for (int32_t c0 = 0; c0 < num_tokens; c0 += chunk_cap) {
    const int32_t c_len = std::min(chunk_cap, num_tokens - c0);
    const bool is_last_chunk = (c0 + c_len == num_tokens);
    const int32_t kv_before = main_kv_len_;
    const int32_t pos_before = next_text_pos_;
    const bool mtp_synced =
        has_mtp_ && (kv_before == 0 || mtp_kv_len_ == kv_before - 1);
    const float u_rand = Impl::next_uniform(rng_state_);

    // 1. Prepare host embeddings, PLE N-gram embeddings, positions & slots
    // ONCE.
    auto &r0 = *impl_->ranks[0];
    if (override_embeds_bf16 != nullptr) {
      std::memcpy(r0.h_embed_pin,
                  override_embeds_bf16 + static_cast<size_t>(c0) * H,
                  static_cast<size_t>(c_len) * H * sizeof(uint16_t));
    } else {
      impl_->host_tables.lookup_embed(token_ids + c0, c_len, r0.h_embed_pin);
    }
    if (impl_->host_tables.has_ple()) {
      impl_->host_tables.lookup_ple_ngram(token_ids + c0, c_len, ple_ctx_,
                                          r0.h_ple_pin);
    }
    int32_t chunk_max_pos = pos_before - 1;
    for (int32_t i = 0; i < c_len; ++i) {
      r0.h_slot_pin[i] = kv_before + i;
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

    // 2. Execute Main 40L Prefill across both GPUs simultaneously!
    auto st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
      CudaDeviceGuard guard(dev_id);
      auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
      cudaStream_t stream = rt.stream;

      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin,
                          static_cast<size_t>(c_len) * H * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, stream));
      if (impl_->host_tables.has_ple()) {
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.ple_emb_dev, r0.h_ple_pin,
                            static_cast<size_t>(c_len) * H * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, stream));
      }
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin,
                          static_cast<size_t>(c_len) * 3 * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin,
                          static_cast<size_t>(c_len) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));

      auto r_st =
          impl_->run_main_40_layers(rt, c_len, kv_before, /*update_state=*/true,
                                    eng_cfg_, comm_.get(), model_cfg_);
      if (!r_st.is_ok())
        return r_st;

      // Populate MTP 1L KV cache for pairs whose next_token is already known!
      if (mtp_synced) {
        // A. Boundary pair from previous chunk / incremental continuation:
        //    (embed[c0], prev last_hc).
        if (kv_before > 0) {
          const int32_t b_slot = mtp_kv_len_;
          rt.h_mtp_slot_pin[0] = b_slot;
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
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_pos_ids, rt.h_mtp_pos_pin,
                                            3 * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_slot_mapping,
                                            rt.h_mtp_slot_pin, sizeof(int32_t),
                                            cudaMemcpyHostToDevice, stream));
          r_st = impl_->run_mtp_layer(rt, rt.embed_dev, rt.last_hc, b_slot, 1,
                                      false, 0.0f, -1, false, comm_.get(),
                                      model_cfg_);
          if (!r_st.is_ok())
            return r_st;
          if (c_len > 1) {
            EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
          }
        }
        // B. Intra-chunk pairs: (embed[1..c_len-1], x_hc[0..c_len-2]).
        if (c_len > 1) {
          const int32_t m_len = c_len - 1;
          const int32_t m_before = mtp_kv_len_ + ((kv_before > 0) ? 1 : 0);
          for (int32_t i = 0; i < m_len; ++i) {
            rt.h_mtp_slot_pin[i] = m_before + i;
            if (pos_ids_3xT != nullptr) {
              rt.h_mtp_pos_pin[0 * m_len + i] =
                  pos_ids_3xT[0 * num_tokens + c0 + i] +
                  eng_cfg_.mtp_pos_offset;
              rt.h_mtp_pos_pin[1 * m_len + i] =
                  pos_ids_3xT[1 * num_tokens + c0 + i] +
                  eng_cfg_.mtp_pos_offset;
              rt.h_mtp_pos_pin[2 * m_len + i] =
                  pos_ids_3xT[2 * num_tokens + c0 + i] +
                  eng_cfg_.mtp_pos_offset;
            } else {
              const int32_t p = pos_before + i + eng_cfg_.mtp_pos_offset;
              rt.h_mtp_pos_pin[0 * m_len + i] = p;
              rt.h_mtp_pos_pin[1 * m_len + i] = p;
              rt.h_mtp_pos_pin[2 * m_len + i] = p;
            }
          }
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_pos_ids, rt.h_mtp_pos_pin,
                              static_cast<size_t>(m_len) * 3 * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_slot_mapping, rt.h_mtp_slot_pin,
                              static_cast<size_t>(m_len) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
          r_st = impl_->run_mtp_layer(rt, rt.embed_dev + H, rt.x_hc, m_before,
                                      m_len, false, 0.0f, -1, false,
                                      comm_.get(), model_cfg_);
          if (!r_st.is_ok())
            return r_st;
        }
      }

      // Save chunk's final HC state `x_hc[c_len - 1]` into `rt.last_hc`.
      r_st = launch_qwen4_select_row(rt.x_hc, rt.last_hc, nullptr, c_len - 1,
                                     model_cfg_.hc_hidden_size(), stream);
      if (!r_st.is_ok())
        return r_st;

      // On the last chunk, compute final logits for ONLY the last token (M=1)!
      if (is_last_chunk) {
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin,
                                          sizeof(float), cudaMemcpyHostToDevice,
                                          stream));
        r_st = impl_->run_lm_head_and_sample(rt, rt.weights.final_mixer,
                                             rt.last_hc, 1, 0, temperature,
                                             false, model_cfg_, stream);
        if (!r_st.is_ok())
          return r_st;
        if (rank == 0) {
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.h_sample_out_pin, rt.d_accepted_tokens,
                              sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.h_sample_out_pin + 1,
                                            rt.d_stop_flag, sizeof(uint32_t),
                                            cudaMemcpyDeviceToHost, stream));
        }
      }
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
      return Status::ok();
    });
    if (!st.is_ok())
      return st;

    Qwen4HostTables::advance_ctx(ple_ctx_, token_ids + c0, c_len);
    main_kv_len_ += c_len;
    next_text_pos_ = (pos_ids_3xT != nullptr)
                         ? std::max(next_text_pos_, chunk_max_pos + 1)
                         : (pos_before + c_len);
    mrope_pos_delta_ = next_text_pos_ - main_kv_len_;
    if (mtp_synced) {
      mtp_kv_len_ += ((kv_before > 0) ? 1 : 0) + (c_len - 1);
    }
  }

  first_token_out = impl_->ranks[0]->h_sample_out_pin[0];
  pending_tok_ = first_token_out;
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
  return Status::ok();
}

Status Qwen4DualGpuEngine::decode_step(float temperature,
                                       int32_t &next_token_out,
                                       Qwen4StepStats *stats_out) {
  if (pending_tok_ < 0) {
    return Status::error(-1, "decode_step called before prefill");
  }
  if (main_kv_len_ + 1 > eng_cfg_.max_seq_len) {
    return Status::error(-1, "Sequence reached max_seq_len");
  }

  const auto t0 = std::chrono::steady_clock::now();
  const int32_t H = model_cfg_.hidden_size;
  const int32_t tok = pending_tok_;
  const int32_t kv_before = main_kv_len_;
  const float u_rand = Impl::next_uniform(rng_state_);

  auto &r0 = *impl_->ranks[0];
  const auto t_ple0 = std::chrono::steady_clock::now();
  impl_->host_tables.lookup_embed(&tok, 1, r0.h_embed_pin);
  if (impl_->host_tables.has_ple()) {
    impl_->host_tables.lookup_ple_ngram(&tok, 1, ple_ctx_, r0.h_ple_pin);
  }
  const auto t_ple1 = std::chrono::steady_clock::now();
  r0.h_slot_pin[0] = kv_before;
  r0.h_pos_pin[0] = next_text_pos_;
  r0.h_pos_pin[1] = next_text_pos_;
  r0.h_pos_pin[2] = next_text_pos_;
  r0.h_rand_u_pin[0] = u_rand;

  auto st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
    cudaStream_t stream = rt.stream;

    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin,
                                      static_cast<size_t>(H) * sizeof(uint16_t),
                                      cudaMemcpyHostToDevice, stream));
    if (impl_->host_tables.has_ple()) {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.ple_emb_dev, r0.h_ple_pin,
                          static_cast<size_t>(H) * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, stream));
    }
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin,
                                      3 * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin,
                                      sizeof(int32_t), cudaMemcpyHostToDevice,
                                      stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin,
                                      sizeof(float), cudaMemcpyHostToDevice,
                                      stream));

    auto r_st =
        impl_->run_main_40_layers(rt, 1, kv_before, /*update_state=*/true,
                                  eng_cfg_, comm_.get(), model_cfg_);
    if (!r_st.is_ok())
      return r_st;

    auto run_decode_tail = [&](cudaStream_t s) -> Status {
      auto ds = launch_qwen4_select_row(rt.x_hc, rt.last_hc, nullptr, 0,
                                        model_cfg_.hc_hidden_size(), s);
      if (!ds.is_ok())
        return ds;
      return impl_->run_lm_head_and_sample(rt, rt.weights.final_mixer,
                                           rt.last_hc, 1, 0, temperature, false,
                                           model_cfg_, s);
    };
    if (eng_cfg_.use_cuda_graph && temperature <= 0.0f) {
      GraphKey gk;
      gk.kind = StepKind::DecodeVerify;
      gk.batch_size = -2;
      gk.num_tokens = 1;
      gk.variant_id = 200;
      r_st = rt.graph_pool.launch_or_capture(gk, stream, run_decode_tail);
    } else {
      r_st = run_decode_tail(stream);
    }
    if (!r_st.is_ok())
      return r_st;

    if (rank == 0) {
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.h_sample_out_pin,
                                        rt.d_accepted_tokens, sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.h_sample_out_pin + 1, rt.d_stop_flag,
                                        sizeof(uint32_t),
                                        cudaMemcpyDeviceToHost, stream));
    }
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
    return Status::ok();
  });
  if (!st.is_ok())
    return st;

  Qwen4HostTables::advance_ctx(ple_ctx_, &tok, 1);
  main_kv_len_ += 1;
  next_text_pos_ += 1;
  if (has_mtp_)
    mtp_kv_len_ += 1;
  next_token_out = impl_->ranks[0]->h_sample_out_pin[0];
  pending_tok_ = next_token_out;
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
                                    Qwen4StepStats *stats_out) {
  if (!has_mtp_ || num_draft_k <= 0) {
    int32_t tok = -1;
    auto st = decode_step(temperature, tok, stats_out);
    if (st.is_ok())
      accepted_out.push_back(tok);
    return st;
  }
  if (pending_tok_ < 0) {
    return Status::error(-1, "mtp_step called before prefill");
  }
  const int32_t K = std::min(num_draft_k, eng_cfg_.max_mtp_k);
  const int32_t W = K + 1;
  if (main_kv_len_ + W > eng_cfg_.max_seq_len) {
    return Status::error(-1, "Sequence approaching max_seq_len");
  }

  const auto t0 = std::chrono::steady_clock::now();
  const int32_t H = model_cfg_.hidden_size;
  auto &r0 = *impl_->ranks[0];

  // ==========================================================================
  // Phase 1: 1-Layer MTP Autoregressive Draft Rollout (K steps -> K drafts)
  // ==========================================================================
  std::array<int32_t, kMaxExchangeTokens> verify_tokens{};
  verify_tokens[0] = pending_tok_;

  for (int32_t s = 0; s < K; ++s) {
    const int32_t cur_tok = verify_tokens[static_cast<size_t>(s)];
    const int32_t m_kv_before = mtp_kv_len_ + s;
    const int32_t m_pos =
        m_kv_before + mrope_pos_delta_ + eng_cfg_.mtp_pos_offset;
    const float u_d = Impl::next_uniform(rng_state_);

    impl_->host_tables.lookup_embed(&cur_tok, 1, r0.h_embed_pin);
    r0.h_slot_pin[0] = m_kv_before;
    r0.h_pos_pin[0] = m_pos;
    r0.h_pos_pin[1] = m_pos;
    r0.h_pos_pin[2] = m_pos;
    r0.h_rand_u_pin[0] = u_d;

    auto st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
      CudaDeviceGuard guard(dev_id);
      auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
      cudaStream_t stream = rt.stream;

      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin,
                          static_cast<size_t>(H) * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin,
                                        3 * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin,
                                        sizeof(int32_t), cudaMemcpyHostToDevice,
                                        stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin,
                                        sizeof(float), cudaMemcpyHostToDevice,
                                        stream));

      // Step 0 consumes Main's `last_hc`; steps 1..K-1 chain `mtp_hc`!
      const __nv_bfloat16 *hc_in = (s == 0) ? rt.last_hc : rt.mtp_hc;
      auto r_st = impl_->run_mtp_layer(
          rt, rt.embed_dev, hc_in, m_kv_before, 1, /*do_sample=*/true,
          temperature, s, eng_cfg_.use_cuda_graph, comm_.get(), model_cfg_);
      if (!r_st.is_ok())
        return r_st;

      if (rank == 0) {
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.h_sample_out_pin,
                                          rt.d_accepted_tokens, sizeof(int32_t),
                                          cudaMemcpyDeviceToHost, stream));
      }
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
      return Status::ok();
    });
    if (!st.is_ok())
      return st;

    verify_tokens[static_cast<size_t>(s + 1)] = r0.h_sample_out_pin[0];
  }
  const auto t_after_draft = std::chrono::steady_clock::now();

  // ==========================================================================
  // Phase 2: Main 40-Layer Batched Read-Only Verify (W = K + 1 tokens) +
  //          Device-Side TP2 Rejection Sampling + Fast Commit!
  // ==========================================================================
  impl_->host_tables.lookup_embed(verify_tokens.data(), W, r0.h_embed_pin);
  if (impl_->host_tables.has_ple()) {
    impl_->host_tables.lookup_ple_ngram(verify_tokens.data(), W, ple_ctx_,
                                        r0.h_ple_pin);
  }
  const auto t_after_ple = std::chrono::steady_clock::now();
  const int32_t kv_before = main_kv_len_;
  for (int32_t i = 0; i < W; ++i) {
    r0.h_slot_pin[i] = kv_before + i;
    r0.h_pos_pin[0 * W + i] = next_text_pos_ + i;
    r0.h_pos_pin[1 * W + i] = next_text_pos_ + i;
    r0.h_pos_pin[2 * W + i] = next_text_pos_ + i;
    r0.h_rand_u_pin[i] = Impl::next_uniform(rng_state_);
  }
  for (int32_t j = 0; j < K; ++j) {
    r0.h_draft_tok_pin[j] = verify_tokens[static_cast<size_t>(j + 1)];
  }

  auto st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
    cudaStream_t stream = rt.stream;

    EDGENG_CUDA_CHECK(
        cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin,
                        static_cast<size_t>(W) * H * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, stream));
    if (impl_->host_tables.has_ple()) {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.ple_emb_dev, r0.h_ple_pin,
                          static_cast<size_t>(W) * H * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, stream));
    }
    EDGENG_CUDA_CHECK(
        cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin,
                        static_cast<size_t>(W) * 3 * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin,
                                      static_cast<size_t>(W) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_draft_tokens, r0.h_draft_tok_pin,
                                      static_cast<size_t>(K) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin,
                                      static_cast<size_t>(W) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));

    // Read-Only Verify across all 40 layers!
    auto r_st =
        impl_->run_main_40_layers(rt, W, kv_before, /*update_state=*/false,
                                  eng_cfg_, comm_.get(), model_cfg_);
    if (!r_st.is_ok())
      return r_st;

    // Final Verify Tail + Rejection Sampling + 30L GDN/PLE Fast Commit!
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
      return impl_->run_fast_commit_on_rank(rt, W, model_cfg_, s);
    };
    if (eng_cfg_.use_cuda_graph && temperature <= 0.0f) {
      GraphKey gk;
      gk.kind = StepKind::DecodeVerify;
      gk.batch_size = -1;
      gk.num_tokens = W;
      gk.variant_id = 100;
      r_st = rt.graph_pool.launch_or_capture(gk, stream, run_verify_tail);
    } else {
      r_st = run_verify_tail(stream);
    }
    if (!r_st.is_ok())
      return r_st;

    if (rank == 0) {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.h_sample_out_pin, rt.d_accepted_tokens,
                          static_cast<size_t>(W) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.h_sample_out_pin + W,
                                        rt.d_num_accept, sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.h_sample_out_pin + W + 1,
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

  // Commit Host PLE context & sequence counters.
  Qwen4HostTables::advance_ctx(ple_ctx_, verify_tokens.data(), n_accept);
  main_kv_len_ += n_accept;
  next_text_pos_ += n_accept;
  pending_tok_ = r0.h_sample_out_pin[n_accept - 1];

  // ==========================================================================
  // Phase 3: Exact 1-Layer MTP KV Catch-Up (`n_accept - 1` tokens)
  //   Slot `mtp_kv_len_` already has exact Main `last_hc` from Draft step 0.
  //   Overwrite slots `mtp_kv_len_ + 1 .. mtp_kv_len_ + n_accept - 1` using
  //   Main 40L's exact `hc_verify[0 .. n_accept - 2]` and
  //   `embed[1..n_accept-1]`.
  // ==========================================================================
  if (n_accept > 1) {
    const int32_t catch_n = n_accept - 1;
    const int32_t m_before = mtp_kv_len_ + 1;
    for (int32_t i = 0; i < catch_n; ++i) {
      r0.h_slot_pin[i] = m_before + i;
      const int32_t p =
          m_before + i + mrope_pos_delta_ + eng_cfg_.mtp_pos_offset;
      r0.h_pos_pin[0 * catch_n + i] = p;
      r0.h_pos_pin[1 * catch_n + i] = p;
      r0.h_pos_pin[2 * catch_n + i] = p;
    }
    st = impl_->workers.run_all([&](int rank, int dev_id) -> Status {
      CudaDeviceGuard guard(dev_id);
      auto &rt = *impl_->ranks[static_cast<size_t>(rank)];
      cudaStream_t stream = rt.stream;

      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin,
                          static_cast<size_t>(catch_n) * 3 * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin,
                          static_cast<size_t>(catch_n) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));

      auto r_st = impl_->run_mtp_layer(
          rt, rt.embed_dev + H, rt.hc_verify, m_before, catch_n,
          /*do_sample=*/false, 0.0f, -1, false, comm_.get(), model_cfg_);
      if (!r_st.is_ok())
        return r_st;
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
      return Status::ok();
    });
    if (!st.is_ok())
      return st;
  }
  mtp_kv_len_ += n_accept;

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

size_t Qwen4DualGpuEngine::weight_bytes_used(int rank) const {
  if (!impl_ || rank < 0 || rank >= static_cast<int>(impl_->ranks.size()))
    return 0;
  return impl_->ranks[static_cast<size_t>(rank)]->weight_arena.used_bytes();
}

size_t Qwen4DualGpuEngine::scratch_bytes_used(int rank) const {
  if (!impl_ || rank < 0 || rank >= static_cast<int>(impl_->ranks.size()))
    return 0;
  return impl_->ranks[static_cast<size_t>(rank)]->scratch_arena.used_bytes();
}

size_t Qwen4DualGpuEngine::vision_weight_bytes_used() const {
  return impl_ ? impl_->vision_encoder.weight_bytes_used() : 0;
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
    qcfg.max_mtp_k = cfg.max_mtp_k;
    qcfg.use_cuda_graph = cfg.use_cuda_graph;
    qcfg.enable_mtp = cfg.enable_mtp;
    qcfg.enable_vision = cfg.enable_vision;
    qcfg.prefault_host_tables = cfg.prefault_host_tables;
    qcfg.force_fp32_gdn_verify = cfg.force_fp32_gdn_verify;
    default_mtp_k_ = cfg.enable_mtp ? cfg.max_mtp_k : 0;
    return engine_.init(qcfg);
  }

  Status reset_sequence() override { return engine_.reset_sequence(); }

  Status prefill(const std::vector<int32_t> &prompt_ids,
                 const std::vector<OwnedImageInput> &images, float temperature,
                 uint64_t seed, BackendStepOutput &out) override {
    if (seed != 0)
      engine_.set_rng_seed(seed);
    int32_t first_tok = -1;
    Qwen4StepStats stats;
    auto st = engine_.prefill_multimodal(
        prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), images,
        temperature, first_tok, &stats);
    if (!st.is_ok())
      return st;
    out.token_ids = {first_tok};
    out.draft_proposed = 0;
    out.draft_accepted = 0;
    out.hit_eos = stats.hit_eos;
    out.elapsed_ms = stats.elapsed_ms;
    return Status::ok();
  }

  Status step(int32_t mtp_k, float temperature,
              BackendStepOutput &out) override {
    out.token_ids.clear();
    Qwen4StepStats stats;
    Status st;
    if (engine_.has_mtp() && mtp_k > 0) {
      st = engine_.mtp_step(mtp_k, temperature, out.token_ids, &stats);
    } else {
      int32_t tok = -1;
      st = engine_.decode_step(temperature, tok, &stats);
      if (st.is_ok())
        out.token_ids.push_back(tok);
    }
    if (!st.is_ok())
      return st;
    out.draft_proposed = stats.draft_tokens_proposed;
    out.draft_accepted = stats.draft_tokens_accepted;
    out.hit_eos = stats.hit_eos;
    out.elapsed_ms = stats.elapsed_ms;
    return Status::ok();
  }

  Status force_tokens(const std::vector<int32_t> &tokens, float temperature,
                      BackendStepOutput &out) override {
    int32_t next_tok = -1;
    auto st = engine_.force_tokens(tokens, temperature, next_tok);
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
  bool has_mtp() const override { return engine_.has_mtp(); }
  bool has_vision() const override { return engine_.has_vision(); }
  size_t weight_bytes(int rank) const override {
    size_t b = engine_.weight_bytes_used(rank);
    if (rank == 0)
      b += engine_.vision_weight_bytes_used();
    return b;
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
