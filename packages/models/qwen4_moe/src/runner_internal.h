#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "edgeng/comm/pcie_dual.h"
#include "edgeng/common/cuda_utils.h"
#include "edgeng/common/host_utils.h"
#include "edgeng/models/qwen4_moe/runner.h"

namespace edgeng::models::qwen4_moe {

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
  kernels::sm86::LocalTopKPacket pkts[2][kMaxExchangeTokens];
  PktSignal flags[2];
};

struct DualRankPacketExchange final : public IDFlash2PacketExchanger {
  mutable UvaBuffer<PacketExchangeSlot> slots;
  mutable std::array<DeviceBuffer<uint32_t>, 2> d_seq;
  std::array<int, 2> dev_ids = {-1, -1};
  int world_size = 1;

  void release();
  Status init(const std::vector<int> &devices);
  Status exchange_local_only(const kernels::sm86::LocalTopKPacket *local_pkts,
                             kernels::sm86::LocalTopKPacket *out_pkt0,
                             kernels::sm86::LocalTopKPacket *out_pkt1,
                             int32_t num_tokens, cudaStream_t stream) const;
  Status exchange(const kernels::sm86::LocalTopKPacket *local_pkts,
                  kernels::sm86::LocalTopKPacket *out_pkt0,
                  kernels::sm86::LocalTopKPacket *out_pkt1, int32_t num_tokens,
                  int32_t rank, cudaStream_t stream) const override;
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
  kernels::sm86::PagedInt8KvCache kv;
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
  uint32_t *d_page_hit_counts = nullptr;          // Rank 0 [max_logical_pages]
  bool has_host_pages = false;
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
  int32_t *page_table = nullptr;       // alias to active slot's d_page_table
  uint32_t *page_hit_counts = nullptr; // alias to active slot's hit counts
  bool active_has_host_pages = false;
  bool enable_sparse_suffix_prefill = true;
  bool enable_sparse_hot_promotion = true;

  // Per-layer Host UVA KV slab base pointers & page stride (bound once after
  // PrefixCache init; attached to PagedInt8KvCache view iff slot has cold
  // pages).
  std::array<const uint8_t *, 12> host_kv_uva_ptrs = {};
  size_t host_kv_page_stride = 0;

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
    page_hit_counts = sl.d_page_hit_counts;
    active_has_host_pages = sl.has_host_pages;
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
  __nv_bfloat16 *lm_logits = nullptr;                   // [max_W, vocab_local]
  kernels::sm86::LocalTopKWorkspace *topk_ws = nullptr; // [max_W]
  kernels::sm86::LocalTopKPacket *local_pkts = nullptr; // [max_W]
  kernels::sm86::LocalTopKPacket *pkt_rank0 = nullptr;  // [max_W]
  kernels::sm86::LocalTopKPacket *pkt_rank1 = nullptr;  // [max_W]
  int32_t *d_draft_tokens = nullptr;                    // [max_W]
  float *d_draft_probs = nullptr;                       // [max_W]
  float *d_rand_u = nullptr;                            // [max_W]
  float *d_rand_u_res = nullptr;                        // [max_W]
  float *d_temperatures = nullptr;                      // [kMaxBatchSlots]
  float *d_top_p = nullptr;                             // [kMaxBatchSlots]
  int32_t *d_top_k = nullptr;                           // [kMaxBatchSlots]
  int32_t *d_accepted_tokens = nullptr;                 // [max_W]
  int32_t *d_num_accept = nullptr;                      // [1]
  uint32_t *d_stop_flag = nullptr;                      // [1]
  int32_t *d_total_local_assign = nullptr;              // [1]

  // Kernel workspaces.
  kernels::sm86::Int8LinearWorkspace lin_ws;
  Qwen4GatedResidualWorkspace hc_ws;
  Qwen4PleWorkspace ple_ws;
  Qwen4SharedMlpWorkspace shared_ws;
  Qwen4MtpFuseWorkspace mtp_fuse_ws;
  Qwen4MtpMoeWorkspace mtp_moe_ws;
  kernels::sm86::GdnWorkspace gdn_ws;
  kernels::sm86::SparseAttnWorkspace attn_ws;
  kernels::sm86::RouterPermuteWorkspace router_ws;
  kernels::sm86::MoeWorkspace moe_ws;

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
  PinnedHostBuffer<uint32_t> h_page_hits_pin; // Rank 0 [max_logical_pages]
  int32_t max_logical_pages = 0;

  // Per-rank hardware events for async layer-wise Tier-2 Host restore.
  LayerRestoreEvents async_restore_evts;

  // Device-accessible UVA pointer to pinned Host embed_tokens [vocab, 2048].
  const uint16_t *d_embed_uva = nullptr;

  // Cached static kernel configs.
  kernels::sm86::GdnConfig gdn_cfg;
  kernels::sm86::SparseAttnConfig attn_cfg;

  CudaStream stream;
  CudaStream prefill_prefetch_stream;
  std::array<CudaEvent, 2> prefill_gather_evts;
  std::array<CudaEvent, 2> prefill_mma_evts;
  // Optional external DFlash2 parallel draft runtime.
  DFlash2RankRuntime dflash2;
  CudaGraphPool graph_pool;
};

// ============================================================================
// Engine Implementation Details (shared across rank_runtime, forward_layers,
// prefill, and decode_step translation units)
// ============================================================================
struct Qwen4DualGpuEngine::Impl {
  SafetensorsArchive archive;
  SafetensorsArchive dflash_archive;
  UvaBuffer<uint16_t> embed_uva; // Pinned UVA embed_tokens (~970 MiB)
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

  // Coarse context-length bucket for device-length Whole-Step CUDA Graphs.
  struct DevKvBucket {
    bool active = false;
    bool is_sparse[kMaxBatchSlots] = {};
    int32_t dense_kv_bucket = 0;
    int32_t sparse_comp_bucket = 0;
    int32_t bucket_key = 0;
  };

  // --- Rank runtime initialization (defined in rank_runtime.cu) ---
  Status init_rank_fixed_scratch(RankRuntime &rt, const Qwen4Config &cfg,
                                 const Qwen4EngineConfig &ecfg);
  Status init_rank_kv_pool(RankRuntime &rt, const Qwen4Config &cfg,
                           const Qwen4EngineConfig &ecfg,
                           int32_t total_phys_pages, int32_t total_comp_pages,
                           int32_t max_logical_pages, bool has_mtp);
  static DevKvBucket make_dev_kv_bucket(const int32_t *kv_lens_before,
                                        int32_t B, int32_t W,
                                        int32_t indexer_budget,
                                        int32_t max_comp_blocks);

  // --- Shared sublayer helpers (defined in forward_layers.cu) ---
  Status maybe_capture_dflash2_tap(RankRuntime &rt, int32_t layer_idx,
                                   int32_t T, const Qwen4Config &cfg,
                                   cudaStream_t stream);
  Status run_sublayer_out_proj(RankRuntime &rt,
                               const kernels::sm86::Sm86Int8LinearWeights &w,
                               int32_t T, int32_t hidden_size,
                               TransitionOp out_op, const CommGroup *comm_grp,
                               int32_t tp_rank, cudaStream_t stream);
  Status run_layer_attn_gated_residual(RankRuntime &rt,
                                       const Qwen4GatedResidualWeights &hc,
                                       bool pending_mlp_inject, int32_t T,
                                       const Qwen4Config &cfg,
                                       cudaStream_t stream);
  Status run_layer_mlp_gated_residual(RankRuntime &rt, __nv_bfloat16 *x_hc,
                                      const Qwen4GatedResidualWeights &hc,
                                      int32_t T, const Qwen4Config &cfg,
                                      cudaStream_t stream);
  Status run_layer_moe_half(RankRuntime &rt, const Qwen4DecoderLayerWeights &lw,
                            int32_t layer_idx, int32_t n_layers, int32_t T,
                            const Qwen4Config &cfg, cudaStream_t stream);
  Status run_mtp_pre_attn(RankRuntime &rt, const __nv_bfloat16 *embed_in,
                          const __nv_bfloat16 *hc_in, int32_t T,
                          bool write_alpha_inj, const Qwen4Config &cfg,
                          cudaStream_t stream);
  Status run_mtp_mlp_and_moe(RankRuntime &rt, int32_t T, const Qwen4Config &cfg,
                             cudaStream_t stream);
  Status run_mtp_batch_sample(RankRuntime &rt, const int32_t *slot_ids,
                              int32_t B, const float *temps, int32_t draft_step,
                              int32_t K_total, int32_t rand_u_step_stride,
                              const Qwen4Config &cfg, cudaStream_t stream);

  // --- Single-slot forward passes (defined in forward_layers.cu) ---
  Status run_full_attn_sublayer(RankRuntime &rt,
                                const Qwen4FullAttnLayerWeights &aw,
                                FullAttnCacheSlot &cache,
                                int32_t attn_layer_idx, int32_t kv_len_before,
                                int32_t T, const Qwen4Config &cfg,
                                cudaStream_t stream,
                                const DevKvBucket *dev_bkt = nullptr);
  Status run_gdn_sublayer(RankRuntime &rt, const Qwen4GdnLayerWeights &gw,
                          int32_t gdn_idx, int32_t T, bool update_state,
                          bool force_fp32_verify, const Qwen4Config &cfg,
                          cudaStream_t stream);
  Status run_nvfp4_moe_and_shared(RankRuntime &rt,
                                  const Qwen4DecoderLayerWeights &lw, int32_t T,
                                  const Qwen4Config &cfg, cudaStream_t stream);
  Status run_main_layer_range(RankRuntime &rt, int32_t l_begin, int32_t l_end,
                              int32_t T, int32_t kv_len_before,
                              bool update_state, bool force_fp32_verify,
                              bool &pending_mlp_inject, const Qwen4Config &cfg,
                              cudaStream_t stream,
                              const DevKvBucket *dev_bkt = nullptr,
                              const LayerRestoreEvents *layer_wait = nullptr);
  Status run_main_40_layers(RankRuntime &rt, int32_t T, int32_t kv_len_before,
                            bool update_state, const Qwen4EngineConfig &ecfg,
                            const Qwen4Config &cfg,
                            const LayerRestoreEvents *layer_wait = nullptr);
  Status run_lm_head_and_sample(RankRuntime &rt,
                                const Qwen4GatedResidualWeights &mixer,
                                __nv_bfloat16 *hc_src, int32_t M_logits,
                                int32_t num_draft_k, float temperature,
                                bool use_draft_i4, const Qwen4Config &cfg,
                                cudaStream_t stream, int32_t rand_u_offset = 0);
  Status run_mtp_kv_only(RankRuntime &rt, const __nv_bfloat16 *embed_in,
                         const __nv_bfloat16 *hc_in, int32_t mtp_kv_before,
                         int32_t T, const Qwen4Config &cfg, cudaStream_t stream,
                         const int32_t *d_kv_ptr = nullptr,
                         const int32_t *d_valid_accept = nullptr,
                         int32_t pos_stride = 0, int32_t pos_offset = 0);
  Status run_mtp_draft_step_on_stream(RankRuntime &rt,
                                      const __nv_bfloat16 *embed_in,
                                      const __nv_bfloat16 *hc_in,
                                      int32_t mtp_kv_before, float temperature,
                                      int32_t draft_prob_slot,
                                      const Qwen4Config &cfg, cudaStream_t s,
                                      const DevKvBucket *dev_bkt);
  Status run_mtp_layer(RankRuntime &rt, const __nv_bfloat16 *embed_in,
                       const __nv_bfloat16 *hc_in, int32_t mtp_kv_before,
                       int32_t T, bool do_sample, float temperature,
                       int32_t draft_prob_slot, bool use_graph,
                       const Qwen4Config &cfg,
                       const DevKvBucket *dev_bkt = nullptr);
  Status run_fast_commit_on_rank(RankRuntime &rt, int32_t verify_W,
                                 const Qwen4Config &cfg, cudaStream_t stream);

  // --- Multi-slot batched forward passes (defined in forward_layers.cu) ---
  Status run_full_attn_sublayer_batch(
      RankRuntime &rt, const Qwen4FullAttnLayerWeights &aw,
      const int32_t *slot_ids, const int32_t *kv_lens_before,
      const int32_t *tok_counts, int32_t B, int32_t T, bool is_mtp_layer,
      int32_t attn_idx, const Qwen4Config &cfg, cudaStream_t stream,
      const DevKvBucket *dev_bkt = nullptr);
  Status run_gdn_sublayer_batch(RankRuntime &rt, const Qwen4GdnLayerWeights &gw,
                                int32_t gdn_idx, const int32_t *slot_ids,
                                int32_t B, int32_t W, bool update_state,
                                bool force_fp32_verify, const Qwen4Config &cfg,
                                cudaStream_t stream);
  Status run_main_layer_range_batch(
      RankRuntime &rt, int32_t l_begin, int32_t l_end, const int32_t *slot_ids,
      const int32_t *kv_lens_before, const int32_t *tok_counts, int32_t B,
      int32_t W, bool update_state, bool force_fp32_verify,
      bool &pending_mlp_inject, const Qwen4Config &cfg, cudaStream_t stream,
      const DevKvBucket *dev_bkt = nullptr);
  Status run_main_40_layers_batch(RankRuntime &rt, const int32_t *slot_ids,
                                  const int32_t *kv_lens_before, int32_t B,
                                  int32_t W, bool update_state,
                                  const Qwen4EngineConfig &ecfg,
                                  const Qwen4Config &cfg);
  Status run_mtp_layer_batch(RankRuntime &rt, const __nv_bfloat16 *embed_in,
                             const __nv_bfloat16 *hc_in,
                             const int32_t *slot_ids,
                             const int32_t *mtp_kv_before,
                             const int32_t *tok_counts, int32_t B, int32_t T,
                             bool do_sample, const float *temps,
                             int32_t draft_step, int32_t K_total,
                             bool use_graph, const Qwen4Config &cfg,
                             const DevKvBucket *dev_bkt = nullptr);
  Status run_mtp_kv_only_batch(RankRuntime &rt, const __nv_bfloat16 *embed_in,
                               const __nv_bfloat16 *hc_in,
                               const int32_t *slot_ids,
                               const int32_t *kv_lens_before, int32_t B,
                               int32_t K, int32_t W, const Qwen4Config &cfg,
                               cudaStream_t stream,
                               const int32_t *d_kv_lens = nullptr,
                               const int32_t *d_valid_accept = nullptr,
                               int32_t pos_offset = 0);
  Status run_mtp_draft_step_batch_on_stream(
      RankRuntime &rt, const __nv_bfloat16 *embed_in, const int32_t *slot_ids,
      const int32_t *mtp_kv_before, const int32_t *tok_counts, int32_t B,
      const float *temps, int32_t draft_step, int32_t K_total,
      const Qwen4Config &cfg, cudaStream_t s, const DevKvBucket *dev_bkt);
  Status run_fast_commit_batch(RankRuntime &rt, const int32_t *slot_ids,
                               int32_t B, int32_t verify_W,
                               const Qwen4Config &cfg, cudaStream_t stream);
};

} // namespace edgeng::models::qwen4_moe
