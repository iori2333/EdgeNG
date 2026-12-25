#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "edgeng/comm/pcie_dual.h"
#include "edgeng/common/cuda_utils.h"
#include "edgeng/common/host_utils.h"
#include "edgeng/io/safetensors.h"
#include "edgeng/kernels/gdn.h"
#include "edgeng/kernels/moe.h"
#include "edgeng/kernels/sampling.h"
#include "edgeng/memory/arena.h"
#include "edgeng/models/qwen4_moe/arch_ops.h"
#include "edgeng/models/qwen4_moe/dflash2.h"
#include "edgeng/models/qwen4_moe/ple_host_table.h"
#include "edgeng/models/qwen4_moe/qwen4_ops.h"
#include "edgeng/models/qwen4_moe/runner.h"
#include "edgeng/models/qwen4_moe/weights.h"
#include "edgeng/runtime/graph_pool.h"
#include "edgeng/runtime/worker_group.h"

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

template <typename Qwen4T> struct FullAttnCacheSlot {
  using PagedKvCache = typename Qwen4T::PagedKvCache;
  using IdxElem = typename Qwen4T::IdxElem;
  using IdxScale = typename Qwen4T::IdxScale;

  PagedKvCache kv{};
  IdxElem *k_comp = nullptr;        // [max_comp_blocks, 128]
  IdxScale *k_comp_scale = nullptr; // [max_comp_blocks]
  float *k_raw_ring = nullptr;      // [kRawIndexerRing, 128]
  int32_t *k_pos_ring = nullptr;    // [kRawIndexerRing, 3]
};

template <typename Qwen4T> struct RankSeqSlot {
  std::vector<float *> gdn_states;                // 30 x [H_v_l, 128, 128]
  std::vector<__nv_bfloat16 *> gdn_convs;         // 30 x [D_qkv_l, 3]
  __nv_bfloat16 *ple_conv_state = nullptr;        // [8192, 9]
  __nv_bfloat16 *last_hc = nullptr;               // [1, 8192]
  __nv_bfloat16 *mtp_hc_save = nullptr;           // [1, 8192]
  std::vector<FullAttnCacheSlot<Qwen4T>> attn_kv; // shared KV + rings
  FullAttnCacheSlot<Qwen4T> mtp_kv;               // shared KV + ring
  std::vector<GdnVerifyCommitBuf> gdn_verify_buf; // 30 layers x max_W
  kernels::GdnLayerCommitPointers *d_gdn_commit_ptrs = nullptr; // [30]
  int32_t *d_page_table = nullptr;       // [max_logical_pages]
  uint32_t *d_page_hit_counts = nullptr; // Rank 0 [max_logical_p]
  bool has_host_pages = false;
};

// Packed POD structs for single-DMA H2D/D2H step control transfers.
struct alignas(16) Qwen4StepInputPack {
  float rand_u[kMaxExchangeTokens];
  float rand_u_res[kMaxExchangeTokens];
  float temperatures[kMaxBatchSlots];
  float top_p[kMaxBatchSlots];
  int32_t top_k[kMaxBatchSlots];
  int32_t kv_lens[kMaxBatchSlots];
  int32_t slot_mapping[kMaxExchangeTokens];
  int32_t pos_ids[kMaxExchangeTokens * 3];
};

struct alignas(16) Qwen4StepOutputPack {
  int32_t accepted_tokens[kMaxExchangeTokens];
  int32_t num_accept[kMaxBatchSlots];
  uint32_t stop_flag[kMaxBatchSlots];
};

template <typename KernelsT, typename Qwen4T> struct RankRuntime {
  using QuantAct = typename KernelsT::QuantAct;
  using MoeWs = typename KernelsT::MoeWs;
  using KvElem = typename Qwen4T::KvElem;
  using KvScale = typename Qwen4T::KvScale;
  using IdxElem = typename Qwen4T::IdxElem;
  using IdxScale = typename Qwen4T::IdxScale;
  using SparseAttnWs = typename Qwen4T::SparseAttnWs;

  int rank = 0;
  int device_id = 0;
  int32_t active_slot_id = 0;

  Qwen4RankShardDesc shard;
  const CommGroup *gdn_comm = nullptr;
  const CommGroup *attn_comm = nullptr;
  const CommGroup *moe_comm = nullptr;
  const CommGroup *lm_comm = nullptr;
  const CommGroup *dflash_comm = nullptr;

  // RAII declaration order guarantees reverse teardown:
  //   graph_pool -> dflash2 -> stream -> pinned host buffers -> device arenas.
  StaticArena weight_arena;
  StaticArena scratch_arena;
  StaticArena kv_arena;
  Qwen4RankWeights<KernelsT, Qwen4T> weights;

  std::vector<RankSeqSlot<Qwen4T>> slots;

  // Active slot alias views (bound via bind_slot(slot_id) for single-slot ops).
  std::vector<float *> gdn_states;
  std::vector<__nv_bfloat16 *> gdn_convs;
  __nv_bfloat16 *ple_conv_state = nullptr;
  std::vector<FullAttnCacheSlot<Qwen4T>> attn_kv;
  FullAttnCacheSlot<Qwen4T> mtp_kv;
  std::vector<GdnVerifyCommitBuf> gdn_verify_buf;
  kernels::GdnLayerCommitPointers *gdn_commit_ptrs = nullptr;
  int32_t *page_table = nullptr;
  uint32_t *page_hit_counts = nullptr;
  bool active_has_host_pages = false;
  bool enable_sparse_suffix_prefill = true;
  bool enable_sparse_hot_promotion = true;

  std::array<const uint8_t *, 12> host_kv_uva_ptrs = {};
  size_t host_kv_page_stride = 0;

  // Main activations & hidden states (static addresses for Graph safety).
  __nv_bfloat16 *embed_dev = nullptr;
  __nv_bfloat16 *ple_emb_dev = nullptr;
  __nv_bfloat16 *x_hc = nullptr;
  __nv_bfloat16 *hc_verify = nullptr;
  __nv_bfloat16 *last_hc = nullptr;
  __nv_bfloat16 *mtp_hc = nullptr;
  __nv_bfloat16 *batch_hc_in = nullptr;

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
    gdn_commit_ptrs = sl.d_gdn_commit_ptrs;
    page_table = sl.d_page_table;
    page_hit_counts = sl.d_page_hit_counts;
    active_has_host_pages = sl.has_host_pages;
  }

  __nv_bfloat16 *sub_in_bf16 = nullptr;
  QuantAct sub_in_quant{};
  __nv_bfloat16 *sub_out_local = nullptr;
  __nv_bfloat16 *sub_out_reduced = nullptr;
  __nv_bfloat16 *shared_out = nullptr;
  float *shared_gate_logit = nullptr;
  float *alpha_inj = nullptr;
  __nv_bfloat16 *proj_buf = nullptr;
  __nv_bfloat16 *attn_out_bf16 = nullptr;
  QuantAct attn_out_quant{};
  KvElem *q_quant = nullptr;
  KvScale *q_sc = nullptr;
  __nv_bfloat16 *idx_qk_scratch = nullptr;
  IdxElem *q_idx_quant = nullptr;
  IdxScale *q_idx_sc = nullptr;

  Qwen4StepInputPack *d_step_in = nullptr;
  Qwen4StepOutputPack *d_step_out = nullptr;
  int32_t *d_prefill_pos_ids = nullptr;
  int32_t *d_prefill_slot_mapping = nullptr;
  int32_t *d_pos_ids = nullptr;
  int32_t *d_slot_mapping = nullptr;
  int32_t *d_kv_lens = nullptr;

  // LMHead, TopK, and MTP sampling buffers.
  // `pkt_all` holds `[2 * kMaxExchangeTokens]` contiguous packets so
  // `ICommunicator::all_gather_small` writes directly into `pkt_rank0` and
  // `pkt_rank1` (`pkt_rank0 = pkt_all`, `pkt_rank1 = pkt_all + max_W`).
  __nv_bfloat16 *lm_logits = nullptr;
  kernels::LocalTopKWorkspace *topk_ws = nullptr;
  kernels::LocalTopKPacket *local_pkts = nullptr;
  kernels::LocalTopKPacket *pkt_all = nullptr;
  kernels::LocalTopKPacket *pkt_rank0 = nullptr;
  kernels::LocalTopKPacket *pkt_rank1 = nullptr;
  int32_t *d_draft_tokens = nullptr;
  float *d_draft_probs = nullptr;
  int32_t *d_draft_cand_ids = nullptr;
  float *d_draft_q_rows = nullptr;
  float *d_rand_u = nullptr;
  float *d_rand_u_res = nullptr;
  float *d_temperatures = nullptr;
  float *d_top_p = nullptr;
  int32_t *d_top_k = nullptr;
  int32_t *d_accepted_tokens = nullptr;
  int32_t *d_num_accept = nullptr;
  uint32_t *d_stop_flag = nullptr;
  int32_t *d_total_local_assign = nullptr;

  // Kernel workspaces.
  kernels::LinearWorkspace lin_ws;
  Qwen4GatedResidualWorkspace<KernelsT> hc_ws;
  Qwen4PleWorkspace<KernelsT> ple_ws;
  Qwen4SharedMlpWorkspace<KernelsT> shared_ws;
  Qwen4MtpFuseWorkspace<KernelsT> mtp_fuse_ws;
  Qwen4MtpMoeWorkspace<KernelsT> mtp_moe_ws;
  kernels::GdnWorkspace gdn_ws;
  SparseAttnWs attn_ws;
  kernels::RouterPermuteWorkspace router_ws;
  MoeWs moe_ws;

  // Pinned host staging buffers for low-latency H2D/D2H transfers.
  PinnedHostBuffer<Qwen4StepInputPack> h_step_in;
  PinnedHostBuffer<Qwen4StepOutputPack> h_step_out;
  PinnedHostBuffer<uint16_t> h_embed_pin;
  PinnedHostBuffer<uint16_t> h_ple_pin;
  PinnedHostBuffer<int32_t> h_pos_pin;
  PinnedHostBuffer<int32_t> h_slot_pin;
  PinnedHostBuffer<int32_t> h_mtp_pos_pin;
  PinnedHostBuffer<int32_t> h_mtp_slot_pin;
  PinnedHostBuffer<int32_t> h_sample_out_pin;
  PinnedHostBuffer<int32_t> h_draft_tok_pin;
  PinnedHostBuffer<float> h_rand_u_pin;
  PinnedHostBuffer<float> h_rand_u_res_pin;
  PinnedHostBuffer<float> h_temps_pin;
  PinnedHostBuffer<float> h_top_p_pin;
  PinnedHostBuffer<int32_t> h_top_k_pin;
  PinnedHostBuffer<int32_t> h_kv_lens_pin;
  PinnedHostBuffer<int32_t> h_page_table_pin;
  PinnedHostBuffer<uint32_t> h_page_hits_pin;
  int32_t max_logical_pages = 0;

  LayerRestoreEvents async_restore_evts;
  const uint16_t *d_embed_uva = nullptr;

  kernels::GdnConfig gdn_cfg;
  SparseAttnConfig attn_cfg;

  CudaStream stream;
  CudaStream prefill_prefetch_stream;
  std::array<CudaEvent, 2> prefill_gather_evts;
  std::array<CudaEvent, 2> prefill_mma_evts;
  DFlash2RankRuntime<KernelsT, Qwen4T> dflash2;
  CudaGraphPool graph_pool;
};

// ============================================================================
// Abstract Architecture-Agnostic Engine Interface (pImpl Base)
// ============================================================================
struct Qwen4DualGpuEngine::Impl {
  struct PendingPrefillState {
    bool active = false;
    std::vector<int32_t> suffix_tokens;
    std::vector<uint16_t> suffix_embeds;
    std::vector<int32_t> pos_3xT;
    std::vector<int32_t> rel_checkpoints;
    int32_t cursor = 0;
    size_t cp_idx = 0;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    int32_t cached_tokens = 0;
    double restore_ms = 0.0;

    void clear() {
      active = false;
      suffix_tokens.clear();
      suffix_embeds.clear();
      pos_3xT.clear();
      rel_checkpoints.clear();
      cursor = 0;
      cp_idx = 0;
      temperature = 0.0f;
      top_p = 1.0f;
      top_k = 0;
      cached_tokens = 0;
      restore_ms = 0.0;
    }
  };

  struct HostSeqSlot {
    bool in_use = false;
    bool lazy_reset_pending = false;
    bool has_host_pages = false;
    int32_t num_host_pages = 0;
    int32_t main_kv_len = 0;
    int32_t mtp_kv_len = 0;
    int32_t next_text_pos = 0;
    int32_t mrope_pos_delta = 0;
    int32_t pending_tok = -1;
    std::array<int32_t, 2> ple_ctx = {248044, 248044};
    std::vector<int32_t> active_tokens;
    std::vector<PrefixImageSig> active_img_sigs;
    std::vector<int32_t> page_table;
    std::vector<uint32_t> page_hotness;
    int32_t decode_steps_since_hot_sync = 0;
    PendingPrefillState pending_prefill;
  };

  struct PendingActiveOffload {
    bool active = false;
    uint64_t epoch = 0;
    std::vector<int32_t> slots;
    std::vector<int32_t> lps;
    std::vector<int32_t> gpu_phys;
    std::vector<int32_t> neg_host_pages;

    void clear() {
      active = false;
      epoch = 0;
      slots.clear();
      lps.clear();
      gpu_phys.clear();
      neg_host_pages.clear();
    }
  };

  struct PendingHotPromote {
    bool active = false;
    std::vector<int32_t> slots;
    std::vector<int32_t> lps;
    std::vector<int32_t> neg_host_pages;
    std::vector<int32_t> gpu_phys;

    void clear() {
      active = false;
      slots.clear();
      lps.clear();
      neg_host_pages.clear();
      gpu_phys.clear();
    }
  };

  struct DevKvBucket {
    bool active = false;
    bool is_sparse[kMaxBatchSlots] = {};
    int32_t dense_kv_bucket = 0;
    int32_t sparse_comp_bucket = 0;
    int32_t bucket_key = 0;
  };

  // Shared non-templated host state accessible directly by subclasses.
  Qwen4EngineConfig eng_cfg_;
  Qwen4MemoryPlan mem_plan_;
  Qwen4Config model_cfg_;
  Qwen4VisionConfig vision_cfg_;
  DFlash2Config dflash_cfg_;
  std::vector<HostSeqSlot> slots_;
  PendingActiveOffload pending_offload_;
  PendingHotPromote pending_promote_;
  bool hot_hits_pending_ = false;
  std::vector<int32_t> hot_hits_slots_;
  std::vector<size_t> hot_hits_pages_;
  bool has_mtp_ = false;
  bool has_builtin_mtp_ = false;
  bool use_dflash2_ = false;
  bool has_vision_ = false;
  bool has_prefix_cache_ = false;
  uint64_t rng_state_ = 0x517CC1B727220A95ULL;
  DeviceMesh device_mesh_;
  Qwen4ResolvedParallelPlan parallel_plan_;
  CommGroupManager comm_groups_;

  SafetensorsArchive archive;
  SafetensorsArchive dflash_archive;
  UvaBuffer<uint16_t> embed_uva;
  DFlash2HostCodebooks dflash_codebooks;
  Qwen4HostTables host_tables;
  Qwen4VisionEncoder vision_encoder;
  WorkerGroup workers;
  Qwen4PrefixCache prefix_cache;

  virtual ~Impl() = default;

  static float next_uniform(uint64_t &state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<float>((z >> 40) + 1ULL) * (1.0f / 16777217.0f);
  }

  static DevKvBucket make_dev_kv_bucket(const int32_t *kv_lens_before,
                                        int32_t B, int32_t W,
                                        int32_t indexer_budget,
                                        int32_t max_comp_blocks);

  virtual Status init_engine(const Qwen4EngineConfig &cfg) = 0;
  virtual Status warmup(int32_t default_mtp_k) = 0;
  virtual Status reset_sequence(int32_t slot_id) = 0;
  virtual Status acquire_slot(int32_t &slot_id_out) = 0;
  virtual Status release_slot(int32_t slot_id) = 0;
  virtual Status prepare_next_request_lazy(int32_t slot_id) = 0;
  virtual Status save_prefix_checkpoint(int32_t slot_id) = 0;
  virtual void clear_prefix_cache() = 0;

  virtual Status prefill(const int32_t *token_ids, int32_t num_tokens,
                         float temperature, int32_t &first_token_out,
                         Qwen4StepStats *stats_out, float top_p,
                         int32_t top_k) = 0;
  virtual Status prefill_multimodal(const int32_t *token_ids,
                                    int32_t num_tokens,
                                    const std::vector<OwnedImageInput> &images,
                                    float temperature, int32_t &first_token_out,
                                    Qwen4StepStats *stats_out, int32_t slot_id,
                                    float top_p, int32_t top_k) = 0;
  virtual Status
  begin_prefill_multimodal(const int32_t *token_ids, int32_t num_tokens,
                           const std::vector<OwnedImageInput> &images,
                           float temperature, int32_t slot_id, float top_p,
                           int32_t top_k) = 0;
  virtual Status step_prefill_chunk(int32_t slot_id, int32_t max_chunks,
                                    bool &done_out, int32_t &first_token_out,
                                    Qwen4StepStats *stats_out) = 0;
  virtual Status prefill_with_embeds(
      const int32_t *token_ids, const uint16_t *override_embeds_bf16,
      const int32_t *pos_ids_3xT, int32_t num_tokens, float temperature,
      int32_t &first_token_out, Qwen4StepStats *stats_out,
      const std::vector<int32_t> *checkpoint_ends, int32_t slot_id, float top_p,
      int32_t top_k) = 0;
  virtual Status force_tokens(std::span<const int32_t> tokens,
                              float temperature, int32_t &next_token_out,
                              int32_t slot_id, float top_p, int32_t top_k) = 0;

  virtual Status decode_step(float temperature, int32_t &next_token_out,
                             Qwen4StepStats *stats_out, int32_t slot_id,
                             float top_p, int32_t top_k) = 0;
  virtual Status mtp_step(int32_t num_draft_k, float temperature,
                          std::vector<int32_t> &accepted_out,
                          Qwen4StepStats *stats_out, int32_t slot_id,
                          float top_p, int32_t top_k) = 0;
  virtual Status step_batch(const std::vector<BatchedStepItem> &items,
                            std::vector<BackendStepOutput> &outs) = 0;

  virtual size_t weight_bytes_used(int rank) const = 0;
  virtual size_t scratch_bytes_used(int rank) const = 0;
};

// ============================================================================
// Concrete SM-Specialized Engine Implementation (Zero Vtable in Inner Loops)
// ============================================================================
template <typename KernelsT, typename Qwen4T>
struct Qwen4EngineImpl final : public Qwen4DualGpuEngine::Impl {
  using RankRt = RankRuntime<KernelsT, Qwen4T>;
  using LinearWeight = typename KernelsT::LinearWeight;

  KernelsT kops_{};
  Qwen4T qops_{};
  std::vector<std::unique_ptr<RankRt>> ranks;

  ~Qwen4EngineImpl() override;

  // --- Lifecycle & Slot Management (defined in rank_runtime.cu) ---
  Status init_engine(const Qwen4EngineConfig &cfg) override;
  Status warmup(int32_t default_mtp_k) override;
  Status reset_sequence(int32_t slot_id) override;
  Status acquire_slot(int32_t &slot_id_out) override;
  Status release_slot(int32_t slot_id) override;
  Status prepare_next_request_lazy(int32_t slot_id) override;
  Status save_prefix_checkpoint(int32_t slot_id) override;
  void clear_prefix_cache() override;

  size_t weight_bytes_used(int rank) const override;
  size_t scratch_bytes_used(int rank) const override;

  Status init_rank_fixed_scratch(RankRt &rt, const Qwen4Config &cfg,
                                 const Qwen4EngineConfig &ecfg);
  Status init_rank_kv_pool(RankRt &rt, const Qwen4Config &cfg,
                           const Qwen4EngineConfig &ecfg,
                           int32_t total_phys_pages, int32_t total_comp_pages,
                           int32_t max_logical_pages, bool has_mtp);
  Status exchange_topk_packets(const RankRt &rt, int32_t num_tokens,
                               cudaStream_t stream) const;

  Status poll_and_commit_pending_offload(bool force_wait);
  void cancel_pending_offload_for_slot(int32_t slot_id);
  Status poll_and_commit_pending_promote(bool force_wait);
  void cancel_pending_promote_for_slot(int32_t slot_id);
  Status sync_sparse_hotness_and_maybe_promote(const int32_t *slot_ids,
                                               int32_t B);
  Status maybe_start_proactive_offload(int32_t prefer_slot_id);
  Status ensure_slot_pages(int32_t slot_id, int32_t needed_pages);
  Status upload_slot_page_table_range(int32_t slot_id, int32_t start_lp,
                                      int32_t count);

  // --- Prefill (defined in prefill.cu) ---
  Status prefill(const int32_t *token_ids, int32_t num_tokens,
                 float temperature, int32_t &first_token_out,
                 Qwen4StepStats *stats_out, float top_p,
                 int32_t top_k) override;
  Status prefill_multimodal(const int32_t *token_ids, int32_t num_tokens,
                            const std::vector<OwnedImageInput> &images,
                            float temperature, int32_t &first_token_out,
                            Qwen4StepStats *stats_out, int32_t slot_id,
                            float top_p, int32_t top_k) override;
  Status begin_prefill_multimodal(const int32_t *token_ids, int32_t num_tokens,
                                  const std::vector<OwnedImageInput> &images,
                                  float temperature, int32_t slot_id,
                                  float top_p, int32_t top_k) override;
  Status step_prefill_chunk(int32_t slot_id, int32_t max_chunks, bool &done_out,
                            int32_t &first_token_out,
                            Qwen4StepStats *stats_out) override;
  Status prefill_with_embeds(const int32_t *token_ids,
                             const uint16_t *override_embeds_bf16,
                             const int32_t *pos_ids_3xT, int32_t num_tokens,
                             float temperature, int32_t &first_token_out,
                             Qwen4StepStats *stats_out,
                             const std::vector<int32_t> *checkpoint_ends,
                             int32_t slot_id, float top_p,
                             int32_t top_k) override;
  Status force_tokens(std::span<const int32_t> tokens, float temperature,
                      int32_t &next_token_out, int32_t slot_id, float top_p,
                      int32_t top_k) override;
  Status prefill_chunks_impl(
      const int32_t *token_ids, const uint16_t *override_embeds_bf16,
      const int32_t *pos_ids_3xT, int32_t num_tokens, float temperature,
      float top_p, int32_t top_k, int32_t &first_token_out,
      Qwen4StepStats *stats_out, const std::vector<int32_t> *checkpoint_ends,
      int32_t slot_id, int32_t &cursor_inout, size_t &cp_idx_inout,
      int32_t max_chunks, bool &done_out);

  // --- Decode / MTP / Batched Step (defined in decode_step.cu) ---
  Status decode_step(float temperature, int32_t &next_token_out,
                     Qwen4StepStats *stats_out, int32_t slot_id, float top_p,
                     int32_t top_k) override;
  Status mtp_step(int32_t num_draft_k, float temperature,
                  std::vector<int32_t> &accepted_out, Qwen4StepStats *stats_out,
                  int32_t slot_id, float top_p, int32_t top_k) override;
  Status step_batch(const std::vector<BatchedStepItem> &items,
                    std::vector<BackendStepOutput> &outs) override;

  // --- Shared Sublayer Helpers (defined in forward_layers.cu) ---
  Status maybe_capture_dflash2_tap(RankRt &rt, int32_t layer_idx, int32_t T,
                                   const Qwen4Config &cfg, cudaStream_t stream);
  Status run_sublayer_out_proj(RankRt &rt, const LinearWeight &w, int32_t T,
                               int32_t hidden_size, TransitionOp out_op,
                               const CommGroup *comm_grp, int32_t tp_rank,
                               cudaStream_t stream);
  Status
  run_layer_attn_gated_residual(RankRt &rt,
                                const Qwen4GatedResidualWeights<KernelsT> &hc,
                                bool pending_mlp_inject, int32_t T,
                                const Qwen4Config &cfg, cudaStream_t stream);
  Status
  run_layer_mlp_gated_residual(RankRt &rt, __nv_bfloat16 *x_hc,
                               const Qwen4GatedResidualWeights<KernelsT> &hc,
                               int32_t T, const Qwen4Config &cfg,
                               cudaStream_t stream);
  Status run_layer_moe_half(RankRt &rt,
                            const Qwen4DecoderLayerWeights<KernelsT> &lw,
                            int32_t layer_idx, int32_t n_layers, int32_t T,
                            const Qwen4Config &cfg, cudaStream_t stream);
  Status run_mtp_pre_attn(RankRt &rt, const __nv_bfloat16 *embed_in,
                          const __nv_bfloat16 *hc_in, int32_t T,
                          bool write_alpha_inj, const Qwen4Config &cfg,
                          cudaStream_t stream);
  Status run_mtp_mlp_and_moe(RankRt &rt, int32_t T, const Qwen4Config &cfg,
                             cudaStream_t stream);
  Status run_mtp_batch_sample(RankRt &rt, const int32_t *slot_ids, int32_t B,
                              const float *temps, int32_t draft_step,
                              int32_t K_total, int32_t rand_u_step_stride,
                              const Qwen4Config &cfg, cudaStream_t stream);

  // --- Single-slot Forward Passes (defined in forward_layers.cu) ---
  Status run_full_attn_sublayer(RankRt &rt,
                                const Qwen4FullAttnLayerWeights<KernelsT> &aw,
                                FullAttnCacheSlot<Qwen4T> &cache,
                                int32_t attn_layer_idx, int32_t kv_len_before,
                                int32_t T, const Qwen4Config &cfg,
                                cudaStream_t stream,
                                const DevKvBucket *dev_bkt = nullptr);
  Status run_gdn_sublayer(RankRt &rt, const Qwen4GdnLayerWeights<KernelsT> &gw,
                          int32_t gdn_idx, int32_t T, bool update_state,
                          bool force_fp32_verify, const Qwen4Config &cfg,
                          cudaStream_t stream);
  Status run_nvfp4_moe_and_shared(RankRt &rt,
                                  const Qwen4DecoderLayerWeights<KernelsT> &lw,
                                  int32_t T, const Qwen4Config &cfg,
                                  cudaStream_t stream);
  Status run_main_layer_range(RankRt &rt, int32_t l_begin, int32_t l_end,
                              int32_t T, int32_t kv_len_before,
                              bool update_state, bool force_fp32_verify,
                              bool &pending_mlp_inject, const Qwen4Config &cfg,
                              cudaStream_t stream,
                              const DevKvBucket *dev_bkt = nullptr,
                              const LayerRestoreEvents *layer_wait = nullptr);
  Status run_main_40_layers(RankRt &rt, int32_t T, int32_t kv_len_before,
                            bool update_state, const Qwen4EngineConfig &ecfg,
                            const Qwen4Config &cfg,
                            const LayerRestoreEvents *layer_wait = nullptr);
  Status run_lm_head_and_sample(
      RankRt &rt, const Qwen4GatedResidualWeights<KernelsT> &mixer,
      __nv_bfloat16 *hc_src, int32_t M_logits, int32_t num_draft_k,
      float temperature, bool use_draft_lowbit, const Qwen4Config &cfg,
      cudaStream_t stream, int32_t rand_u_offset = 0,
      int32_t draft_prob_slot = -1);
  Status run_mtp_kv_only(RankRt &rt, const __nv_bfloat16 *embed_in,
                         const __nv_bfloat16 *hc_in, int32_t mtp_kv_before,
                         int32_t T, const Qwen4Config &cfg, cudaStream_t stream,
                         const int32_t *d_kv_ptr = nullptr,
                         const int32_t *d_valid_accept = nullptr,
                         int32_t pos_stride = 0, int32_t pos_offset = 0);
  Status run_mtp_draft_step_on_stream(RankRt &rt, const __nv_bfloat16 *embed_in,
                                      const __nv_bfloat16 *hc_in,
                                      int32_t mtp_kv_before, float temperature,
                                      int32_t draft_prob_slot,
                                      const Qwen4Config &cfg, cudaStream_t s,
                                      const DevKvBucket *dev_bkt);
  Status run_mtp_layer(RankRt &rt, const __nv_bfloat16 *embed_in,
                       const __nv_bfloat16 *hc_in, int32_t mtp_kv_before,
                       int32_t T, bool do_sample, float temperature,
                       int32_t draft_prob_slot, bool use_graph,
                       const Qwen4Config &cfg,
                       const DevKvBucket *dev_bkt = nullptr);
  Status run_fast_commit_on_rank(RankRt &rt, int32_t verify_W,
                                 const Qwen4Config &cfg, cudaStream_t stream);

  // --- Multi-slot Batched Forward Passes (defined in forward_layers.cu) ---
  Status run_full_attn_sublayer_batch(
      RankRt &rt, const Qwen4FullAttnLayerWeights<KernelsT> &aw,
      const int32_t *slot_ids, const int32_t *kv_lens_before,
      const int32_t *tok_counts, int32_t B, int32_t T, bool is_mtp_layer,
      int32_t attn_idx, const Qwen4Config &cfg, cudaStream_t stream,
      const DevKvBucket *dev_bkt = nullptr);
  Status run_gdn_sublayer_batch(RankRt &rt,
                                const Qwen4GdnLayerWeights<KernelsT> &gw,
                                int32_t gdn_idx, const int32_t *slot_ids,
                                int32_t B, int32_t W, bool update_state,
                                bool force_fp32_verify, const Qwen4Config &cfg,
                                cudaStream_t stream);
  Status run_main_layer_range_batch(
      RankRt &rt, int32_t l_begin, int32_t l_end, const int32_t *slot_ids,
      const int32_t *kv_lens_before, const int32_t *tok_counts, int32_t B,
      int32_t W, bool update_state, bool force_fp32_verify,
      bool &pending_mlp_inject, const Qwen4Config &cfg, cudaStream_t stream,
      const DevKvBucket *dev_bkt = nullptr);
  Status run_main_40_layers_batch(RankRt &rt, const int32_t *slot_ids,
                                  const int32_t *kv_lens_before, int32_t B,
                                  int32_t W, bool update_state,
                                  const Qwen4EngineConfig &ecfg,
                                  const Qwen4Config &cfg);
  Status run_mtp_layer_batch(
      RankRt &rt, const __nv_bfloat16 *embed_in, const __nv_bfloat16 *hc_in,
      const int32_t *slot_ids, const int32_t *mtp_kv_before,
      const int32_t *tok_counts, int32_t B, int32_t T, bool do_sample,
      const float *temps, int32_t draft_step, int32_t K_total, bool use_graph,
      const Qwen4Config &cfg, const DevKvBucket *dev_bkt = nullptr);
  Status run_mtp_kv_only_batch(
      RankRt &rt, const __nv_bfloat16 *embed_in, const __nv_bfloat16 *hc_in,
      const int32_t *slot_ids, const int32_t *kv_lens_before, int32_t B,
      int32_t K, int32_t W, const Qwen4Config &cfg, cudaStream_t stream,
      const int32_t *d_kv_lens = nullptr,
      const int32_t *d_valid_accept = nullptr, int32_t pos_offset = 0);
  Status run_mtp_draft_step_batch_on_stream(
      RankRt &rt, const __nv_bfloat16 *embed_in, const int32_t *slot_ids,
      const int32_t *mtp_kv_before, const int32_t *tok_counts, int32_t B,
      const float *temps, int32_t draft_step, int32_t K_total,
      const Qwen4Config &cfg, cudaStream_t s, const DevKvBucket *dev_bkt);
  Status run_fast_commit_batch(RankRt &rt, const int32_t *slot_ids, int32_t B,
                               int32_t verify_W, const Qwen4Config &cfg,
                               cudaStream_t stream);
};

} // namespace edgeng::models::qwen4_moe
