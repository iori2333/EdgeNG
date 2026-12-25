#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "edgeng/kernels/backend.h"
#include "edgeng/kernels/sampling.h"
#include "edgeng/spi/types.h"

namespace edgeng::models::qwen4_moe {

constexpr int32_t kHcStreams = 4;
constexpr int32_t kKvPageSize = 16; // 16 tokens/page (4x compress_ratio=4)
constexpr int32_t kDFlash2MaxTopK = 16;
constexpr int32_t kDFlash2MaxBlockSize = 8;
constexpr int32_t kDFlash2AttnSplits = 32;

// ============================================================================
// 1. Architecture-Agnostic Qwen4 Configs & Descriptors
// ============================================================================
struct SparseAttnConfig {
  int32_t num_q_heads = 8;  // 16 global / 2 TP2
  int32_t num_kv_heads = 1; //  2 global / 2 TP2 (GQA 8:1)
  int32_t head_dim = 256;
  int32_t rotary_dim = 64;                 // 25% of 256
  int32_t mrope_section[3] = {11, 11, 10}; // 11+11+10 = 32 pairs = 64 dims
  float rope_theta = 10000000.0f;
  float rms_norm_eps = 1e-6f;
  float rms_weight_offset = 1.0f; // Qwen4 (1 + weight) RMSNorm
  float softmax_scale = 0.0625f;  // 1.0f / sqrt(256.0f)

  // Sparse Indexer parameters (active when seq_len > indexer_budget).
  int32_t indexer_n_heads = 4;
  int32_t indexer_head_dim = 128;
  int32_t indexer_compress_ratio = 4;
  int32_t indexer_budget = 2048; // 512 compressed 4-token blocks

  // Optional row strides (in elements) when Q/Gate/K/V live inside one fused
  // projection buffer (e.g. [T, 4608]); 0 -> tightly packed default stride.
  int32_t q_row_stride = 0;
  int32_t kv_row_stride = 0;
  int32_t gate_row_stride = 0;
};

struct SparseAttnBatchDesc {
  const int32_t *page_tables[4] = {nullptr, nullptr, nullptr, nullptr};
  int32_t kv_lens[4] = {0, 0, 0, 0};
  int32_t num_comp_blocks[4] = {0, 0, 0, 0};
  int32_t batch_size = 1;
  int32_t score_row_stride = 0; // ws.max_comp_blocks
};

struct Qwen4DraftLmHeadFootprint {
  size_t data_bytes = 0;
  size_t scale_bytes = 0;
};

struct DFlash2Workspace {
  float *attn_part_m = nullptr;
  float *attn_part_l = nullptr;
  float *attn_part_o = nullptr;
  int32_t *cand_ids = nullptr;
  float *unary_logits = nullptr;
  float *q_rows = nullptr;
  float *edge_scores = nullptr;
};

struct DFlash2ContextKvWriteArgs {
  const __nv_bfloat16 *kv_in = nullptr;
  const __nv_bfloat16 *k_norm_w = nullptr;
  __nv_bfloat16 *k_ring = nullptr;
  __nv_bfloat16 *v_ring = nullptr;
  int32_t num_tokens = 0;
  int32_t h_kv_l = 1;
  int32_t head_dim = 128;
  int32_t ring_cap = 2048;
  int32_t pos_start_host = 0;
  const int32_t *d_pos_start = nullptr;
  const int32_t *d_num_valid = nullptr;
  float eps = 1e-6f;
  float rope_theta = 10000000.0f;
};

struct DFlash2ContextKvWriteBatchArgs {
  const __nv_bfloat16 *kv_in = nullptr;
  const __nv_bfloat16 *k_norm_w = nullptr;
  __nv_bfloat16 *const *d_k_rings = nullptr;
  __nv_bfloat16 *const *d_v_rings = nullptr;
  const int32_t *d_pos_starts = nullptr;
  const int32_t *d_num_valid = nullptr;
  int32_t batch_size = 0;
  int32_t stride_tokens = 0;
  int32_t h_kv_l = 1;
  int32_t head_dim = 128;
  int32_t ring_cap = 2048;
  float eps = 1e-6f;
  float rope_theta = 10000000.0f;
};

struct DFlash2QkNormRopeArgs {
  const __nv_bfloat16 *qkv_in = nullptr;
  const __nv_bfloat16 *q_norm_w = nullptr;
  const __nv_bfloat16 *k_norm_w = nullptr;
  const int32_t *d_prefix_lens = nullptr;
  int32_t batch_size = 0;
  int32_t block_size = 8;
  int32_t h_q_l = 8;
  int32_t h_kv_l = 1;
  int32_t head_dim = 128;
  float eps = 1e-6f;
  float rope_theta = 10000000.0f;
  __nv_bfloat16 *q_out = nullptr;
  __nv_bfloat16 *k_out = nullptr;
  __nv_bfloat16 *v_out = nullptr;
};

struct DFlash2SlidingAttnArgs {
  const __nv_bfloat16 *q_blk = nullptr;
  const __nv_bfloat16 *k_blk = nullptr;
  const __nv_bfloat16 *v_blk = nullptr;
  __nv_bfloat16 *const *d_k_rings = nullptr;
  __nv_bfloat16 *const *d_v_rings = nullptr;
  const int32_t *d_prefix_lens = nullptr;
  int32_t batch_size = 0;
  int32_t block_size = 8;
  int32_t h_q_l = 8;
  int32_t h_kv_l = 1;
  int32_t head_dim = 128;
  int32_t window_size = 2048;
  int32_t ring_cap = 2048;
  DFlash2Workspace *ws = nullptr;
  __nv_bfloat16 *attn_out = nullptr;
};

struct DFlash2SelectorArgs {
  const kernels::LocalTopKPacket *pkt_rank0 = nullptr;
  const kernels::LocalTopKPacket *pkt_rank1 = nullptr;
  const __nv_bfloat16 *h_sel = nullptr;
  const int32_t *d_anchor_tokens = nullptr;
  const __nv_bfloat16 *predecessor_codebook = nullptr;
  const __nv_bfloat16 *successor_codebook = nullptr;
  const float *d_rand_u = nullptr;
  int32_t batch_size = 0;
  int32_t gamma = 0;
  int32_t selector_rank = 256;
  int32_t top_k = 16;
  float output_multiplier = 1.0f;
  float temperature = 0.0f;
  const float *d_temperatures = nullptr;
  DFlash2Workspace *ws = nullptr;
  int32_t *draft_tokens_out = nullptr;
  float *draft_probs_out = nullptr;
};

// ============================================================================
// 2. Strongly-Typed Per-SM Qwen4 Traits Concept, Workspaces & Call Arguments
// ============================================================================
template <typename T>
concept Qwen4Traits = requires(const typename T::DraftLmHeadWeights &lm) {
  { T::kSm } -> std::convertible_to<int32_t>;
  { T::kName } -> std::convertible_to<const char *>;
  typename T::KvElem;
  typename T::KvScale;
  typename T::IdxElem;
  typename T::IdxScale;
  typename T::PagedKvCache;
  typename T::DraftLmHeadWeights;
  { lm.out_features } -> std::convertible_to<int32_t>;
  { lm.in_features } -> std::convertible_to<int32_t>;
  { lm.is_valid() } -> std::convertible_to<bool>;
};

template <Qwen4Traits Qwen4TraitsT> struct SparseAttnWorkspace {
  using KvElem = typename Qwen4TraitsT::KvElem;
  using KvScale = typename Qwen4TraitsT::KvScale;

  float *split_o = nullptr;
  float *split_m = nullptr;
  float *split_l = nullptr;
  __nv_bfloat16 *combine_bf16 = nullptr;
  uint32_t *combine_sync = nullptr;
  int32_t max_splits = 64;

  float *idx_scores = nullptr;
  int32_t *selected_blocks = nullptr;
  uint32_t *idx_scratch = nullptr;
  int32_t max_comp_blocks = 0;

  KvElem *prefill_stage_k[2] = {nullptr, nullptr};
  KvElem *prefill_stage_v[2] = {nullptr, nullptr};
  KvScale *prefill_stage_ks[2] = {nullptr, nullptr};
  KvScale *prefill_stage_vs[2] = {nullptr, nullptr};
  float *prefill_acc_o = nullptr;
  float *prefill_acc_m = nullptr;
  float *prefill_acc_l = nullptr;
  int32_t prefill_stage_pages = 0;
  int32_t prefill_max_tokens = 0;
  cudaStream_t prefill_prefetch_stream = nullptr;
  cudaEvent_t prefill_gather_done[2] = {nullptr, nullptr};
  cudaEvent_t prefill_mma_done[2] = {nullptr, nullptr};
};

template <Qwen4Traits Qwen4TraitsT> struct SparseAttnAppendArgs {
  using KvElem = typename Qwen4TraitsT::KvElem;
  using KvScale = typename Qwen4TraitsT::KvScale;
  using PagedKvCache = typename Qwen4TraitsT::PagedKvCache;

  const __nv_bfloat16 *q_in = nullptr;
  const __nv_bfloat16 *k_in = nullptr;
  const __nv_bfloat16 *v_in = nullptr;
  const __nv_bfloat16 *q_norm_w = nullptr;
  const __nv_bfloat16 *k_norm_w = nullptr;
  const int32_t *pos_ids = nullptr;
  const int32_t *slot_mapping = nullptr;
  KvElem *q_quant_out = nullptr;
  KvScale *q_scales_out = nullptr;
  PagedKvCache *kv = nullptr;
  int32_t num_tokens = 0;
  const SparseAttnConfig *cfg = nullptr;
  bool kv_only = false;
  const int32_t *d_valid_accept = nullptr;
  int32_t pos_stride = 0;
  int32_t pos_offset = 0;
};

template <Qwen4Traits Qwen4TraitsT> struct Qwen4IndexerPrepFromProjArgs {
  using IdxElem = typename Qwen4TraitsT::IdxElem;
  using IdxScale = typename Qwen4TraitsT::IdxScale;

  const __nv_bfloat16 *qk_proj_bf16 = nullptr;
  const __nv_bfloat16 *q_ln_w = nullptr;
  const __nv_bfloat16 *k_ln_w = nullptr;
  const int32_t *pos_ids = nullptr;
  int32_t kv_len_before = 0;
  int32_t num_tokens = 0;
  float eps = 1e-6f;
  float rope_theta = 10000000.0f;
  int32_t mrope_sec0 = 11;
  int32_t mrope_sec1 = 11;
  int32_t mrope_sec2 = 10;
  IdxElem *q_idx_quant = nullptr;
  IdxScale *q_idx_scales = nullptr;
  float *k_raw_cache = nullptr;
  int32_t *k_pos_cache = nullptr;
  IdxElem *k_comp_quant = nullptr;
  IdxScale *k_comp_scale = nullptr;
  const int32_t *d_kv_len_before = nullptr;
  const int32_t *page_table = nullptr;
  bool kv_only = false;
  const int32_t *d_valid_accept = nullptr;
  int32_t pos_stride = 0;
  int32_t pos_offset = 0;
};

template <typename KernelsT, Qwen4Traits Qwen4TraitsT>
struct Qwen4IndexerPrepArgs {
  typename KernelsT::QuantAct x{};
  const typename KernelsT::LinearWeight *index_qk_proj = nullptr;
  __nv_bfloat16 *qk_scratch = nullptr;
  const kernels::LinearWorkspace *lin_ws = nullptr;
  Qwen4IndexerPrepFromProjArgs<Qwen4TraitsT> prep{};
};

template <Qwen4Traits Qwen4TraitsT> struct IndexerTopKArgs {
  using IdxElem = typename Qwen4TraitsT::IdxElem;
  using IdxScale = typename Qwen4TraitsT::IdxScale;

  const IdxElem *q_idx_quant = nullptr;
  const IdxScale *q_idx_scales = nullptr;
  const float *q_idx_w = nullptr;
  const IdxElem *k_comp_quant = nullptr;
  const IdxScale *k_comp_scale = nullptr;
  int32_t num_tokens = 0;
  int32_t num_comp_blocks = 0;
  int32_t top_k_blocks = 512;
  int32_t local_keep_blocks = 32;
  SparseAttnWorkspace<Qwen4TraitsT> *ws = nullptr;
  const SparseAttnConfig *cfg = nullptr;
  bool shared_across_tokens = false;
  const int32_t *d_kv_len_before = nullptr;
  const int32_t *page_table = nullptr;
  int32_t gpu_kv_pages = 0;
  uint32_t *page_hit_counts = nullptr;
  int32_t page_hit_capacity = 0;
};

template <Qwen4Traits Qwen4TraitsT> struct IndexerTopKBatchArgs {
  using IdxElem = typename Qwen4TraitsT::IdxElem;
  using IdxScale = typename Qwen4TraitsT::IdxScale;

  const IdxElem *q_idx_quant = nullptr;
  const IdxScale *q_idx_scales = nullptr;
  const float *q_idx_w = nullptr;
  const IdxElem *k_comp_quant = nullptr;
  const IdxScale *k_comp_scale = nullptr;
  int32_t tokens_per_slot = 0;
  int32_t max_comp_blocks_bucket = 0;
  int32_t top_k_blocks = 512;
  int32_t local_keep_blocks = 32;
  const SparseAttnBatchDesc *batch = nullptr;
  SparseAttnWorkspace<Qwen4TraitsT> *ws = nullptr;
  const SparseAttnConfig *cfg = nullptr;
  const int32_t *d_kv_lens_before = nullptr;
  int32_t gpu_kv_pages = 0;
  uint32_t *page_hit_counts[4] = {nullptr, nullptr, nullptr, nullptr};
  int32_t page_hit_capacity = 0;
};

template <typename KernelsT, Qwen4Traits Qwen4TraitsT>
struct KvFlashDecodeArgs {
  using KvElem = typename Qwen4TraitsT::KvElem;
  using KvScale = typename Qwen4TraitsT::KvScale;
  using PagedKvCache = typename Qwen4TraitsT::PagedKvCache;

  const KvElem *q_quant = nullptr;
  const KvScale *q_scales = nullptr;
  const __nv_bfloat16 *q_gate = nullptr;
  const PagedKvCache *kv = nullptr;
  const int32_t *page_table = nullptr;
  int32_t kv_len = 0;
  const int32_t *selected_blocks = nullptr;
  int32_t num_selected_blocks = 0;
  int32_t num_tokens = 0;
  __nv_bfloat16 *out_bf16 = nullptr;
  typename KernelsT::QuantAct out_quant{};
  SparseAttnWorkspace<Qwen4TraitsT> *ws = nullptr;
  const SparseAttnConfig *cfg = nullptr;
  bool shared_selected_blocks = false;
  const int32_t *d_kv_len_before = nullptr;
};

template <typename KernelsT, Qwen4Traits Qwen4TraitsT>
struct KvFlashDecodeBatchArgs {
  using KvElem = typename Qwen4TraitsT::KvElem;
  using KvScale = typename Qwen4TraitsT::KvScale;
  using PagedKvCache = typename Qwen4TraitsT::PagedKvCache;

  const KvElem *q_quant = nullptr;
  const KvScale *q_scales = nullptr;
  const __nv_bfloat16 *q_gate = nullptr;
  const PagedKvCache *kv = nullptr;
  const SparseAttnBatchDesc *batch = nullptr;
  int32_t kv_len_bucket = 0;
  const int32_t *selected_blocks = nullptr;
  int32_t num_selected_blocks = 0;
  int32_t tokens_per_slot = 0;
  __nv_bfloat16 *out_bf16 = nullptr;
  typename KernelsT::QuantAct out_quant{};
  SparseAttnWorkspace<Qwen4TraitsT> *ws = nullptr;
  const SparseAttnConfig *cfg = nullptr;
  const int32_t *d_kv_lens_before = nullptr;
};

template <typename KernelsT> struct Qwen4MhcWorkspace {
  typename KernelsT::QuantAct norm_quant{};
  __nv_bfloat16 *down_bf16 = nullptr; // [max_T, 256]
};

template <typename KernelsT> struct Qwen4GatedResidualWorkspace {
  __nv_bfloat16 *x_norm_bf16 = nullptr; // [max_T, 8192]
  typename KernelsT::QuantAct x_norm_quant{};
  __nv_bfloat16 *down_bf16 = nullptr; // [max_T, 256]
  typename KernelsT::QuantAct down_quant{};
  __nv_bfloat16 *up_bf16 = nullptr; // [max_T, 8192]
};

template <typename KernelsT> struct Qwen4GatedResidualArgs {
  __nv_bfloat16 *x_hc = nullptr;
  const __nv_bfloat16 *prev_sub_out = nullptr;
  const __nv_bfloat16 *prev_peer_out = nullptr;
  const __nv_bfloat16 *prev_shared_out = nullptr;
  const float *prev_shared_gate_logit = nullptr;
  const float *prev_alpha_inj = nullptr;
  const __nv_bfloat16 *hc_norm_w = nullptr;
  const __nv_bfloat16 *block_inject_w = nullptr;
  const typename KernelsT::LinearWeight *down_w = nullptr;
  const typename KernelsT::LinearWeight *up_w = nullptr;
  __nv_bfloat16 *out_bf16 = nullptr;
  typename KernelsT::QuantAct out_quant{};
  float *next_alpha_inj = nullptr;
  int32_t num_tokens = 0;
  float eps = 1e-6f;
  const Qwen4GatedResidualWorkspace<KernelsT> *ws = nullptr;
  const kernels::LinearWorkspace *lin_ws = nullptr;
};

template <typename KernelsT> struct Qwen4SharedMlpWorkspace {
  __nv_bfloat16 *gate_up_bf16 = nullptr; // [max_T, 1024]
  typename KernelsT::QuantAct act_quant{};
};

template <typename KernelsT> struct Qwen4MtpFuseWorkspace {
  typename KernelsT::QuantAct emb_quant{};
  __nv_bfloat16 *e_proj = nullptr; // [max_T, 2048]
  typename KernelsT::QuantAct h_quant{};
};

template <typename KernelsT> struct Qwen4MtpMoeWorkspace {
  float *inter_f32 = nullptr; // [max_T * 8, 512]
  typename KernelsT::QuantAct inter_quant{};
  int32_t *pair_to_expert = nullptr; // [max_T * 8]
  float *out_f32 = nullptr;          // [max_T, 2048]
};

template <typename KernelsT> struct Qwen4MtpExpertsArgs {
  typename KernelsT::QuantAct x{};
  typename KernelsT::LinearWeight gate_up{};
  typename KernelsT::LinearWeight down{};
  const int32_t *expert_offsets = nullptr;
  const int32_t *permuted_tok_ids = nullptr;
  const float *permuted_weights = nullptr;
  const int32_t *d_total_local_assignments = nullptr;
  __nv_bfloat16 *out_bf16 = nullptr;
  const Qwen4MtpMoeWorkspace<KernelsT> *ws = nullptr;
  int32_t num_tokens = 0;
  int32_t num_local_experts = 0;
};

template <typename KernelsT> struct DFlash2GroupedConvArgs {
  const __nv_bfloat16 *x = nullptr;
  const __nv_bfloat16 *delta_all = nullptr;
  const __nv_bfloat16 *base_kernel = nullptr;
  int32_t side = 0;
  int32_t num_tokens = 0;
  int32_t hidden_size = 2048;
  int32_t block_size = 8;
  int32_t taps = 2;
  int32_t group_size = 16;
  __nv_bfloat16 *residual_inout = nullptr;
  const __nv_bfloat16 *norm_w = nullptr;
  float eps = 1e-6f;
  __nv_bfloat16 *out_bf16 = nullptr;
  typename KernelsT::QuantAct out_quant{};
};

// ============================================================================
// 3. Base Contract for Qwen4 SM-Specialized Backends (override + final)
//    Only ops that depend on SM quantization types or Tensor Core MMA live
//    here; pure BF16/FP32 Qwen4 & DFlash2 helpers live in `qwen4_ops.h`.
// ============================================================================
template <typename KernelsT, Qwen4Traits Qwen4TraitsT> class Qwen4BackendBase {
public:
  using Kernels = KernelsT;
  using Traits = Qwen4TraitsT;
  using LinearWeight = typename KernelsT::LinearWeight;
  using QuantAct = typename KernelsT::QuantAct;
  using KvElem = typename Qwen4TraitsT::KvElem;
  using KvScale = typename Qwen4TraitsT::KvScale;
  using IdxElem = typename Qwen4TraitsT::IdxElem;
  using IdxScale = typename Qwen4TraitsT::IdxScale;
  using PagedKvCache = typename Qwen4TraitsT::PagedKvCache;
  using DraftLmHeadWeights = typename Qwen4TraitsT::DraftLmHeadWeights;

  using SparseAttnWs = SparseAttnWorkspace<Qwen4TraitsT>;
  using AppendArgs = SparseAttnAppendArgs<Qwen4TraitsT>;
  using IndexerPrepProjArgs = Qwen4IndexerPrepFromProjArgs<Qwen4TraitsT>;
  using IndexerPrepArgs = Qwen4IndexerPrepArgs<KernelsT, Qwen4TraitsT>;
  using IdxTopKArgs = IndexerTopKArgs<Qwen4TraitsT>;
  using IdxTopKBatchArgs = IndexerTopKBatchArgs<Qwen4TraitsT>;
  using FlashDecodeArgs = KvFlashDecodeArgs<KernelsT, Qwen4TraitsT>;
  using FlashDecodeBatchArgs = KvFlashDecodeBatchArgs<KernelsT, Qwen4TraitsT>;
  using MhcWs = Qwen4MhcWorkspace<KernelsT>;
  using GatedResWs = Qwen4GatedResidualWorkspace<KernelsT>;
  using GatedResArgs = Qwen4GatedResidualArgs<KernelsT>;
  using SharedMlpWs = Qwen4SharedMlpWorkspace<KernelsT>;
  using MtpFuseWs = Qwen4MtpFuseWorkspace<KernelsT>;
  using MtpMoeWs = Qwen4MtpMoeWorkspace<KernelsT>;
  using MtpExpertsArgs = Qwen4MtpExpertsArgs<KernelsT>;
  using GroupedConvArgs = DFlash2GroupedConvArgs<KernelsT>;

  virtual ~Qwen4BackendBase() = default;

  static constexpr const char *arch_name() { return Qwen4TraitsT::kName; }
  static constexpr int32_t sm_arch() { return Qwen4TraitsT::kSm; }

  // --- Memory Footprint & Binding ---
  virtual Qwen4DraftLmHeadFootprint
  draft_lm_head_footprint(int32_t N, int32_t K) const = 0;
  virtual DraftLmHeadWeights
  bind_draft_lm_head(int32_t N, int32_t K, void *data, void *scales) const = 0;

  // --- Full Attention & QSA Sparse Indexer ---
  virtual Status launch_qknorm_mrope_kv_append(const AppendArgs &args,
                                               cudaStream_t stream) const = 0;
  virtual Status launch_indexer_prep_from_proj(const IndexerPrepProjArgs &args,
                                               cudaStream_t stream) const = 0;
  virtual Status launch_indexer_prep(const IndexerPrepArgs &args,
                                     cudaStream_t stream) const = 0;
  virtual Status launch_indexer_topk_blocks(const IdxTopKArgs &args,
                                            cudaStream_t stream) const = 0;
  virtual Status
  launch_indexer_topk_blocks_batch(const IdxTopKBatchArgs &args,
                                   cudaStream_t stream) const = 0;
  virtual Status launch_kv_flash_decode(const FlashDecodeArgs &args,
                                        cudaStream_t stream) const = 0;
  virtual Status launch_kv_flash_decode_batch(const FlashDecodeBatchArgs &args,
                                              cudaStream_t stream) const = 0;
  virtual Status
  launch_kv_prefill_attn(const KvElem *q_quant, const KvScale *q_scales,
                         const __nv_bfloat16 *q_gate, const PagedKvCache &kv,
                         const int32_t *page_table, int32_t kv_len,
                         int32_t num_tokens, __nv_bfloat16 *out_bf16,
                         const QuantAct *out_quant, const SparseAttnConfig &cfg,
                         cudaStream_t stream,
                         const SparseAttnWs *ws = nullptr) const = 0;

  // --- Qwen4 Quantized mHC & GatedResidual ---
  virtual Status launch_mhc_quant_pre_mix(
      __nv_bfloat16 *x_hc, const __nv_bfloat16 *norm_weight,
      const __nv_bfloat16 *block_inject_w, const LinearWeight &down,
      const LinearWeight &up, __nv_bfloat16 *sub_in, float *alpha_inj,
      int32_t num_tokens, float eps, float weight_offset, const MhcWs &ws,
      cudaStream_t stream) const = 0;
  virtual Status launch_mhc_post_inject_and_pre_mix(
      const __nv_bfloat16 *x_hc_in, __nv_bfloat16 *x_hc_out,
      const __nv_bfloat16 *sub_out, const __nv_bfloat16 *peer_out,
      const __nv_bfloat16 *shared_out, const float *shared_gate_logit,
      const float *prev_alpha_inj, const __nv_bfloat16 *next_norm_weight,
      const __nv_bfloat16 *next_block_inject_w, const LinearWeight &next_down,
      const LinearWeight &next_up, __nv_bfloat16 *next_sub_in,
      float *next_alpha_inj, int32_t num_tokens, float eps, float weight_offset,
      const MhcWs &ws, cudaStream_t stream) const = 0;
  virtual Status launch_shortk_silu_linear(const __nv_bfloat16 *x_bf16,
                                           float pre_scale,
                                           __nv_bfloat16 *out_bf16, int32_t M,
                                           const LinearWeight &weights,
                                           cudaStream_t stream) const = 0;
  virtual Status launch_gated_residual(const GatedResArgs &args,
                                       cudaStream_t stream) const = 0;

  // --- Qwen4 Shared Expert MLP, MTP & Draft LMHead ---
  virtual Status launch_shared_mlp(
      const QuantAct &x, const __nv_bfloat16 *x_bf16,
      const LinearWeight &gate_up_w, const LinearWeight &down_w,
      const __nv_bfloat16 *shared_gate_w, __nv_bfloat16 *shared_out,
      float *shared_gate_logit, int32_t num_tokens, const SharedMlpWs &ws,
      const kernels::LinearWorkspace *lin_ws, cudaStream_t stream) const = 0;
  virtual Status launch_mtp_input_fuse(
      const __nv_bfloat16 *embed_bf16, const __nv_bfloat16 *hc_last_bf16,
      const __nv_bfloat16 *pre_fc_norm_emb_w,
      const __nv_bfloat16 *pre_fc_norm_hid_w, const LinearWeight &fc_embedding,
      const LinearWeight &fc_hidden, __nv_bfloat16 *out_mtp_hc,
      int32_t num_tokens, float eps, const MtpFuseWs &ws,
      const kernels::LinearWorkspace *lin_ws, cudaStream_t stream) const = 0;
  virtual Status launch_mtp_experts(const MtpExpertsArgs &args,
                                    cudaStream_t stream) const = 0;
  virtual Status quantize_draft_lm_head_bf16_rows(
      const __nv_bfloat16 *w_bf16, DraftLmHeadWeights &dst, int32_t row_offset,
      int32_t chunk_n, cudaStream_t stream) const = 0;
  virtual Status launch_draft_lm_head_gemv(const QuantAct &x,
                                           __nv_bfloat16 *out_bf16,
                                           const DraftLmHeadWeights &w,
                                           cudaStream_t stream,
                                           int32_t M = 1) const = 0;

  // --- Qwen4 DFlash2 Quantized & Tensor-Core Kernels ---
  virtual Status
  launch_dflash2_rmsnorm(const __nv_bfloat16 *x, __nv_bfloat16 *residual_inout,
                         const __nv_bfloat16 *weight, __nv_bfloat16 *out_bf16,
                         const QuantAct *out_quant, int32_t num_tokens,
                         int32_t hidden_size, float eps,
                         cudaStream_t stream) const = 0;
  virtual Status launch_dflash2_swiglu(const __nv_bfloat16 *gate_up,
                                       __nv_bfloat16 *out_bf16,
                                       const QuantAct *out_quant,
                                       int32_t num_tokens,
                                       int32_t intermediate_size,
                                       cudaStream_t stream) const = 0;
  virtual Status launch_dflash2_grouped_conv(const GroupedConvArgs &args,
                                             cudaStream_t stream) const = 0;
  virtual Status launch_dflash2_sliding_attn(const DFlash2SlidingAttnArgs &args,
                                             cudaStream_t stream) const = 0;
};

} // namespace edgeng::models::qwen4_moe
