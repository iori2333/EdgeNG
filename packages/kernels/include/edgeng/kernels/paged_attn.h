#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <concepts>
#include <cstdint>

#include "edgeng/kernels/types.h"
#include "edgeng/spi/types.h"

namespace edgeng::kernels {

constexpr int32_t kPagedAttnMaxBatch = 4;
constexpr int32_t kPagedAttnDefaultPageSize = 16;

// Lightweight traits constraint for backends providing PagedAttnOpsBase.
template <typename T>
concept PagedAttnTraits =
    KernelTraits<T> && requires(const typename T::PagedKvCache &kv) {
      typename T::KvElem;
      typename T::KvScale;
      typename T::PagedKvCache;
      { kv.num_kv_heads } -> std::convertible_to<int32_t>;
      { kv.head_dim } -> std::convertible_to<int32_t>;
      { kv.page_size } -> std::convertible_to<int32_t>;
    };

struct PagedAttnConfig {
  int32_t num_q_heads = 12;
  int32_t num_kv_heads = 2;
  int32_t head_dim = 256;
  int32_t rotary_dim = 64;
  int32_t mrope_section[3] = {11, 11, 10};
  float rope_theta = 10000000.0f;
  float rms_norm_eps = 1e-6f;
  float rms_weight_offset = 1.0f; // 1.0 for 0-centered (1+w), 0.0 for standard
  float softmax_scale = 0.0625f;  // 1.0 / sqrt(head_dim)

  // Optional input/gate strides in elements (0 -> tightly packed default).
  int32_t q_row_stride = 0;
  int32_t kv_row_stride = 0;
  int32_t gate_row_stride = 0;
};

// Graph-safe by-value batch descriptor for B=1..4 active slots.
struct PagedAttnBatchDesc {
  int32_t batch_size = 1;
  const int32_t *page_tables[kPagedAttnMaxBatch] = {};
  // Device pointers (preferred for CUDA Graph) or host values when null:
  const int32_t *d_kv_lens_before = nullptr; // [B]
  const int32_t *d_pos_bases = nullptr;      // [B] (optional; else kv_len_b)
  int32_t kv_lens_before[kPagedAttnMaxBatch] = {};
  int32_t pos_bases[kPagedAttnMaxBatch] = {};
};

// Graph-safe static scratch workspace for Split-KV FlashDecoding.
struct PagedAttnWorkspace {
  // Sized for [max_tokens, num_q_heads, max_splits, head_dim]
  float *split_o = nullptr;
  // Sized for [max_tokens, num_q_heads, max_splits]
  float *split_m = nullptr;
  float *split_l = nullptr;
  int32_t max_tokens = 0;
  int32_t max_splits = 32;
};

template <PagedAttnTraits TraitsT> struct PagedAttnWriteArgs {
  const __nv_bfloat16 *q_in = nullptr;
  const __nv_bfloat16 *k_in = nullptr;
  const __nv_bfloat16 *v_in = nullptr;
  const __nv_bfloat16 *q_norm_w = nullptr; // optional
  const __nv_bfloat16 *k_norm_w = nullptr; // optional
  // Position specification:
  //   - If pos_ids != nullptr: axis-major [3, pos_stride] (or [1, pos_stride]
  //     when pos_stride == 0 / 1D), adding pos_offset.
  //   - Else: 1D/uniform 3D position = (d_pos_base ? *d_pos_base : pos_base) +
  //     tok + pos_offset.
  const int32_t *pos_ids = nullptr;
  int32_t pos_stride = 0;
  int32_t pos_offset = 0;
  const int32_t *d_pos_base = nullptr;
  int32_t pos_base = 0;
  // Physical slot specification:
  //   - If slot_mapping != nullptr: direct slot_mapping[tok].
  //   - Else: page_table[(kv_len_before + tok) / page_size] * page_size + off.
  const int32_t *slot_mapping = nullptr;
  const int32_t *page_table = nullptr;
  const int32_t *d_kv_len_before = nullptr;
  int32_t kv_len_before = 0;
  // Outputs:
  typename TraitsT::KvElem *q_quant_out = nullptr;
  typename TraitsT::KvScale *q_scales_out = nullptr;
  typename TraitsT::PagedKvCache *kv = nullptr;
  int32_t num_tokens = 0;
  bool kv_only = false;
  const int32_t *d_valid_tokens = nullptr; // optional Graph-safe upper bound
  const PagedAttnConfig *cfg = nullptr;
};

template <PagedAttnTraits TraitsT> struct PagedAttnForwardArgs {
  const typename TraitsT::KvElem *q_quant = nullptr;
  const typename TraitsT::KvScale *q_scales = nullptr;
  const __nv_bfloat16 *gate_bf16 = nullptr; // optional sigmoid output gate
  const typename TraitsT::PagedKvCache *kv = nullptr;
  const int32_t *page_table = nullptr;
  // Total KV length (including current num_q_tokens); if d_kv_len_total is
  // non-null, overrides kv_len_total for CUDA Graph safety.
  int32_t kv_len_total = 0;
  const int32_t *d_kv_len_total = nullptr;
  int32_t num_q_tokens = 0;
  // Output: at least one of out_bf16 or out_quant must be non-null.
  __nv_bfloat16 *out_bf16 = nullptr;
  const typename TraitsT::QuantAct *out_quant = nullptr;
  PagedAttnWorkspace *ws = nullptr;
  const PagedAttnConfig *cfg = nullptr;
};

// Optional capability base for dense GQA Paged Attention (no Sparse Indexer).
template <PagedAttnTraits TraitsT> class PagedAttnOpsBase {
public:
  virtual ~PagedAttnOpsBase() = default;

  virtual Status paged_attn_write_kv_rope(const PagedAttnWriteArgs<TraitsT> &a,
                                          cudaStream_t stream) const = 0;

  virtual Status paged_attn_write_kv_rope_batch(
      const __nv_bfloat16 *q_in, const __nv_bfloat16 *k_in,
      const __nv_bfloat16 *v_in, const __nv_bfloat16 *q_norm_w,
      const __nv_bfloat16 *k_norm_w, const PagedAttnBatchDesc &batch,
      int32_t tokens_per_slot, typename TraitsT::KvElem *q_quant_out,
      typename TraitsT::KvScale *q_scales_out,
      typename TraitsT::PagedKvCache &kv, const PagedAttnConfig &cfg,
      cudaStream_t stream) const = 0;

  virtual Status paged_attn_prefill(const PagedAttnForwardArgs<TraitsT> &a,
                                    cudaStream_t stream) const = 0;

  virtual Status paged_attn_decode(const PagedAttnForwardArgs<TraitsT> &a,
                                   cudaStream_t stream) const = 0;

  virtual Status paged_attn_decode_batch(
      const typename TraitsT::KvElem *q_quant,
      const typename TraitsT::KvScale *q_scales, const __nv_bfloat16 *gate_bf16,
      const typename TraitsT::PagedKvCache &kv, const PagedAttnBatchDesc &batch,
      int32_t tokens_per_slot, __nv_bfloat16 *out_bf16,
      const typename TraitsT::QuantAct *out_quant, PagedAttnWorkspace &ws,
      const PagedAttnConfig &cfg, cudaStream_t stream) const = 0;
};

} // namespace edgeng::kernels
