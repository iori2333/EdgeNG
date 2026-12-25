#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "edgeng/spi/types.h"

namespace edgeng::models::qwen3_5 {

// Pure BF16/FP32 architecture-agnostic Qwen3.5 helper kernels.

// Zero-copy UVA embedding lookup from pinned host BF16 embed_tokens [V, H].
Status launch_embed_lookup_uva(const __nv_bfloat16 *embed_uva,
                               const int32_t *d_token_ids,
                               __nv_bfloat16 *out_bf16, int32_t num_tokens,
                               int32_t hidden_size, int32_t vocab_size,
                               cudaStream_t stream);

// Elementwise in-place residual add: dst[i] += src[i].
Status launch_residual_add_bf16(__nv_bfloat16 *dst_inout,
                                const __nv_bfloat16 *src, int32_t num_tokens,
                                int32_t hidden_size, cudaStream_t stream);

// SwiGLU activation on stacked [T, 2*inter] BF16 -> [T, inter] BF16
// (used for BF16/W8A8 MTP MLP fallback).
Status launch_swiglu_bf16(const __nv_bfloat16 *gate_up, __nv_bfloat16 *out,
                          int32_t num_tokens, int32_t inter,
                          cudaStream_t stream);

// MTP input fusion:
//   out[t, 0..H-1]   = rms_norm(emb[t], emb_norm_w, offset=1.0)
//   out[t, H..2H-1]  = rms_norm(hid[t], hid_norm_w, offset=1.0)
Status launch_mtp_concat_rmsnorm(const __nv_bfloat16 *emb_bf16,
                                 const __nv_bfloat16 *hid_bf16,
                                 const __nv_bfloat16 *emb_norm_w,
                                 const __nv_bfloat16 *hid_norm_w,
                                 __nv_bfloat16 *out_2h_bf16, int32_t num_tokens,
                                 int32_t hidden_size, float eps,
                                 float weight_offset, cudaStream_t stream);

// Copies selected rows from a [num_src, H] BF16 buffer into [num_dst, H].
Status launch_select_row_bf16(const __nv_bfloat16 *src,
                              const int32_t *d_row_idx, __nv_bfloat16 *dst,
                              int32_t hidden_size, cudaStream_t stream);

// Computes d_out[i] = max(0, d_num_accept[i] - 1) on device (Graph-safe).
Status launch_compute_accept_minus1(const int32_t *d_num_accept,
                                    int32_t *d_accept_minus1,
                                    int32_t batch_size, cudaStream_t stream);

// Fills `num_pkts` LocalTopKPacket structs with -inf sentinel values (for TP1).
Status launch_fill_empty_topk_packets(void *d_pkts, int32_t num_pkts,
                                      cudaStream_t stream);

// By-value device pointer pack for Graph-safe batched slot row gather (B<=4).
struct Qwen35RowPtrPack {
  const __nv_bfloat16 *ptrs[4] = {};
};

// Gathers strided int32 slices:
//   dst[b * count + j] = src[b * src_stride + offset + j]
Status launch_gather_strided_i32(const int32_t *src, int32_t *dst,
                                 int32_t batch_size, int32_t src_stride,
                                 int32_t offset, int32_t count,
                                 cudaStream_t stream);

// Gathers B per-slot [H] BF16 rows from separate pointers into contiguous
// dst [B, H].
Status launch_gather_slot_rows_bf16(const Qwen35RowPtrPack &src_ptrs,
                                    int32_t batch_size, __nv_bfloat16 *dst,
                                    int32_t hidden_size, cudaStream_t stream);

// Gathers strided BF16 row slices:
//   dst[(b * count_per_slot + j) * H ..] = src[(b * src_stride_rows + j) * H]
Status launch_gather_strided_rows_bf16(const __nv_bfloat16 *src,
                                       __nv_bfloat16 *dst, int32_t batch_size,
                                       int32_t src_stride_rows,
                                       int32_t count_per_slot,
                                       int32_t hidden_size,
                                       cudaStream_t stream);

} // namespace edgeng::models::qwen3_5
