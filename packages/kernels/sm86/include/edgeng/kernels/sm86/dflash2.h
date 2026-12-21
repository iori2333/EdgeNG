#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "edgeng/kernels/sm86/mhc_router_sample.h"
#include "edgeng/spi/types.h"

namespace edgeng::kernels::sm86 {

constexpr int32_t kDFlash2MaxTopK = 16;
constexpr int32_t kDFlash2MaxBlockSize = 8;
constexpr int32_t kDFlash2AttnSplits = 32;

// Static device scratch for DFlash2 kernels (Graph-safe, zero dynamic alloc).
struct DFlash2Workspace {
  // Split-K sliding-window attention partials:
  // [max_B * max_block_size * max_H_q_l * kDFlash2AttnSplits]
  float *attn_part_m = nullptr;
  float *attn_part_l = nullptr;
  // [max_B * max_block_size * max_H_q_l * kDFlash2AttnSplits * D]
  float *attn_part_o = nullptr;

  // Selector intermediate buffers:
  // [max_B * (max_block_size - 1) * kDFlash2MaxTopK]
  int32_t *cand_ids = nullptr;
  float *unary_logits = nullptr;
  // [max_B * (max_block_size - 1) * kDFlash2MaxTopK] realized path proposal
  // distributions q_rows[b, e, c] for unbiased speculative rejection sampling.
  float *q_rows = nullptr;
  // [max_B * (max_block_size - 1) * kDFlash2MaxTopK * kDFlash2MaxTopK]
  float *edge_scores = nullptr;
};

// Copies a target layer's [T, H] mixed hidden state into slot `tap_idx` of
// `[T, num_taps * H]` (row-major per-token concatenation of target taps).
Status launch_dflash2_pack_aux_tap(const __nv_bfloat16 *src,
                                   __nv_bfloat16 *dst_concat,
                                   int32_t num_tokens, int32_t tap_idx,
                                   int32_t num_taps, int32_t hidden_size,
                                   cudaStream_t stream);

// Prepares `[B * block_size, H]` BF16 input embeddings directly on GPU from
// pinned Host UVA `embed_tokens [V, H]`:
//   slot 0 of each request b -> embed_tokens[d_anchor_tokens[b]]
//   slots 1..block_size-1    -> embed_tokens[mask_token_id]
Status launch_dflash2_prepare_block_embeds(
    const __nv_bfloat16 *embed_table_uva, const int32_t *d_anchor_tokens,
    int32_t mask_token_id, int32_t batch_size, int32_t block_size,
    int32_t hidden_size, __nv_bfloat16 *out_embeds, cudaStream_t stream);

// Standard BF16 RMSNorm (weight without +1 offset), optionally fused with
// in-place residual add and/or dynamic per-token symmetric INT8 quantization:
//   if (residual_inout != nullptr):
//     h = x + residual_inout; residual_inout = h; y = RMSNorm(h, weight)
//   else:
//     y = RMSNorm(x, weight)
// `out_bf16` and (`out_int8`, `out_scales`) are independently optional.
Status
launch_dflash2_rmsnorm(const __nv_bfloat16 *x, __nv_bfloat16 *residual_inout,
                       const __nv_bfloat16 *weight, __nv_bfloat16 *out_bf16,
                       int8_t *out_int8, float *out_scales, int32_t num_tokens,
                       int32_t hidden_size, float eps, cudaStream_t stream);

// Dynamic per-token symmetric INT8 quantization of arbitrary BF16 rows [T, K]
// (K must be a multiple of 8).
Status launch_dflash2_quant_int8(const __nv_bfloat16 *x_bf16, int8_t *out_int8,
                                 float *out_scales, int32_t num_tokens,
                                 int32_t dim, cudaStream_t stream);

// Fused SwiGLU on concatenated `[T, 2 * I]` (`gate` = first I, `up` = second I)
// -> `SiLU(gate) * up` as BF16 and/or dynamic per-token INT8.
Status launch_dflash2_swiglu(const __nv_bfloat16 *gate_up,
                             __nv_bfloat16 *out_bf16, int8_t *out_int8,
                             float *out_scales, int32_t num_tokens,
                             int32_t intermediate_size, cudaStream_t stream);

// Grouped dynamic 2-tap causal depthwise convolution within each `block_size`
// segment (matching DFlash2 `DFlashGroupedConv` bit-for-bit in FP32):
//   delta_all:   [T, 2, taps, num_groups] (raw kernel_projection output)
//   base_kernel: [2, taps, H]
//   side:        0 = prepare (pre-sublayer), 1 = finish (post-sublayer)
// Optionally fuses (when side == 1 and residual_inout != nullptr && norm_w !=
// nullptr):
//   residual_inout += conv_out; out_bf16 = RMSNorm(residual_inout, norm_w)
// Also optionally outputs dynamic per-token INT8 (`out_int8`, `out_scales`).
struct DFlash2GroupedConvArgs {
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
  int8_t *out_int8 = nullptr;
  float *out_scales = nullptr;
};

Status launch_dflash2_grouped_conv(const DFlash2GroupedConvArgs &args,
                                   cudaStream_t stream);

// Context K/V materialization into a single slot's sliding-window BF16 ring
// buffer `[ring_cap, H_kv_l, D]` (power-of-two `ring_cap`, e.g., 2048).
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

Status launch_dflash2_context_kv_write(const DFlash2ContextKvWriteArgs &args,
                                       cudaStream_t stream);

// Batched multi-slot context K/V write (B slots, each `stride_tokens` rows in
// `kv_in`, writing `d_num_valid[b]` tokens starting at `d_pos_starts[b]`).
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

Status launch_dflash2_context_kv_write_batch(
    const DFlash2ContextKvWriteBatchArgs &args, cudaStream_t stream);

// Splits fused QKV `[B * block_size, (H_q_l + 2 * H_kv_l) * D]` into
// contiguous Q/K/V with standard per-head Q/K RMSNorm and full NeoX RoPE.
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

Status launch_dflash2_qk_norm_rope(const DFlash2QkNormRopeArgs &args,
                                   cudaStream_t stream);

// Causal sliding-window GQA for DFlash2 draft block (`D = 128`, `window =
// 2048`). 100% CUDA Graph safe (reads `d_prefix_lens` on device).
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

Status launch_dflash2_sliding_attn(const DFlash2SlidingAttnArgs &args,
                                   cudaStream_t stream);

// Fused DFlash2 Candidate Selector: TP2 Top-K merge -> Host UVA codebook edge
// scoring -> greedy/stochastic walk with optional device temperature override.
struct DFlash2SelectorArgs {
  const LocalTopKPacket *pkt_rank0 = nullptr;
  const LocalTopKPacket *pkt_rank1 = nullptr;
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

Status launch_dflash2_selector_merge_score_walk(const DFlash2SelectorArgs &args,
                                                cudaStream_t stream);

} // namespace edgeng::kernels::sm86
