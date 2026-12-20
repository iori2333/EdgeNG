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
Status launch_dflash2_grouped_conv(
    const __nv_bfloat16 *x, const __nv_bfloat16 *delta_all,
    const __nv_bfloat16 *base_kernel, int32_t side, int32_t num_tokens,
    int32_t hidden_size, int32_t block_size, int32_t taps, int32_t group_size,
    __nv_bfloat16 *residual_inout, const __nv_bfloat16 *norm_w, float eps,
    __nv_bfloat16 *out_bf16, int8_t *out_int8, float *out_scales,
    cudaStream_t stream);

// Context K/V materialization into a single slot's sliding-window BF16 ring
// buffer `[ring_cap, H_kv_l, D]` (power-of-two `ring_cap`, e.g., 2048):
//   1. Applies standard per-head RMSNorm to K (`k_norm_w`, `eps`)
//   2. Applies full NeoX RoPE (`D = 128`, `rope_theta`) at `pos = pos_start +
//   t`
//   3. Writes K and V to ring slot `(pos & (ring_cap - 1))`
// Graph-safe device overrides:
//   - If `d_pos_start != nullptr`, reads `pos_start` from device memory.
//   - If `d_num_valid != nullptr`, masks writes to `t < *d_num_valid`.
Status launch_dflash2_context_kv_write(
    const __nv_bfloat16 *kv_in, const __nv_bfloat16 *k_norm_w,
    __nv_bfloat16 *k_ring, __nv_bfloat16 *v_ring, int32_t num_tokens,
    int32_t h_kv_l, int32_t head_dim, int32_t ring_cap, int32_t pos_start_host,
    const int32_t *d_pos_start, const int32_t *d_num_valid, float eps,
    float rope_theta, cudaStream_t stream);

// Batched multi-slot context K/V write (B slots, each `stride_tokens` rows in
// `kv_in`, writing `d_num_valid[b]` tokens starting at `d_pos_starts[b]` into
// `k_rings[b]` / `v_rings[b]`).
Status launch_dflash2_context_kv_write_batch(
    const __nv_bfloat16 *kv_in, const __nv_bfloat16 *k_norm_w,
    __nv_bfloat16 *const *d_k_rings, __nv_bfloat16 *const *d_v_rings,
    const int32_t *d_pos_starts, const int32_t *d_num_valid, int32_t batch_size,
    int32_t stride_tokens, int32_t h_kv_l, int32_t head_dim, int32_t ring_cap,
    float eps, float rope_theta, cudaStream_t stream);

// Splits fused QKV `[B * block_size, (H_q_l + 2 * H_kv_l) * D]` into
// contiguous `q_out [B * block_size, H_q_l, D]`, `k_out [B * block_size,
// H_kv_l, D]`, `v_out [B * block_size, H_kv_l, D]` with standard per-head
// Q/K RMSNorm and full NeoX RoPE at `pos = d_prefix_lens[b] + j`.
Status launch_dflash2_qk_norm_rope(
    const __nv_bfloat16 *qkv_in, const __nv_bfloat16 *q_norm_w,
    const __nv_bfloat16 *k_norm_w, const int32_t *d_prefix_lens,
    int32_t batch_size, int32_t block_size, int32_t h_q_l, int32_t h_kv_l,
    int32_t head_dim, float eps, float rope_theta, __nv_bfloat16 *q_out,
    __nv_bfloat16 *k_out, __nv_bfloat16 *v_out, cudaStream_t stream);

// Causal sliding-window GQA for DFlash2 draft block (`D = 128`, `window =
// 2048`):
//   Query `(b, j)` at `pos_q = d_prefix_lens[b] + j` attends causally to:
//     1. Context ring KV `p in [max(0, pos_q - (window - 1)), prefix_len - 1]`
//        stored at `p & (ring_cap - 1)` in `d_k_rings[b] / d_v_rings[b]`
//     2. Ephemeral in-block KV `k_blk[b, 0..j]`, `v_blk[b, 0..j]`.
// 100% CUDA Graph safe (reads `d_prefix_lens` on device; single graph covers
// all sequence lengths).
Status launch_dflash2_sliding_attn(
    const __nv_bfloat16 *q_blk, const __nv_bfloat16 *k_blk,
    const __nv_bfloat16 *v_blk, __nv_bfloat16 *const *d_k_rings,
    __nv_bfloat16 *const *d_v_rings, const int32_t *d_prefix_lens,
    int32_t batch_size, int32_t block_size, int32_t h_q_l, int32_t h_kv_l,
    int32_t head_dim, int32_t window_size, int32_t ring_cap,
    DFlash2Workspace &ws, __nv_bfloat16 *attn_out, cudaStream_t stream);

// Fused DFlash2 Candidate Selector:
//   1. Merges TP2 `pkt_rank0` + `pkt_rank1` (`[B * gamma]`) -> global Top-K
//      (`top_k <= 16`) `(cand_ids, unary_logits)` with optional
//      `output_multiplier`.
//   2. Scores `K x K` adjacent transitions reading `predecessor_codebook` and
//      `successor_codebook` (`[V, rank]`, BF16 — GPU or pinned Host UVA) ONCE
//      per candidate row into SMEM:
//        score[b, e, p, c] = unary[b, e, c]
//                          + dot(A[pred(b,e,p)] * h_sel[b, e], B[cand(b,e,c)])
//   3. Runs exact `selector_walk` (greedy if `temp <= 0`, else
//      temperature-scaled softmax sampling with `rand_u [B, gamma]`):
//      writes `draft_tokens_out [B * gamma]`, `draft_probs_out [B * gamma]`,
//      and (when `ws.q_rows != nullptr`) full realized `q_rows [B * gamma, K]`.
//      When `d_temperatures != nullptr`, reads per-batch-item temperature on
//      device so a single captured CUDA Graph serves both greedy and T > 0.
Status launch_dflash2_selector_merge_score_walk(
    const LocalTopKPacket *pkt_rank0, const LocalTopKPacket *pkt_rank1,
    const __nv_bfloat16 *h_sel, const int32_t *d_anchor_tokens,
    const __nv_bfloat16 *predecessor_codebook,
    const __nv_bfloat16 *successor_codebook, const float *d_rand_u,
    int32_t batch_size, int32_t gamma, int32_t selector_rank, int32_t top_k,
    float output_multiplier, float temperature, DFlash2Workspace &ws,
    int32_t *draft_tokens_out, float *draft_probs_out, cudaStream_t stream,
    const float *d_temperatures = nullptr);

} // namespace edgeng::kernels::sm86
