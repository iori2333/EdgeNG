#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "edgeng/spi/types.h"

namespace edgeng::kernels::sm86 {

// Gated DeltaNet (GDN) configuration matching Qwen4-35B-A3B (TP2 or full):
//   Full: num_k_heads = 16, num_v_heads = 32, head_dim = 128, conv_k = 4
//   TP2:  num_k_heads =  8, num_v_heads = 16, head_dim = 128, conv_k = 4
struct GdnConfig {
  int32_t num_k_heads = 8;
  int32_t num_v_heads = 16;
  int32_t head_dim = 128;
  int32_t conv_kernel_size = 4;
  float rms_norm_eps = 1e-6f;
  float l2_norm_eps = 1e-6f;
  float q_scale = 0.0883883476f;    // 1.0f / sqrt(128.0f)
  bool output_gate_sigmoid = false; // true for Qwen4 (sigmoid), false for SiLU
  bool force_fp32_verify = false;   // true to force FP32 recurrence in Verify
  int32_t qkv_row_stride = 0;       // 0 -> tightly packed (2*H_k + H_v)*D
  int32_t z_row_stride = 0;         // 0 -> tightly packed H_v*D
  int32_t ab_row_stride = 0;        // 0 -> tightly packed H_v
};

// Device workspace for intermediate GDN tensors (static address, Graph-safe).
struct GdnWorkspace {
  float *q_f32 = nullptr;     // [max_T, H_k, D]
  float *k_f32 = nullptr;     // [max_T, H_k, D]
  float *v_f32 = nullptr;     // [max_T, H_v, D]
  float *alpha_f32 = nullptr; // [max_T, H_v]
  float *beta_f32 = nullptr;  // [max_T, H_v]
  float *o_f32 = nullptr;     // [max_T, H_v, D]

  // Optional Chunk-32 WY Prefill scratch (enables Tensor Core prefill for
  // T >= 32 when non-null; ~4.5 MB for T=512, reused across all 30 layers):
  __nv_bfloat16 *chunk_w_bf16 = nullptr; // [max_T, H_v, D]
  __nv_bfloat16 *chunk_u_bf16 = nullptr; // [max_T, H_v, D]
  __nv_bfloat16 *chunk_l_bf16 = nullptr; // [ceil(max_T/32), H_v, 32, 32]
  float *chunk_g_f32 = nullptr; // [max_T, H_v] (intra-chunk cumsum log a)
};

// Stage 1: Fused Causal Conv1D (k=4) + SiLU + L2Norm(Q, K) + Alpha/Beta Gate.
//   qkv_raw:    [T, D_qkv] BF16 (D_qkv = (2 * H_k + H_v) * D)
//   a_raw:      [T, H_v] BF16
//   b_raw:      [T, H_v] BF16
//   conv_state: [D_qkv, 3] BF16 (in/out; updated iff update_conv_state == true)
//   conv_w:     [D_qkv, 4] BF16
//   conv_bias:  [D_qkv] BF16 (nullable)
//   A_log:      [H_v] FP32
//   dt_bias:    [H_v] BF16
// If `d_commit_steps != nullptr` and `update_conv_state == true`, updates
// conv_state using `*d_commit_steps` tokens (Graph-safe MTP Fast Commit).
Status launch_gdn_conv_l2norm_gates(
    const __nv_bfloat16 *qkv_raw, const __nv_bfloat16 *a_raw,
    const __nv_bfloat16 *b_raw, __nv_bfloat16 *conv_state,
    const __nv_bfloat16 *conv_w, const __nv_bfloat16 *conv_bias,
    const float *A_log, const __nv_bfloat16 *dt_bias, GdnWorkspace &ws,
    int32_t num_tokens, const int32_t *d_commit_steps, bool update_conv_state,
    const GdnConfig &cfg, cudaStream_t stream);

// Lightweight Graph-safe conv_state commit after MTP rejection sampling.
// Shifts `conv_state [D_qkv, 3]` forward by `*d_num_accept` tokens from
// `qkv_raw [max_W, D_qkv]`.
Status launch_gdn_commit_conv_state(const __nv_bfloat16 *qkv_raw,
                                    __nv_bfloat16 *conv_state,
                                    const int32_t *d_num_accept,
                                    const GdnConfig &cfg, cudaStream_t stream);

// Stage 2: Register-Resident Fused GDN Delta-Rule Recurrence.
//   state_s: [H_v, D_v, D_k] FP32 (v-row major, 1.0 MB/layer under TP2).
//   write_state:
//     - false: Read-Only Verify (MTP K=1..7, cuts state bandwidth in HALF!)
//     - true:  Decode / Prefill / Fast Commit (writes updated state back).
//   d_num_steps: optional device pointer overriding `num_tokens` for Graph-safe
//                MTP Fast Commit (when set, runs min(*d_num_steps, num_tokens)
//                steps and skips writing ws.o_f32 if `write_output == false`).
Status launch_gdn_recurrence(const GdnWorkspace &ws, float *state_s,
                             int32_t num_tokens, const int32_t *d_num_steps,
                             bool write_state, bool write_output,
                             const GdnConfig &cfg, cudaStream_t stream);

// Stage 3: Fused Per-Head RMSNorm(o) * SiLU(z) + Dynamic Per-Token INT8 Quant.
//   o_f32:       [T, H_v, D] FP32
//   z_bf16:      [T, H_v, D] BF16
//   norm_weight: [D] BF16
//   out_int8:    [T, H_v * D] INT8 (nullable if only out_bf16 is desired)
//   out_scales:  [T] FP32 (required when out_int8 != nullptr)
//   out_bf16:    [T, H_v * D] BF16 (nullable if only out_int8 is desired)
Status launch_gdn_rmsnorm_gated_quant(const float *o_f32,
                                      const __nv_bfloat16 *z_bf16,
                                      const __nv_bfloat16 *norm_weight,
                                      int8_t *out_int8, float *out_scales,
                                      __nv_bfloat16 *out_bf16,
                                      int32_t num_tokens, const GdnConfig &cfg,
                                      cudaStream_t stream);

} // namespace edgeng::kernels::sm86
