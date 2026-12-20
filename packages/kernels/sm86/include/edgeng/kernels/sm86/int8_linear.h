#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "edgeng/spi/types.h"

namespace edgeng::kernels::sm86 {

// Plain row-major Per-Channel Symmetric INT8 linear weight view.
// Shared across small-M DP4A / MMA kernels (M <= 8) and large-M
// mma.m16n8k32 INT8 Tensor Core GEMM (M > 8) with zero duplicate storage.
struct Sm86Int8LinearWeights {
  int32_t out_features = 0; // N (must be multiple of 16)
  int32_t in_features = 0;  // K (must be multiple of 64)

  int8_t *weight = nullptr;  // [N, K] row-major symmetric INT8
  float *w_scales = nullptr; // [N] per-output-channel FP32 dequant scales
  const __nv_bfloat16 *bias = nullptr; // optional [N] BF16 bias (nullable)
};

// Scratch workspace for Split-K small-M GEMV (static address, Graph-safe).
// Each split uses M * N floats. The dispatcher caps the number of splits
// by available capacity. The two mHC projections do not use this scratch.
struct Int8LinearWorkspace {
  float *splitk_acc = nullptr;
  size_t splitk_acc_elems = 0;
};

// Load-time On-the-Fly Per-Channel Symmetric INT8 quantization:
//   w_bf16 [N, K] -> w_int8 [N, K] + w_scales [N] (max(|row|) / 127.0f).
Status quantize_bf16_weights_per_channel_int8(const __nv_bfloat16 *w_bf16,
                                              int8_t *w_int8, float *w_scales,
                                              int32_t N, int32_t K,
                                              cudaStream_t stream);

// Fused RMSNorm (+ optional Residual Add) + Dynamic Per-Token INT8
// Quantization. If `residual_inout != nullptr`:
//   h = x_bf16 + residual_inout; residual_inout = h; x_norm = RMSNorm(h, gamma)
// Else:
//   x_norm = RMSNorm(x_bf16, gamma)
// Writes quantized `out_int8 [M, H]` and `out_scales [M]` in a single pass.
// `rms_weight_offset`: set to 1.0f for Gemma/Qwen4 `(1 + weight)` RMSNorm,
//                      or 0.0f for standard `weight` RMSNorm.
Status fused_rmsnorm_quant_int8(const __nv_bfloat16 *x_bf16,
                                __nv_bfloat16 *residual_inout,
                                const __nv_bfloat16 *norm_weight,
                                int8_t *out_int8, float *out_scales,
                                int32_t num_tokens, int32_t hidden_size,
                                float eps, float rms_weight_offset,
                                cudaStream_t stream);

// W8A8 INT8 Linear:
//   out_bf16 [M, N] = (x_int8 * x_scales) @ (W_int8 * w_scales)^T
//                     [+ bias] [+ residual_add]
// Automatically dispatches:
//   - M <= 8:  DP4A GEMV or register-only INT8 MMA for mHC Up
//   - M >  8:  Multi-stage cp.async + ldmatrix + mma.m16n8k32 INT8 TC GEMM
// 100% CUDA Graph capturable (zero dynamic allocations, zero host sync).
Status launch_int8_linear(const int8_t *x_int8, const float *x_scales,
                          __nv_bfloat16 *out_bf16,
                          const __nv_bfloat16 *residual_add, int32_t M,
                          const Sm86Int8LinearWeights &weights,
                          const Int8LinearWorkspace *ws, cudaStream_t stream);

// Fused SiLU(x_bf16 * pre_scale) -> per-token INT8 quant in SMEM -> K=256 MMA
// projection for small-batch decode/verify (M <= 8, K == 256, N % 128 == 0).
// Eliminates global down_int8 materialization and the separate activation
// kernel launch.
Status launch_int8_shortk_silu_linear(const __nv_bfloat16 *x_bf16,
                                      float pre_scale, __nv_bfloat16 *out_bf16,
                                      int32_t M,
                                      const Sm86Int8LinearWeights &weights,
                                      cudaStream_t stream);

// Scratch for W8A8 mHC, allocated once per stream (max_tokens >= num_tokens).
struct Sm86MhcWorkspace {
  int8_t *norm_int8 = nullptr;        // [max_tokens, 8192]
  float *norm_scales = nullptr;       // [max_tokens]
  __nv_bfloat16 *down_bf16 = nullptr; // [max_tokens, 256]
};

// W8A8 hyper-connection for H=2048, four streams and rank 256.
// Normalize x_hc with (norm_weight + weight_offset), project down and up,
// add the result in place, and copy stream zero to sub_in. The four
// injection coefficients use the unquantized normalized input.
// Supports both Decode/Verify (num_tokens <= 8) and Prefill (num_tokens > 8).
Status launch_mhc_int8_pre_mix(
    __nv_bfloat16 *x_hc, const __nv_bfloat16 *norm_weight,
    const __nv_bfloat16 *block_inject_w, const Sm86Int8LinearWeights &down,
    const Sm86Int8LinearWeights &up, __nv_bfloat16 *sub_in, float *alpha_inj,
    int32_t num_tokens, float eps, float weight_offset,
    const Sm86MhcWorkspace &ws, cudaStream_t stream);

// Cross-sublayer fused PostInject(sublayer i) + PreMix(sublayer i+1) for
// H=2048, four streams and rank 256.
// Combines sub_out (+ optional peer_out + optional sigmoid(shared_gate_logit) *
// shared_out), injects into x_hc_in using prev_alpha_inj, writes the updated
// residual streams to x_hc_out (in-place when x_hc_out == x_hc_in, or
// ping-pong when x_hc_out != x_hc_in for 5-CTA parallel norm/inject at M <= 8),
// and runs sublayer i+1 W8A8 PreMix (norm+quant+next_alpha_inj, down, up+add,
// stream-0 copy to next_sub_in). Supports both Decode/Verify (M <= 8) and
// Prefill (M > 8).
Status launch_mhc_post_inject_and_pre_mix(
    const __nv_bfloat16 *x_hc_in, __nv_bfloat16 *x_hc_out,
    const __nv_bfloat16 *sub_out, const __nv_bfloat16 *peer_out,
    const __nv_bfloat16 *shared_out, const float *shared_gate_logit,
    const float *prev_alpha_inj, const __nv_bfloat16 *next_norm_weight,
    const __nv_bfloat16 *next_block_inject_w,
    const Sm86Int8LinearWeights &next_down,
    const Sm86Int8LinearWeights &next_up, __nv_bfloat16 *next_sub_in,
    float *next_alpha_inj, int32_t num_tokens, float eps, float weight_offset,
    const Sm86MhcWorkspace &ws, cudaStream_t stream);

} // namespace edgeng::kernels::sm86
