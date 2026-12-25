#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "edgeng/kernels/types.h"
#include "edgeng/spi/types.h"

namespace edgeng::kernels {

// Gated DeltaNet (GDN) configuration.
struct GdnConfig {
  int32_t num_k_heads = 8;
  int32_t num_v_heads = 16;
  int32_t head_dim = 128;
  int32_t conv_kernel_size = 4;
  float rms_norm_eps = 1e-6f;
  float l2_norm_eps = 1e-6f;
  float q_scale = 0.0883883476f;    // 1.0f / sqrt(128.0f)
  bool output_gate_sigmoid = false; // true for sigmoid, false for SiLU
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
  // T >= 32 when non-null).
  __nv_bfloat16 *chunk_w_bf16 = nullptr; // [max_T, H_v, D]
  __nv_bfloat16 *chunk_u_bf16 = nullptr; // [max_T, H_v, D]
  __nv_bfloat16 *chunk_l_bf16 = nullptr; // [ceil(max_T/32), H_v, 32, 32]
  float *chunk_g_f32 = nullptr;          // [max_T, H_v]
};

constexpr int32_t kGdnMaxBatch = 4;

// Batched multi-slot descriptor passed by value into fused B=1..4 kernels
// (100% CUDA Graph capture safe with zero extra H2D pointer tables).
struct GdnBatchSlots {
  int32_t batch_size = 0;
  __nv_bfloat16 *conv_state[kGdnMaxBatch] = {};
  __nv_bfloat16 *qkv_raw_save[kGdnMaxBatch] = {};
  float *state_s[kGdnMaxBatch] = {};
  float *q_f32[kGdnMaxBatch] = {};
  float *k_f32[kGdnMaxBatch] = {};
  float *v_f32[kGdnMaxBatch] = {};
  float *alpha_f32[kGdnMaxBatch] = {};
  float *beta_f32[kGdnMaxBatch] = {};
  float *o_f32[kGdnMaxBatch] = {};
};

// Per-layer device pointers for one batch slot used by fused multi-layer
// GDN commit (replaces 2*L per-layer commit launches with 2 fused launches).
struct GdnLayerCommitPointers {
  __nv_bfloat16 *conv_state = nullptr;
  const __nv_bfloat16 *qkv_raw_save = nullptr;
  float *state_s = nullptr;
  const float *k_f32 = nullptr;
  const float *v_f32 = nullptr;
  const float *alpha_f32 = nullptr;
  const float *beta_f32 = nullptr;
};

// Lightweight by-value descriptor (40 B) for Graph-safe multi-layer commit
// across B = 1..4 slots. Each slot_layers[b] is a device array of `num_layers`
// GdnLayerCommitPointers initialized once at engine startup.
struct GdnMultiLayerCommitDesc {
  int32_t batch_size = 0;
  int32_t num_layers = 0;
  const GdnLayerCommitPointers *slot_layers[kGdnMaxBatch] = {};
};

// Optional capability base for Gated DeltaNet (GDN) hybrid linear attention.
template <KernelTraits TraitsT> class GdnOpsBase {
public:
  virtual ~GdnOpsBase() = default;

  virtual Status gdn_conv_l2norm_gates(
      const __nv_bfloat16 *qkv_raw, const __nv_bfloat16 *a_raw,
      const __nv_bfloat16 *b_raw, __nv_bfloat16 *conv_state,
      const __nv_bfloat16 *conv_w, const __nv_bfloat16 *conv_bias,
      const float *A_log, const __nv_bfloat16 *dt_bias, GdnWorkspace &ws,
      int32_t num_tokens, const int32_t *d_commit_steps, bool update_conv_state,
      const GdnConfig &cfg, cudaStream_t stream) const = 0;

  virtual Status gdn_commit_conv_state(const __nv_bfloat16 *qkv_raw,
                                       __nv_bfloat16 *conv_state,
                                       const int32_t *d_num_accept,
                                       const GdnConfig &cfg,
                                       cudaStream_t stream) const = 0;

  virtual Status gdn_recurrence(const GdnWorkspace &ws, float *state_s,
                                int32_t num_tokens, const int32_t *d_num_steps,
                                bool write_state, bool write_output,
                                const GdnConfig &cfg,
                                cudaStream_t stream) const = 0;

  virtual Status
  gdn_rmsnorm_gated_quant(const float *o_f32, const __nv_bfloat16 *z_bf16,
                          const __nv_bfloat16 *norm_weight,
                          const typename TraitsT::QuantAct *out_quant,
                          __nv_bfloat16 *out_bf16, int32_t num_tokens,
                          const GdnConfig &cfg, cudaStream_t stream) const = 0;

  virtual Status gdn_conv_l2norm_gates_batch(
      const __nv_bfloat16 *qkv_raw_packed, const __nv_bfloat16 *a_raw_packed,
      const __nv_bfloat16 *b_raw_packed, const GdnBatchSlots &slots,
      const __nv_bfloat16 *conv_w, const __nv_bfloat16 *conv_bias,
      const float *A_log, const __nv_bfloat16 *dt_bias, int32_t tokens_per_slot,
      const int32_t *d_commit_steps_arr, bool update_conv_state,
      const GdnConfig &cfg, cudaStream_t stream) const = 0;

  virtual Status gdn_commit_conv_state_batch(const GdnBatchSlots &slots,
                                             const int32_t *d_num_accept_arr,
                                             const GdnConfig &cfg,
                                             cudaStream_t stream) const = 0;

  virtual Status gdn_recurrence_batch(const GdnBatchSlots &slots,
                                      int32_t tokens_per_slot,
                                      const int32_t *d_num_steps_arr,
                                      bool write_state, bool write_output,
                                      const GdnConfig &cfg,
                                      cudaStream_t stream) const = 0;

  virtual Status gdn_commit_layers_batch(const GdnMultiLayerCommitDesc &desc,
                                         int32_t tokens_per_slot,
                                         const int32_t *d_num_accept_arr,
                                         const GdnConfig &cfg,
                                         cudaStream_t stream) const = 0;
};

} // namespace edgeng::kernels
