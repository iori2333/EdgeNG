#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "edgeng/kernels/backend.h"
#include "edgeng/kernels/gdn.h"
#include "edgeng/kernels/moe.h"

namespace edgeng::kernels {

// sm_86 strongly-typed W8A8 INT8 traits (strictly confined to sm_86).
struct Sm86Traits {
  static constexpr int32_t kSm = 86;
  static constexpr const char *kName = "sm86";

  struct LinearWeight {
    int32_t out_features = 0;
    int32_t in_features = 0;
    int8_t *weight = nullptr;
    float *w_scales = nullptr;
    const __nv_bfloat16 *bias = nullptr;
  };

  struct QuantAct {
    int8_t *data = nullptr;
    float *scales = nullptr;
    bool is_valid() const { return data != nullptr && scales != nullptr; }
  };
};
static_assert(KernelTraits<Sm86Traits>);

// Concrete `final` sm_86 kernel backend composing the capability bases it
// implements (devirtualized to direct static calls).
class Sm86KernelBackend final : public LinearOpsBase<Sm86Traits>,
                                public Nvfp4MoeOpsBase<Sm86Traits>,
                                public GdnOpsBase<Sm86Traits> {
public:
  // --- Quantized Dense Linear & RMSNorm/Quantization ---
  LinearWeightFootprint weight_footprint(int32_t N, int32_t K) const override;
  size_t act_data_bytes(int32_t M, int32_t K) const override;
  size_t act_scale_bytes(int32_t M, int32_t K) const override;

  LinearWeight bind_weight(int32_t N, int32_t K, void *data, void *scales,
                           const __nv_bfloat16 *bias = nullptr) const override {
    return LinearWeight{N, K, static_cast<int8_t *>(data),
                        static_cast<float *>(scales), bias};
  }

  QuantAct bind_act(void *data, void *scales) const override {
    return QuantAct{static_cast<int8_t *>(data), static_cast<float *>(scales)};
  }

  QuantAct slice_act_rows(const QuantAct &src, int32_t row_offset,
                          int32_t dim) const override {
    return QuantAct{
        src.data ? (src.data + static_cast<size_t>(row_offset) * dim) : nullptr,
        src.scales ? (src.scales + row_offset) : nullptr};
  }

  Status quantize_weight_rows(const __nv_bfloat16 *w_bf16, LinearWeight &dst,
                              int32_t row_offset, int32_t chunk_n,
                              cudaStream_t stream) const override;

  Status slice_weight_rows(const LinearWeight &src, int32_t row_offset,
                           int32_t num_rows, LinearWeight &out) const override;

  Status quantize_act(const __nv_bfloat16 *src_bf16, const QuantAct &dst,
                      int32_t num_tokens, int32_t dim,
                      cudaStream_t stream) const override;

  Status rmsnorm_quant(const __nv_bfloat16 *x_bf16,
                       __nv_bfloat16 *residual_inout,
                       const __nv_bfloat16 *norm_weight, const QuantAct &out,
                       int32_t num_tokens, int32_t hidden_size, float eps,
                       float rms_weight_offset,
                       cudaStream_t stream) const override;

  Status launch_linear(const QuantAct &x, __nv_bfloat16 *out_bf16,
                       const __nv_bfloat16 *residual_add, int32_t M,
                       const LinearWeight &weights, const LinearWorkspace *ws,
                       cudaStream_t stream) const override;

  // --- NVFP4 Fused MoE & Router ---
  Status repack_nvfp4_gate_up(
      const uint8_t *raw_gate_u8, const uint8_t *raw_gate_scales,
      const uint8_t *raw_up_u8, const uint8_t *raw_up_scales,
      void *out_w_repacked, void *out_s_repacked, int32_t num_local_experts,
      int32_t intermediate_size, int32_t hidden_size, Nvfp4ComputeMode mode,
      cudaStream_t stream) const override;

  Status repack_nvfp4_down(const uint8_t *raw_down_u8,
                           const uint8_t *raw_down_scales, void *out_w_repacked,
                           void *out_s_repacked, int32_t num_local_experts,
                           int32_t hidden_size, int32_t intermediate_size,
                           Nvfp4ComputeMode mode,
                           cudaStream_t stream) const override;

  Status launch_nvfp4_moe_ffn(const __nv_bfloat16 *x_bf16,
                              __nv_bfloat16 *out_bf16, int32_t num_tokens,
                              int32_t total_local_assignments,
                              const Nvfp4MoeWeights &weights, MoeWs &ws,
                              Nvfp4ComputeMode mode,
                              cudaStream_t stream) const override;

  Status router_slice_permute(
      const __nv_bfloat16 *x_bf16, const __nv_bfloat16 *router_w,
      int32_t num_tokens, int32_t hidden_size, int32_t num_total_experts,
      int32_t expert_begin, int32_t expert_count, bool renormalize_topk,
      int32_t *expert_offsets_out, int32_t *permuted_tok_ids_out,
      float *permuted_weights_out, int32_t *d_total_local_assignments,
      RouterPermuteWorkspace &ws, cudaStream_t stream) const override;

  // --- Gated DeltaNet (GDN) ---
  Status gdn_conv_l2norm_gates(
      const __nv_bfloat16 *qkv_raw, const __nv_bfloat16 *a_raw,
      const __nv_bfloat16 *b_raw, __nv_bfloat16 *conv_state,
      const __nv_bfloat16 *conv_w, const __nv_bfloat16 *conv_bias,
      const float *A_log, const __nv_bfloat16 *dt_bias, GdnWorkspace &ws,
      int32_t num_tokens, const int32_t *d_commit_steps, bool update_conv_state,
      const GdnConfig &cfg, cudaStream_t stream) const override;

  Status gdn_commit_conv_state(const __nv_bfloat16 *qkv_raw,
                               __nv_bfloat16 *conv_state,
                               const int32_t *d_num_accept,
                               const GdnConfig &cfg,
                               cudaStream_t stream) const override;

  Status gdn_recurrence(const GdnWorkspace &ws, float *state_s,
                        int32_t num_tokens, const int32_t *d_num_steps,
                        bool write_state, bool write_output,
                        const GdnConfig &cfg,
                        cudaStream_t stream) const override;

  Status gdn_rmsnorm_gated_quant(const float *o_f32,
                                 const __nv_bfloat16 *z_bf16,
                                 const __nv_bfloat16 *norm_weight,
                                 const QuantAct *out_quant,
                                 __nv_bfloat16 *out_bf16, int32_t num_tokens,
                                 const GdnConfig &cfg,
                                 cudaStream_t stream) const override;

  Status gdn_conv_l2norm_gates_batch(
      const __nv_bfloat16 *qkv_raw_packed, const __nv_bfloat16 *a_raw_packed,
      const __nv_bfloat16 *b_raw_packed, const GdnBatchSlots &slots,
      const __nv_bfloat16 *conv_w, const __nv_bfloat16 *conv_bias,
      const float *A_log, const __nv_bfloat16 *dt_bias, int32_t tokens_per_slot,
      const int32_t *d_commit_steps_arr, bool update_conv_state,
      const GdnConfig &cfg, cudaStream_t stream) const override;

  Status gdn_commit_conv_state_batch(const GdnBatchSlots &slots,
                                     const int32_t *d_num_accept_arr,
                                     const GdnConfig &cfg,
                                     cudaStream_t stream) const override;

  Status gdn_recurrence_batch(const GdnBatchSlots &slots,
                              int32_t tokens_per_slot,
                              const int32_t *d_num_steps_arr, bool write_state,
                              bool write_output, const GdnConfig &cfg,
                              cudaStream_t stream) const override;
};

} // namespace edgeng::kernels
