#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "edgeng/kernels/types.h"
#include "edgeng/spi/types.h"

namespace edgeng::kernels {

// Core capability base for quantized dense linear, RMSNorm, and activation
// quantization. Every SM backend inherits from `LinearOpsBase<SmXXTraits>` and
// optionally inherits additional domain bases (`Nvfp4MoeOpsBase`, `GdnOpsBase`)
// depending on the operator families it supports.
//
// Concrete SM backends are marked `final` and returned directly by
// `dispatch_arch()`, enabling compile-time devirtualization (zero vtable
// overhead) while keeping natural C++ `override` checking and strong per-SM
// weight/activation types.
template <KernelTraits TraitsT> class LinearOpsBase {
public:
  using Traits = TraitsT;
  using LinearWeight = typename TraitsT::LinearWeight;
  using QuantAct = typename TraitsT::QuantAct;

  virtual ~LinearOpsBase() = default;

  static constexpr const char *arch_name() { return TraitsT::kName; }
  static constexpr int32_t sm_arch() { return TraitsT::kSm; }

  virtual LinearWeightFootprint weight_footprint(int32_t N,
                                                 int32_t K) const = 0;
  virtual size_t act_data_bytes(int32_t M, int32_t K) const = 0;
  virtual size_t act_scale_bytes(int32_t M, int32_t K) const = 0;

  virtual LinearWeight
  bind_weight(int32_t N, int32_t K, void *data, void *scales,
              const __nv_bfloat16 *bias = nullptr) const = 0;
  virtual QuantAct bind_act(void *data, void *scales) const = 0;
  virtual QuantAct slice_act_rows(const QuantAct &src, int32_t row_offset,
                                  int32_t dim) const = 0;

  virtual Status quantize_weight_rows(const __nv_bfloat16 *w_bf16,
                                      LinearWeight &dst, int32_t row_offset,
                                      int32_t chunk_n,
                                      cudaStream_t stream) const = 0;

  virtual Status quantize_fp8_weight_rows(const uint8_t *w_fp8_e4m3,
                                          float weight_scale, LinearWeight &dst,
                                          int32_t row_offset, int32_t chunk_n,
                                          cudaStream_t stream) const = 0;

  virtual Status slice_weight_rows(const LinearWeight &src, int32_t row_offset,
                                   int32_t num_rows,
                                   LinearWeight &out) const = 0;

  virtual Status quantize_act(const __nv_bfloat16 *src_bf16,
                              const QuantAct &dst, int32_t num_tokens,
                              int32_t dim, cudaStream_t stream) const = 0;

  virtual Status
  rmsnorm_quant(const __nv_bfloat16 *x_bf16, __nv_bfloat16 *residual_inout,
                const __nv_bfloat16 *norm_weight, const QuantAct &out,
                int32_t num_tokens, int32_t hidden_size, float eps,
                float rms_weight_offset, cudaStream_t stream) const = 0;

  virtual Status launch_linear(const QuantAct &x, __nv_bfloat16 *out_bf16,
                               const __nv_bfloat16 *residual_add, int32_t M,
                               const LinearWeight &weights,
                               const LinearWorkspace *ws,
                               cudaStream_t stream) const = 0;
};

} // namespace edgeng::kernels
