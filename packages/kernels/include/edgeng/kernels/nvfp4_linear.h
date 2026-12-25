#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "edgeng/kernels/types.h"
#include "edgeng/spi/types.h"

namespace edgeng::kernels {

struct Nvfp4LinearFootprint {
  size_t data_bytes = 0;
  size_t scale_bytes = 0;
};

// Repacked dense NVFP4 weight matrix (layout owned by active SM backend).
struct Nvfp4LinearWeight {
  int32_t out_features = 0;
  int32_t in_features = 0;
  void *w_data = nullptr;
  void *w_scales = nullptr;
  float global_scale = 1.0f;

  bool is_valid() const { return w_data != nullptr && w_scales != nullptr; }
};

// Repacked paired NVFP4 gate/up projection weights for fused SwiGLU MLP.
struct Nvfp4GateUpWeight {
  int32_t intermediate_size = 0;
  int32_t hidden_size = 0;
  void *w_data = nullptr;   // stacked [2 * inter, K/2]
  void *w_scales = nullptr; // stacked [2 * inter, K/16]
  float gate_global_scale = 1.0f;
  float up_global_scale = 1.0f;

  bool is_valid() const { return w_data != nullptr && w_scales != nullptr; }
};

// Static Graph-safe workspace for dense NVFP4 linear and fused SwiGLU.
struct Nvfp4LinearWorkspace {
  __nv_bfloat16 *inter_bf16 = nullptr; // [max_M, max_inter]
  size_t inter_bf16_elems = 0;
  float *splitk_acc = nullptr;
  size_t splitk_acc_elems = 0;
};

// Optional capability base for dense NVFP4 linear projections (e.g. Qwen3.5
// dense SwiGLU MLP and NVFP4 lm_head).
template <KernelTraits TraitsT> class Nvfp4LinearOpsBase {
public:
  virtual ~Nvfp4LinearOpsBase() = default;

  virtual Nvfp4LinearFootprint nvfp4_weight_footprint(int32_t N,
                                                      int32_t K) const = 0;

  virtual Nvfp4LinearWeight bind_nvfp4_weight(int32_t N, int32_t K,
                                              void *w_data, void *w_scales,
                                              float global_scale) const = 0;

  virtual Nvfp4GateUpWeight bind_nvfp4_gate_up(int32_t intermediate_size,
                                               int32_t hidden_size,
                                               void *w_data, void *w_scales,
                                               float gate_global_scale,
                                               float up_global_scale) const = 0;

  virtual Status repack_nvfp4_weight_rows(const uint8_t *raw_u8,
                                          const uint8_t *raw_scales,
                                          Nvfp4LinearWeight &dst,
                                          int32_t row_offset, int32_t chunk_n,
                                          cudaStream_t stream) const = 0;

  virtual Status repack_nvfp4_gate_up_rows(const uint8_t *raw_gate_u8,
                                           const uint8_t *raw_gate_scales,
                                           const uint8_t *raw_up_u8,
                                           const uint8_t *raw_up_scales,
                                           Nvfp4GateUpWeight &dst,
                                           int32_t row_offset, int32_t chunk_n,
                                           cudaStream_t stream) const = 0;

  virtual Status launch_nvfp4_linear(const typename TraitsT::QuantAct &x,
                                     __nv_bfloat16 *out_bf16,
                                     const __nv_bfloat16 *residual_add,
                                     int32_t M,
                                     const Nvfp4LinearWeight &weights,
                                     const Nvfp4LinearWorkspace *ws,
                                     cudaStream_t stream) const = 0;

  virtual Status
  launch_nvfp4_gate_up_swiglu_quant(const typename TraitsT::QuantAct &x,
                                    const typename TraitsT::QuantAct &out_quant,
                                    int32_t M, const Nvfp4GateUpWeight &weights,
                                    const Nvfp4LinearWorkspace *ws,
                                    cudaStream_t stream) const = 0;

  // Fused dense NVFP4 SwiGLU MLP: out = down(silu(gate(x)) * up(x)).
  // Small-M decode/verify passes BF16 intermediates directly into Down
  // (avoiding per-layer intermediate quantization); large-M uses scratch quant.
  virtual Status launch_nvfp4_swiglu_mlp(
      const typename TraitsT::QuantAct &x,
      const typename TraitsT::QuantAct &inter_quant_scratch,
      __nv_bfloat16 *out_bf16, int32_t M, const Nvfp4GateUpWeight &gate_up,
      const Nvfp4LinearWeight &down, const Nvfp4LinearWorkspace *ws,
      cudaStream_t stream) const = 0;
};

} // namespace edgeng::kernels
