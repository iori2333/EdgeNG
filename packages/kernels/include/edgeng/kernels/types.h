#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "edgeng/spi/types.h"

namespace edgeng::kernels {

// Static metadata and strongly-typed weight/activation contract required for
// every SM-specific kernel traits type (e.g., Sm86Traits, Sm89Traits,
// Sm120Traits).
template <typename T>
concept KernelTraits =
    requires(const typename T::LinearWeight &w, const typename T::QuantAct &x) {
      { T::kSm } -> std::convertible_to<int32_t>;
      { T::kName } -> std::convertible_to<const char *>;
      { T::kActQuantDType } -> std::convertible_to<DType>;
      typename T::LinearWeight;
      typename T::QuantAct;
      { w.out_features } -> std::convertible_to<int32_t>;
      { w.in_features } -> std::convertible_to<int32_t>;
      { x.data };
      { x.scales };
      { x.is_valid() } -> std::convertible_to<bool>;
    };

struct LinearWeightFootprint {
  size_t data_bytes = 0;
  size_t scale_bytes = 0;
};

// Scratch workspace for Split-K small-M linear projections (Graph-safe).
struct LinearWorkspace {
  float *splitk_acc = nullptr;
  size_t splitk_acc_elems = 0;
};

// Scalar reference converters for FP4 E2M1 and FP8 E4M3 checkpoint formats
// (used by host/reference validation and weight utilities across all SMs).
__host__ __device__ __forceinline__ float fp4_e2m1_to_float(uint8_t nibble) {
  constexpr float kTable[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kTable[nibble & 0xFu];
}

__host__ __device__ __forceinline__ float fp8_e4m3_to_float(uint8_t v) {
#ifdef __CUDA_ARCH__
  const uint32_t u = static_cast<uint32_t>(v) & 0x7Fu;
  const float norm = __uint_as_float((u << 20) + 0x3C000000u);
  const float sub = static_cast<float>(u) * (1.0f / 512.0f);
  const float mag = (u < 8u) ? sub : norm;
  return (v & 0x80u) ? -mag : mag;
#else
  const uint32_t sign = (static_cast<uint32_t>(v) & 0x80u) << 24;
  const uint32_t exp = (static_cast<uint32_t>(v) >> 3) & 0xFu;
  const uint32_t mant = static_cast<uint32_t>(v) & 0x7u;
  if (exp == 0u) {
    float val = static_cast<float>(mant) * (1.0f / 512.0f);
    return sign ? -val : val;
  }
  const uint32_t bits = sign | ((exp + 120u) << 23) | (mant << 20);
  union {
    uint32_t u;
    float f;
  } cvt{bits};
  return cvt.f;
#endif
}

__host__ __device__ __forceinline__ uint8_t float_to_fp8_e4m3(float x) {
  if (x <= 0.0f)
    return 0u;
  if (x >= 448.0f)
    return 0x7Eu;
  union {
    float f;
    uint32_t u;
  } cvt{x};
  int exp = static_cast<int>((cvt.u >> 23) & 0xFFu) - 127 + 7;
  uint32_t mant = (cvt.u >> 20) & 0x7u;
  if (exp <= 0) {
    uint32_t sub = static_cast<uint32_t>(x * 512.0f + 0.5f);
    if (sub > 7u)
      sub = 7u;
    return static_cast<uint8_t>(sub);
  }
  if (exp >= 15) {
    return 0x7Eu;
  }
  return static_cast<uint8_t>((exp << 3) | mant);
}

} // namespace edgeng::kernels
