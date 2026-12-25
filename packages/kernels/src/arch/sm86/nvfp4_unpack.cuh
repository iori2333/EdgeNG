#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace edgeng::kernels::sm86 {

// Pre-Blackwell (sm_86) software bit-exact NVFP4 E2M1 -> INT8 register unpack.
// Note: sm_120 uses native hardware NVFP4 Tensor Cores and does NOT need this.
__host__ __device__ __forceinline__ int8_t fp4_e2m1_to_int8_x2(uint8_t nibble) {
  constexpr int8_t kTable[16] = {
      0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
  };
  return kTable[nibble & 0xFu];
}

#ifdef __CUDACC__

// Fast non-negative FP8 E4M3 -> FP32 (weight_scale is always non-negative).
__device__ __forceinline__ float fast_pos_fp8_to_f32(uint32_t u) {
  const float norm = __uint_as_float((u << 20) + 0x3C000000u);
  const float sub = static_cast<float>(u) * (1.0f / 512.0f);
  return (u < 8u) ? sub : norm;
}

// Bit-exact register unpack: 4 packed FP4 E2M1 nibbles in low 16 bits of q16
// -> 4 packed int8_t (= 2 * FP4_E2M1) in uint32_t (6 PTX insts, zero SMEM).
__device__ __forceinline__ uint32_t unpack_fp4x4_to_int8x4_x2(uint32_t q16) {
  constexpr uint32_t kPosLo = 0x03020100u; // [0, 1, 2, 3]
  constexpr uint32_t kPosHi = 0x0c080604u; // [4, 6, 8, 12]
  constexpr uint32_t kNegLo = 0xfdfeff00u; // [0, -1, -2, -3]
  constexpr uint32_t kNegHi = 0xf4f8fafcu; // [-4, -6, -8, -12]

  const uint32_t mag = q16 & 0x7777u;
  const uint32_t pos = __byte_perm(kPosLo, kPosHi, mag);
  const uint32_t neg = __byte_perm(kNegLo, kNegHi, mag);
  uint32_t sign_probe;
  asm("prmt.b32 %0, %1, %2, %3;"
      : "=r"(sign_probe)
      : "r"(0x80808080u), "r"(0x80808080u), "r"(q16));
  const uint32_t mask = (sign_probe & 0x01010101u) * 0xFFu;

  uint32_t out;
  asm("lop3.b32 %0, %1, %2, %3, 0xE4;"
      : "=r"(out)
      : "r"(neg), "r"(pos), "r"(mask));
  return out;
}

// Canonicalized paired bit-exact register unpack (-0.0 nibble 0x8 canonicalized
// to +0.0 nibble 0x0 during load-time repack).
__device__ __forceinline__ void
unpack_fp4x8_canon_to_int8x8_x2(uint32_t w32, uint32_t &b0, uint32_t &b1) {
  constexpr uint32_t kPosLo = 0x03020100u;
  constexpr uint32_t kPosHi = 0x0c080604u;

  const uint32_t mag32 = w32 & 0x77777777u;
  const uint32_t w_hi = w32 >> 16;
  const uint32_t mag_hi = mag32 >> 16;

  const uint32_t pos0 = __byte_perm(kPosLo, kPosHi, mag32);
  uint32_t sp0;
  asm("prmt.b32 %0, %1, %2, %3;"
      : "=r"(sp0)
      : "r"(0x80808080u), "r"(0x80808080u), "r"(w32));
  const uint32_t sb0 = sp0 & 0x01010101u;
  const uint32_t mask0 = sb0 * 0xFFu;
  b0 = (pos0 ^ mask0) + sb0;

  const uint32_t pos1 = __byte_perm(kPosLo, kPosHi, mag_hi);
  uint32_t sp1;
  asm("prmt.b32 %0, %1, %2, %3;"
      : "=r"(sp1)
      : "r"(0x80808080u), "r"(0x80808080u), "r"(w_hi));
  const uint32_t sb1 = sp1 & 0x01010101u;
  const uint32_t mask1 = sb1 * 0xFFu;
  b1 = (pos1 ^ mask1) + sb1;
}

__device__ __forceinline__ uint32_t unpack_fp4x2_to_bf16x2(uint32_t q8,
                                                           float half_scale) {
  const uint32_t s8x4 = unpack_fp4x4_to_int8x4_x2(q8 & 0xFFu);
  const int8_t v0 = static_cast<int8_t>(s8x4 & 0xFFu);
  const int8_t v1 = static_cast<int8_t>((s8x4 >> 8) & 0xFFu);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(
      static_cast<float>(v0) * half_scale, static_cast<float>(v1) * half_scale);
  return *reinterpret_cast<const uint32_t *>(&b2);
}

#endif // __CUDACC__

} // namespace edgeng::kernels::sm86
