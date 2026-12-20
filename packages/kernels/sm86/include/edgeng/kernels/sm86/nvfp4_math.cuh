#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace edgeng::kernels::sm86 {

// Exact FP4 E2M1 value table (16 entries).
// 2 * FP4_E2M1 yields exact integers in [-12, +12]:
//   0x0->0, 0x1->1, 0x2->2, 0x3->3, 0x4->4, 0x5->6, 0x6->8, 0x7->12
//   0x8->0, 0x9->-1, ... 0xf->-12
__host__ __device__ __forceinline__ float fp4_e2m1_to_float(uint8_t nibble) {
  constexpr float kTable[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kTable[nibble & 0xFu];
}

__host__ __device__ __forceinline__ int8_t fp4_e2m1_to_int8_x2(uint8_t nibble) {
  constexpr int8_t kTable[16] = {
      0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
  };
  return kTable[nibble & 0xFu];
}

// Branchless FP8 E4M3 -> FP32 conversion.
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

// Fast host/device encoder for unit tests & benchmarks (positive E4M3).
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

#ifdef __CUDACC__

// Fast non-negative FP8 E4M3 -> FP32 (weight_scale is always non-negative).
__device__ __forceinline__ float fast_pos_fp8_to_f32(uint32_t u) {
  const float norm = __uint_as_float((u << 20) + 0x3C000000u);
  const float sub = static_cast<float>(u) * (1.0f / 512.0f);
  return (u < 8u) ? sub : norm;
}

// Bit-exact register unpack: 4 packed FP4 E2M1 nibbles in low 16 bits of q16
// -> 4 packed int8_t (= 2 * FP4_E2M1) in uint32_t.
// Uses prmt sign-extension trick: 6 PTX instructions, zero SMEM LUT.
__device__ __forceinline__ uint32_t unpack_fp4x4_to_int8x4_x2(uint32_t q16) {
  constexpr uint32_t kPosLo = 0x03020100u; // [0, 1, 2, 3]
  constexpr uint32_t kPosHi = 0x0c080604u; // [4, 6, 8, 12]
  constexpr uint32_t kNegLo = 0xfdfeff00u; // [0, -1, -2, -3]
  constexpr uint32_t kNegHi = 0xf4f8fafcu; // [-4, -6, -8, -12]

  const uint32_t mag = q16 & 0x7777u;
  const uint32_t pos = __byte_perm(kPosLo, kPosHi, mag);
  const uint32_t neg = __byte_perm(kNegLo, kNegHi, mag);
  // PTX prmt.b32 (default mode) sign-extends bit[7] when selector bit[3]==1:
  // with a=b=0x80808080, bit[3]==0 -> 0x80, bit[3]==1 -> 0xFF.
  uint32_t sign_probe;
  asm("prmt.b32 %0, %1, %2, %3;"
      : "=r"(sign_probe)
      : "r"(0x80808080u), "r"(0x80808080u), "r"(q16));
  const uint32_t mask = (sign_probe & 0x01010101u) * 0xFFu;

  uint32_t out;
  // lop3 truth table 0xE4 = (neg & mask) | (pos & ~mask)
  asm("lop3.b32 %0, %1, %2, %3, 0xE4;"
      : "=r"(out)
      : "r"(neg), "r"(pos), "r"(mask));
  return out;
}

// Paired bit-exact register unpack: 8 FP4 E2M1 nibbles in w32 ->
//   b0 (low 4 nibbles) and b1 (high 4 nibbles) as 2x packed int8x4 (= 2*FP4).
// Sharing the single `w32 & 0x77777777u` mask saves ALU cycles over 2 calls.
__device__ __forceinline__ void
unpack_fp4x8_to_int8x8_x2(uint32_t w32, uint32_t &b0, uint32_t &b1) {
  constexpr uint32_t kPosLo = 0x03020100u;
  constexpr uint32_t kPosHi = 0x0c080604u;
  constexpr uint32_t kNegLo = 0xfdfeff00u;
  constexpr uint32_t kNegHi = 0xf4f8fafcu;

  const uint32_t mag32 = w32 & 0x77777777u;
  const uint32_t w_hi = w32 >> 16;
  const uint32_t mag_hi = mag32 >> 16;

  const uint32_t pos0 = __byte_perm(kPosLo, kPosHi, mag32);
  const uint32_t neg0 = __byte_perm(kNegLo, kNegHi, mag32);
  uint32_t sp0;
  asm("prmt.b32 %0, %1, %2, %3;"
      : "=r"(sp0)
      : "r"(0x80808080u), "r"(0x80808080u), "r"(w32));
  const uint32_t mask0 = (sp0 & 0x01010101u) * 0xFFu;
  asm("lop3.b32 %0, %1, %2, %3, 0xE4;"
      : "=r"(b0)
      : "r"(neg0), "r"(pos0), "r"(mask0));

  const uint32_t pos1 = __byte_perm(kPosLo, kPosHi, mag_hi);
  const uint32_t neg1 = __byte_perm(kNegLo, kNegHi, mag_hi);
  uint32_t sp1;
  asm("prmt.b32 %0, %1, %2, %3;"
      : "=r"(sp1)
      : "r"(0x80808080u), "r"(0x80808080u), "r"(w_hi));
  const uint32_t mask1 = (sp1 & 0x01010101u) * 0xFFu;
  asm("lop3.b32 %0, %1, %2, %3, 0xE4;"
      : "=r"(b1)
      : "r"(neg1), "r"(pos1), "r"(mask1));
}

// Canonicalized paired bit-exact register unpack (requires -0.0 nibble 0x8 to
// be canonicalized to +0.0 nibble 0x0 during load-time repack, so every signed
// nibble has pos >= 1 and (pos ^ 0xFF) + 1 has ZERO inter-byte carry!).
// Eliminates both kNeg PRMTs + 2 constant registers (-28% ALU pressure).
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
  const uint32_t mask0 = sb0 * 0xFFu; // IMAD runs on idle FMA pipe!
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

// Convert 2 packed int8_t values (in low 16 bits of s8x2, scaled by 2x) to
// packed __nv_bfloat162 (= actual FP4 values * scale).
__device__ __forceinline__ uint32_t unpack_fp4x2_to_bf16x2(uint32_t q8,
                                                           float half_scale) {
  const uint32_t s8x4 = unpack_fp4x4_to_int8x4_x2(q8 & 0xFFu);
  const int8_t v0 = static_cast<int8_t>(s8x4 & 0xFFu);
  const int8_t v1 = static_cast<int8_t>((s8x4 >> 8) & 0xFFu);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(
      static_cast<float>(v0) * half_scale, static_cast<float>(v1) * half_scale);
  return *reinterpret_cast<const uint32_t *>(&b2);
}

// sm_86 native INT8 Tensor Core: D(16x8 s32) = A(16x16 s8) * B(16x8 s8) + C.
// K=16 matches NVFP4 group_size=16 with exact 1:1 block alignment.
__device__ __forceinline__ void mma_m16n8k16_s32_s8(int32_t d[4],
                                                    const uint32_t a[2],
                                                    uint32_t b0,
                                                    const int32_t c[4]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
               "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(b0), "r"(c[0]), "r"(c[1]), "r"(c[2]),
                 "r"(c[3]));
}

// sm_86 native INT8 Tensor Core: D(16x8 s32) = A(16x32 s8) * B(32x8 s8) + C.
__device__ __forceinline__ void mma_m16n8k32_s32_s8(int32_t d[4],
                                                    const uint32_t a[4],
                                                    const uint32_t b[2],
                                                    const int32_t c[4]) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%10, %11, %12, %13};\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]),
                 "r"(b[1]), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

// sm_86 native BF16 Tensor Core: D(16x8 f32) = A(16x16 bf16) * B(16x8 bf16) +
// C.
__device__ __forceinline__ void mma_m16n8k16_f32_bf16(float d[4],
                                                      const uint32_t a[4],
                                                      const uint32_t b[2],
                                                      const float c[4]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%10, %11, %12, %13};\n"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]),
                 "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

#endif // __CUDACC__

} // namespace edgeng::kernels::sm86
