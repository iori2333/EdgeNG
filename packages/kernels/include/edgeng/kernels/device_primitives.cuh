#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace edgeng::kernels {

#ifdef __CUDACC__

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + __expf(-x));
}

// Order finite FP32 values as unsigned integers for warp REDUX / bitonic sort.
__device__ __forceinline__ uint32_t ordered_logit_key(float v) {
  const uint32_t bits = __float_as_uint(v);
  return (v == 0.0f) ? 0x80000000u
                     : bits ^ ((bits >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}

__device__ __forceinline__ float logit_from_key(uint32_t key) {
  return __uint_as_float(key ^ ((key >> 31) ? 0x80000000u : 0xFFFFFFFFu));
}

__device__ __forceinline__ uint4 ld_global_cs_v4(const uint4 *ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ float4 ld_global_cs_f4(const float4 *ptr) {
  float4 v;
  asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_global_cs_v4(uint4 *ptr, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ uint32_t ld_global_cv_u32(const uint32_t *ptr) {
  uint32_t v;
  asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint32_t smem_ptr_u32(const void *ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t
warp_reduce_max_u32(uint32_t val, uint32_t mask = 0xFFFFFFFFu) {
#if __CUDA_ARCH__ >= 800
  return __reduce_max_sync(mask, val);
#else
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const uint32_t other = __shfl_xor_sync(mask, val, offset);
    if (other > val) {
      val = other;
    }
  }
  return val;
#endif
}

__device__ __forceinline__ uint32_t
warp_reduce_min_u32(uint32_t val, uint32_t mask = 0xFFFFFFFFu) {
#if __CUDA_ARCH__ >= 800
  return __reduce_min_sync(mask, val);
#else
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const uint32_t other = __shfl_xor_sync(mask, val, offset);
    if (other < val) {
      val = other;
    }
  }
  return val;
#endif
}

__device__ __forceinline__ uint32_t
warp_reduce_or_u32(uint32_t val, uint32_t mask = 0xFFFFFFFFu) {
#if __CUDA_ARCH__ >= 800
  return __reduce_or_sync(mask, val);
#else
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val |= __shfl_xor_sync(mask, val, offset);
  }
  return val;
#endif
}

__device__ __forceinline__ int32_t
warp_reduce_add_i32(int32_t val, uint32_t mask = 0xFFFFFFFFu) {
#if __CUDA_ARCH__ >= 800
  return __reduce_add_sync(mask, val);
#else
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(mask, val, offset);
  }
  return val;
#endif
}

// Non-negative IEEE-754 float max reduction (valid for fabsf() magnitudes).
__device__ __forceinline__ float
warp_reduce_max_nonneg_f32(float val, uint32_t mask = 0xFFFFFFFFu) {
  return __uint_as_float(warp_reduce_max_u32(__float_as_uint(val), mask));
}

__device__ __forceinline__ float
warp_reduce_max_f32(float val, uint32_t mask = 0xFFFFFFFFu) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(mask, val, offset));
  }
  return val;
}

__device__ __forceinline__ float
warp_reduce_sum_f32(float val, uint32_t mask = 0xFFFFFFFFu) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(mask, val, offset);
  }
  return val;
}

#endif // __CUDACC__

} // namespace edgeng::kernels
