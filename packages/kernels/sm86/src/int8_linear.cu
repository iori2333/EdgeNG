#include "edgeng/kernels/sm86/int8_linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/sm86/nvfp4_math.cuh"

namespace edgeng::kernels::sm86 {

namespace {

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

// ============================================================================
// Inline PTX Helpers (sm_86: ld.global.cs.v4, cp.async.cg, ldmatrix.x4)
// ============================================================================
__device__ __forceinline__ uint4 ld_global_cs_v4(const uint4 *ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void cp_async_cg_16b(uint32_t smem_addr,
                                                const void *gmem_ptr) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void
cp_async_cg_16b_z(uint32_t smem_addr, const void *gmem_ptr, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit_group() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N> __device__ __forceinline__ void cp_async_wait_group() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N));
}

__device__ __forceinline__ uint32_t smem_ptr_u32(const void *ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(smem_addr));
}

// ============================================================================
// 1. Load-Time On-the-Fly Per-Channel Symmetric INT8 Weight Quantization
// ============================================================================
__global__ void quantize_bf16_weights_kernel(
    const __nv_bfloat16 *__restrict__ w, int8_t *__restrict__ out_q,
    float *__restrict__ out_scales, int32_t N, int32_t K) {
  const int32_t row = blockIdx.x;
  if (row >= N)
    return;

  const __nv_bfloat16 *row_in = w + static_cast<size_t>(row) * K;
  int8_t *row_out = out_q + static_cast<size_t>(row) * K;

  const int32_t vec_n = K >> 3; // 8 BF16 per uint4
  const auto *in_v = reinterpret_cast<const uint4 *>(row_in);

  float local_max = 0.0f;
  for (int32_t i = threadIdx.x; i < vec_n; i += blockDim.x) {
    uint4 v = in_v[i];
    const auto *b = reinterpret_cast<const __nv_bfloat16 *>(&v);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      local_max = fmaxf(local_max, fabsf(__bfloat162float(b[k])));
    }
  }

  __shared__ float smem_max[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max =
        fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, offset));
  }
  if (lane == 0)
    smem_max[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < (blockDim.x >> 5)) ? smem_max[lane] : 0.0f;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    if (lane == 0)
      smem_max[0] = v;
  }
  __syncthreads();

  const float max_val = smem_max[0];
  const float scale = (max_val > 1e-8f) ? (max_val / 127.0f) : 1.0f;
  const float inv_scale = (max_val > 1e-8f) ? (127.0f / max_val) : 0.0f;
  if (threadIdx.x == 0) {
    out_scales[row] = scale;
  }

  auto *out_v = reinterpret_cast<uint2 *>(row_out);
  for (int32_t i = threadIdx.x; i < vec_n; i += blockDim.x) {
    uint4 v = in_v[i];
    const auto *b = reinterpret_cast<const __nv_bfloat16 *>(&v);
    int8_t q[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int qi = __float2int_rn(__bfloat162float(b[k]) * inv_scale);
      qi = max(-127, min(127, qi));
      q[k] = static_cast<int8_t>(qi);
    }
    out_v[i] = *reinterpret_cast<const uint2 *>(q);
  }
}

// ============================================================================
// 2. Fused RMSNorm (+ Optional Residual Add) + Dynamic Per-Token INT8 Quant
// ============================================================================
// For z = h * (gamma + offset), the positive RMS factor cancels from
// round(127 * z / max(abs(z))). Only the dequantization scale needs it.
// Reduce both statistics together and publish each warp's pair once.
__device__ __forceinline__ float rmsnorm_quant_multiplier(float sum_sq,
                                                          float abs_max, int H,
                                                          float eps,
                                                          float *scale) {
  constexpr unsigned kMask = 0xFFFFFFFFu;
  __shared__ float2 stats[8];
  const int tid = threadIdx.x;
#pragma unroll
  for (int d = 16; d; d >>= 1)
    sum_sq += __shfl_xor_sync(kMask, sum_sq, d);
  // Nonnegative floats have the same order as their unsigned bits.
  const unsigned peak = __reduce_max_sync(kMask, __float_as_uint(abs_max));
  if ((tid & 31) == 0)
    stats[tid >> 5] = make_float2(sum_sq, __uint_as_float(peak));
  __syncthreads();
  const float2 pair = stats[tid & 7];
  sum_sq = pair.x;
#pragma unroll
  for (int d = 4; d; d >>= 1)
    sum_sq += __shfl_xor_sync(kMask, sum_sq, d);
  abs_max = __uint_as_float(__reduce_max_sync(kMask, __float_as_uint(pair.y)));
  const float norm_max = abs_max * rsqrtf(sum_sq / static_cast<float>(H) + eps);
  if (tid == 0)
    *scale = norm_max > 1e-8f ? norm_max / 127.0f : 1.0f;
  return norm_max > 1e-8f ? 127.0f / abs_max : 0.0f;
}

// Single-pass register-resident specialization for Qwen4 H = 2048:
// 256 threads * 8 elements = 2048 -> reads x & norm_weight ONCE, zero reload!
template <bool HasResidual>
__global__ void fused_rmsnorm_quant_int8_h2048_kernel(
    const __nv_bfloat16 *__restrict__ x,
    __nv_bfloat16 *__restrict__ residual_inout,
    const __nv_bfloat16 *__restrict__ gamma, int8_t *__restrict__ out_q,
    float *__restrict__ out_scales, float eps, float weight_offset) {
  constexpr int32_t kH = 2048;
  const int32_t tok = blockIdx.x;
  const int32_t tid = threadIdx.x; // 0..255

  const uint4 x_v =
      reinterpret_cast<const uint4 *>(x + static_cast<size_t>(tok) * kH)[tid];
  const auto *xb = reinterpret_cast<const __nv_bfloat16 *>(&x_v);

  float vals[8];
  float sum_sq = 0.0f;
  if constexpr (HasResidual) {
    auto *res_ptr = reinterpret_cast<uint4 *>(residual_inout +
                                              static_cast<size_t>(tok) * kH);
    const uint4 r_v = res_ptr[tid];
    const auto *rb = reinterpret_cast<const __nv_bfloat16 *>(&r_v);
    uint4 out_r;
    auto *orb = reinterpret_cast<__nv_bfloat16 *>(&out_r);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float h = __bfloat162float(xb[k]) + __bfloat162float(rb[k]);
      vals[k] = h;
      orb[k] = __float2bfloat16(h);
      sum_sq = fmaf(h, h, sum_sq);
    }
    res_ptr[tid] = out_r;
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float h = __bfloat162float(xb[k]);
      vals[k] = h;
      sum_sq = fmaf(h, h, sum_sq);
    }
  }

  const uint4 g_v = reinterpret_cast<const uint4 *>(gamma)[tid];
  const auto *gb = reinterpret_cast<const __nv_bfloat16 *>(&g_v);

  float local_max = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float w = __bfloat162float(gb[k]) + weight_offset;
    vals[k] *= w;
    local_max = fmaxf(local_max, fabsf(vals[k]));
  }

  const float inv_scale =
      rmsnorm_quant_multiplier(sum_sq, local_max, kH, eps, out_scales + tok);

  int8_t q[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    int qi = __float2int_rn(vals[k] * inv_scale);
    qi = max(-127, min(127, qi));
    q[k] = static_cast<int8_t>(qi);
  }
  reinterpret_cast<uint2 *>(out_q + static_cast<size_t>(tok) * kH)[tid] =
      *reinterpret_cast<const uint2 *>(q);
}

// Generic multi-pass fused RMSNorm + INT8 quant (supports H = 8192 for mHC).
template <bool HasResidual>
__global__ void fused_rmsnorm_quant_int8_generic_kernel(
    const __nv_bfloat16 *__restrict__ x,
    __nv_bfloat16 *__restrict__ residual_inout,
    const __nv_bfloat16 *__restrict__ gamma, int8_t *__restrict__ out_q,
    float *__restrict__ out_scales, int32_t H, float eps, float weight_offset) {
  const int32_t tok = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t vec_n = H >> 3;

  const auto *x_v =
      reinterpret_cast<const uint4 *>(x + static_cast<size_t>(tok) * H);
  auto *r_v = HasResidual ? reinterpret_cast<uint4 *>(
                                residual_inout + static_cast<size_t>(tok) * H)
                          : nullptr;
  const auto *g_v = reinterpret_cast<const uint4 *>(gamma);

  float sum_sq = 0.0f;
  float local_max = 0.0f;
  for (int32_t i = tid; i < vec_n; i += blockDim.x) {
    const uint4 xv = x_v[i];
    const uint4 gv = g_v[i];
    const auto *xb = reinterpret_cast<const __nv_bfloat16 *>(&xv);
    const auto *gb = reinterpret_cast<const __nv_bfloat16 *>(&gv);
    uint4 rv;
    if constexpr (HasResidual)
      rv = r_v[i];
    auto *rb = reinterpret_cast<__nv_bfloat16 *>(&rv);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float h = __bfloat162float(xb[k]);
      if constexpr (HasResidual)
        h += __bfloat162float(rb[k]);
      sum_sq = fmaf(h, h, sum_sq);
      if constexpr (HasResidual) {
        // Match the BF16 residual reloaded by the quantization pass.
        rb[k] = __float2bfloat16(h);
        h = __bfloat162float(rb[k]);
      }
      const float z = h * (__bfloat162float(gb[k]) + weight_offset);
      local_max = fmaxf(local_max, fabsf(z));
    }
    if constexpr (HasResidual)
      r_v[i] = rv;
  }
  const float inv_scale =
      rmsnorm_quant_multiplier(sum_sq, local_max, H, eps, out_scales + tok);

  const auto *src_v = HasResidual ? r_v : x_v;
  auto *out_v = reinterpret_cast<uint2 *>(out_q + static_cast<size_t>(tok) * H);
  for (int32_t i = tid; i < vec_n; i += blockDim.x) {
    uint4 hv = src_v[i];
    uint4 gv = g_v[i];
    const auto *hb = reinterpret_cast<const __nv_bfloat16 *>(&hv);
    const auto *gb = reinterpret_cast<const __nv_bfloat16 *>(&gv);
    int8_t q[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float val =
          __bfloat162float(hb[k]) * (__bfloat162float(gb[k]) + weight_offset);
      int qi = __float2int_rn(val * inv_scale);
      qi = max(-127, min(127, qi));
      q[k] = static_cast<int8_t>(qi);
    }
    out_v[i] = *reinterpret_cast<const uint2 *>(q);
  }
}

// ============================================================================
// 3. Small-M (M <= 8) High-Bandwidth dp4a W8A8 GEMV / Split-K GEMV
//    - 4 warps/block (128 threads), 1 warp = 1 output row (4 rows/block).
//    - Streaming ld.global.cs.v4.u32 (16B/lane = 512B/warp/iter) with 1-stage
//      software prefetch -> saturates GDDR6X to ~85-90% Roofline!
//    - Plain row-major int8_t [N, K] (zero duplicate weight storage).
// ============================================================================
template <int kM, bool kSplitK, int kFixedK = 0>
__global__ void __launch_bounds__(128, 8)
    int8_gemv_dp4a_kernel(const int8_t *__restrict__ x_int8,
                          const float *__restrict__ x_scales,
                          const int8_t *__restrict__ w_int8,
                          const float *__restrict__ w_scales,
                          const __nv_bfloat16 *__restrict__ bias,
                          const __nv_bfloat16 *__restrict__ residual_add,
                          __nv_bfloat16 *__restrict__ out_bf16,
                          float *__restrict__ splitk_buf, int32_t N, int32_t K,
                          int32_t split_k) {
  const int32_t warp_id = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row = blockIdx.x * 4 + warp_id;
  if (row >= N)
    return;

  if constexpr (kFixedK != 0)
    K = kFixedK;
  const int32_t k_vec_total = K >> 4; // 16 int8 per uint4
  int32_t kv_begin = 0;
  int32_t kv_end = k_vec_total;
  const int32_t sk = kSplitK ? static_cast<int32_t>(blockIdx.y) : 0;
  if constexpr (kSplitK) {
    // Round interior boundaries down to a whole warp step. Rounding the
    // chunk size up instead can leave the last scratch slices unwritten.
    kv_begin = (k_vec_total * sk / split_k) & ~31;
    kv_end = sk + 1 == split_k ? k_vec_total
                               : (k_vec_total * (sk + 1) / split_k) & ~31;
  }

  const uint4 *w_row =
      reinterpret_cast<const uint4 *>(w_int8 + static_cast<size_t>(row) * K);
  const uint4 *x_base = reinterpret_cast<const uint4 *>(x_int8);

  int32_t acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    acc[m] = 0;
  }

  int32_t kv = kv_begin + lane;
  if (kv < kv_end) {
    uint4 w_curr = ld_global_cs_v4(w_row + kv);
    for (; kv < kv_end; kv += 32) {
      uint4 w_next{};
      if (kv + 32 < kv_end) {
        w_next = ld_global_cs_v4(w_row + kv + 32);
      }
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const uint4 xv =
            __ldg(x_base + static_cast<size_t>(m) * k_vec_total + kv);
        acc[m] =
            __dp4a(static_cast<int>(w_curr.x), static_cast<int>(xv.x), acc[m]);
        acc[m] =
            __dp4a(static_cast<int>(w_curr.y), static_cast<int>(xv.y), acc[m]);
        acc[m] =
            __dp4a(static_cast<int>(w_curr.z), static_cast<int>(xv.z), acc[m]);
        acc[m] =
            __dp4a(static_cast<int>(w_curr.w), static_cast<int>(xv.w), acc[m]);
      }
      w_curr = w_next;
    }
  }

  // Each complete warp owns one row. REDUX sums the 32 lane partials
  // in one instruction per token, including for Split-K.
#pragma unroll
  for (int m = 0; m < kM; ++m)
    acc[m] = __reduce_add_sync(0xFFFFFFFFu, acc[m]);

  if (lane == 0) {
    const float ws = w_scales[row];
    if constexpr (kSplitK) {
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const float val = static_cast<float>(acc[m]) * (x_scales[m] * ws);
        splitk_buf[(static_cast<size_t>(sk) * kM + m) * N + row] = val;
      }
    } else {
      const float b_val =
          (bias != nullptr) ? __bfloat162float(bias[row]) : 0.0f;
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        float val = static_cast<float>(acc[m]) * (x_scales[m] * ws) + b_val;
        if (residual_add != nullptr) {
          val +=
              __bfloat162float(residual_add[static_cast<size_t>(m) * N + row]);
        }
        out_bf16[static_cast<size_t>(m) * N + row] = __float2bfloat16(val);
      }
    }
  }
}

// Keep the entire long-K reduction in a single CTA per output row.
// INT32 partials stay on chip until the final per-token epilogue.
template <int kM>
__global__ void int8_gemv_longk_kernel(
    const int8_t *__restrict__ x, const float *__restrict__ x_scales,
    const int8_t *__restrict__ w, const float *__restrict__ w_scales,
    const __nv_bfloat16 *__restrict__ bias,
    const __nv_bfloat16 *__restrict__ residual, __nv_bfloat16 *__restrict__ out,
    int N) {
  constexpr int kK = 8192;
  constexpr int kThreads = 512;
  const int tid = threadIdx.x;
  const int row = blockIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  // Load scales before the block reduction. Only the first kM lanes store.
  const float scale = x_scales[min(tid, kM - 1)] * w_scales[row];
  const uint4 a =
      ld_global_cs_v4(reinterpret_cast<const uint4 *>(w + row * kK) + tid);
  int32_t acc[kM] = {};
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const uint4 b = reinterpret_cast<const uint4 *>(x + m * kK)[tid];
    acc[m] = __dp4a(int(a.x), int(b.x), acc[m]);
    acc[m] = __dp4a(int(a.y), int(b.y), acc[m]);
    acc[m] = __dp4a(int(a.z), int(b.z), acc[m]);
    acc[m] = __dp4a(int(a.w), int(b.w), acc[m]);
  }
  __shared__ int partial[kThreads / 32][kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const int v = __reduce_add_sync(0xFFFFFFFFu, acc[m]);
    if (lane == 0)
      partial[warp][m] = v;
  }
  __syncthreads();
  if (tid < kM) {
    int sum = 0;
#pragma unroll
    for (int s = 0; s < kThreads / 32; ++s)
      sum += partial[s][tid];
    const int idx = tid * N + row;
    float v = float(sum) * scale;
    if (bias)
      v += __bfloat162float(bias[row]);
    if (residual)
      v += __bfloat162float(residual[idx]);
    out[idx] = __float2bfloat16(v);
  }
}

// Give each injection dot and the INT8 quantizer an independent CTA.
// Recomputing the RMS from cached inputs keeps the five reductions parallel.
__global__ void mhc_norm_quant_inject_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ gamma,
    const __nv_bfloat16 *__restrict__ inject, int8_t *__restrict__ quant,
    float *__restrict__ scales, float *__restrict__ alpha, float eps,
    float offset) {
  constexpr int kWidth = 8192;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid / 32;
  const int tok = blockIdx.x;
  const int idx = tok * 1024 + tid;
  const uint4 xv = reinterpret_cast<const uint4 *>(x)[idx];
  const uint4 gv = reinterpret_cast<const uint4 *>(gamma)[tid];
  const auto *xb = reinterpret_cast<const __nv_bfloat16 *>(&xv);
  const auto *gb = reinterpret_cast<const __nv_bfloat16 *>(&gv);
  float z[8];
  float sum = 0.0f, peak = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float h = __bfloat162float(xb[i]);
    sum += h * h;
    z[i] = h * (__bfloat162float(gb[i]) + offset);
    peak = fmaxf(peak, fabsf(z[i]));
  }
  const int stream = blockIdx.y;
  __shared__ float2 sums[32];
  __shared__ unsigned peaks[32];
  float dot = 0.0f;
  if (stream < 4) {
    const uint4 w =
        reinterpret_cast<const uint4 *>(inject)[stream * 1024 + tid];
    const auto *wb = reinterpret_cast<const __nv_bfloat16 *>(&w);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      dot += z[i] * __bfloat162float(wb[i]);
  }
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, d);
    dot += __shfl_down_sync(0xffffffffu, dot, d);
  }
  const unsigned bits = __reduce_max_sync(0xffffffffu, __float_as_uint(peak));
  if (lane == 0) {
    peaks[warp] = bits;
    sums[warp] = make_float2(sum, dot);
  }
  __syncthreads();
  sum = sums[lane].x;
  dot = sums[lane].y;
  peak = __uint_as_float(__reduce_max_sync(0xffffffffu, peaks[lane]));
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, d);
    dot += __shfl_xor_sync(0xffffffffu, dot, d);
  }
  const float inv = rsqrtf(sum / kWidth + eps);
  if (stream < 4) {
    if (!tid)
      alpha[tok * 4 + stream] = dot * inv;
    return;
  }
  const bool valid = peak * inv > 1e-8f;
  if (!tid)
    scales[tok] = valid ? peak * inv / 127.0f : 1.0f;
  const float mult = valid ? 127.0f / peak : 0.0f;
  uint2 packed;
  auto *q = reinterpret_cast<int8_t *>(&packed);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    q[i] = max(-127, min(127, __float2int_rn(z[i] * mult)));
  reinterpret_cast<uint2 *>(quant)[idx] = packed;
}

// Ping-pong fused PostInject(sublayer i) + NormQuantInject(sublayer i+1)
// for M <= 8 with x_hc_in != x_hc_out: 5 parallel CTAs per token (4 inject
// dot CTAs + 1 CTA writing x_hc_out & INT8 norm_int8/norm_scales).
__global__ void mhc_post_inject_norm_quant_5cta_kernel(
    const __nv_bfloat16 *__restrict__ x_in, __nv_bfloat16 *__restrict__ x_out,
    const __nv_bfloat16 *__restrict__ sub_out,
    const __nv_bfloat16 *__restrict__ peer_out,
    const __nv_bfloat16 *__restrict__ shared_out,
    const float *__restrict__ shared_gate_logit,
    const float *__restrict__ prev_alpha,
    const __nv_bfloat16 *__restrict__ gamma,
    const __nv_bfloat16 *__restrict__ inject, int8_t *__restrict__ quant,
    float *__restrict__ scales, float *__restrict__ next_alpha, float eps,
    float offset) {
  constexpr int kWidth = 8192;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tok = blockIdx.x;
  const int stream = blockIdx.y;
  const int idx = tok * 1024 + tid;
  const int hc_s = tid >> 8; // 0..3
  const int d8 = tid & 255;  // 0..255 (8 dims of H=2048)
  const int sub_idx = tok * 256 + d8;

  const uint4 xv = reinterpret_cast<const uint4 *>(x_in)[idx];
  const uint4 sv = reinterpret_cast<const uint4 *>(sub_out)[sub_idx];
  const auto *sb = reinterpret_cast<const __nv_bfloat162 *>(&sv);
  float y[8];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 f2 = __bfloat1622float2(sb[k]);
    y[k * 2 + 0] = f2.x;
    y[k * 2 + 1] = f2.y;
  }
  if (peer_out != nullptr) {
    const uint4 pv = reinterpret_cast<const uint4 *>(peer_out)[sub_idx];
    const auto *pb = reinterpret_cast<const __nv_bfloat162 *>(&pv);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f2 = __bfloat1622float2(pb[k]);
      y[k * 2 + 0] += f2.x;
      y[k * 2 + 1] += f2.y;
    }
  }
  if (shared_out != nullptr) {
    const float sg = (shared_gate_logit != nullptr)
                         ? sigmoid_f32(shared_gate_logit[tok])
                         : 1.0f;
    const uint4 gv = reinterpret_cast<const uint4 *>(shared_out)[sub_idx];
    const auto *gb = reinterpret_cast<const __nv_bfloat162 *>(&gv);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f2 = __bfloat1622float2(gb[k]);
      y[k * 2 + 0] = fmaf(sg, f2.x, y[k * 2 + 0]);
      y[k * 2 + 1] = fmaf(sg, f2.y, y[k * 2 + 1]);
    }
  }

  const float al = prev_alpha[tok * 4 + hc_s];
  uint4 x_new = xv;
  auto *xb2 = reinterpret_cast<__nv_bfloat162 *>(&x_new);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 x2 = __bfloat1622float2(xb2[k]);
    xb2[k] = __floats2bfloat162_rn(fmaf(al, y[k * 2 + 0], x2.x),
                                   fmaf(al, y[k * 2 + 1], x2.y));
  }
  if (stream == 4) {
    reinterpret_cast<uint4 *>(x_out)[idx] = x_new;
  }

  const uint4 gmv = reinterpret_cast<const uint4 *>(gamma)[tid];
  const auto *xb = reinterpret_cast<const __nv_bfloat16 *>(&x_new);
  const auto *gb = reinterpret_cast<const __nv_bfloat16 *>(&gmv);
  float z[8];
  float sum = 0.0f, peak = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float h = __bfloat162float(xb[i]);
    sum = fmaf(h, h, sum);
    z[i] = h * (__bfloat162float(gb[i]) + offset);
    peak = fmaxf(peak, fabsf(z[i]));
  }

  __shared__ float2 sums[32];
  __shared__ unsigned peaks[32];
  float dot = 0.0f;
  if (stream < 4) {
    const uint4 w =
        reinterpret_cast<const uint4 *>(inject)[stream * 1024 + tid];
    const auto *wb = reinterpret_cast<const __nv_bfloat16 *>(&w);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      dot = fmaf(z[i], __bfloat162float(wb[i]), dot);
  }
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, d);
    dot += __shfl_down_sync(0xffffffffu, dot, d);
  }
  const unsigned bits = __reduce_max_sync(0xffffffffu, __float_as_uint(peak));
  if (lane == 0) {
    peaks[warp] = bits;
    sums[warp] = make_float2(sum, dot);
  }
  __syncthreads();
  sum = sums[lane].x;
  dot = sums[lane].y;
  peak = __uint_as_float(__reduce_max_sync(0xffffffffu, peaks[lane]));
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, d);
    dot += __shfl_xor_sync(0xffffffffu, dot, d);
  }
  const float inv = rsqrtf(sum / kWidth + eps);
  if (stream < 4) {
    if (!tid)
      next_alpha[tok * 4 + stream] = dot * inv;
    return;
  }
  const bool valid = peak * inv > 1e-8f;
  if (!tid)
    scales[tok] = valid ? peak * inv / 127.0f : 1.0f;
  const float mult = valid ? 127.0f / peak : 0.0f;
  uint2 packed;
  auto *q = reinterpret_cast<int8_t *>(&packed);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    q[i] = max(-127, min(127, __float2int_rn(z[i] * mult)));
  reinterpret_cast<uint2 *>(quant)[idx] = packed;
}

// Single-CTA-per-token fused (optional PostInject) + NormQuantInject.
// Handles both in-place (x_hc_in == x_hc_out) and large-M Prefill (M > 8).
template <bool kPostInject>
__global__ void mhc_norm_quant_inject_single_cta_kernel(
    const __nv_bfloat16 *x_in, __nv_bfloat16 *x_out,
    const __nv_bfloat16 *__restrict__ sub_out,
    const __nv_bfloat16 *__restrict__ peer_out,
    const __nv_bfloat16 *__restrict__ shared_out,
    const float *__restrict__ shared_gate_logit,
    const float *__restrict__ prev_alpha,
    const __nv_bfloat16 *__restrict__ gamma,
    const __nv_bfloat16 *__restrict__ inject, int8_t *__restrict__ quant,
    float *__restrict__ scales, float *__restrict__ next_alpha, float eps,
    float offset) {
  constexpr int kWidth = 8192;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tok = blockIdx.x;
  const int idx = tok * 1024 + tid;

  uint4 xv = reinterpret_cast<const uint4 *>(x_in)[idx];
  if constexpr (kPostInject) {
    const int hc_s = tid >> 8;
    const int d8 = tid & 255;
    const int sub_idx = tok * 256 + d8;
    const uint4 sv = reinterpret_cast<const uint4 *>(sub_out)[sub_idx];
    const auto *sb = reinterpret_cast<const __nv_bfloat162 *>(&sv);
    float y[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f2 = __bfloat1622float2(sb[k]);
      y[k * 2 + 0] = f2.x;
      y[k * 2 + 1] = f2.y;
    }
    if (peer_out != nullptr) {
      const uint4 pv = reinterpret_cast<const uint4 *>(peer_out)[sub_idx];
      const auto *pb = reinterpret_cast<const __nv_bfloat162 *>(&pv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f2 = __bfloat1622float2(pb[k]);
        y[k * 2 + 0] += f2.x;
        y[k * 2 + 1] += f2.y;
      }
    }
    if (shared_out != nullptr) {
      const float sg = (shared_gate_logit != nullptr)
                           ? sigmoid_f32(shared_gate_logit[tok])
                           : 1.0f;
      const uint4 gv = reinterpret_cast<const uint4 *>(shared_out)[sub_idx];
      const auto *gb = reinterpret_cast<const __nv_bfloat162 *>(&gv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f2 = __bfloat1622float2(gb[k]);
        y[k * 2 + 0] = fmaf(sg, f2.x, y[k * 2 + 0]);
        y[k * 2 + 1] = fmaf(sg, f2.y, y[k * 2 + 1]);
      }
    }
    const float al = prev_alpha[tok * 4 + hc_s];
    auto *xb2 = reinterpret_cast<__nv_bfloat162 *>(&xv);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 x2 = __bfloat1622float2(xb2[k]);
      xb2[k] = __floats2bfloat162_rn(fmaf(al, y[k * 2 + 0], x2.x),
                                     fmaf(al, y[k * 2 + 1], x2.y));
    }
    reinterpret_cast<uint4 *>(x_out)[idx] = xv;
  }

  const uint4 gmv = reinterpret_cast<const uint4 *>(gamma)[tid];
  const auto *xb = reinterpret_cast<const __nv_bfloat16 *>(&xv);
  const auto *gb = reinterpret_cast<const __nv_bfloat16 *>(&gmv);
  float z[8];
  float sum = 0.0f, peak = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float h = __bfloat162float(xb[i]);
    sum = fmaf(h, h, sum);
    z[i] = h * (__bfloat162float(gb[i]) + offset);
    peak = fmaxf(peak, fabsf(z[i]));
  }

  float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const uint4 w = reinterpret_cast<const uint4 *>(inject)[s * 1024 + tid];
    const auto *wb = reinterpret_cast<const __nv_bfloat16 *>(&w);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      dot[s] = fmaf(z[i], __bfloat162float(wb[i]), dot[s]);
  }

#pragma unroll
  for (int d = 16; d; d >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, d);
    dot[0] += __shfl_down_sync(0xffffffffu, dot[0], d);
    dot[1] += __shfl_down_sync(0xffffffffu, dot[1], d);
    dot[2] += __shfl_down_sync(0xffffffffu, dot[2], d);
    dot[3] += __shfl_down_sync(0xffffffffu, dot[3], d);
  }
  const unsigned bits = __reduce_max_sync(0xffffffffu, __float_as_uint(peak));

  __shared__ float s_red[5][32];
  __shared__ unsigned s_peak[32];
  if (lane == 0) {
    s_red[0][warp] = sum;
    s_red[1][warp] = dot[0];
    s_red[2][warp] = dot[1];
    s_red[3][warp] = dot[2];
    s_red[4][warp] = dot[3];
    s_peak[warp] = bits;
  }
  __syncthreads();

  sum = s_red[0][lane];
#pragma unroll
  for (int d = 16; d; d >>= 1)
    sum += __shfl_xor_sync(0xffffffffu, sum, d);
  const float inv = rsqrtf(sum / kWidth + eps);

  if (warp < 4) {
    float dv = s_red[warp + 1][lane];
#pragma unroll
    for (int d = 16; d; d >>= 1)
      dv += __shfl_xor_sync(0xffffffffu, dv, d);
    if (lane == 0)
      next_alpha[tok * 4 + warp] = dv * inv;
  }

  peak = __uint_as_float(__reduce_max_sync(0xffffffffu, s_peak[lane]));
  const bool valid = peak * inv > 1e-8f;
  if (!tid)
    scales[tok] = valid ? peak * inv / 127.0f : 1.0f;
  const float mult = valid ? 127.0f / peak : 0.0f;
  uint2 packed;
  auto *q = reinterpret_cast<int8_t *>(&packed);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    q[i] = max(-127, min(127, __float2int_rn(z[i] * mult)));
  reinterpret_cast<uint2 *>(quant)[idx] = packed;
}

// One complete rank-256 row per warp with optional fused SiLU(x * pre_scale).
template <bool kSilu = false>
__device__ __forceinline__ void
mhc_quant_down(const __nv_bfloat16 *__restrict__ down, int8_t *__restrict__ out,
               float *__restrict__ scales, int tid, float pre_scale = 1.0f) {
  const uint4 x = reinterpret_cast<const uint4 *>(down)[tid];
  const auto *v = reinterpret_cast<const __nv_bfloat16 *>(&x);
  float vals[8];
  float peak = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float f = __bfloat162float(v[j]);
    if constexpr (kSilu) {
      f *= pre_scale;
      f = f / (1.0f + __expf(-f));
    }
    vals[j] = f;
    peak = fmaxf(peak, fabsf(f));
  }
  peak = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(peak)));
  const float mult = peak > 1e-8f ? 127.0f / peak : 0.0f;
  uint2 packed;
  auto *q = reinterpret_cast<int8_t *>(&packed);
#pragma unroll
  for (int j = 0; j < 8; ++j)
    q[j] = max(-127, min(127, __float2int_rn(vals[j] * mult)));
  reinterpret_cast<uint2 *>(out)[tid] = packed;
  if ((tid & 31) == 0)
    scales[tid / 32] = peak > 1e-8f ? peak / 127.0f : 1.0f;
}

// Quantize rank-256 down_bf16 rows to INT8 for M > 8 Prefill mHC (1 warp/row).
__global__ void
mhc_quant_down_batch_kernel(const __nv_bfloat16 *__restrict__ down,
                            int8_t *__restrict__ out,
                            float *__restrict__ scales, int32_t num_tokens) {
  const int32_t gtid =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
      static_cast<int32_t>(threadIdx.x);
  if (gtid >= num_tokens * 32)
    return;
  mhc_quant_down<false>(down, out, scales, gtid);
}

// A warp computes 16 output channels for up to eight tokens. Both
// operands use the same K permutation so row-major uint4 loads feed
// two consecutive m16n8k32 operations without staging or repacking.
// kMode: 0 = plain INT8 input, 1 = fused mHC down+add+sub_in, 2 = fused
// SiLU(down * pre_scale) quant -> up_bf16 output.
template <int kMode = 0>
__global__ void int8_gemv_mma_shortk_kernel(
    const int8_t *__restrict__ x, const float *__restrict__ x_scales,
    const int8_t *__restrict__ w, const float *__restrict__ w_scales,
    const __nv_bfloat16 *__restrict__ bias,
    const __nv_bfloat16 *__restrict__ residual, __nv_bfloat16 *__restrict__ out,
    int M, int N, __nv_bfloat16 *__restrict__ sub_in = nullptr,
    const __nv_bfloat16 *down = nullptr, float pre_scale = 1.0f) {
  constexpr int kWarps = (kMode != 0) ? 8 : 2;
  // One warp per token quantizes a rank-256 row. Reuse the tile across
  // all 128 output channels instead of materializing global INT8 scratch.
  if constexpr (kMode != 0) {
    __shared__ uint4 buf[8 * 16];
    __shared__ float scales[8];
#pragma unroll
    for (int i = 0; i < 8; i += kWarps) {
      const int tid = i * 32 + threadIdx.x;
      if (tid < M * 32)
        mhc_quant_down<(kMode == 2)>(down, reinterpret_cast<int8_t *>(buf),
                                     scales, tid, pre_scale);
    }
    __syncthreads();
    x = reinterpret_cast<const int8_t *>(buf);
    x_scales = scales;
  }
  constexpr int kK = 256;
  const int group = (threadIdx.x & 31) >> 2;
  const int col = (threadIdx.x & 3) * 16;
  const int row = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * 16 + group;
  const int token = (threadIdx.x & 3) * 2;
  const float sx[2] = {x_scales[min(token, M - 1)],
                       x_scales[min(token + 1, M - 1)]};
  const float sw[2] = {w_scales[row], w_scales[row + 8]};
  int32_t acc[4] = {};
#pragma unroll
  for (int k = 0; k < kK; k += 64) {
    const uint4 a = *reinterpret_cast<const uint4 *>(w + row * kK + col + k);
    const uint4 b =
        *reinterpret_cast<const uint4 *>(w + (row + 8) * kK + col + k);
    const uint4 c =
        *reinterpret_cast<const uint4 *>(x + min(group, M - 1) * kK + col + k);
    const uint32_t a0[4] = {a.x, b.x, a.y, b.y};
    const uint32_t a1[4] = {a.z, b.z, a.w, b.w};
    const uint32_t b0[2] = {c.x, c.y};
    const uint32_t b1[2] = {c.z, c.w};
    mma_m16n8k32_s32_s8(acc, a0, b0, acc);
    mma_m16n8k32_s32_s8(acc, a1, b1, acc);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int m = token + (i & 1);
    if (m < M) {
      const int n = row + (i / 2) * 8;
      float v = float(acc[i]) * (sx[i % 2] * sw[i / 2]);
      if (bias)
        v += __bfloat162float(bias[n]);
      if (residual)
        v += __bfloat162float(residual[m * N + n]);
      if constexpr (kMode == 1) {
        const auto y = __hadd(out[m * N + n], __float2bfloat16(v));
        out[m * N + n] = y;
        if (n < 2048)
          sub_in[m * 2048 + n] = y;
      } else {
        out[m * N + n] = __float2bfloat16(v);
      }
    }
  }
}

// Sub-warp dp4a GEMV for other short-K shapes (K <= 512):
// 16 lanes per output row -> 2 rows/warp, 8 rows/block, 100% lanes active!
template <int kM>
__global__ void __launch_bounds__(128, 8)
    int8_gemv_dp4a_shortk_kernel(const int8_t *__restrict__ x_int8,
                                 const float *__restrict__ x_scales,
                                 const int8_t *__restrict__ w_int8,
                                 const float *__restrict__ w_scales,
                                 const __nv_bfloat16 *__restrict__ bias,
                                 const __nv_bfloat16 *__restrict__ residual_add,
                                 __nv_bfloat16 *__restrict__ out_bf16,
                                 int32_t N, int32_t K) {
  const int32_t half_warp_id = threadIdx.x >> 4; // 0..7
  const int32_t lane16 = threadIdx.x & 15;       // 0..15
  const int32_t row = blockIdx.x * 8 + half_warp_id;
  if (row >= N)
    return;

  const int32_t k_vec_total = K >> 4; // 16 int8 per uint4 (16 for K=256)
  const uint4 *w_row =
      reinterpret_cast<const uint4 *>(w_int8 + static_cast<size_t>(row) * K);
  const uint4 *x_base = reinterpret_cast<const uint4 *>(x_int8);

  int32_t acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    acc[m] = 0;
  }

  for (int32_t kv = lane16; kv < k_vec_total; kv += 16) {
    const uint4 wv = ld_global_cs_v4(w_row + kv);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const uint4 xv =
          __ldg(x_base + static_cast<size_t>(m) * k_vec_total + kv);
      acc[m] = __dp4a(static_cast<int>(wv.x), static_cast<int>(xv.x), acc[m]);
      acc[m] = __dp4a(static_cast<int>(wv.y), static_cast<int>(xv.y), acc[m]);
      acc[m] = __dp4a(static_cast<int>(wv.z), static_cast<int>(xv.z), acc[m]);
      acc[m] = __dp4a(static_cast<int>(wv.w), static_cast<int>(xv.w), acc[m]);
    }
  }

// Half-warp (16-lane) INT32 reduction.
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    int32_t v = acc[m];
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
      v += __shfl_xor_sync(0xFFFFFFFFu, v, offset, 16);
    }
    acc[m] = v;
  }

  if (lane16 == 0) {
    const float ws = w_scales[row];
    const float b_val = (bias != nullptr) ? __bfloat162float(bias[row]) : 0.0f;
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      float val = static_cast<float>(acc[m]) * (x_scales[m] * ws) + b_val;
      if (residual_add != nullptr) {
        val += __bfloat162float(residual_add[static_cast<size_t>(m) * N + row]);
      }
      out_bf16[static_cast<size_t>(m) * N + row] = __float2bfloat16(val);
    }
  }
}

__global__ void
splitk_reduce_epilogue_kernel(const float *__restrict__ splitk_buf,
                              const __nv_bfloat16 *__restrict__ bias,
                              const __nv_bfloat16 *__restrict__ residual_add,
                              __nv_bfloat16 *__restrict__ out_bf16, int32_t M,
                              int32_t N, int32_t split_k) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t total = M * N;
  if (idx >= total)
    return;
  const int32_t col = idx % N;
  float sum = (bias != nullptr) ? __bfloat162float(bias[col]) : 0.0f;
  const size_t stride = static_cast<size_t>(total);
  for (int32_t sk = 0; sk < split_k; ++sk) {
    sum += splitk_buf[static_cast<size_t>(sk) * stride + idx];
  }
  if (residual_add != nullptr) {
    sum += __bfloat162float(residual_add[idx]);
  }
  out_bf16[idx] = __float2bfloat16(sum);
}

// ============================================================================
// 4. Large-M (M > 8) Multi-Stage INT8 Tensor Core GEMM (mma.m16n8k32.s32.s8)
//    - Single __syncthreads() per K-tile 3-stage cp.async.cg pipeline!
//    - Double-buffered ldmatrix.x4 fragments hiding SMEM latency behind MMA!
//    - L2-friendly M-fastest CTA scheduling (shares B weights in 5 MiB L2).
//    - Dynamic tile selection (BM=64 vs BM=128) eliminating wave quantization.
// ============================================================================
template <int kBM, int kBN, int kBK, int kStages, bool kWriteSubIn = false,
          int kThreads = 256>
__global__ void __launch_bounds__(kThreads, 2) int8_gemm_mma_m16n8k32_kernel(
    const int8_t *__restrict__ A, const float *__restrict__ a_scales,
    const int8_t *__restrict__ B, const float *__restrict__ b_scales,
    const __nv_bfloat16 *__restrict__ bias,
    const __nv_bfloat16 *__restrict__ residual_add,
    __nv_bfloat16 *__restrict__ C, int32_t M, int32_t N, int32_t K,
    __nv_bfloat16 *__restrict__ sub_in = nullptr) {
  static_assert(kBK == 64, "kBK must be 64 bytes (4 x 16B chunks)");
  static_assert(kStages == 3, "Single-sync pipeline requires kStages == 3");
  constexpr int kWarpsM = 2;
  constexpr int kWarpsN = (kThreads / 32) / kWarpsM; // 4 (256T) or 2 (128T)
  constexpr int kLoadRows = kThreads / 4;            // 64 (256T) or 32 (128T)
  constexpr int kWM = kBM / kWarpsM;                 // 64, 32, or 16
  constexpr int kWN = kBN / kWarpsN;                 // 32 or 16
  constexpr int kMmaM = kWM / 16;                    // 4, 2, or 1
  constexpr int kMmaN = kWN / 8;                     // 4 or 2

  // M-fastest scheduling (blockIdx.x = M tile, blockIdx.y = N tile) so all M
  // blocks sharing the same B weight slice run together and hit L2 cache!
  const int32_t block_m = static_cast<int32_t>(blockIdx.x) * kBM;
  const int32_t block_n = static_cast<int32_t>(blockIdx.y) * kBN;

  const int32_t tid = threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  const int32_t warp_m = warp_id / kWarpsN; // 0..1
  const int32_t warp_n = warp_id % kWarpsN; // 0..kWarpsN-1

  extern __shared__ int8_t smem_raw[];
  constexpr size_t kStageABytes = kBM * kBK;
  constexpr size_t kStageBBytes = kBN * kBK;
  int8_t *sA = smem_raw;
  int8_t *sB = smem_raw + kStages * kStageABytes;

  // cp.async loader mapping: kThreads = kLoadRows * 4 chunks(16B) per pass.
  const int32_t load_row_base = tid >> 2;
  const int32_t load_chunk = tid & 3;
  const int32_t swiz_load_chunk = load_chunk ^ ((load_row_base >> 1) & 3);
  const int32_t load_k_off = load_chunk << 4;

  auto issue_stage = [&](int stage, int32_t k_tile_off) {
    int8_t *dstA = sA + stage * kStageABytes;
    int8_t *dstB = sB + stage * kStageBBytes;
#pragma unroll
    for (int r = 0; r < kBM; r += kLoadRows) {
      const int32_t row_s = r + load_row_base;
      const int32_t row_g = block_m + row_s;
      const uint32_t smem_addr =
          smem_ptr_u32(dstA + row_s * kBK + (swiz_load_chunk << 4));
      if (row_g < M) {
        cp_async_cg_16b(smem_addr, A + static_cast<size_t>(row_g) * K +
                                       k_tile_off + load_k_off);
      } else {
        cp_async_cg_16b_z(smem_addr, A, 0);
      }
    }
#pragma unroll
    for (int r = 0; r < kBN; r += kLoadRows) {
      const int32_t row_s = r + load_row_base;
      const int32_t row_g = block_n + row_s;
      const uint32_t smem_addr =
          smem_ptr_u32(dstB + row_s * kBK + (swiz_load_chunk << 4));
      if (row_g < N) {
        cp_async_cg_16b(smem_addr, B + static_cast<size_t>(row_g) * K +
                                       k_tile_off + load_k_off);
      } else {
        cp_async_cg_16b_z(smem_addr, B, 0);
      }
    }
    cp_async_commit_group();
  };

  const int32_t num_k_tiles = K / kBK;
  // Prime stages 0 and 1.
  if (num_k_tiles > 0)
    issue_stage(0, 0);
  if (num_k_tiles > 1)
    issue_stage(1, kBK);

  int32_t acc[kMmaM][kMmaN][4];
#pragma unroll
  for (int mi = 0; mi < kMmaM; ++mi) {
#pragma unroll
    for (int ni = 0; ni < kMmaN; ++ni) {
      acc[mi][ni][0] = 0;
      acc[mi][ni][1] = 0;
      acc[mi][ni][2] = 0;
      acc[mi][ni][3] = 0;
    }
  }

  const int32_t a_lane_row = (lane_id & 15);
  const int32_t a_lane_c = (lane_id >> 4);
  const int32_t b_lane_row = ((lane_id >> 4) << 3) | (lane_id & 7);
  const int32_t b_lane_c = (lane_id >> 3) & 1;

  const int32_t warp_m_base = warp_m * kWM;
  const int32_t warp_n_base = warp_n * kWN;

  // Precompute constant SMEM byte offsets (for k_half=0 and k_half=1) to keep
  // address math out of the inner MMA loop!
  uint32_t a_off0[kMmaM], a_off1[kMmaM];
#pragma unroll
  for (int mi = 0; mi < kMmaM; ++mi) {
    const int32_t r = warp_m_base + mi * 16 + a_lane_row;
    const int32_t sw0 = (0 | a_lane_c) ^ ((r >> 1) & 3);
    const int32_t sw1 = (2 | a_lane_c) ^ ((r >> 1) & 3);
    a_off0[mi] = static_cast<uint32_t>(r * kBK + (sw0 << 4));
    a_off1[mi] = static_cast<uint32_t>(r * kBK + (sw1 << 4));
  }
  uint32_t b_off0[kMmaN / 2], b_off1[kMmaN / 2];
#pragma unroll
  for (int np = 0; np < kMmaN / 2; ++np) {
    const int32_t r = warp_n_base + np * 16 + b_lane_row;
    const int32_t sw0 = (0 | b_lane_c) ^ ((r >> 1) & 3);
    const int32_t sw1 = (2 | b_lane_c) ^ ((r >> 1) & 3);
    b_off0[np] = static_cast<uint32_t>(r * kBK + (sw0 << 4));
    b_off1[np] = static_cast<uint32_t>(r * kBK + (sw1 << 4));
  }

  const uint32_t sA_base_u32 = smem_ptr_u32(sA);
  const uint32_t sB_base_u32 = smem_ptr_u32(sB);

  for (int32_t kt = 0; kt < num_k_tiles; ++kt) {
    if (kt + 1 < num_k_tiles) {
      cp_async_wait_group<1>();
    } else {
      cp_async_wait_group<0>();
    }
    // Single __syncthreads() per K-tile guarantees BOTH:
    //   1. stage (kt % 3) cp.async is visible to all warps, AND
    //   2. stage ((kt + 2) % 3) from iteration (kt - 1) is free to overwrite!
    __syncthreads();

    const int stage = kt % kStages;
    const uint32_t curA_u32 =
        sA_base_u32 + static_cast<uint32_t>(stage * kStageABytes);
    const uint32_t curB_u32 =
        sB_base_u32 + static_cast<uint32_t>(stage * kStageBBytes);

    // Issue async load for kt + 2 immediately (overlaps with all 32 MMAs!).
    const int32_t fetch_kt = kt + 2;
    if (fetch_kt < num_k_tiles) {
      issue_stage(fetch_kt % kStages, fetch_kt * kBK);
    }

    // Load k_half = 0 fragments.
    uint32_t a0[kMmaM][4], b0[kMmaN][2];
#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
      ldmatrix_x4(a0[mi], curA_u32 + a_off0[mi]);
    }
#pragma unroll
    for (int np = 0; np < kMmaN / 2; ++np) {
      uint32_t b4[4];
      ldmatrix_x4(b4, curB_u32 + b_off0[np]);
      b0[np * 2 + 0][0] = b4[0];
      b0[np * 2 + 0][1] = b4[1];
      b0[np * 2 + 1][0] = b4[2];
      b0[np * 2 + 1][1] = b4[3];
    }

    // Load k_half = 1 fragments BEFORE k_half = 0 MMAs finish (hides LDS!).
    uint32_t a1[kMmaM][4], b1[kMmaN][2];
#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
      ldmatrix_x4(a1[mi], curA_u32 + a_off1[mi]);
    }
#pragma unroll
    for (int np = 0; np < kMmaN / 2; ++np) {
      uint32_t b4[4];
      ldmatrix_x4(b4, curB_u32 + b_off1[np]);
      b1[np * 2 + 0][0] = b4[0];
      b1[np * 2 + 0][1] = b4[1];
      b1[np * 2 + 1][0] = b4[2];
      b1[np * 2 + 1][1] = b4[3];
    }

// Compute k_half = 0 MMAs.
#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
#pragma unroll
      for (int ni = 0; ni < kMmaN; ++ni) {
        mma_m16n8k32_s32_s8(acc[mi][ni], a0[mi], b0[ni], acc[mi][ni]);
      }
    }

// Compute k_half = 1 MMAs.
#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
#pragma unroll
      for (int ni = 0; ni < kMmaN; ++ni) {
        mma_m16n8k32_s32_s8(acc[mi][ni], a1[mi], b1[ni], acc[mi][ni]);
      }
    }
  }

  // Fused Epilogue: dequantize INT32 -> FP32 via (a_scale * b_scale) + bias +
  // residual_add -> vectorized __nv_bfloat162 store (zero SMEM needed!).
  const int32_t group_id = lane_id >> 2;
  const int32_t tid_g = lane_id & 3;

  float row_sc0[kMmaM], row_sc1[kMmaM];
#pragma unroll
  for (int mi = 0; mi < kMmaM; ++mi) {
    const int32_t r0 = block_m + warp_m_base + mi * 16 + group_id;
    const int32_t r1 = r0 + 8;
    row_sc0[mi] = (r0 < M) ? a_scales[r0] : 0.0f;
    row_sc1[mi] = (r1 < M) ? a_scales[r1] : 0.0f;
  }

#pragma unroll
  for (int ni = 0; ni < kMmaN; ++ni) {
    const int32_t col = block_n + warp_n_base + ni * 8 + (tid_g << 1);
    if (col >= N)
      continue;
    const float bs0 = b_scales[col + 0];
    const float bs1 = b_scales[col + 1];
    float bi0 = 0.0f, bi1 = 0.0f;
    if (bias != nullptr) {
      bi0 = __bfloat162float(bias[col + 0]);
      bi1 = __bfloat162float(bias[col + 1]);
    }

#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
      const int32_t r0 = block_m + warp_m_base + mi * 16 + group_id;
      const int32_t r1 = r0 + 8;
      if (r0 < M) {
        float v0 =
            static_cast<float>(acc[mi][ni][0]) * (row_sc0[mi] * bs0) + bi0;
        float v1 =
            static_cast<float>(acc[mi][ni][1]) * (row_sc0[mi] * bs1) + bi1;
        if constexpr (kWriteSubIn) {
          const __nv_bfloat162 res2 = *reinterpret_cast<const __nv_bfloat162 *>(
              C + static_cast<size_t>(r0) * N + col);
          const __nv_bfloat162 out2 =
              __hadd2(res2, __floats2bfloat162_rn(v0, v1));
          *reinterpret_cast<__nv_bfloat162 *>(C + static_cast<size_t>(r0) * N +
                                              col) = out2;
          if (col < 2048) {
            *reinterpret_cast<__nv_bfloat162 *>(
                sub_in + static_cast<size_t>(r0) * 2048 + col) = out2;
          }
        } else {
          if (residual_add != nullptr) {
            const __nv_bfloat162 res2 =
                *reinterpret_cast<const __nv_bfloat162 *>(
                    residual_add + static_cast<size_t>(r0) * N + col);
            v0 += __bfloat162float(res2.x);
            v1 += __bfloat162float(res2.y);
          }
          *reinterpret_cast<__nv_bfloat162 *>(C + static_cast<size_t>(r0) * N +
                                              col) =
              __floats2bfloat162_rn(v0, v1);
        }
      }
      if (r1 < M) {
        float v2 =
            static_cast<float>(acc[mi][ni][2]) * (row_sc1[mi] * bs0) + bi0;
        float v3 =
            static_cast<float>(acc[mi][ni][3]) * (row_sc1[mi] * bs1) + bi1;
        if constexpr (kWriteSubIn) {
          const __nv_bfloat162 res2 = *reinterpret_cast<const __nv_bfloat162 *>(
              C + static_cast<size_t>(r1) * N + col);
          const __nv_bfloat162 out2 =
              __hadd2(res2, __floats2bfloat162_rn(v2, v3));
          *reinterpret_cast<__nv_bfloat162 *>(C + static_cast<size_t>(r1) * N +
                                              col) = out2;
          if (col < 2048) {
            *reinterpret_cast<__nv_bfloat162 *>(
                sub_in + static_cast<size_t>(r1) * 2048 + col) = out2;
          }
        } else {
          if (residual_add != nullptr) {
            const __nv_bfloat162 res2 =
                *reinterpret_cast<const __nv_bfloat162 *>(
                    residual_add + static_cast<size_t>(r1) * N + col);
            v2 += __bfloat162float(res2.x);
            v3 += __bfloat162float(res2.y);
          }
          *reinterpret_cast<__nv_bfloat162 *>(C + static_cast<size_t>(r1) * N +
                                              col) =
              __floats2bfloat162_rn(v2, v3);
        }
      }
    }
  }
}

template <int kM>
Status launch_small_m_gemv(const int8_t *x_int8, const float *x_scales,
                           __nv_bfloat16 *out_bf16,
                           const __nv_bfloat16 *residual_add,
                           const Sm86Int8LinearWeights &w,
                           const Int8LinearWorkspace *ws, cudaStream_t stream) {
  const int32_t N = w.out_features;
  const int32_t K = w.in_features;

  if (K == 8192 && N == 256) {
    int8_gemv_longk_kernel<kM>
        <<<N, 512, 0, stream>>>(x_int8, x_scales, w.weight, w.w_scales, w.bias,
                                residual_add, out_bf16, N);
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }
  if (K == 256 && N == 8192) {
    int8_gemv_mma_shortk_kernel<0>
        <<<N / 32, 64, 0, stream>>>(x_int8, x_scales, w.weight, w.w_scales,
                                    w.bias, residual_add, out_bf16, kM, N);
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }

  // Generic short-K path uses 16 lanes per row.
  if (K <= 512 && N >= 512) {
    const int32_t n_blocks = (N + 7) / 8;
    int8_gemv_dp4a_shortk_kernel<kM>
        <<<n_blocks, 128, 0, stream>>>(x_int8, x_scales, w.weight, w.w_scales,
                                       w.bias, residual_add, out_bf16, N, K);
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }

  const int32_t n_blocks = (N + 3) / 4;

  // Use Split-K for other small-N shapes to saturate all
  // 68 SMs (target >= 512 blocks = 7.5 blocks/SM).
  int32_t split_k = 1;
  if (n_blocks < 272 && K >= 1024 && ws != nullptr &&
      ws->splitk_acc != nullptr) {
    int32_t desired = (512 + n_blocks - 1) / n_blocks;
    // Cap so every split has at least 512 bytes (1 warp step) and fits scratch.
    int32_t max_by_k = K / 512;
    int32_t max_by_ws = static_cast<int32_t>(ws->splitk_acc_elems /
                                             (static_cast<size_t>(kM) * N));
    split_k = std::min({desired, 8, max_by_k, max_by_ws});
    if (split_k < 1)
      split_k = 1;
  }

  if (split_k > 1) {
    dim3 grid(static_cast<unsigned int>(n_blocks),
              static_cast<unsigned int>(split_k));
    int8_gemv_dp4a_kernel<kM, true><<<grid, 128, 0, stream>>>(
        x_int8, x_scales, w.weight, w.w_scales, w.bias, residual_add, out_bf16,
        ws->splitk_acc, N, K, split_k);
    EDGENG_CUDA_CHECK(cudaGetLastError());

    const int32_t total = kM * N;
    const int32_t red_blocks = (total + 255) / 256;
    splitk_reduce_epilogue_kernel<<<red_blocks, 256, 0, stream>>>(
        ws->splitk_acc, w.bias, residual_add, out_bf16, kM, N, split_k);
    EDGENG_CUDA_CHECK(cudaGetLastError());
  } else if (K == 2048) {
    int8_gemv_dp4a_kernel<kM, false, 2048><<<n_blocks, 128, 0, stream>>>(
        x_int8, x_scales, w.weight, w.w_scales, w.bias, residual_add, out_bf16,
        nullptr, N, K, 1);
    EDGENG_CUDA_CHECK(cudaGetLastError());
  } else {
    int8_gemv_dp4a_kernel<kM, false><<<n_blocks, 128, 0, stream>>>(
        x_int8, x_scales, w.weight, w.w_scales, w.bias, residual_add, out_bf16,
        nullptr, N, K, 1);
    EDGENG_CUDA_CHECK(cudaGetLastError());
  }
  return Status::ok();
}

template <bool kWriteSubIn>
Status launch_large_m_gemm(const int8_t *x_int8, const float *x_scales,
                           __nv_bfloat16 *out_bf16,
                           const __nv_bfloat16 *residual_add, int32_t M,
                           const Sm86Int8LinearWeights &weights,
                           __nv_bfloat16 *sub_in, cudaStream_t stream) {
  const int32_t N = weights.out_features;
  const int32_t K = weights.in_features;
  const int32_t tiles_64x128 = ((M + 63) / 64) * ((N + 127) / 128);
  const int32_t tiles_128 = ((M + 127) / 128) * ((N + 127) / 128);
  const bool use_small_32x32 = (tiles_64x128 < 34) && (N <= 512);
  const bool use_bm64 = (M <= 64) || (tiles_128 < 256);

  if (use_small_32x32) {
    // High-occupancy small tile (128 CTAs for M=512, N=256, K=8192 instead of
    // 16 CTAs!) to saturate all 68 SMs on narrow long-K prefill projections.
    constexpr int kBM = 32, kBN = 32, kBK = 64, kStages = 3, kThreads = 128;
    constexpr size_t kSmemBytes = kStages * (kBM + kBN) * kBK; // 12 KB
    dim3 grid(static_cast<unsigned int>((M + kBM - 1) / kBM),
              static_cast<unsigned int>((N + kBN - 1) / kBN));
    int8_gemm_mma_m16n8k32_kernel<kBM, kBN, kBK, kStages, kWriteSubIn, kThreads>
        <<<grid, kThreads, kSmemBytes, stream>>>(
            x_int8, x_scales, weights.weight, weights.w_scales, weights.bias,
            residual_add, out_bf16, M, N, K, sub_in);
    EDGENG_CUDA_CHECK(cudaGetLastError());
  } else if (use_bm64) {
    constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3;
    constexpr size_t kSmemBytes = kStages * (kBM + kBN) * kBK; // 36 KB
    dim3 grid(static_cast<unsigned int>((M + kBM - 1) / kBM),
              static_cast<unsigned int>((N + kBN - 1) / kBN));
    int8_gemm_mma_m16n8k32_kernel<kBM, kBN, kBK, kStages, kWriteSubIn>
        <<<grid, 256, kSmemBytes, stream>>>(
            x_int8, x_scales, weights.weight, weights.w_scales, weights.bias,
            residual_add, out_bf16, M, N, K, sub_in);
    EDGENG_CUDA_CHECK(cudaGetLastError());
  } else {
    constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3;
    constexpr size_t kSmemBytes = kStages * (kBM + kBN) * kBK; // 48 KB
    static uint32_t s_attr_dev_mask = 0u;
    int dev = 0;
    EDGENG_CUDA_CHECK(cudaGetDevice(&dev));
    if ((s_attr_dev_mask & (1u << (dev & 31))) == 0u) {
      EDGENG_CUDA_CHECK(cudaFuncSetAttribute(
          int8_gemm_mma_m16n8k32_kernel<kBM, kBN, kBK, kStages, kWriteSubIn>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(kSmemBytes)));
      s_attr_dev_mask |= (1u << (dev & 31));
    }
    dim3 grid(static_cast<unsigned int>((M + kBM - 1) / kBM),
              static_cast<unsigned int>((N + kBN - 1) / kBN));
    int8_gemm_mma_m16n8k32_kernel<kBM, kBN, kBK, kStages, kWriteSubIn>
        <<<grid, 256, kSmemBytes, stream>>>(
            x_int8, x_scales, weights.weight, weights.w_scales, weights.bias,
            residual_add, out_bf16, M, N, K, sub_in);
    EDGENG_CUDA_CHECK(cudaGetLastError());
  }
  return Status::ok();
}

Status launch_mhc_down_up_tail(__nv_bfloat16 *x_hc,
                               const Sm86Int8LinearWeights &down,
                               const Sm86Int8LinearWeights &up,
                               __nv_bfloat16 *sub_in, int32_t num_tokens,
                               const Sm86MhcWorkspace &ws,
                               cudaStream_t stream) {
  auto status = launch_int8_linear(ws.norm_int8, ws.norm_scales, ws.down_bf16,
                                   nullptr, num_tokens, down, nullptr, stream);
  if (!status.is_ok())
    return status;

  if (num_tokens <= 8) {
    int8_gemv_mma_shortk_kernel<1><<<64, 256, 0, stream>>>(
        nullptr, nullptr, up.weight, up.w_scales, up.bias, nullptr, x_hc,
        num_tokens, 8192, sub_in, ws.down_bf16);
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }

  // Prefill (M > 8): reuse ws.norm_int8 [M, 256] & ws.norm_scales [M] (dead
  // after down projection!) and fuse x_hc += up_out + stream-0 copy to sub_in!
  const int32_t qblocks = (num_tokens + 7) / 8;
  mhc_quant_down_batch_kernel<<<qblocks, 256, 0, stream>>>(
      ws.down_bf16, ws.norm_int8, ws.norm_scales, num_tokens);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return launch_large_m_gemm<true>(ws.norm_int8, ws.norm_scales, x_hc, nullptr,
                                   num_tokens, up, sub_in, stream);
}

} // namespace

Status quantize_bf16_weights_per_channel_int8(const __nv_bfloat16 *w_bf16,
                                              int8_t *w_int8, float *w_scales,
                                              int32_t N, int32_t K,
                                              cudaStream_t stream) {
  if (N <= 0 || K <= 0 || (K % 8) != 0) {
    return Status::error(-1, "Invalid dimensions for INT8 weight quantization");
  }
  quantize_bf16_weights_kernel<<<N, 256, 0, stream>>>(w_bf16, w_int8, w_scales,
                                                      N, K);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status fused_rmsnorm_quant_int8(const __nv_bfloat16 *x_bf16,
                                __nv_bfloat16 *residual_inout,
                                const __nv_bfloat16 *norm_weight,
                                int8_t *out_int8, float *out_scales,
                                int32_t num_tokens, int32_t hidden_size,
                                float eps, float rms_weight_offset,
                                cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  if ((hidden_size % 8) != 0) {
    return Status::error(-1, "hidden_size must be a multiple of 8");
  }
  if (hidden_size == 2048) {
    if (residual_inout != nullptr) {
      fused_rmsnorm_quant_int8_h2048_kernel<true>
          <<<num_tokens, 256, 0, stream>>>(x_bf16, residual_inout, norm_weight,
                                           out_int8, out_scales, eps,
                                           rms_weight_offset);
    } else {
      fused_rmsnorm_quant_int8_h2048_kernel<false>
          <<<num_tokens, 256, 0, stream>>>(x_bf16, nullptr, norm_weight,
                                           out_int8, out_scales, eps,
                                           rms_weight_offset);
    }
  } else {
    if (residual_inout != nullptr) {
      fused_rmsnorm_quant_int8_generic_kernel<true>
          <<<num_tokens, 256, 0, stream>>>(x_bf16, residual_inout, norm_weight,
                                           out_int8, out_scales, hidden_size,
                                           eps, rms_weight_offset);
    } else {
      fused_rmsnorm_quant_int8_generic_kernel<false>
          <<<num_tokens, 256, 0, stream>>>(x_bf16, nullptr, norm_weight,
                                           out_int8, out_scales, hidden_size,
                                           eps, rms_weight_offset);
    }
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_int8_linear(const int8_t *x_int8, const float *x_scales,
                          __nv_bfloat16 *out_bf16,
                          const __nv_bfloat16 *residual_add, int32_t M,
                          const Sm86Int8LinearWeights &weights,
                          const Int8LinearWorkspace *ws, cudaStream_t stream) {
  if (M <= 0)
    return Status::ok();
  const int32_t N = weights.out_features;
  const int32_t K = weights.in_features;
  if ((N % 16) != 0 || (K % 64) != 0) {
    return Status::error(-1,
                         "Sm86Int8Linear requires N % 16 == 0 and K % 64 == 0");
  }

  switch (M) {
  case 1:
    return launch_small_m_gemv<1>(x_int8, x_scales, out_bf16, residual_add,
                                  weights, ws, stream);
  case 2:
    return launch_small_m_gemv<2>(x_int8, x_scales, out_bf16, residual_add,
                                  weights, ws, stream);
  case 3:
    return launch_small_m_gemv<3>(x_int8, x_scales, out_bf16, residual_add,
                                  weights, ws, stream);
  case 4:
    return launch_small_m_gemv<4>(x_int8, x_scales, out_bf16, residual_add,
                                  weights, ws, stream);
  case 5:
    return launch_small_m_gemv<5>(x_int8, x_scales, out_bf16, residual_add,
                                  weights, ws, stream);
  case 6:
    return launch_small_m_gemv<6>(x_int8, x_scales, out_bf16, residual_add,
                                  weights, ws, stream);
  case 7:
    return launch_small_m_gemv<7>(x_int8, x_scales, out_bf16, residual_add,
                                  weights, ws, stream);
  case 8:
    return launch_small_m_gemv<8>(x_int8, x_scales, out_bf16, residual_add,
                                  weights, ws, stream);
  default:
    break;
  }

  // Large-M INT8 Tensor Core GEMM (mma.m16n8k32.s32.s8, 3-stage cp.async.cg).
  // Pick BM=64 vs BM=128 to minimize wave-quantization tail on 68 SMs (136
  // resident blocks at 2 blocks/SM) while maximizing arithmetic intensity.
  return launch_large_m_gemm<false>(x_int8, x_scales, out_bf16, residual_add, M,
                                    weights, nullptr, stream);
}

Status launch_int8_shortk_silu_linear(const __nv_bfloat16 *x_bf16,
                                      float pre_scale, __nv_bfloat16 *out_bf16,
                                      int32_t M,
                                      const Sm86Int8LinearWeights &weights,
                                      cudaStream_t stream) {
  if (M <= 0)
    return Status::ok();
  const int32_t N = weights.out_features;
  const int32_t K = weights.in_features;
  if (M > 8 || K != 256 || (N % 128) != 0) {
    return Status::error(
        -1, "launch_int8_shortk_silu_linear requires M<=8, K=256, N%128==0");
  }
  int8_gemv_mma_shortk_kernel<2><<<N / 128, 256, 0, stream>>>(
      nullptr, nullptr, weights.weight, weights.w_scales, weights.bias, nullptr,
      out_bf16, M, N, nullptr, x_bf16, pre_scale);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_mhc_int8_pre_mix(
    __nv_bfloat16 *x_hc, const __nv_bfloat16 *norm_weight,
    const __nv_bfloat16 *block_inject_w, const Sm86Int8LinearWeights &down,
    const Sm86Int8LinearWeights &up, __nv_bfloat16 *sub_in, float *alpha_inj,
    int32_t num_tokens, float eps, float weight_offset,
    const Sm86MhcWorkspace &ws, cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  if (down.in_features != 8192 || down.out_features != 256 ||
      up.in_features != 256 || up.out_features != 8192 || !x_hc ||
      !norm_weight || !block_inject_w || !alpha_inj || !sub_in ||
      !down.weight || !up.weight || !down.w_scales || !up.w_scales ||
      !ws.norm_int8 || !ws.norm_scales || !ws.down_bf16)
    return Status::error(-1, "Invalid INT8 mHC dimensions or workspace");
  if (num_tokens <= 8) {
    mhc_norm_quant_inject_kernel<<<dim3(num_tokens, 5), 1024, 0, stream>>>(
        x_hc, norm_weight, block_inject_w, ws.norm_int8, ws.norm_scales,
        alpha_inj, eps, weight_offset);
  } else {
    mhc_norm_quant_inject_single_cta_kernel<false>
        <<<num_tokens, 1024, 0, stream>>>(
            x_hc, x_hc, nullptr, nullptr, nullptr, nullptr, nullptr,
            norm_weight, block_inject_w, ws.norm_int8, ws.norm_scales,
            alpha_inj, eps, weight_offset);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return launch_mhc_down_up_tail(x_hc, down, up, sub_in, num_tokens, ws,
                                 stream);
}

Status launch_mhc_post_inject_and_pre_mix(
    const __nv_bfloat16 *x_hc_in, __nv_bfloat16 *x_hc_out,
    const __nv_bfloat16 *sub_out, const __nv_bfloat16 *peer_out,
    const __nv_bfloat16 *shared_out, const float *shared_gate_logit,
    const float *prev_alpha_inj, const __nv_bfloat16 *next_norm_weight,
    const __nv_bfloat16 *next_block_inject_w,
    const Sm86Int8LinearWeights &next_down,
    const Sm86Int8LinearWeights &next_up, __nv_bfloat16 *next_sub_in,
    float *next_alpha_inj, int32_t num_tokens, float eps, float weight_offset,
    const Sm86MhcWorkspace &ws, cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  if (next_down.in_features != 8192 || next_down.out_features != 256 ||
      next_up.in_features != 256 || next_up.out_features != 8192 || !x_hc_in ||
      !x_hc_out || !sub_out || !prev_alpha_inj || !next_norm_weight ||
      !next_block_inject_w || !next_alpha_inj || !next_sub_in ||
      !next_down.weight || !next_up.weight || !next_down.w_scales ||
      !next_up.w_scales || !ws.norm_int8 || !ws.norm_scales || !ws.down_bf16) {
    return Status::error(-1,
                         "Invalid fused PostInject+PreMix mHC args/workspace");
  }

  if (num_tokens <= 8 && x_hc_in != x_hc_out) {
    mhc_post_inject_norm_quant_5cta_kernel<<<dim3(num_tokens, 5), 1024, 0,
                                             stream>>>(
        x_hc_in, x_hc_out, sub_out, peer_out, shared_out, shared_gate_logit,
        prev_alpha_inj, next_norm_weight, next_block_inject_w, ws.norm_int8,
        ws.norm_scales, next_alpha_inj, eps, weight_offset);
  } else {
    mhc_norm_quant_inject_single_cta_kernel<true>
        <<<num_tokens, 1024, 0, stream>>>(
            x_hc_in, x_hc_out, sub_out, peer_out, shared_out, shared_gate_logit,
            prev_alpha_inj, next_norm_weight, next_block_inject_w, ws.norm_int8,
            ws.norm_scales, next_alpha_inj, eps, weight_offset);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return launch_mhc_down_up_tail(x_hc_out, next_down, next_up, next_sub_in,
                                 num_tokens, ws, stream);
}

} // namespace edgeng::kernels::sm86
