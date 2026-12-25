#include "edgeng/models/qwen4_moe/arch/sm86.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "edgeng/common/cuda_utils.h"
#include "sm86_ptx.cuh"

namespace edgeng::models::qwen4_moe {

namespace {

using sm86::mma_m16n8k16_f32_bf16;

__device__ __forceinline__ uint32_t smem_u32(const void *ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t r[2], uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t r[4],
                                                  uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(smem_addr));
}

__device__ __forceinline__ uint32_t pack_bf162_u32(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t *>(&v);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

__device__ __forceinline__ int8_t quant_sym_i8(float v, float inv_scale) {
  int q = __float2int_rn(v * inv_scale);
  q = max(-127, min(127, q));
  return static_cast<int8_t>(q);
}

// ============================================================================
// 1. Standard BF16 RMSNorm (+ optional Residual Add + optional INT8 Quant)
// ============================================================================
__global__ void __launch_bounds__(256, 4)
    dflash2_rmsnorm_h2048_kernel(const __nv_bfloat16 *__restrict__ x,
                                 __nv_bfloat16 *__restrict__ residual_inout,
                                 const __nv_bfloat16 *__restrict__ weight,
                                 __nv_bfloat16 *__restrict__ out_bf16,
                                 int8_t *__restrict__ out_int8,
                                 float *__restrict__ out_scales, float eps) {
  constexpr int32_t kH = 2048;
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255 -> 8 elems
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const auto *x_v =
      reinterpret_cast<const uint4 *>(x + static_cast<size_t>(t) * kH);
  const auto *w_v = reinterpret_cast<const uint4 *>(weight);

  const uint4 xv = __ldg(x_v + tid);
  const auto *xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);

  float h[8];
  if (residual_inout != nullptr) {
    auto *r_v =
        reinterpret_cast<uint4 *>(residual_inout + static_cast<size_t>(t) * kH);
    const uint4 rv = r_v[tid];
    const auto *rb = reinterpret_cast<const __nv_bfloat162 *>(&rv);
    uint4 r_new;
    auto *rnb = reinterpret_cast<__nv_bfloat162 *>(&r_new);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 xf = __bfloat1622float2(xb[k]);
      const float2 rf = __bfloat1622float2(rb[k]);
      h[2 * k + 0] = xf.x + rf.x;
      h[2 * k + 1] = xf.y + rf.y;
      rnb[k] = __floats2bfloat162_rn(h[2 * k + 0], h[2 * k + 1]);
      // Round h to BF16 to match PyTorch eager `residual = x + residual` before
      // norm.
      const float2 hr = __bfloat1622float2(rnb[k]);
      h[2 * k + 0] = hr.x;
      h[2 * k + 1] = hr.y;
    }
    r_v[tid] = r_new;
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 xf = __bfloat1622float2(xb[k]);
      h[2 * k + 0] = xf.x;
      h[2 * k + 1] = xf.y;
    }
  }

  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    sq = fmaf(h[i], h[i], sq);
  }
  sq = warp_reduce_sum(sq);

  __shared__ float s_red[8];
  if (lane == 0) {
    s_red[warp] = sq;
  }
  __syncthreads();

  float total_sq = (lane < 8) ? s_red[lane] : 0.0f;
  total_sq = warp_reduce_sum(total_sq);
  const float inv_rms =
      rsqrtf(total_sq * (1.0f / static_cast<float>(kH)) + eps);

  const uint4 wv = __ldg(w_v + tid);
  const auto *wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);

  float y[8];
  float local_max = 0.0f;
  uint4 out_v;
  auto *ob = reinterpret_cast<__nv_bfloat162 *>(&out_v);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 wf = __bfloat1622float2(wb[k]);
    y[2 * k + 0] = h[2 * k + 0] * inv_rms * wf.x;
    y[2 * k + 1] = h[2 * k + 1] * inv_rms * wf.y;
    ob[k] = __floats2bfloat162_rn(y[2 * k + 0], y[2 * k + 1]);
    local_max = fmaxf(local_max, fabsf(y[2 * k + 0]));
    local_max = fmaxf(local_max, fabsf(y[2 * k + 1]));
  }

  if (out_bf16 != nullptr) {
    auto *dst_bf16 =
        reinterpret_cast<uint4 *>(out_bf16 + static_cast<size_t>(t) * kH);
    dst_bf16[tid] = out_v;
  }

  if (out_int8 != nullptr) {
    local_max = warp_reduce_max(local_max);
    if (lane == 0) {
      s_red[warp] = local_max;
    }
    __syncthreads();
    float gmax = (lane < 8) ? s_red[lane] : 0.0f;
    gmax = warp_reduce_max(gmax);
    const float scale = fmaxf(gmax * (1.0f / 127.0f), 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (tid == 0) {
      out_scales[t] = scale;
    }
    int8_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      q[i] = quant_sym_i8(y[i], inv_scale);
    }
    *reinterpret_cast<uint2 *>(out_int8 + static_cast<size_t>(t) * kH +
                               tid * 8) = *reinterpret_cast<const uint2 *>(q);
  }
}

__global__ void __launch_bounds__(256, 4)
    dflash2_rmsnorm_generic_kernel(const __nv_bfloat16 *__restrict__ x,
                                   __nv_bfloat16 *__restrict__ residual_inout,
                                   const __nv_bfloat16 *__restrict__ weight,
                                   __nv_bfloat16 *__restrict__ out_bf16,
                                   int8_t *__restrict__ out_int8,
                                   float *__restrict__ out_scales, int32_t H,
                                   float eps) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t vec_h = H >> 3;

  const auto *x_v =
      reinterpret_cast<const uint4 *>(x + static_cast<size_t>(t) * H);
  auto *r_v = (residual_inout != nullptr)
                  ? reinterpret_cast<uint4 *>(residual_inout +
                                              static_cast<size_t>(t) * H)
                  : nullptr;
  const auto *w_v = reinterpret_cast<const uint4 *>(weight);

  float sq = 0.0f;
  for (int32_t i = tid; i < vec_h; i += 256) {
    const uint4 xv = __ldg(x_v + i);
    const auto *xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);
    if (r_v != nullptr) {
      const uint4 rv = r_v[i];
      const auto *rb = reinterpret_cast<const __nv_bfloat162 *>(&rv);
      uint4 r_new;
      auto *rnb = reinterpret_cast<__nv_bfloat162 *>(&r_new);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 xf = __bfloat1622float2(xb[k]);
        const float2 rf = __bfloat1622float2(rb[k]);
        rnb[k] = __floats2bfloat162_rn(xf.x + rf.x, xf.y + rf.y);
        const float2 hr = __bfloat1622float2(rnb[k]);
        sq = fmaf(hr.x, hr.x, sq);
        sq = fmaf(hr.y, hr.y, sq);
      }
      r_v[i] = r_new;
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 xf = __bfloat1622float2(xb[k]);
        sq = fmaf(xf.x, xf.x, sq);
        sq = fmaf(xf.y, xf.y, sq);
      }
    }
  }
  sq = warp_reduce_sum(sq);

  __shared__ float s_red[8];
  if (lane == 0) {
    s_red[warp] = sq;
  }
  __syncthreads();
  float total_sq = (lane < 8) ? s_red[lane] : 0.0f;
  total_sq = warp_reduce_sum(total_sq);
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(H) + eps);

  const auto *src_v = (r_v != nullptr) ? r_v : x_v;
  float local_max = 0.0f;
  for (int32_t i = tid; i < vec_h; i += 256) {
    const uint4 hv = src_v[i];
    const uint4 wv = __ldg(w_v + i);
    const auto *hb = reinterpret_cast<const __nv_bfloat162 *>(&hv);
    const auto *wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
    uint4 ov;
    auto *ob = reinterpret_cast<__nv_bfloat162 *>(&ov);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 hf = __bfloat1622float2(hb[k]);
      const float2 wf = __bfloat1622float2(wb[k]);
      const float y0 = hf.x * inv_rms * wf.x;
      const float y1 = hf.y * inv_rms * wf.y;
      ob[k] = __floats2bfloat162_rn(y0, y1);
      local_max = fmaxf(local_max, fmaxf(fabsf(y0), fabsf(y1)));
    }
    if (out_bf16 != nullptr) {
      reinterpret_cast<uint4 *>(out_bf16 + static_cast<size_t>(t) * H)[i] = ov;
    }
  }

  if (out_int8 != nullptr) {
    local_max = warp_reduce_max(local_max);
    if (lane == 0) {
      s_red[warp] = local_max;
    }
    __syncthreads();
    float gmax = (lane < 8) ? s_red[lane] : 0.0f;
    gmax = warp_reduce_max(gmax);
    const float scale = fmaxf(gmax * (1.0f / 127.0f), 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (tid == 0) {
      out_scales[t] = scale;
    }
    for (int32_t i = tid; i < vec_h; i += 256) {
      const uint4 hv = src_v[i];
      const uint4 wv = __ldg(w_v + i);
      const auto *hb = reinterpret_cast<const __nv_bfloat162 *>(&hv);
      const auto *wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
      int8_t q[8];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 hf = __bfloat1622float2(hb[k]);
        const float2 wf = __bfloat1622float2(wb[k]);
        q[2 * k + 0] = quant_sym_i8(hf.x * inv_rms * wf.x, inv_scale);
        q[2 * k + 1] = quant_sym_i8(hf.y * inv_rms * wf.y, inv_scale);
      }
      *reinterpret_cast<uint2 *>(out_int8 + static_cast<size_t>(t) * H +
                                 i * 8) = *reinterpret_cast<const uint2 *>(q);
    }
  }
}

// ============================================================================
// 5. Fused SwiGLU (+ optional Dynamic Per-Token INT8 Quantization)
// ============================================================================
__global__ void __launch_bounds__(256, 4)
    dflash2_swiglu_kernel(const __nv_bfloat16 *__restrict__ gate_up,
                          __nv_bfloat16 *__restrict__ out_bf16,
                          int8_t *__restrict__ out_int8,
                          float *__restrict__ out_scales, int32_t I) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t vec_i = I >> 3;

  const auto *g_v =
      reinterpret_cast<const uint4 *>(gate_up + static_cast<size_t>(t) * 2 * I);
  const auto *u_v = reinterpret_cast<const uint4 *>(
      gate_up + static_cast<size_t>(t) * 2 * I + I);

  float local_max = 0.0f;
  for (int32_t i = tid; i < vec_i; i += 256) {
    const uint4 gv = __ldg(g_v + i);
    const uint4 uv = __ldg(u_v + i);
    const auto *gb = reinterpret_cast<const __nv_bfloat162 *>(&gv);
    const auto *ub = reinterpret_cast<const __nv_bfloat162 *>(&uv);
    uint4 ov;
    auto *ob = reinterpret_cast<__nv_bfloat162 *>(&ov);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 gf = __bfloat1622float2(gb[k]);
      const float2 uf = __bfloat1622float2(ub[k]);
      const float y0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
      const float y1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
      ob[k] = __floats2bfloat162_rn(y0, y1);
      local_max = fmaxf(local_max, fmaxf(fabsf(y0), fabsf(y1)));
    }
    if (out_bf16 != nullptr) {
      reinterpret_cast<uint4 *>(out_bf16 + static_cast<size_t>(t) * I)[i] = ov;
    }
  }

  if (out_int8 != nullptr) {
    local_max = warp_reduce_max(local_max);
    __shared__ float s_red[8];
    if (lane == 0) {
      s_red[warp] = local_max;
    }
    __syncthreads();
    float gmax = (lane < 8) ? s_red[lane] : 0.0f;
    gmax = warp_reduce_max(gmax);
    const float scale = fmaxf(gmax * (1.0f / 127.0f), 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (tid == 0) {
      out_scales[t] = scale;
    }
    for (int32_t i = tid; i < vec_i; i += 256) {
      const uint4 gv = __ldg(g_v + i);
      const uint4 uv = __ldg(u_v + i);
      const auto *gb = reinterpret_cast<const __nv_bfloat162 *>(&gv);
      const auto *ub = reinterpret_cast<const __nv_bfloat162 *>(&uv);
      int8_t q[8];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 gf = __bfloat1622float2(gb[k]);
        const float2 uf = __bfloat1622float2(ub[k]);
        const float y0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
        const float y1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
        q[2 * k + 0] = quant_sym_i8(y0, inv_scale);
        q[2 * k + 1] = quant_sym_i8(y1, inv_scale);
      }
      *reinterpret_cast<uint2 *>(out_int8 + static_cast<size_t>(t) * I +
                                 i * 8) = *reinterpret_cast<const uint2 *>(q);
    }
  }
}

// ============================================================================
// 6. Grouped Dynamic 2-Tap Depthwise Causal Convolution (H = 2048 fast path)
//    Optionally fused with residual add + standard RMSNorm and/or INT8 quant!
// ============================================================================
__global__ void __launch_bounds__(256, 4) dflash2_grouped_conv_h2048_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ delta_all,
    const __nv_bfloat16 *__restrict__ base_kernel, int32_t side,
    int32_t block_size, int32_t taps, int32_t group_size,
    __nv_bfloat16 *__restrict__ residual_inout,
    const __nv_bfloat16 *__restrict__ norm_w, float eps,
    __nv_bfloat16 *__restrict__ out_bf16, int8_t *__restrict__ out_int8,
    float *__restrict__ out_scales) {
  constexpr int32_t kH = 2048;
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255 -> 8 channels
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t ch0 = tid * 8;
  const int32_t pos = t % block_size;
  const int32_t num_groups = kH / group_size;

  // For group_size == 16 (and any multiple of 8), all 8 channels of thread
  // `tid` belong to the exact same group `g = ch0 / group_size`!
  const int32_t g = ch0 / group_size;
  const __nv_bfloat16 *delta_side =
      delta_all + (static_cast<size_t>(t) * 2 + side) * taps * num_groups;
  const __nv_bfloat16 *base_side =
      base_kernel + static_cast<size_t>(side) * taps * kH;

  const auto *x_cur_v =
      reinterpret_cast<const uint4 *>(x + static_cast<size_t>(t) * kH);
  const uint4 xv0 = __ldg(x_cur_v + tid);
  const auto *xb0 = reinterpret_cast<const __nv_bfloat162 *>(&xv0);

  const uint4 bv0 = __ldg(reinterpret_cast<const uint4 *>(base_side) + tid);
  const auto *bb0 = reinterpret_cast<const __nv_bfloat162 *>(&bv0);
  const float d0 = __bfloat162float(__ldg(delta_side + g));

  float acc[8];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 xf = __bfloat1622float2(xb0[k]);
    const float2 bf = __bfloat1622float2(bb0[k]);
    acc[2 * k + 0] = (bf.x + d0) * xf.x;
    acc[2 * k + 1] = (bf.y + d0) * xf.y;
  }

  for (int32_t tap = 1; tap < taps; ++tap) {
    if (pos >= tap) {
      const uint4 xvt = __ldg(reinterpret_cast<const uint4 *>(
                                  x + static_cast<size_t>(t - tap) * kH) +
                              tid);
      const auto *xbt = reinterpret_cast<const __nv_bfloat162 *>(&xvt);
      const uint4 bvt = __ldg(reinterpret_cast<const uint4 *>(
                                  base_side + static_cast<size_t>(tap) * kH) +
                              tid);
      const auto *bbt = reinterpret_cast<const __nv_bfloat162 *>(&bvt);
      const float dt =
          __bfloat162float(__ldg(delta_side + tap * num_groups + g));
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 xf = __bfloat1622float2(xbt[k]);
        const float2 bf = __bfloat1622float2(bbt[k]);
        acc[2 * k + 0] = fmaf(bf.x + dt, xf.x, acc[2 * k + 0]);
        acc[2 * k + 1] = fmaf(bf.y + dt, xf.y, acc[2 * k + 1]);
      }
    }
  }

  // Round conv output once to BF16 (matching _dflash_grouped_conv_kernel).
  uint4 conv_v;
  auto *cb = reinterpret_cast<__nv_bfloat162 *>(&conv_v);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    cb[k] = __floats2bfloat162_rn(acc[2 * k + 0], acc[2 * k + 1]);
  }

  __shared__ float s_red[8];

  // Path A: Fused finish + residual add + RMSNorm (and optional INT8 quant).
  if (residual_inout != nullptr && norm_w != nullptr) {
    auto *r_v =
        reinterpret_cast<uint4 *>(residual_inout + static_cast<size_t>(t) * kH);
    const uint4 rv = r_v[tid];
    const auto *rb = reinterpret_cast<const __nv_bfloat162 *>(&rv);
    uint4 r_new;
    auto *rnb = reinterpret_cast<__nv_bfloat162 *>(&r_new);
    float h[8];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 cf = __bfloat1622float2(cb[k]);
      const float2 rf = __bfloat1622float2(rb[k]);
      rnb[k] = __floats2bfloat162_rn(cf.x + rf.x, cf.y + rf.y);
      const float2 hr = __bfloat1622float2(rnb[k]);
      h[2 * k + 0] = hr.x;
      h[2 * k + 1] = hr.y;
      sq = fmaf(hr.x, hr.x, sq);
      sq = fmaf(hr.y, hr.y, sq);
    }
    r_v[tid] = r_new;

    sq = warp_reduce_sum(sq);
    if (lane == 0) {
      s_red[warp] = sq;
    }
    __syncthreads();
    float total_sq = (lane < 8) ? s_red[lane] : 0.0f;
    total_sq = warp_reduce_sum(total_sq);
    const float inv_rms =
        rsqrtf(total_sq * (1.0f / static_cast<float>(kH)) + eps);

    const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(norm_w) + tid);
    const auto *wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
    float y[8];
    float local_max = 0.0f;
    uint4 ov;
    auto *ob = reinterpret_cast<__nv_bfloat162 *>(&ov);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 wf = __bfloat1622float2(wb[k]);
      y[2 * k + 0] = h[2 * k + 0] * inv_rms * wf.x;
      y[2 * k + 1] = h[2 * k + 1] * inv_rms * wf.y;
      ob[k] = __floats2bfloat162_rn(y[2 * k + 0], y[2 * k + 1]);
      local_max =
          fmaxf(local_max, fmaxf(fabsf(y[2 * k + 0]), fabsf(y[2 * k + 1])));
    }
    if (out_bf16 != nullptr) {
      reinterpret_cast<uint4 *>(out_bf16 + static_cast<size_t>(t) * kH)[tid] =
          ov;
    }
    if (out_int8 != nullptr) {
      local_max = warp_reduce_max(local_max);
      if (lane == 0) {
        s_red[warp] = local_max;
      }
      __syncthreads();
      float gmax = (lane < 8) ? s_red[lane] : 0.0f;
      gmax = warp_reduce_max(gmax);
      const float scale = fmaxf(gmax * (1.0f / 127.0f), 1e-12f);
      const float inv_scale = 1.0f / scale;
      if (tid == 0) {
        out_scales[t] = scale;
      }
      int8_t q[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        q[i] = quant_sym_i8(y[i], inv_scale);
      }
      *reinterpret_cast<uint2 *>(out_int8 + static_cast<size_t>(t) * kH +
                                 tid * 8) = *reinterpret_cast<const uint2 *>(q);
    }
    return;
  }

  // Path B: Plain conv output (optionally with residual add and/or INT8 quant).
  float y[8];
  float local_max = 0.0f;
  if (residual_inout != nullptr) {
    auto *r_v =
        reinterpret_cast<uint4 *>(residual_inout + static_cast<size_t>(t) * kH);
    const uint4 rv = r_v[tid];
    const auto *rb = reinterpret_cast<const __nv_bfloat162 *>(&rv);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 cf = __bfloat1622float2(cb[k]);
      const float2 rf = __bfloat1622float2(rb[k]);
      cb[k] = __floats2bfloat162_rn(cf.x + rf.x, cf.y + rf.y);
      const float2 yf = __bfloat1622float2(cb[k]);
      y[2 * k + 0] = yf.x;
      y[2 * k + 1] = yf.y;
      local_max = fmaxf(local_max, fmaxf(fabsf(yf.x), fabsf(yf.y)));
    }
    r_v[tid] = conv_v;
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 yf = __bfloat1622float2(cb[k]);
      y[2 * k + 0] = yf.x;
      y[2 * k + 1] = yf.y;
      local_max = fmaxf(local_max, fmaxf(fabsf(yf.x), fabsf(yf.y)));
    }
  }

  if (out_bf16 != nullptr) {
    reinterpret_cast<uint4 *>(out_bf16 + static_cast<size_t>(t) * kH)[tid] =
        conv_v;
  }
  if (out_int8 != nullptr) {
    local_max = warp_reduce_max(local_max);
    if (lane == 0) {
      s_red[warp] = local_max;
    }
    __syncthreads();
    float gmax = (lane < 8) ? s_red[lane] : 0.0f;
    gmax = warp_reduce_max(gmax);
    const float scale = fmaxf(gmax * (1.0f / 127.0f), 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (tid == 0) {
      out_scales[t] = scale;
    }
    int8_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      q[i] = quant_sym_i8(y[i], inv_scale);
    }
    *reinterpret_cast<uint2 *>(out_int8 + static_cast<size_t>(t) * kH +
                               tid * 8) = *reinterpret_cast<const uint2 *>(q);
  }
}

// ============================================================================
// 4. Tensor-Core Causal Sliding-Window GQA FlashDecode (D = 128, win = 2048)
//    1 CTA per (split, kv_head_grp, b), 4 warps (128 threads) process up to
//    64 queries (block_size x gqa_ratio = 8 x 8) sharing ONE K/V tile in SMEM
//    via sm_86 BF16 mma.sync.m16n8k16 + XOR-swizzled ldmatrix!
// ============================================================================
__global__ void __launch_bounds__(128, 4) dflash2_sliding_attn_split_kernel(
    const __nv_bfloat16 *__restrict__ q_blk,
    const __nv_bfloat16 *__restrict__ k_blk,
    const __nv_bfloat16 *__restrict__ v_blk,
    __nv_bfloat16 *const *__restrict__ d_k_rings,
    __nv_bfloat16 *const *__restrict__ d_v_rings,
    const int32_t *__restrict__ d_prefix_lens, int32_t block_size,
    int32_t h_q_l, int32_t h_kv_l, int32_t grp_heads, int32_t num_grps_per_kv,
    int32_t window_size, int32_t ring_cap, float *__restrict__ part_m,
    float *__restrict__ part_l, float *__restrict__ part_o) {
  constexpr int32_t kTile = 32;
  constexpr int32_t kD = 128;
  constexpr float kScale = 0.08838834764831844f; // 1 / sqrt(128)

  const int32_t split = static_cast<int32_t>(blockIdx.x);
  const int32_t kv_grp = static_cast<int32_t>(blockIdx.y);
  const int32_t b = static_cast<int32_t>(blockIdx.z);

  const int32_t h_kv = kv_grp / num_grps_per_kv;
  const int32_t grp_id = kv_grp - h_kv * num_grps_per_kv;
  const int32_t gqa_ratio = h_q_l / h_kv_l;
  const int32_t head_beg = grp_id * grp_heads;
  const int32_t head_cnt = min(grp_heads, gqa_ratio - head_beg);
  const int32_t q_rows = block_size * head_cnt;

  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..127
  const int32_t warp = tid >> 5;                         // 0..3
  const int32_t lane = tid & 31;                         // 0..31
  const int32_t gid = lane >> 2;                         // 0..7
  const int32_t tig = lane & 3;                          // 0..3

  const int32_t prefix_len = d_prefix_lens[b];
  const int32_t window_left = window_size - 1;
  const int32_t ctx_start = max(0, prefix_len - window_left);
  const int32_t ctx_len = max(0, prefix_len - ctx_start);

  const int32_t per_split =
      (ctx_len + kDFlash2AttnSplits - 1) / kDFlash2AttnSplits;
  const int32_t s_beg = ctx_start + min(ctx_len, split * per_split);
  const int32_t s_end = ctx_start + min(ctx_len, (split + 1) * per_split);
  const bool do_in_block = (split == kDFlash2AttnSplits - 1);

  const int32_t r0 = warp * 16 + gid;
  const int32_t r1 = r0 + 8;

  // Early exit for completely empty splits (only write sentinel m/l).
  if (s_beg >= s_end && !do_in_block) {
    if (tig == 0) {
      if (r0 < q_rows) {
        const int32_t j0 = r0 / head_cnt;
        const int32_t h0 = h_kv * gqa_ratio + head_beg + (r0 - j0 * head_cnt);
        const size_t p_idx =
            (static_cast<size_t>(b * block_size + j0) * h_q_l + h0) *
                kDFlash2AttnSplits +
            split;
        part_m[p_idx] = -INFINITY;
        part_l[p_idx] = 0.0f;
      }
      if (r1 < q_rows) {
        const int32_t j1 = r1 / head_cnt;
        const int32_t h1 = h_kv * gqa_ratio + head_beg + (r1 - j1 * head_cnt);
        const size_t p_idx =
            (static_cast<size_t>(b * block_size + j1) * h_q_l + h1) *
                kDFlash2AttnSplits +
            split;
        part_m[p_idx] = -INFINITY;
        part_l[p_idx] = 0.0f;
      }
    }
    return;
  }

  // Load warp's 16 x 128 BF16 Q tile permanently into registers (rQ[8][4]).
  uint32_t rQ[8][4];
  const int32_t j0 = (r0 < q_rows) ? (r0 / head_cnt) : -1;
  const int32_t h0 =
      (r0 < q_rows) ? (h_kv * gqa_ratio + head_beg + (r0 - j0 * head_cnt)) : 0;
  const int32_t j1 = (r1 < q_rows) ? (r1 / head_cnt) : -1;
  const int32_t h1 =
      (r1 < q_rows) ? (h_kv * gqa_ratio + head_beg + (r1 - j1 * head_cnt)) : 0;

  const __nv_bfloat16 *q_ptr0 =
      (j0 >= 0) ? (q_blk +
                   (static_cast<size_t>(b * block_size + j0) * h_q_l + h0) * kD)
                : nullptr;
  const __nv_bfloat16 *q_ptr1 =
      (j1 >= 0) ? (q_blk +
                   (static_cast<size_t>(b * block_size + j1) * h_q_l + h1) * kD)
                : nullptr;

#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    const int col0 = ks * 16 + tig * 2;
    const int col1 = col0 + 8;
    rQ[ks][0] =
        q_ptr0 ? *reinterpret_cast<const uint32_t *>(q_ptr0 + col0) : 0u;
    rQ[ks][1] =
        q_ptr1 ? *reinterpret_cast<const uint32_t *>(q_ptr1 + col0) : 0u;
    rQ[ks][2] =
        q_ptr0 ? *reinterpret_cast<const uint32_t *>(q_ptr0 + col1) : 0u;
    rQ[ks][3] =
        q_ptr1 ? *reinterpret_cast<const uint32_t *>(q_ptr1 + col1) : 0u;
  }

  const int32_t min_p0 = (j0 >= 0) ? (prefix_len + j0 - window_left) : 0;
  const int32_t min_p1 = (j1 >= 0) ? (prefix_len + j1 - window_left) : 0;

  float m0 = -INFINITY;
  float m1 = -INFINITY;
  float l0 = 0.0f;
  float l1 = 0.0f;
  float o_acc[16][4];
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    o_acc[dt][0] = 0.0f;
    o_acc[dt][1] = 0.0f;
    o_acc[dt][2] = 0.0f;
    o_acc[dt][3] = 0.0f;
  }

  // XOR-swizzled SMEM for 32 x 128 BF16 K and V (16 KiB total, 0 bank
  // conflicts).
  __shared__ alignas(16) __nv_bfloat16 s_K[kTile][kD];
  __shared__ alignas(16) __nv_bfloat16 s_V[kTile][kD];

  auto process_tile = [&](int32_t tile_n, int32_t tile_beg,
                          bool is_causal_blk) {
    float s_tile[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      s_tile[t][0] = 0.0f;
      s_tile[t][1] = 0.0f;
      s_tile[t][2] = 0.0f;
      s_tile[t][3] = 0.0f;
      const int32_t k_row = t * 8 + (lane & 7);
      const int32_t k_sub_c = (lane >> 3) & 1; // 0 for lanes 0..7, 1 for 8..15
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int32_t chunk = (ks * 2 + k_sub_c) ^ (k_row & 7);
        uint32_t rB[2];
        ldmatrix_x2(rB, smem_u32(&s_K[k_row][chunk * 8]));
        mma_m16n8k16_f32_bf16(s_tile[t], rQ[ks], rB, s_tile[t]);
      }
    }

    // Apply scale + sliding-window / causal mask and find 32-token tile max.
    float mt0 = -INFINITY;
    float mt1 = -INFINITY;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int32_t u0 = t * 8 + tig * 2;
      const int32_t u1 = u0 + 1;
      bool v00, v01, v10, v11;
      if (is_causal_blk) {
        v00 = (j0 >= 0) && (u0 <= j0);
        v01 = (j0 >= 0) && (u1 <= j0);
        v10 = (j1 >= 0) && (u0 <= j1);
        v11 = (j1 >= 0) && (u1 <= j1);
      } else {
        const int32_t p0 = tile_beg + u0;
        const int32_t p1 = tile_beg + u1;
        v00 = (j0 >= 0) && (u0 < tile_n) && (p0 >= min_p0);
        v01 = (j0 >= 0) && (u1 < tile_n) && (p1 >= min_p0);
        v10 = (j1 >= 0) && (u0 < tile_n) && (p0 >= min_p1);
        v11 = (j1 >= 0) && (u1 < tile_n) && (p1 >= min_p1);
      }
      s_tile[t][0] = v00 ? (s_tile[t][0] * kScale) : -INFINITY;
      s_tile[t][1] = v01 ? (s_tile[t][1] * kScale) : -INFINITY;
      s_tile[t][2] = v10 ? (s_tile[t][2] * kScale) : -INFINITY;
      s_tile[t][3] = v11 ? (s_tile[t][3] * kScale) : -INFINITY;
      mt0 = fmaxf(mt0, fmaxf(s_tile[t][0], s_tile[t][1]));
      mt1 = fmaxf(mt1, fmaxf(s_tile[t][2], s_tile[t][3]));
    }
    // 4-lane reduction across tig = 0..3 within each groupID!
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

    const bool has0 = (mt0 > -1e30f);
    const bool has1 = (mt1 > -1e30f);
    const float m_new0 = has0 ? fmaxf(m0, mt0) : m0;
    const float m_new1 = has1 ? fmaxf(m1, mt1) : m1;
    const float alpha0 = (has0 && m0 > -1e30f) ? __expf(m0 - m_new0) : 1.0f;
    const float alpha1 = (has1 && m1 > -1e30f) ? __expf(m1 - m_new1) : 1.0f;

#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      o_acc[dt][0] *= alpha0;
      o_acc[dt][1] *= alpha0;
      o_acc[dt][2] *= alpha1;
      o_acc[dt][3] *= alpha1;
    }

    float sp0 = 0.0f;
    float sp1 = 0.0f;
    uint32_t rP[2][4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const float p00 = (has0 && s_tile[t][0] > -1e30f)
                            ? __expf(s_tile[t][0] - m_new0)
                            : 0.0f;
      const float p01 = (has0 && s_tile[t][1] > -1e30f)
                            ? __expf(s_tile[t][1] - m_new0)
                            : 0.0f;
      const float p10 = (has1 && s_tile[t][2] > -1e30f)
                            ? __expf(s_tile[t][2] - m_new1)
                            : 0.0f;
      const float p11 = (has1 && s_tile[t][3] > -1e30f)
                            ? __expf(s_tile[t][3] - m_new1)
                            : 0.0f;
      sp0 += p00 + p01;
      sp1 += p10 + p11;

      const int k_sub = t >> 1;
      const int half = t & 1;
      rP[k_sub][half * 2 + 0] = pack_bf162_u32(p00, p01);
      rP[k_sub][half * 2 + 1] = pack_bf162_u32(p10, p11);
    }
    sp0 += __shfl_xor_sync(0xFFFFFFFFu, sp0, 1);
    sp0 += __shfl_xor_sync(0xFFFFFFFFu, sp0, 2);
    sp1 += __shfl_xor_sync(0xFFFFFFFFu, sp1, 1);
    sp1 += __shfl_xor_sync(0xFFFFFFFFu, sp1, 2);
    if (has0) {
      l0 = l0 * alpha0 + sp0;
      m0 = m_new0;
    }
    if (has1) {
      l1 = l1 * alpha1 + sp1;
      m1 = m_new1;
    }

    // Stage 3: O[16, 128] += P[16, 32] @ V[32, 128] via ldmatrix.x4.trans!
    const int32_t v_row_in_16 = lane & 15;
    const int32_t v_c_off = lane >> 4; // 0 for lanes 0..15, 1 for 16..31
#pragma unroll
    for (int k_sub = 0; k_sub < 2; ++k_sub) {
      const int32_t v_row = k_sub * 16 + v_row_in_16;
#pragma unroll
      for (int d_pair = 0; d_pair < 8; ++d_pair) {
        const int32_t c_chunk = (d_pair * 2 + v_c_off) ^ (v_row & 7);
        uint32_t rV[4];
        ldmatrix_x4_trans(rV, smem_u32(&s_V[v_row][c_chunk * 8]));
        mma_m16n8k16_f32_bf16(o_acc[d_pair * 2 + 0], rP[k_sub], &rV[0],
                              o_acc[d_pair * 2 + 0]);
        mma_m16n8k16_f32_bf16(o_acc[d_pair * 2 + 1], rP[k_sub], &rV[2],
                              o_acc[d_pair * 2 + 1]);
      }
    }
  };

  const __nv_bfloat16 *k_ring = d_k_rings[b];
  const __nv_bfloat16 *v_ring = d_v_rings[b];
  const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

  // 1. Context ring tiles (for window <= 2048 and 64 splits, at most 1 tile!).
  for (int32_t tile_beg = s_beg; tile_beg < s_end; tile_beg += kTile) {
    const int32_t tile_n = min(kTile, s_end - tile_beg);
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int32_t idx = tid + iter * 128; // 0..511
      const int32_t r = idx >> 4;           // 0..31
      const int32_t c = idx & 15;           // 0..15
      const int32_t sw_c = c ^ (r & 7);
      if (r < tile_n) {
        const int32_t p = tile_beg + r;
        const int32_t rslot = p & (ring_cap - 1);
        const size_t kv_off =
            (static_cast<size_t>(rslot) * h_kv_l + h_kv) * kD + c * 8;
        *reinterpret_cast<uint4 *>(&s_K[r][sw_c * 8]) =
            __ldg(reinterpret_cast<const uint4 *>(k_ring + kv_off));
        *reinterpret_cast<uint4 *>(&s_V[r][sw_c * 8]) =
            __ldg(reinterpret_cast<const uint4 *>(v_ring + kv_off));
      } else {
        *reinterpret_cast<uint4 *>(&s_K[r][sw_c * 8]) = zero_u4;
        *reinterpret_cast<uint4 *>(&s_V[r][sw_c * 8]) = zero_u4;
      }
    }
    __syncthreads();
    process_tile(tile_n, tile_beg, false);
    if (tile_beg + kTile < s_end || do_in_block) {
      __syncthreads();
    }
  }

  // 2. Ephemeral causal in-block KV (handled once by the last split).
  if (do_in_block) {
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int32_t idx = tid + iter * 128;
      const int32_t r = idx >> 4;
      const int32_t c = idx & 15;
      const int32_t sw_c = c ^ (r & 7);
      if (r < block_size) {
        const size_t kv_off =
            (static_cast<size_t>(b * block_size + r) * h_kv_l + h_kv) * kD +
            c * 8;
        *reinterpret_cast<uint4 *>(&s_K[r][sw_c * 8]) =
            __ldg(reinterpret_cast<const uint4 *>(k_blk + kv_off));
        *reinterpret_cast<uint4 *>(&s_V[r][sw_c * 8]) =
            __ldg(reinterpret_cast<const uint4 *>(v_blk + kv_off));
      } else {
        *reinterpret_cast<uint4 *>(&s_K[r][sw_c * 8]) = zero_u4;
        *reinterpret_cast<uint4 *>(&s_V[r][sw_c * 8]) = zero_u4;
      }
    }
    __syncthreads();
    process_tile(block_size, 0, true);
  }

  // 3. Write partial (m, l, O) for r0 and r1.
  if (j0 >= 0) {
    const size_t p_idx =
        (static_cast<size_t>(b * block_size + j0) * h_q_l + h0) *
            kDFlash2AttnSplits +
        split;
    if (tig == 0) {
      part_m[p_idx] = m0;
      part_l[p_idx] = l0;
    }
    float *po = part_o + p_idx * kD;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int col = dt * 8 + tig * 2;
      *reinterpret_cast<float2 *>(po + col) =
          make_float2(o_acc[dt][0], o_acc[dt][1]);
    }
  }
  if (j1 >= 0) {
    const size_t p_idx =
        (static_cast<size_t>(b * block_size + j1) * h_q_l + h1) *
            kDFlash2AttnSplits +
        split;
    if (tig == 0) {
      part_m[p_idx] = m1;
      part_l[p_idx] = l1;
    }
    float *po = part_o + p_idx * kD;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int col = dt * 8 + tig * 2;
      *reinterpret_cast<float2 *>(po + col) =
          make_float2(o_acc[dt][2], o_acc[dt][3]);
    }
  }
}

__global__ void __launch_bounds__(128, 8)
    dflash2_sliding_attn_combine_kernel(const float *__restrict__ part_m,
                                        const float *__restrict__ part_l,
                                        const float *__restrict__ part_o,
                                        int32_t h_q_l,
                                        __nv_bfloat16 *__restrict__ attn_out) {
  constexpr int32_t kD = 128;
  const int32_t row = static_cast<int32_t>(blockIdx.x); // b * block_size + j
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..127
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const size_t base =
      (static_cast<size_t>(row) * h_q_l + h) * kDFlash2AttnSplits;

  __shared__ float s_sc[kDFlash2AttnSplits];
  __shared__ float s_red[4];

  float my_m = -INFINITY;
  float my_l = 0.0f;
  if (tid < kDFlash2AttnSplits) {
    my_m = __ldg(part_m + base + tid);
    my_l = __ldg(part_l + base + tid);
  }
  const float wm = warp_reduce_max(my_m);
  if (lane == 0) {
    s_red[warp] = wm;
  }
  __syncthreads();
  const float m_max =
      fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));

  float my_wl = 0.0f;
  if (tid < kDFlash2AttnSplits) {
    const float sc = (my_l > 0.0f) ? __expf(my_m - m_max) : 0.0f;
    s_sc[tid] = sc;
    my_wl = my_l * sc;
  }
  const float wl = warp_reduce_sum(my_wl);
  if (lane == 0) {
    s_red[warp] = wl;
  }
  __syncthreads();
  const float l_tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

  float acc = 0.0f;
  const float *po_base = part_o + base * kD + tid;
#pragma unroll 4
  for (int s = 0; s < kDFlash2AttnSplits; ++s) {
    const float sc = s_sc[s];
    if (sc != 0.0f) {
      acc = fmaf(__ldg(po_base + static_cast<size_t>(s) * kD), sc, acc);
    }
  }
  attn_out[(static_cast<size_t>(row) * h_q_l + h) * kD + tid] =
      __float2bfloat16(acc * inv_l);
}

// ============================================================================
// 10. Fused Candidate Selector (Merge Top-K -> Score KxK Edges -> Walk Path)
} // namespace

Status Sm86Qwen4Backend::launch_dflash2_rmsnorm(
    const __nv_bfloat16 *x, __nv_bfloat16 *residual_inout,
    const __nv_bfloat16 *weight, __nv_bfloat16 *out_bf16,
    const QuantAct *out_quant, int32_t num_tokens, int32_t hidden_size,
    float eps, cudaStream_t stream) const {
  if (num_tokens <= 0)
    return Status::ok();
  if ((hidden_size % 8) != 0) {
    return Status::error(-1, "dflash2_rmsnorm requires hidden_size % 8 == 0");
  }
  int8_t *out_int8 = (out_quant != nullptr) ? out_quant->data : nullptr;
  float *out_scales = (out_quant != nullptr) ? out_quant->scales : nullptr;
  if (hidden_size == 2048) {
    dflash2_rmsnorm_h2048_kernel<<<num_tokens, 256, 0, stream>>>(
        x, residual_inout, weight, out_bf16, out_int8, out_scales, eps);
  } else {
    dflash2_rmsnorm_generic_kernel<<<num_tokens, 256, 0, stream>>>(
        x, residual_inout, weight, out_bf16, out_int8, out_scales, hidden_size,
        eps);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status Sm86Qwen4Backend::launch_dflash2_swiglu(const __nv_bfloat16 *gate_up,
                                               __nv_bfloat16 *out_bf16,
                                               const QuantAct *out_quant,
                                               int32_t num_tokens,
                                               int32_t intermediate_size,
                                               cudaStream_t stream) const {
  if (num_tokens <= 0)
    return Status::ok();
  if ((intermediate_size % 8) != 0) {
    return Status::error(-1, "dflash2_swiglu requires I % 8 == 0");
  }
  int8_t *out_int8 = (out_quant != nullptr) ? out_quant->data : nullptr;
  float *out_scales = (out_quant != nullptr) ? out_quant->scales : nullptr;
  dflash2_swiglu_kernel<<<num_tokens, 256, 0, stream>>>(
      gate_up, out_bf16, out_int8, out_scales, intermediate_size);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status
Sm86Qwen4Backend::launch_dflash2_grouped_conv(const GroupedConvArgs &a,
                                              cudaStream_t stream) const {
  if (a.num_tokens <= 0)
    return Status::ok();
  if (a.hidden_size != 2048 || (a.group_size % 8) != 0 ||
      (a.hidden_size % a.group_size) != 0 || a.block_size <= 0 || a.taps <= 0 ||
      (a.side != 0 && a.side != 1)) {
    return Status::invalid_arg("Unsupported dflash2_grouped_conv shape");
  }
  dflash2_grouped_conv_h2048_kernel<<<a.num_tokens, 256, 0, stream>>>(
      a.x, a.delta_all, a.base_kernel, a.side, a.block_size, a.taps,
      a.group_size, a.residual_inout, a.norm_w, a.eps, a.out_bf16,
      a.out_quant.data, a.out_quant.scales);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status
Sm86Qwen4Backend::launch_dflash2_sliding_attn(const DFlash2SlidingAttnArgs &a,
                                              cudaStream_t stream) const {
  if (a.batch_size <= 0 || a.block_size <= 0)
    return Status::ok();
  if (a.ws == nullptr || a.head_dim != 128 ||
      a.block_size > kDFlash2MaxBlockSize || a.h_q_l <= 0 || a.h_kv_l <= 0 ||
      (a.h_q_l % a.h_kv_l) != 0 || a.ring_cap <= 0 ||
      (a.ring_cap & (a.ring_cap - 1)) != 0 || a.window_size > a.ring_cap) {
    return Status::invalid_arg("Invalid dflash2_sliding_attn configuration");
  }

  const int32_t gqa_ratio = a.h_q_l / a.h_kv_l;
  const int32_t grp_heads = std::min(gqa_ratio, 64 / a.block_size);
  const int32_t num_grps_per_kv = (gqa_ratio + grp_heads - 1) / grp_heads;
  dim3 grid_split(static_cast<unsigned>(kDFlash2AttnSplits),
                  static_cast<unsigned>(a.h_kv_l * num_grps_per_kv),
                  static_cast<unsigned>(a.batch_size));
  dflash2_sliding_attn_split_kernel<<<grid_split, 128, 0, stream>>>(
      a.q_blk, a.k_blk, a.v_blk, a.d_k_rings, a.d_v_rings, a.d_prefix_lens,
      a.block_size, a.h_q_l, a.h_kv_l, grp_heads, num_grps_per_kv,
      a.window_size, a.ring_cap, a.ws->attn_part_m, a.ws->attn_part_l,
      a.ws->attn_part_o);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  dim3 grid_comb(static_cast<unsigned>(a.batch_size * a.block_size),
                 static_cast<unsigned>(a.h_q_l));
  dflash2_sliding_attn_combine_kernel<<<grid_comb, 128, 0, stream>>>(
      a.ws->attn_part_m, a.ws->attn_part_l, a.ws->attn_part_o, a.h_q_l,
      a.attn_out);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

} // namespace edgeng::models::qwen4_moe
