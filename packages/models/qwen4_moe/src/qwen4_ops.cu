#include "edgeng/models/qwen4_moe/qwen4_ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "edgeng/common/cuda_utils.h"

namespace edgeng::models::qwen4_moe {

namespace {

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4 *ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

// ============================================================================
// 1. Init 4-Stream Hyper-Connection Buffer: [T, 2048] -> [T, 8192]
// ============================================================================
__global__ void qwen4_init_hc_kernel(const __nv_bfloat16 *__restrict__ embed,
                                     __nv_bfloat16 *__restrict__ x_hc,
                                     int32_t H) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t vec_h = H >> 3;
  const auto *src =
      reinterpret_cast<const uint4 *>(embed + static_cast<size_t>(tok) * H);
  auto *dst =
      reinterpret_cast<uint4 *>(x_hc + static_cast<size_t>(tok) * H * 4);
  for (int32_t i = tid; i < vec_h; i += blockDim.x) {
    const uint4 v = src[i];
    dst[0 * vec_h + i] = v;
    dst[1 * vec_h + i] = v;
    dst[2 * vec_h + i] = v;
    dst[3 * vec_h + i] = v;
  }
}

// ============================================================================
// 2. Generic BF16 -> Per-Token Symmetric INT8 Quantizer
// ============================================================================
__global__ void
quantize_bf16_rows_int8_kernel(const __nv_bfloat16 *__restrict__ src,
                               int8_t *__restrict__ dst_q,
                               float *__restrict__ dst_sc, int32_t H) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t vec_h = H >> 3;
  const auto *row =
      reinterpret_cast<const uint4 *>(src + static_cast<size_t>(tok) * H);
  auto *q_row = reinterpret_cast<uint2 *>(dst_q + static_cast<size_t>(tok) * H);

  float local_max = 0.0f;
  for (int32_t i = tid; i < vec_h; i += blockDim.x) {
    const uint4 v = row[i];
    const auto *b = reinterpret_cast<const __nv_bfloat16 *>(&v);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      local_max = fmaxf(local_max, fabsf(__bfloat162float(b[k])));
    }
  }

  __shared__ unsigned s_max[32];
  const unsigned bits =
      __reduce_max_sync(0xFFFFFFFFu, __float_as_uint(local_max));
  if (lane == 0)
    s_max[warp] = bits;
  __syncthreads();
  const int32_t nwarps = blockDim.x >> 5;
  unsigned v_u = (lane < nwarps) ? s_max[lane] : 0u;
  const float gmax = __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, v_u));
  const float scale = (gmax > 1e-8f) ? (gmax / 127.0f) : 1.0f;
  const float inv = (gmax > 1e-8f) ? (127.0f / gmax) : 0.0f;
  if (tid == 0)
    dst_sc[tok] = scale;

  for (int32_t i = tid; i < vec_h; i += blockDim.x) {
    const uint4 v = row[i];
    const auto *b = reinterpret_cast<const __nv_bfloat16 *>(&v);
    uint2 packed;
    auto *q = reinterpret_cast<int8_t *>(&packed);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int qi = __float2int_rn(__bfloat162float(b[k]) * inv);
      q[k] = static_cast<int8_t>(max(-127, min(127, qi)));
    }
    q_row[i] = packed;
  }
}

// ============================================================================
// 3. Exact Qwen4MoeTextGatedResidual Kernels (with Optional Fused PostInject)
// ============================================================================
// Grid = num_tokens, Block = 1024 threads (each thread handles 8 dims of 8192).
// Warps 0..7 -> stream 0, Warps 8..15 -> stream 1, Warps 16..23 -> stream 2,
// Warps 24..31 -> stream 3 (4 independent 2048-dim RMSNorms!).
template <bool kPostInject, bool kHasInject>
__global__ void qwen4_hc_group_norm_quant_inject_kernel(
    __nv_bfloat16 *__restrict__ x_hc,
    const __nv_bfloat16 *__restrict__ prev_sub,
    const __nv_bfloat16 *__restrict__ prev_peer,
    const __nv_bfloat16 *__restrict__ prev_shared,
    const float *__restrict__ prev_sg_logit,
    const float *__restrict__ prev_alpha,
    const __nv_bfloat16 *__restrict__ hc_norm_w,
    const __nv_bfloat16 *__restrict__ block_inject_w,
    __nv_bfloat16 *__restrict__ x_norm_bf16, int8_t *__restrict__ x_norm_int8,
    float *__restrict__ x_norm_scales, float *__restrict__ next_alpha,
    float eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..1023
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;      // 0..31
  const int32_t hc_s = tid >> 8;      // 0..3 (which stream)
  const int32_t warp_in_s = warp & 7; // 0..7 (8 warps per 2048-dim stream)
  const int32_t d8 = tid & 255;       // 0..255
  const int32_t idx = tok * 1024 + tid;

  uint4 xv = reinterpret_cast<const uint4 *>(x_hc)[idx];
  if constexpr (kPostInject) {
    const int32_t sub_idx = tok * 256 + d8;
    const uint4 sv = reinterpret_cast<const uint4 *>(prev_sub)[sub_idx];
    const auto *sb = reinterpret_cast<const __nv_bfloat162 *>(&sv);
    float y[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f2 = __bfloat1622float2(sb[k]);
      y[k * 2 + 0] = f2.x;
      y[k * 2 + 1] = f2.y;
    }
    if (prev_peer != nullptr) {
      const uint4 pv = reinterpret_cast<const uint4 *>(prev_peer)[sub_idx];
      const auto *pb = reinterpret_cast<const __nv_bfloat162 *>(&pv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f2 = __bfloat1622float2(pb[k]);
        y[k * 2 + 0] += f2.x;
        y[k * 2 + 1] += f2.y;
      }
    }
    if (prev_shared != nullptr) {
      const float sg =
          (prev_sg_logit != nullptr) ? sigmoid_f32(prev_sg_logit[tok]) : 1.0f;
      const uint4 gv = reinterpret_cast<const uint4 *>(prev_shared)[sub_idx];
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
    reinterpret_cast<uint4 *>(x_hc)[idx] = xv;
  }

  // Group RMSNorm (group_size = 2048 -> 4 independent 8-warp reductions!).
  const auto *xb = reinterpret_cast<const __nv_bfloat16 *>(&xv);
  float h[8];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    h[i] = __bfloat162float(xb[i]);
    sq = fmaf(h[i], h[i], sq);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);

  __shared__ float s_sq[4][8];
  __shared__ float s_inv_rms[4];
  if (lane == 0)
    s_sq[hc_s][warp_in_s] = sq;
  __syncthreads();

  if (warp_in_s == 0 && lane < 8) {
    float v = s_sq[hc_s][lane];
#pragma unroll
    for (int d = 4; d > 0; d >>= 1)
      v += __shfl_xor_sync(0xFFu, v, d, 8);
    if (lane == 0)
      s_inv_rms[hc_s] = rsqrtf(v * (1.0f / 2048.0f) + eps);
  }
  __syncthreads();

  const float inv_rms = s_inv_rms[hc_s];
  const uint4 gv = reinterpret_cast<const uint4 *>(hc_norm_w)[tid];
  const auto *gb = reinterpret_cast<const __nv_bfloat16 *>(&gv);

  uint4 norm_u4;
  auto *nb2 = reinterpret_cast<__nv_bfloat162 *>(&norm_u4);
  float zn[8];
  float peak = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = h[i] * inv_rms * (1.0f + __bfloat162float(gb[i]));
    zn[i] = v;
    peak = fmaxf(peak, fabsf(v));
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    nb2[k] = __floats2bfloat162_rn(zn[k * 2 + 0], zn[k * 2 + 1]);
  }
  reinterpret_cast<uint4 *>(x_norm_bf16)[idx] = norm_u4;

  // Quantize x_norm to per-token INT8 AND compute next_alpha_inj!
  __shared__ unsigned s_peak[32];
  __shared__ float s_dot[4][32];

  const unsigned pbits = __reduce_max_sync(0xFFFFFFFFu, __float_as_uint(peak));
  if (lane == 0)
    s_peak[warp] = pbits;

  if constexpr (kHasInject) {
    float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint4 wv =
          reinterpret_cast<const uint4 *>(block_inject_w)[s * 1024 + tid];
      const auto *wb = reinterpret_cast<const __nv_bfloat16 *>(&wv);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        dot[s] = fmaf(zn[i], __bfloat162float(wb[i]), dot[s]);
      }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      dot[0] += __shfl_down_sync(0xFFFFFFFFu, dot[0], d);
      dot[1] += __shfl_down_sync(0xFFFFFFFFu, dot[1], d);
      dot[2] += __shfl_down_sync(0xFFFFFFFFu, dot[2], d);
      dot[3] += __shfl_down_sync(0xFFFFFFFFu, dot[3], d);
    }
    if (lane == 0) {
      s_dot[0][warp] = dot[0];
      s_dot[1][warp] = dot[1];
      s_dot[2][warp] = dot[2];
      s_dot[3][warp] = dot[3];
    }
  }
  __syncthreads();

  if constexpr (kHasInject) {
    if (warp < 4) {
      float dv = s_dot[warp][lane];
#pragma unroll
      for (int d = 16; d > 0; d >>= 1)
        dv += __shfl_xor_sync(0xFFFFFFFFu, dv, d);
      if (lane == 0) {
        // Exact Qwen4 formula: 2.0 * sigmoid(dot / hc_count)
        next_alpha[tok * 4 + warp] = 2.0f * sigmoid_f32(dv * 0.25f);
      }
    }
  }

  const float gmax =
      __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, s_peak[lane]));
  const float scale = (gmax > 1e-8f) ? (gmax / 127.0f) : 1.0f;
  const float inv_s = (gmax > 1e-8f) ? (127.0f / gmax) : 0.0f;
  if (tid == 0)
    x_norm_scales[tok] = scale;

  uint2 packed;
  auto *q = reinterpret_cast<int8_t *>(&packed);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int qi = __float2int_rn(zn[i] * inv_s);
    q[i] = static_cast<int8_t>(max(-127, min(127, qi)));
  }
  reinterpret_cast<uint2 *>(x_norm_int8)[idx] = packed;
}

// Fused SiLU(down / 4.0) + Per-Token INT8 Quantization for rank-256 down_bf16.
// 1 warp (32 threads) per token -> 8 elements/thread!
__global__ void qwen4_hc_silu_div4_quant_kernel(
    const __nv_bfloat16 *__restrict__ down_bf16, int8_t *__restrict__ down_i8,
    float *__restrict__ down_scales, int32_t num_tokens) {
  const int32_t gtid =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
      static_cast<int32_t>(threadIdx.x);
  const int32_t tok = gtid >> 5;
  if (tok >= num_tokens)
    return;
  const uint4 xv = reinterpret_cast<const uint4 *>(down_bf16)[gtid];
  const auto *xb = reinterpret_cast<const __nv_bfloat16 *>(&xv);
  float vals[8];
  float peak = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = silu_f32(__bfloat162float(xb[i]) * 0.25f);
    vals[i] = v;
    peak = fmaxf(peak, fabsf(v));
  }
  const float gmax =
      __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, __float_as_uint(peak)));
  const float scale = (gmax > 1e-8f) ? (gmax / 127.0f) : 1.0f;
  const float inv_s = (gmax > 1e-8f) ? (127.0f / gmax) : 0.0f;
  if ((gtid & 31) == 0)
    down_scales[tok] = scale;

  uint2 packed;
  auto *q = reinterpret_cast<int8_t *>(&packed);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int qi = __float2int_rn(vals[i] * inv_s);
    q[i] = static_cast<int8_t>(max(-127, min(127, qi)));
  }
  reinterpret_cast<uint2 *>(down_i8)[gtid] = packed;
}

// Fused Sigmoid(up) * x_norm -> Mean across 4 streams -> BF16 + optional INT8!
// Grid = num_tokens, Block = 256 threads (each thread handles 8 dims of 2048).
template <bool kWriteInt8>
__global__ void qwen4_hc_sigmoid_mean_quant_kernel(
    const __nv_bfloat16 *__restrict__ up_bf16,
    const __nv_bfloat16 *__restrict__ x_norm_bf16,
    __nv_bfloat16 *__restrict__ out_bf16, int8_t *__restrict__ out_int8,
    float *__restrict__ out_scales) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;

  const auto *up_row = reinterpret_cast<const uint4 *>(
      up_bf16 + static_cast<size_t>(tok) * 8192);
  const auto *xn_row = reinterpret_cast<const uint4 *>(
      x_norm_bf16 + static_cast<size_t>(tok) * 8192);

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const uint4 uv = up_row[s * 256 + tid];
    const uint4 nv = xn_row[s * 256 + tid];
    const auto *ub = reinterpret_cast<const __nv_bfloat162 *>(&uv);
    const auto *nb = reinterpret_cast<const __nv_bfloat162 *>(&nv);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 u2 = __bfloat1622float2(ub[k]);
      const float2 n2 = __bfloat1622float2(nb[k]);
      acc[k * 2 + 0] = fmaf(sigmoid_f32(u2.x), n2.x, acc[k * 2 + 0]);
      acc[k * 2 + 1] = fmaf(sigmoid_f32(u2.y), n2.y, acc[k * 2 + 1]);
    }
  }

  uint4 out_u4;
  auto *ob2 = reinterpret_cast<__nv_bfloat162 *>(&out_u4);
  float peak = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] *= 0.25f;
    if constexpr (kWriteInt8) {
      peak = fmaxf(peak, fabsf(acc[i]));
    }
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    ob2[k] = __floats2bfloat162_rn(acc[k * 2 + 0], acc[k * 2 + 1]);
  }
  reinterpret_cast<uint4 *>(out_bf16 + static_cast<size_t>(tok) * 2048)[tid] =
      out_u4;

  if constexpr (kWriteInt8) {
    __shared__ unsigned s_max[8];
    const unsigned bits = __reduce_max_sync(0xFFFFFFFFu, __float_as_uint(peak));
    if (lane == 0)
      s_max[warp] = bits;
    __syncthreads();
    unsigned v_u = (lane < 8) ? s_max[lane] : 0u;
    const float gmax = __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, v_u));
    const float scale = (gmax > 1e-8f) ? (gmax / 127.0f) : 1.0f;
    const float inv_s = (gmax > 1e-8f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0)
      out_scales[tok] = scale;

    uint2 packed;
    auto *q = reinterpret_cast<int8_t *>(&packed);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      int qi = __float2int_rn(acc[i] * inv_s);
      q[i] = static_cast<int8_t>(max(-127, min(127, qi)));
    }
    reinterpret_cast<uint2 *>(out_int8 + static_cast<size_t>(tok) * 2048)[tid] =
        packed;
  }
}

// ============================================================================
// 4. Exact Layer 1 Qwen4MoeTextPLELayer Kernels
// ============================================================================
// Grid = num_tokens, Block = 1024 threads (4 streams x 8 warps = 4 groups!).
__global__ void
qwen4_ple_gate_and_norm_kernel(const __nv_bfloat16 *__restrict__ x_hc,
                               const __nv_bfloat16 *__restrict__ ple_k,
                               const __nv_bfloat16 *__restrict__ ple_v,
                               const __nv_bfloat16 *__restrict__ norm_key_w,
                               const __nv_bfloat16 *__restrict__ norm_query_w,
                               const __nv_bfloat16 *__restrict__ norm_conv_w,
                               __nv_bfloat16 *__restrict__ gv_out,
                               __nv_bfloat16 *__restrict__ gv_normed_out,
                               float eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..1023
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t hc_s = tid >> 8;
  const int32_t warp_in_s = warp & 7;
  const int32_t d8 = tid & 255;
  const int32_t idx = tok * 1024 + tid;

  const uint4 qv = reinterpret_cast<const uint4 *>(x_hc)[idx];
  const uint4 kv = reinterpret_cast<const uint4 *>(ple_k)[idx];
  const uint4 vv = reinterpret_cast<const uint4 *>(ple_v)[tok * 256 + d8];
  const uint4 nkw = reinterpret_cast<const uint4 *>(norm_key_w)[tid];
  const uint4 nqw = reinterpret_cast<const uint4 *>(norm_query_w)[tid];
  const uint4 ncw = reinterpret_cast<const uint4 *>(norm_conv_w)[tid];

  const auto *qb = reinterpret_cast<const __nv_bfloat16 *>(&qv);
  const auto *kb = reinterpret_cast<const __nv_bfloat16 *>(&kv);
  const auto *vb = reinterpret_cast<const __nv_bfloat16 *>(&vv);
  const auto *nkb = reinterpret_cast<const __nv_bfloat16 *>(&nkw);
  const auto *nqb = reinterpret_cast<const __nv_bfloat16 *>(&nqw);
  const auto *ncb = reinterpret_cast<const __nv_bfloat16 *>(&ncw);

  float qf[8], kf[8], vf[8];
  float sq_q = 0.0f, sq_k = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    qf[i] = __bfloat162float(qb[i]);
    kf[i] = __bfloat162float(kb[i]);
    vf[i] = __bfloat162float(vb[i]);
    sq_q = fmaf(qf[i], qf[i], sq_q);
    sq_k = fmaf(kf[i], kf[i], sq_k);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    sq_q += __shfl_xor_sync(0xFFFFFFFFu, sq_q, d);
    sq_k += __shfl_xor_sync(0xFFFFFFFFu, sq_k, d);
  }

  __shared__ float s_red[4][8];
  __shared__ float s_red2[4][8];
  __shared__ float s_inv_q[4];
  __shared__ float s_inv_k[4];
  __shared__ float s_gate[4];
  __shared__ float s_inv_c[4];

  if (lane == 0) {
    s_red[hc_s][warp_in_s] = sq_q;
    s_red2[hc_s][warp_in_s] = sq_k;
  }
  __syncthreads();

  if (warp_in_s == 0 && lane < 8) {
    float vq = s_red[hc_s][lane];
    float vk = s_red2[hc_s][lane];
#pragma unroll
    for (int d = 4; d > 0; d >>= 1) {
      vq += __shfl_xor_sync(0xFFu, vq, d, 8);
      vk += __shfl_xor_sync(0xFFu, vk, d, 8);
    }
    if (lane == 0) {
      s_inv_q[hc_s] = rsqrtf(vq * (1.0f / 2048.0f) + eps);
      s_inv_k[hc_s] = rsqrtf(vk * (1.0f / 2048.0f) + eps);
    }
  }
  __syncthreads();

  const float inv_q = s_inv_q[hc_s];
  const float inv_k = s_inv_k[hc_s];
  float dot = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float qn = qf[i] * inv_q * (1.0f + __bfloat162float(nqb[i]));
    const float kn = kf[i] * inv_k * (1.0f + __bfloat162float(nkb[i]));
    dot = fmaf(qn, kn, dot);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, d);
  if (lane == 0)
    s_red[hc_s][warp_in_s] = dot;
  __syncthreads();

  if (warp_in_s == 0 && lane < 8) {
    float vd = s_red[hc_s][lane];
#pragma unroll
    for (int d = 4; d > 0; d >>= 1)
      vd += __shfl_xor_sync(0xFFu, vd, d, 8);
    if (lane == 0) {
      // Exact Qwen4 PLE gate:
      //   g = dot / sqrt(2048)
      //   g = sqrt(max(|g|, 1e-6)) * sign(g)
      //   gate = sigmoid(g)
      const float g_raw = vd * 0.0220970869f; // 1 / sqrt(2048)
      const float sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
      const float g_sh = sqrtf(fmaxf(fabsf(g_raw), 1e-6f)) * sgn;
      s_gate[hc_s] = sigmoid_f32(g_sh);
    }
  }
  __syncthreads();

  const float gate = s_gate[hc_s];
  float gvf[8];
  float sq_c = 0.0f;
  uint4 gv_u4;
  auto *gvb2 = reinterpret_cast<__nv_bfloat162 *>(&gv_u4);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    gvf[i] = gate * vf[i];
    sq_c = fmaf(gvf[i], gvf[i], sq_c);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    gvb2[k] = __floats2bfloat162_rn(gvf[k * 2 + 0], gvf[k * 2 + 1]);
  }
  reinterpret_cast<uint4 *>(gv_out)[idx] = gv_u4;

#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    sq_c += __shfl_xor_sync(0xFFFFFFFFu, sq_c, d);
  if (lane == 0)
    s_red[hc_s][warp_in_s] = sq_c;
  __syncthreads();

  if (warp_in_s == 0 && lane < 8) {
    float vc = s_red[hc_s][lane];
#pragma unroll
    for (int d = 4; d > 0; d >>= 1)
      vc += __shfl_xor_sync(0xFFu, vc, d, 8);
    if (lane == 0)
      s_inv_c[hc_s] = rsqrtf(vc * (1.0f / 2048.0f) + eps);
  }
  __syncthreads();

  const float inv_c = s_inv_c[hc_s];
  uint4 gvn_u4;
  auto *gvnb2 = reinterpret_cast<__nv_bfloat162 *>(&gvn_u4);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float v0 =
        gvf[k * 2 + 0] * inv_c * (1.0f + __bfloat162float(ncb[k * 2 + 0]));
    const float v1 =
        gvf[k * 2 + 1] * inv_c * (1.0f + __bfloat162float(ncb[k * 2 + 1]));
    gvnb2[k] = __floats2bfloat162_rn(v0, v1);
  }
  reinterpret_cast<uint4 *>(gv_normed_out)[idx] = gvn_u4;
}

// Dilated Causal Depthwise Conv1d (k=4, dilation=3, state_len=9) + SiLU + Add:
//   x_hc[t, c] += gv[t, c] + silu(sum_{j=0..3} w[c, j] * input[t - (3-j)*3, c])
// Grid = (8192 / 256 = 32), Block = 256 threads (1 thread per channel!).
__global__ void qwen4_ple_dilated_conv_add_kernel(
    __nv_bfloat16 *__restrict__ x_hc, const __nv_bfloat16 *__restrict__ gv,
    const __nv_bfloat16 *__restrict__ gv_normed,
    const __nv_bfloat16 *__restrict__ conv_w,
    __nv_bfloat16 *__restrict__ conv_state, int32_t T, bool update_conv_state) {
  constexpr int32_t kC = 8192;
  constexpr int32_t kStateLen = 9; // (4 - 1) * 3
  const int32_t c =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
      static_cast<int32_t>(threadIdx.x);
  if (c >= kC)
    return;

  const uint2 wp =
      *reinterpret_cast<const uint2 *>(conv_w + static_cast<size_t>(c) * 4);
  const auto *wb = reinterpret_cast<const __nv_bfloat16 *>(&wp);
  const float w0 = __bfloat162float(wb[0]);
  const float w1 = __bfloat162float(wb[1]);
  const float w2 = __bfloat162float(wb[2]);
  const float w3 = __bfloat162float(wb[3]);

  __nv_bfloat16 *st = conv_state + static_cast<size_t>(c) * kStateLen;
  float hist[kStateLen];
#pragma unroll
  for (int i = 0; i < kStateLen; ++i) {
    hist[i] = __bfloat162float(st[i]);
  }

  for (int32_t t = 0; t < T; ++t) {
    const size_t off = static_cast<size_t>(t) * kC + c;
    const float cur = __bfloat162float(gv_normed[off]);
    // Dilated taps (dilation = 3): t-9 (hist[0]), t-6 (hist[3]), t-3 (hist[6]),
    // t (cur)!
    const float conv_val =
        fmaf(hist[0], w0, fmaf(hist[3], w1, fmaf(hist[6], w2, cur * w3)));
    const float out_delta = __bfloat162float(gv[off]) + silu_f32(conv_val);
    x_hc[off] = __float2bfloat16(__bfloat162float(x_hc[off]) + out_delta);

    // Shift 9-element ring left by 1 in registers.
#pragma unroll
    for (int i = 0; i < kStateLen - 1; ++i) {
      hist[i] = hist[i + 1];
    }
    hist[kStateLen - 1] = cur;
  }

  if (update_conv_state) {
#pragma unroll
    for (int i = 0; i < kStateLen; ++i) {
      st[i] = __float2bfloat16(hist[i]);
    }
  }
}

__global__ void
qwen4_ple_commit_conv_state_kernel(const __nv_bfloat16 *__restrict__ gv_normed,
                                   __nv_bfloat16 *__restrict__ conv_state,
                                   const int32_t *__restrict__ d_num_accept,
                                   int32_t static_steps) {
  constexpr int32_t kC = 8192;
  constexpr int32_t kStateLen = 9;
  const int32_t c =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
      static_cast<int32_t>(threadIdx.x);
  if (c >= kC)
    return;
  const int32_t n = (d_num_accept != nullptr) ? *d_num_accept : static_steps;
  if (n <= 0)
    return;

  __nv_bfloat16 *st = conv_state + static_cast<size_t>(c) * kStateLen;
  __nv_bfloat16 old[kStateLen];
#pragma unroll
  for (int i = 0; i < kStateLen; ++i)
    old[i] = st[i];

#pragma unroll
  for (int i = 0; i < kStateLen; ++i) {
    const int32_t idx = n - kStateLen + i;
    if (idx < 0) {
      st[i] = old[kStateLen + idx];
    } else {
      st[i] = gv_normed[static_cast<size_t>(idx) * kC + c];
    }
  }
}

// ============================================================================
// 5. Shared Expert SwiGLU + Quant & Shared Gate Dot Product
// ============================================================================
// gate_up_bf16 [T, 1024] = [gate(512), up(512)] -> SwiGLU -> INT8 [T, 512]
// Grid = T, Block = 64 threads (2 warps, 8 elems/thread = 512 dims!).
__global__ void
qwen4_swiglu_512_quant_kernel(const __nv_bfloat16 *__restrict__ gate_up,
                              int8_t *__restrict__ out_i8,
                              float *__restrict__ out_scales) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..63
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;

  const auto *g_row = reinterpret_cast<const uint4 *>(
      gate_up + static_cast<size_t>(tok) * 1024);
  const auto *u_row = reinterpret_cast<const uint4 *>(
      gate_up + static_cast<size_t>(tok) * 1024 + 512);
  const uint4 gv = g_row[tid];
  const uint4 uv = u_row[tid];
  const auto *gb = reinterpret_cast<const __nv_bfloat16 *>(&gv);
  const auto *ub = reinterpret_cast<const __nv_bfloat16 *>(&uv);

  float vals[8];
  float peak = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = silu_f32(__bfloat162float(gb[i])) * __bfloat162float(ub[i]);
    vals[i] = v;
    peak = fmaxf(peak, fabsf(v));
  }
  __shared__ unsigned s_max[2];
  const unsigned bits = __reduce_max_sync(0xFFFFFFFFu, __float_as_uint(peak));
  if (lane == 0)
    s_max[warp] = bits;
  __syncthreads();
  const float gmax = __uint_as_float(max(s_max[0], s_max[1]));
  const float scale = (gmax > 1e-8f) ? (gmax / 127.0f) : 1.0f;
  const float inv_s = (gmax > 1e-8f) ? (127.0f / gmax) : 0.0f;
  if (tid == 0)
    out_scales[tok] = scale;

  uint2 packed;
  auto *q = reinterpret_cast<int8_t *>(&packed);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int qi = __float2int_rn(vals[i] * inv_s);
    q[i] = static_cast<int8_t>(max(-127, min(127, qi)));
  }
  reinterpret_cast<uint2 *>(out_i8 + static_cast<size_t>(tok) * 512)[tid] =
      packed;
}

__global__ void
qwen4_shared_gate_dot_kernel(const __nv_bfloat16 *__restrict__ x_bf16,
                             const __nv_bfloat16 *__restrict__ w_bf16,
                             float *__restrict__ out_logit) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;

  const uint4 xv = reinterpret_cast<const uint4 *>(
      x_bf16 + static_cast<size_t>(tok) * 2048)[tid];
  const uint4 wv = reinterpret_cast<const uint4 *>(w_bf16)[tid];
  const auto *xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);
  const auto *wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 x2 = __bfloat1622float2(xb[k]);
    const float2 w2 = __bfloat1622float2(wb[k]);
    sum = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, sum));
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, d);
  __shared__ float s_w[8];
  if (lane == 0)
    s_w[warp] = sum;
  __syncthreads();
  if (warp == 0 && lane < 8) {
    float v = s_w[lane];
#pragma unroll
    for (int d = 4; d > 0; d >>= 1)
      v += __shfl_xor_sync(0xFFu, v, d, 8);
    if (lane == 0)
      out_logit[tok] = v;
  }
}

// ============================================================================
// 6. QSA Sparse Indexer Q/K Norm + MRoPE + 4-Token Mean Key Compression
// ============================================================================
__device__ __forceinline__ int32_t mrope_axis_for_pair(int32_t pair,
                                                       int32_t sec0,
                                                       int32_t sec1,
                                                       int32_t sec2) {
  const int32_t tri = min(sec0, min(sec1, sec2));
  if (pair < 3 * tri)
    return pair % 3;
  const int32_t rem = pair - 3 * tri;
  if (rem < (sec0 - tri))
    return 0;
  if (rem < (sec0 - tri) + (sec1 - tri))
    return 1;
  return 2;
}

// Grid = (T, 5) [heads 0..3 = Q_idx, head 4 = K_raw save], or (T, 1) with
// head_offset=4 when kv_only=true. Block = 128 threads.
__global__ void qwen4_indexer_q_and_kraw_kernel(
    const __nv_bfloat16 *__restrict__ qk_bf16,
    const __nv_bfloat16 *__restrict__ q_ln_w,
    const int32_t *__restrict__ pos_ids, int32_t kv_len_before, int32_t T,
    int32_t pos_stride, int32_t pos_offset, int32_t head_offset, float eps,
    float rope_theta, int32_t sec0, int32_t sec1, int32_t sec2,
    int8_t *__restrict__ q_idx_i8, float *__restrict__ q_idx_scales,
    float *__restrict__ k_raw_cache, int32_t *__restrict__ k_pos_cache,
    const int32_t *__restrict__ d_kv_len_before = nullptr,
    float *__restrict__ k_comp_scale = nullptr,
    const int32_t *__restrict__ page_table = nullptr,
    const int32_t *__restrict__ d_valid_accept = nullptr) {
  constexpr int32_t kD = 128;
  constexpr int32_t kRot = 64;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (d_valid_accept != nullptr && tok >= ((*d_valid_accept) - 1))
    return;
  if (d_kv_len_before != nullptr) {
    kv_len_before = *d_kv_len_before;
  }
  const int32_t h = static_cast<int32_t>(blockIdx.y) + head_offset; // 0..4
  const int32_t d = static_cast<int32_t>(threadIdx.x);              // 0..127
  const int32_t lane = d & 31;
  const int32_t warp = d >> 5;

  const float raw =
      __bfloat162float(qk_bf16[static_cast<size_t>(tok) * 640 + h * kD + d]);

  if (h == 4) {
    const int32_t pos = kv_len_before + tok;
    const int32_t ring_idx = pos & 1023;
    k_raw_cache[static_cast<size_t>(ring_idx) * kD + d] = raw;
    if (d < 3) {
      k_pos_cache[static_cast<size_t>(ring_idx) * 3 + d] =
          pos_ids[static_cast<size_t>(d) * pos_stride + tok] + pos_offset;
    }
    if (d == 0 && (pos & 3) == 0 && k_comp_scale != nullptr) {
      const int32_t blk = pos >> 2;
      const int32_t phys_blk = (page_table != nullptr)
                                   ? (page_table[blk >> 2] * 4 + (blk & 3))
                                   : blk;
      k_comp_scale[phys_blk] = 0.0f;
    }
    return;
  }

  // Q_idx head: (1+w) RMSNorm(128) + 25% MRoPE(64) + per-head INT8 quant.
  __shared__ float s_red[4];
  __shared__ float s_rot[kRot];
  float sq = raw * raw;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  if (lane == 0)
    s_red[warp] = sq;
  __syncthreads();
  const float inv_rms = rsqrtf(
      (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
  float val = raw * inv_rms * (1.0f + __bfloat162float(q_ln_w[d]));

  if (d < kRot)
    s_rot[d] = val;
  __syncthreads();
  if (d < kRot) {
    const int32_t half_r = kRot >> 1; // 32
    const int32_t pair = (d < half_r) ? d : (d - half_r);
    const int32_t axis = mrope_axis_for_pair(pair, sec0, sec1, sec2);
    const float pos = static_cast<float>(
        pos_ids[static_cast<size_t>(axis) * pos_stride + tok] + pos_offset);
    const float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(pair) /
                                                static_cast<float>(kRot));
    float sin_a, cos_a;
    __sincosf(pos * inv_freq, &sin_a, &cos_a);
    const float x0 = s_rot[pair];
    const float x1 = s_rot[pair + half_r];
    val = (d < half_r) ? (x0 * cos_a - x1 * sin_a) : (x1 * cos_a + x0 * sin_a);
  }

  const unsigned pbits =
      __reduce_max_sync(0xFFFFFFFFu, __float_as_uint(fabsf(val)));
  if (lane == 0)
    s_red[warp] = __uint_as_float(pbits);
  __syncthreads();
  const float gmax =
      fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
  const float scale = (gmax > 1e-8f) ? (gmax / 127.0f) : 1.0f;
  const float inv_s = (gmax > 1e-8f) ? (127.0f / gmax) : 0.0f;
  if (d == 0)
    q_idx_scales[static_cast<size_t>(tok) * 4 + h] = scale;
  int qi = __float2int_rn(val * inv_s);
  q_idx_i8[(static_cast<size_t>(tok) * 4 + h) * kD + d] =
      static_cast<int8_t>(max(-127, min(127, qi)));
}

// Compresses newly completed 4-token blocks [blk_begin .. blk_end):
//   mean4 -> (1+w) k_layernorm -> MRoPE(group_start_pos) -> INT8 quant!
// Grid = (blk_end - blk_begin), Block = 128 threads.
__global__ void qwen4_indexer_k_compress_kernel(
    const float *__restrict__ k_raw_cache,
    const int32_t *__restrict__ k_pos_cache,
    const __nv_bfloat16 *__restrict__ k_ln_w, int32_t blk_begin, float eps,
    float rope_theta, int32_t sec0, int32_t sec1, int32_t sec2,
    int8_t *__restrict__ k_comp_i8, float *__restrict__ k_comp_scale,
    const int32_t *__restrict__ d_kv_len_before = nullptr,
    int32_t num_tokens = 0, const int32_t *__restrict__ page_table = nullptr,
    const int32_t *__restrict__ d_valid_accept = nullptr) {
  constexpr int32_t kD = 128;
  constexpr int32_t kRot = 64;
  if (d_kv_len_before != nullptr) {
    const int32_t kv_before = *d_kv_len_before;
    const int32_t eff_toks =
        (d_valid_accept != nullptr)
            ? max(0, min(num_tokens, (*d_valid_accept) - 1))
            : num_tokens;
    blk_begin = kv_before / 4;
    const int32_t blk_end = (kv_before + eff_toks) / 4;
    if (blk_begin + static_cast<int32_t>(blockIdx.x) >= blk_end)
      return;
  } else if (d_valid_accept != nullptr) {
    const int32_t eff_toks = max(0, min(num_tokens, (*d_valid_accept) - 1));
    const int32_t blk_end = (blk_begin * 4 + eff_toks) / 4;
    if (blk_begin + static_cast<int32_t>(blockIdx.x) >= blk_end)
      return;
  }
  const int32_t blk = blk_begin + static_cast<int32_t>(blockIdx.x);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = d & 31;
  const int32_t warp = d >> 5;

  const int32_t p0 = blk * 4;
  const float mean_k =
      0.25f * (k_raw_cache[static_cast<size_t>((p0 + 0) & 1023) * kD + d] +
               k_raw_cache[static_cast<size_t>((p0 + 1) & 1023) * kD + d] +
               k_raw_cache[static_cast<size_t>((p0 + 2) & 1023) * kD + d] +
               k_raw_cache[static_cast<size_t>((p0 + 3) & 1023) * kD + d]);

  __shared__ float s_red[4];
  __shared__ float s_rot[kRot];
  float sq = mean_k * mean_k;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  if (lane == 0)
    s_red[warp] = sq;
  __syncthreads();
  const float inv_rms = rsqrtf(
      (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
  float val = mean_k * inv_rms * (1.0f + __bfloat162float(k_ln_w[d]));

  if (d < kRot)
    s_rot[d] = val;
  __syncthreads();
  if (d < kRot) {
    const int32_t half_r = kRot >> 1;
    const int32_t pair = (d < half_r) ? d : (d - half_r);
    const int32_t axis = mrope_axis_for_pair(pair, sec0, sec1, sec2);
    const float pos = static_cast<float>(
        k_pos_cache[static_cast<size_t>(p0 & 1023) * 3 + axis]);
    const float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(pair) /
                                                static_cast<float>(kRot));
    float sin_a, cos_a;
    __sincosf(pos * inv_freq, &sin_a, &cos_a);
    const float x0 = s_rot[pair];
    const float x1 = s_rot[pair + half_r];
    val = (d < half_r) ? (x0 * cos_a - x1 * sin_a) : (x1 * cos_a + x0 * sin_a);
  }

  const unsigned pbits =
      __reduce_max_sync(0xFFFFFFFFu, __float_as_uint(fabsf(val)));
  if (lane == 0)
    s_red[warp] = __uint_as_float(pbits);
  __syncthreads();
  const float gmax =
      fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
  const float scale = (gmax > 1e-8f) ? (gmax / 127.0f) : 1.0f;
  const float inv_s = (gmax > 1e-8f) ? (127.0f / gmax) : 0.0f;
  const int32_t phys_blk =
      (page_table != nullptr) ? (page_table[blk >> 2] * 4 + (blk & 3)) : blk;
  if (d == 0)
    k_comp_scale[phys_blk] = scale;
  int qi = __float2int_rn(val * inv_s);
  k_comp_i8[static_cast<size_t>(phys_blk) * kD + d] =
      static_cast<int8_t>(max(-127, min(127, qi)));
}

// ============================================================================
// 7. MTP Input Fusion Helpers
// ============================================================================
// Full-8192 (1+w) RMSNorm followed by per-2048-stream INT8 quantization so
// fc_hidden [2048, 2048] runs directly on [T * 4, 2048] with exact scales!
__global__ void
qwen4_mtp_norm8192_quant4x2048_kernel(const __nv_bfloat16 *__restrict__ hc_last,
                                      const __nv_bfloat16 *__restrict__ norm_w,
                                      int8_t *__restrict__ h_int8,
                                      float *__restrict__ h_scales, float eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..1023
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t hc_s = tid >> 8;
  const int32_t warp_in_s = warp & 7;
  const int32_t idx = tok * 1024 + tid;

  const uint4 xv = reinterpret_cast<const uint4 *>(hc_last)[idx];
  const uint4 wv = reinterpret_cast<const uint4 *>(norm_w)[tid];
  const auto *xb = reinterpret_cast<const __nv_bfloat16 *>(&xv);
  const auto *wb = reinterpret_cast<const __nv_bfloat16 *>(&wv);

  float h[8];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    h[i] = __bfloat162float(xb[i]);
    sq = fmaf(h[i], h[i], sq);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);

  __shared__ float s_sq[32];
  if (lane == 0)
    s_sq[warp] = sq;
  __syncthreads();
  float tot = s_sq[lane];
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, d);
  const float inv_rms = rsqrtf(tot * (1.0f / 8192.0f) + eps);

  float peak = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    h[i] = h[i] * inv_rms * (1.0f + __bfloat162float(wb[i]));
    peak = fmaxf(peak, fabsf(h[i]));
  }

  __shared__ unsigned s_peak[4][8];
  const unsigned pbits = __reduce_max_sync(0xFFFFFFFFu, __float_as_uint(peak));
  if (lane == 0)
    s_peak[hc_s][warp_in_s] = pbits;
  __syncthreads();

  unsigned pv = (lane < 8) ? s_peak[hc_s][lane] : 0u;
  const float gmax = __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, pv));
  const float scale = (gmax > 1e-8f) ? (gmax / 127.0f) : 1.0f;
  const float inv_s = (gmax > 1e-8f) ? (127.0f / gmax) : 0.0f;
  if (warp_in_s == 0 && lane == 0)
    h_scales[tok * 4 + hc_s] = scale;

  uint2 packed;
  auto *q = reinterpret_cast<int8_t *>(&packed);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int qi = __float2int_rn(h[i] * inv_s);
    q[i] = static_cast<int8_t>(max(-127, min(127, qi)));
  }
  reinterpret_cast<uint2 *>(h_int8)[idx] = packed;
}

__global__ void
qwen4_mtp_broadcast_add_kernel(__nv_bfloat16 *__restrict__ out_hc,
                               const __nv_bfloat16 *__restrict__ e_proj) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255
  const uint4 ev = reinterpret_cast<const uint4 *>(
      e_proj + static_cast<size_t>(tok) * 2048)[tid];
  const auto *eb = reinterpret_cast<const __nv_bfloat162 *>(&ev);
  auto *dst =
      reinterpret_cast<uint4 *>(out_hc + static_cast<size_t>(tok) * 8192);
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    uint4 hv = dst[s * 256 + tid];
    auto *hb = reinterpret_cast<__nv_bfloat162 *>(&hv);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      hb[k] = __hadd2(hb[k], eb[k]);
    }
    dst[s * 256 + tid] = hv;
  }
}

// ============================================================================
// 8. MTP EP2 W8A8 INT8 Routed MoE (128 Local Experts, 1-Wave 64-CTA DP4A!)
// ============================================================================
// Stage A1: Grid = (max_pairs, 16), Block = 256 (8 warps -> 32 dims/CTA,
// 4 active pairs x 16 = 64 CTAs = 1 full wave on 68 SMs -> ~12 us!).
__global__ void qwen4_mtp_w8a8_gate_up_f32_kernel(
    const int8_t *__restrict__ x_i8, const float *__restrict__ x_sc,
    const int8_t *__restrict__ gate_up_i8, const float *__restrict__ gate_up_sc,
    const int32_t *__restrict__ sorted_tok_ids,
    const int32_t *__restrict__ pair_to_expert,
    const int32_t *__restrict__ total_pairs, float *__restrict__ inter_f32) {
  const int32_t p = static_cast<int32_t>(blockIdx.x);
  if (p >= *total_pairs)
    return;
  const int32_t n_tile = static_cast<int32_t>(blockIdx.y); // 0..15 (32 rows)
  const int32_t tok = sorted_tok_ids[p];
  const int32_t e = pair_to_expert[p];
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255
  const int32_t warp = tid >> 5;                         // 0..7
  const int32_t lane = tid & 31;                         // 0..31

  const float xs = x_sc[tok];
  const uint4 *x_row =
      reinterpret_cast<const uint4 *>(x_i8 + static_cast<size_t>(tok) * 2048);
  const int8_t *e_w = gate_up_i8 + static_cast<size_t>(e) * 1024 * 2048;
  const float *e_s = gate_up_sc + static_cast<size_t>(e) * 1024;

  // Preload x_row [2048B] into 4 uint4s per lane (32 lanes * 64B = 2048B)!
  const uint4 xv0 = __ldg(x_row + lane);
  const uint4 xv1 = __ldg(x_row + lane + 32);
  const uint4 xv2 = __ldg(x_row + lane + 64);
  const uint4 xv3 = __ldg(x_row + lane + 96);

  const int32_t n_base = n_tile * 32;
  float *dst_row = inter_f32 + static_cast<size_t>(p) * 512;

#pragma unroll
  for (int32_t step = 0; step < 4; ++step) {
    const int32_t n = n_base + step * 8 + warp;
    const uint4 *gw =
        reinterpret_cast<const uint4 *>(e_w + static_cast<size_t>(n) * 2048);
    const uint4 *uw = reinterpret_cast<const uint4 *>(
        e_w + static_cast<size_t>(n + 512) * 2048);
    int32_t acc_g = 0, acc_u = 0;
    auto dp4_u4 = [](uint4 a, uint4 b, int32_t acc) -> int32_t {
      acc = __dp4a(static_cast<int>(a.x), static_cast<int>(b.x), acc);
      acc = __dp4a(static_cast<int>(a.y), static_cast<int>(b.y), acc);
      acc = __dp4a(static_cast<int>(a.z), static_cast<int>(b.z), acc);
      acc = __dp4a(static_cast<int>(a.w), static_cast<int>(b.w), acc);
      return acc;
    };
    acc_g = dp4_u4(xv0, ld_cs_u4(gw + lane), acc_g);
    acc_g = dp4_u4(xv1, ld_cs_u4(gw + lane + 32), acc_g);
    acc_g = dp4_u4(xv2, ld_cs_u4(gw + lane + 64), acc_g);
    acc_g = dp4_u4(xv3, ld_cs_u4(gw + lane + 96), acc_g);

    acc_u = dp4_u4(xv0, ld_cs_u4(uw + lane), acc_u);
    acc_u = dp4_u4(xv1, ld_cs_u4(uw + lane + 32), acc_u);
    acc_u = dp4_u4(xv2, ld_cs_u4(uw + lane + 64), acc_u);
    acc_u = dp4_u4(xv3, ld_cs_u4(uw + lane + 96), acc_u);

    acc_g = __reduce_add_sync(0xFFFFFFFFu, acc_g);
    acc_u = __reduce_add_sync(0xFFFFFFFFu, acc_u);
    if (lane == 0) {
      const float g = static_cast<float>(acc_g) * (xs * e_s[n]);
      const float u = static_cast<float>(acc_u) * (xs * e_s[n + 512]);
      dst_row[n] = silu_f32(g) * u;
    }
  }
}

// Stage A2: L2-resident float[512] -> INT8[512] + scale (~1.2 us).
__global__ void
qwen4_mtp_inter_quant_kernel(const float *__restrict__ inter_f32,
                             const int32_t *__restrict__ total_pairs,
                             int8_t *__restrict__ inter_i8,
                             float *__restrict__ inter_sc) {
  const int32_t p = static_cast<int32_t>(blockIdx.x);
  if (p >= *total_pairs)
    return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..127 (4 elems/thr)
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const float4 v = reinterpret_cast<const float4 *>(
      inter_f32 + static_cast<size_t>(p) * 512)[tid];
  const float pmax =
      fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  __shared__ unsigned s_max[4];
  const unsigned bits = __reduce_max_sync(0xFFFFFFFFu, __float_as_uint(pmax));
  if (lane == 0)
    s_max[warp] = bits;
  __syncthreads();
  unsigned v_u = (lane < 4) ? s_max[lane] : 0u;
  const float gmax = __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, v_u));
  const float scale = (gmax > 1e-8f) ? (gmax / 127.0f) : 1.0f;
  const float inv_s = (gmax > 1e-8f) ? (127.0f / gmax) : 0.0f;
  if (tid == 0)
    inter_sc[p] = scale;
  int8_t q[4];
  q[0] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v.x * inv_s))));
  q[1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v.y * inv_s))));
  q[2] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v.z * inv_s))));
  q[3] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v.w * inv_s))));
  reinterpret_cast<uint32_t *>(inter_i8 + static_cast<size_t>(p) * 512)[tid] =
      *reinterpret_cast<const uint32_t *>(q);
}

// Helper: populate pair_to_expert[0..total_pairs-1] from expert_offsets!
__global__ void
qwen4_mtp_pair_to_expert_kernel(const int32_t *__restrict__ expert_offsets,
                                int32_t *__restrict__ pair_to_expert,
                                int32_t num_local_experts) {
  const int32_t e = static_cast<int32_t>(blockIdx.x);
  if (e >= num_local_experts)
    return;
  const int32_t begin = expert_offsets[e];
  const int32_t end = expert_offsets[e + 1];
  for (int32_t p = begin + static_cast<int32_t>(threadIdx.x); p < end;
       p += static_cast<int32_t>(blockDim.x)) {
    pair_to_expert[p] = e;
  }
}

// Stage B: Down projection [2048, 512] + weighted atomicAdd into float out_acc!
// Grid = (max_pairs, 16), Block = 256 -> 128 rows/CTA, 64 active CTAs = 1 wave!
__global__ void qwen4_mtp_w8a8_down_kernel(
    const int8_t *__restrict__ inter_i8, const float *__restrict__ inter_sc,
    const int8_t *__restrict__ down_i8, const float *__restrict__ down_sc,
    const int32_t *__restrict__ sorted_tok_ids,
    const float *__restrict__ sorted_weights,
    const int32_t *__restrict__ pair_to_expert,
    const int32_t *__restrict__ total_pairs, float *__restrict__ out_f32) {
  const int32_t p = static_cast<int32_t>(blockIdx.x);
  if (p >= *total_pairs)
    return;
  const int32_t n_tile = static_cast<int32_t>(blockIdx.y); // 0..15 (128 rows)
  const int32_t tok = sorted_tok_ids[p];
  const int32_t e = pair_to_expert[p];
  const float rw = sorted_weights[p] * inter_sc[p];

  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255
  const int32_t hw = tid >> 4;                           // 0..15 (half-warp)
  const int32_t l16 = tid & 15;                          // 0..15

  const uint4 *a_row =
      reinterpret_cast<const uint4 *>(inter_i8 + static_cast<size_t>(p) * 512);
  const int8_t *e_w = down_i8 + static_cast<size_t>(e) * 2048 * 512;
  const float *e_s = down_sc + static_cast<size_t>(e) * 2048;

  // Preload entire 512B inter_i8 row into 2 uint4s/lane (512B / 16 lanes =
  // 32B)!
  const uint4 a0 = __ldg(a_row + l16);
  const uint4 a1 = __ldg(a_row + l16 + 16);

  const int32_t row_base = n_tile * 128;
#pragma unroll
  for (int32_t step = 0; step < 8; ++step) {
    const int32_t n = row_base + step * 16 + hw;
    const uint4 *w_row =
        reinterpret_cast<const uint4 *>(e_w + static_cast<size_t>(n) * 512);
    const uint4 w0 = ld_cs_u4(w_row + l16);
    const uint4 w1 = ld_cs_u4(w_row + l16 + 16);
    int32_t acc = 0;
    acc = __dp4a(static_cast<int>(a0.x), static_cast<int>(w0.x), acc);
    acc = __dp4a(static_cast<int>(a0.y), static_cast<int>(w0.y), acc);
    acc = __dp4a(static_cast<int>(a0.z), static_cast<int>(w0.z), acc);
    acc = __dp4a(static_cast<int>(a0.w), static_cast<int>(w0.w), acc);
    acc = __dp4a(static_cast<int>(a1.x), static_cast<int>(w1.x), acc);
    acc = __dp4a(static_cast<int>(a1.y), static_cast<int>(w1.y), acc);
    acc = __dp4a(static_cast<int>(a1.z), static_cast<int>(w1.z), acc);
    acc = __dp4a(static_cast<int>(a1.w), static_cast<int>(w1.w), acc);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1)
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off, 16);
    if (l16 == 0) {
      atomicAdd(out_f32 + static_cast<size_t>(tok) * 2048 + n,
                static_cast<float>(acc) * (rw * e_s[n]));
    }
  }
}

__global__ void f32_to_bf16_kernel(const float *__restrict__ src,
                                   __nv_bfloat16 *__restrict__ dst, int32_t n) {
  const int32_t idx =
      (static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
       static_cast<int32_t>(threadIdx.x)) *
      2;
  if (idx + 1 < n) {
    *reinterpret_cast<__nv_bfloat162 *>(dst + idx) =
        __floats2bfloat162_rn(src[idx], src[idx + 1]);
  }
}

__global__ void
qwen4_select_row_kernel(const __nv_bfloat16 *__restrict__ src,
                        __nv_bfloat16 *__restrict__ dst,
                        const int32_t *__restrict__ d_num_accept,
                        int32_t static_row, int32_t row_elems) {
  const int32_t row =
      (d_num_accept != nullptr) ? max(0, (*d_num_accept) - 1) : static_row;
  const int32_t tid =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
      static_cast<int32_t>(threadIdx.x);
  const int32_t vec_n = row_elems >> 3;
  if (tid < vec_n) {
    reinterpret_cast<uint4 *>(dst)[tid] = reinterpret_cast<const uint4 *>(
        src + static_cast<size_t>(row) * row_elems)[tid];
  }
}

// ============================================================================
// 9. Per-64-Group Symmetric INT4 Draft-Only LMHead (135 MB -> ~190 us/call!)
//    Tensor-Core mma.sync.m16n8k32.s32.u8.s8.s32 layout:
//      w_q4:     [N/16, 32 (group g), 32 (lane)] uint4 (512B coalesced/warp!)
//      w_scales: [N/16, 32 (group g), 16 (row)]  bf16
// ============================================================================
__device__ __forceinline__ void mma_m16n8k32_s32_u8_s8(int32_t d[4],
                                                       const uint32_t a[4],
                                                       const uint32_t b[2],
                                                       const int32_t c[4]) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%10, %11, %12, %13};\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]),
                 "r"(b[1]), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

// Grid = (N / 16, 32), Block = 32 (1 warp quantizes 16 rows x 64 elems).
__global__ void quantize_bf16_weights_int4_g64_kernel(
    const __nv_bfloat16 *__restrict__ w_bf16, uint4 *__restrict__ w_q4,
    __nv_bfloat16 *__restrict__ w_scales, int32_t N) {
  const int32_t row_blk = static_cast<int32_t>(blockIdx.x);
  const int32_t g = static_cast<int32_t>(blockIdx.y);     // 0..31
  const int32_t lane = static_cast<int32_t>(threadIdx.x); // 0..31
  const int32_t r = lane & 15;                            // 0..15
  const int32_t half = lane >> 4; // 0 (k=0..31) or 1 (k=32..63)
  const int32_t row = row_blk * 16 + r;

  __shared__ uint8_t s_q[16][64];

  float vals[32];
  float gmax = 0.0f;
  if (row < N) {
    const __nv_bfloat16 *g_ptr = w_bf16 + static_cast<size_t>(row) * 2048 +
                                 static_cast<size_t>(g) * 64 + half * 32;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 v = reinterpret_cast<const uint4 *>(g_ptr)[i];
      const auto *b2 = reinterpret_cast<const __nv_bfloat162 *>(&v);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f2 = __bfloat1622float2(b2[k]);
        vals[i * 8 + k * 2 + 0] = f2.x;
        vals[i * 8 + k * 2 + 1] = f2.y;
        gmax = fmaxf(gmax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
      }
    }
  }
  // Reduce absmax across both halves (lane ^ 16) of the 64-element group.
  gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 16));
  const float scale = (gmax > 1e-8f) ? (gmax / 7.0f) : 1.0f;
  const float inv_s = (gmax > 1e-8f) ? (7.0f / gmax) : 0.0f;

  if (half == 0) {
    w_scales[(static_cast<size_t>(row_blk) * 32 + g) * 16 + r] =
        __float2bfloat16(scale);
  }

#pragma unroll
  for (int i = 0; i < 32; ++i) {
    int q = (row < N) ? __float2int_rn(vals[i] * inv_s) : 0;
    q = max(-7, min(7, q)) + 8; // biased [1..15] unsigned 4-bit
    s_q[r][half * 32 + i] = static_cast<uint8_t>(q);
  }
  __syncwarp();

  // Repack directly into mma.sync.m16n8k32 A-fragment lane layout!
  const int32_t gid = lane >> 2; // 0..7
  const int32_t tig = lane & 3;  // 0..3
  auto pack4 = [&](int32_t r_idx, int32_t lo_k, int32_t hi_k) -> uint32_t {
    uint32_t out = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t b =
          static_cast<uint32_t>(s_q[r_idx][lo_k + j] & 0xFu) |
          (static_cast<uint32_t>(s_q[r_idx][hi_k + j] & 0xFu) << 4);
      out |= (b << (j * 8));
    }
    return out;
  };

  uint4 u;
  u.x = pack4(gid, tig * 4, 16 + tig * 4);
  u.y = pack4(gid + 8, tig * 4, 16 + tig * 4);
  u.z = pack4(gid, 32 + tig * 4, 48 + tig * 4);
  u.w = pack4(gid + 8, 32 + tig * 4, 48 + tig * 4);
  w_q4[(static_cast<size_t>(row_blk) * 32 + g) * 32 + lane] = u;
}

// Unified Roofline-bound INT8 Tensor-Core INT4-G64 GEMV for ALL kM = 1..8!
// Uses sm_86 mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32:
//   - 1 coalesced 512B ld.global.cs.v4.u32 per (16 rows x 64 K) group
//   - 1 bank-conflict-free LDS.128 for all 8 tokens' B-fragments
//   - ZERO warp shuffles, ~40 regs/thread, hits ~700 GB/s (~93% DRAM peak)
//     identically for M=1 through M=8!
template <int kM>
__global__ void __launch_bounds__(256, 3)
    qwen4_int4_g64_gemv_kernel(const int8_t *__restrict__ x_i8,
                               const float *__restrict__ x_sc,
                               const uint4 *__restrict__ w_q4,
                               const __nv_bfloat16 *__restrict__ w_scales,
                               __nv_bfloat16 *__restrict__ out_bf16,
                               int32_t N) {
  constexpr int32_t kWarps = 8;
  constexpr int32_t kBlksPerWarp = 1; // 8 row-blocks = 128 vocab rows / CTA
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2; // 0..7
  const int32_t tig = lane & 3;  // 0..3

  // Bank-conflict-free B-fragment staging [32 groups][32 lanes] = 16 KiB:
  // s_x[g][lane] = {b0[0], b0[1], b1[0], b1[1]} for (m=gid, k_sub=tig).
  __shared__ alignas(16) int4 s_x[32][32];
  __shared__ alignas(8) int32_t s_sumx8[32][8];
  __shared__ float s_xsc[8];

  // Cooperative 1-pass load: warp w (0..7) loads token w (or zeroes if w>=kM)
  // across all 32 groups (lane = g = 0..31).
  if (warp < kM) {
    const int32_t *x_g = reinterpret_cast<const int32_t *>(
        x_i8 + static_cast<size_t>(warp) * 2048 +
        static_cast<size_t>(lane) * 64);
    int32_t sum_x = 0;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int32_t w0 = __ldg(x_g + 0 + t);
      const int32_t w1 = __ldg(x_g + 4 + t);
      const int32_t w2 = __ldg(x_g + 8 + t);
      const int32_t w3 = __ldg(x_g + 12 + t);
      s_x[lane][warp * 4 + t] = make_int4(w0, w1, w2, w3);
      sum_x = __dp4a(w0, 0x01010101, sum_x);
      sum_x = __dp4a(w1, 0x01010101, sum_x);
      sum_x = __dp4a(w2, 0x01010101, sum_x);
      sum_x = __dp4a(w3, 0x01010101, sum_x);
    }
    s_sumx8[lane][warp] = sum_x << 3;
    if (lane == 0) {
      s_xsc[warp] = __ldg(x_sc + warp);
    }
  } else {
    const int4 z4 = make_int4(0, 0, 0, 0);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      s_x[lane][warp * 4 + t] = z4;
    }
    s_sumx8[lane][warp] = 0;
    if (lane == 0) {
      s_xsc[warp] = 0.0f;
    }
  }
  __syncthreads();

  const int32_t num_row_blks = (N + 15) / 16;
  const int32_t blk_base =
      static_cast<int32_t>(blockIdx.x) * (kWarps * kBlksPerWarp) + warp;
  const int32_t m0 = tig * 2;
  const int32_t m1 = m0 + 1;
  const float xsc0 = s_xsc[m0];
  const float xsc1 = s_xsc[m1];

#pragma unroll 1
  for (int rb_i = 0; rb_i < kBlksPerWarp; ++rb_i) {
    const int32_t row_blk = blk_base + rb_i * kWarps;
    if (row_blk >= num_row_blks)
      break;

    const uint4 *w_ptr = w_q4 + static_cast<size_t>(row_blk) * 32 * 32 + lane;
    const __nv_bfloat16 *ws_ptr =
        w_scales + static_cast<size_t>(row_blk) * 32 * 16;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 w_cur = ld_cs_u4(w_ptr);

#pragma unroll 2
    for (int g = 0; g < 32; ++g) {
      uint4 w_next;
      if (g + 1 < 32) {
        w_next = ld_cs_u4(w_ptr + (g + 1) * 32);
      }

      const int4 xv = s_x[g][lane];
      const int2 sx = *reinterpret_cast<const int2 *>(&s_sumx8[g][m0]);
      const float ws0 = __bfloat162float(__ldg(ws_ptr + g * 16 + gid));
      const float ws1 = __bfloat162float(__ldg(ws_ptr + g * 16 + gid + 8));

      uint32_t a0[4] = {w_cur.x & 0x0F0F0F0Fu, w_cur.y & 0x0F0F0F0Fu,
                        (w_cur.x >> 4) & 0x0F0F0F0Fu,
                        (w_cur.y >> 4) & 0x0F0F0F0Fu};
      uint32_t b0[2] = {static_cast<uint32_t>(xv.x),
                        static_cast<uint32_t>(xv.y)};
      int32_t d[4] = {0, 0, 0, 0};
      mma_m16n8k32_s32_u8_s8(d, a0, b0, d);

      uint32_t a1[4] = {w_cur.z & 0x0F0F0F0Fu, w_cur.w & 0x0F0F0F0Fu,
                        (w_cur.z >> 4) & 0x0F0F0F0Fu,
                        (w_cur.w >> 4) & 0x0F0F0F0Fu};
      uint32_t b1[2] = {static_cast<uint32_t>(xv.z),
                        static_cast<uint32_t>(xv.w)};
      mma_m16n8k32_s32_u8_s8(d, a1, b1, d);

      acc[0] = fmaf(static_cast<float>(d[0] - sx.x), ws0, acc[0]);
      acc[1] = fmaf(static_cast<float>(d[1] - sx.y), ws0, acc[1]);
      acc[2] = fmaf(static_cast<float>(d[2] - sx.x), ws1, acc[2]);
      acc[3] = fmaf(static_cast<float>(d[3] - sx.y), ws1, acc[3]);

      if (g + 1 < 32) {
        w_cur = w_next;
      }
    }

    const int32_t row0 = row_blk * 16 + gid;
    const int32_t row1 = row0 + 8;
    if (m0 < kM) {
      if (row0 < N)
        out_bf16[static_cast<size_t>(m0) * N + row0] =
            __float2bfloat16(acc[0] * xsc0);
      if (row1 < N)
        out_bf16[static_cast<size_t>(m0) * N + row1] =
            __float2bfloat16(acc[2] * xsc0);
    }
    if (m1 < kM) {
      if (row0 < N)
        out_bf16[static_cast<size_t>(m1) * N + row0] =
            __float2bfloat16(acc[1] * xsc1);
      if (row1 < N)
        out_bf16[static_cast<size_t>(m1) * N + row1] =
            __float2bfloat16(acc[3] * xsc1);
    }
  }
}

// Grid = B, Block = 256 threads (each thread streams 8 BF16 = 16B over PCIe
// UVA from pinned host embed_tokens directly into VRAM!).
__global__ void qwen4_uva_draft_prep_kernel(
    const uint16_t *__restrict__ d_embed_uva, int32_t vocab_size,
    int32_t hidden_size, const int32_t *__restrict__ d_sampled_tokens,
    int32_t *__restrict__ d_draft_tokens,
    __nv_bfloat16 *__restrict__ draft_embed_dev,
    __nv_bfloat16 *__restrict__ verify_embed_dev,
    int32_t *__restrict__ d_kv_lens, int32_t *__restrict__ d_pos_ids,
    int32_t *__restrict__ d_slot_mapping, Qwen4DraftUvaSlots slots,
    int32_t draft_step, int32_t K, int32_t W, bool advance_state) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= slots.batch_size)
    return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  int32_t tok = d_sampled_tokens[b];
  if (tok < 0)
    tok = 0;
  if (tok >= vocab_size)
    tok = vocab_size - 1;

  const size_t n_vec = static_cast<size_t>(hidden_size) >> 3; // 256 uint4s
  const auto *src_v = reinterpret_cast<const uint4 *>(
      d_embed_uva + static_cast<size_t>(tok) * hidden_size);
  auto *ver_v = reinterpret_cast<uint4 *>(
      verify_embed_dev +
      static_cast<size_t>(b * W + draft_step + 1) * hidden_size);
  auto *drf_v =
      (draft_embed_dev != nullptr)
          ? reinterpret_cast<uint4 *>(draft_embed_dev +
                                      static_cast<size_t>(b) * hidden_size)
          : nullptr;

  for (size_t i = tid; i < n_vec; i += blockDim.x) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(src_v + i));
    ver_v[i] = v;
    if (drf_v != nullptr) {
      drf_v[i] = v;
    }
  }

  if (tid == 0) {
    d_draft_tokens[b * K + draft_step] = tok;
    if (advance_state) {
      const int32_t new_mkv = d_kv_lens[b] + 1;
      d_kv_lens[b] = new_mkv;
      d_pos_ids[b * 3 + 0] += 1;
      d_pos_ids[b * 3 + 1] += 1;
      d_pos_ids[b * 3 + 2] += 1;
      const int32_t *pt = slots.page_tables[b];
      d_slot_mapping[b] = pt[new_mkv >> 4] * 16 + (new_mkv & 15);
    }
  }
}

__global__ void
qwen4_pack_mtp_catchup_kernel(const __nv_bfloat16 *__restrict__ embed_verify,
                              const __nv_bfloat16 *__restrict__ hc_verify,
                              __nv_bfloat16 *__restrict__ embed_packed,
                              __nv_bfloat16 *__restrict__ hc_packed, int32_t B,
                              int32_t K, int32_t W, int32_t H, int32_t hc_dim) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x); // 0 .. B*K - 1
  const int32_t b = idx / K;
  const int32_t k = idx % K;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (b >= B)
    return;

  const size_t h_vec = static_cast<size_t>(H) >> 3;
  const auto *esrc = reinterpret_cast<const uint4 *>(
      embed_verify + static_cast<size_t>(b * W + k + 1) * H);
  auto *edst =
      reinterpret_cast<uint4 *>(embed_packed + static_cast<size_t>(idx) * H);
  for (size_t i = tid; i < h_vec; i += blockDim.x) {
    edst[i] = esrc[i];
  }

  const size_t hc_vec = static_cast<size_t>(hc_dim) >> 3;
  const auto *hsrc = reinterpret_cast<const uint4 *>(
      hc_verify + static_cast<size_t>(b * W + k) * hc_dim);
  auto *hdst =
      reinterpret_cast<uint4 *>(hc_packed + static_cast<size_t>(idx) * hc_dim);
  for (size_t i = tid; i < hc_vec; i += blockDim.x) {
    hdst[i] = hsrc[i];
  }
}

} // namespace

Status launch_qwen4_init_hc(const __nv_bfloat16 *embed_bf16,
                            __nv_bfloat16 *x_hc, int32_t num_tokens,
                            int32_t hidden_size, cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  qwen4_init_hc_kernel<<<num_tokens, 256, 0, stream>>>(embed_bf16, x_hc,
                                                       hidden_size);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_quantize_bf16_rows_int8(const __nv_bfloat16 *src_bf16,
                                      int8_t *dst_int8, float *dst_scales,
                                      int32_t num_tokens, int32_t hidden_size,
                                      cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  quantize_bf16_rows_int8_kernel<<<num_tokens, 256, 0, stream>>>(
      src_bf16, dst_int8, dst_scales, hidden_size);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_qwen4_gated_residual(
    __nv_bfloat16 *x_hc, const __nv_bfloat16 *prev_sub_out,
    const __nv_bfloat16 *prev_peer_out, const __nv_bfloat16 *prev_shared_out,
    const float *prev_shared_gate_logit, const float *prev_alpha_inj,
    const __nv_bfloat16 *hc_norm_w, const __nv_bfloat16 *block_inject_w,
    const kernels::sm86::Sm86Int8LinearWeights &down_w,
    const kernels::sm86::Sm86Int8LinearWeights &up_w, __nv_bfloat16 *out_bf16,
    int8_t *out_int8, float *out_scales, float *next_alpha_inj,
    int32_t num_tokens, float eps, const Qwen4GatedResidualWorkspace &ws,
    const kernels::sm86::Int8LinearWorkspace *lin_ws, cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();

  const bool do_post = (prev_sub_out != nullptr && prev_alpha_inj != nullptr);
  const bool do_inj = (block_inject_w != nullptr && next_alpha_inj != nullptr);

  if (do_post && do_inj) {
    qwen4_hc_group_norm_quant_inject_kernel<true, true>
        <<<num_tokens, 1024, 0, stream>>>(
            x_hc, prev_sub_out, prev_peer_out, prev_shared_out,
            prev_shared_gate_logit, prev_alpha_inj, hc_norm_w, block_inject_w,
            ws.x_norm_bf16, ws.x_norm_int8, ws.x_norm_scales, next_alpha_inj,
            eps);
  } else if (do_post && !do_inj) {
    qwen4_hc_group_norm_quant_inject_kernel<true, false>
        <<<num_tokens, 1024, 0, stream>>>(
            x_hc, prev_sub_out, prev_peer_out, prev_shared_out,
            prev_shared_gate_logit, prev_alpha_inj, hc_norm_w, nullptr,
            ws.x_norm_bf16, ws.x_norm_int8, ws.x_norm_scales, nullptr, eps);
  } else if (!do_post && do_inj) {
    qwen4_hc_group_norm_quant_inject_kernel<false, true>
        <<<num_tokens, 1024, 0, stream>>>(
            x_hc, nullptr, nullptr, nullptr, nullptr, nullptr, hc_norm_w,
            block_inject_w, ws.x_norm_bf16, ws.x_norm_int8, ws.x_norm_scales,
            next_alpha_inj, eps);
  } else {
    qwen4_hc_group_norm_quant_inject_kernel<false, false>
        <<<num_tokens, 1024, 0, stream>>>(x_hc, nullptr, nullptr, nullptr,
                                          nullptr, nullptr, hc_norm_w, nullptr,
                                          ws.x_norm_bf16, ws.x_norm_int8,
                                          ws.x_norm_scales, nullptr, eps);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());

  // Down projection: [T, 8192] -> [T, 256]
  auto st = kernels::sm86::launch_int8_linear(ws.x_norm_int8, ws.x_norm_scales,
                                              ws.down_bf16, nullptr, num_tokens,
                                              down_w, lin_ws, stream);
  if (!st.is_ok())
    return st;

  // Fused SiLU(down / 4) + INT8 quant + Up projection [T, 256] -> [T, 8192]
  if (num_tokens <= 8 && up_w.in_features == 256 &&
      (up_w.out_features % 128) == 0) {
    st = kernels::sm86::launch_int8_shortk_silu_linear(
        ws.down_bf16, 0.25f, ws.up_bf16, num_tokens, up_w, stream);
    if (!st.is_ok())
      return st;
  } else {
    const int32_t q_blocks = (num_tokens + 7) / 8;
    qwen4_hc_silu_div4_quant_kernel<<<q_blocks, 256, 0, stream>>>(
        ws.down_bf16, ws.down_int8, ws.down_scales, num_tokens);
    EDGENG_CUDA_CHECK(cudaGetLastError());

    st = kernels::sm86::launch_int8_linear(ws.down_int8, ws.down_scales,
                                           ws.up_bf16, nullptr, num_tokens,
                                           up_w, lin_ws, stream);
    if (!st.is_ok())
      return st;
  }

  // Mean across 4 streams of sigmoid(up) * x_norm -> BF16 + optional INT8
  if (out_int8 != nullptr && out_scales != nullptr) {
    qwen4_hc_sigmoid_mean_quant_kernel<true><<<num_tokens, 256, 0, stream>>>(
        ws.up_bf16, ws.x_norm_bf16, out_bf16, out_int8, out_scales);
  } else {
    qwen4_hc_sigmoid_mean_quant_kernel<false><<<num_tokens, 256, 0, stream>>>(
        ws.up_bf16, ws.x_norm_bf16, out_bf16, nullptr, nullptr);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_qwen4_ple_layer(
    __nv_bfloat16 *x_hc, const __nv_bfloat16 *ple_emb_bf16,
    const kernels::sm86::Sm86Int8LinearWeights &key_proj,
    const kernels::sm86::Sm86Int8LinearWeights &value_proj,
    const __nv_bfloat16 *norm_key_w, const __nv_bfloat16 *norm_query_w,
    const __nv_bfloat16 *norm_conv_w, const __nv_bfloat16 *conv1d_w,
    __nv_bfloat16 *ple_conv_state, int32_t num_tokens, float eps,
    bool update_conv_state, const Qwen4PleWorkspace &ws,
    const kernels::sm86::Int8LinearWorkspace *lin_ws, cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();

  auto st = launch_quantize_bf16_rows_int8(
      ple_emb_bf16, ws.emb_int8, ws.emb_scales, num_tokens, 2048, stream);
  if (!st.is_ok())
    return st;

  st = kernels::sm86::launch_int8_linear(ws.emb_int8, ws.emb_scales, ws.k_bf16,
                                         nullptr, num_tokens, key_proj, lin_ws,
                                         stream);
  if (!st.is_ok())
    return st;

  st = kernels::sm86::launch_int8_linear(ws.emb_int8, ws.emb_scales, ws.v_bf16,
                                         nullptr, num_tokens, value_proj,
                                         lin_ws, stream);
  if (!st.is_ok())
    return st;

  qwen4_ple_gate_and_norm_kernel<<<num_tokens, 1024, 0, stream>>>(
      x_hc, ws.k_bf16, ws.v_bf16, norm_key_w, norm_query_w, norm_conv_w,
      ws.gv_bf16, ws.gv_normed, eps);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  qwen4_ple_dilated_conv_add_kernel<<<8192 / 256, 256, 0, stream>>>(
      x_hc, ws.gv_bf16, ws.gv_normed, conv1d_w, ple_conv_state, num_tokens,
      update_conv_state);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_qwen4_ple_commit_conv_state(const __nv_bfloat16 *gv_normed,
                                          __nv_bfloat16 *ple_conv_state,
                                          const int32_t *d_num_accept,
                                          int32_t static_steps,
                                          cudaStream_t stream) {
  qwen4_ple_commit_conv_state_kernel<<<8192 / 256, 256, 0, stream>>>(
      gv_normed, ple_conv_state, d_num_accept, static_steps);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_qwen4_shared_mlp(
    const int8_t *x_int8, const float *x_scales, const __nv_bfloat16 *x_bf16,
    const kernels::sm86::Sm86Int8LinearWeights &gate_up_w,
    const kernels::sm86::Sm86Int8LinearWeights &down_w,
    const __nv_bfloat16 *shared_gate_w, __nv_bfloat16 *shared_out,
    float *shared_gate_logit, int32_t num_tokens,
    const Qwen4SharedMlpWorkspace &ws,
    const kernels::sm86::Int8LinearWorkspace *lin_ws, cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  auto st = kernels::sm86::launch_int8_linear(x_int8, x_scales, ws.gate_up_bf16,
                                              nullptr, num_tokens, gate_up_w,
                                              lin_ws, stream);
  if (!st.is_ok())
    return st;

  qwen4_swiglu_512_quant_kernel<<<num_tokens, 64, 0, stream>>>(
      ws.gate_up_bf16, ws.act_int8, ws.act_scales);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  st = kernels::sm86::launch_int8_linear(ws.act_int8, ws.act_scales, shared_out,
                                         nullptr, num_tokens, down_w, lin_ws,
                                         stream);
  if (!st.is_ok())
    return st;

  qwen4_shared_gate_dot_kernel<<<num_tokens, 256, 0, stream>>>(
      x_bf16, shared_gate_w, shared_gate_logit);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_qwen4_indexer_prep_from_proj(
    const __nv_bfloat16 *qk_proj_bf16, const __nv_bfloat16 *q_ln_w,
    const __nv_bfloat16 *k_ln_w, const int32_t *pos_ids, int32_t kv_len_before,
    int32_t num_tokens, float eps, float rope_theta, int32_t mrope_sec0,
    int32_t mrope_sec1, int32_t mrope_sec2, int8_t *q_idx_i8,
    float *q_idx_scales, float *k_raw_cache, int32_t *k_pos_cache,
    int8_t *k_comp_i8, float *k_comp_scale, cudaStream_t stream,
    const int32_t *d_kv_len_before, const int32_t *page_table, bool kv_only,
    const int32_t *d_valid_accept, int32_t pos_stride, int32_t pos_offset) {
  if (num_tokens <= 0)
    return Status::ok();

  const int32_t eff_pos_stride = (pos_stride > 0) ? pos_stride : num_tokens;
  dim3 qgrid(static_cast<unsigned int>(num_tokens), kv_only ? 1u : 5u);
  const int32_t head_offset = kv_only ? 4 : 0;
  qwen4_indexer_q_and_kraw_kernel<<<qgrid, 128, 0, stream>>>(
      qk_proj_bf16, q_ln_w, pos_ids, kv_len_before, num_tokens, eff_pos_stride,
      pos_offset, head_offset, eps, rope_theta, mrope_sec0, mrope_sec1,
      mrope_sec2, q_idx_i8, q_idx_scales, k_raw_cache, k_pos_cache,
      d_kv_len_before, k_comp_scale, page_table, d_valid_accept);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  if (d_kv_len_before != nullptr) {
    const int32_t max_new_blks = (num_tokens + 3) / 4;
    qwen4_indexer_k_compress_kernel<<<max_new_blks, 128, 0, stream>>>(
        k_raw_cache, k_pos_cache, k_ln_w, 0, eps, rope_theta, mrope_sec0,
        mrope_sec1, mrope_sec2, k_comp_i8, k_comp_scale, d_kv_len_before,
        num_tokens, page_table, d_valid_accept);
    EDGENG_CUDA_CHECK(cudaGetLastError());
  } else {
    const int32_t blk_begin = kv_len_before / 4;
    const int32_t blk_end = (kv_len_before + num_tokens) / 4;
    if (blk_end > blk_begin) {
      qwen4_indexer_k_compress_kernel<<<blk_end - blk_begin, 128, 0, stream>>>(
          k_raw_cache, k_pos_cache, k_ln_w, blk_begin, eps, rope_theta,
          mrope_sec0, mrope_sec1, mrope_sec2, k_comp_i8, k_comp_scale, nullptr,
          num_tokens, page_table, d_valid_accept);
      EDGENG_CUDA_CHECK(cudaGetLastError());
    }
  }
  return Status::ok();
}

Status launch_qwen4_indexer_prep(
    const int8_t *x_int8, const float *x_scales,
    const kernels::sm86::Sm86Int8LinearWeights &index_qk_proj,
    const __nv_bfloat16 *q_ln_w, const __nv_bfloat16 *k_ln_w,
    const int32_t *pos_ids, int32_t kv_len_before, int32_t num_tokens,
    float eps, float rope_theta, int32_t mrope_sec0, int32_t mrope_sec1,
    int32_t mrope_sec2, __nv_bfloat16 *qk_scratch, int8_t *q_idx_i8,
    float *q_idx_scales, float *k_raw_cache, int32_t *k_pos_cache,
    int8_t *k_comp_i8, float *k_comp_scale,
    const kernels::sm86::Int8LinearWorkspace *lin_ws, cudaStream_t stream,
    const int32_t *d_kv_len_before, const int32_t *page_table, bool kv_only,
    const int32_t *d_valid_accept, int32_t pos_stride, int32_t pos_offset) {
  if (num_tokens <= 0)
    return Status::ok();

  auto st = kernels::sm86::launch_int8_linear(x_int8, x_scales, qk_scratch,
                                              nullptr, num_tokens,
                                              index_qk_proj, lin_ws, stream);
  if (!st.is_ok())
    return st;

  return launch_qwen4_indexer_prep_from_proj(
      qk_scratch, q_ln_w, k_ln_w, pos_ids, kv_len_before, num_tokens, eps,
      rope_theta, mrope_sec0, mrope_sec1, mrope_sec2, q_idx_i8, q_idx_scales,
      k_raw_cache, k_pos_cache, k_comp_i8, k_comp_scale, stream,
      d_kv_len_before, page_table, kv_only, d_valid_accept, pos_stride,
      pos_offset);
}

Status launch_qwen4_mtp_input_fuse(
    const __nv_bfloat16 *embed_bf16, const __nv_bfloat16 *hc_last_bf16,
    const __nv_bfloat16 *pre_fc_norm_emb_w,
    const __nv_bfloat16 *pre_fc_norm_hid_w,
    const kernels::sm86::Sm86Int8LinearWeights &fc_embedding,
    const kernels::sm86::Sm86Int8LinearWeights &fc_hidden,
    __nv_bfloat16 *out_mtp_hc, int32_t num_tokens, float eps,
    const Qwen4MtpFuseWorkspace &ws,
    const kernels::sm86::Int8LinearWorkspace *lin_ws, cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();

  auto st = kernels::sm86::fused_rmsnorm_quant_int8(
      embed_bf16, nullptr, pre_fc_norm_emb_w, ws.emb_int8, ws.emb_scales,
      num_tokens, 2048, eps, 1.0f, stream);
  if (!st.is_ok())
    return st;

  st = kernels::sm86::launch_int8_linear(ws.emb_int8, ws.emb_scales, ws.e_proj,
                                         nullptr, num_tokens, fc_embedding,
                                         lin_ws, stream);
  if (!st.is_ok())
    return st;

  qwen4_mtp_norm8192_quant4x2048_kernel<<<num_tokens, 1024, 0, stream>>>(
      hc_last_bf16, pre_fc_norm_hid_w, ws.h_int8, ws.h_scales, eps);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  st = kernels::sm86::launch_int8_linear(ws.h_int8, ws.h_scales, out_mtp_hc,
                                         nullptr, num_tokens * 4, fc_hidden,
                                         lin_ws, stream);
  if (!st.is_ok())
    return st;

  qwen4_mtp_broadcast_add_kernel<<<num_tokens, 256, 0, stream>>>(out_mtp_hc,
                                                                 ws.e_proj);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_qwen4_mtp_w8a8_experts(
    const int8_t *x_int8, const float *x_scales, const int8_t *gate_up_i8,
    const float *gate_up_scales, const int8_t *down_i8,
    const float *down_scales, const int32_t *expert_offsets,
    const int32_t *permuted_tok_ids, const float *permuted_weights,
    const int32_t *d_total_local_assignments, __nv_bfloat16 *out_bf16,
    const Qwen4MtpMoeWorkspace &ws, int32_t num_tokens,
    int32_t num_local_experts, cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  const int32_t max_pairs = num_tokens * 8;

  EDGENG_CUDA_CHECK(cudaMemsetAsync(
      ws.out_f32, 0, static_cast<size_t>(num_tokens) * 2048 * sizeof(float),
      stream));

  qwen4_mtp_pair_to_expert_kernel<<<num_local_experts, 32, 0, stream>>>(
      expert_offsets, ws.pair_to_expert, num_local_experts);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  dim3 gu_grid(static_cast<unsigned int>(max_pairs), 16u);
  qwen4_mtp_w8a8_gate_up_f32_kernel<<<gu_grid, 256, 0, stream>>>(
      x_int8, x_scales, gate_up_i8, gate_up_scales, permuted_tok_ids,
      ws.pair_to_expert, d_total_local_assignments, ws.inter_f32);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  qwen4_mtp_inter_quant_kernel<<<max_pairs, 128, 0, stream>>>(
      ws.inter_f32, d_total_local_assignments, ws.inter_i8, ws.inter_scales);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  dim3 dgrid(static_cast<unsigned int>(max_pairs), 16u);
  qwen4_mtp_w8a8_down_kernel<<<dgrid, 256, 0, stream>>>(
      ws.inter_i8, ws.inter_scales, down_i8, down_scales, permuted_tok_ids,
      permuted_weights, ws.pair_to_expert, d_total_local_assignments,
      ws.out_f32);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  const int32_t total = num_tokens * 2048;
  f32_to_bf16_kernel<<<(total / 2 + 255) / 256, 256, 0, stream>>>(
      ws.out_f32, out_bf16, total);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_qwen4_select_row(const __nv_bfloat16 *src, __nv_bfloat16 *dst,
                               const int32_t *d_num_accept, int32_t static_row,
                               int32_t row_elems, cudaStream_t stream) {
  const int32_t vec_n = row_elems >> 3;
  qwen4_select_row_kernel<<<(vec_n + 255) / 256, 256, 0, stream>>>(
      src, dst, d_num_accept, static_row, row_elems);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status quantize_bf16_weights_int4_g64(const __nv_bfloat16 *w_bf16,
                                      uint4 *w_q4_out,
                                      __nv_bfloat16 *w_scales_out, int32_t N,
                                      int32_t K, cudaStream_t stream) {
  if (K != 2048 || (N % 16) != 0) {
    return Status::error(
        -1, "quantize_bf16_weights_int4_g64 requires K=2048 and N % 16 == 0");
  }
  if (N <= 0)
    return Status::ok();
  dim3 grid(static_cast<unsigned>(N / 16), 32u);
  quantize_bf16_weights_int4_g64_kernel<<<grid, 32, 0, stream>>>(
      w_bf16, w_q4_out, w_scales_out, N);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_qwen4_int4_g64_gemv(const int8_t *x_int8, const float *x_scales,
                                  __nv_bfloat16 *out_bf16,
                                  const Qwen4Int4G64Weights &w,
                                  cudaStream_t stream, int32_t M) {
  if (w.in_features != 2048 || w.out_features <= 0 ||
      (w.out_features % 16) != 0 || !w.w_q4 || !w.w_scales) {
    return Status::error(-1, "Invalid Qwen4Int4G64Weights");
  }
  const int32_t blocks = (w.out_features + 127) / 128;
  switch (M) {
  case 1:
    qwen4_int4_g64_gemv_kernel<1><<<blocks, 256, 0, stream>>>(
        x_int8, x_scales, w.w_q4, w.w_scales, out_bf16, w.out_features);
    break;
  case 2:
    qwen4_int4_g64_gemv_kernel<2><<<blocks, 256, 0, stream>>>(
        x_int8, x_scales, w.w_q4, w.w_scales, out_bf16, w.out_features);
    break;
  case 3:
    qwen4_int4_g64_gemv_kernel<3><<<blocks, 256, 0, stream>>>(
        x_int8, x_scales, w.w_q4, w.w_scales, out_bf16, w.out_features);
    break;
  case 4:
    qwen4_int4_g64_gemv_kernel<4><<<blocks, 256, 0, stream>>>(
        x_int8, x_scales, w.w_q4, w.w_scales, out_bf16, w.out_features);
    break;
  case 5:
    qwen4_int4_g64_gemv_kernel<5><<<blocks, 256, 0, stream>>>(
        x_int8, x_scales, w.w_q4, w.w_scales, out_bf16, w.out_features);
    break;
  case 6:
    qwen4_int4_g64_gemv_kernel<6><<<blocks, 256, 0, stream>>>(
        x_int8, x_scales, w.w_q4, w.w_scales, out_bf16, w.out_features);
    break;
  case 7:
    qwen4_int4_g64_gemv_kernel<7><<<blocks, 256, 0, stream>>>(
        x_int8, x_scales, w.w_q4, w.w_scales, out_bf16, w.out_features);
    break;
  case 8:
    qwen4_int4_g64_gemv_kernel<8><<<blocks, 256, 0, stream>>>(
        x_int8, x_scales, w.w_q4, w.w_scales, out_bf16, w.out_features);
    break;
  default:
    return Status::error(-1, "launch_qwen4_int4_g64_gemv supports M in 1..8");
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_qwen4_uva_draft_prep(
    const uint16_t *d_embed_uva, int32_t vocab_size, int32_t hidden_size,
    const int32_t *d_sampled_tokens, int32_t *d_draft_tokens,
    __nv_bfloat16 *draft_embed_dev, __nv_bfloat16 *verify_embed_dev,
    int32_t *d_kv_lens, int32_t *d_pos_ids, int32_t *d_slot_mapping,
    const Qwen4DraftUvaSlots &slots, int32_t draft_step, int32_t K, int32_t W,
    bool advance_state, cudaStream_t stream) {
  if (slots.batch_size <= 0)
    return Status::ok();
  qwen4_uva_draft_prep_kernel<<<slots.batch_size, 256, 0, stream>>>(
      d_embed_uva, vocab_size, hidden_size, d_sampled_tokens, d_draft_tokens,
      draft_embed_dev, verify_embed_dev, d_kv_lens, d_pos_ids, d_slot_mapping,
      slots, draft_step, K, W, advance_state);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_qwen4_pack_mtp_catchup(const __nv_bfloat16 *embed_verify,
                                     const __nv_bfloat16 *hc_verify,
                                     __nv_bfloat16 *embed_packed,
                                     __nv_bfloat16 *hc_packed, int32_t B,
                                     int32_t K, int32_t W, int32_t H,
                                     int32_t hc_dim, cudaStream_t stream) {
  const int32_t total = B * K;
  if (total <= 0)
    return Status::ok();
  qwen4_pack_mtp_catchup_kernel<<<total, 256, 0, stream>>>(
      embed_verify, hc_verify, embed_packed, hc_packed, B, K, W, H, hc_dim);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

} // namespace edgeng::models::qwen4_moe
