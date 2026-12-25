#include "edgeng/models/qwen4_moe/arch/sm86.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/device_primitives.cuh"
#include "sm86_ptx.cuh"

namespace edgeng::models::qwen4_moe {

namespace {

using edgeng::kernels::sigmoid_f32;
using edgeng::kernels::silu_f32;
using edgeng::kernels::warp_reduce_max_u32;
using sm86::mma_m16n8k32_s32_s8;

// ============================================================================
// 1. Fused mHC INT8 Pre-Mix & Cross-Sublayer PostInject+PreMix (sm_86)
// ============================================================================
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
  const unsigned bits = warp_reduce_max_u32(__float_as_uint(peak));
  if (lane == 0) {
    peaks[warp] = bits;
    sums[warp] = make_float2(sum, dot);
  }
  __syncthreads();
  sum = sums[lane].x;
  dot = sums[lane].y;
  peak = __uint_as_float(warp_reduce_max_u32(peaks[lane]));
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
  const int hc_s = tid >> 8;
  const int d8 = tid & 255;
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
  const unsigned bits = warp_reduce_max_u32(__float_as_uint(peak));
  if (lane == 0) {
    peaks[warp] = bits;
    sums[warp] = make_float2(sum, dot);
  }
  __syncthreads();
  sum = sums[lane].x;
  dot = sums[lane].y;
  peak = __uint_as_float(warp_reduce_max_u32(peaks[lane]));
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
  const unsigned bits = warp_reduce_max_u32(__float_as_uint(peak));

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

  peak = __uint_as_float(warp_reduce_max_u32(s_peak[lane]));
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
  peak = __uint_as_float(warp_reduce_max_u32(__float_as_uint(peak)));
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

// kMode: 1 = fused mHC down+add+sub_in, 2 = fused SiLU(down * pre_scale) -> up
template <int kMode>
__global__ void int8_gemv_mma_shortk_fused_kernel(
    const int8_t *__restrict__ w, const float *__restrict__ w_scales,
    const __nv_bfloat16 *__restrict__ bias, __nv_bfloat16 *__restrict__ out,
    int M, int N, __nv_bfloat16 *__restrict__ sub_in,
    const __nv_bfloat16 *__restrict__ down, float pre_scale) {
  constexpr int kWarps = 8;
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
  const int8_t *x = reinterpret_cast<const int8_t *>(buf);
  const float *x_scales = scales;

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

__global__ void mhc_copy_prefix_2048_kernel(const __nv_bfloat16 *__restrict__ x,
                                            __nv_bfloat16 *__restrict__ sub) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255 -> 2048 BF16
  reinterpret_cast<uint4 *>(sub + static_cast<size_t>(tok) * 2048)[tid] =
      reinterpret_cast<const uint4 *>(x + static_cast<size_t>(tok) * 8192)[tid];
}

Status launch_mhc_down_up_tail(__nv_bfloat16 *x_hc,
                               const Sm86Qwen4Backend::LinearWeight &down,
                               const Sm86Qwen4Backend::LinearWeight &up,
                               __nv_bfloat16 *sub_in, int32_t num_tokens,
                               const Sm86Qwen4Backend::MhcWs &ws,
                               cudaStream_t stream) {
  const kernels::Sm86KernelBackend kops;
  auto status = kops.launch_linear(ws.norm_quant, ws.down_bf16, nullptr,
                                   num_tokens, down, nullptr, stream);
  if (!status.is_ok())
    return status;

  if (num_tokens <= 8) {
    int8_gemv_mma_shortk_fused_kernel<1>
        <<<64, 256, 0, stream>>>(up.weight, up.w_scales, up.bias, x_hc,
                                 num_tokens, 8192, sub_in, ws.down_bf16, 1.0f);
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }

  const int32_t qblocks = (num_tokens + 7) / 8;
  mhc_quant_down_batch_kernel<<<qblocks, 256, 0, stream>>>(
      ws.down_bf16, ws.norm_quant.data, ws.norm_quant.scales, num_tokens);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  status = kops.launch_linear(ws.norm_quant, x_hc, x_hc, num_tokens, up,
                              nullptr, stream);
  if (!status.is_ok())
    return status;
  mhc_copy_prefix_2048_kernel<<<num_tokens, 256, 0, stream>>>(x_hc, sub_in);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

// ============================================================================
// 3. Exact Qwen4MoeTextGatedResidual Kernels (with Optional Fused PostInject)
// ============================================================================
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
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t hc_s = tid >> 8;
  const int32_t warp_in_s = warp & 7;
  const int32_t d8 = tid & 255;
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

  __shared__ unsigned s_peak[32];
  __shared__ float s_dot[4][32];

  const unsigned pbits = warp_reduce_max_u32(__float_as_uint(peak));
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
        next_alpha[tok * 4 + warp] = 2.0f * sigmoid_f32(dv * 0.25f);
      }
    }
  }

  const float gmax = __uint_as_float(warp_reduce_max_u32(s_peak[lane]));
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
      __uint_as_float(warp_reduce_max_u32(__float_as_uint(peak)));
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

template <bool kWriteInt8>
__global__ void qwen4_hc_sigmoid_mean_quant_kernel(
    const __nv_bfloat16 *__restrict__ up_bf16,
    const __nv_bfloat16 *__restrict__ x_norm_bf16,
    __nv_bfloat16 *__restrict__ out_bf16, int8_t *__restrict__ out_int8,
    float *__restrict__ out_scales) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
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
    const unsigned bits = warp_reduce_max_u32(__float_as_uint(peak));
    if (lane == 0)
      s_max[warp] = bits;
    __syncthreads();
    unsigned v_u = (lane < 8) ? s_max[lane] : 0u;
    const float gmax = __uint_as_float(warp_reduce_max_u32(v_u));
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

} // namespace

Status Sm86Qwen4Backend::launch_shortk_silu_linear(
    const __nv_bfloat16 *x_bf16, float pre_scale, __nv_bfloat16 *out_bf16,
    int32_t M, const LinearWeight &weights, cudaStream_t stream) const {
  if (M <= 0)
    return Status::ok();
  const int32_t N = weights.out_features;
  const int32_t K = weights.in_features;
  if (M > 8 || K != 256 || (N % 128) != 0 || !weights.weight ||
      !weights.w_scales) {
    return Status::error(
        -1, "launch_shortk_silu_linear requires M<=8, K=256, N%128==0");
  }
  int8_gemv_mma_shortk_fused_kernel<2><<<N / 128, 256, 0, stream>>>(
      weights.weight, weights.w_scales, weights.bias, out_bf16, M, N, nullptr,
      x_bf16, pre_scale);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status Sm86Qwen4Backend::launch_mhc_quant_pre_mix(
    __nv_bfloat16 *x_hc, const __nv_bfloat16 *norm_weight,
    const __nv_bfloat16 *block_inject_w, const LinearWeight &down,
    const LinearWeight &up, __nv_bfloat16 *sub_in, float *alpha_inj,
    int32_t num_tokens, float eps, float weight_offset, const MhcWs &ws,
    cudaStream_t stream) const {
  if (num_tokens <= 0)
    return Status::ok();
  if (down.in_features != 8192 || down.out_features != 256 ||
      up.in_features != 256 || up.out_features != 8192 || !x_hc ||
      !norm_weight || !block_inject_w || !alpha_inj || !sub_in ||
      !down.weight || !up.weight || !down.w_scales || !up.w_scales ||
      !ws.norm_quant.is_valid() || !ws.down_bf16) {
    return Status::error(-1, "Invalid sm86 mHC dimensions or workspace");
  }
  if (num_tokens <= 8) {
    mhc_norm_quant_inject_kernel<<<dim3(num_tokens, 5), 1024, 0, stream>>>(
        x_hc, norm_weight, block_inject_w, ws.norm_quant.data,
        ws.norm_quant.scales, alpha_inj, eps, weight_offset);
  } else {
    mhc_norm_quant_inject_single_cta_kernel<false>
        <<<num_tokens, 1024, 0, stream>>>(
            x_hc, x_hc, nullptr, nullptr, nullptr, nullptr, nullptr,
            norm_weight, block_inject_w, ws.norm_quant.data,
            ws.norm_quant.scales, alpha_inj, eps, weight_offset);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return launch_mhc_down_up_tail(x_hc, down, up, sub_in, num_tokens, ws,
                                 stream);
}

Status Sm86Qwen4Backend::launch_mhc_post_inject_and_pre_mix(
    const __nv_bfloat16 *x_hc_in, __nv_bfloat16 *x_hc_out,
    const __nv_bfloat16 *sub_out, const __nv_bfloat16 *peer_out,
    const __nv_bfloat16 *shared_out, const float *shared_gate_logit,
    const float *prev_alpha_inj, const __nv_bfloat16 *next_norm_weight,
    const __nv_bfloat16 *next_block_inject_w, const LinearWeight &next_down,
    const LinearWeight &next_up, __nv_bfloat16 *next_sub_in,
    float *next_alpha_inj, int32_t num_tokens, float eps, float weight_offset,
    const MhcWs &ws, cudaStream_t stream) const {
  if (num_tokens <= 0)
    return Status::ok();
  if (next_down.in_features != 8192 || next_down.out_features != 256 ||
      next_up.in_features != 256 || next_up.out_features != 8192 || !x_hc_in ||
      !x_hc_out || !sub_out || !prev_alpha_inj || !next_norm_weight ||
      !next_block_inject_w || !next_alpha_inj || !next_sub_in ||
      !next_down.weight || !next_up.weight || !next_down.w_scales ||
      !next_up.w_scales || !ws.norm_quant.is_valid() || !ws.down_bf16) {
    return Status::error(-1,
                         "Invalid fused PostInject+PreMix mHC args/workspace");
  }
  if (num_tokens <= 8 && x_hc_in != x_hc_out) {
    mhc_post_inject_norm_quant_5cta_kernel<<<dim3(num_tokens, 5), 1024, 0,
                                             stream>>>(
        x_hc_in, x_hc_out, sub_out, peer_out, shared_out, shared_gate_logit,
        prev_alpha_inj, next_norm_weight, next_block_inject_w,
        ws.norm_quant.data, ws.norm_quant.scales, next_alpha_inj, eps,
        weight_offset);
  } else {
    mhc_norm_quant_inject_single_cta_kernel<true>
        <<<num_tokens, 1024, 0, stream>>>(
            x_hc_in, x_hc_out, sub_out, peer_out, shared_out, shared_gate_logit,
            prev_alpha_inj, next_norm_weight, next_block_inject_w,
            ws.norm_quant.data, ws.norm_quant.scales, next_alpha_inj, eps,
            weight_offset);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return launch_mhc_down_up_tail(x_hc_out, next_down, next_up, next_sub_in,
                                 num_tokens, ws, stream);
}

Status Sm86Qwen4Backend::launch_gated_residual(const GatedResArgs &a,
                                               cudaStream_t stream) const {
  if (a.num_tokens <= 0)
    return Status::ok();
  if (a.ws == nullptr || a.down_w == nullptr || a.up_w == nullptr) {
    return Status::invalid_arg("Qwen4GatedResidualArgs missing ws/weights");
  }
  const kernels::Sm86KernelBackend kops;
  const auto &ws = *a.ws;
  const auto &down_w = *a.down_w;
  const auto &up_w = *a.up_w;

  const bool do_post =
      (a.prev_sub_out != nullptr && a.prev_alpha_inj != nullptr);
  const bool do_inj =
      (a.block_inject_w != nullptr && a.next_alpha_inj != nullptr);

  if (do_post && do_inj) {
    qwen4_hc_group_norm_quant_inject_kernel<true, true>
        <<<a.num_tokens, 1024, 0, stream>>>(
            a.x_hc, a.prev_sub_out, a.prev_peer_out, a.prev_shared_out,
            a.prev_shared_gate_logit, a.prev_alpha_inj, a.hc_norm_w,
            a.block_inject_w, ws.x_norm_bf16, ws.x_norm_quant.data,
            ws.x_norm_quant.scales, a.next_alpha_inj, a.eps);
  } else if (do_post && !do_inj) {
    qwen4_hc_group_norm_quant_inject_kernel<true, false>
        <<<a.num_tokens, 1024, 0, stream>>>(
            a.x_hc, a.prev_sub_out, a.prev_peer_out, a.prev_shared_out,
            a.prev_shared_gate_logit, a.prev_alpha_inj, a.hc_norm_w, nullptr,
            ws.x_norm_bf16, ws.x_norm_quant.data, ws.x_norm_quant.scales,
            nullptr, a.eps);
  } else if (!do_post && do_inj) {
    qwen4_hc_group_norm_quant_inject_kernel<false, true>
        <<<a.num_tokens, 1024, 0, stream>>>(
            a.x_hc, nullptr, nullptr, nullptr, nullptr, nullptr, a.hc_norm_w,
            a.block_inject_w, ws.x_norm_bf16, ws.x_norm_quant.data,
            ws.x_norm_quant.scales, a.next_alpha_inj, a.eps);
  } else {
    qwen4_hc_group_norm_quant_inject_kernel<false, false>
        <<<a.num_tokens, 1024, 0, stream>>>(
            a.x_hc, nullptr, nullptr, nullptr, nullptr, nullptr, a.hc_norm_w,
            nullptr, ws.x_norm_bf16, ws.x_norm_quant.data,
            ws.x_norm_quant.scales, nullptr, a.eps);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());

  EDGENG_TRY(kops.launch_linear(ws.x_norm_quant, ws.down_bf16, nullptr,
                                a.num_tokens, down_w, a.lin_ws, stream));

  if (a.num_tokens <= 8 && up_w.in_features == 256 &&
      (up_w.out_features % 128) == 0) {
    EDGENG_TRY(launch_shortk_silu_linear(ws.down_bf16, 0.25f, ws.up_bf16,
                                         a.num_tokens, up_w, stream));
  } else {
    const int32_t q_blocks = (a.num_tokens + 7) / 8;
    qwen4_hc_silu_div4_quant_kernel<<<q_blocks, 256, 0, stream>>>(
        ws.down_bf16, ws.down_quant.data, ws.down_quant.scales, a.num_tokens);
    EDGENG_CUDA_CHECK(cudaGetLastError());

    EDGENG_TRY(kops.launch_linear(ws.down_quant, ws.up_bf16, nullptr,
                                  a.num_tokens, up_w, a.lin_ws, stream));
  }

  if (a.out_quant.is_valid()) {
    qwen4_hc_sigmoid_mean_quant_kernel<true><<<a.num_tokens, 256, 0, stream>>>(
        ws.up_bf16, ws.x_norm_bf16, a.out_bf16, a.out_quant.data,
        a.out_quant.scales);
  } else {
    qwen4_hc_sigmoid_mean_quant_kernel<false><<<a.num_tokens, 256, 0, stream>>>(
        ws.up_bf16, ws.x_norm_bf16, a.out_bf16, nullptr, nullptr);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

} // namespace edgeng::models::qwen4_moe
