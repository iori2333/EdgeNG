#include "edgeng/models/qwen4_moe/arch/sm86.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/device_primitives.cuh"

namespace edgeng::models::qwen4_moe {

namespace {

using edgeng::kernels::ld_global_cs_v4;
using edgeng::kernels::silu_f32;
using edgeng::kernels::warp_reduce_add_i32;
using edgeng::kernels::warp_reduce_max_u32;

// ============================================================================
// 1. Shared Expert SwiGLU + INT8 Quant & Shared Gate Dot Product
// ============================================================================
__global__ void
qwen4_swiglu_512_quant_kernel(const __nv_bfloat16 *__restrict__ gate_up,
                              int8_t *__restrict__ out_i8,
                              float *__restrict__ out_scales) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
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
  const unsigned bits = warp_reduce_max_u32(__float_as_uint(peak));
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
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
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
// 2. QSA Sparse Indexer Q/K Norm + MRoPE + 4-Token Mean Key Compression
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
  const int32_t h = static_cast<int32_t>(blockIdx.y) + head_offset;
  const int32_t d = static_cast<int32_t>(threadIdx.x);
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
    const int32_t half_r = kRot >> 1;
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

  const unsigned pbits = warp_reduce_max_u32(__float_as_uint(fabsf(val)));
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

  const unsigned pbits = warp_reduce_max_u32(__float_as_uint(fabsf(val)));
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
// 3. MTP Input Fusion Helpers
// ============================================================================
__global__ void
qwen4_mtp_norm8192_quant4x2048_kernel(const __nv_bfloat16 *__restrict__ hc_last,
                                      const __nv_bfloat16 *__restrict__ norm_w,
                                      int8_t *__restrict__ h_int8,
                                      float *__restrict__ h_scales, float eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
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
  const unsigned pbits = warp_reduce_max_u32(__float_as_uint(peak));
  if (lane == 0)
    s_peak[hc_s][warp_in_s] = pbits;
  __syncthreads();

  unsigned pv = (lane < 8) ? s_peak[hc_s][lane] : 0u;
  const float gmax = __uint_as_float(warp_reduce_max_u32(pv));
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
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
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
// 4. MTP EP2 W8A8 INT8 Routed MoE (128 Local Experts)
// ============================================================================
__global__ void qwen4_mtp_w8a8_gate_up_f32_kernel(
    const int8_t *__restrict__ x_i8, const float *__restrict__ x_sc,
    const int8_t *__restrict__ gate_up_i8, const float *__restrict__ gate_up_sc,
    const int32_t *__restrict__ sorted_tok_ids,
    const int32_t *__restrict__ pair_to_expert,
    const int32_t *__restrict__ total_pairs, float *__restrict__ inter_f32) {
  const int32_t p = static_cast<int32_t>(blockIdx.x);
  if (p >= *total_pairs)
    return;
  const int32_t n_tile = static_cast<int32_t>(blockIdx.y);
  const int32_t tok = sorted_tok_ids[p];
  const int32_t e = pair_to_expert[p];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const float xs = x_sc[tok];
  const uint4 *x_row =
      reinterpret_cast<const uint4 *>(x_i8 + static_cast<size_t>(tok) * 2048);
  const int8_t *e_w = gate_up_i8 + static_cast<size_t>(e) * 1024 * 2048;
  const float *e_s = gate_up_sc + static_cast<size_t>(e) * 1024;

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
    acc_g = dp4_u4(xv0, ld_global_cs_v4(gw + lane), acc_g);
    acc_g = dp4_u4(xv1, ld_global_cs_v4(gw + lane + 32), acc_g);
    acc_g = dp4_u4(xv2, ld_global_cs_v4(gw + lane + 64), acc_g);
    acc_g = dp4_u4(xv3, ld_global_cs_v4(gw + lane + 96), acc_g);

    acc_u = dp4_u4(xv0, ld_global_cs_v4(uw + lane), acc_u);
    acc_u = dp4_u4(xv1, ld_global_cs_v4(uw + lane + 32), acc_u);
    acc_u = dp4_u4(xv2, ld_global_cs_v4(uw + lane + 64), acc_u);
    acc_u = dp4_u4(xv3, ld_global_cs_v4(uw + lane + 96), acc_u);

    acc_g = warp_reduce_add_i32(acc_g);
    acc_u = warp_reduce_add_i32(acc_u);
    if (lane == 0) {
      const float g = static_cast<float>(acc_g) * (xs * e_s[n]);
      const float u = static_cast<float>(acc_u) * (xs * e_s[n + 512]);
      dst_row[n] = silu_f32(g) * u;
    }
  }
}

__global__ void
qwen4_mtp_inter_quant_kernel(const float *__restrict__ inter_f32,
                             const int32_t *__restrict__ total_pairs,
                             int8_t *__restrict__ inter_i8,
                             float *__restrict__ inter_sc) {
  const int32_t p = static_cast<int32_t>(blockIdx.x);
  if (p >= *total_pairs)
    return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const float4 v = reinterpret_cast<const float4 *>(
      inter_f32 + static_cast<size_t>(p) * 512)[tid];
  const float pmax =
      fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  __shared__ unsigned s_max[4];
  const unsigned bits = warp_reduce_max_u32(__float_as_uint(pmax));
  if (lane == 0)
    s_max[warp] = bits;
  __syncthreads();
  unsigned v_u = (lane < 4) ? s_max[lane] : 0u;
  const float gmax = __uint_as_float(warp_reduce_max_u32(v_u));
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
  const int32_t n_tile = static_cast<int32_t>(blockIdx.y);
  const int32_t tok = sorted_tok_ids[p];
  const int32_t e = pair_to_expert[p];
  const float rw = sorted_weights[p] * inter_sc[p];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t hw = tid >> 4;
  const int32_t l16 = tid & 15;

  const uint4 *a_row =
      reinterpret_cast<const uint4 *>(inter_i8 + static_cast<size_t>(p) * 512);
  const int8_t *e_w = down_i8 + static_cast<size_t>(e) * 2048 * 512;
  const float *e_s = down_sc + static_cast<size_t>(e) * 2048;

  const uint4 a0 = __ldg(a_row + l16);
  const uint4 a1 = __ldg(a_row + l16 + 16);

  const int32_t row_base = n_tile * 128;
#pragma unroll
  for (int32_t step = 0; step < 8; ++step) {
    const int32_t n = row_base + step * 16 + hw;
    const uint4 *w_row =
        reinterpret_cast<const uint4 *>(e_w + static_cast<size_t>(n) * 512);
    const uint4 w0 = ld_global_cs_v4(w_row + l16);
    const uint4 w1 = ld_global_cs_v4(w_row + l16 + 16);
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

} // namespace

Status Sm86Qwen4Backend::launch_shared_mlp(
    const QuantAct &x, const __nv_bfloat16 *x_bf16,
    const LinearWeight &gate_up_w, const LinearWeight &down_w,
    const __nv_bfloat16 *shared_gate_w, __nv_bfloat16 *shared_out,
    float *shared_gate_logit, int32_t num_tokens, const SharedMlpWs &ws,
    const kernels::LinearWorkspace *lin_ws, cudaStream_t stream) const {
  if (num_tokens <= 0)
    return Status::ok();
  const kernels::Sm86KernelBackend kops;
  auto st = kops.launch_linear(x, ws.gate_up_bf16, nullptr, num_tokens,
                               gate_up_w, lin_ws, stream);
  if (!st.is_ok())
    return st;

  qwen4_swiglu_512_quant_kernel<<<num_tokens, 64, 0, stream>>>(
      ws.gate_up_bf16, ws.act_quant.data, ws.act_quant.scales);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  st = kops.launch_linear(ws.act_quant, shared_out, nullptr, num_tokens, down_w,
                          lin_ws, stream);
  if (!st.is_ok())
    return st;

  qwen4_shared_gate_dot_kernel<<<num_tokens, 256, 0, stream>>>(
      x_bf16, shared_gate_w, shared_gate_logit);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status
Sm86Qwen4Backend::launch_indexer_prep_from_proj(const IndexerPrepProjArgs &a,
                                                cudaStream_t stream) const {
  if (a.num_tokens <= 0)
    return Status::ok();

  const int32_t eff_pos_stride =
      (a.pos_stride > 0) ? a.pos_stride : a.num_tokens;
  dim3 qgrid(static_cast<unsigned int>(a.num_tokens), a.kv_only ? 1u : 5u);
  const int32_t head_offset = a.kv_only ? 4 : 0;
  qwen4_indexer_q_and_kraw_kernel<<<qgrid, 128, 0, stream>>>(
      a.qk_proj_bf16, a.q_ln_w, a.pos_ids, a.kv_len_before, a.num_tokens,
      eff_pos_stride, a.pos_offset, head_offset, a.eps, a.rope_theta,
      a.mrope_sec0, a.mrope_sec1, a.mrope_sec2, a.q_idx_quant, a.q_idx_scales,
      a.k_raw_cache, a.k_pos_cache, a.d_kv_len_before, a.k_comp_scale,
      a.page_table, a.d_valid_accept);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  if (a.d_kv_len_before != nullptr) {
    const int32_t max_new_blks = (a.num_tokens + 3) / 4;
    qwen4_indexer_k_compress_kernel<<<max_new_blks, 128, 0, stream>>>(
        a.k_raw_cache, a.k_pos_cache, a.k_ln_w, 0, a.eps, a.rope_theta,
        a.mrope_sec0, a.mrope_sec1, a.mrope_sec2, a.k_comp_quant,
        a.k_comp_scale, a.d_kv_len_before, a.num_tokens, a.page_table,
        a.d_valid_accept);
    EDGENG_CUDA_CHECK(cudaGetLastError());
  } else {
    const int32_t blk_begin = a.kv_len_before / 4;
    const int32_t blk_end = (a.kv_len_before + a.num_tokens) / 4;
    if (blk_end > blk_begin) {
      qwen4_indexer_k_compress_kernel<<<blk_end - blk_begin, 128, 0, stream>>>(
          a.k_raw_cache, a.k_pos_cache, a.k_ln_w, blk_begin, a.eps,
          a.rope_theta, a.mrope_sec0, a.mrope_sec1, a.mrope_sec2,
          a.k_comp_quant, a.k_comp_scale, nullptr, a.num_tokens, a.page_table,
          a.d_valid_accept);
      EDGENG_CUDA_CHECK(cudaGetLastError());
    }
  }
  return Status::ok();
}

Status Sm86Qwen4Backend::launch_indexer_prep(const IndexerPrepArgs &a,
                                             cudaStream_t stream) const {
  if (a.prep.num_tokens <= 0)
    return Status::ok();
  if (a.index_qk_proj == nullptr) {
    return Status::invalid_arg("Qwen4IndexerPrepArgs missing index_qk_proj");
  }
  const kernels::Sm86KernelBackend kops;
  EDGENG_TRY(kops.launch_linear(a.x, a.qk_scratch, nullptr, a.prep.num_tokens,
                                *a.index_qk_proj, a.lin_ws, stream));

  IndexerPrepProjArgs p = a.prep;
  p.qk_proj_bf16 = a.qk_scratch;
  return launch_indexer_prep_from_proj(p, stream);
}

Status Sm86Qwen4Backend::launch_mtp_input_fuse(
    const __nv_bfloat16 *embed_bf16, const __nv_bfloat16 *hc_last_bf16,
    const __nv_bfloat16 *pre_fc_norm_emb_w,
    const __nv_bfloat16 *pre_fc_norm_hid_w, const LinearWeight &fc_embedding,
    const LinearWeight &fc_hidden, __nv_bfloat16 *out_mtp_hc,
    int32_t num_tokens, float eps, const MtpFuseWs &ws,
    const kernels::LinearWorkspace *lin_ws, cudaStream_t stream) const {
  if (num_tokens <= 0)
    return Status::ok();
  const kernels::Sm86KernelBackend kops;

  auto st =
      kops.rmsnorm_quant(embed_bf16, nullptr, pre_fc_norm_emb_w, ws.emb_quant,
                         num_tokens, 2048, eps, 1.0f, stream);
  if (!st.is_ok())
    return st;

  st = kops.launch_linear(ws.emb_quant, ws.e_proj, nullptr, num_tokens,
                          fc_embedding, lin_ws, stream);
  if (!st.is_ok())
    return st;

  qwen4_mtp_norm8192_quant4x2048_kernel<<<num_tokens, 1024, 0, stream>>>(
      hc_last_bf16, pre_fc_norm_hid_w, ws.h_quant.data, ws.h_quant.scales, eps);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  st = kops.launch_linear(ws.h_quant, out_mtp_hc, nullptr, num_tokens * 4,
                          fc_hidden, lin_ws, stream);
  if (!st.is_ok())
    return st;

  qwen4_mtp_broadcast_add_kernel<<<num_tokens, 256, 0, stream>>>(out_mtp_hc,
                                                                 ws.e_proj);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status Sm86Qwen4Backend::launch_mtp_experts(const MtpExpertsArgs &a,
                                            cudaStream_t stream) const {
  if (a.num_tokens <= 0)
    return Status::ok();
  if (a.ws == nullptr || !a.x.is_valid()) {
    return Status::invalid_arg("Qwen4MtpExpertsArgs missing ws/x");
  }
  const auto &ws = *a.ws;
  const int32_t max_pairs = a.num_tokens * 8;

  EDGENG_CUDA_CHECK(cudaMemsetAsync(
      ws.out_f32, 0, static_cast<size_t>(a.num_tokens) * 2048 * sizeof(float),
      stream));

  qwen4_mtp_pair_to_expert_kernel<<<a.num_local_experts, 32, 0, stream>>>(
      a.expert_offsets, ws.pair_to_expert, a.num_local_experts);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  dim3 gu_grid(static_cast<unsigned int>(max_pairs), 16u);
  qwen4_mtp_w8a8_gate_up_f32_kernel<<<gu_grid, 256, 0, stream>>>(
      a.x.data, a.x.scales, a.gate_up.weight, a.gate_up.w_scales,
      a.permuted_tok_ids, ws.pair_to_expert, a.d_total_local_assignments,
      ws.inter_f32);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  qwen4_mtp_inter_quant_kernel<<<max_pairs, 128, 0, stream>>>(
      ws.inter_f32, a.d_total_local_assignments, ws.inter_quant.data,
      ws.inter_quant.scales);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  dim3 dgrid(static_cast<unsigned int>(max_pairs), 16u);
  qwen4_mtp_w8a8_down_kernel<<<dgrid, 256, 0, stream>>>(
      ws.inter_quant.data, ws.inter_quant.scales, a.down.weight,
      a.down.w_scales, a.permuted_tok_ids, a.permuted_weights,
      ws.pair_to_expert, a.d_total_local_assignments, ws.out_f32);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  const int32_t total = a.num_tokens * 2048;
  f32_to_bf16_kernel<<<(total / 2 + 255) / 256, 256, 0, stream>>>(
      ws.out_f32, a.out_bf16, total);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

} // namespace edgeng::models::qwen4_moe
