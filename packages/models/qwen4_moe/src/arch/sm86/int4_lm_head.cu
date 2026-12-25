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

using edgeng::kernels::ld_global_cs_v4;
using sm86::mma_m16n8k32_s32_u8_s8;

// Per-64-group symmetric INT4 Draft-Only LMHead (sm_86 Tensor Core):
//   w_q4:     [N/16, 32 (group g), 32 (lane)] uint4 (512B coalesced/warp)
//   w_scales: [N/16, 32 (group g), 16 (row)]  bf16
__global__ void quantize_bf16_weights_int4_g64_kernel(
    const __nv_bfloat16 *__restrict__ w_bf16, uint4 *__restrict__ w_q4,
    __nv_bfloat16 *__restrict__ w_scales, int32_t N) {
  const int32_t row_blk = static_cast<int32_t>(blockIdx.x);
  const int32_t g = static_cast<int32_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t r = lane & 15;
  const int32_t half = lane >> 4;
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
    q = max(-7, min(7, q)) + 8;
    s_q[r][half * 32 + i] = static_cast<uint8_t>(q);
  }
  __syncwarp();

  const int32_t gid = lane >> 2;
  const int32_t tig = lane & 3;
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

template <int kM>
__global__ void __launch_bounds__(256, 3)
    qwen4_int4_g64_gemv_kernel(const int8_t *__restrict__ x_i8,
                               const float *__restrict__ x_sc,
                               const uint4 *__restrict__ w_q4,
                               const __nv_bfloat16 *__restrict__ w_scales,
                               __nv_bfloat16 *__restrict__ out_bf16,
                               int32_t N) {
  constexpr int32_t kWarps = 8;
  constexpr int32_t kBlksPerWarp = 1;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tig = lane & 3;

  __shared__ alignas(16) int4 s_x[32][32];
  __shared__ alignas(8) int32_t s_sumx8[32][8];
  __shared__ float s_xsc[8];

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
    uint4 w_cur = ld_global_cs_v4(w_ptr);

#pragma unroll 2
    for (int g = 0; g < 32; ++g) {
      uint4 w_next;
      if (g + 1 < 32) {
        w_next = ld_global_cs_v4(w_ptr + (g + 1) * 32);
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

} // namespace

Qwen4DraftLmHeadFootprint
Sm86Qwen4Backend::draft_lm_head_footprint(int32_t N, int32_t K) const {
  Qwen4DraftLmHeadFootprint fp{};
  if (K != 2048 || N <= 0 || (N % 16) != 0)
    return fp;
  fp.data_bytes = static_cast<size_t>(N) * 64 * sizeof(uint4);
  fp.scale_bytes = static_cast<size_t>(N) * 32 * sizeof(__nv_bfloat16);
  return fp;
}

Status Sm86Qwen4Backend::quantize_draft_lm_head_bf16_rows(
    const __nv_bfloat16 *w_bf16, DraftLmHeadWeights &dst, int32_t row_offset,
    int32_t chunk_n, cudaStream_t stream) const {
  if (chunk_n <= 0)
    return Status::ok();
  if (!w_bf16 || !dst.w_q4 || !dst.w_scales || dst.in_features != 2048 ||
      row_offset < 0 || (row_offset % 16) != 0 || (chunk_n % 16) != 0 ||
      row_offset + chunk_n > dst.out_features) {
    return Status::error(
        -1, "sm86 draft lm_head requires K=2048 and 16-aligned row chunks");
  }
  uint4 *w_q4 = dst.w_q4 + static_cast<size_t>(row_offset) * 64;
  __nv_bfloat16 *w_sc = dst.w_scales + static_cast<size_t>(row_offset) * 32;
  dim3 grid(static_cast<unsigned>(chunk_n / 16), 32u);
  quantize_bf16_weights_int4_g64_kernel<<<grid, 32, 0, stream>>>(w_bf16, w_q4,
                                                                 w_sc, chunk_n);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status Sm86Qwen4Backend::launch_draft_lm_head_gemv(const QuantAct &x,
                                                   __nv_bfloat16 *out_bf16,
                                                   const DraftLmHeadWeights &w,
                                                   cudaStream_t stream,
                                                   int32_t M) const {
  if (!x.is_valid() || w.in_features != 2048 || w.out_features <= 0 ||
      (w.out_features % 16) != 0 || !w.w_q4 || !w.w_scales) {
    return Status::error(-1, "Invalid DraftLmHeadWeights or QuantAct");
  }
  const int32_t blocks = (w.out_features + 127) / 128;
  switch (M) {
  case 1:
    qwen4_int4_g64_gemv_kernel<1><<<blocks, 256, 0, stream>>>(
        x.data, x.scales, w.w_q4, w.w_scales, out_bf16, w.out_features);
    break;
  case 2:
    qwen4_int4_g64_gemv_kernel<2><<<blocks, 256, 0, stream>>>(
        x.data, x.scales, w.w_q4, w.w_scales, out_bf16, w.out_features);
    break;
  case 3:
    qwen4_int4_g64_gemv_kernel<3><<<blocks, 256, 0, stream>>>(
        x.data, x.scales, w.w_q4, w.w_scales, out_bf16, w.out_features);
    break;
  case 4:
    qwen4_int4_g64_gemv_kernel<4><<<blocks, 256, 0, stream>>>(
        x.data, x.scales, w.w_q4, w.w_scales, out_bf16, w.out_features);
    break;
  case 5:
    qwen4_int4_g64_gemv_kernel<5><<<blocks, 256, 0, stream>>>(
        x.data, x.scales, w.w_q4, w.w_scales, out_bf16, w.out_features);
    break;
  case 6:
    qwen4_int4_g64_gemv_kernel<6><<<blocks, 256, 0, stream>>>(
        x.data, x.scales, w.w_q4, w.w_scales, out_bf16, w.out_features);
    break;
  case 7:
    qwen4_int4_g64_gemv_kernel<7><<<blocks, 256, 0, stream>>>(
        x.data, x.scales, w.w_q4, w.w_scales, out_bf16, w.out_features);
    break;
  case 8:
    qwen4_int4_g64_gemv_kernel<8><<<blocks, 256, 0, stream>>>(
        x.data, x.scales, w.w_q4, w.w_scales, out_bf16, w.out_features);
    break;
  default:
    return Status::error(-1, "launch_draft_lm_head_gemv supports M in 1..8");
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

} // namespace edgeng::models::qwen4_moe
