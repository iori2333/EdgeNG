#include "edgeng/kernels/arch/sm86.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/device_primitives.cuh"
#include "mma_ptx.cuh"
#include "nvfp4_unpack.cuh"

namespace edgeng::kernels {

namespace {

using namespace sm86;

// ============================================================================
// PTX Helpers
// ============================================================================
__device__ __forceinline__ void
cp_async_cg_16_z(uint32_t smem_addr, const void *gmem_ptr, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const void *ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint16_t ld_global_cs_u16(const void *ptr) {
  uint16_t v;
  asm volatile("ld.global.cs.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N> __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N));
}

__device__ __forceinline__ uint32_t smem_u32(const void *ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ int32_t dp4a_s8(uint32_t a, uint32_t b, int32_t c) {
  return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
}

// Canonicalize -0.0 (nibble 0x8) to +0.0 (nibble 0x0) across 8 packed nibbles.
// A nibble equals 0x8 iff bit3==1 and bits[2:0]==0.
__device__ __forceinline__ uint32_t canonicalize_fp4x8(uint32_t v) {
  const uint32_t sign = v & 0x88888888u;
  const uint32_t mag = v & 0x77777777u;
  // Non-zero magnitude sets bit3 in ((mag + 0x77777777u) & 0x88888888u).
  const uint32_t nonzero_mag = (mag + 0x77777777u) & 0x88888888u;
  const uint32_t neg_zero_mask = sign & ~nonzero_mag;
  return v & ~neg_zero_mask;
}

__global__ void repack_nvfp4_rows_kernel(const uint8_t *__restrict__ raw_u8,
                                         const uint8_t *__restrict__ raw_scales,
                                         uint8_t *__restrict__ out_u8,
                                         uint8_t *__restrict__ out_scales,
                                         size_t num_u32_words,
                                         size_t num_scale_bytes) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const auto *in_w = reinterpret_cast<const uint32_t *>(raw_u8);
  auto *out_w = reinterpret_cast<uint32_t *>(out_u8);
  for (size_t i = tid; i < num_u32_words; i += stride) {
    out_w[i] = canonicalize_fp4x8(in_w[i]);
  }
  const size_t num_s_u32 = num_scale_bytes >> 2;
  const auto *in_s = reinterpret_cast<const uint32_t *>(raw_scales);
  auto *out_s = reinterpret_cast<uint32_t *>(out_scales);
  for (size_t i = tid; i < num_s_u32; i += stride) {
    out_s[i] = in_s[i];
  }
}

__global__ void repack_nvfp4_gate_up_paired_kernel(
    const uint8_t *__restrict__ raw_gate_u8,
    const uint8_t *__restrict__ raw_gate_scales,
    const uint8_t *__restrict__ raw_up_u8,
    const uint8_t *__restrict__ raw_up_scales, uint8_t *__restrict__ out_u8,
    uint8_t *__restrict__ out_scales, int32_t row_offset, int32_t chunk_n,
    int32_t w_row_u32, int32_t s_row_u32) {
  const int32_t local_row = static_cast<int32_t>(blockIdx.x);
  if (local_row >= chunk_n)
    return;
  const int32_t dst_pair = row_offset + local_row;
  const auto *g_w = reinterpret_cast<const uint32_t *>(raw_gate_u8) +
                    static_cast<size_t>(local_row) * w_row_u32;
  const auto *u_w = reinterpret_cast<const uint32_t *>(raw_up_u8) +
                    static_cast<size_t>(local_row) * w_row_u32;
  auto *dg_w = reinterpret_cast<uint32_t *>(out_u8) +
               static_cast<size_t>(dst_pair * 2) * w_row_u32;
  auto *du_w = reinterpret_cast<uint32_t *>(out_u8) +
               static_cast<size_t>(dst_pair * 2 + 1) * w_row_u32;
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < w_row_u32;
       i += static_cast<int32_t>(blockDim.x)) {
    dg_w[i] = canonicalize_fp4x8(g_w[i]);
    du_w[i] = canonicalize_fp4x8(u_w[i]);
  }
  const auto *g_s = reinterpret_cast<const uint32_t *>(raw_gate_scales) +
                    static_cast<size_t>(local_row) * s_row_u32;
  const auto *u_s = reinterpret_cast<const uint32_t *>(raw_up_scales) +
                    static_cast<size_t>(local_row) * s_row_u32;
  auto *dg_s = reinterpret_cast<uint32_t *>(out_scales) +
               static_cast<size_t>(dst_pair * 2) * s_row_u32;
  auto *du_s = reinterpret_cast<uint32_t *>(out_scales) +
               static_cast<size_t>(dst_pair * 2 + 1) * s_row_u32;
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < s_row_u32;
       i += static_cast<int32_t>(blockDim.x)) {
    dg_s[i] = g_s[i];
    du_s[i] = u_s[i];
  }
}

// ============================================================================
// Small-M (M = 1..8) Bandwidth-Optimal Warp-GEMV for Dense NVFP4 Linear
//   - Block: 4 warps (128 threads), 4 output rows per CTA (1 warp / row)
//   - Streaming ld.global.cs for NVFP4 weights (no L1/L2 pollution) + __ldg
//     for x_i8 (stays hot in L1/L2 across all warps), ZERO __syncthreads()!
//   - Zero spills across all M=1..8; 1-stage software prefetch for M=1!
// ============================================================================
template <int M, bool HasResidual, int kFixedK = 0>
__global__ void __launch_bounds__(128, (M == 1) ? 10 : ((M <= 2) ? 12 : 8))
    nvfp4_gemv_small_m_kernel(
        const int8_t *__restrict__ x_i8, const float *__restrict__ x_scales,
        const uint8_t *__restrict__ w_u8, const uint8_t *__restrict__ w_scales,
        float global_scale, const __nv_bfloat16 *__restrict__ residual_add,
        __nv_bfloat16 *__restrict__ out_bf16, int32_t N, int32_t K) {
  constexpr int kWarps = 4;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * kWarps + warp_id;
  if (row >= N)
    return;

  if constexpr (kFixedK != 0)
    K = kFixedK;
  const int32_t num_u4 = K >> 5; // K / 32 (each uint4 = 32 FP4 = 2 blocks)
  const auto *w_row =
      reinterpret_cast<const uint4 *>(w_u8) + static_cast<size_t>(row) * num_u4;
  const auto *s_row = reinterpret_cast<const uint16_t *>(w_scales) +
                      static_cast<size_t>(row) * num_u4;
  const auto *x_u4 = reinterpret_cast<const uint4 *>(x_i8);
  const int32_t x_row_u4 = K >> 4; // K / 16 uint4s per row

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    acc[m] = 0.0f;
  }

  auto accum_wv = [&](const uint4 &wv, uint16_t sv, int32_t x_col) {
    {
      const float sf0 = fast_pos_fp8_to_f32(sv & 0xFFu);
      uint32_t b0, b1, b2, b3;
      unpack_fp4x8_canon_to_int8x8_x2(wv.x, b0, b1);
      unpack_fp4x8_canon_to_int8x8_x2(wv.y, b2, b3);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 x0 =
            __ldg(x_u4 + static_cast<size_t>(m) * x_row_u4 + x_col);
        int32_t d0 = dp4a_s8(x0.x, b0, 0);
        d0 = dp4a_s8(x0.y, b1, d0);
        d0 = dp4a_s8(x0.z, b2, d0);
        d0 = dp4a_s8(x0.w, b3, d0);
        acc[m] = fmaf(static_cast<float>(d0), sf0, acc[m]);
      }
    }
    {
      const float sf1 = fast_pos_fp8_to_f32((sv >> 8) & 0xFFu);
      uint32_t b0, b1, b2, b3;
      unpack_fp4x8_canon_to_int8x8_x2(wv.z, b0, b1);
      unpack_fp4x8_canon_to_int8x8_x2(wv.w, b2, b3);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 x1 =
            __ldg(x_u4 + static_cast<size_t>(m) * x_row_u4 + x_col + 1);
        int32_t d1 = dp4a_s8(x1.x, b0, 0);
        d1 = dp4a_s8(x1.y, b1, d1);
        d1 = dp4a_s8(x1.z, b2, d1);
        d1 = dp4a_s8(x1.w, b3, d1);
        acc[m] = fmaf(static_cast<float>(d1), sf1, acc[m]);
      }
    }
  };

  if constexpr (M == 1) {
    // 1-stage software prefetch hides GDDR6X latency for short K-loops (5-8.5
    // iters) with <= 48 regs and 0 spills!
    int32_t w_idx = lane_id;
    if (w_idx < num_u4) {
      uint4 w_cur = ld_global_cs_u4(w_row + w_idx);
      uint16_t s_cur = ld_global_cs_u16(s_row + w_idx);
#pragma unroll 1
      for (; w_idx < num_u4; w_idx += 32) {
        uint4 w_nxt{};
        uint16_t s_nxt = 0;
        if (w_idx + 32 < num_u4) {
          w_nxt = ld_global_cs_u4(w_row + w_idx + 32);
          s_nxt = ld_global_cs_u16(s_row + w_idx + 32);
        }
        accum_wv(w_cur, s_cur, w_idx << 1);
        w_cur = w_nxt;
        s_cur = s_nxt;
      }
    }
  } else {
    // 1-stage software prefetch hides GDDR6X latency behind unpack+dp4a for
    // M = 2..4 (same 64-reg occupancy bracket, 0 spills, 2x DRAM MLP!).
    int32_t w_idx = lane_id;
    if (w_idx < num_u4) {
      uint4 w_cur = ld_global_cs_u4(w_row + w_idx);
      uint16_t s_cur = ld_global_cs_u16(s_row + w_idx);
#pragma unroll 1
      for (; w_idx < num_u4; w_idx += 32) {
        uint4 w_nxt{};
        uint16_t s_nxt = 0;
        if (w_idx + 32 < num_u4) {
          w_nxt = ld_global_cs_u4(w_row + w_idx + 32);
          s_nxt = ld_global_cs_u16(s_row + w_idx + 32);
        }
        const float sf0 = fast_pos_fp8_to_f32(s_cur & 0xFFu);
        const float sf1 = fast_pos_fp8_to_f32((s_cur >> 8) & 0xFFu);
        uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
        unpack_fp4x8_canon_to_int8x8_x2(w_cur.x, b0, b1);
        unpack_fp4x8_canon_to_int8x8_x2(w_cur.y, b2, b3);
        unpack_fp4x8_canon_to_int8x8_x2(w_cur.z, b4, b5);
        unpack_fp4x8_canon_to_int8x8_x2(w_cur.w, b6, b7);
        const int32_t x_col = w_idx << 1;
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const uint4 x0 =
              __ldg(x_u4 + static_cast<size_t>(m) * x_row_u4 + x_col + 0);
          const uint4 x1 =
              __ldg(x_u4 + static_cast<size_t>(m) * x_row_u4 + x_col + 1);
          int32_t d0 = dp4a_s8(x0.x, b0, 0);
          d0 = dp4a_s8(x0.y, b1, d0);
          d0 = dp4a_s8(x0.z, b2, d0);
          d0 = dp4a_s8(x0.w, b3, d0);
          int32_t d1 = dp4a_s8(x1.x, b4, 0);
          d1 = dp4a_s8(x1.y, b5, d1);
          d1 = dp4a_s8(x1.z, b6, d1);
          d1 = dp4a_s8(x1.w, b7, d1);
          acc[m] = fmaf(static_cast<float>(d0), sf0, acc[m]);
          acc[m] = fmaf(static_cast<float>(d1), sf1, acc[m]);
        }
        w_cur = w_nxt;
        s_cur = s_nxt;
      }
    }
  }

  const float half_gs = 0.5f * global_scale;
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float v = acc[m];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    if (lane_id == 0) {
      float out_v = v * (half_gs * x_scales[m]);
      if constexpr (HasResidual) {
        out_v +=
            __bfloat162float(residual_add[static_cast<size_t>(m) * N + row]);
      }
      out_bf16[static_cast<size_t>(m) * N + row] = __float2bfloat16(out_v);
    }
  }
}

// ============================================================================
// Small-M (M = 1..4) Fused Per-16-Block INT8 SwiGLU MLP Pair (Zero
// quantize_act!)
//   1. nvfp4_gate_up_swiglu_blk16_small_m_kernel:
//      16 warps/CTA (512 threads = 16 contiguous intermediate rows, e.g. 544
//      CTAs = exact 8.0 waves on 68 SMs for N_inter=8704!). Quantizes each
//      16-elem SwiGLU block in-CTA directly to INT8 + FP32 block-16 scale ->
//      zero inter_bf16 writeback and zero separate quantize_act launch!
//   2. nvfp4_gemv_blk16_small_m_kernel:
//      Full-speed INT8 dp4a Warp-GEMV folding per-16 activation block scales
//      into NVFP4 per-16 weight scales (identical 37/40 us DRAM speed, higher
//      activation dynamic range than per-row INT8, bit-exact M=1 vs M=4!).
// ============================================================================
template <int M, int kFixedK = 0>
__global__ void __launch_bounds__(512, (M == 1) ? 3 : 2)
    nvfp4_gate_up_swiglu_blk16_small_m_kernel(
        const int8_t *__restrict__ x_i8, const float *__restrict__ x_scales,
        const uint8_t *__restrict__ gu_w_u8,
        const uint8_t *__restrict__ gu_w_scales, float gate_gs, float up_gs,
        int8_t *__restrict__ out_q, float *__restrict__ out_blk_scales,
        int32_t N_inter, int32_t K) {
  constexpr int kWarps = 16;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  const int32_t blk_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t row = blk_idx * kWarps + warp_id;
  if (row >= N_inter)
    return;

  if constexpr (kFixedK != 0)
    K = kFixedK;
  const int32_t num_u4 = K >> 5;
  const auto *w_base = reinterpret_cast<const uint4 *>(gu_w_u8);
  const auto *s_base = reinterpret_cast<const uint16_t *>(gu_w_scales);
  const uint4 *gw_row = w_base + static_cast<size_t>(row * 2) * num_u4;
  const uint16_t *gs_row = s_base + static_cast<size_t>(row * 2) * num_u4;
  const uint4 *uw_row = w_base + static_cast<size_t>(row * 2 + 1) * num_u4;
  const uint16_t *us_row = s_base + static_cast<size_t>(row * 2 + 1) * num_u4;

  const auto *x_u4 = reinterpret_cast<const uint4 *>(x_i8);
  const int32_t x_row_u4 = K >> 4;

  float g_acc[M];
  float u_acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    g_acc[m] = 0.0f;
    u_acc[m] = 0.0f;
  }

#pragma unroll 1
  for (int32_t w_idx = lane_id; w_idx < num_u4; w_idx += 32) {
    const uint4 gw = ld_global_cs_u4(gw_row + w_idx);
    const uint16_t gs = ld_global_cs_u16(gs_row + w_idx);
    const uint4 uw = ld_global_cs_u4(uw_row + w_idx);
    const uint16_t us = ld_global_cs_u16(us_row + w_idx);
    const int32_t x_col = w_idx << 1;

    {
      const float gsf0 = fast_pos_fp8_to_f32(gs & 0xFFu);
      const float usf0 = fast_pos_fp8_to_f32(us & 0xFFu);
      uint32_t g0, g1, g2, g3;
      uint32_t u0, u1, u2, u3;
      unpack_fp4x8_canon_to_int8x8_x2(gw.x, g0, g1);
      unpack_fp4x8_canon_to_int8x8_x2(gw.y, g2, g3);
      unpack_fp4x8_canon_to_int8x8_x2(uw.x, u0, u1);
      unpack_fp4x8_canon_to_int8x8_x2(uw.y, u2, u3);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 x0 =
            __ldg(x_u4 + static_cast<size_t>(m) * x_row_u4 + x_col);
        int32_t gd = dp4a_s8(x0.x, g0, 0);
        gd = dp4a_s8(x0.y, g1, gd);
        gd = dp4a_s8(x0.z, g2, gd);
        gd = dp4a_s8(x0.w, g3, gd);
        g_acc[m] = fmaf(static_cast<float>(gd), gsf0, g_acc[m]);

        int32_t ud = dp4a_s8(x0.x, u0, 0);
        ud = dp4a_s8(x0.y, u1, ud);
        ud = dp4a_s8(x0.z, u2, ud);
        ud = dp4a_s8(x0.w, u3, ud);
        u_acc[m] = fmaf(static_cast<float>(ud), usf0, u_acc[m]);
      }
    }
    {
      const float gsf1 = fast_pos_fp8_to_f32((gs >> 8) & 0xFFu);
      const float usf1 = fast_pos_fp8_to_f32((us >> 8) & 0xFFu);
      uint32_t g0, g1, g2, g3;
      uint32_t u0, u1, u2, u3;
      unpack_fp4x8_canon_to_int8x8_x2(gw.z, g0, g1);
      unpack_fp4x8_canon_to_int8x8_x2(gw.w, g2, g3);
      unpack_fp4x8_canon_to_int8x8_x2(uw.z, u0, u1);
      unpack_fp4x8_canon_to_int8x8_x2(uw.w, u2, u3);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 x1 =
            __ldg(x_u4 + static_cast<size_t>(m) * x_row_u4 + x_col + 1);
        int32_t gd = dp4a_s8(x1.x, g0, 0);
        gd = dp4a_s8(x1.y, g1, gd);
        gd = dp4a_s8(x1.z, g2, gd);
        gd = dp4a_s8(x1.w, g3, gd);
        g_acc[m] = fmaf(static_cast<float>(gd), gsf1, g_acc[m]);

        int32_t ud = dp4a_s8(x1.x, u0, 0);
        ud = dp4a_s8(x1.y, u1, ud);
        ud = dp4a_s8(x1.z, u2, ud);
        ud = dp4a_s8(x1.w, u3, ud);
        u_acc[m] = fmaf(static_cast<float>(ud), usf1, u_acc[m]);
      }
    }
  }

  __shared__ float s_y[M][kWarps];
  const float half_ggs = 0.5f * gate_gs;
  const float half_ugs = 0.5f * up_gs;

#pragma unroll
  for (int m = 0; m < M; ++m) {
    float gv = g_acc[m];
    float uv = u_acc[m];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      gv += __shfl_xor_sync(0xFFFFFFFFu, gv, offset);
      uv += __shfl_xor_sync(0xFFFFFFFFu, uv, offset);
    }
    if (lane_id == 0) {
      const float xs = x_scales[m];
      const float g_val = gv * (half_ggs * xs);
      const float u_val = uv * (half_ugs * xs);
      const float silu_g = g_val / (1.0f + __expf(-g_val));
      s_y[m][warp_id] = silu_g * u_val;
    }
  }
  __syncthreads();

  // Warp 0 (lanes 0..15) quantizes all M 16-element blocks in-register!
  if (warp_id == 0) {
    const int32_t num_blks = N_inter >> 4;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float v = (lane_id < 16) ? s_y[m][lane_id] : 0.0f;
      float mx = fabsf(v);
#pragma unroll
      for (int offset = 8; offset > 0; offset >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
      }
      const float sc = (mx > 1e-8f) ? (mx / 127.0f) : 1.0f;
      const float inv = (mx > 1e-8f) ? (127.0f / mx) : 0.0f;
      if (lane_id < 16) {
        int qi = __float2int_rn(v * inv);
        qi = max(-127, min(127, qi));
        out_q[static_cast<size_t>(m) * N_inter + blk_idx * 16 + lane_id] =
            static_cast<int8_t>(qi);
      }
      if (lane_id == 0) {
        out_blk_scales[static_cast<size_t>(m) * num_blks + blk_idx] = sc;
      }
    }
  }
}

template <int M, int kFixedK = 0>
__global__ void __launch_bounds__(128, (M == 1) ? 10 : ((M <= 2) ? 12 : 8))
    nvfp4_gemv_blk16_small_m_kernel(const int8_t *__restrict__ x_i8,
                                    const float *__restrict__ x_blk_scales,
                                    const uint8_t *__restrict__ w_u8,
                                    const uint8_t *__restrict__ w_scales,
                                    float global_scale,
                                    __nv_bfloat16 *__restrict__ out_bf16,
                                    int32_t N, int32_t K) {
  constexpr int kWarps = 4;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * kWarps + warp_id;
  if (row >= N)
    return;

  if constexpr (kFixedK != 0)
    K = kFixedK;
  const int32_t num_u4 = K >> 5; // K / 32 (each uint4 = 32 FP4 = 2 blocks)
  const auto *w_row =
      reinterpret_cast<const uint4 *>(w_u8) + static_cast<size_t>(row) * num_u4;
  const auto *s_row = reinterpret_cast<const uint16_t *>(w_scales) +
                      static_cast<size_t>(row) * num_u4;
  const auto *x_u4 = reinterpret_cast<const uint4 *>(x_i8);
  const auto *x_sc2 = reinterpret_cast<const float2 *>(x_blk_scales);
  const int32_t x_row_u4 = K >> 4; // K / 16 uint4s per row

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    acc[m] = 0.0f;
  }

  int32_t w_idx = lane_id;
  if (w_idx < num_u4) {
    uint4 w_cur = ld_global_cs_u4(w_row + w_idx);
    uint16_t s_cur = ld_global_cs_u16(s_row + w_idx);
#pragma unroll 1
    for (; w_idx < num_u4; w_idx += 32) {
      uint4 w_nxt{};
      uint16_t s_nxt = 0;
      if (w_idx + 32 < num_u4) {
        w_nxt = ld_global_cs_u4(w_row + w_idx + 32);
        s_nxt = ld_global_cs_u16(s_row + w_idx + 32);
      }
      const float sf0 = fast_pos_fp8_to_f32(s_cur & 0xFFu);
      const float sf1 = fast_pos_fp8_to_f32((s_cur >> 8) & 0xFFu);
      const int32_t x_col = w_idx << 1;

      if constexpr (M == 1) {
        const float2 xsc = __ldg(x_sc2 + w_idx);
        {
          uint32_t b0, b1, b2, b3;
          unpack_fp4x8_canon_to_int8x8_x2(w_cur.x, b0, b1);
          unpack_fp4x8_canon_to_int8x8_x2(w_cur.y, b2, b3);
          const uint4 x0 = __ldg(x_u4 + x_col);
          int32_t d0 = dp4a_s8(x0.x, b0, 0);
          d0 = dp4a_s8(x0.y, b1, d0);
          d0 = dp4a_s8(x0.z, b2, d0);
          d0 = dp4a_s8(x0.w, b3, d0);
          acc[0] = fmaf(static_cast<float>(d0), sf0 * xsc.x, acc[0]);
        }
        {
          uint32_t b0, b1, b2, b3;
          unpack_fp4x8_canon_to_int8x8_x2(w_cur.z, b0, b1);
          unpack_fp4x8_canon_to_int8x8_x2(w_cur.w, b2, b3);
          const uint4 x1 = __ldg(x_u4 + x_col + 1);
          int32_t d1 = dp4a_s8(x1.x, b0, 0);
          d1 = dp4a_s8(x1.y, b1, d1);
          d1 = dp4a_s8(x1.z, b2, d1);
          d1 = dp4a_s8(x1.w, b3, d1);
          acc[0] = fmaf(static_cast<float>(d1), sf1 * xsc.y, acc[0]);
        }
      } else {
        uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
        unpack_fp4x8_canon_to_int8x8_x2(w_cur.x, b0, b1);
        unpack_fp4x8_canon_to_int8x8_x2(w_cur.y, b2, b3);
        unpack_fp4x8_canon_to_int8x8_x2(w_cur.z, b4, b5);
        unpack_fp4x8_canon_to_int8x8_x2(w_cur.w, b6, b7);
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const float2 xsc =
              __ldg(x_sc2 + static_cast<size_t>(m) * num_u4 + w_idx);
          const uint4 x0 =
              __ldg(x_u4 + static_cast<size_t>(m) * x_row_u4 + x_col + 0);
          const uint4 x1 =
              __ldg(x_u4 + static_cast<size_t>(m) * x_row_u4 + x_col + 1);
          int32_t d0 = dp4a_s8(x0.x, b0, 0);
          d0 = dp4a_s8(x0.y, b1, d0);
          d0 = dp4a_s8(x0.z, b2, d0);
          d0 = dp4a_s8(x0.w, b3, d0);
          int32_t d1 = dp4a_s8(x1.x, b4, 0);
          d1 = dp4a_s8(x1.y, b5, d1);
          d1 = dp4a_s8(x1.z, b6, d1);
          d1 = dp4a_s8(x1.w, b7, d1);
          acc[m] = fmaf(static_cast<float>(d0), sf0 * xsc.x, acc[m]);
          acc[m] = fmaf(static_cast<float>(d1), sf1 * xsc.y, acc[m]);
        }
      }
      w_cur = w_nxt;
      s_cur = s_nxt;
    }
  }

  const float half_gs = 0.5f * global_scale;
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float v = acc[m];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    if (lane_id == 0) {
      out_bf16[static_cast<size_t>(m) * N + row] =
          __float2bfloat16(v * half_gs);
    }
  }
}

// ============================================================================
// Small-M (M = 5..8) 2-Row-Per-Warp NVFP4 Linear Kernel
//   - Amortizes every x_i8 __ldg load across 2 adjacent output rows (row0,
//     row1), cutting L1/TEX activation pressure in HALF (424 -> 580 GB/s at
//     M=8!). Half-by-half unpack (8 live unpack regs instead of 16), 0 spills!
// ============================================================================
template <int M, bool HasResidual, int kFixedK = 0>
__global__ void __launch_bounds__(128, 6) nvfp4_gemv_2row_small_m_kernel(
    const int8_t *__restrict__ x_i8, const float *__restrict__ x_scales,
    const uint8_t *__restrict__ w_u8, const uint8_t *__restrict__ w_scales,
    float global_scale, const __nv_bfloat16 *__restrict__ residual_add,
    __nv_bfloat16 *__restrict__ out_bf16, int32_t N, int32_t K) {
  constexpr int kWarps = 4;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  const int32_t row0 =
      (static_cast<int32_t>(blockIdx.x) * kWarps + warp_id) * 2;
  if (row0 >= N)
    return;
  const int32_t row1 = row0 + 1;

  if constexpr (kFixedK != 0)
    K = kFixedK;
  const int32_t num_u4 = K >> 5;
  const auto *w_base = reinterpret_cast<const uint4 *>(w_u8);
  const auto *s_base = reinterpret_cast<const uint16_t *>(w_scales);
  const uint4 *w_row0 = w_base + static_cast<size_t>(row0) * num_u4;
  const uint4 *w_row1 = w_base + static_cast<size_t>(row1) * num_u4;
  const uint16_t *s_row0 = s_base + static_cast<size_t>(row0) * num_u4;
  const uint16_t *s_row1 = s_base + static_cast<size_t>(row1) * num_u4;
  const auto *x_u4 = reinterpret_cast<const uint4 *>(x_i8);
  const int32_t x_row_u4 = K >> 4;

  float acc0[M];
  float acc1[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    acc0[m] = 0.0f;
    acc1[m] = 0.0f;
  }

#pragma unroll 1
  for (int32_t w_idx = lane_id; w_idx < num_u4; w_idx += 32) {
    const uint4 w0 = ld_global_cs_u4(w_row0 + w_idx);
    const uint16_t s0 = ld_global_cs_u16(s_row0 + w_idx);
    const uint4 w1 = ld_global_cs_u4(w_row1 + w_idx);
    const uint16_t s1 = ld_global_cs_u16(s_row1 + w_idx);
    const int32_t x_col = w_idx << 1;

    // Half 0 (16 elems): share single x0 load across both row0 and row1!
    {
      const float sf0_0 = fast_pos_fp8_to_f32(s0 & 0xFFu);
      const float sf1_0 = fast_pos_fp8_to_f32(s1 & 0xFFu);
      uint32_t a0, a1, a2, a3;
      uint32_t b0, b1, b2, b3;
      unpack_fp4x8_canon_to_int8x8_x2(w0.x, a0, a1);
      unpack_fp4x8_canon_to_int8x8_x2(w0.y, a2, a3);
      unpack_fp4x8_canon_to_int8x8_x2(w1.x, b0, b1);
      unpack_fp4x8_canon_to_int8x8_x2(w1.y, b2, b3);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 x0 =
            __ldg(x_u4 + static_cast<size_t>(m) * x_row_u4 + x_col);
        int32_t d0 = dp4a_s8(x0.x, a0, 0);
        d0 = dp4a_s8(x0.y, a1, d0);
        d0 = dp4a_s8(x0.z, a2, d0);
        d0 = dp4a_s8(x0.w, a3, d0);
        acc0[m] = fmaf(static_cast<float>(d0), sf0_0, acc0[m]);

        int32_t d1 = dp4a_s8(x0.x, b0, 0);
        d1 = dp4a_s8(x0.y, b1, d1);
        d1 = dp4a_s8(x0.z, b2, d1);
        d1 = dp4a_s8(x0.w, b3, d1);
        acc1[m] = fmaf(static_cast<float>(d1), sf1_0, acc1[m]);
      }
    }

    // Half 1 (16 elems): share single x1 load across both row0 and row1!
    {
      const float sf0_1 = fast_pos_fp8_to_f32((s0 >> 8) & 0xFFu);
      const float sf1_1 = fast_pos_fp8_to_f32((s1 >> 8) & 0xFFu);
      uint32_t a0, a1, a2, a3;
      uint32_t b0, b1, b2, b3;
      unpack_fp4x8_canon_to_int8x8_x2(w0.z, a0, a1);
      unpack_fp4x8_canon_to_int8x8_x2(w0.w, a2, a3);
      unpack_fp4x8_canon_to_int8x8_x2(w1.z, b0, b1);
      unpack_fp4x8_canon_to_int8x8_x2(w1.w, b2, b3);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 x1 =
            __ldg(x_u4 + static_cast<size_t>(m) * x_row_u4 + x_col + 1);
        int32_t d0 = dp4a_s8(x1.x, a0, 0);
        d0 = dp4a_s8(x1.y, a1, d0);
        d0 = dp4a_s8(x1.z, a2, d0);
        d0 = dp4a_s8(x1.w, a3, d0);
        acc0[m] = fmaf(static_cast<float>(d0), sf0_1, acc0[m]);

        int32_t d1 = dp4a_s8(x1.x, b0, 0);
        d1 = dp4a_s8(x1.y, b1, d1);
        d1 = dp4a_s8(x1.z, b2, d1);
        d1 = dp4a_s8(x1.w, b3, d1);
        acc1[m] = fmaf(static_cast<float>(d1), sf1_1, acc1[m]);
      }
    }
  }

  const float half_gs = 0.5f * global_scale;
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float v0 = acc0[m];
    float v1 = acc1[m];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, offset);
      v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, offset);
    }
    if (lane_id == 0) {
      const float sc = half_gs * x_scales[m];
      float o0 = v0 * sc;
      float o1 = v1 * sc;
      if constexpr (HasResidual) {
        const __nv_bfloat162 r2 = *reinterpret_cast<const __nv_bfloat162 *>(
            &residual_add[static_cast<size_t>(m) * N + row0]);
        const float2 rf = __bfloat1622float2(r2);
        o0 += rf.x;
        o1 += rf.y;
      }
      *reinterpret_cast<__nv_bfloat162 *>(
          &out_bf16[static_cast<size_t>(m) * N + row0]) =
          __floats2bfloat162_rn(o0, o1);
    }
  }
}

// ============================================================================
// Small-M (M = 1..8) Fused NVFP4 GateUp + SwiGLU Kernel
//   - Row-paired [gate_row, up_row] DRAM layout cuts active DRAM row streams
//     in half (contiguous 20 KB burst per 4-warp CTA!).
//   - Shares each x_i8 __ldg load ONCE across gate and up, unpacking half-by-
//     half (8 live unpack regs instead of 16) with ZERO spills for all M=1..8!
// ============================================================================
template <int M, int kFixedK = 0>
__global__ void __launch_bounds__(128, (M == 1) ? 12 : ((M <= 4) ? 8 : 6))
    nvfp4_gate_up_swiglu_small_m_kernel(const int8_t *__restrict__ x_i8,
                                        const float *__restrict__ x_scales,
                                        const uint8_t *__restrict__ w_gu_u8,
                                        const uint8_t *__restrict__ w_gu_scales,
                                        float gate_gscale, float up_gscale,
                                        __nv_bfloat16 *__restrict__ inter_bf16,
                                        int32_t inter, int32_t K) {
  constexpr int kWarps = 4;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * kWarps + warp_id;
  if (row >= inter)
    return;

  if constexpr (kFixedK != 0)
    K = kFixedK;
  const int32_t num_u4 = K >> 5;
  const auto *wg_base = reinterpret_cast<const uint4 *>(w_gu_u8);
  const auto *sg_base = reinterpret_cast<const uint16_t *>(w_gu_scales);
  // Row-paired layout: gate[row] at 2*row, up[row] at 2*row + 1!
  const uint4 *wg_row = wg_base + static_cast<size_t>(row * 2) * num_u4;
  const uint4 *wu_row = wg_base + static_cast<size_t>(row * 2 + 1) * num_u4;
  const uint16_t *sg_row = sg_base + static_cast<size_t>(row * 2) * num_u4;
  const uint16_t *su_row = sg_base + static_cast<size_t>(row * 2 + 1) * num_u4;
  const auto *x_u4 = reinterpret_cast<const uint4 *>(x_i8);
  const int32_t x_row_u4 = K >> 4;

  float g_acc[M];
  float u_acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    g_acc[m] = 0.0f;
    u_acc[m] = 0.0f;
  }

  auto process_u4 = [&](int32_t w_idx) {
    const uint4 gw = ld_global_cs_u4(wg_row + w_idx);
    const uint16_t gs = ld_global_cs_u16(sg_row + w_idx);
    const uint4 uw = ld_global_cs_u4(wu_row + w_idx);
    const uint16_t us = ld_global_cs_u16(su_row + w_idx);
    const int32_t x_col = w_idx << 1;

    // Half 0 (16 elems): share single x0 load across both gate and up!
    {
      const float gsf0 = fast_pos_fp8_to_f32(gs & 0xFFu);
      const float usf0 = fast_pos_fp8_to_f32(us & 0xFFu);
      uint32_t gb0, gb1, gb2, gb3;
      uint32_t ub0, ub1, ub2, ub3;
      unpack_fp4x8_canon_to_int8x8_x2(gw.x, gb0, gb1);
      unpack_fp4x8_canon_to_int8x8_x2(gw.y, gb2, gb3);
      unpack_fp4x8_canon_to_int8x8_x2(uw.x, ub0, ub1);
      unpack_fp4x8_canon_to_int8x8_x2(uw.y, ub2, ub3);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 x0 =
            __ldg(x_u4 + static_cast<size_t>(m) * x_row_u4 + x_col);
        int32_t gd = dp4a_s8(x0.x, gb0, 0);
        gd = dp4a_s8(x0.y, gb1, gd);
        gd = dp4a_s8(x0.z, gb2, gd);
        gd = dp4a_s8(x0.w, gb3, gd);
        g_acc[m] = fmaf(static_cast<float>(gd), gsf0, g_acc[m]);

        int32_t ud = dp4a_s8(x0.x, ub0, 0);
        ud = dp4a_s8(x0.y, ub1, ud);
        ud = dp4a_s8(x0.z, ub2, ud);
        ud = dp4a_s8(x0.w, ub3, ud);
        u_acc[m] = fmaf(static_cast<float>(ud), usf0, u_acc[m]);
      }
    }

    // Half 1 (16 elems): reuse gb0..3 & ub0..3, share single x1 load!
    {
      const float gsf1 = fast_pos_fp8_to_f32((gs >> 8) & 0xFFu);
      const float usf1 = fast_pos_fp8_to_f32((us >> 8) & 0xFFu);
      uint32_t gb0, gb1, gb2, gb3;
      uint32_t ub0, ub1, ub2, ub3;
      unpack_fp4x8_canon_to_int8x8_x2(gw.z, gb0, gb1);
      unpack_fp4x8_canon_to_int8x8_x2(gw.w, gb2, gb3);
      unpack_fp4x8_canon_to_int8x8_x2(uw.z, ub0, ub1);
      unpack_fp4x8_canon_to_int8x8_x2(uw.w, ub2, ub3);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 x1 =
            __ldg(x_u4 + static_cast<size_t>(m) * x_row_u4 + x_col + 1);
        int32_t gd = dp4a_s8(x1.x, gb0, 0);
        gd = dp4a_s8(x1.y, gb1, gd);
        gd = dp4a_s8(x1.z, gb2, gd);
        gd = dp4a_s8(x1.w, gb3, gd);
        g_acc[m] = fmaf(static_cast<float>(gd), gsf1, g_acc[m]);

        int32_t ud = dp4a_s8(x1.x, ub0, 0);
        ud = dp4a_s8(x1.y, ub1, ud);
        ud = dp4a_s8(x1.z, ub2, ud);
        ud = dp4a_s8(x1.w, ub3, ud);
        u_acc[m] = fmaf(static_cast<float>(ud), usf1, u_acc[m]);
      }
    }
  };

#pragma unroll 1
  for (int32_t w_idx = lane_id; w_idx < num_u4; w_idx += 32) {
    process_u4(w_idx);
  }

  const float half_g = 0.5f * gate_gscale;
  const float half_u = 0.5f * up_gscale;
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float gv = g_acc[m];
    float uv = u_acc[m];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      gv += __shfl_xor_sync(0xFFFFFFFFu, gv, offset);
      uv += __shfl_xor_sync(0xFFFFFFFFu, uv, offset);
    }
    if (lane_id == 0) {
      const float xs = x_scales[m];
      const float g_val = gv * (half_g * xs);
      const float u_val = uv * (half_u * xs);
      const float y = silu_f32(g_val) * u_val;
      inter_bf16[static_cast<size_t>(m) * inter + row] = __float2bfloat16(y);
    }
  }
}

// ============================================================================
// Large-M (M >= 9) INT8 Tensor Core MMA GEMM for Dense NVFP4 Linear
//   - Tile: BM=64, BN=64, BK=64 (4 block-16 scale groups per K-tile)
//   - 4 warps (2x2 grid): each warp computes 32x32 via 2x4 mma.m16n8k16.s32.s8
//   - Double-buffered cp.async.cg SMEM staging; direct register FP4->INT8
//     unpack per k16 block matching exact NVFP4 group_size=16!
// ============================================================================
template <bool HasResidual>
__global__ void __launch_bounds__(128, 2) nvfp4_gemm_mma_kernel(
    const int8_t *__restrict__ x_i8, const float *__restrict__ x_scales,
    const uint8_t *__restrict__ w_u8, const uint8_t *__restrict__ w_scales,
    float global_scale, const __nv_bfloat16 *__restrict__ residual_add,
    __nv_bfloat16 *__restrict__ out_bf16, int32_t M, int32_t N, int32_t K) {
  constexpr int kBM = 64;
  constexpr int kBN = 64;
  constexpr int kBK = 64;

  __shared__ alignas(16) int8_t s_A[2][kBM][kBK];       // 2 * 4096 B = 8 KB
  __shared__ alignas(16) uint8_t s_W[2][kBN][kBK >> 1]; // 2 * 2048 B = 4 KB
  __shared__ alignas(16) uint8_t s_S[2][kBN][kBK >> 4]; // 2 *  256 B = 0.5 KB

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  const int32_t group_id = lane_id >> 2; // 0..7
  const int32_t tid_g = lane_id & 3;     // 0..3

  const int32_t warp_m = warp_id >> 1; // 0..1 -> 32 rows each
  const int32_t warp_n = warp_id & 1;  // 0..1 -> 32 cols each

  const int32_t block_m = static_cast<int32_t>(blockIdx.y) * kBM;
  const int32_t block_n = static_cast<int32_t>(blockIdx.x) * kBN;

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        acc[mi][ni][c] = 0.0f;
      }
    }
  }

  const int32_t num_k_tiles = K / kBK;
  const size_t w_stride = static_cast<size_t>(K) >> 1;
  const size_t s_stride = static_cast<size_t>(K) >> 4;

  auto issue_load = [&](int32_t kt, int32_t stage) {
    const int32_t k_off = kt * kBK;
    // Load s_A: 64 rows * 4 chunks of 16B = 256 chunks -> 2 chunks/thread.
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int32_t idx = pass * 128 + tid;
      const int32_t r = idx >> 2;  // 0..63
      const int32_t c16 = idx & 3; // 0..3
      const int32_t sw_c16 = c16 ^ (r & 3);
      const int32_t gr = block_m + r;
      const void *src = x_i8 + static_cast<size_t>(gr) * K + k_off + (c16 << 4);
      cp_async_cg_16_z(smem_u32(&s_A[stage][r][sw_c16 << 4]), src,
                       (gr < M) ? 16 : 0);
    }
    // Load s_W: 64 rows * 2 chunks of 16B = 128 chunks -> 1 chunk/thread.
    {
      const int32_t r = tid >> 1;  // 0..63
      const int32_t c16 = tid & 1; // 0..1
      const int32_t gr = block_n + r;
      const void *src =
          w_u8 + static_cast<size_t>(gr) * w_stride + (k_off >> 1) + (c16 << 4);
      cp_async_cg_16_z(smem_u32(&s_W[stage][r][c16 << 4]), src,
                       (gr < N) ? 16 : 0);
    }
    // Load s_S: 64 rows * 4 bytes -> 64 threads load 1 uint32_t each.
    if (tid < kBN) {
      const int32_t gr = block_n + tid;
      uint32_t sv = 0u;
      if (gr < N) {
        sv = *reinterpret_cast<const uint32_t *>(
            w_scales + static_cast<size_t>(gr) * s_stride + (k_off >> 4));
      }
      *reinterpret_cast<uint32_t *>(s_S[stage][tid]) = sv;
    }
    cp_async_commit();
  };

  issue_load(0, 0);

  for (int32_t kt = 0; kt < num_k_tiles; ++kt) {
    const int32_t stage = kt & 1;
    if (kt + 1 < num_k_tiles) {
      issue_load(kt + 1, stage ^ 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      // Load 2 M-tiles of A (each 16x16 int8): a_frag[mi][0..1].
      uint32_t a_frag[2][2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int32_t r0 = warp_m * 32 + mi * 16 + group_id;
        const int32_t r1 = r0 + 8;
        const int32_t sw0 = ks ^ (r0 & 3);
        const int32_t sw1 = ks ^ (r1 & 3);
        a_frag[mi][0] = *reinterpret_cast<const uint32_t *>(
            &s_A[stage][r0][(sw0 << 4) + (tid_g << 2)]);
        a_frag[mi][1] = *reinterpret_cast<const uint32_t *>(
            &s_A[stage][r1][(sw1 << 4) + (tid_g << 2)]);
      }

      // Process 4 N-tiles (each 8 cols -> 32 cols total for this warp).
      // Pair (ni=0,1) and (ni=2,3) to share canonicalized 8-nibble unpack!
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int32_t n0 = warp_n * 32 + (np * 2 + 0) * 8 + group_id;
        const int32_t n1 = warp_n * 32 + (np * 2 + 1) * 8 + group_id;
        const uint16_t raw0 = *reinterpret_cast<const uint16_t *>(
            &s_W[stage][n0][(ks << 3) + (tid_g << 1)]);
        const uint16_t raw1 = *reinterpret_cast<const uint16_t *>(
            &s_W[stage][n1][(ks << 3) + (tid_g << 1)]);
        uint32_t b0, b1;
        unpack_fp4x8_canon_to_int8x8_x2(static_cast<uint32_t>(raw0) |
                                            (static_cast<uint32_t>(raw1) << 16),
                                        b0, b1);

        const uint32_t b_pair[2] = {b0, b1};
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int32_t ni = np * 2 + sub;
          const int32_t c0 = warp_n * 32 + ni * 8 + (tid_g << 1) + 0;
          const int32_t c1 = c0 + 1;
          const float sf0 = fast_pos_fp8_to_f32(s_S[stage][c0][ks]);
          const float sf1 = fast_pos_fp8_to_f32(s_S[stage][c1][ks]);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            constexpr int32_t kZero[4] = {0, 0, 0, 0};
            int32_t d[4];
            mma_m16n8k16_s32_s8(d, a_frag[mi], b_pair[sub], kZero);
            acc[mi][ni][0] =
                fmaf(static_cast<float>(d[0]), sf0, acc[mi][ni][0]);
            acc[mi][ni][1] =
                fmaf(static_cast<float>(d[1]), sf1, acc[mi][ni][1]);
            acc[mi][ni][2] =
                fmaf(static_cast<float>(d[2]), sf0, acc[mi][ni][2]);
            acc[mi][ni][3] =
                fmaf(static_cast<float>(d[3]), sf1, acc[mi][ni][3]);
          }
        }
      }
    }
    __syncthreads();
  }

  const float half_gs = 0.5f * global_scale;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int32_t gm0 = block_m + warp_m * 32 + mi * 16 + group_id;
    const int32_t gm1 = gm0 + 8;
    const float sc0 = (gm0 < M) ? (half_gs * x_scales[gm0]) : 0.0f;
    const float sc1 = (gm1 < M) ? (half_gs * x_scales[gm1]) : 0.0f;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int32_t gn0 = block_n + warp_n * 32 + ni * 8 + (tid_g << 1);
      if (gn0 < N) {
        if (gm0 < M) {
          float v0 = acc[mi][ni][0] * sc0;
          float v1 = acc[mi][ni][1] * sc0;
          if constexpr (HasResidual) {
            const __nv_bfloat162 r2 = *reinterpret_cast<const __nv_bfloat162 *>(
                &residual_add[static_cast<size_t>(gm0) * N + gn0]);
            const float2 rf = __bfloat1622float2(r2);
            v0 += rf.x;
            v1 += rf.y;
          }
          *reinterpret_cast<__nv_bfloat162 *>(
              &out_bf16[static_cast<size_t>(gm0) * N + gn0]) =
              __floats2bfloat162_rn(v0, v1);
        }
        if (gm1 < M) {
          float v2 = acc[mi][ni][2] * sc1;
          float v3 = acc[mi][ni][3] * sc1;
          if constexpr (HasResidual) {
            const __nv_bfloat162 r2 = *reinterpret_cast<const __nv_bfloat162 *>(
                &residual_add[static_cast<size_t>(gm1) * N + gn0]);
            const float2 rf = __bfloat1622float2(r2);
            v2 += rf.x;
            v3 += rf.y;
          }
          *reinterpret_cast<__nv_bfloat162 *>(
              &out_bf16[static_cast<size_t>(gm1) * N + gn0]) =
              __floats2bfloat162_rn(v2, v3);
        }
      }
    }
  }
}

// ============================================================================
// Large-M (M >= 9) Fused NVFP4 GateUp + SwiGLU MMA Kernel
//   - Tile: BM=64, BN=32 (both gate & up for the same 32 cols!), BK=64
//   - 4 warps (2x2 grid): each warp computes 32x16 gate + 32x16 up -> silu(g)*u
//     directly in registers, sharing s_A once across gate and up!
// ============================================================================
__global__ void __launch_bounds__(128, 2)
    nvfp4_gate_up_swiglu_mma_kernel(const int8_t *__restrict__ x_i8,
                                    const float *__restrict__ x_scales,
                                    const uint8_t *__restrict__ w_gu_u8,
                                    const uint8_t *__restrict__ w_gu_scales,
                                    float gate_gscale, float up_gscale,
                                    __nv_bfloat16 *__restrict__ inter_bf16,
                                    int32_t M, int32_t inter, int32_t K) {
  constexpr int kBM = 64;
  constexpr int kBN = 32;
  constexpr int kBK = 64;

  __shared__ alignas(16) int8_t s_A[2][kBM][kBK];        // 8 KB
  __shared__ alignas(16) uint8_t s_Wg[2][kBN][kBK >> 1]; // 2 KB
  __shared__ alignas(16) uint8_t s_Wu[2][kBN][kBK >> 1]; // 2 KB
  __shared__ alignas(16) uint8_t s_Sg[2][kBN][kBK >> 4]; // 256 B
  __shared__ alignas(16) uint8_t s_Su[2][kBN][kBK >> 4]; // 256 B

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  const int32_t group_id = lane_id >> 2;
  const int32_t tid_g = lane_id & 3;

  const int32_t warp_m = warp_id >> 1; // 0..1 -> 32 rows each
  const int32_t warp_n = warp_id & 1;  // 0..1 -> 16 cols each

  const int32_t block_m = static_cast<int32_t>(blockIdx.y) * kBM;
  const int32_t block_n = static_cast<int32_t>(blockIdx.x) * kBN;

  float g_acc[2][2][4];
  float u_acc[2][2][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        g_acc[mi][ni][c] = 0.0f;
        u_acc[mi][ni][c] = 0.0f;
      }
    }
  }

  const int32_t num_k_tiles = K / kBK;
  const size_t w_stride = static_cast<size_t>(K) >> 1;
  const size_t s_stride = static_cast<size_t>(K) >> 4;

  auto issue_load = [&](int32_t kt, int32_t stage) {
    const int32_t k_off = kt * kBK;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int32_t idx = pass * 128 + tid;
      const int32_t r = idx >> 2;
      const int32_t c16 = idx & 3;
      const int32_t sw_c16 = c16 ^ (r & 3);
      const int32_t gr = block_m + r;
      const void *src = x_i8 + static_cast<size_t>(gr) * K + k_off + (c16 << 4);
      cp_async_cg_16_z(smem_u32(&s_A[stage][r][sw_c16 << 4]), src,
                       (gr < M) ? 16 : 0);
    }
    // Load s_Wg (tid < 64) and s_Wu (tid >= 64) from row-paired [gate, up]
    if (tid < 64) {
      const int32_t r = tid >> 1;
      const int32_t c16 = tid & 1;
      const int32_t gr = block_n + r;
      const void *src = w_gu_u8 + static_cast<size_t>(gr * 2) * w_stride +
                        (k_off >> 1) + (c16 << 4);
      cp_async_cg_16_z(smem_u32(&s_Wg[stage][r][c16 << 4]), src,
                       (gr < inter) ? 16 : 0);
    } else {
      const int32_t t2 = tid - 64;
      const int32_t r = t2 >> 1;
      const int32_t c16 = t2 & 1;
      const int32_t gr = block_n + r;
      const void *src = w_gu_u8 + static_cast<size_t>(gr * 2 + 1) * w_stride +
                        (k_off >> 1) + (c16 << 4);
      cp_async_cg_16_z(smem_u32(&s_Wu[stage][r][c16 << 4]), src,
                       (gr < inter) ? 16 : 0);
    }
    if (tid < kBN) {
      const int32_t gr = block_n + tid;
      uint32_t sgv = 0u, suv = 0u;
      if (gr < inter) {
        sgv = *reinterpret_cast<const uint32_t *>(
            w_gu_scales + static_cast<size_t>(gr * 2) * s_stride +
            (k_off >> 4));
        suv = *reinterpret_cast<const uint32_t *>(
            w_gu_scales + static_cast<size_t>(gr * 2 + 1) * s_stride +
            (k_off >> 4));
      }
      *reinterpret_cast<uint32_t *>(s_Sg[stage][tid]) = sgv;
      *reinterpret_cast<uint32_t *>(s_Su[stage][tid]) = suv;
    }
    cp_async_commit();
  };

  issue_load(0, 0);

  for (int32_t kt = 0; kt < num_k_tiles; ++kt) {
    const int32_t stage = kt & 1;
    if (kt + 1 < num_k_tiles) {
      issue_load(kt + 1, stage ^ 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a_frag[2][2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int32_t r0 = warp_m * 32 + mi * 16 + group_id;
        const int32_t r1 = r0 + 8;
        const int32_t sw0 = ks ^ (r0 & 3);
        const int32_t sw1 = ks ^ (r1 & 3);
        a_frag[mi][0] = *reinterpret_cast<const uint32_t *>(
            &s_A[stage][r0][(sw0 << 4) + (tid_g << 2)]);
        a_frag[mi][1] = *reinterpret_cast<const uint32_t *>(
            &s_A[stage][r1][(sw1 << 4) + (tid_g << 2)]);
      }

      const int32_t n0 = warp_n * 16 + group_id;
      const int32_t n1 = n0 + 8;

      // Gate: 2 N-tiles (16 cols)
      {
        const uint16_t rg0 = *reinterpret_cast<const uint16_t *>(
            &s_Wg[stage][n0][(ks << 3) + (tid_g << 1)]);
        const uint16_t rg1 = *reinterpret_cast<const uint16_t *>(
            &s_Wg[stage][n1][(ks << 3) + (tid_g << 1)]);
        uint32_t bg0, bg1;
        unpack_fp4x8_canon_to_int8x8_x2(static_cast<uint32_t>(rg0) |
                                            (static_cast<uint32_t>(rg1) << 16),
                                        bg0, bg1);
        const uint32_t bg[2] = {bg0, bg1};
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          const int32_t c0 = warp_n * 16 + ni * 8 + (tid_g << 1);
          const float sf0 = fast_pos_fp8_to_f32(s_Sg[stage][c0][ks]);
          const float sf1 = fast_pos_fp8_to_f32(s_Sg[stage][c0 + 1][ks]);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            constexpr int32_t kZero[4] = {0, 0, 0, 0};
            int32_t d[4];
            mma_m16n8k16_s32_s8(d, a_frag[mi], bg[ni], kZero);
            g_acc[mi][ni][0] =
                fmaf(static_cast<float>(d[0]), sf0, g_acc[mi][ni][0]);
            g_acc[mi][ni][1] =
                fmaf(static_cast<float>(d[1]), sf1, g_acc[mi][ni][1]);
            g_acc[mi][ni][2] =
                fmaf(static_cast<float>(d[2]), sf0, g_acc[mi][ni][2]);
            g_acc[mi][ni][3] =
                fmaf(static_cast<float>(d[3]), sf1, g_acc[mi][ni][3]);
          }
        }
      }

      // Up: 2 N-tiles (same 16 cols)
      {
        const uint16_t ru0 = *reinterpret_cast<const uint16_t *>(
            &s_Wu[stage][n0][(ks << 3) + (tid_g << 1)]);
        const uint16_t ru1 = *reinterpret_cast<const uint16_t *>(
            &s_Wu[stage][n1][(ks << 3) + (tid_g << 1)]);
        uint32_t bu0, bu1;
        unpack_fp4x8_canon_to_int8x8_x2(static_cast<uint32_t>(ru0) |
                                            (static_cast<uint32_t>(ru1) << 16),
                                        bu0, bu1);
        const uint32_t bu[2] = {bu0, bu1};
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          const int32_t c0 = warp_n * 16 + ni * 8 + (tid_g << 1);
          const float sf0 = fast_pos_fp8_to_f32(s_Su[stage][c0][ks]);
          const float sf1 = fast_pos_fp8_to_f32(s_Su[stage][c0 + 1][ks]);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            constexpr int32_t kZero[4] = {0, 0, 0, 0};
            int32_t d[4];
            mma_m16n8k16_s32_s8(d, a_frag[mi], bu[ni], kZero);
            u_acc[mi][ni][0] =
                fmaf(static_cast<float>(d[0]), sf0, u_acc[mi][ni][0]);
            u_acc[mi][ni][1] =
                fmaf(static_cast<float>(d[1]), sf1, u_acc[mi][ni][1]);
            u_acc[mi][ni][2] =
                fmaf(static_cast<float>(d[2]), sf0, u_acc[mi][ni][2]);
            u_acc[mi][ni][3] =
                fmaf(static_cast<float>(d[3]), sf1, u_acc[mi][ni][3]);
          }
        }
      }
    }
    __syncthreads();
  }

  const float half_g = 0.5f * gate_gscale;
  const float half_u = 0.5f * up_gscale;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int32_t gm0 = block_m + warp_m * 32 + mi * 16 + group_id;
    const int32_t gm1 = gm0 + 8;
    const float xs0 = (gm0 < M) ? x_scales[gm0] : 0.0f;
    const float xs1 = (gm1 < M) ? x_scales[gm1] : 0.0f;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int32_t gn0 = block_n + warp_n * 16 + ni * 8 + (tid_g << 1);
      if (gn0 < inter) {
        if (gm0 < M) {
          const float y0 = silu_f32(g_acc[mi][ni][0] * (half_g * xs0)) *
                           (u_acc[mi][ni][0] * (half_u * xs0));
          const float y1 = silu_f32(g_acc[mi][ni][1] * (half_g * xs0)) *
                           (u_acc[mi][ni][1] * (half_u * xs0));
          *reinterpret_cast<__nv_bfloat162 *>(
              &inter_bf16[static_cast<size_t>(gm0) * inter + gn0]) =
              __floats2bfloat162_rn(y0, y1);
        }
        if (gm1 < M) {
          const float y2 = silu_f32(g_acc[mi][ni][2] * (half_g * xs1)) *
                           (u_acc[mi][ni][2] * (half_u * xs1));
          const float y3 = silu_f32(g_acc[mi][ni][3] * (half_g * xs1)) *
                           (u_acc[mi][ni][3] * (half_u * xs1));
          *reinterpret_cast<__nv_bfloat162 *>(
              &inter_bf16[static_cast<size_t>(gm1) * inter + gn0]) =
              __floats2bfloat162_rn(y2, y3);
        }
      }
    }
  }
}

template <int M, bool HasResidual>
Status
dispatch_nvfp4_gemv_res(const Sm86Traits::QuantAct &x, __nv_bfloat16 *out_bf16,
                        const __nv_bfloat16 *residual_add,
                        const Nvfp4LinearWeight &w, cudaStream_t stream) {
  // For M >= 5 and large enough N (>= 2048 -> >= 256 CTAs), use 2-row/warp
  // kernel to halve x_i8 L1/TEX load traffic (+37% speedup at M=8!).
  if constexpr (M >= 5) {
    if (w.out_features >= 2048 && (w.out_features & 1) == 0) {
      const int32_t grid2 = (w.out_features / 2 + 3) / 4;
      if (w.in_features == 5120) {
        nvfp4_gemv_2row_small_m_kernel<M, HasResidual, 5120>
            <<<grid2, 128, 0, stream>>>(
                x.data, x.scales, static_cast<const uint8_t *>(w.w_data),
                static_cast<const uint8_t *>(w.w_scales), w.global_scale,
                residual_add, out_bf16, w.out_features, w.in_features);
      } else if (w.in_features == 8704) {
        nvfp4_gemv_2row_small_m_kernel<M, HasResidual, 8704>
            <<<grid2, 128, 0, stream>>>(
                x.data, x.scales, static_cast<const uint8_t *>(w.w_data),
                static_cast<const uint8_t *>(w.w_scales), w.global_scale,
                residual_add, out_bf16, w.out_features, w.in_features);
      } else {
        nvfp4_gemv_2row_small_m_kernel<M, HasResidual, 0>
            <<<grid2, 128, 0, stream>>>(
                x.data, x.scales, static_cast<const uint8_t *>(w.w_data),
                static_cast<const uint8_t *>(w.w_scales), w.global_scale,
                residual_add, out_bf16, w.out_features, w.in_features);
      }
      EDGENG_CUDA_CHECK(cudaGetLastError());
      return Status::ok();
    }
  }
  const int32_t grid = (w.out_features + 3) / 4;
  if (w.in_features == 5120) {
    nvfp4_gemv_small_m_kernel<M, HasResidual, 5120><<<grid, 128, 0, stream>>>(
        x.data, x.scales, static_cast<const uint8_t *>(w.w_data),
        static_cast<const uint8_t *>(w.w_scales), w.global_scale, residual_add,
        out_bf16, w.out_features, w.in_features);
  } else if (w.in_features == 8704) {
    nvfp4_gemv_small_m_kernel<M, HasResidual, 8704><<<grid, 128, 0, stream>>>(
        x.data, x.scales, static_cast<const uint8_t *>(w.w_data),
        static_cast<const uint8_t *>(w.w_scales), w.global_scale, residual_add,
        out_bf16, w.out_features, w.in_features);
  } else {
    nvfp4_gemv_small_m_kernel<M, HasResidual, 0><<<grid, 128, 0, stream>>>(
        x.data, x.scales, static_cast<const uint8_t *>(w.w_data),
        static_cast<const uint8_t *>(w.w_scales), w.global_scale, residual_add,
        out_bf16, w.out_features, w.in_features);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

template <int M>
Status dispatch_nvfp4_gemv(const Sm86Traits::QuantAct &x,
                           __nv_bfloat16 *out_bf16,
                           const __nv_bfloat16 *residual_add,
                           const Nvfp4LinearWeight &w, cudaStream_t stream) {
  if (residual_add != nullptr) {
    return dispatch_nvfp4_gemv_res<M, true>(x, out_bf16, residual_add, w,
                                            stream);
  }
  return dispatch_nvfp4_gemv_res<M, false>(x, out_bf16, nullptr, w, stream);
}

template <int M>
Status dispatch_nvfp4_gu_gemv(const Sm86Traits::QuantAct &x,
                              __nv_bfloat16 *inter_bf16,
                              const Nvfp4GateUpWeight &w, cudaStream_t stream) {
  const int32_t grid = (w.intermediate_size + 3) / 4;
  if (w.hidden_size == 5120) {
    nvfp4_gate_up_swiglu_small_m_kernel<M, 5120><<<grid, 128, 0, stream>>>(
        x.data, x.scales, static_cast<const uint8_t *>(w.w_data),
        static_cast<const uint8_t *>(w.w_scales), w.gate_global_scale,
        w.up_global_scale, inter_bf16, w.intermediate_size, w.hidden_size);
  } else {
    nvfp4_gate_up_swiglu_small_m_kernel<M, 0><<<grid, 128, 0, stream>>>(
        x.data, x.scales, static_cast<const uint8_t *>(w.w_data),
        static_cast<const uint8_t *>(w.w_scales), w.gate_global_scale,
        w.up_global_scale, inter_bf16, w.intermediate_size, w.hidden_size);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

} // namespace

Nvfp4LinearFootprint
Sm86KernelBackend::nvfp4_weight_footprint(int32_t N, int32_t K) const {
  return Nvfp4LinearFootprint{
      static_cast<size_t>(N) * static_cast<size_t>(K >> 1),
      static_cast<size_t>(N) * static_cast<size_t>(K >> 4)};
}

Status Sm86KernelBackend::repack_nvfp4_weight_rows(
    const uint8_t *raw_u8, const uint8_t *raw_scales, Nvfp4LinearWeight &dst,
    int32_t row_offset, int32_t chunk_n, cudaStream_t stream) const {
  if (chunk_n <= 0)
    return Status::ok();
  if (!raw_u8 || !raw_scales || !dst.is_valid() || row_offset < 0 ||
      row_offset + chunk_n > dst.out_features || (dst.in_features % 64) != 0) {
    return Status::error(-1, "Invalid args for sm86 repack_nvfp4_weight_rows");
  }
  const size_t w_row_bytes = static_cast<size_t>(dst.in_features) >> 1;
  const size_t s_row_bytes = static_cast<size_t>(dst.in_features) >> 4;
  const size_t w_bytes = static_cast<size_t>(chunk_n) * w_row_bytes;
  const size_t s_bytes = static_cast<size_t>(chunk_n) * s_row_bytes;
  const size_t num_u32 = w_bytes >> 2;
  const int32_t blocks =
      static_cast<int32_t>(std::min<size_t>(4096, (num_u32 + 255) / 256));
  repack_nvfp4_rows_kernel<<<blocks, 256, 0, stream>>>(
      raw_u8, raw_scales,
      static_cast<uint8_t *>(dst.w_data) +
          static_cast<size_t>(row_offset) * w_row_bytes,
      static_cast<uint8_t *>(dst.w_scales) +
          static_cast<size_t>(row_offset) * s_row_bytes,
      num_u32, s_bytes);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status Sm86KernelBackend::repack_nvfp4_gate_up_rows(
    const uint8_t *raw_gate_u8, const uint8_t *raw_gate_scales,
    const uint8_t *raw_up_u8, const uint8_t *raw_up_scales,
    Nvfp4GateUpWeight &dst, int32_t row_offset, int32_t chunk_n,
    cudaStream_t stream) const {
  if (chunk_n <= 0)
    return Status::ok();
  if (!raw_gate_u8 || !raw_gate_scales || !raw_up_u8 || !raw_up_scales ||
      !dst.is_valid() || row_offset < 0 ||
      row_offset + chunk_n > dst.intermediate_size ||
      (dst.hidden_size % 64) != 0) {
    return Status::error(-1, "Invalid args for sm86 repack_nvfp4_gate_up_rows");
  }
  const int32_t w_row_u32 = dst.hidden_size >> 3; // (K / 2) / 4
  const int32_t s_row_u32 = dst.hidden_size >> 6; // (K / 16) / 4
  repack_nvfp4_gate_up_paired_kernel<<<chunk_n, 256, 0, stream>>>(
      raw_gate_u8, raw_gate_scales, raw_up_u8, raw_up_scales,
      static_cast<uint8_t *>(dst.w_data), static_cast<uint8_t *>(dst.w_scales),
      row_offset, chunk_n, w_row_u32, s_row_u32);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status Sm86KernelBackend::launch_nvfp4_linear(const QuantAct &x,
                                              __nv_bfloat16 *out_bf16,
                                              const __nv_bfloat16 *residual_add,
                                              int32_t M,
                                              const Nvfp4LinearWeight &weights,
                                              const Nvfp4LinearWorkspace *ws,
                                              cudaStream_t stream) const {
  (void)ws;
  if (M <= 0)
    return Status::ok();
  if (!x.is_valid() || !out_bf16 || !weights.is_valid() ||
      (weights.out_features % 16) != 0 || (weights.in_features % 64) != 0) {
    return Status::error(
        -1,
        "sm86 nvfp4_linear requires valid buffers, N % 16 == 0, K % 64 == 0");
  }
  switch (M) {
  case 1:
    return dispatch_nvfp4_gemv<1>(x, out_bf16, residual_add, weights, stream);
  case 2:
    return dispatch_nvfp4_gemv<2>(x, out_bf16, residual_add, weights, stream);
  case 3:
    return dispatch_nvfp4_gemv<3>(x, out_bf16, residual_add, weights, stream);
  case 4:
    return dispatch_nvfp4_gemv<4>(x, out_bf16, residual_add, weights, stream);
  case 5:
    return dispatch_nvfp4_gemv<5>(x, out_bf16, residual_add, weights, stream);
  case 6:
    return dispatch_nvfp4_gemv<6>(x, out_bf16, residual_add, weights, stream);
  case 7:
    return dispatch_nvfp4_gemv<7>(x, out_bf16, residual_add, weights, stream);
  case 8:
    return dispatch_nvfp4_gemv<8>(x, out_bf16, residual_add, weights, stream);
  default:
    break;
  }

  dim3 grid((weights.out_features + 63) / 64, (M + 63) / 64);
  if (residual_add != nullptr) {
    nvfp4_gemm_mma_kernel<true><<<grid, 128, 0, stream>>>(
        x.data, x.scales, static_cast<const uint8_t *>(weights.w_data),
        static_cast<const uint8_t *>(weights.w_scales), weights.global_scale,
        residual_add, out_bf16, M, weights.out_features, weights.in_features);
  } else {
    nvfp4_gemm_mma_kernel<false><<<grid, 128, 0, stream>>>(
        x.data, x.scales, static_cast<const uint8_t *>(weights.w_data),
        static_cast<const uint8_t *>(weights.w_scales), weights.global_scale,
        nullptr, out_bf16, M, weights.out_features, weights.in_features);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status Sm86KernelBackend::launch_nvfp4_gate_up_swiglu_quant(
    const QuantAct &x, const QuantAct &out_quant, int32_t M,
    const Nvfp4GateUpWeight &weights, const Nvfp4LinearWorkspace *ws,
    cudaStream_t stream) const {
  if (M <= 0)
    return Status::ok();
  if (!x.is_valid() || !out_quant.is_valid() || !weights.is_valid() || !ws ||
      !ws->inter_bf16 ||
      ws->inter_bf16_elems <
          static_cast<size_t>(M) * weights.intermediate_size ||
      (weights.intermediate_size % 16) != 0 ||
      (weights.hidden_size % 64) != 0) {
    return Status::error(-1,
                         "Invalid args for sm86 nvfp4_gate_up_swiglu_quant");
  }

  Status st = Status::ok();
  switch (M) {
  case 1:
    st = dispatch_nvfp4_gu_gemv<1>(x, ws->inter_bf16, weights, stream);
    break;
  case 2:
    st = dispatch_nvfp4_gu_gemv<2>(x, ws->inter_bf16, weights, stream);
    break;
  case 3:
    st = dispatch_nvfp4_gu_gemv<3>(x, ws->inter_bf16, weights, stream);
    break;
  case 4:
    st = dispatch_nvfp4_gu_gemv<4>(x, ws->inter_bf16, weights, stream);
    break;
  case 5:
    st = dispatch_nvfp4_gu_gemv<5>(x, ws->inter_bf16, weights, stream);
    break;
  case 6:
    st = dispatch_nvfp4_gu_gemv<6>(x, ws->inter_bf16, weights, stream);
    break;
  case 7:
    st = dispatch_nvfp4_gu_gemv<7>(x, ws->inter_bf16, weights, stream);
    break;
  case 8:
    st = dispatch_nvfp4_gu_gemv<8>(x, ws->inter_bf16, weights, stream);
    break;
  default: {
    dim3 grid((weights.intermediate_size + 31) / 32, (M + 63) / 64);
    nvfp4_gate_up_swiglu_mma_kernel<<<grid, 128, 0, stream>>>(
        x.data, x.scales, static_cast<const uint8_t *>(weights.w_data),
        static_cast<const uint8_t *>(weights.w_scales),
        weights.gate_global_scale, weights.up_global_scale, ws->inter_bf16, M,
        weights.intermediate_size, weights.hidden_size);
    EDGENG_CUDA_CHECK(cudaGetLastError());
    break;
  }
  }
  EDGENG_TRY(st);
  return quantize_act(ws->inter_bf16, out_quant, M, weights.intermediate_size,
                      stream);
}

template <int M>
Status
dispatch_nvfp4_blk16_mlp(const Sm86Traits::QuantAct &x, int8_t *inter_q,
                         float *inter_blk_scales, __nv_bfloat16 *out_bf16,
                         const Nvfp4GateUpWeight &gu,
                         const Nvfp4LinearWeight &dn, cudaStream_t stream) {
  const int32_t gu_grid = (gu.intermediate_size + 15) / 16;
  if (gu.hidden_size == 5120) {
    nvfp4_gate_up_swiglu_blk16_small_m_kernel<M, 5120>
        <<<gu_grid, 512, 0, stream>>>(
            x.data, x.scales, static_cast<const uint8_t *>(gu.w_data),
            static_cast<const uint8_t *>(gu.w_scales), gu.gate_global_scale,
            gu.up_global_scale, inter_q, inter_blk_scales, gu.intermediate_size,
            gu.hidden_size);
  } else {
    nvfp4_gate_up_swiglu_blk16_small_m_kernel<M, 0>
        <<<gu_grid, 512, 0, stream>>>(
            x.data, x.scales, static_cast<const uint8_t *>(gu.w_data),
            static_cast<const uint8_t *>(gu.w_scales), gu.gate_global_scale,
            gu.up_global_scale, inter_q, inter_blk_scales, gu.intermediate_size,
            gu.hidden_size);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());

  const int32_t dn_grid = (dn.out_features + 3) / 4;
  if (dn.in_features == 8704) {
    nvfp4_gemv_blk16_small_m_kernel<M, 8704><<<dn_grid, 128, 0, stream>>>(
        inter_q, inter_blk_scales, static_cast<const uint8_t *>(dn.w_data),
        static_cast<const uint8_t *>(dn.w_scales), dn.global_scale, out_bf16,
        dn.out_features, dn.in_features);
  } else {
    nvfp4_gemv_blk16_small_m_kernel<M, 0><<<dn_grid, 128, 0, stream>>>(
        inter_q, inter_blk_scales, static_cast<const uint8_t *>(dn.w_data),
        static_cast<const uint8_t *>(dn.w_scales), dn.global_scale, out_bf16,
        dn.out_features, dn.in_features);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status Sm86KernelBackend::launch_nvfp4_swiglu_mlp(
    const QuantAct &x, const QuantAct &inter_quant_scratch,
    __nv_bfloat16 *out_bf16, int32_t M, const Nvfp4GateUpWeight &gate_up,
    const Nvfp4LinearWeight &down, const Nvfp4LinearWorkspace *ws,
    cudaStream_t stream) const {
  if (M <= 0)
    return Status::ok();
  if (!x.is_valid() || !inter_quant_scratch.is_valid() || !out_bf16 ||
      !gate_up.is_valid() || !down.is_valid() || !ws || !ws->inter_bf16 ||
      ws->inter_bf16_elems <
          static_cast<size_t>(M) * gate_up.intermediate_size ||
      down.in_features != gate_up.intermediate_size ||
      (gate_up.intermediate_size % 64) != 0 ||
      (gate_up.hidden_size % 64) != 0 || (down.out_features % 16) != 0) {
    return Status::error(-1, "Invalid args for sm86 nvfp4_swiglu_mlp");
  }
  // For M = 1..4 (decode & MTP verify): fused per-16-element INT8 quantization
  // inside GateUp+SwiGLU -> full-speed INT8 dp4a Down (0 quantize_act launches,
  // 0 inter_bf16 traffic, higher per-16 dynamic range, bit-exact M=1 vs M=4!).
  // Reuses ws->inter_bf16 as aligned scratch for per-16 FP32 block scales.
  auto *blk_scales = reinterpret_cast<float *>(ws->inter_bf16);
  switch (M) {
  case 1:
    return dispatch_nvfp4_blk16_mlp<1>(x, inter_quant_scratch.data, blk_scales,
                                       out_bf16, gate_up, down, stream);
  case 2:
    return dispatch_nvfp4_blk16_mlp<2>(x, inter_quant_scratch.data, blk_scales,
                                       out_bf16, gate_up, down, stream);
  case 3:
    return dispatch_nvfp4_blk16_mlp<3>(x, inter_quant_scratch.data, blk_scales,
                                       out_bf16, gate_up, down, stream);
  case 4:
    return dispatch_nvfp4_blk16_mlp<4>(x, inter_quant_scratch.data, blk_scales,
                                       out_bf16, gate_up, down, stream);
  default:
    break;
  }
  EDGENG_TRY(launch_nvfp4_gate_up_swiglu_quant(x, inter_quant_scratch, M,
                                               gate_up, ws, stream));
  return launch_nvfp4_linear(inter_quant_scratch, out_bf16, nullptr, M, down,
                             ws, stream);
}

} // namespace edgeng::kernels
