#include "edgeng/kernels/sm86/nvfp4_moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/sm86/nvfp4_math.cuh"

namespace edgeng::kernels::sm86 {

namespace {

constexpr int kBlockThreads = 128; // 4 warps per block
constexpr int kTileM = 16;
constexpr int kTileN = 64;
constexpr int kTileK = 64;
// 68 SMs * 8 resident blocks/SM = 544 blocks (66.7% occupancy at <=64 regs).
constexpr int kPersistentBlocks = 544;

__device__ __forceinline__ uint8_t read_raw_nibble(const uint8_t *raw_u8,
                                                   int32_t row, int32_t col,
                                                   int32_t K,
                                                   bool canonicalize_neg0) {
  const uint8_t byte_val =
      raw_u8[static_cast<size_t>(row) * (K >> 1) + (col >> 1)];
  uint8_t q = (col & 1) ? ((byte_val >> 4) & 0xFu) : (byte_val & 0xFu);
  if (canonicalize_neg0 && q == 0x8u) {
    q = 0x0u;
  }
  return q;
}

__device__ __forceinline__ uint16_t
pack_4_nibbles_for_mma(const uint8_t *raw_u8, int32_t row, int32_t k_base,
                       int32_t tid_g, int32_t K, bool is_int8_layout) {
  uint16_t q0, q1, q2, q3;
  if (is_int8_layout) {
    const int32_t k0 = k_base + (tid_g << 2);
    q0 = read_raw_nibble(raw_u8, row, k0 + 0, K, true);
    q1 = read_raw_nibble(raw_u8, row, k0 + 1, K, true);
    q2 = read_raw_nibble(raw_u8, row, k0 + 2, K, true);
    q3 = read_raw_nibble(raw_u8, row, k0 + 3, K, true);
  } else {
    const int32_t k0 = k_base + (tid_g << 1);
    q0 = read_raw_nibble(raw_u8, row, k0 + 0, K, false);
    q1 = read_raw_nibble(raw_u8, row, k0 + 1, K, false);
    q2 = read_raw_nibble(raw_u8, row, k0 + 8, K, false);
    q3 = read_raw_nibble(raw_u8, row, k0 + 9, K, false);
  }
  return static_cast<uint16_t>(q0 | (q1 << 4) | (q2 << 8) | (q3 << 12));
}

// ============================================================================
// Load-Time Repack Kernels (weights + thread-direct register scales)
// ============================================================================
__global__ void repack_gate_up_kernel(const uint8_t *__restrict__ raw_gate_u8,
                                      const uint8_t *__restrict__ raw_gate_s,
                                      const uint8_t *__restrict__ raw_up_u8,
                                      const uint8_t *__restrict__ raw_up_s,
                                      uint32_t *__restrict__ out_w,
                                      uint8_t *__restrict__ out_s,
                                      int32_t num_local_experts,
                                      int32_t N_inter, int32_t K,
                                      bool is_int8_layout) {
  const int32_t num_n_tiles = N_inter / 32;
  const int32_t num_k_tiles = K / kTileK;
  const size_t total_tiles =
      static_cast<size_t>(num_local_experts) * num_n_tiles * num_k_tiles;
  const size_t tile_idx = blockIdx.x;
  if (tile_idx >= total_tiles)
    return;

  const int32_t k_tile = static_cast<int32_t>(tile_idx % num_k_tiles);
  const size_t tmp = tile_idx / num_k_tiles;
  const int32_t n_tile = static_cast<int32_t>(tmp % num_n_tiles);
  const int32_t expert = static_cast<int32_t>(tmp / num_n_tiles);

  const size_t expert_w_bytes =
      static_cast<size_t>(N_inter) * static_cast<size_t>(K >> 1);
  const size_t expert_s_bytes =
      static_cast<size_t>(N_inter) * static_cast<size_t>(K >> 4);
  const uint8_t *g_u8 = raw_gate_u8 + expert * expert_w_bytes;
  const uint8_t *u_u8 = raw_up_u8 + expert * expert_w_bytes;
  const uint8_t *g_s = raw_gate_s + expert * expert_s_bytes;
  const uint8_t *u_s = raw_up_s + expert * expert_s_bytes;

  const int32_t tid = threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  const int32_t group_id = lane_id >> 2;
  const int32_t tid_g = lane_id & 3;

  const bool is_up = (warp_id >= 2);
  const int32_t half_warp = warp_id & 1;
  const int32_t row0 = n_tile * 32 + half_warp * 16 + group_id;
  const int32_t row1 = row0 + 8;
  const uint8_t *src_u8 = is_up ? u_u8 : g_u8;

  uint4 packed;
  uint32_t *p = reinterpret_cast<uint32_t *>(&packed);
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int32_t k_base = k_tile * kTileK + ks * 16;
    const uint16_t lo =
        pack_4_nibbles_for_mma(src_u8, row0, k_base, tid_g, K, is_int8_layout);
    const uint16_t hi =
        pack_4_nibbles_for_mma(src_u8, row1, k_base, tid_g, K, is_int8_layout);
    p[ks] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  }
  reinterpret_cast<uint4 *>(out_w + tile_idx * 512)[tid] = packed;

  uint8_t *tile_s = out_s + tile_idx * 256;
  if (is_int8_layout) {
    // Repack per-warp scales as [warp(0..3)][ks(0..3)][tid_g(0..3)][4 bytes]
    // so warp-cooperative LDG.U16 -> STS.64 -> LDS.128 has 0 bank conflicts!
    if (tid < 16) {
      const int32_t sw = tid >> 2;
      const int32_t ks = tid & 3;
      const bool s_is_up = (sw >= 2);
      const uint8_t *src_s = s_is_up ? u_s : g_s;
      const int32_t warp_base_r = n_tile * 32 + (sw & 1) * 16;
      const int32_t k_blk = k_tile * 4 + ks;
      uint4 s_vec;
      uint32_t *s_words = reinterpret_cast<uint32_t *>(&s_vec);
#pragma unroll
      for (int stg = 0; stg < 4; ++stg) {
        const int32_t base_r = warp_base_r + (stg << 1);
        const uint8_t s00 =
            src_s[static_cast<size_t>(base_r + 0) * (K >> 4) + k_blk];
        const uint8_t s01 =
            src_s[static_cast<size_t>(base_r + 1) * (K >> 4) + k_blk];
        const uint8_t s10 =
            src_s[static_cast<size_t>(base_r + 8) * (K >> 4) + k_blk];
        const uint8_t s11 =
            src_s[static_cast<size_t>(base_r + 9) * (K >> 4) + k_blk];
        s_words[stg] = static_cast<uint32_t>(s00) |
                       (static_cast<uint32_t>(s01) << 8) |
                       (static_cast<uint32_t>(s10) << 16) |
                       (static_cast<uint32_t>(s11) << 24);
      }
      reinterpret_cast<uint4 *>(tile_s)[tid] = s_vec;
    }
  } else {
    if (tid < 32) {
      const int32_t sw = tid >> 3;
      const int32_t sg = tid & 7;
      const bool s_is_up = (sw >= 2);
      const uint8_t *src_s = s_is_up ? u_s : g_s;
      const int32_t r0 = n_tile * 32 + (sw & 1) * 16 + sg;
      const int32_t r1 = r0 + 8;
      uint2 s_vec;
      uint16_t *s_half = reinterpret_cast<uint16_t *>(&s_vec);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int32_t k_blk = k_tile * 4 + ks;
        const uint8_t s0 = src_s[static_cast<size_t>(r0) * (K >> 4) + k_blk];
        const uint8_t s1 = src_s[static_cast<size_t>(r1) * (K >> 4) + k_blk];
        s_half[ks] =
            static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
      }
      reinterpret_cast<uint2 *>(tile_s)[tid] = s_vec;
    }
  }
}

__global__ void repack_down_kernel(const uint8_t *__restrict__ raw_down_u8,
                                   const uint8_t *__restrict__ raw_down_s,
                                   uint32_t *__restrict__ out_w,
                                   uint8_t *__restrict__ out_s,
                                   int32_t num_local_experts, int32_t H,
                                   int32_t N_inter, bool is_int8_layout) {
  const int32_t num_n_tiles = H / kTileN;
  const int32_t num_k_tiles = N_inter / kTileK;
  const size_t total_tiles =
      static_cast<size_t>(num_local_experts) * num_n_tiles * num_k_tiles;
  const size_t tile_idx = blockIdx.x;
  if (tile_idx >= total_tiles)
    return;

  const int32_t k_tile = static_cast<int32_t>(tile_idx % num_k_tiles);
  const size_t tmp = tile_idx / num_k_tiles;
  const int32_t n_tile = static_cast<int32_t>(tmp % num_n_tiles);
  const int32_t expert = static_cast<int32_t>(tmp / num_n_tiles);

  const size_t expert_w_bytes =
      static_cast<size_t>(H) * static_cast<size_t>(N_inter >> 1);
  const size_t expert_s_bytes =
      static_cast<size_t>(H) * static_cast<size_t>(N_inter >> 4);
  const uint8_t *d_u8 = raw_down_u8 + expert * expert_w_bytes;
  const uint8_t *d_s = raw_down_s + expert * expert_s_bytes;

  const int32_t tid = threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  const int32_t group_id = lane_id >> 2;
  const int32_t tid_g = lane_id & 3;

  const int32_t row0 = n_tile * kTileN + warp_id * 16 + group_id;
  const int32_t row1 = row0 + 8;

  uint4 packed;
  uint32_t *p = reinterpret_cast<uint32_t *>(&packed);
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int32_t k_base = k_tile * kTileK + ks * 16;
    const uint16_t lo = pack_4_nibbles_for_mma(d_u8, row0, k_base, tid_g,
                                               N_inter, is_int8_layout);
    const uint16_t hi = pack_4_nibbles_for_mma(d_u8, row1, k_base, tid_g,
                                               N_inter, is_int8_layout);
    p[ks] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  }
  reinterpret_cast<uint4 *>(out_w + tile_idx * 512)[tid] = packed;

  uint8_t *tile_s = out_s + tile_idx * 256;
  if (is_int8_layout) {
    // Repack per-warp scales as [warp(0..3)][ks(0..3)][tid_g(0..3)][4 bytes]
    if (tid < 16) {
      const int32_t sw = tid >> 2;
      const int32_t ks = tid & 3;
      const int32_t warp_base_r = n_tile * kTileN + sw * 16;
      const int32_t k_blk = k_tile * 4 + ks;
      uint4 s_vec;
      uint32_t *s_words = reinterpret_cast<uint32_t *>(&s_vec);
#pragma unroll
      for (int stg = 0; stg < 4; ++stg) {
        const int32_t base_r = warp_base_r + (stg << 1);
        const uint8_t s00 =
            d_s[static_cast<size_t>(base_r + 0) * (N_inter >> 4) + k_blk];
        const uint8_t s01 =
            d_s[static_cast<size_t>(base_r + 1) * (N_inter >> 4) + k_blk];
        const uint8_t s10 =
            d_s[static_cast<size_t>(base_r + 8) * (N_inter >> 4) + k_blk];
        const uint8_t s11 =
            d_s[static_cast<size_t>(base_r + 9) * (N_inter >> 4) + k_blk];
        s_words[stg] = static_cast<uint32_t>(s00) |
                       (static_cast<uint32_t>(s01) << 8) |
                       (static_cast<uint32_t>(s10) << 16) |
                       (static_cast<uint32_t>(s11) << 24);
      }
      reinterpret_cast<uint4 *>(tile_s)[tid] = s_vec;
    }
  } else {
    if (tid < 32) {
      const int32_t sw = tid >> 3;
      const int32_t sg = tid & 7;
      const int32_t r0 = n_tile * kTileN + sw * 16 + sg;
      const int32_t r1 = r0 + 8;
      uint2 s_vec;
      uint16_t *s_half = reinterpret_cast<uint16_t *>(&s_vec);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int32_t k_blk = k_tile * 4 + ks;
        const uint8_t s0 =
            d_s[static_cast<size_t>(r0) * (N_inter >> 4) + k_blk];
        const uint8_t s1 =
            d_s[static_cast<size_t>(r1) * (N_inter >> 4) + k_blk];
        s_half[ks] =
            static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
      }
      reinterpret_cast<uint2 *>(tile_s)[tid] = s_vec;
    }
  }
}

// ============================================================================
// Schedule Builder (aggressive Split-K up to 8 to saturate 68 SMs * 8 blocks!)
// ============================================================================
__device__ __forceinline__ void
build_schedule_block(const int32_t *__restrict__ expert_offsets,
                     int32_t num_local_experts, int32_t H, int32_t N_inter,
                     int32_t target_sm_waves,
                     MoeScheduleMeta *__restrict__ sched) {
  __shared__ int32_t s_tiles[kMaxLocalExperts];
  __shared__ int32_t s_max_cnt[kMaxLocalExperts];

  const int32_t tid = threadIdx.x;
  int32_t cnt = 0;
  int32_t tiles = 0;
  if (tid < num_local_experts) {
    cnt = expert_offsets[tid + 1] - expert_offsets[tid];
    tiles = (cnt > 0) ? ((cnt + kTileM - 1) / kTileM) : 0;
  }
  s_tiles[tid] = tiles;
  s_max_cnt[tid] = cnt;
  __syncthreads();

  for (int offset = 1; offset < kMaxLocalExperts; offset <<= 1) {
    int32_t val = (tid >= offset) ? s_tiles[tid - offset] : 0;
    int32_t mval = (tid >= offset) ? s_max_cnt[tid - offset] : 0;
    __syncthreads();
    if (tid >= offset) {
      s_tiles[tid] += val;
      s_max_cnt[tid] = max(s_max_cnt[tid], mval);
    }
    __syncthreads();
  }

  if (tid == 0) {
    sched->m_tile_prefix[0] = 0;
  }
  if (tid < num_local_experts) {
    sched->m_tile_prefix[tid + 1] = s_tiles[tid];
  }

  if (tid == 0) {
    const int32_t total_m_tiles =
        (num_local_experts > 0) ? s_tiles[num_local_experts - 1] : 0;
    const int32_t max_m =
        (num_local_experts > 0) ? s_max_cnt[num_local_experts - 1] : 0;

    const int32_t gu_n_tiles = N_inter / 32;
    const int32_t dn_n_tiles = H / kTileN;
    (void)target_sm_waves;

    int32_t gu_split_k = 1;
    const int32_t base_gu = total_m_tiles * gu_n_tiles;
    // Keep enough tasks per SM (>= 20 tasks/SM when possible) to eliminate
    // 1.05-wave quantization tails on 544 resident blocks (68 SMs * 8 blocks).
    if (base_gu > 0 && base_gu < 1360) {
      if (base_gu * 8 <= 2720 && (H % (kTileK * 8) == 0)) {
        gu_split_k = 8;
      } else if (base_gu * 4 <= 2720 && (H % (kTileK * 4) == 0)) {
        gu_split_k = 4;
      } else if (base_gu * 2 <= 2720 && (H % (kTileK * 2) == 0)) {
        gu_split_k = 2;
      }
    }

    int32_t dn_split_k = 1;
    // Down kernel runs 2x finer 32-row tiles (num_n32_tiles = H / 32 = 64).
    // Keep total tasks <= 816 blocks on tiny batches (avoid 1.25x tail wave)
    // and dn_split_k = 1 when base_dn32 >= 816 (E >= 13).
    const int32_t base_dn32 = total_m_tiles * dn_n_tiles * 2;
    if (base_dn32 > 0 && base_dn32 < 816) {
      if (base_dn32 * 4 <= 816 && (N_inter % (kTileK * 4) == 0)) {
        dn_split_k = 4;
      } else if (base_dn32 * 2 <= 816 && (N_inter % (kTileK * 2) == 0)) {
        dn_split_k = 2;
      }
    }

    sched->total_m_tiles = total_m_tiles;
    sched->gu_split_k = gu_split_k;
    sched->dn_split_k = dn_split_k;
    sched->total_gu_tasks = base_gu * gu_split_k;
    sched->total_dn_tasks = (total_m_tiles * dn_n_tiles) * dn_split_k;
    sched->max_m_len = max_m;
    sched->gu_work_counter = 0u;
    sched->dn_work_counter = 0u;
  }
}

__global__ void
build_moe_schedule_kernel(const int32_t *__restrict__ expert_offsets,
                          int32_t num_local_experts, int32_t H, int32_t N_inter,
                          int32_t target_sm_waves,
                          MoeScheduleMeta *__restrict__ sched) {
  build_schedule_block(expert_offsets, num_local_experts, H, N_inter,
                       target_sm_waves, sched);
}

// Fused Schedule + Preparation Kernel: combines (build_moe_schedule +
// quantize_bf16_to_int8 + zero out_f32_acc + conditional zero gate_up_f32_acc)
// into ONE single launch! Eliminates ~3 us kernel-launch gap on small batches.
__global__ void fused_moe_sched_prep_kernel(
    const int32_t *__restrict__ expert_offsets, int32_t num_local_experts,
    int32_t H, int32_t N_inter, MoeScheduleMeta *__restrict__ sched,
    const __nv_bfloat16 *__restrict__ x_bf16, int8_t *__restrict__ x_int8,
    float *__restrict__ x_scales, float *__restrict__ gate_up_f32_acc,
    size_t gu_f32_elems, float *__restrict__ out_f32_acc, size_t out_f32_elems,
    int32_t num_tokens, bool do_quantize) {
  const int32_t bid = blockIdx.x;
  if (bid == 0) {
    build_schedule_block(expert_offsets, num_local_experts, H, N_inter, 8,
                         sched);
    return;
  }

  const int32_t quant_blocks = do_quantize ? num_tokens : 0;
  if (bid <= quant_blocks) {
    const int32_t tok = bid - 1;
    const __nv_bfloat16 *row_in = x_bf16 + static_cast<size_t>(tok) * H;
    int8_t *row_out = x_int8 + static_cast<size_t>(tok) * H;

    float local_max = 0.0f;
    const int32_t vec_n = H >> 3;
    const auto *in_v = reinterpret_cast<const uint4 *>(row_in);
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
      x_scales[tok] = scale;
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
    return;
  }

  // Remaining blocks zero out_f32_acc (and gate_up_f32_acc iff gu_split_k > 1).
  // Compute total_m_tiles locally in ~10 cycles (no cross-CTA sync with
  // block0).
  __shared__ int32_t s_need_gu_zero;
  {
    int32_t t = 0;
    if (threadIdx.x < num_local_experts) {
      const int32_t cnt =
          expert_offsets[threadIdx.x + 1] - expert_offsets[threadIdx.x];
      t = (cnt > 0) ? ((cnt + kTileM - 1) / kTileM) : 0;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      t += __shfl_xor_sync(0xFFFFFFFFu, t, offset);
    }
    __shared__ int32_t s_wsum[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0)
      s_wsum[warp] = t;
    __syncthreads();
    if (warp == 0) {
      int32_t v = (lane < 8) ? s_wsum[lane] : 0;
#pragma unroll
      for (int offset = 4; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
      }
      if (lane == 0) {
        const int32_t base_gu = v * (N_inter / 32);
        s_need_gu_zero = (base_gu > 0 && base_gu < 1360) ? 1 : 0;
      }
    }
    __syncthreads();
  }

  const size_t z_bid = static_cast<size_t>(bid - 1 - quant_blocks);
  const size_t z_grid = static_cast<size_t>(gridDim.x - 1 - quant_blocks);
  const size_t tid = z_bid * blockDim.x + threadIdx.x;
  const size_t stride = z_grid * blockDim.x;
  const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  const size_t out_v = out_f32_elems >> 2;
  auto *out4 = reinterpret_cast<float4 *>(out_f32_acc);
  for (size_t i = tid; i < out_v; i += stride) {
    out4[i] = z4;
  }

  if (s_need_gu_zero) {
    const size_t gu_v = gu_f32_elems >> 2;
    auto *gu4 = reinterpret_cast<float4 *>(gate_up_f32_acc);
    for (size_t i = tid; i < gu_v; i += stride) {
      gu4[i] = z4;
    }
  }
}

__global__ void
quantize_bf16_to_int8_kernel(const __nv_bfloat16 *__restrict__ x,
                             int8_t *__restrict__ out_q,
                             float *__restrict__ out_scales, int32_t dim) {
  const int32_t tok = blockIdx.x;
  const __nv_bfloat16 *row_in = x + static_cast<size_t>(tok) * dim;
  int8_t *row_out = out_q + static_cast<size_t>(tok) * dim;

  float local_max = 0.0f;
  const int32_t vec_n = dim >> 3;
  const auto *in_v = reinterpret_cast<const uint4 *>(row_in);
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
    out_scales[tok] = scale;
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

__device__ __forceinline__ int32_t find_expert_for_mtile(
    const int32_t *s_prefix, int32_t num_experts, int32_t global_mtile) {
  int32_t lo = 0;
  int32_t hi = num_experts;
  while (lo + 1 < hi) {
    const int32_t mid = (lo + hi) >> 1;
    if (s_prefix[mid] <= global_mtile) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// ============================================================================
// High-Occupancy Pipelined Int8 K-loop (v4):
//   - 1 KB SMEM LUT offloads FP8->FP32 from saturated ALU pipe (69.5%) to idle
//     LSU pipe (15.3%), with 8-way warp broadcast (zero bank conflicts!).
//   - 1-stage uint4 weight software prefetch doubles MLP while keeping <=64
//     regs/thread.
// ============================================================================
__device__ __forceinline__ uint4 ld_global_cs_v4(const uint4 *ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

// Single K=16 MMA micro-step with explicit scalar registers (0 stack frame!).
// Uses warp-broadcast float4 scale (1 LDS.128, 0 ALU) and canonicalized FP4
// unpack (-28% unpack ALU).
template <bool HasMHi>
__device__ __forceinline__ void
mma_k16_step_int8_v8(const int8_t *__restrict__ x_p0,
                     const int8_t *__restrict__ x_p1, bool valid0, bool valid1,
                     int32_t step_byte_off, uint32_t w32, const float4 &sw,
                     float acc0[4], float acc1[4]) {
  uint32_t a_reg[2] = {0u, 0u};
  if (valid0) {
    a_reg[0] = __ldg(reinterpret_cast<const uint32_t *>(x_p0 + step_byte_off));
  }
  if constexpr (HasMHi) {
    if (valid1) {
      a_reg[1] =
          __ldg(reinterpret_cast<const uint32_t *>(x_p1 + step_byte_off));
    }
  }

  uint32_t b0, b1;
  unpack_fp4x8_canon_to_int8x8_x2(w32, b0, b1);

  const int32_t zero_c[4] = {0, 0, 0, 0};
  int32_t d0[4], d1[4];
  mma_m16n8k16_s32_s8(d0, a_reg, b0, zero_c);
  mma_m16n8k16_s32_s8(d1, a_reg, b1, zero_c);

  acc0[0] = fmaf(static_cast<float>(d0[0]), sw.x, acc0[0]);
  acc0[1] = fmaf(static_cast<float>(d0[1]), sw.y, acc0[1]);
  acc1[0] = fmaf(static_cast<float>(d1[0]), sw.z, acc1[0]);
  acc1[1] = fmaf(static_cast<float>(d1[1]), sw.w, acc1[1]);
  if constexpr (HasMHi) {
    acc0[2] = fmaf(static_cast<float>(d0[2]), sw.x, acc0[2]);
    acc0[3] = fmaf(static_cast<float>(d0[3]), sw.y, acc0[3]);
    acc1[2] = fmaf(static_cast<float>(d1[2]), sw.z, acc1[2]);
    acc1[3] = fmaf(static_cast<float>(d1[3]), sw.w, acc1[3]);
  }
}

// v9 Zero-Spill Pointer-Increment + Bank-Conflict-Free Warp-Cooperative Scales:
//   - Pre-advances x_p0, x_p1, w_ptr, s_ptr and increments once per K=64 tile.
//   - Warp-cooperative 64B coalesced LDG.U16 -> 2-scale direct
//   fast_pos_fp8_to_f32
//     -> bank-conflict-free STS.64 -> 4x bank-conflict-free LDS.128 (0 SMEM LUT
//     bank conflicts, 0 LUT init overhead, -1 KB SMEM/block!).
//   - Canonicalized FP4->INT8 register unpack + 1-stage w_next/s2_next
//   prefetch.
template <bool HasMHi>
__device__ __forceinline__ void run_int8_kloop_v9(
    const int8_t *__restrict__ x_row0, const int8_t *__restrict__ x_row1,
    const uint32_t *__restrict__ w_base, const uint8_t *__restrict__ s_base,
    float2 *__restrict__ s_warp_f2, int32_t kt_begin, int32_t kt_end,
    int32_t w_tid, int32_t orig_warp, int32_t lane_id, int32_t tid_g,
    float acc0[4], float acc1[4]) {
  const bool valid0 = (x_row0 != nullptr);
  const bool valid1 = HasMHi && (x_row1 != nullptr);
  const int32_t k_init = kt_begin * kTileK + (tid_g << 2);
  const int8_t *x_p0 = valid0 ? (x_row0 + k_init) : nullptr;
  const int8_t *x_p1 = valid1 ? (x_row1 + k_init) : nullptr;

  const uint4 *w_ptr =
      reinterpret_cast<const uint4 *>(w_base + kt_begin * 512) + w_tid;
  const uint16_t *s_ptr = reinterpret_cast<const uint16_t *>(
                              s_base + kt_begin * 256 + orig_warp * 64) +
                          lane_id;
  const float4 *s_warp_f4 = reinterpret_cast<const float4 *>(s_warp_f2);

  uint4 w_curr = ld_global_cs_v4(w_ptr);
  uint16_t s2_curr = __ldg(s_ptr);

  for (int32_t kt = kt_begin; kt < kt_end; ++kt) {
    // Warp-cooperative FP8->FP32 decode (2 scales/lane, 0 bank conflicts!).
    s_warp_f2[lane_id] = make_float2(fast_pos_fp8_to_f32(s2_curr & 0xFFu),
                                     fast_pos_fp8_to_f32(s2_curr >> 8));
    __syncwarp();

    uint4 w_next;
    uint16_t s2_next = 0;
    if (kt + 1 < kt_end) {
      w_ptr += 128; // 512 uint32 = 128 uint4
      s_ptr += 128; // 256 bytes = 128 uint16
      w_next = ld_global_cs_v4(w_ptr);
      s2_next = __ldg(s_ptr);
    }

    const float4 sw0 = s_warp_f4[0 + tid_g];
    const float4 sw1 = s_warp_f4[4 + tid_g];
    const float4 sw2 = s_warp_f4[8 + tid_g];
    const float4 sw3 = s_warp_f4[12 + tid_g];

    mma_k16_step_int8_v8<HasMHi>(x_p0, x_p1, valid0, valid1, 0, w_curr.x, sw0,
                                 acc0, acc1);
    mma_k16_step_int8_v8<HasMHi>(x_p0, x_p1, valid0, valid1, 16, w_curr.y, sw1,
                                 acc0, acc1);
    mma_k16_step_int8_v8<HasMHi>(x_p0, x_p1, valid0, valid1, 32, w_curr.z, sw2,
                                 acc0, acc1);
    mma_k16_step_int8_v8<HasMHi>(x_p0, x_p1, valid0, valid1, 48, w_curr.w, sw3,
                                 acc0, acc1);

    if (valid0)
      x_p0 += kTileK;
    if constexpr (HasMHi) {
      if (valid1)
        x_p1 += kTileK;
    }
    w_curr = w_next;
    s2_curr = s2_next;
  }
}

// ============================================================================
// Persistent NVFP4 -> Bit-Exact INT8 TC Gate+Up (v3: 8 blocks/SM, <=64 regs!)
// ============================================================================
template <bool AllowMHi>
__global__ void __launch_bounds__(kBlockThreads, 8)
    persistent_gate_up_int8_kernel(const int8_t *__restrict__ x_int8,
                                   const float *__restrict__ x_scales,
                                   const int32_t *__restrict__ expert_offsets,
                                   const int32_t *__restrict__ permuted_tok_ids,
                                   const uint32_t *__restrict__ w_gate_up,
                                   const uint8_t *__restrict__ s_gate_up,
                                   const float *__restrict__ gscale_gate_up,
                                   MoeScheduleMeta *__restrict__ sched,
                                   float *__restrict__ gate_up_f32_acc,
                                   __nv_bfloat16 *__restrict__ inter_bf16,
                                   int32_t num_local_experts, int32_t H,
                                   int32_t N_inter) {
  const int32_t total_tasks = sched->total_gu_tasks;
  if (static_cast<int32_t>(blockIdx.x) >= total_tasks)
    return;

  const int32_t tid = threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  const int32_t group_id = lane_id >> 2;
  const int32_t tid_g = lane_id & 3;

  const int32_t num_n_tiles = N_inter / 32;
  const int32_t num_k_tiles = H / kTileK;
  const int32_t split_k = sched->gu_split_k;
  const int32_t k_tiles_per_split = num_k_tiles / split_k;
  const int32_t tasks_per_mtile = num_n_tiles * split_k;

  __shared__ int32_t s_prefix[kMaxLocalExperts + 1];
  __shared__ alignas(16) float2 s_warp_scales[4][32];
  for (int32_t i = tid; i <= num_local_experts; i += kBlockThreads) {
    s_prefix[i] = sched->m_tile_prefix[i];
  }
  __syncthreads();

  __shared__ int32_t s_task_idx;
  __shared__ int32_t s_tok_ids[kTileM];
  __shared__ float s_tok_scales[kTileM];
  __shared__ float s_epilogue[AllowMHi ? kTileM : 8][kTileN + 1];

  while (true) {
    if (tid == 0) {
      s_task_idx = static_cast<int32_t>(atomicAdd(&sched->gu_work_counter, 1u));
    }
    __syncthreads();
    const int32_t task_idx = s_task_idx;
    if (task_idx >= total_tasks)
      break;

    const int32_t global_mtile = task_idx / tasks_per_mtile;
    const int32_t rem = task_idx - global_mtile * tasks_per_mtile;
    const int32_t n_tile = rem / split_k;
    const int32_t sk = rem - n_tile * split_k;

    const int32_t expert =
        find_expert_for_mtile(s_prefix, num_local_experts, global_mtile);
    const int32_t local_mtile = global_mtile - s_prefix[expert];
    const int32_t e_start = expert_offsets[expert];
    const int32_t e_cnt = expert_offsets[expert + 1] - e_start;
    const int32_t m_start = e_start + local_mtile * kTileM;
    const int32_t m_len = min(kTileM, e_cnt - local_mtile * kTileM);

    if (tid < m_len) {
      const int32_t orig_tok = permuted_tok_ids[m_start + tid];
      s_tok_ids[tid] = orig_tok;
      s_tok_scales[tid] = x_scales[orig_tok];
    }
    __syncthreads();

    const int8_t *x_row0 =
        (group_id < m_len)
            ? (x_int8 + static_cast<size_t>(s_tok_ids[group_id]) * H)
            : nullptr;
    const int8_t *x_row1 =
        (AllowMHi && group_id + 8 < m_len)
            ? (x_int8 + static_cast<size_t>(s_tok_ids[group_id + 8]) * H)
            : nullptr;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const size_t base_tile_idx =
        (static_cast<size_t>(expert) * num_n_tiles + n_tile) * num_k_tiles;
    const uint32_t *w_base = w_gate_up + base_tile_idx * 512;
    const uint8_t *s_base = s_gate_up + base_tile_idx * 256;
    const int32_t kt_begin = sk * k_tiles_per_split;
    const int32_t kt_end = kt_begin + k_tiles_per_split;

    run_int8_kloop_v9<AllowMHi>(x_row0, x_row1, w_base, s_base,
                                s_warp_scales[warp_id], kt_begin, kt_end, tid,
                                warp_id, lane_id, tid_g, acc0, acc1);

    const bool is_up = (warp_id >= 2);
    const float gscale = 0.5f * gscale_gate_up[expert * 2 + (is_up ? 1 : 0)];
    const float sc0 =
        (group_id < m_len) ? (s_tok_scales[group_id] * gscale) : 0.0f;

    if (split_k == 1) {
      const int32_t n_local0 = warp_id * 16 + (tid_g << 1);
      const int32_t n_local1 = n_local0 + 8;
      if (group_id < m_len) {
        s_epilogue[group_id][n_local0 + 0] = acc0[0] * sc0;
        s_epilogue[group_id][n_local0 + 1] = acc0[1] * sc0;
        s_epilogue[group_id][n_local1 + 0] = acc1[0] * sc0;
        s_epilogue[group_id][n_local1 + 1] = acc1[1] * sc0;
      }
      if constexpr (AllowMHi) {
        if (group_id + 8 < m_len) {
          const float sc1 = s_tok_scales[group_id + 8] * gscale;
          s_epilogue[group_id + 8][n_local0 + 0] = acc0[2] * sc1;
          s_epilogue[group_id + 8][n_local0 + 1] = acc0[3] * sc1;
          s_epilogue[group_id + 8][n_local1 + 0] = acc1[2] * sc1;
          s_epilogue[group_id + 8][n_local1 + 1] = acc1[3] * sc1;
        }
      }
      __syncthreads();

      const int32_t total_out = m_len * 32;
      for (int32_t idx = tid; idx < total_out; idx += kBlockThreads) {
        const int32_t m_i = idx >> 5;
        const int32_t n_i = idx & 31;
        const float g = s_epilogue[m_i][n_i];
        const float u = s_epilogue[m_i][n_i + 32];
        const float silu_g = g / (1.0f + __expf(-g));
        inter_bf16[static_cast<size_t>(m_start + m_i) * N_inter + n_tile * 32 +
                   n_i] = __float2bfloat16(silu_g * u);
      }
      __syncthreads();
    } else {
      const int32_t half_offset = is_up ? N_inter : 0;
      const int32_t col_base =
          half_offset + n_tile * 32 + (warp_id & 1) * 16 + (tid_g << 1);
      if (group_id < m_len) {
        float *dst = gate_up_f32_acc +
                     static_cast<size_t>(m_start + group_id) * (2 * N_inter);
        atomicAdd(&dst[col_base + 0], acc0[0] * sc0);
        atomicAdd(&dst[col_base + 1], acc0[1] * sc0);
        atomicAdd(&dst[col_base + 8], acc1[0] * sc0);
        atomicAdd(&dst[col_base + 9], acc1[1] * sc0);
      }
      if constexpr (AllowMHi) {
        if (group_id + 8 < m_len) {
          const float sc1 = s_tok_scales[group_id + 8] * gscale;
          float *dst =
              gate_up_f32_acc +
              static_cast<size_t>(m_start + group_id + 8) * (2 * N_inter);
          atomicAdd(&dst[col_base + 0], acc0[2] * sc1);
          atomicAdd(&dst[col_base + 1], acc0[3] * sc1);
          atomicAdd(&dst[col_base + 8], acc1[2] * sc1);
          atomicAdd(&dst[col_base + 9], acc1[3] * sc1);
        }
      }
    }
  }
}

// Register-vectorized SwiGLU + Per-Token INT8 quant bridge (0 dynamic SMEM!).
// Uses 128 threads/block (4 elements/thread for N_inter=512), float4/uint2
// vectorized loads and uint32_t vectorized stores.
__global__ void
moe_swiglu_bridge_int8_kernel(const MoeScheduleMeta *__restrict__ sched,
                              const float *__restrict__ gate_up_f32,
                              const __nv_bfloat16 *__restrict__ inter_bf16,
                              int8_t *__restrict__ inter_int8,
                              float *__restrict__ inter_scales,
                              int32_t N_inter) {
  if (sched->total_gu_tasks <= 0)
    return;
  const bool from_f32_splitk = (sched->gu_split_k > 1);
  const int32_t assign = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t vec_n = N_inter >> 2;
  uint32_t *out_q4 = reinterpret_cast<uint32_t *>(
      inter_int8 + static_cast<size_t>(assign) * N_inter);

  // Fast register-resident path for standard Qwen4 N_inter <= 512 (vec_n <=
  // 128).
  float4 v_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float local_max = 0.0f;
  if (tid < vec_n) {
    if (from_f32_splitk) {
      const float *gate_row =
          gate_up_f32 + static_cast<size_t>(assign) * (2 * N_inter);
      const float *up_row = gate_row + N_inter;
      const float4 g4 = reinterpret_cast<const float4 *>(gate_row)[tid];
      const float4 u4 = reinterpret_cast<const float4 *>(up_row)[tid];
      v_reg.x = (g4.x / (1.0f + __expf(-g4.x))) * u4.x;
      v_reg.y = (g4.y / (1.0f + __expf(-g4.y))) * u4.y;
      v_reg.z = (g4.z / (1.0f + __expf(-g4.z))) * u4.z;
      v_reg.w = (g4.w / (1.0f + __expf(-g4.w))) * u4.w;
    } else {
      const uint2 b4 = reinterpret_cast<const uint2 *>(
          inter_bf16 + static_cast<size_t>(assign) * N_inter)[tid];
      const auto *b = reinterpret_cast<const __nv_bfloat16 *>(&b4);
      v_reg.x = __bfloat162float(b[0]);
      v_reg.y = __bfloat162float(b[1]);
      v_reg.z = __bfloat162float(b[2]);
      v_reg.w = __bfloat162float(b[3]);
    }
    local_max = fmaxf(fmaxf(fabsf(v_reg.x), fabsf(v_reg.y)),
                      fmaxf(fabsf(v_reg.z), fabsf(v_reg.w)));
  }

  __shared__ float smem_max[4];
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max =
        fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, offset));
  }
  if (lane == 0)
    smem_max[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 4) ? smem_max[lane] : 0.0f;
#pragma unroll
    for (int offset = 2; offset > 0; offset >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    if (lane == 0)
      smem_max[0] = v;
  }
  __syncthreads();

  const float max_val = smem_max[0];
  const float scale = (max_val > 1e-8f) ? (max_val / 127.0f) : 1.0f;
  const float inv_scale = (max_val > 1e-8f) ? (127.0f / max_val) : 0.0f;
  if (tid == 0) {
    inter_scales[assign] = scale;
  }

  if (tid < vec_n) {
    int8_t q[4];
    q[0] = static_cast<int8_t>(
        max(-127, min(127, __float2int_rn(v_reg.x * inv_scale))));
    q[1] = static_cast<int8_t>(
        max(-127, min(127, __float2int_rn(v_reg.y * inv_scale))));
    q[2] = static_cast<int8_t>(
        max(-127, min(127, __float2int_rn(v_reg.z * inv_scale))));
    q[3] = static_cast<int8_t>(
        max(-127, min(127, __float2int_rn(v_reg.w * inv_scale))));
    out_q4[tid] = *reinterpret_cast<const uint32_t *>(q);
  }
}

// ============================================================================
// Persistent NVFP4 -> Bit-Exact INT8 TC Down (v4: 64-thread 2-warp TileN=32!)
// Doubles task granularity (eliminating wave quantization) while reusing exact
// same repacked w_down/s_down layout and offloading FP8->FP32 to SMEM LUT.
// ============================================================================
constexpr int kDownBlockThreads = 64;      // 2 warps = 32 output rows per task
constexpr int kDownPersistentBlocks = 816; // 68 SMs * 12 blocks/SM (0 spill)

template <bool AllowMHi>
__global__ void __launch_bounds__(kDownBlockThreads, 12)
    persistent_down_int8_kernel(const int8_t *__restrict__ inter_int8,
                                const float *__restrict__ inter_scales,
                                const int32_t *__restrict__ expert_offsets,
                                const int32_t *__restrict__ permuted_tok_ids,
                                const float *__restrict__ permuted_weights,
                                const uint32_t *__restrict__ w_down,
                                const uint8_t *__restrict__ s_down,
                                const float *__restrict__ gscale_down,
                                MoeScheduleMeta *__restrict__ sched,
                                float *__restrict__ out_f32_acc,
                                int32_t num_local_experts, int32_t H,
                                int32_t N_inter) {
  const int32_t total_tasks = sched->total_dn_tasks * 2;
  if (static_cast<int32_t>(blockIdx.x) >= total_tasks)
    return;

  const int32_t tid = threadIdx.x;
  const int32_t local_warp = tid >> 5;
  const int32_t lane_id = tid & 31;
  const int32_t group_id = lane_id >> 2;
  const int32_t tid_g = lane_id & 3;

  const int32_t num_n64_tiles = H / kTileN;
  const int32_t num_n32_tiles = num_n64_tiles * 2;
  const int32_t num_k_tiles = N_inter / kTileK;
  const int32_t split_k = sched->dn_split_k;
  const int32_t k_tiles_per_split = num_k_tiles / split_k;
  const int32_t tasks_per_mtile = num_n32_tiles * split_k;

  __shared__ int32_t s_prefix[kMaxLocalExperts + 1];
  __shared__ alignas(16) float2 s_warp_scales[2][32];
  for (int32_t i = tid; i <= num_local_experts; i += kDownBlockThreads) {
    s_prefix[i] = sched->m_tile_prefix[i];
  }
  __syncthreads();

  __shared__ int32_t s_task_idx;
  __shared__ int32_t s_tok_ids[kTileM];
  __shared__ float s_comb_scale[kTileM];

  while (true) {
    if (tid == 0) {
      s_task_idx = static_cast<int32_t>(atomicAdd(&sched->dn_work_counter, 1u));
    }
    __syncthreads();
    const int32_t task_idx = s_task_idx;
    if (task_idx >= total_tasks)
      break;

    const int32_t global_mtile = task_idx / tasks_per_mtile;
    const int32_t rem = task_idx - global_mtile * tasks_per_mtile;
    const int32_t n32_tile = rem / split_k;
    const int32_t sk = rem - n32_tile * split_k;

    const int32_t n64_tile = n32_tile >> 1;
    const int32_t half_sel = n32_tile & 1;
    const int32_t orig_warp = (half_sel << 1) | local_warp;
    const int32_t w_tid = (orig_warp << 5) | lane_id;

    const int32_t expert =
        find_expert_for_mtile(s_prefix, num_local_experts, global_mtile);
    const int32_t local_mtile = global_mtile - s_prefix[expert];
    const int32_t e_start = expert_offsets[expert];
    const int32_t e_cnt = expert_offsets[expert + 1] - e_start;
    const int32_t m_start = e_start + local_mtile * kTileM;
    const int32_t m_len = min(kTileM, e_cnt - local_mtile * kTileM);

    const float gscale = 0.5f * gscale_down[expert];
    if (tid < m_len) {
      const int32_t assign = m_start + tid;
      s_tok_ids[tid] = permuted_tok_ids[assign];
      s_comb_scale[tid] =
          inter_scales[assign] * permuted_weights[assign] * gscale;
    }
    __syncthreads();

    const int8_t *x_row0 =
        (group_id < m_len)
            ? (inter_int8 + static_cast<size_t>(m_start + group_id) * N_inter)
            : nullptr;
    const int8_t *x_row1 =
        (AllowMHi && group_id + 8 < m_len)
            ? (inter_int8 +
               static_cast<size_t>(m_start + group_id + 8) * N_inter)
            : nullptr;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const size_t base_tile_idx =
        (static_cast<size_t>(expert) * num_n64_tiles + n64_tile) * num_k_tiles;
    const uint32_t *w_base = w_down + base_tile_idx * 512;
    const uint8_t *s_base = s_down + base_tile_idx * 256;
    const int32_t kt_begin = sk * k_tiles_per_split;
    const int32_t kt_end = kt_begin + k_tiles_per_split;

    run_int8_kloop_v9<AllowMHi>(x_row0, x_row1, w_base, s_base,
                                s_warp_scales[local_warp], kt_begin, kt_end,
                                w_tid, orig_warp, lane_id, tid_g, acc0, acc1);

    const int32_t col_base = n64_tile * kTileN + orig_warp * 16 + (tid_g << 1);
    if (group_id < m_len) {
      const float sc0 = s_comb_scale[group_id];
      float *dst = out_f32_acc + static_cast<size_t>(s_tok_ids[group_id]) * H;
      atomicAdd(&dst[col_base + 0], acc0[0] * sc0);
      atomicAdd(&dst[col_base + 1], acc0[1] * sc0);
      atomicAdd(&dst[col_base + 8], acc1[0] * sc0);
      atomicAdd(&dst[col_base + 9], acc1[1] * sc0);
    }
    if constexpr (AllowMHi) {
      if (group_id + 8 < m_len) {
        const float sc1 = s_comb_scale[group_id + 8];
        float *dst =
            out_f32_acc + static_cast<size_t>(s_tok_ids[group_id + 8]) * H;
        atomicAdd(&dst[col_base + 0], acc0[2] * sc1);
        atomicAdd(&dst[col_base + 1], acc0[3] * sc1);
        atomicAdd(&dst[col_base + 8], acc1[2] * sc1);
        atomicAdd(&dst[col_base + 9], acc1[3] * sc1);
      }
    }
  }
}

// ============================================================================
// W4A16 (BF16 Tensor Core) Baseline Kernels (v3 high-occupancy)
// ============================================================================
template <bool HasMHi>
__device__ __forceinline__ void
run_w4a16_kloop_lowreg(const __nv_bfloat16 *__restrict__ x_row0,
                       const __nv_bfloat16 *__restrict__ x_row1,
                       const uint32_t *__restrict__ w_base,
                       const uint8_t *__restrict__ s_base, int32_t kt_begin,
                       int32_t kt_end, int32_t tid, int32_t scale_tid,
                       int32_t tid_g, float acc0[4], float acc1[4]) {
  for (int32_t kt = kt_begin; kt < kt_end; ++kt) {
    const uint4 w_curr = ld_global_cs_v4(
        reinterpret_cast<const uint4 *>(w_base + kt * 512) + tid);
    const uint2 s_curr =
        __ldg(reinterpret_cast<const uint2 *>(s_base + kt * 256) + scale_tid);

    const uint32_t *w_words = reinterpret_cast<const uint32_t *>(&w_curr);
    const uint16_t *s_half = reinterpret_cast<const uint16_t *>(&s_curr);
    const int32_t k_base = kt * kTileK + (tid_g << 1);

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int32_t k_off = k_base + (ks << 4);
      uint32_t a_reg[4] = {0u, 0u, 0u, 0u};
      if (x_row0 != nullptr) {
        a_reg[0] = __ldg(reinterpret_cast<const uint32_t *>(x_row0 + k_off));
        a_reg[2] =
            __ldg(reinterpret_cast<const uint32_t *>(x_row0 + k_off + 8));
      }
      if constexpr (HasMHi) {
        if (x_row1 != nullptr) {
          a_reg[1] = __ldg(reinterpret_cast<const uint32_t *>(x_row1 + k_off));
          a_reg[3] =
              __ldg(reinterpret_cast<const uint32_t *>(x_row1 + k_off + 8));
        }
      }

      const uint16_t sh = s_half[ks];
      const float hs0 = 0.5f * fast_pos_fp8_to_f32(sh & 0xFFu);
      const float hs1 = 0.5f * fast_pos_fp8_to_f32(sh >> 8);

      const uint32_t w32 = w_words[ks];
      const uint32_t q0 = w32 & 0xFFFFu;
      const uint32_t q1 = w32 >> 16;

      uint32_t b0[2] = {unpack_fp4x2_to_bf16x2(q0, hs0),
                        unpack_fp4x2_to_bf16x2(q0 >> 8, hs0)};
      uint32_t b1[2] = {unpack_fp4x2_to_bf16x2(q1, hs1),
                        unpack_fp4x2_to_bf16x2(q1 >> 8, hs1)};

      mma_m16n8k16_f32_bf16(acc0, a_reg, b0, acc0);
      mma_m16n8k16_f32_bf16(acc1, a_reg, b1, acc1);
    }
  }
}

template <bool AllowMHi>
__global__ void __launch_bounds__(kBlockThreads, 6)
    persistent_gate_up_w4a16_kernel(
        const __nv_bfloat16 *__restrict__ x_bf16,
        const int32_t *__restrict__ expert_offsets,
        const int32_t *__restrict__ permuted_tok_ids,
        const uint32_t *__restrict__ w_gate_up,
        const uint8_t *__restrict__ s_gate_up,
        const float *__restrict__ gscale_gate_up,
        MoeScheduleMeta *__restrict__ sched,
        float *__restrict__ gate_up_f32_acc,
        __nv_bfloat16 *__restrict__ inter_bf16, int32_t num_local_experts,
        int32_t H, int32_t N_inter) {
  const int32_t total_tasks = sched->total_gu_tasks;
  if (total_tasks <= 0)
    return;

  const int32_t tid = threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  const int32_t group_id = lane_id >> 2;
  const int32_t tid_g = lane_id & 3;
  const int32_t scale_tid = (warp_id << 3) | group_id;

  const int32_t num_n_tiles = N_inter / 32;
  const int32_t num_k_tiles = H / kTileK;
  const int32_t split_k = sched->gu_split_k;
  const int32_t k_tiles_per_split = num_k_tiles / split_k;
  const int32_t tasks_per_mtile = num_n_tiles * split_k;

  __shared__ int32_t s_prefix[kMaxLocalExperts + 1];
  for (int32_t i = tid; i <= num_local_experts; i += kBlockThreads) {
    s_prefix[i] = sched->m_tile_prefix[i];
  }
  __syncthreads();

  __shared__ int32_t s_task_idx;
  __shared__ int32_t s_tok_ids[kTileM];
  __shared__ float s_epilogue[AllowMHi ? kTileM : 8][kTileN];

  while (true) {
    if (tid == 0) {
      s_task_idx = static_cast<int32_t>(atomicAdd(&sched->gu_work_counter, 1u));
    }
    __syncthreads();
    const int32_t task_idx = s_task_idx;
    if (task_idx >= total_tasks)
      break;

    const int32_t global_mtile = task_idx / tasks_per_mtile;
    const int32_t rem = task_idx - global_mtile * tasks_per_mtile;
    const int32_t n_tile = rem / split_k;
    const int32_t sk = rem - n_tile * split_k;

    const int32_t expert =
        find_expert_for_mtile(s_prefix, num_local_experts, global_mtile);
    const int32_t local_mtile = global_mtile - s_prefix[expert];
    const int32_t e_start = expert_offsets[expert];
    const int32_t e_cnt = expert_offsets[expert + 1] - e_start;
    const int32_t m_start = e_start + local_mtile * kTileM;
    const int32_t m_len = min(kTileM, e_cnt - local_mtile * kTileM);

    if (tid < m_len) {
      s_tok_ids[tid] = permuted_tok_ids[m_start + tid];
    }
    __syncthreads();

    const __nv_bfloat16 *x_row0 =
        (group_id < m_len)
            ? (x_bf16 + static_cast<size_t>(s_tok_ids[group_id]) * H)
            : nullptr;
    const __nv_bfloat16 *x_row1 =
        (AllowMHi && group_id + 8 < m_len)
            ? (x_bf16 + static_cast<size_t>(s_tok_ids[group_id + 8]) * H)
            : nullptr;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const size_t base_tile_idx =
        (static_cast<size_t>(expert) * num_n_tiles + n_tile) * num_k_tiles;
    const uint32_t *w_base = w_gate_up + base_tile_idx * 512;
    const uint8_t *s_base = s_gate_up + base_tile_idx * 256;
    const int32_t kt_begin = sk * k_tiles_per_split;
    const int32_t kt_end = kt_begin + k_tiles_per_split;

    run_w4a16_kloop_lowreg<AllowMHi>(x_row0, x_row1, w_base, s_base, kt_begin,
                                     kt_end, tid, scale_tid, tid_g, acc0, acc1);

    const bool is_up = (warp_id >= 2);
    const float gscale = gscale_gate_up[expert * 2 + (is_up ? 1 : 0)];
    if (split_k == 1) {
      const int32_t n_local0 = warp_id * 16 + (tid_g << 1);
      const int32_t n_local1 = n_local0 + 8;
      if (group_id < m_len) {
        s_epilogue[group_id][n_local0 + 0] = acc0[0] * gscale;
        s_epilogue[group_id][n_local0 + 1] = acc0[1] * gscale;
        s_epilogue[group_id][n_local1 + 0] = acc1[0] * gscale;
        s_epilogue[group_id][n_local1 + 1] = acc1[1] * gscale;
      }
      if constexpr (AllowMHi) {
        if (group_id + 8 < m_len) {
          s_epilogue[group_id + 8][n_local0 + 0] = acc0[2] * gscale;
          s_epilogue[group_id + 8][n_local0 + 1] = acc0[3] * gscale;
          s_epilogue[group_id + 8][n_local1 + 0] = acc1[2] * gscale;
          s_epilogue[group_id + 8][n_local1 + 1] = acc1[3] * gscale;
        }
      }
      __syncthreads();

      const int32_t total_out = m_len * 32;
      for (int32_t idx = tid; idx < total_out; idx += kBlockThreads) {
        const int32_t m_i = idx >> 5;
        const int32_t n_i = idx & 31;
        const float g = s_epilogue[m_i][n_i];
        const float u = s_epilogue[m_i][n_i + 32];
        const float silu_g = g / (1.0f + __expf(-g));
        inter_bf16[static_cast<size_t>(m_start + m_i) * N_inter + n_tile * 32 +
                   n_i] = __float2bfloat16(silu_g * u);
      }
      __syncthreads();
    } else {
      const int32_t half_offset = is_up ? N_inter : 0;
      const int32_t col_base =
          half_offset + n_tile * 32 + (warp_id & 1) * 16 + (tid_g << 1);
      if (group_id < m_len) {
        float *dst = gate_up_f32_acc +
                     static_cast<size_t>(m_start + group_id) * (2 * N_inter);
        atomicAdd(&dst[col_base + 0], acc0[0] * gscale);
        atomicAdd(&dst[col_base + 1], acc0[1] * gscale);
        atomicAdd(&dst[col_base + 8], acc1[0] * gscale);
        atomicAdd(&dst[col_base + 9], acc1[1] * gscale);
      }
      if constexpr (AllowMHi) {
        if (group_id + 8 < m_len) {
          float *dst =
              gate_up_f32_acc +
              static_cast<size_t>(m_start + group_id + 8) * (2 * N_inter);
          atomicAdd(&dst[col_base + 0], acc0[2] * gscale);
          atomicAdd(&dst[col_base + 1], acc0[3] * gscale);
          atomicAdd(&dst[col_base + 8], acc1[2] * gscale);
          atomicAdd(&dst[col_base + 9], acc1[3] * gscale);
        }
      }
    }
  }
}

__global__ void
moe_swiglu_bridge_w4a16_kernel(const MoeScheduleMeta *__restrict__ sched,
                               const float *__restrict__ gate_up_f32,
                               __nv_bfloat16 *__restrict__ inter_bf16,
                               int32_t N_inter) {
  if (sched->total_gu_tasks <= 0 || sched->gu_split_k <= 1)
    return;
  const int32_t assign = blockIdx.x;
  const float *g_row =
      gate_up_f32 + static_cast<size_t>(assign) * (2 * N_inter);
  const float *u_row = g_row + N_inter;
  __nv_bfloat16 *out = inter_bf16 + static_cast<size_t>(assign) * N_inter;
  for (int32_t i = threadIdx.x; i < N_inter; i += blockDim.x) {
    const float g = g_row[i];
    out[i] = __float2bfloat16((g / (1.0f + __expf(-g))) * u_row[i]);
  }
}

template <bool AllowMHi>
__global__ void __launch_bounds__(kBlockThreads, 6)
    persistent_down_w4a16_kernel(const __nv_bfloat16 *__restrict__ inter_bf16,
                                 const int32_t *__restrict__ expert_offsets,
                                 const int32_t *__restrict__ permuted_tok_ids,
                                 const float *__restrict__ permuted_weights,
                                 const uint32_t *__restrict__ w_down,
                                 const uint8_t *__restrict__ s_down,
                                 const float *__restrict__ gscale_down,
                                 MoeScheduleMeta *__restrict__ sched,
                                 float *__restrict__ out_f32_acc,
                                 int32_t num_local_experts, int32_t H,
                                 int32_t N_inter) {
  const int32_t total_tasks = sched->total_dn_tasks;
  if (total_tasks <= 0)
    return;

  const int32_t tid = threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  const int32_t group_id = lane_id >> 2;
  const int32_t tid_g = lane_id & 3;
  const int32_t scale_tid = (warp_id << 3) | group_id;

  const int32_t num_n_tiles = H / kTileN;
  const int32_t num_k_tiles = N_inter / kTileK;
  const int32_t split_k = sched->dn_split_k;
  const int32_t k_tiles_per_split = num_k_tiles / split_k;
  const int32_t tasks_per_mtile = num_n_tiles * split_k;

  __shared__ int32_t s_prefix[kMaxLocalExperts + 1];
  for (int32_t i = tid; i <= num_local_experts; i += kBlockThreads) {
    s_prefix[i] = sched->m_tile_prefix[i];
  }
  __syncthreads();

  __shared__ int32_t s_task_idx;
  __shared__ int32_t s_tok_ids[kTileM];
  __shared__ float s_rw[kTileM];

  while (true) {
    if (tid == 0) {
      s_task_idx = static_cast<int32_t>(atomicAdd(&sched->dn_work_counter, 1u));
    }
    __syncthreads();
    const int32_t task_idx = s_task_idx;
    if (task_idx >= total_tasks)
      break;

    const int32_t global_mtile = task_idx / tasks_per_mtile;
    const int32_t rem = task_idx - global_mtile * tasks_per_mtile;
    const int32_t n_tile = rem / split_k;
    const int32_t sk = rem - n_tile * split_k;

    const int32_t expert =
        find_expert_for_mtile(s_prefix, num_local_experts, global_mtile);
    const int32_t local_mtile = global_mtile - s_prefix[expert];
    const int32_t e_start = expert_offsets[expert];
    const int32_t e_cnt = expert_offsets[expert + 1] - e_start;
    const int32_t m_start = e_start + local_mtile * kTileM;
    const int32_t m_len = min(kTileM, e_cnt - local_mtile * kTileM);

    const float gscale = gscale_down[expert];
    if (tid < m_len) {
      const int32_t assign = m_start + tid;
      s_tok_ids[tid] = permuted_tok_ids[assign];
      s_rw[tid] = permuted_weights[assign] * gscale;
    }
    __syncthreads();

    const __nv_bfloat16 *x_row0 =
        (group_id < m_len)
            ? (inter_bf16 + static_cast<size_t>(m_start + group_id) * N_inter)
            : nullptr;
    const __nv_bfloat16 *x_row1 =
        (AllowMHi && group_id + 8 < m_len)
            ? (inter_bf16 +
               static_cast<size_t>(m_start + group_id + 8) * N_inter)
            : nullptr;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const size_t base_tile_idx =
        (static_cast<size_t>(expert) * num_n_tiles + n_tile) * num_k_tiles;
    const uint32_t *w_base = w_down + base_tile_idx * 512;
    const uint8_t *s_base = s_down + base_tile_idx * 256;
    const int32_t kt_begin = sk * k_tiles_per_split;
    const int32_t kt_end = kt_begin + k_tiles_per_split;

    run_w4a16_kloop_lowreg<AllowMHi>(x_row0, x_row1, w_base, s_base, kt_begin,
                                     kt_end, tid, scale_tid, tid_g, acc0, acc1);

    const int32_t col_base = n_tile * kTileN + warp_id * 16 + (tid_g << 1);
    if (group_id < m_len) {
      const float sc0 = s_rw[group_id];
      float *dst = out_f32_acc + static_cast<size_t>(s_tok_ids[group_id]) * H;
      atomicAdd(&dst[col_base + 0], acc0[0] * sc0);
      atomicAdd(&dst[col_base + 1], acc0[1] * sc0);
      atomicAdd(&dst[col_base + 8], acc1[0] * sc0);
      atomicAdd(&dst[col_base + 9], acc1[1] * sc0);
    }
    if constexpr (AllowMHi) {
      if (group_id + 8 < m_len) {
        const float sc1 = s_rw[group_id + 8];
        float *dst =
            out_f32_acc + static_cast<size_t>(s_tok_ids[group_id + 8]) * H;
        atomicAdd(&dst[col_base + 0], acc0[2] * sc1);
        atomicAdd(&dst[col_base + 1], acc0[3] * sc1);
        atomicAdd(&dst[col_base + 8], acc1[2] * sc1);
        atomicAdd(&dst[col_base + 9], acc1[3] * sc1);
      }
    }
  }
}

__global__ void cast_f32_to_bf16_kernel(const float *__restrict__ src,
                                        __nv_bfloat16 *__restrict__ dst,
                                        size_t n) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t n_vec = n >> 2;
  const auto *src4 = reinterpret_cast<const float4 *>(src);
  auto *dst2 = reinterpret_cast<uint2 *>(dst);
  for (size_t i = tid; i < n_vec; i += stride) {
    float4 v = src4[i];
    __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t *>(&b0);
    out.y = *reinterpret_cast<const uint32_t *>(&b1);
    dst2[i] = out;
  }
}

} // namespace

Status repack_nvfp4_gate_up_sm86(
    const uint8_t *raw_gate_u8, const uint8_t *raw_gate_scales,
    const uint8_t *raw_up_u8, const uint8_t *raw_up_scales,
    uint32_t *out_w_repacked, uint8_t *out_s_repacked,
    int32_t num_local_experts, int32_t intermediate_size, int32_t hidden_size,
    Nvfp4ComputeMode mode, cudaStream_t stream) {
  if ((intermediate_size % 32) != 0 || (hidden_size % kTileK) != 0) {
    return Status::error(-1, "Invalid Gate+Up dimensions for sm_86 repack");
  }
  const size_t total_tiles = static_cast<size_t>(num_local_experts) *
                             (intermediate_size / 32) * (hidden_size / kTileK);
  repack_gate_up_kernel<<<static_cast<unsigned int>(total_tiles), kBlockThreads,
                          0, stream>>>(
      raw_gate_u8, raw_gate_scales, raw_up_u8, raw_up_scales, out_w_repacked,
      out_s_repacked, num_local_experts, intermediate_size, hidden_size,
      mode == Nvfp4ComputeMode::Int8TensorCore);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status repack_nvfp4_down_sm86(const uint8_t *raw_down_u8,
                              const uint8_t *raw_down_scales,
                              uint32_t *out_w_repacked, uint8_t *out_s_repacked,
                              int32_t num_local_experts, int32_t hidden_size,
                              int32_t intermediate_size, Nvfp4ComputeMode mode,
                              cudaStream_t stream) {
  if ((hidden_size % kTileN) != 0 || (intermediate_size % kTileK) != 0) {
    return Status::error(-1, "Invalid Down dimensions for sm_86 repack");
  }
  const size_t total_tiles = static_cast<size_t>(num_local_experts) *
                             (hidden_size / kTileN) *
                             (intermediate_size / kTileK);
  repack_down_kernel<<<static_cast<unsigned int>(total_tiles), kBlockThreads, 0,
                       stream>>>(raw_down_u8, raw_down_scales, out_w_repacked,
                                 out_s_repacked, num_local_experts, hidden_size,
                                 intermediate_size,
                                 mode == Nvfp4ComputeMode::Int8TensorCore);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status quantize_bf16_to_int8_per_token(const __nv_bfloat16 *in_bf16,
                                       int8_t *out_int8, float *out_scales,
                                       int32_t num_tokens, int32_t dim,
                                       cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  quantize_bf16_to_int8_kernel<<<num_tokens, 256, 0, stream>>>(
      in_bf16, out_int8, out_scales, dim);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status build_moe_tile_tasks(const int32_t *expert_offsets,
                            int32_t num_local_experts, int32_t hidden_size,
                            int32_t intermediate_size, int32_t target_sm_waves,
                            MoeWorkspace &ws, cudaStream_t stream) {
  if (num_local_experts > kMaxLocalExperts) {
    return Status::error(-1, "num_local_experts exceeds kMaxLocalExperts");
  }
  // Target 8 resident waves on 68 SMs for small batches.
  const int32_t waves = std::max(target_sm_waves, 8);
  build_moe_schedule_kernel<<<1, kMaxLocalExperts, 0, stream>>>(
      expert_offsets, num_local_experts, hidden_size, intermediate_size, waves,
      ws.schedule);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_nvfp4_moe_ffn(const __nv_bfloat16 *x_bf16,
                            __nv_bfloat16 *out_bf16, int32_t num_tokens,
                            int32_t total_local_assignments,
                            const Sm86Nvfp4MoeWeights &weights,
                            MoeWorkspace &ws, Nvfp4ComputeMode mode,
                            cudaStream_t stream) {
  const int32_t H = weights.hidden_size;
  const int32_t N_inter = weights.intermediate_size;
  if (num_tokens <= 0 || total_local_assignments <= 0) {
    if (num_tokens > 0) {
      EDGENG_CUDA_CHECK(cudaMemsetAsync(
          out_bf16, 0,
          static_cast<size_t>(num_tokens) * H * sizeof(__nv_bfloat16), stream));
    }
    return Status::ok();
  }

  const size_t gu_f32_elems =
      static_cast<size_t>(total_local_assignments) * 2 * N_inter;
  const size_t out_f32_elems = static_cast<size_t>(num_tokens) * H;
  const bool is_int8 = (mode == Nvfp4ComputeMode::Int8TensorCore);

  // Single fused schedule + prep launch (schedule build + quantize + zero).
  const int zero_blocks = static_cast<int>(std::min<size_t>(
      68 * 2, std::max<size_t>(
                  1, (std::max(gu_f32_elems, out_f32_elems) + 1023) / 1024)));
  const int prep_blocks = 1 + (is_int8 ? num_tokens : 0) + zero_blocks;
  fused_moe_sched_prep_kernel<<<prep_blocks, 256, 0, stream>>>(
      ws.expert_offsets, weights.num_local_experts, H, N_inter, ws.schedule,
      x_bf16, ws.x_int8, ws.x_scales, ws.gate_up_f32_acc, gu_f32_elems,
      ws.out_f32_acc, out_f32_elems, num_tokens, is_int8);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  // Compile-time M<=8 specialization (zero-sync: if total_tokens <= 8 then
  // m_len per expert is mathematically guaranteed <= 8!).
  const bool allow_m_hi = (num_tokens > 8);

  if (is_int8) {
    if (allow_m_hi) {
      persistent_gate_up_int8_kernel<true>
          <<<kPersistentBlocks, kBlockThreads, 0, stream>>>(
              ws.x_int8, ws.x_scales, ws.expert_offsets, ws.permuted_tok_ids,
              weights.w_gate_up, weights.s_gate_up, weights.gscale_gate_up,
              ws.schedule, ws.gate_up_f32_acc, ws.inter_bf16,
              weights.num_local_experts, H, N_inter);
    } else {
      persistent_gate_up_int8_kernel<false>
          <<<kPersistentBlocks, kBlockThreads, 0, stream>>>(
              ws.x_int8, ws.x_scales, ws.expert_offsets, ws.permuted_tok_ids,
              weights.w_gate_up, weights.s_gate_up, weights.gscale_gate_up,
              ws.schedule, ws.gate_up_f32_acc, ws.inter_bf16,
              weights.num_local_experts, H, N_inter);
    }
    EDGENG_CUDA_CHECK(cudaGetLastError());

    moe_swiglu_bridge_int8_kernel<<<total_local_assignments, 128, 0, stream>>>(
        ws.schedule, ws.gate_up_f32_acc, ws.inter_bf16, ws.inter_int8,
        ws.inter_scales, N_inter);
    EDGENG_CUDA_CHECK(cudaGetLastError());

    if (allow_m_hi) {
      persistent_down_int8_kernel<true>
          <<<kDownPersistentBlocks, kDownBlockThreads, 0, stream>>>(
              ws.inter_int8, ws.inter_scales, ws.expert_offsets,
              ws.permuted_tok_ids, ws.permuted_weights, weights.w_down,
              weights.s_down, weights.gscale_down, ws.schedule, ws.out_f32_acc,
              weights.num_local_experts, H, N_inter);
    } else {
      persistent_down_int8_kernel<false>
          <<<kDownPersistentBlocks, kDownBlockThreads, 0, stream>>>(
              ws.inter_int8, ws.inter_scales, ws.expert_offsets,
              ws.permuted_tok_ids, ws.permuted_weights, weights.w_down,
              weights.s_down, weights.gscale_down, ws.schedule, ws.out_f32_acc,
              weights.num_local_experts, H, N_inter);
    }
    EDGENG_CUDA_CHECK(cudaGetLastError());
  } else {
    if (allow_m_hi) {
      persistent_gate_up_w4a16_kernel<true>
          <<<kPersistentBlocks, kBlockThreads, 0, stream>>>(
              x_bf16, ws.expert_offsets, ws.permuted_tok_ids, weights.w_gate_up,
              weights.s_gate_up, weights.gscale_gate_up, ws.schedule,
              ws.gate_up_f32_acc, ws.inter_bf16, weights.num_local_experts, H,
              N_inter);
    } else {
      persistent_gate_up_w4a16_kernel<false>
          <<<kPersistentBlocks, kBlockThreads, 0, stream>>>(
              x_bf16, ws.expert_offsets, ws.permuted_tok_ids, weights.w_gate_up,
              weights.s_gate_up, weights.gscale_gate_up, ws.schedule,
              ws.gate_up_f32_acc, ws.inter_bf16, weights.num_local_experts, H,
              N_inter);
    }
    EDGENG_CUDA_CHECK(cudaGetLastError());

    moe_swiglu_bridge_w4a16_kernel<<<total_local_assignments, 256, 0, stream>>>(
        ws.schedule, ws.gate_up_f32_acc, ws.inter_bf16, N_inter);
    EDGENG_CUDA_CHECK(cudaGetLastError());

    if (allow_m_hi) {
      persistent_down_w4a16_kernel<true>
          <<<kPersistentBlocks, kBlockThreads, 0, stream>>>(
              ws.inter_bf16, ws.expert_offsets, ws.permuted_tok_ids,
              ws.permuted_weights, weights.w_down, weights.s_down,
              weights.gscale_down, ws.schedule, ws.out_f32_acc,
              weights.num_local_experts, H, N_inter);
    } else {
      persistent_down_w4a16_kernel<false>
          <<<kPersistentBlocks, kBlockThreads, 0, stream>>>(
              ws.inter_bf16, ws.expert_offsets, ws.permuted_tok_ids,
              ws.permuted_weights, weights.w_down, weights.s_down,
              weights.gscale_down, ws.schedule, ws.out_f32_acc,
              weights.num_local_experts, H, N_inter);
    }
    EDGENG_CUDA_CHECK(cudaGetLastError());
  }

  const int cast_blocks =
      static_cast<int>(std::min<size_t>(68 * 2, (out_f32_elems + 1023) / 1024));
  cast_f32_to_bf16_kernel<<<cast_blocks, 256, 0, stream>>>(
      ws.out_f32_acc, out_bf16, out_f32_elems);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

} // namespace edgeng::kernels::sm86
