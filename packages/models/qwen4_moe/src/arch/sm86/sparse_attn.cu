#include "edgeng/models/qwen4_moe/arch/sm86.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "edgeng/common/cuda_utils.h"
#include "sm86_ptx.cuh"

namespace edgeng::models::qwen4_moe {

namespace {

using sm86::mma_m16n8k32_s32_s8;

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint32_t smem_u32(const void *ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ldmatrix_x4_attn(uint32_t r[4],
                                                 uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2_attn(uint32_t r[2],
                                                 uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(smem_addr));
}

__device__ __forceinline__ uint32_t select_u32_4(int32_t idx, uint32_t a,
                                                 uint32_t b, uint32_t c,
                                                 uint32_t d) {
  const uint32_t ab = (idx & 1) ? b : a;
  const uint32_t cd = (idx & 1) ? d : c;
  return (idx & 2) ? cd : ab;
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr,
                                               const void *gmem_ptr) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N> __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

__device__ __forceinline__ uint32_t ld_global_cg_u32(const uint32_t *ptr) {
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 ld_global_cg_u4(const void *ptr) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ float4 ld_f4_safe(const float *p, bool aligned16) {
  if (aligned16) {
    return __ldg(reinterpret_cast<const float4 *>(p));
  }
  return make_float4(__ldg(p + 0), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
}

// 4x4 int8 register transpose using 8 PRMT instructions (0 float casts!).
__device__ __forceinline__ void transpose_4x4_s8(uint32_t w0, uint32_t w1,
                                                 uint32_t w2, uint32_t w3,
                                                 uint32_t &c0, uint32_t &c1,
                                                 uint32_t &c2, uint32_t &c3) {
  const uint32_t u0 = __byte_perm(w0, w1, 0x5140u);
  const uint32_t u1 = __byte_perm(w2, w3, 0x5140u);
  const uint32_t u2 = __byte_perm(w0, w1, 0x7362u);
  const uint32_t u3 = __byte_perm(w2, w3, 0x7362u);
  c0 = __byte_perm(u0, u1, 0x5410u);
  c1 = __byte_perm(u0, u1, 0x7632u);
  c2 = __byte_perm(u2, u3, 0x5410u);
  c3 = __byte_perm(u2, u3, 0x7632u);
}

// ============================================================================
// Stage 1: Fused Q/K Per-Head RMSNorm + 25% Interleaved MRoPE + INT8 KV Append
//   Grid: (num_tokens, H_q + 2 * H_kv), Block: 256 threads (head_dim = 256)
// ============================================================================
__global__ void qknorm_mrope_int8_kv_append_kernel(
    const __nv_bfloat16 *__restrict__ q_in,
    const __nv_bfloat16 *__restrict__ k_in,
    const __nv_bfloat16 *__restrict__ v_in,
    const __nv_bfloat16 *__restrict__ q_norm_w,
    const __nv_bfloat16 *__restrict__ k_norm_w,
    const int32_t *__restrict__ pos_ids,
    const int32_t *__restrict__ slot_mapping, int8_t *__restrict__ q_i8_out,
    float *__restrict__ q_scales_out, int8_t *__restrict__ k_cache,
    float *__restrict__ k_scales, int8_t *__restrict__ v_cache,
    float *__restrict__ v_scales, int32_t T, int32_t pos_stride,
    int32_t pos_offset, int32_t H_q, int32_t H_kv, int32_t q_stride,
    int32_t kv_stride, int32_t rotary_dim, int32_t sec0, int32_t sec1,
    int32_t sec2, float rope_theta, float eps, float weight_offset,
    const int32_t *__restrict__ d_valid_accept) {
  constexpr int32_t kD = 256;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (d_valid_accept != nullptr && tok >= ((*d_valid_accept) - 1))
    return;
  const int32_t blk_h = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(threadIdx.x); // 0..255
  const int32_t lane = d & 31;
  const int32_t warp = d >> 5;

  const bool is_q = (blk_h < H_q);
  const bool is_k = (blk_h >= H_q && blk_h < H_q + H_kv);
  const int32_t h_local =
      is_q ? blk_h : (is_k ? (blk_h - H_q) : (blk_h - H_q - H_kv));

  __shared__ float s_red[8];
  __shared__ float s_rot[64];

  float val = 0.0f;
  if (is_q) {
    val = __bfloat162float(
        q_in[static_cast<size_t>(tok) * q_stride + h_local * kD + d]);
  } else if (is_k) {
    val = __bfloat162float(
        k_in[static_cast<size_t>(tok) * kv_stride + h_local * kD + d]);
  } else {
    val = __bfloat162float(
        v_in[static_cast<size_t>(tok) * kv_stride + h_local * kD + d]);
  }

  // Q & K get Per-Head RMSNorm + 25% Interleaved MRoPE.
  if (is_q || is_k) {
    float sq = val * val;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, offset);
    }
    if (lane == 0)
      s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
      float v = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
      for (int offset = 4; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
      }
      if (lane == 0)
        s_red[0] = rsqrtf(v * (1.0f / static_cast<float>(kD)) + eps);
    }
    __syncthreads();
    const float w =
        __bfloat162float((is_q ? q_norm_w : k_norm_w)[d]) + weight_offset;
    val = val * s_red[0] * w;

    // 25% Interleaved MRoPE on first rotary_dim (64) dimensions.
    if (d < rotary_dim) {
      s_rot[d] = val;
    }
    __syncthreads();
    if (d < rotary_dim) {
      const int32_t half_r = rotary_dim >> 1; // 32
      const int32_t pair = (d < half_r) ? d : (d - half_r);
      // Interleaved MRoPE axis selection for section [sec0, sec1, sec2]:
      //   [0,1,2, 0,1,2, ...] up to 3*min_sec, then remaining T/H pairs.
      int32_t axis = 0;
      const int32_t tri = min(sec0, min(sec1, sec2));
      if (pair < 3 * tri) {
        axis = pair % 3;
      } else {
        const int32_t rem = pair - 3 * tri;
        if (rem < (sec0 - tri)) {
          axis = 0;
        } else if (rem < (sec0 - tri) + (sec1 - tri)) {
          axis = 1;
        } else {
          axis = 2;
        }
      }
      const float pos = static_cast<float>(
          pos_ids[static_cast<size_t>(axis) * pos_stride + tok] + pos_offset);
      const float inv_freq =
          powf(rope_theta, -2.0f * static_cast<float>(pair) /
                               static_cast<float>(rotary_dim));
      float sin_a, cos_a;
      __sincosf(pos * inv_freq, &sin_a, &cos_a);
      const float x0 = s_rot[pair];
      const float x1 = s_rot[pair + half_r];
      val =
          (d < half_r) ? (x0 * cos_a - x1 * sin_a) : (x1 * cos_a + x0 * sin_a);
    }
  }

  // Per-Token-Per-Head Symmetric INT8 Quantization.
  float mx = fabsf(val);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
  }
  if (lane == 0)
    s_red[warp] = mx;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    if (lane == 0)
      s_red[0] = v;
  }
  __syncthreads();

  const float max_val = s_red[0];
  const float scale = (max_val > 1e-8f) ? (max_val / 127.0f) : 1.0f;
  const float inv_scale = (max_val > 1e-8f) ? (127.0f / max_val) : 0.0f;
  int qi = __float2int_rn(val * inv_scale);
  qi = max(-127, min(127, qi));
  const int8_t q8 = static_cast<int8_t>(qi);

  if (is_q) {
    q_i8_out[(static_cast<size_t>(tok) * H_q + h_local) * kD + d] = q8;
    if (d == 0) {
      q_scales_out[static_cast<size_t>(tok) * H_q + h_local] = scale;
    }
  } else {
    const int32_t slot = slot_mapping[tok];
    if (slot < 0)
      return;
    const int32_t page = slot / kKvPageSize;
    const int32_t off = slot % kKvPageSize;
    const size_t sc_idx =
        (static_cast<size_t>(page) * H_kv + h_local) * kKvPageSize + off;
    const size_t kv_idx = sc_idx * kD + d;
    if (is_k) {
      k_cache[kv_idx] = q8;
      if (d == 0)
        k_scales[sc_idx] = scale;
    } else {
      v_cache[kv_idx] = q8;
      if (d == 0)
        v_scales[sc_idx] = scale;
    }
  }
}

// ============================================================================
// Stage 2: Vectorized 128-bit Sparse Indexer Scoring (128 blocks/CTA) +
//          Multi-SM Parallel Histogram Top-K (32K & 128K Near-Roofline!)
// ============================================================================
constexpr int32_t kIdxScratchStride = 272;

// Each CTA (256 threads = 32 sub-warps of 8 lanes) scores 128 compressed
// 4-token blocks (4 steps x 32 blocks) while keeping Q_idx cached in SMEM ONCE:
//   - 8 lanes x uint4 (16B) = 128B full compressed block in 1 LDG.E.128!
//   - Only 3 shuffles (width=8) per head instead of 5!
//   - Coalesced 128-byte global stores via s_scores[8][32]!
//   - Fuses exact per-token [min, max] reduction over [0 .. hist_end - 1] via
//     zero-init-compatible uint32 atomicMax into idx_scratch!
template <bool kSharedUnion = false>
__global__ void __launch_bounds__(256, 4) indexer_score_kernel(
    const int8_t *__restrict__ q_idx_i8, const float *__restrict__ q_idx_scales,
    const float *__restrict__ q_idx_w, const int8_t *__restrict__ k_comp_i8,
    const float *__restrict__ k_comp_scale, float *__restrict__ scores_out,
    uint32_t *__restrict__ idx_scratch, int32_t num_tokens,
    int32_t num_comp_blocks, int32_t hist_end,
    const int32_t *__restrict__ d_kv_len_before = nullptr,
    int32_t local_keep_blocks = 0,
    const int32_t *__restrict__ page_table = nullptr,
    SparseAttnBatchDesc batch = {}, int32_t gpu_kv_pages = 0) {
  constexpr int32_t kSteps = 1; // 32 compressed blocks/CTA -> 4-8 blocks/SM!
  if (batch.batch_size > 1) {
    const int32_t b_slot = static_cast<int32_t>(blockIdx.y);
    page_table = batch.page_tables[b_slot];
    if (d_kv_len_before != nullptr) {
      d_kv_len_before = d_kv_len_before + b_slot;
    } else {
      num_comp_blocks = batch.num_comp_blocks[b_slot];
      hist_end = max(0, num_comp_blocks - local_keep_blocks);
    }
    q_idx_i8 += static_cast<size_t>(b_slot * num_tokens * 4) * 128;
    q_idx_scales += static_cast<size_t>(b_slot * num_tokens * 4);
    if (q_idx_w != nullptr) {
      q_idx_w += static_cast<size_t>(b_slot * num_tokens * 4);
    }
    scores_out += static_cast<size_t>(b_slot) * batch.score_row_stride;
  }
  if (d_kv_len_before != nullptr) {
    num_comp_blocks = ((*d_kv_len_before + num_tokens) + 3) / 4;
    hist_end = max(0, num_comp_blocks - local_keep_blocks);
  }
  const int32_t cta_blk_base = static_cast<int32_t>(blockIdx.x) * (32 * kSteps);
  if (cta_blk_base >= num_comp_blocks)
    return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255
  const int32_t warp = tid >> 5;                         // 0..7
  const int32_t lane = tid & 31;                         // 0..31
  const int32_t sub_id = tid >> 3;                       // 0..31
  const int32_t sub_lane = tid & 7;                      // 0..7

  // Preload all steps of k_comp_i8 (uint4/lane -> hides DRAM!).
  uint4 k16[kSteps];
  float ks[kSteps];
  float best_union[kSteps];
#pragma unroll
  for (int s = 0; s < kSteps; ++s) {
    best_union[s] = -1.0f;
    const int32_t blk = cta_blk_base + s * 32 + sub_id;
    if (blk < num_comp_blocks) {
      int32_t phys_blk = blk;
      if (page_table != nullptr) {
        const int32_t raw_p = __ldg(page_table + (blk >> 2));
        const int32_t comp_p =
            (raw_p >= 0) ? raw_p : (gpu_kv_pages - raw_p - 1);
        phys_blk = comp_p * 4 + (blk & 3);
      }
      k16[s] = __ldg(reinterpret_cast<const uint4 *>(
                         k_comp_i8 + static_cast<size_t>(phys_blk) * 128) +
                     sub_lane);
      ks[s] = (sub_lane == 0) ? __ldg(k_comp_scale + phys_blk) : 0.0f;
    } else {
      k16[s] = make_uint4(0u, 0u, 0u, 0u);
      ks[s] = 0.0f;
    }
  }

  __shared__ alignas(16) int8_t s_Q[8][4][128]; // 4 KB
  __shared__ float s_qs[8][4];
  __shared__ float s_qw[8][4];
  __shared__ float s_scores[8][32]; // 1 KB for 128B coalesced stores

  for (int32_t tok_base = 0; tok_base < num_tokens; tok_base += 8) {
    const int32_t chunk_t = min(8, num_tokens - tok_base);

    const int32_t total_q_u4 = chunk_t * 32;
    if (tid < total_q_u4) {
      const int32_t t = tid >> 5;
      const int32_t h = (tid >> 3) & 3;
      const int32_t c = tid & 7;
      *reinterpret_cast<uint4 *>(&s_Q[t][h][c << 4]) =
          __ldg(reinterpret_cast<const uint4 *>(
              q_idx_i8 + (static_cast<size_t>(tok_base + t) * 4 + h) * 128 +
              (c << 4)));
    }
    if (tid < chunk_t * 4) {
      const int32_t t = tid >> 2;
      const int32_t h = tid & 3;
      const size_t idx = static_cast<size_t>(tok_base + t) * 4 + h;
      s_qs[t][h] = __ldg(q_idx_scales + idx);
      s_qw[t][h] = (q_idx_w != nullptr) ? __ldg(q_idx_w + idx) : 1.0f;
    }
    __syncthreads();

    // Per-warp min/max accumulators over all kSteps for warp's token `st_t`.
    float t_min = FLT_MAX;
    float t_max = -1.0f;

#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
      const int32_t blk_base = cta_blk_base + s * 32;
      const int32_t blk = blk_base + sub_id;
      for (int32_t t = 0; t < chunk_t; ++t) {
        float total_score = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const uint4 q16 =
              *reinterpret_cast<const uint4 *>(&s_Q[t][h][sub_lane << 4]);
          int32_t dot =
              __dp4a(static_cast<int>(q16.x), static_cast<int>(k16[s].x), 0);
          dot =
              __dp4a(static_cast<int>(q16.y), static_cast<int>(k16[s].y), dot);
          dot =
              __dp4a(static_cast<int>(q16.z), static_cast<int>(k16[s].z), dot);
          dot =
              __dp4a(static_cast<int>(q16.w), static_cast<int>(k16[s].w), dot);
          dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4, 8);
          dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2, 8);
          dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1, 8);
          if (sub_lane == 0) {
            total_score += s_qw[t][h] * fmaxf(0.0f, static_cast<float>(dot) *
                                                        (s_qs[t][h] * ks[s]));
          }
        }
        if (sub_lane == 0 && blk < num_comp_blocks) {
          if constexpr (kSharedUnion) {
            best_union[s] = fmaxf(best_union[s], total_score);
          } else {
            s_scores[t][sub_id] = total_score;
          }
        }
      }
      if constexpr (!kSharedUnion) {
        __syncthreads();

        // Warp `warp` (0..chunk_t-1) stores 32 coalesced floats & tracks
        // min/max!
        if (warp < chunk_t && (blk_base + lane) < num_comp_blocks) {
          const float sc = s_scores[warp][lane];
          scores_out[static_cast<size_t>(tok_base + warp) * num_comp_blocks +
                     blk_base + lane] = sc;
          if (blk_base + lane < hist_end) {
            t_min = fminf(t_min, sc);
            t_max = fmaxf(t_max, sc);
          }
        }
        if (s + 1 < kSteps) {
          __syncthreads();
        }
      }
    }

    // Fused 1-atomic-per-CTA global [min, max] update (non-negative float)!
    if constexpr (!kSharedUnion) {
      if (idx_scratch != nullptr && warp < chunk_t) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          t_min = fminf(t_min, __shfl_xor_sync(0xFFFFFFFFu, t_min, offset));
          t_max = fmaxf(t_max, __shfl_xor_sync(0xFFFFFFFFu, t_max, offset));
        }
        if (lane == 0 && t_max >= 0.0f) {
          const size_t sb =
              static_cast<size_t>(tok_base + warp) * kIdxScratchStride;
          const uint32_t inv_min = 0x7F7FFFFFu - __float_as_uint(t_min);
          atomicMax(&idx_scratch[sb + 256], inv_min);
          atomicMax(&idx_scratch[sb + 257], __float_as_uint(t_max));
        }
      }
    }
    if (tok_base + 8 < num_tokens) {
      __syncthreads();
    }
  }

  if constexpr (kSharedUnion) {
    float u_min = FLT_MAX;
    float u_max = -1.0f;
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
      const int32_t blk_base = cta_blk_base + s * 32;
      if (sub_lane == 0 && (blk_base + sub_id) < num_comp_blocks) {
        s_scores[0][sub_id] = fmaxf(0.0f, best_union[s]);
      }
      __syncthreads();
      if (warp == 0 && (blk_base + lane) < num_comp_blocks) {
        const float sc = s_scores[0][lane];
        scores_out[blk_base + lane] = sc;
        if (blk_base + lane < hist_end) {
          u_min = fminf(u_min, sc);
          u_max = fmaxf(u_max, sc);
        }
      }
      if (s + 1 < kSteps) {
        __syncthreads();
      }
    }
    if (idx_scratch != nullptr && warp == 0) {
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        u_min = fminf(u_min, __shfl_xor_sync(0xFFFFFFFFu, u_min, offset));
        u_max = fmaxf(u_max, __shfl_xor_sync(0xFFFFFFFFu, u_max, offset));
      }
      if (lane == 0 && u_max >= 0.0f) {
        const uint32_t inv_min = 0x7F7FFFFFu - __float_as_uint(u_min);
        atomicMax(&idx_scratch[256], inv_min);
        atomicMax(&idx_scratch[257], __float_as_uint(u_max));
      }
    }
  }
}

// INT8 Tensor Core Indexer Scoring (mma.m16n8k32.s32.s8, 238 TOPS!) for
// T <= 8 (Decode T=1 & MTP Verify T=2..8, both per-token and shared-union!).
// Replaces compute-bound scalar __dp4a (~29 us @ 128K T=6) with DRAM-bound
// Tensor Core scoring (~7-9 us @ 128K) + 2-shuffle 4-head reduction!
template <bool kSharedUnion, int32_t kMTiles>
__global__ void __launch_bounds__(128, 4) indexer_score_tc_kernel(
    const int8_t *__restrict__ q_idx_i8, const float *__restrict__ q_idx_scales,
    const float *__restrict__ q_idx_w, const int8_t *__restrict__ k_comp_i8,
    const float *__restrict__ k_comp_scale, float *__restrict__ scores_out,
    uint32_t *__restrict__ idx_scratch, int32_t num_tokens,
    int32_t num_comp_blocks, int32_t hist_end,
    const int32_t *__restrict__ d_kv_len_before = nullptr,
    int32_t local_keep_blocks = 0,
    const int32_t *__restrict__ page_table = nullptr,
    SparseAttnBatchDesc batch = {}, int32_t gpu_kv_pages = 0) {
  constexpr int32_t kM = kMTiles * 16; // 16 (T<=4) or 32 (T=5..8)
  constexpr int32_t kN = 64;           // 64 compressed blocks/CTA
  constexpr int32_t kK = 128;

  if (batch.batch_size > 1) {
    const int32_t b_slot = static_cast<int32_t>(blockIdx.y);
    page_table = batch.page_tables[b_slot];
    if (d_kv_len_before != nullptr) {
      d_kv_len_before = d_kv_len_before + b_slot;
    } else {
      num_comp_blocks = batch.num_comp_blocks[b_slot];
      hist_end = max(0, num_comp_blocks - local_keep_blocks);
    }
    q_idx_i8 += static_cast<size_t>(b_slot * num_tokens * 4) * 128;
    q_idx_scales += static_cast<size_t>(b_slot * num_tokens * 4);
    if (q_idx_w != nullptr) {
      q_idx_w += static_cast<size_t>(b_slot * num_tokens * 4);
    }
    scores_out += static_cast<size_t>(b_slot) * batch.score_row_stride;
  }
  if (d_kv_len_before != nullptr) {
    num_comp_blocks = ((*d_kv_len_before + num_tokens) + 3) / 4;
    hist_end = max(0, num_comp_blocks - local_keep_blocks);
  }
  const int32_t blk_base = static_cast<int32_t>(blockIdx.x) * kN;
  if (blk_base >= num_comp_blocks)
    return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..127
  const int32_t warp_id = tid >> 5;                      // 0..3
  const int32_t lane = tid & 31;
  const int32_t group_id = lane >> 2; // 0..7
  const int32_t tid_g = lane & 3;     // 0..3

  __shared__ alignas(16) int8_t s_Q[kM * kK]; // 2..4 KB (swizzle c ^ (r & 7))
  __shared__ alignas(16) int8_t s_K[kN * kK]; // 8 KB    (swizzle c ^ (r & 7))
  __shared__ float s_qs[kM];
  __shared__ float s_qw[kM];
  __shared__ float s_ks[kN];
  __shared__ float s_scores[kSharedUnion ? 1 : 8][kN];

  const uint32_t sQ_u32 = smem_u32(s_Q);
  const uint32_t sK_u32 = smem_u32(s_K);

  // 1. Async-load Q_idx [kM, 128] and K_comp [64, 128] via cp.async.cg!
  for (int32_t idx = tid; idx < kM * (kK / 16); idx += 128) {
    const int32_t r = idx >> 3;
    const int32_t c = idx & 7;
    const int32_t sw_c = c ^ (r & 7);
    const int32_t tok = r >> 2;
    if (tok < num_tokens) {
      cp_async_cg_16(sQ_u32 + static_cast<uint32_t>(r * kK + (sw_c << 4)),
                     q_idx_i8 + static_cast<size_t>(r) * kK + (c << 4));
    } else {
      *reinterpret_cast<uint4 *>(s_Q + r * kK + (sw_c << 4)) =
          make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (tid < kM) {
    const int32_t tok = tid >> 2;
    if (tok < num_tokens) {
      s_qs[tid] = __ldg(q_idx_scales + tid);
      s_qw[tid] = (q_idx_w != nullptr) ? __ldg(q_idx_w + tid) : 1.0f;
    } else {
      s_qs[tid] = 0.0f;
      s_qw[tid] = 0.0f;
    }
  }
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int32_t idx = step * 128 + tid;
    const int32_t r = idx >> 3;
    const int32_t c = idx & 7;
    const int32_t sw_c = c ^ (r & 7);
    const int32_t blk = blk_base + r;
    if (blk < num_comp_blocks) {
      int32_t phys_blk = blk;
      if (page_table != nullptr) {
        const int32_t raw_p = __ldg(page_table + (blk >> 2));
        const int32_t comp_p =
            (raw_p >= 0) ? raw_p : (gpu_kv_pages - raw_p - 1);
        phys_blk = comp_p * 4 + (blk & 3);
      }
      cp_async_cg_16(sK_u32 + static_cast<uint32_t>(r * kK + (sw_c << 4)),
                     k_comp_i8 + static_cast<size_t>(phys_blk) * kK + (c << 4));
    } else {
      *reinterpret_cast<uint4 *>(s_K + r * kK + (sw_c << 4)) =
          make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (tid < kN) {
    const int32_t blk = blk_base + tid;
    if (blk < num_comp_blocks) {
      int32_t phys_blk = blk;
      if (page_table != nullptr) {
        const int32_t raw_p = __ldg(page_table + (blk >> 2));
        const int32_t comp_p =
            (raw_p >= 0) ? raw_p : (gpu_kv_pages - raw_p - 1);
        phys_blk = comp_p * 4 + (blk & 3);
      }
      s_ks[tid] = __ldg(k_comp_scale + phys_blk);
    } else {
      s_ks[tid] = 0.0f;
    }
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  // 2. INT8 Tensor Core Q_idx @ K_comp^T (only 4 k-steps of 32 INT8s!).
  const int32_t n_off = warp_id * 16;
  const int32_t a_lane_r = lane & 15;
  const int32_t a_lane_c = lane >> 4;
  const int32_t b_lane_r = n_off + (((lane >> 4) << 3) | (lane & 7));
  const int32_t b_lane_c = (lane >> 3) & 1;

  int32_t acc[kMTiles][2][4];
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      acc[mi][ni][0] = 0;
      acc[mi][ni][1] = 0;
      acc[mi][ni][2] = 0;
      acc[mi][ni][3] = 0;
    }
  }

#pragma unroll
  for (int k_step = 0; k_step < 4; ++k_step) {
    const int32_t c_base = k_step << 1;
    uint32_t b4[4];
    ldmatrix_x4_attn(
        b4, sK_u32 + static_cast<uint32_t>(
                         b_lane_r * kK +
                         (((c_base | b_lane_c) ^ (b_lane_r & 7)) << 4)));
    const uint32_t b0[2] = {b4[0], b4[1]};
    const uint32_t b1[2] = {b4[2], b4[3]};
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
      const int32_t ar = mi * 16 + a_lane_r;
      uint32_t a4[4];
      ldmatrix_x4_attn(
          a4, sQ_u32 + static_cast<uint32_t>(
                           ar * kK + (((c_base | a_lane_c) ^ (ar & 7)) << 4)));
      mma_m16n8k32_s32_s8(acc[mi][0], a4, b0, acc[mi][0]);
      mma_m16n8k32_s32_s8(acc[mi][1], a4, b1, acc[mi][1]);
    }
  }

  // 3. Fused ReLU + 2-shuffle 4-head sum (group_id & 3 = head 0..3!).
  float best_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
    for (int co = 0; co < 2; ++co) {
      const int32_t col = n_off + ni * 8 + (tid_g << 1) + co;
      const float ks_v = s_ks[col];
#pragma unroll
      for (int mi = 0; mi < kMTiles; ++mi) {
        const int32_t r_top = mi * 16 + group_id;
        const int32_t r_bot = r_top + 8;
        float v_top =
            s_qw[r_top] * fmaxf(0.0f, static_cast<float>(acc[mi][ni][co]) *
                                          (s_qs[r_top] * ks_v));
        float v_bot =
            s_qw[r_bot] * fmaxf(0.0f, static_cast<float>(acc[mi][ni][2 + co]) *
                                          (s_qs[r_bot] * ks_v));
        v_top += __shfl_xor_sync(0xFFFFFFFFu, v_top, 4);
        v_top += __shfl_xor_sync(0xFFFFFFFFu, v_top, 8);
        v_bot += __shfl_xor_sync(0xFFFFFFFFu, v_bot, 4);
        v_bot += __shfl_xor_sync(0xFFFFFFFFu, v_bot, 8);
        if constexpr (kSharedUnion) {
          float mv = fmaxf(v_top, v_bot);
          mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 16));
          best_u[ni * 2 + co] = fmaxf(best_u[ni * 2 + co], mv);
        } else {
          if ((group_id & 3) == 0) {
            const int32_t t_top = mi * 4 + (group_id >> 2);
            const int32_t t_bot = t_top + 2;
            if (t_top < num_tokens)
              s_scores[t_top][col] = v_top;
            if (t_bot < num_tokens)
              s_scores[t_bot][col] = v_bot;
          }
        }
      }
      if constexpr (kSharedUnion) {
        if (group_id == 0) {
          s_scores[0][col] = best_u[ni * 2 + co];
        }
      }
    }
  }
  __syncthreads();

  // 4. Coalesced 256B stores + fused [min, max] atomicMax into idx_scratch!
  if constexpr (kSharedUnion) {
    if (tid < kN) {
      const int32_t blk = blk_base + tid;
      float sc = 0.0f;
      if (blk < num_comp_blocks) {
        sc = s_scores[0][tid];
        scores_out[blk] = sc;
      }
      if (idx_scratch != nullptr) {
        float wmin = (blk < hist_end) ? sc : FLT_MAX;
        float wmax = (blk < hist_end) ? sc : -1.0f;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          wmin = fminf(wmin, __shfl_xor_sync(0xFFFFFFFFu, wmin, offset));
          wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, offset));
        }
        if (lane == 0 && wmax >= 0.0f) {
          atomicMax(&idx_scratch[256], 0x7F7FFFFFu - __float_as_uint(wmin));
          atomicMax(&idx_scratch[257], __float_as_uint(wmax));
        }
      }
    }
  } else {
    // 2 warps per token row (32 cols/warp) -> 2 tokens per pass across 4 warps!
    const int32_t half_blk = (warp_id & 1) * 32 + lane;
    const int32_t blk = blk_base + half_blk;
    for (int32_t t = (warp_id >> 1); t < num_tokens; t += 2) {
      float sc = 0.0f;
      if (blk < num_comp_blocks) {
        sc = s_scores[t][half_blk];
        scores_out[static_cast<size_t>(t) * num_comp_blocks + blk] = sc;
      }
      if (idx_scratch != nullptr) {
        float wmin = (blk < hist_end) ? sc : FLT_MAX;
        float wmax = (blk < hist_end) ? sc : -1.0f;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          wmin = fminf(wmin, __shfl_xor_sync(0xFFFFFFFFu, wmin, offset));
          wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, offset));
        }
        if (lane == 0 && wmax >= 0.0f) {
          const size_t sb = static_cast<size_t>(t) * kIdxScratchStride;
          atomicMax(&idx_scratch[sb + 256],
                    0x7F7FFFFFu - __float_as_uint(wmin));
          atomicMax(&idx_scratch[sb + 257], __float_as_uint(wmax));
        }
      }
    }
  }
}

// Multi-SM Stage 2A: Parallel 256-bin Histogram + Last-CTA Suffix Scan
//   Grid: (num_chunks, num_tokens), Block: 256 threads (8 warps).
//   Every CTA processes ONLY ~1024 floats (4 floats/thread = 1 float4!) with
//   8 private per-warp SMEM histograms -> near-0 SMEM atomic contention!
//   Self-resetting (100% CUDA Graph safe across infinite replays).
__global__ void __launch_bounds__(256, 4)
    indexer_hist_multi_sm_kernel(const float *__restrict__ scores,
                                 uint32_t *__restrict__ idx_scratch,
                                 int32_t num_comp_blocks, int32_t hist_end,
                                 int32_t hist_k, int32_t chunk_size,
                                 int32_t num_chunks) {
  const int32_t chunk_id = static_cast<int32_t>(blockIdx.x);
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255
  const int32_t warp = tid >> 5;                         // 0..7
  const int32_t lane = tid & 31;                         // 0..31

  const size_t sb = static_cast<size_t>(tok) * kIdxScratchStride;
  uint32_t *g_hist = idx_scratch + sb;

  const uint32_t inv_min_u = idx_scratch[sb + 256];
  const uint32_t gmax_u = idx_scratch[sb + 257];
  const float gmin = __uint_as_float(0x7F7FFFFFu - inv_min_u);
  const float gmax = __uint_as_float(gmax_u);
  const bool degenerate = (gmax - gmin <= 1e-8f);
  const float inv_range = degenerate ? 0.0f : (255.0f / (gmax - gmin));

  __shared__ uint32_t s_hist[8][257]; // 8.03 KB (1 private hist per warp!)
  __shared__ uint32_t s_wsum[8];
  __shared__ uint32_t s_woff[8];
  __shared__ int32_t s_is_last;

  if (!degenerate) {
    for (int32_t i = tid; i < 8 * 256; i += 256) {
      s_hist[i >> 8][i & 255] = 0u;
    }
    __syncthreads();

    const float *row = scores + static_cast<size_t>(tok) * num_comp_blocks;
    const bool row_aligned16 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    const int32_t start = chunk_id * chunk_size;
    const int32_t end = min(hist_end, start + chunk_size);
    auto to_bin = [&](float x) -> uint32_t {
      int32_t b = __float2int_rd((x - gmin) * inv_range);
      return static_cast<uint32_t>(max(0, min(255, b)));
    };

    for (int32_t base = start + (tid << 2); base < end; base += 256 * 4) {
      if (base + 3 < end) {
        const float4 v = ld_f4_safe(row + base, row_aligned16);
        atomicAdd(&s_hist[warp][to_bin(v.x)], 1u);
        atomicAdd(&s_hist[warp][to_bin(v.y)], 1u);
        atomicAdd(&s_hist[warp][to_bin(v.z)], 1u);
        atomicAdd(&s_hist[warp][to_bin(v.w)], 1u);
      } else {
        for (int32_t c = 0; c < 4 && (base + c) < end; ++c) {
          atomicAdd(&s_hist[warp][to_bin(__ldg(row + base + c))], 1u);
        }
      }
    }
    __syncthreads();

    // Reduce 8 warp histograms -> 1 global atomicAdd per bin (tid = 0..255)!
    uint32_t sum = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w)
      sum += s_hist[w][tid];
    if (sum > 0u) {
      atomicAdd(&g_hist[tid], sum);
    }
  }

  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const uint32_t done = atomicAdd(&idx_scratch[sb + 258], 1u) + 1u;
    s_is_last = (static_cast<int32_t>(done) == num_chunks) ? 1 : 0;
  }
  __syncthreads();

  if (s_is_last) {
    if (degenerate) {
      if (tid == 0) {
        idx_scratch[sb + 259] = 0u;
        idx_scratch[sb + 260] = 0u;
        idx_scratch[sb + 261] = __float_as_uint(gmin);
        idx_scratch[sb + 262] = 0u; // inv_range == 0 signals degenerate!
      }
    } else {
      // Parallel 256-bin suffix scan (255 -> 0) across all 8 warps!
      const int32_t rev_b = 255 - tid;
      const uint32_t bin_val = ld_global_cg_u32(&g_hist[rev_b]);
      uint32_t wscan = bin_val;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wscan, offset);
        if (lane >= offset)
          wscan += n;
      }
      if (lane == 31)
        s_wsum[warp] = wscan;
      __syncthreads();

      if (warp == 0 && lane < 8) {
        uint32_t ws = s_wsum[lane];
        uint32_t incl = ws;
#pragma unroll
        for (int offset = 1; offset < 8; offset <<= 1) {
          const uint32_t n = __shfl_up_sync(0xFFu, incl, offset, 8);
          if (lane >= offset)
            incl += n;
        }
        s_woff[lane] = incl - ws;
      }
      __syncthreads();

      const uint32_t cum = wscan + s_woff[warp];
      const uint32_t prev_cum = cum - bin_val;
      if (prev_cum < static_cast<uint32_t>(hist_k) &&
          cum >= static_cast<uint32_t>(hist_k)) {
        idx_scratch[sb + 259] = static_cast<uint32_t>(rev_b);
        idx_scratch[sb + 260] = prev_cum;
        idx_scratch[sb + 261] = __float_as_uint(gmin);
        idx_scratch[sb + 262] = __float_as_uint(inv_range);
      }
    }
    // Self-reset g_hist[0..255], inv_min[256], max[257], hist_done[258] to 0!
    g_hist[tid] = 0u;
    if (tid < 3) {
      idx_scratch[sb + 256 + tid] = 0u;
    }
  }
}

// Multi-SM Stage 2B: Parallel Warp-Ballot Top-K Collect (1 float4/thread!)
//   Grid: (num_chunks, num_tokens), Block: 256 threads (8 warps).
__global__ void __launch_bounds__(256, 4) indexer_collect_multi_sm_kernel(
    const float *__restrict__ scores, uint32_t *__restrict__ idx_scratch,
    int32_t *__restrict__ selected_out, int32_t num_comp_blocks,
    int32_t top_k_blocks, int32_t hist_end, int32_t hist_k, int32_t keep_local,
    int32_t chunk_size, int32_t num_chunks) {
  const int32_t chunk_id = static_cast<int32_t>(blockIdx.x);
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255
  const int32_t lane = tid & 31;
  const uint32_t lane_lt_mask = (1u << lane) - 1u;

  const size_t sb = static_cast<size_t>(tok) * kIdxScratchStride;
  int32_t *out = selected_out + static_cast<size_t>(tok) * top_k_blocks;

  const uint32_t thr_bin = idx_scratch[sb + 259];
  const uint32_t count_above = idx_scratch[sb + 260];
  const float gmin = __uint_as_float(idx_scratch[sb + 261]);
  const float inv_range = __uint_as_float(idx_scratch[sb + 262]);
  const uint32_t eq_need = static_cast<uint32_t>(hist_k) - count_above;

  if (inv_range == 0.0f) {
    if (chunk_id == 0) {
      for (int32_t i = tid; i < hist_k; i += 256)
        out[i] = i;
    }
  } else {
    const float *row = scores + static_cast<size_t>(tok) * num_comp_blocks;
    const bool row_aligned16 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    const int32_t start = chunk_id * chunk_size;
    const int32_t end = min(hist_end, start + chunk_size);
    const int32_t num_iters = (chunk_size + 256 * 4 - 1) / (256 * 4);

    auto to_bin = [&](float x) -> uint32_t {
      int32_t b = __float2int_rd((x - gmin) * inv_range);
      return static_cast<uint32_t>(max(0, min(255, b)));
    };
    auto emit_elem = [&](int32_t idx, bool valid, uint32_t b) {
      const uint32_t m_above =
          __ballot_sync(0xFFFFFFFFu, valid && (b > thr_bin));
      if (m_above != 0u) {
        uint32_t wbase = 0u;
        if (lane == 0) {
          wbase = atomicAdd(&idx_scratch[sb + 263],
                            static_cast<uint32_t>(__popc(m_above)));
        }
        wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
        if (valid && (b > thr_bin)) {
          const uint32_t pos =
              wbase + static_cast<uint32_t>(__popc(m_above & lane_lt_mask));
          if (pos < count_above)
            out[pos] = idx;
        }
      }
      const int need_eq_lane = (*static_cast<const volatile uint32_t *>(
                                    &idx_scratch[sb + 264]) < eq_need)
                                   ? 1
                                   : 0;
      if (__shfl_sync(0xFFFFFFFFu, need_eq_lane, 0)) {
        const uint32_t m_eq =
            __ballot_sync(0xFFFFFFFFu, valid && (b == thr_bin));
        if (m_eq != 0u) {
          uint32_t wbase = 0u;
          if (lane == 0) {
            wbase = atomicAdd(&idx_scratch[sb + 264],
                              static_cast<uint32_t>(__popc(m_eq)));
          }
          wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
          if (valid && (b == thr_bin)) {
            const uint32_t epos =
                wbase + static_cast<uint32_t>(__popc(m_eq & lane_lt_mask));
            if (epos < eq_need)
              out[count_above + epos] = idx;
          }
        }
      }
    };

    for (int32_t it = 0; it < num_iters; ++it) {
      const int32_t base = start + ((it * 256 + tid) << 2);
      uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
      if (base + 3 < end) {
        const float4 v = ld_f4_safe(row + base, row_aligned16);
        b0 = to_bin(v.x);
        b1 = to_bin(v.y);
        b2 = to_bin(v.z);
        b3 = to_bin(v.w);
      } else {
        if (base + 0 < end)
          b0 = to_bin(__ldg(row + base + 0));
        if (base + 1 < end)
          b1 = to_bin(__ldg(row + base + 1));
        if (base + 2 < end)
          b2 = to_bin(__ldg(row + base + 2));
      }
      emit_elem(base + 0, base + 0 < end, b0);
      emit_elem(base + 1, base + 1 < end, b1);
      emit_elem(base + 2, base + 2 < end, b2);
      emit_elem(base + 3, base + 3 < end, b3);
    }
  }

  if (chunk_id == 0) {
    for (int32_t i = tid; i < keep_local; i += 256) {
      out[hist_k + i] = hist_end + i;
    }
  }

  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const uint32_t done = atomicAdd(&idx_scratch[sb + 265], 1u) + 1u;
    if (static_cast<int32_t>(done) == num_chunks) {
      idx_scratch[sb + 263] = 0u;
      idx_scratch[sb + 264] = 0u;
      idx_scratch[sb + 265] = 0u;
    }
  }
}

// Register-Resident 1-Read-Pass Histogram Top-K Block Selector:
//   - kMaxVec4 = 4  (<= 32K ctx,  <= 8192 blocks): 16 floats/thread in regs!
//   - kMaxVec4 = 16 (<= 128K ctx, <= 32768 blocks): 64 floats/thread in regs!
//   - kMaxVec4 = 0  (> 128K ctx): streaming float4 fallback.
//   - 16-way private per-warp SMEM histogram (0 inter-warp atomic contention!),
//     parallel 2-sync 256-bin suffix scan, and single-pass warp-ballot collect!
template <int32_t kMaxVec4>
__global__ void __launch_bounds__(512, 1) indexer_topk_hist_kernel(
    const float *__restrict__ scores, int32_t *__restrict__ selected_out,
    int32_t num_comp_blocks, int32_t top_k_blocks, int32_t local_keep_blocks,
    const int32_t *__restrict__ d_kv_len_before = nullptr,
    int32_t num_tokens = 0, SparseAttnBatchDesc batch = {}) {
  constexpr int32_t kThreads = 512;
  constexpr int32_t kWarps = 16;

  if (batch.batch_size > 1) {
    const int32_t b_slot = static_cast<int32_t>(blockIdx.y);
    if (d_kv_len_before != nullptr) {
      d_kv_len_before = d_kv_len_before + b_slot;
    } else {
      num_comp_blocks = batch.num_comp_blocks[b_slot];
    }
    scores += static_cast<size_t>(b_slot) * batch.score_row_stride;
    selected_out +=
        static_cast<size_t>(b_slot * static_cast<int32_t>(gridDim.x)) *
        top_k_blocks;
  }
  if (d_kv_len_before != nullptr) {
    num_comp_blocks = ((*d_kv_len_before + num_tokens) + 3) / 4;
  }

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..511
  const int32_t warp = tid >> 5;                         // 0..15
  const int32_t lane = tid & 31;                         // 0..31
  const uint32_t lane_lt_mask = (1u << lane) - 1u;

  const float *row = scores + static_cast<size_t>(tok) * num_comp_blocks;
  const bool row_aligned16 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
  int32_t *out = selected_out + static_cast<size_t>(tok) * top_k_blocks;

  if (num_comp_blocks <= top_k_blocks) {
    for (int32_t i = tid; i < top_k_blocks; i += kThreads) {
      out[i] = (i < num_comp_blocks) ? i : -1;
    }
    return;
  }

  const int32_t keep_local = min(local_keep_blocks, top_k_blocks);
  const int32_t hist_end = num_comp_blocks - keep_local;
  const int32_t hist_k = top_k_blocks - keep_local;

  if (hist_k <= 0) {
    for (int32_t i = tid; i < keep_local; i += kThreads) {
      out[i] = hist_end + i;
    }
    return;
  }

  // Private per-warp histogram (16 x 257 uint32 = 16.06 KB, 0 bank conflicts!).
  __shared__ uint32_t s_hist[kWarps][257];
  __shared__ uint32_t s_tot[256];
  __shared__ uint32_t s_wsum[8];
  __shared__ uint32_t s_woff[8];
  __shared__ float s_min[kWarps];
  __shared__ float s_max[kWarps];
  __shared__ int32_t s_thr_bin;
  __shared__ uint32_t s_count_above;
  __shared__ uint32_t s_above_cnt;
  __shared__ uint32_t s_eq_cnt;

  // Zero private histograms while we issue Pass 1 loads!
  for (int32_t i = tid; i < kWarps * 256; i += kThreads) {
    s_hist[i >> 8][i & 255] = 0u;
  }

  // 1. Pass 1: Coalesced float4 read + min/max (kept in registers if
  // kMaxVec4>0!)
  float lmin = FLT_MAX;
  float lmax = -FLT_MAX;
  float4 reg_v[(kMaxVec4 > 0) ? kMaxVec4 : 1];

  if constexpr (kMaxVec4 > 0) {
#pragma unroll
    for (int32_t k = 0; k < kMaxVec4; ++k) {
      const int32_t base = (k * kThreads + tid) << 2;
      if (base + 3 < hist_end) {
        const float4 v = ld_f4_safe(row + base, row_aligned16);
        reg_v[k] = v;
        lmin = fminf(lmin, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
        lmax = fmaxf(lmax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
      } else if (base < hist_end) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        v.x = __ldg(row + base);
        lmin = fminf(lmin, v.x);
        lmax = fmaxf(lmax, v.x);
        if (base + 1 < hist_end) {
          v.y = __ldg(row + base + 1);
          lmin = fminf(lmin, v.y);
          lmax = fmaxf(lmax, v.y);
        }
        if (base + 2 < hist_end) {
          v.z = __ldg(row + base + 2);
          lmin = fminf(lmin, v.z);
          lmax = fmaxf(lmax, v.z);
        }
        reg_v[k] = v;
      }
    }
  } else {
    const int32_t vec_end = hist_end >> 2;
    for (int32_t vi = tid; vi < vec_end; vi += kThreads) {
      const float4 v = ld_f4_safe(row + (vi << 2), row_aligned16);
      lmin = fminf(lmin, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
      lmax = fmaxf(lmax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    for (int32_t i = (vec_end << 2) + tid; i < hist_end; i += kThreads) {
      const float v = __ldg(row + i);
      lmin = fminf(lmin, v);
      lmax = fmaxf(lmax, v);
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, offset));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, offset));
  }
  if (lane == 0) {
    s_min[warp] = lmin;
    s_max[warp] = lmax;
  }
  __syncthreads();

  if (warp == 0) {
    float vmin = (lane < kWarps) ? s_min[lane] : FLT_MAX;
    float vmax = (lane < kWarps) ? s_max[lane] : -FLT_MAX;
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
      vmin = fminf(vmin, __shfl_xor_sync(0xFFFFFFFFu, vmin, offset));
      vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, offset));
    }
    if (lane == 0) {
      s_min[0] = vmin;
      s_max[0] = vmax;
    }
  }
  __syncthreads();

  const float gmin = s_min[0];
  const float gmax = s_max[0];
  if (gmax - gmin <= 1e-8f) {
    for (int32_t i = tid; i < hist_k; i += kThreads)
      out[i] = i;
    for (int32_t i = tid; i < keep_local; i += kThreads)
      out[hist_k + i] = hist_end + i;
    return;
  }
  const float inv_range = 255.0f / (gmax - gmin);

  // 2. Pass 2: Build 16-way private per-warp SMEM histogram (ZERO global reads
  //    when kMaxVec4 > 0; packs 4x uint8 bins per uint32 for Pass 3!).
  uint32_t reg_bins[(kMaxVec4 > 0) ? kMaxVec4 : 1];
  auto to_bin = [&](float x) -> uint32_t {
    int32_t b = __float2int_rd((x - gmin) * inv_range);
    return static_cast<uint32_t>(max(0, min(255, b)));
  };

  if constexpr (kMaxVec4 > 0) {
#pragma unroll
    for (int32_t k = 0; k < kMaxVec4; ++k) {
      const int32_t base = (k * kThreads + tid) << 2;
      if (base + 3 < hist_end) {
        const uint32_t b0 = to_bin(reg_v[k].x);
        const uint32_t b1 = to_bin(reg_v[k].y);
        const uint32_t b2 = to_bin(reg_v[k].z);
        const uint32_t b3 = to_bin(reg_v[k].w);
        reg_bins[k] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        atomicAdd(&s_hist[warp][b0], 1u);
        atomicAdd(&s_hist[warp][b1], 1u);
        atomicAdd(&s_hist[warp][b2], 1u);
        atomicAdd(&s_hist[warp][b3], 1u);
      } else if (base < hist_end) {
        uint32_t packed = 0u;
        const uint32_t b0 = to_bin(reg_v[k].x);
        packed |= b0;
        atomicAdd(&s_hist[warp][b0], 1u);
        if (base + 1 < hist_end) {
          const uint32_t b1 = to_bin(reg_v[k].y);
          packed |= (b1 << 8);
          atomicAdd(&s_hist[warp][b1], 1u);
        }
        if (base + 2 < hist_end) {
          const uint32_t b2 = to_bin(reg_v[k].z);
          packed |= (b2 << 16);
          atomicAdd(&s_hist[warp][b2], 1u);
        }
        reg_bins[k] = packed;
      } else {
        reg_bins[k] = 0u;
      }
    }
  } else {
    const int32_t vec_end = hist_end >> 2;
    for (int32_t vi = tid; vi < vec_end; vi += kThreads) {
      const float4 v = ld_f4_safe(row + (vi << 2), row_aligned16);
      atomicAdd(&s_hist[warp][to_bin(v.x)], 1u);
      atomicAdd(&s_hist[warp][to_bin(v.y)], 1u);
      atomicAdd(&s_hist[warp][to_bin(v.z)], 1u);
      atomicAdd(&s_hist[warp][to_bin(v.w)], 1u);
    }
    for (int32_t i = (vec_end << 2) + tid; i < hist_end; i += kThreads) {
      atomicAdd(&s_hist[warp][to_bin(__ldg(row + i))], 1u);
    }
  }
  __syncthreads();

  // 3. Reduce 16 per-warp histograms + parallel 256-bin suffix scan (255 -> 0)
  //    in 2 warp-scans (~60 cycles, ZERO serial 256-step loop!).
  uint32_t bin_val = 0u;
  uint32_t warp_scan = 0u;
  if (tid < 256) {
    const int32_t rev_b = 255 - tid;
    uint32_t sum = 0u;
#pragma unroll
    for (int32_t w = 0; w < kWarps; ++w) {
      sum += s_hist[w][rev_b];
    }
    s_tot[rev_b] = sum;
    bin_val = sum;
    warp_scan = sum;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, warp_scan, offset);
      if (lane >= offset)
        warp_scan += n;
    }
    if (lane == 31)
      s_wsum[warp] = warp_scan;
  }
  __syncthreads();

  if (warp == 0 && lane < 8) {
    uint32_t ws = s_wsum[lane];
    uint32_t incl = ws;
#pragma unroll
    for (int offset = 1; offset < 8; offset <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFu, incl, offset, 8);
      if (lane >= offset)
        incl += n;
    }
    s_woff[lane] = incl - ws;
  }
  if (tid == 0) {
    s_above_cnt = 0u;
    s_eq_cnt = 0u;
  }
  __syncthreads();

  if (tid < 256) {
    const uint32_t cum = warp_scan + s_woff[warp];
    const uint32_t prev_cum = cum - bin_val;
    if (prev_cum < static_cast<uint32_t>(hist_k) &&
        cum >= static_cast<uint32_t>(hist_k)) {
      s_thr_bin = 255 - tid;
      s_count_above = prev_cum;
    }
  }
  __syncthreads();

  const uint32_t thr_bin = static_cast<uint32_t>(s_thr_bin);
  const uint32_t count_above = s_count_above;
  const uint32_t eq_need = static_cast<uint32_t>(hist_k) - count_above;

  // 4. Single-pass warp-ballot collect (ONLY 1 atomic/warp, 0 global reads
  //    when kMaxVec4 > 0!).
  auto emit_elem = [&](int32_t idx, bool valid, uint32_t b) {
    const uint32_t m_above = __ballot_sync(0xFFFFFFFFu, valid && (b > thr_bin));
    if (m_above != 0u) {
      uint32_t wbase = 0u;
      if (lane == 0) {
        wbase = atomicAdd(&s_above_cnt, static_cast<uint32_t>(__popc(m_above)));
      }
      wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
      if (valid && (b > thr_bin)) {
        const uint32_t pos =
            wbase + static_cast<uint32_t>(__popc(m_above & lane_lt_mask));
        if (pos < count_above)
          out[pos] = idx;
      }
    }
    const int need_eq_lane =
        (*static_cast<const volatile uint32_t *>(&s_eq_cnt) < eq_need) ? 1 : 0;
    if (__shfl_sync(0xFFFFFFFFu, need_eq_lane, 0)) {
      const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, valid && (b == thr_bin));
      if (m_eq != 0u) {
        uint32_t wbase = 0u;
        if (lane == 0) {
          wbase = atomicAdd(&s_eq_cnt, static_cast<uint32_t>(__popc(m_eq)));
        }
        wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
        if (valid && (b == thr_bin)) {
          const uint32_t epos =
              wbase + static_cast<uint32_t>(__popc(m_eq & lane_lt_mask));
          if (epos < eq_need)
            out[count_above + epos] = idx;
        }
      }
    }
  };

  if constexpr (kMaxVec4 > 0) {
#pragma unroll
    for (int32_t k = 0; k < kMaxVec4; ++k) {
      const int32_t base = (k * kThreads + tid) << 2;
      const uint32_t packed = reg_bins[k];
      emit_elem(base + 0, base + 0 < hist_end, packed & 0xFFu);
      emit_elem(base + 1, base + 1 < hist_end, (packed >> 8) & 0xFFu);
      emit_elem(base + 2, base + 2 < hist_end, (packed >> 16) & 0xFFu);
      emit_elem(base + 3, base + 3 < hist_end, (packed >> 24) & 0xFFu);
    }
  } else {
    const int32_t num_iters = (hist_end + kThreads * 4 - 1) / (kThreads * 4);
    for (int32_t it = 0; it < num_iters; ++it) {
      const int32_t base = (it * kThreads + tid) << 2;
      uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
      if (base + 3 < hist_end) {
        const float4 v = ld_f4_safe(row + base, row_aligned16);
        b0 = to_bin(v.x);
        b1 = to_bin(v.y);
        b2 = to_bin(v.z);
        b3 = to_bin(v.w);
      } else {
        if (base + 0 < hist_end)
          b0 = to_bin(__ldg(row + base + 0));
        if (base + 1 < hist_end)
          b1 = to_bin(__ldg(row + base + 1));
        if (base + 2 < hist_end)
          b2 = to_bin(__ldg(row + base + 2));
      }
      emit_elem(base + 0, base + 0 < hist_end, b0);
      emit_elem(base + 1, base + 1 < hist_end, b1);
      emit_elem(base + 2, base + 2 < hist_end, b2);
      emit_elem(base + 3, base + 3 < hist_end, b3);
    }
  }

  // 5. Append guaranteed recent local_keep_blocks.
  for (int32_t i = tid; i < keep_local; i += kThreads) {
    out[hist_k + i] = hist_end + i;
  }
}

// ============================================================================
// Stage 3A: Unified Dual-INT8 Tensor Core Split-KV FlashDecoding & Batched
//           MTP Verify (sm_86 mma.m16n8k32.s32.s8, 238 TOPS!)
//   - Tile: Bc = 32 KV tokens (2 pages = 8 compressed blocks), D = 256.
//   - Block: kMTiles * 128 threads (kMTiles = 1..4 -> 4..16 warps, 4 D-warps
//     per 16 Q-rows).
//   - Dense Decode (T=1): kMTiles=1 (8 Q-heads packed into 1 M=16 TC tile).
//   - Dense Verify (T=2..8): kMTiles=(T*8+15)/16 -> loads KV cache ONCE for
//     ALL T verify tokens (up to 8x DRAM savings + 16x faster TC compute!!).
//   - Sparse Decode/Verify: IsSparse=true, kMTiles=1 (per-token Top-K blocks).
//   - Normalized FP16 split_o + multi-SM Combine/Gate/Atomic-Last-CTA Quant!
// ============================================================================
template <bool IsSparse, bool PerTokenGrid, int32_t kMTiles,
          bool HasHostUva = false>
__global__ void __launch_bounds__(kMTiles * 128, (kMTiles <= 2) ? 2 : 1)
    int8_kv_flash_decode_tc_split_kernel(
        const int8_t *__restrict__ q_i8, const float *__restrict__ q_scales,
        const int8_t *__restrict__ k_cache, const float *__restrict__ k_scales,
        const int8_t *__restrict__ v_cache, const float *__restrict__ v_scales,
        const int32_t *__restrict__ page_table,
        const int32_t *__restrict__ selected_blocks,
        int32_t num_selected_blocks, int32_t kv_len, int32_t num_tokens,
        int32_t num_splits, int32_t H_q, int32_t H_kv, float sm_scale,
        __half *__restrict__ split_o_f16, float *__restrict__ split_m,
        float *__restrict__ split_l,
        const int32_t *__restrict__ d_kv_len_before = nullptr,
        const uint8_t *__restrict__ host_kv_uva = nullptr,
        size_t host_page_stride = 0, SparseAttnBatchDesc batch = {}) {
  constexpr int32_t kBr = kMTiles * 16;
  constexpr int32_t kBc = 32;
  constexpr int32_t kD = 256;
  constexpr int32_t kThreads = kMTiles * 128;
  constexpr float kLog2e = 1.4426950408889634074f;

  if constexpr (!PerTokenGrid) {
    if (batch.batch_size > 1) {
      const int32_t b_slot = static_cast<int32_t>(blockIdx.y);
      page_table = batch.page_tables[b_slot];
      if (d_kv_len_before != nullptr) {
        d_kv_len_before = d_kv_len_before + b_slot;
      } else {
        kv_len = batch.kv_lens[b_slot];
      }
      q_i8 += static_cast<size_t>(b_slot * num_tokens) * H_q * kD;
      q_scales += static_cast<size_t>(b_slot * num_tokens) * H_q;
      if constexpr (IsSparse) {
        selected_blocks += static_cast<size_t>(b_slot) * num_selected_blocks;
      }
      split_o_f16 +=
          static_cast<size_t>(b_slot * num_tokens) * H_q * num_splits * kD;
      split_m += static_cast<size_t>(b_slot * num_tokens) * H_q * num_splits;
      split_l += static_cast<size_t>(b_slot * num_tokens) * H_q * num_splits;
    }
  }

  if (d_kv_len_before != nullptr) {
    kv_len = *d_kv_len_before + num_tokens;
  }

  const int32_t split_id = static_cast<int32_t>(blockIdx.x);
  const int32_t tok_base = PerTokenGrid ? static_cast<int32_t>(blockIdx.y) : 0;
  const int32_t h_kv = static_cast<int32_t>(blockIdx.z);
  const int32_t num_q_rows = PerTokenGrid ? 8 : (num_tokens * 8);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t warp_m = warp_id >> 2; // 0 .. kMTiles-1
  const int32_t warp_d = warp_id & 3;  // 0..3 (8 K-cols / 64 D-cols)
  const int32_t lane = tid & 31;
  const int32_t group_id = lane >> 2; // 0..7
  const int32_t tid_g = lane & 3;     // 0..3

  const int32_t total_items = IsSparse ? (num_selected_blocks * 4) : kv_len;
  const int32_t total_tiles = (total_items + kBc - 1) / kBc;
  const int32_t tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
  const int32_t tile_begin = split_id * tiles_per_split;
  const int32_t tile_end = min(total_tiles, tile_begin + tiles_per_split);

  if (tile_begin >= tile_end) {
    if (tid < num_q_rows) {
      const int32_t t = tok_base + (tid >> 3);
      const int32_t h = h_kv * 8 + (tid & 7);
      const size_t sp =
          (static_cast<size_t>(t) * H_q + h) * num_splits + split_id;
      split_m[sp] = -FLT_MAX;
      split_l[sp] = 0.0f;
    }
    return;
  }

  // Compact SMEM (22..36 KB):
  //   s_Q   : kBr * 256 B (swizzle c ^ (r & 7))
  //   s_K   :  32 * 256 B (swizzle c ^ (r & 7))
  //   s_V_T : 256 *  32 B (swizzle c ^ ((d>>2)&1) ^ ((d>>6)&1))
  //   s_P   : kBr *  32 B (swizzle c ^ ((r>>2)&1))
  __shared__ alignas(16) int8_t s_Q[kBr * kD];
  __shared__ alignas(16) int8_t s_K[kBc * kD];
  __shared__ alignas(16) int8_t s_V_T[kD * kBc];
  __shared__ alignas(16) int8_t s_P[kBr * kBc];
  __shared__ float s_qsc[kBr];
  __shared__ float s_ksc[kBc];
  __shared__ float s_vsc[kBc];
  __shared__ int32_t s_pos[kBc];
  __shared__ float s_m_q[kBr][4];
  __shared__ float s_l_q[kBr][4];
  __shared__ float s_pmax_q[kBr][4];
  __shared__ float s_m[kBr];
  __shared__ float s_l[kBr];

  const uint32_t sQ_u32 = smem_u32(s_Q);
  const uint32_t sK_u32 = smem_u32(s_K);
  const uint32_t sVT_u32 = smem_u32(s_V_T);
  const uint32_t sP_u32 = smem_u32(s_P);

  // 1. Async-load Q_i8 [num_q_rows, 256] into XOR-swizzled s_Q (DO NOT wait
  //    yet -- overlap Q cp.async.cg with tile_begin K + V loads!).
  for (int32_t idx = tid; idx < kBr * (kD / 16); idx += kThreads) {
    const int32_t r = idx >> 4;
    const int32_t c = idx & 15;
    const int32_t sw_c = c ^ (r & 7);
    if (r < num_q_rows) {
      const int32_t t = tok_base + (r >> 3);
      const int32_t h = h_kv * 8 + (r & 7);
      cp_async_cg_16(sQ_u32 + static_cast<uint32_t>(r * kD + (sw_c << 4)),
                     q_i8 + (static_cast<size_t>(t) * H_q + h) * kD + (c << 4));
    } else {
      *reinterpret_cast<uint4 *>(s_Q + r * kD + (sw_c << 4)) =
          make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (tid < kBr) {
    if (tid < num_q_rows) {
      const int32_t t = tok_base + (tid >> 3);
      const int32_t h = h_kv * 8 + (tid & 7);
      s_qsc[tid] = __ldg(q_scales + static_cast<size_t>(t) * H_q + h) *
                   (sm_scale * kLog2e);
    } else {
      s_qsc[tid] = 0.0f;
    }
    s_m[tid] = -FLT_MAX;
    s_l[tid] = 0.0f;
  }

  // Helper: populate s_pos[0..31] for `tile`.
  auto issue_k_tile = [&](int32_t tile) {
    const int32_t item_base = tile * kBc;
    if (tid < kBc) {
      int32_t tp = -1;
      if constexpr (IsSparse) {
        const int32_t item = item_base + tid;
        const int32_t sb_idx = item >> 2;
        if (sb_idx < num_selected_blocks) {
          const int32_t comp_blk = __ldg(
              selected_blocks +
              static_cast<size_t>(tok_base) * num_selected_blocks + sb_idx);
          if (comp_blk >= 0) {
            const int32_t p = (comp_blk << 2) + (item & 3);
            if (p < kv_len)
              tp = p;
          }
        }
      } else {
        const int32_t p = item_base + tid;
        if (p < kv_len)
          tp = p;
      }
      s_pos[tid] = tp;
    }
  };

  if (tile_begin < tile_end) {
    issue_k_tile(tile_begin);
  }
  if constexpr (IsSparse) {
    // Only sync s_pos for sparse indirection; Q cp.async stays in flight!
    __syncthreads();
  }

  float o_acc[8][4];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    o_acc[ni][0] = 0.0f;
    o_acc[ni][1] = 0.0f;
    o_acc[ni][2] = 0.0f;
    o_acc[ni][3] = 0.0f;
  }

  const int32_t rm = warp_m * 16;
  const int32_t cn = warp_d * 8;
  const int32_t dn = warp_d * 64;
  const int32_t r0 = rm + group_id;
  const int32_t r1 = r0 + 8;

  const int32_t causal_end0 = kv_len - num_tokens + 1 + tok_base + (r0 >> 3);
  const int32_t causal_end1 = kv_len - num_tokens + 1 + tok_base + (r1 >> 3);

  const int32_t ar_q = rm + (lane & 15);
  const int32_t a_lane_c = lane >> 4;
  const int32_t br_q = cn + (lane & 7);
  const int32_t b_lane_c_x2 = (lane >> 3) & 1;

  const int32_t b_lane_r = ((lane >> 4) << 3) | (lane & 7);
  const int32_t b_lane_c = (lane >> 3) & 1;
  const uint32_t sP_a_addr =
      sP_u32 +
      static_cast<uint32_t>(ar_q * kBc + ((a_lane_c ^ ((ar_q >> 2) & 1)) << 4));

  const int32_t v_tok_chunk = (tid >> 6) & 1; // 0..1
  const int32_t v_dim_half = (tid >> 5) & 1;  // 0..1
  const int32_t v_tok_word = (tid >> 3) & 3;  // 0..3
  const int32_t v_dg = tid & 7;               // 0..7
  const int32_t v_tok_base = (v_tok_chunk << 4) + (v_tok_word << 2);
  const int32_t v_d_start = (v_dim_half << 7) + (v_dg << 4);
  const int32_t v_q_lane = v_dg & 3;

  const int32_t p_chunk = warp_d >> 1;
  const int32_t p_sub8 = (warp_d & 1) << 3;
  const bool p_even_t = (tid_g & 1) == 0;
  const int32_t p_in_c = p_sub8 + ((tid_g & 2) << 1);
  const int32_t p_sw0 = p_chunk ^ ((r0 >> 2) & 1);
  const int32_t p_sw1 = p_chunk ^ ((r1 >> 2) & 1);

  for (int32_t tile = tile_begin; tile < tile_end; ++tile) {
    // 2. Load K_i8[32, 256] (via cp.async.cg) AND V_i8[32, 256] concurrently
    //    (and on tile == tile_begin, concurrently with Q cp.async.cg!).
    for (int32_t idx = tid; idx < kBc * (kD / 16); idx += kThreads) {
      const int32_t r = idx >> 4;
      const int32_t c = idx & 15;
      const int32_t sw_c = c ^ (r & 7);
      const int32_t tp =
          IsSparse ? s_pos[r]
                   : ((tile * kBc + r < kv_len) ? (tile * kBc + r) : -1);
      if (tp >= 0) {
        const int32_t phys_page = __ldg(page_table + (tp >> 4));
        const int32_t page_off = tp & 15;
        if constexpr (HasHostUva) {
          if (phys_page < 0) {
            const size_t hp = static_cast<size_t>(-(phys_page + 1));
            const uint8_t *hpage = host_kv_uva + hp * host_page_stride;
            const size_t kv_pg_bytes =
                static_cast<size_t>(H_kv) * kKvPageSize * kD;
            const size_t sc_pg_bytes =
                static_cast<size_t>(H_kv) * kKvPageSize * sizeof(float);
            const size_t local_row =
                static_cast<size_t>(h_kv) * kKvPageSize + page_off;
            uint4 kv;
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(kv.x), "=r"(kv.y), "=r"(kv.z), "=r"(kv.w)
                         : "l"(hpage + local_row * kD + (c << 4)));
            *reinterpret_cast<uint4 *>(s_K + r * kD + (sw_c << 4)) = kv;
            if (c == 0) {
              const float *h_ks =
                  reinterpret_cast<const float *>(hpage + 2 * kv_pg_bytes);
              const float *h_vs = reinterpret_cast<const float *>(
                  hpage + 2 * kv_pg_bytes + sc_pg_bytes);
              s_ksc[r] = __ldg(h_ks + local_row);
              s_vsc[r] = __ldg(h_vs + local_row);
            }
          } else {
            const size_t sc_idx =
                (static_cast<size_t>(phys_page) * H_kv + h_kv) * kKvPageSize +
                page_off;
            cp_async_cg_16(sK_u32 + static_cast<uint32_t>(r * kD + (sw_c << 4)),
                           k_cache + sc_idx * kD + (c << 4));
            if (c == 0) {
              s_ksc[r] = __ldg(k_scales + sc_idx);
              s_vsc[r] = __ldg(v_scales + sc_idx);
            }
          }
        } else {
          const size_t sc_idx =
              (static_cast<size_t>(phys_page) * H_kv + h_kv) * kKvPageSize +
              page_off;
          cp_async_cg_16(sK_u32 + static_cast<uint32_t>(r * kD + (sw_c << 4)),
                         k_cache + sc_idx * kD + (c << 4));
          if (c == 0) {
            s_ksc[r] = __ldg(k_scales + sc_idx);
            s_vsc[r] = __ldg(v_scales + sc_idx);
          }
        }
      } else {
        *reinterpret_cast<uint4 *>(s_K + r * kD + (sw_c << 4)) =
            make_uint4(0u, 0u, 0u, 0u);
        if (c == 0) {
          s_ksc[r] = 0.0f;
          s_vsc[r] = 0.0f;
        }
      }
    }
    cp_async_commit();

    if (tid < 128) {
      uint4 vr[4];
#pragma unroll
      for (int tr = 0; tr < 4; ++tr) {
        const int32_t r = v_tok_base + tr;
        const int32_t tp =
            IsSparse ? s_pos[r]
                     : ((tile * kBc + r < kv_len) ? (tile * kBc + r) : -1);
        if (tp >= 0) {
          const int32_t phys_page = __ldg(page_table + (tp >> 4));
          const int32_t page_off = tp & 15;
          if constexpr (HasHostUva) {
            if (phys_page < 0) {
              const size_t hp = static_cast<size_t>(-(phys_page + 1));
              const uint8_t *hpage = host_kv_uva + hp * host_page_stride;
              const size_t kv_pg_bytes =
                  static_cast<size_t>(H_kv) * kKvPageSize * kD;
              const size_t local_row =
                  static_cast<size_t>(h_kv) * kKvPageSize + page_off;
              asm volatile(
                  "ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                  : "=r"(vr[tr].x), "=r"(vr[tr].y), "=r"(vr[tr].z),
                    "=r"(vr[tr].w)
                  : "l"(hpage + kv_pg_bytes + local_row * kD + v_d_start));
            } else {
              const size_t sc_idx =
                  (static_cast<size_t>(phys_page) * H_kv + h_kv) * kKvPageSize +
                  page_off;
              vr[tr] = __ldg(reinterpret_cast<const uint4 *>(
                  v_cache + sc_idx * kD + v_d_start));
            }
          } else {
            const size_t sc_idx =
                (static_cast<size_t>(phys_page) * H_kv + h_kv) * kKvPageSize +
                page_off;
            vr[tr] = __ldg(reinterpret_cast<const uint4 *>(
                v_cache + sc_idx * kD + v_d_start));
          }
        } else {
          vr[tr] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      auto store_vt_quad = [&](int32_t d_base, uint32_t w0, uint32_t w1,
                               uint32_t w2, uint32_t w3) {
        uint32_t c0, c1, c2, c3;
        transpose_4x4_s8(w0, w1, w2, w3, c0, c1, c2, c3);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int32_t q = v_q_lane ^ s;
          const int32_t d = d_base + q;
          const int32_t sw_c = v_tok_chunk ^ ((d >> 2) & 1) ^ ((d >> 6) & 1);
          *reinterpret_cast<uint32_t *>(s_V_T + d * kBc + (sw_c << 4) +
                                        (v_tok_word << 2)) =
              select_u32_4(q, c0, c1, c2, c3);
        }
      };
      store_vt_quad(v_d_start + 0, vr[0].x, vr[1].x, vr[2].x, vr[3].x);
      store_vt_quad(v_d_start + 4, vr[0].y, vr[1].y, vr[2].y, vr[3].y);
      store_vt_quad(v_d_start + 8, vr[0].z, vr[1].z, vr[2].z, vr[3].z);
      store_vt_quad(v_d_start + 12, vr[0].w, vr[1].w, vr[2].w, vr[3].w);
    }
    cp_async_wait<0>();
    __syncthreads(); // Q, s_K, s_V_T, s_qsc, s_m, s_l, s_pos ALL ready!

    // 3. INT8 Tensor Core QK^T: ONLY 8 MMAs per warp (16 Q-rows x 8 K-cols)!
    int32_t acc_s[4] = {0, 0, 0, 0};
#pragma unroll
    for (int k_step = 0; k_step < 8; ++k_step) {
      const int32_t c_base = k_step << 1;
      uint32_t a_frag[4], b_frag[2];
      ldmatrix_x4_attn(
          a_frag,
          sQ_u32 + static_cast<uint32_t>(
                       ar_q * kD + (((c_base | a_lane_c) ^ (ar_q & 7)) << 4)));
      ldmatrix_x2_attn(
          b_frag, sK_u32 + static_cast<uint32_t>(
                               br_q * kD +
                               (((c_base | b_lane_c_x2) ^ (br_q & 7)) << 4)));
      mma_m16n8k32_s32_s8(acc_s, a_frag, b_frag, acc_s);
    }

    // 4. Online Softmax across 4 warp_d warps (32 KV tokens).
    const float qsc0 = s_qsc[r0];
    const float qsc1 = s_qsc[r1];
    const int32_t c0 = cn + (tid_g << 1);
    const int32_t c1 = c0 + 1;
    const int32_t pos0 = s_pos[c0];
    const int32_t pos1 = s_pos[c1];
    const float ks0 = s_ksc[c0];
    const float ks1 = s_ksc[c1];

    const bool v00 = (r0 < num_q_rows && pos0 >= 0 && pos0 < causal_end0);
    const bool v01 = (r0 < num_q_rows && pos1 >= 0 && pos1 < causal_end0);
    const bool v10 = (r1 < num_q_rows && pos0 >= 0 && pos0 < causal_end1);
    const bool v11 = (r1 < num_q_rows && pos1 >= 0 && pos1 < causal_end1);

    float s00 = v00 ? (static_cast<float>(acc_s[0]) * (qsc0 * ks0)) : -FLT_MAX;
    float s01 = v01 ? (static_cast<float>(acc_s[1]) * (qsc0 * ks1)) : -FLT_MAX;
    float s10 = v10 ? (static_cast<float>(acc_s[2]) * (qsc1 * ks0)) : -FLT_MAX;
    float s11 = v11 ? (static_cast<float>(acc_s[3]) * (qsc1 * ks1)) : -FLT_MAX;

    float m0_q = fmaxf(s00, s01);
    float m1_q = fmaxf(s10, s11);
    m0_q = fmaxf(m0_q, __shfl_xor_sync(0xFFFFFFFFu, m0_q, 2, 4));
    m0_q = fmaxf(m0_q, __shfl_xor_sync(0xFFFFFFFFu, m0_q, 1, 4));
    m1_q = fmaxf(m1_q, __shfl_xor_sync(0xFFFFFFFFu, m1_q, 2, 4));
    m1_q = fmaxf(m1_q, __shfl_xor_sync(0xFFFFFFFFu, m1_q, 1, 4));
    if (tid_g == 0) {
      s_m_q[r0][warp_d] = m0_q;
      s_m_q[r1][warp_d] = m1_q;
    }
    __syncthreads();

    const float m_prev0 = s_m[r0];
    const float m_prev1 = s_m[r1];
    const float m_tile0 = fmaxf(fmaxf(s_m_q[r0][0], s_m_q[r0][1]),
                                fmaxf(s_m_q[r0][2], s_m_q[r0][3]));
    const float m_tile1 = fmaxf(fmaxf(s_m_q[r1][0], s_m_q[r1][1]),
                                fmaxf(s_m_q[r1][2], s_m_q[r1][3]));
    const float m_new0 = fmaxf(m_prev0, m_tile0);
    const float m_new1 = fmaxf(m_prev1, m_tile1);
    const float alpha0 = (m_new0 > -FLT_MAX * 0.5f && s_l[r0] > 0.0f)
                             ? exp2f(m_prev0 - m_new0)
                             : 0.0f;
    const float alpha1 = (m_new1 > -FLT_MAX * 0.5f && s_l[r1] > 0.0f)
                             ? exp2f(m_prev1 - m_new1)
                             : 0.0f;

    const float p00 = v00 ? exp2f(s00 - m_new0) : 0.0f;
    const float p01 = v01 ? exp2f(s01 - m_new0) : 0.0f;
    const float p10 = v10 ? exp2f(s10 - m_new1) : 0.0f;
    const float p11 = v11 ? exp2f(s11 - m_new1) : 0.0f;

    const float vs0 = s_vsc[c0];
    const float vs1 = s_vsc[c1];
    const float pv00 = p00 * vs0;
    const float pv01 = p01 * vs1;
    const float pv10 = p10 * vs0;
    const float pv11 = p11 * vs1;

    float l0_q = p00 + p01;
    float l1_q = p10 + p11;
    float pm0_q = fmaxf(pv00, pv01);
    float pm1_q = fmaxf(pv10, pv11);
    l0_q += __shfl_xor_sync(0xFFFFFFFFu, l0_q, 2, 4);
    l0_q += __shfl_xor_sync(0xFFFFFFFFu, l0_q, 1, 4);
    l1_q += __shfl_xor_sync(0xFFFFFFFFu, l1_q, 2, 4);
    l1_q += __shfl_xor_sync(0xFFFFFFFFu, l1_q, 1, 4);
    pm0_q = fmaxf(pm0_q, __shfl_xor_sync(0xFFFFFFFFu, pm0_q, 2, 4));
    pm0_q = fmaxf(pm0_q, __shfl_xor_sync(0xFFFFFFFFu, pm0_q, 1, 4));
    pm1_q = fmaxf(pm1_q, __shfl_xor_sync(0xFFFFFFFFu, pm1_q, 2, 4));
    pm1_q = fmaxf(pm1_q, __shfl_xor_sync(0xFFFFFFFFu, pm1_q, 1, 4));
    if (tid_g == 0) {
      s_l_q[r0][warp_d] = l0_q;
      s_l_q[r1][warp_d] = l1_q;
      s_pmax_q[r0][warp_d] = pm0_q;
      s_pmax_q[r1][warp_d] = pm1_q;
    }
    __syncthreads();

    // 5. Quantize P_scaled -> int8 [0, 127] into s_P[kBr, 32]!
    const float pmax0 = fmaxf(fmaxf(s_pmax_q[r0][0], s_pmax_q[r0][1]),
                              fmaxf(s_pmax_q[r0][2], s_pmax_q[r0][3]));
    const float pmax1 = fmaxf(fmaxf(s_pmax_q[r1][0], s_pmax_q[r1][1]),
                              fmaxf(s_pmax_q[r1][2], s_pmax_q[r1][3]));
    const float inv_pm0 = (pmax0 > 1e-12f) ? (127.0f / pmax0) : 0.0f;
    const float inv_pm1 = (pmax1 > 1e-12f) ? (127.0f / pmax1) : 0.0f;
    const float psc0 = pmax0 * (1.0f / 127.0f);
    const float psc1 = pmax1 * (1.0f / 127.0f);

    if (warp_d == 0 && tid_g == 0) {
      s_m[r0] = m_new0;
      s_m[r1] = m_new1;
      s_l[r0] = s_l[r0] * alpha0 + s_l_q[r0][0] + s_l_q[r0][1] + s_l_q[r0][2] +
                s_l_q[r0][3];
      s_l[r1] = s_l[r1] * alpha1 + s_l_q[r1][0] + s_l_q[r1][1] + s_l_q[r1][2] +
                s_l_q[r1][3];
    }

    const uint32_t q0_16 =
        static_cast<uint32_t>(min(127, __float2int_rn(pv00 * inv_pm0))) |
        (static_cast<uint32_t>(min(127, __float2int_rn(pv01 * inv_pm0))) << 8);
    const uint32_t q1_16 =
        static_cast<uint32_t>(min(127, __float2int_rn(pv10 * inv_pm1))) |
        (static_cast<uint32_t>(min(127, __float2int_rn(pv11 * inv_pm1))) << 8);
    const uint32_t o0_16 = __shfl_xor_sync(0xFFFFFFFFu, q0_16, 1, 4);
    const uint32_t o1_16 = __shfl_xor_sync(0xFFFFFFFFu, q1_16, 1, 4);
    if (p_even_t) {
      *reinterpret_cast<uint32_t *>(s_P + r0 * kBc + (p_sw0 << 4) + p_in_c) =
          q0_16 | (o0_16 << 16);
      *reinterpret_cast<uint32_t *>(s_P + r1 * kBc + (p_sw1 << 4) + p_in_c) =
          q1_16 | (o1_16 << 16);
    }

    // Prepare next tile's positions while s_P syncs.
    if (tile + 1 < tile_end) {
      issue_k_tile(tile + 1);
    }
    __syncthreads(); // s_P ready!

    // 6. INT8 Tensor Core P @ V: ONLY 8 MMAs per warp (16x32 @ 32x64)!
    uint32_t pa[4];
    ldmatrix_x4_attn(pa, sP_a_addr);

#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int32_t br = dn + np * 16 + b_lane_r;
      const int32_t sw_b = b_lane_c ^ ((br >> 2) & 1) ^ ((br >> 6) & 1);
      uint32_t vb[4];
      ldmatrix_x4_attn(vb,
                       sVT_u32 + static_cast<uint32_t>(br * kBc + (sw_b << 4)));
      int32_t d0[4] = {0, 0, 0, 0};
      int32_t d1[4] = {0, 0, 0, 0};
      const uint32_t b0[2] = {vb[0], vb[1]};
      const uint32_t b1[2] = {vb[2], vb[3]};
      mma_m16n8k32_s32_s8(d0, pa, b0, d0);
      mma_m16n8k32_s32_s8(d1, pa, b1, d1);

      const int p0 = np * 2;
      const int p1 = p0 + 1;
      o_acc[p0][0] =
          fmaf(static_cast<float>(d0[0]), psc0, o_acc[p0][0] * alpha0);
      o_acc[p0][1] =
          fmaf(static_cast<float>(d0[1]), psc0, o_acc[p0][1] * alpha0);
      o_acc[p0][2] =
          fmaf(static_cast<float>(d0[2]), psc1, o_acc[p0][2] * alpha1);
      o_acc[p0][3] =
          fmaf(static_cast<float>(d0[3]), psc1, o_acc[p0][3] * alpha1);
      o_acc[p1][0] =
          fmaf(static_cast<float>(d1[0]), psc0, o_acc[p1][0] * alpha0);
      o_acc[p1][1] =
          fmaf(static_cast<float>(d1[1]), psc0, o_acc[p1][1] * alpha0);
      o_acc[p1][2] =
          fmaf(static_cast<float>(d1[2]), psc1, o_acc[p1][2] * alpha1);
      o_acc[p1][3] =
          fmaf(static_cast<float>(d1[3]), psc1, o_acc[p1][3] * alpha1);
    }
    __syncthreads();
  }

  // 7. Epilogue: write normalized FP16 split_o + FP32 m/l (base-2)!
  const float l0 = (r0 < num_q_rows) ? s_l[r0] : 0.0f;
  const float l1 = (r1 < num_q_rows) ? s_l[r1] : 0.0f;
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

  if (r0 < num_q_rows) {
    const int32_t t0 = tok_base + (r0 >> 3);
    const int32_t h0 = h_kv * 8 + (r0 & 7);
    const size_t sp0 =
        (static_cast<size_t>(t0) * H_q + h0) * num_splits + split_id;
    if (warp_d == 0 && tid_g == 0) {
      split_m[sp0] = s_m[r0];
      split_l[sp0] = l0;
    }
    __half *dst0 = split_o_f16 + sp0 * kD;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int32_t col = dn + ni * 8 + (tid_g << 1);
      *reinterpret_cast<__half2 *>(dst0 + col) =
          __floats2half2_rn(o_acc[ni][0] * inv_l0, o_acc[ni][1] * inv_l0);
    }
  }
  if (r1 < num_q_rows) {
    const int32_t t1 = tok_base + (r1 >> 3);
    const int32_t h1 = h_kv * 8 + (r1 & 7);
    const size_t sp1 =
        (static_cast<size_t>(t1) * H_q + h1) * num_splits + split_id;
    if (warp_d == 0 && tid_g == 0) {
      split_m[sp1] = s_m[r1];
      split_l[sp1] = l1;
    }
    __half *dst1 = split_o_f16 + sp1 * kD;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int32_t col = dn + ni * 8 + (tid_g << 1);
      *reinterpret_cast<__half2 *>(dst1 + col) =
          __floats2half2_rn(o_acc[ni][2] * inv_l1, o_acc[ni][3] * inv_l1);
    }
  }
}

// High-Parallelism Multi-SM Split-KV Combine + Fused Sigmoid Output Gate +
// Optional Atomic-Last-CTA Dynamic INT8 Quantization (zero extra launch!):
//   Grid: (num_tokens, H_q) -> 8 SMs for T=1, 48 SMs for T=6!
//   Block: 256 threads (8 warps per Q head -> full L2 bandwidth!).
__global__ void __launch_bounds__(256, 4)
    int8_kv_flash_decode_combine_multi_sm_kernel(
        const __half *__restrict__ split_o_f16,
        const float *__restrict__ split_m, const float *__restrict__ split_l,
        const __nv_bfloat16 *__restrict__ q_gate,
        __nv_bfloat16 *__restrict__ bf16_dst, int8_t *__restrict__ out_int8,
        float *__restrict__ out_scales, uint32_t *__restrict__ combine_sync,
        int32_t num_splits, int32_t H_q, int32_t gate_stride) {
  constexpr int32_t kD = 256;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255
  const int32_t warp = tid >> 5;                         // 0..7
  const int32_t lane = tid & 31;                         // 0..31

  const size_t head_base = (static_cast<size_t>(tok) * H_q + h) * num_splits;

  float m_w = -FLT_MAX;
  for (int32_t s = warp; s < num_splits; s += 8) {
    m_w = fmaxf(m_w, __ldg(split_m + head_base + s));
  }

  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][kD + 4]; // Padded to avoid bank conflicts!
  __shared__ float s_red[8];
  __shared__ int32_t s_is_last;

  if (lane == 0)
    s_m[warp] = m_w;
  __syncthreads();

  float m_global = -FLT_MAX;
#pragma unroll
  for (int w = 0; w < 8; ++w)
    m_global = fmaxf(m_global, s_m[w]);

  float l_w = 0.0f;
  float o_w[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t s = warp; s < num_splits; s += 8) {
    const float ls = __ldg(split_l + head_base + s);
    if (ls <= 0.0f)
      continue;
    const float w = ls * exp2f(__ldg(split_m + head_base + s) - m_global);
    l_w += w;
    const uint4 u4 = __ldg(reinterpret_cast<const uint4 *>(
        split_o_f16 + (head_base + s) * kD + (lane << 3)));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u4.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u4.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&u4.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&u4.w));
    o_w[0] = fmaf(f0.x, w, o_w[0]);
    o_w[1] = fmaf(f0.y, w, o_w[1]);
    o_w[2] = fmaf(f1.x, w, o_w[2]);
    o_w[3] = fmaf(f1.y, w, o_w[3]);
    o_w[4] = fmaf(f2.x, w, o_w[4]);
    o_w[5] = fmaf(f2.y, w, o_w[5]);
    o_w[6] = fmaf(f3.x, w, o_w[6]);
    o_w[7] = fmaf(f3.y, w, o_w[7]);
  }

  if (lane == 0)
    s_l[warp] = l_w;
  *reinterpret_cast<float4 *>(&s_o[warp][(lane << 3) + 0]) =
      make_float4(o_w[0], o_w[1], o_w[2], o_w[3]);
  *reinterpret_cast<float4 *>(&s_o[warp][(lane << 3) + 4]) =
      make_float4(o_w[4], o_w[5], o_w[6], o_w[7]);
  __syncthreads();

  float l_total = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w)
    l_total += s_l[w];
  const float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;

  float sum = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w)
    sum += s_o[w][tid];
  float val = sum * inv_l;

  const size_t out_idx = (static_cast<size_t>(tok) * H_q + h) * kD + tid;
  if (q_gate != nullptr) {
    const size_t g_idx = static_cast<size_t>(tok) * gate_stride +
                         static_cast<size_t>(h) * kD + tid;
    val *= sigmoid_f32(__bfloat162float(q_gate[g_idx]));
  }
  bf16_dst[out_idx] = __float2bfloat16(val);

  // Fused Atomic-Last-CTA per-token INT8 quantization (zero extra launch!).
  if (out_int8 != nullptr && out_scales != nullptr && combine_sync != nullptr) {
    float mx = fabsf(val);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
    if (lane == 0)
      s_red[warp] = mx;
    // Flush ALL 256 threads' bf16_dst stores to L2 before signaling completion!
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      float hmax = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w)
        hmax = fmaxf(hmax, s_red[w]);
      // Non-negative IEEE-754 float bit-order == numeric order!
      atomicMax(&combine_sync[tok * 2 + 0], __float_as_uint(hmax));
      __threadfence();
      const uint32_t done = atomicAdd(&combine_sync[tok * 2 + 1], 1u) + 1u;
      s_is_last = (static_cast<int32_t>(done) == H_q) ? 1 : 0;
      if (s_is_last) {
        const float gmax =
            __uint_as_float(ld_global_cg_u32(&combine_sync[tok * 2 + 0]));
        s_red[0] = gmax;
        combine_sync[tok * 2 + 0] = 0u;
        combine_sync[tok * 2 + 1] = 0u;
        out_scales[tok] = (gmax > 1e-8f) ? (gmax / 127.0f) : 1.0f;
      }
    }
    __syncthreads();

    if (s_is_last) {
      const float gmax = s_red[0];
      const float inv_scale = (gmax > 1e-8f) ? (127.0f / gmax) : 0.0f;
      const int32_t hidden = H_q * kD;
      const size_t tok_base = static_cast<size_t>(tok) * hidden;
      for (int32_t base = tid << 3; base < hidden; base += 256 * 8) {
        const uint4 bf_u4 = ld_global_cg_u4(bf16_dst + tok_base + base);
        const __nv_bfloat162 b0 =
            *reinterpret_cast<const __nv_bfloat162 *>(&bf_u4.x);
        const __nv_bfloat162 b1 =
            *reinterpret_cast<const __nv_bfloat162 *>(&bf_u4.y);
        const __nv_bfloat162 b2 =
            *reinterpret_cast<const __nv_bfloat162 *>(&bf_u4.z);
        const __nv_bfloat162 b3 =
            *reinterpret_cast<const __nv_bfloat162 *>(&bf_u4.w);
        int8_t q8[8];
        q8[0] = static_cast<int8_t>(
            max(-127,
                min(127, __float2int_rn(__bfloat162float(b0.x) * inv_scale))));
        q8[1] = static_cast<int8_t>(
            max(-127,
                min(127, __float2int_rn(__bfloat162float(b0.y) * inv_scale))));
        q8[2] = static_cast<int8_t>(
            max(-127,
                min(127, __float2int_rn(__bfloat162float(b1.x) * inv_scale))));
        q8[3] = static_cast<int8_t>(
            max(-127,
                min(127, __float2int_rn(__bfloat162float(b1.y) * inv_scale))));
        q8[4] = static_cast<int8_t>(
            max(-127,
                min(127, __float2int_rn(__bfloat162float(b2.x) * inv_scale))));
        q8[5] = static_cast<int8_t>(
            max(-127,
                min(127, __float2int_rn(__bfloat162float(b2.y) * inv_scale))));
        q8[6] = static_cast<int8_t>(
            max(-127,
                min(127, __float2int_rn(__bfloat162float(b3.x) * inv_scale))));
        q8[7] = static_cast<int8_t>(
            max(-127,
                min(127, __float2int_rn(__bfloat162float(b3.y) * inv_scale))));
        *reinterpret_cast<uint2 *>(out_int8 + tok_base + base) =
            *reinterpret_cast<const uint2 *>(q8);
      }
    }
  }
}

// ============================================================================
// Stage 3B: Dual-INT8 Tensor Core Causal FlashAttention-2 Prefill (SageAttn)
//   - BOTH QK^T AND PV run on sm_86 mma.m16n8k32.s32.s8 (238 TOPS peak!!).
//   - Tile: Br = 64, Bc = 128, D = 256, 512 threads (16 warps = 4 M x 4 Col).
//   - 16 active warps/SM (33.3% occupancy = 4 warps/SMSP), 0 register spills
//     (o_acc = only 32 regs/thread!), 0 SMEM bank conflicts across s_Q, s_K,
//     s_V_T (128B row swizzle c ^ (d&7) ^ ((d>>4)&7), zero SEL!), and s_P,
//     cp.async.cg K prefetch overlapped with Softmax+PV, 4x less FP32 O-update
//     overhead per KV token, and LPT causal block scheduling!
// ============================================================================
struct SparsePageHitTargets {
  uint32_t *counts[4] = {nullptr, nullptr, nullptr, nullptr};
  int32_t capacity = 0;
  int32_t batch_size = 1;
};

__global__ void
record_sparse_page_hits_kernel(const int32_t *__restrict__ selected_blocks,
                               int32_t top_k_blocks,
                               SparsePageHitTargets targets) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= targets.batch_size)
    return;
  uint32_t *dst = targets.counts[b];
  if (dst == nullptr)
    return;
  const int32_t *sel = selected_blocks + static_cast<size_t>(b) * top_k_blocks;
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < top_k_blocks;
       i += static_cast<int32_t>(blockDim.x)) {
    const int32_t blk = sel[i];
    if (blk >= 0) {
      const int32_t lp = blk >> 2;
      if (lp < targets.capacity) {
        atomicAdd(dst + lp, 1u);
      }
    }
  }
}

// Gathers one contiguous KV strip (`strip_pages` pages) from hybrid GPU+Host
// UVA KV cache into GPU HBM staging memory ONCE over PCIe so all prefill Q-tile
// and GQA Q-head CTAs read the strip from HBM/L2 instead of repeating uncached
// PCIe loads. Grid = (strip_pages, H_kv), Block = 256.
__global__ void gather_hybrid_kv_strip_kernel(
    const int8_t *__restrict__ k_cache, const float *__restrict__ k_scales,
    const int8_t *__restrict__ v_cache, const float *__restrict__ v_scales,
    const uint8_t *__restrict__ host_kv_uva, size_t host_page_stride,
    const int32_t *__restrict__ page_table, int32_t strip_start_page,
    int32_t H_kv, int8_t *__restrict__ stage_k, float *__restrict__ stage_ks,
    int8_t *__restrict__ stage_v, float *__restrict__ stage_vs) {
  constexpr int32_t kD = 256;
  const int32_t local_p = static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255

  const int32_t raw_p = __ldg(page_table + strip_start_page + local_p);
  const size_t dst_row_base =
      (static_cast<size_t>(local_p) * H_kv + h_kv) * kKvPageSize;
  auto *dst_k = reinterpret_cast<uint4 *>(stage_k + dst_row_base * kD);
  auto *dst_v = reinterpret_cast<uint4 *>(stage_v + dst_row_base * kD);

  if (raw_p < 0) {
    const size_t hp = static_cast<size_t>(-(raw_p + 1));
    const uint8_t *hpage = host_kv_uva + hp * host_page_stride;
    const size_t kv_pg_bytes = static_cast<size_t>(H_kv) * kKvPageSize * kD;
    const size_t sc_pg_bytes =
        static_cast<size_t>(H_kv) * kKvPageSize * sizeof(float);
    const size_t src_row_base = static_cast<size_t>(h_kv) * kKvPageSize;
    const auto *src_k =
        reinterpret_cast<const uint4 *>(hpage + src_row_base * kD);
    const auto *src_v = reinterpret_cast<const uint4 *>(hpage + kv_pg_bytes +
                                                        src_row_base * kD);
    uint4 kv_val, vv_val;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(kv_val.x), "=r"(kv_val.y), "=r"(kv_val.z),
                   "=r"(kv_val.w)
                 : "l"(src_k + tid));
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(vv_val.x), "=r"(vv_val.y), "=r"(vv_val.z),
                   "=r"(vv_val.w)
                 : "l"(src_v + tid));
    dst_k[tid] = kv_val;
    dst_v[tid] = vv_val;
    if (tid < kKvPageSize) {
      const float *h_ks =
          reinterpret_cast<const float *>(hpage + 2 * kv_pg_bytes);
      const float *h_vs = reinterpret_cast<const float *>(
          hpage + 2 * kv_pg_bytes + sc_pg_bytes);
      stage_ks[dst_row_base + tid] = __ldg(h_ks + src_row_base + tid);
      stage_vs[dst_row_base + tid] = __ldg(h_vs + src_row_base + tid);
    }
  } else {
    const size_t src_row_base =
        (static_cast<size_t>(raw_p) * H_kv + h_kv) * kKvPageSize;
    const auto *src_k =
        reinterpret_cast<const uint4 *>(k_cache + src_row_base * kD);
    const auto *src_v =
        reinterpret_cast<const uint4 *>(v_cache + src_row_base * kD);
    dst_k[tid] = __ldg(src_k + tid);
    dst_v[tid] = __ldg(src_v + tid);
    if (tid < kKvPageSize) {
      stage_ks[dst_row_base + tid] = __ldg(k_scales + src_row_base + tid);
      stage_vs[dst_row_base + tid] = __ldg(v_scales + src_row_base + tid);
    }
  }
}

template <bool HasHostUva = false, bool StagedStrip = false>
__global__ void __launch_bounds__(512, 1) int8_kv_prefill_mma_kernel(
    const int8_t *__restrict__ q_i8, const float *__restrict__ q_scales,
    const __nv_bfloat16 *__restrict__ q_gate,
    const int8_t *__restrict__ k_cache, const float *__restrict__ k_scales,
    const int8_t *__restrict__ v_cache, const float *__restrict__ v_scales,
    const int32_t *__restrict__ page_table, int32_t kv_len, int32_t T,
    int32_t H_q, int32_t H_kv, int32_t gate_stride, float sm_scale,
    __nv_bfloat16 *__restrict__ out_bf16,
    const uint8_t *__restrict__ host_kv_uva = nullptr,
    size_t host_page_stride = 0, int32_t strip_kv_start = 0,
    int32_t strip_kv_end = 0, float *__restrict__ o_accum = nullptr,
    float *__restrict__ m_accum = nullptr,
    float *__restrict__ l_accum = nullptr, bool is_first_strip = true,
    bool is_last_strip = true) {
  constexpr int32_t kBr = 64;
  constexpr int32_t kBc = 128;
  constexpr int32_t kD = 256;
  constexpr float kLog2e = 1.4426950408889634074f;

  // LPT scheduling: launch longest (highest q_blk) causal tiles first across
  // all H_q heads to eliminate causal tail imbalance across 68 SMs.
  const int32_t q_head = static_cast<int32_t>(blockIdx.x);
  const int32_t q_blk =
      (static_cast<int32_t>(gridDim.y) - 1) - static_cast<int32_t>(blockIdx.y);
  const int32_t h_kv = q_head / (H_q / H_kv);
  const int32_t q_start = q_blk * kBr;
  const int32_t q_len = min(kBr, T - q_start);
  if (q_len <= 0)
    return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..511
  const int32_t warp_id = tid >> 5;                      // 0..15
  const int32_t warp_m = warp_id >> 2;                   // 0..3 (16 Q rows)
  const int32_t warp_c = warp_id & 3;                    // 0..3 (32 K / 64 D)
  const int32_t lane = tid & 31;
  const int32_t group_id = lane >> 2;
  const int32_t tid_g = lane & 3;

  // Dynamic SMEM (88 KB) + static SMEM (5.75 KB) = 93.75 KB <= 99 KB sm_86 max:
  //   s_Q   : 16 KB [64, 256]  (swizzle c ^ (r & 7))
  //   s_K   : 32 KB [128, 256] (swizzle c ^ (r & 7))
  //   s_V_T : 32 KB [256, 128] (swizzle c ^ (d & 7) ^ ((d >> 4) & 7))
  //   s_P   :  8 KB [64, 128]  (swizzle c ^ (r & 7))
  extern __shared__ uint8_t smem_raw[];
  int8_t *s_Q = reinterpret_cast<int8_t *>(smem_raw);
  int8_t *s_K = s_Q + kBr * kD;
  int8_t *s_V_T = s_K + kBc * kD;
  int8_t *s_P = s_V_T + kD * kBc;

  __shared__ float s_qsc[kBr];
  __shared__ float s_ksc[2][kBc];
  __shared__ float s_vsc[2][kBc];
  __shared__ float s_m_q[kBr][4];
  __shared__ float s_l_q[kBr][4];
  __shared__ float s_pmax_q[kBr][4];
  __shared__ float s_m[kBr];
  __shared__ float s_l[kBr];

  const uint32_t sQ_u32 = smem_u32(s_Q);
  const uint32_t sK_u32 = smem_u32(s_K);
  const uint32_t sVT_u32 = smem_u32(s_V_T);
  const uint32_t sP_u32 = smem_u32(s_P);

  // 1. Async-load Q_i8 [64, 256] into XOR-swizzled s_Q (2 uint4 / thread).
#pragma unroll
  for (int32_t step = 0; step < 2; ++step) {
    const int32_t idx = tid + step * 512;
    const int32_t r = idx >> 4;
    const int32_t c = idx & 15;
    const int32_t sw_c = c ^ (r & 7);
    if (r < q_len) {
      cp_async_cg_16(
          sQ_u32 + static_cast<uint32_t>(r * kD + (sw_c << 4)),
          q_i8 + (static_cast<size_t>(q_start + r) * H_q + q_head) * kD +
              (c << 4));
    } else {
      *reinterpret_cast<uint4 *>(s_Q + r * kD + (sw_c << 4)) =
          make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (tid < kBr) {
    s_qsc[tid] =
        (tid < q_len)
            ? (__ldg(q_scales + static_cast<size_t>(q_start + tid) * H_q +
                     q_head) *
               (sm_scale * kLog2e))
            : 0.0f;
    if constexpr (StagedStrip) {
      if (!is_first_strip && tid < q_len) {
        const size_t ml_off = static_cast<size_t>(q_start + tid) * H_q + q_head;
        s_m[tid] = m_accum[ml_off];
        s_l[tid] = l_accum[ml_off];
      } else {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
      }
    } else {
      s_m[tid] = -FLT_MAX;
      s_l[tid] = 0.0f;
    }
  }

  const int32_t prefix_offset = kv_len - T;
  const int32_t max_kv_pos = prefix_offset + q_start + q_len;
  const int32_t eff_strip_start = StagedStrip ? strip_kv_start : 0;
  const int32_t eff_strip_end =
      StagedStrip ? min(kv_len, strip_kv_end) : kv_len;
  const int32_t strip_total_len = max(0, eff_strip_end - eff_strip_start);
  const int32_t active_kv_len =
      max(0, min(eff_strip_end, max_kv_pos) - eff_strip_start);
  const int32_t num_kv_tiles = (active_kv_len + kBc - 1) / kBc;

  // Helper: issue cp.async.cg prefetch of K_i8[128, 256] + K/V scales
  // (2048 uint4 / 512 threads = 4 uint4/thread), or ld.global.cs for Host UVA
  // cold pages (`phys_page < 0`).
  auto load_k_row = [&](int32_t r, int32_t c, int32_t sw_c, int32_t pos,
                        int32_t sc_buf) {
    if constexpr (StagedStrip) {
      const size_t sc_idx =
          (static_cast<size_t>(pos >> 4) * H_kv + h_kv) * kKvPageSize +
          (pos & 15);
      cp_async_cg_16(sK_u32 + static_cast<uint32_t>(r * kD + (sw_c << 4)),
                     k_cache + sc_idx * kD + (c << 4));
      if (c == 0) {
        s_ksc[sc_buf][r] = __ldg(k_scales + sc_idx);
        s_vsc[sc_buf][r] = __ldg(v_scales + sc_idx);
      }
      return;
    }
    const int32_t phys_page = __ldg(page_table + (pos >> 4));
    const int32_t page_off = pos & 15;
    if constexpr (HasHostUva) {
      if (phys_page < 0) {
        const size_t hp = static_cast<size_t>(-(phys_page + 1));
        const uint8_t *hpage = host_kv_uva + hp * host_page_stride;
        const size_t kv_pg_bytes = static_cast<size_t>(H_kv) * kKvPageSize * kD;
        const size_t sc_pg_bytes =
            static_cast<size_t>(H_kv) * kKvPageSize * sizeof(float);
        const size_t local_row =
            static_cast<size_t>(h_kv) * kKvPageSize + page_off;
        uint4 kv_v;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(kv_v.x), "=r"(kv_v.y), "=r"(kv_v.z), "=r"(kv_v.w)
                     : "l"(hpage + local_row * kD + (c << 4)));
        *reinterpret_cast<uint4 *>(s_K + r * kD + (sw_c << 4)) = kv_v;
        if (c == 0) {
          const float *h_ks =
              reinterpret_cast<const float *>(hpage + 2 * kv_pg_bytes);
          const float *h_vs = reinterpret_cast<const float *>(
              hpage + 2 * kv_pg_bytes + sc_pg_bytes);
          s_ksc[sc_buf][r] = __ldg(h_ks + local_row);
          s_vsc[sc_buf][r] = __ldg(h_vs + local_row);
        }
        return;
      }
    }
    const size_t sc_idx =
        (static_cast<size_t>(phys_page) * H_kv + h_kv) * kKvPageSize + page_off;
    cp_async_cg_16(sK_u32 + static_cast<uint32_t>(r * kD + (sw_c << 4)),
                   k_cache + sc_idx * kD + (c << 4));
    if (c == 0) {
      s_ksc[sc_buf][r] = __ldg(k_scales + sc_idx);
      s_vsc[sc_buf][r] = __ldg(v_scales + sc_idx);
    }
  };

  auto issue_k_tile = [&](int32_t kv_tile, int32_t sc_buf) {
    const int32_t kv_start = kv_tile * kBc;
    const int32_t kv_tile_len = min(kBc, strip_total_len - kv_start);
    if (kv_tile_len == kBc) {
#pragma unroll
      for (int32_t step = 0; step < 4; ++step) {
        const int32_t idx = tid + step * 512;
        const int32_t r = idx >> 4;
        const int32_t c = idx & 15;
        const int32_t sw_c = c ^ (r & 7);
        load_k_row(r, c, sw_c, kv_start + r, sc_buf);
      }
    } else {
#pragma unroll
      for (int32_t step = 0; step < 4; ++step) {
        const int32_t idx = tid + step * 512;
        const int32_t r = idx >> 4;
        const int32_t c = idx & 15;
        const int32_t sw_c = c ^ (r & 7);
        if (r < kv_tile_len) {
          load_k_row(r, c, sw_c, kv_start + r, sc_buf);
        } else {
          *reinterpret_cast<uint4 *>(s_K + r * kD + (sw_c << 4)) =
              make_uint4(0u, 0u, 0u, 0u);
          if (c == 0) {
            s_ksc[sc_buf][r] = 0.0f;
            s_vsc[sc_buf][r] = 0.0f;
          }
        }
      }
    }
    cp_async_commit();
  };

  if (num_kv_tiles > 0) {
    issue_k_tile(0, 0);
  }
  cp_async_wait<0>();
  __syncthreads();

  const int32_t rm = warp_m * 16;
  const int32_t cn = warp_c * 32;
  const int32_t dn = warp_c * 64;
  const int32_t r0 = rm + group_id;
  const int32_t r1 = r0 + 8;

  // Only 32 FP32 registers/thread for O (16 Q rows x 64 D-cols = 8 N-tiles)!
  float o_acc[8][4];
  if constexpr (StagedStrip) {
    if (!is_first_strip) {
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const int32_t col = dn + ni * 8 + (tid_g << 1);
        if (r0 < q_len) {
          const size_t off =
              (static_cast<size_t>(q_start + r0) * H_q + q_head) * kD + col;
          const float2 v01 = *reinterpret_cast<const float2 *>(o_accum + off);
          o_acc[ni][0] = v01.x;
          o_acc[ni][1] = v01.y;
        } else {
          o_acc[ni][0] = 0.0f;
          o_acc[ni][1] = 0.0f;
        }
        if (r1 < q_len) {
          const size_t off =
              (static_cast<size_t>(q_start + r1) * H_q + q_head) * kD + col;
          const float2 v23 = *reinterpret_cast<const float2 *>(o_accum + off);
          o_acc[ni][2] = v23.x;
          o_acc[ni][3] = v23.y;
        } else {
          o_acc[ni][2] = 0.0f;
          o_acc[ni][3] = 0.0f;
        }
      }
    } else {
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        o_acc[ni][0] = 0.0f;
        o_acc[ni][1] = 0.0f;
        o_acc[ni][2] = 0.0f;
        o_acc[ni][3] = 0.0f;
      }
    }
  } else {
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      o_acc[ni][0] = 0.0f;
      o_acc[ni][1] = 0.0f;
      o_acc[ni][2] = 0.0f;
      o_acc[ni][3] = 0.0f;
    }
  }

  const int32_t a_lane_r = lane & 15;
  const int32_t a_lane_c = lane >> 4;
  const int32_t b_lane_r = ((lane >> 4) << 3) | (lane & 7);
  const int32_t b_lane_c = (lane >> 3) & 1;

  // Bank-conflict-free V transpose thread mapping (512 threads = 16 warps):
  //   16 warps = 8 token-chunks(16 tok) x 2 dim-halves(128 dim).
  //   32 lanes/warp = 4 token-words(4 tok) x 8 dim-groups(16 dim).
  //   Global load: 8 consecutive uint4 = 1 exact 128B cache line!
  //   SMEM store: sw_c = tok_chunk ^ (d & 7) ^ ((d >> 4) & 7) -> 0 conflicts,
  //               0 SEL instructions!
  const int32_t v_tok_chunk = warp_id >> 1; // 0..7
  const int32_t v_dim_half = warp_id & 1;   // 0..1
  const int32_t v_tok_word = lane >> 3;     // 0..3
  const int32_t v_dg = lane & 7;            // 0..7
  const int32_t v_tok_base = (v_tok_chunk << 4) + (v_tok_word << 2);
  const int32_t v_d_start = (v_dim_half << 7) + (v_dg << 4);
  const int32_t v_sw_base = v_tok_chunk ^ ((v_d_start >> 4) & 7);

  const float qsc0 = s_qsc[r0];
  const float qsc1 = s_qsc[r1];
  const int32_t q_pos0 = prefix_offset + q_start + r0;
  const int32_t q_pos1 = prefix_offset + q_start + r1;

  const int32_t ar_q = rm + a_lane_r;
  const int32_t br_q0 = cn + b_lane_r;
  const int32_t br_q1 = cn + 16 + b_lane_r;
  const int32_t ar_p = rm + a_lane_r;

  const bool odd_t = (tid_g & 1) != 0;
  const int32_t sP_in_c = (odd_t ? 8 : 0) | ((tid_g & 2) << 1);
  const int32_t sP_row_a = odd_t ? r1 : r0;
  const int32_t sP_row_b = odd_t ? r0 : r1;
  const int32_t sP_rsw = r0 & 7;

  for (int32_t kv_tile = 0; kv_tile < num_kv_tiles; ++kv_tile) {
    const int32_t sc_buf = kv_tile & 1;
    const int32_t next_sc_buf = sc_buf ^ 1;
    const int32_t kv_start = kv_tile * kBc;
    const int32_t global_kv_start = eff_strip_start + kv_start;
    const int32_t kv_tile_len = min(kBc, strip_total_len - kv_start);
    const bool full_unmasked =
        (q_len == kBr) && (kv_tile_len == kBc) &&
        ((global_kv_start + kBc - 1) <= (prefix_offset + q_start));

    // 2. INT8 Tensor Core QK^T: S[16, 32] per warp (32 MMAs/warp, 16 warps/SM).
    int32_t acc_s[4][4] = {
        {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
    for (int k_step = 0; k_step < 8; ++k_step) {
      const int32_t c_base = k_step << 1;
      uint32_t a_frag[4], b01[4], b23[4];
      ldmatrix_x4_attn(
          a_frag,
          sQ_u32 + static_cast<uint32_t>(
                       ar_q * kD + (((c_base | a_lane_c) ^ (ar_q & 7)) << 4)));
      ldmatrix_x4_attn(
          b01, sK_u32 + static_cast<uint32_t>(
                            br_q0 * kD +
                            (((c_base | b_lane_c) ^ (br_q0 & 7)) << 4)));
      ldmatrix_x4_attn(
          b23, sK_u32 + static_cast<uint32_t>(
                            br_q1 * kD +
                            (((c_base | b_lane_c) ^ (br_q1 & 7)) << 4)));

      const uint32_t b0[2] = {b01[0], b01[1]};
      const uint32_t b1[2] = {b01[2], b01[3]};
      const uint32_t b2[2] = {b23[0], b23[1]};
      const uint32_t b3[2] = {b23[2], b23[3]};
      mma_m16n8k32_s32_s8(acc_s[0], a_frag, b0, acc_s[0]);
      mma_m16n8k32_s32_s8(acc_s[1], a_frag, b1, acc_s[1]);
      mma_m16n8k32_s32_s8(acc_s[2], a_frag, b2, acc_s[2]);
      mma_m16n8k32_s32_s8(acc_s[3], a_frag, b3, acc_s[3]);
    }

    // 3. Softmax quarter-tile max + Load & PRMT-transpose V_i8 -> s_V_T!
    float s0[8], s1[8];
    float m0_q = -FLT_MAX, m1_q = -FLT_MAX;
    if (full_unmasked) {
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int32_t c0 = cn + ni * 8 + (tid_g << 1);
        const float ks0 = s_ksc[sc_buf][c0];
        const float ks1 = s_ksc[sc_buf][c0 + 1];
        s0[ni * 2 + 0] = static_cast<float>(acc_s[ni][0]) * (qsc0 * ks0);
        s0[ni * 2 + 1] = static_cast<float>(acc_s[ni][1]) * (qsc0 * ks1);
        s1[ni * 2 + 0] = static_cast<float>(acc_s[ni][2]) * (qsc1 * ks0);
        s1[ni * 2 + 1] = static_cast<float>(acc_s[ni][3]) * (qsc1 * ks1);
        m0_q = fmaxf(m0_q, fmaxf(s0[ni * 2 + 0], s0[ni * 2 + 1]));
        m1_q = fmaxf(m1_q, fmaxf(s1[ni * 2 + 0], s1[ni * 2 + 1]));
      }
    } else {
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int32_t c0 = cn + ni * 8 + (tid_g << 1);
        const int32_t c1 = c0 + 1;
        const float ks0 = s_ksc[sc_buf][c0];
        const float ks1 = s_ksc[sc_buf][c1];
        const bool v00 = (r0 < q_len && c0 < kv_tile_len &&
                          (global_kv_start + c0) <= q_pos0);
        const bool v01 = (r0 < q_len && c1 < kv_tile_len &&
                          (global_kv_start + c1) <= q_pos0);
        const bool v10 = (r1 < q_len && c0 < kv_tile_len &&
                          (global_kv_start + c0) <= q_pos1);
        const bool v11 = (r1 < q_len && c1 < kv_tile_len &&
                          (global_kv_start + c1) <= q_pos1);
        s0[ni * 2 + 0] =
            v00 ? (static_cast<float>(acc_s[ni][0]) * (qsc0 * ks0)) : -FLT_MAX;
        s0[ni * 2 + 1] =
            v01 ? (static_cast<float>(acc_s[ni][1]) * (qsc0 * ks1)) : -FLT_MAX;
        s1[ni * 2 + 0] =
            v10 ? (static_cast<float>(acc_s[ni][2]) * (qsc1 * ks0)) : -FLT_MAX;
        s1[ni * 2 + 1] =
            v11 ? (static_cast<float>(acc_s[ni][3]) * (qsc1 * ks1)) : -FLT_MAX;
        m0_q = fmaxf(m0_q, fmaxf(s0[ni * 2 + 0], s0[ni * 2 + 1]));
        m1_q = fmaxf(m1_q, fmaxf(s1[ni * 2 + 0], s1[ni * 2 + 1]));
      }
    }
    m0_q = fmaxf(m0_q, __shfl_xor_sync(0xFFFFFFFFu, m0_q, 2, 4));
    m0_q = fmaxf(m0_q, __shfl_xor_sync(0xFFFFFFFFu, m0_q, 1, 4));
    m1_q = fmaxf(m1_q, __shfl_xor_sync(0xFFFFFFFFu, m1_q, 2, 4));
    m1_q = fmaxf(m1_q, __shfl_xor_sync(0xFFFFFFFFu, m1_q, 1, 4));
    if (tid_g == 0) {
      s_m_q[r0][warp_c] = m0_q;
      s_m_q[r1][warp_c] = m1_q;
    }

    // Load 4 tokens x 16 dims of V_i8 and PRMT-transpose into 0-conflict s_V_T!
    {
      uint4 vr[4];
      if (full_unmasked) {
        const int32_t pos0 = kv_start + v_tok_base;
        if constexpr (StagedStrip) {
          const size_t sc_base =
              (static_cast<size_t>(pos0 >> 4) * H_kv + h_kv) * kKvPageSize +
              (pos0 & 15);
#pragma unroll
          for (int tr = 0; tr < 4; ++tr) {
            vr[tr] = __ldg(reinterpret_cast<const uint4 *>(
                v_cache + (sc_base + tr) * kD + v_d_start));
          }
        } else {
          const int32_t phys_page = __ldg(page_table + (pos0 >> 4));
          const int32_t page_off = pos0 & 15;
          if constexpr (HasHostUva) {
            if (phys_page < 0) {
              const size_t hp = static_cast<size_t>(-(phys_page + 1));
              const uint8_t *hpage = host_kv_uva + hp * host_page_stride;
              const size_t kv_pg_bytes =
                  static_cast<size_t>(H_kv) * kKvPageSize * kD;
              const size_t local_row =
                  static_cast<size_t>(h_kv) * kKvPageSize + page_off;
#pragma unroll
              for (int tr = 0; tr < 4; ++tr) {
                asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(vr[tr].x), "=r"(vr[tr].y), "=r"(vr[tr].z),
                               "=r"(vr[tr].w)
                             : "l"(hpage + kv_pg_bytes + (local_row + tr) * kD +
                                   v_d_start));
              }
            } else {
              const size_t sc_base =
                  (static_cast<size_t>(phys_page) * H_kv + h_kv) * kKvPageSize +
                  page_off;
#pragma unroll
              for (int tr = 0; tr < 4; ++tr) {
                vr[tr] = __ldg(reinterpret_cast<const uint4 *>(
                    v_cache + (sc_base + tr) * kD + v_d_start));
              }
            }
          } else {
            const size_t sc_base =
                (static_cast<size_t>(phys_page) * H_kv + h_kv) * kKvPageSize +
                page_off;
#pragma unroll
            for (int tr = 0; tr < 4; ++tr) {
              vr[tr] = __ldg(reinterpret_cast<const uint4 *>(
                  v_cache + (sc_base + tr) * kD + v_d_start));
            }
          }
        }
      } else {
#pragma unroll
        for (int tr = 0; tr < 4; ++tr) {
          const int32_t r = v_tok_base + tr;
          if (r < kv_tile_len) {
            const int32_t pos = kv_start + r;
            if constexpr (StagedStrip) {
              const size_t sc_idx =
                  (static_cast<size_t>(pos >> 4) * H_kv + h_kv) * kKvPageSize +
                  (pos & 15);
              vr[tr] = __ldg(reinterpret_cast<const uint4 *>(
                  v_cache + sc_idx * kD + v_d_start));
            } else {
              const int32_t phys_page = __ldg(page_table + (pos >> 4));
              const int32_t page_off = pos & 15;
              if constexpr (HasHostUva) {
                if (phys_page < 0) {
                  const size_t hp = static_cast<size_t>(-(phys_page + 1));
                  const uint8_t *hpage = host_kv_uva + hp * host_page_stride;
                  const size_t kv_pg_bytes =
                      static_cast<size_t>(H_kv) * kKvPageSize * kD;
                  const size_t local_row =
                      static_cast<size_t>(h_kv) * kKvPageSize + page_off;
                  asm volatile(
                      "ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                      : "=r"(vr[tr].x), "=r"(vr[tr].y), "=r"(vr[tr].z),
                        "=r"(vr[tr].w)
                      : "l"(hpage + kv_pg_bytes + local_row * kD + v_d_start));
                } else {
                  const size_t sc_idx =
                      (static_cast<size_t>(phys_page) * H_kv + h_kv) *
                          kKvPageSize +
                      page_off;
                  vr[tr] = __ldg(reinterpret_cast<const uint4 *>(
                      v_cache + sc_idx * kD + v_d_start));
                }
              } else {
                const size_t sc_idx =
                    (static_cast<size_t>(phys_page) * H_kv + h_kv) *
                        kKvPageSize +
                    page_off;
                vr[tr] = __ldg(reinterpret_cast<const uint4 *>(
                    v_cache + sc_idx * kD + v_d_start));
              }
            }
          } else {
            vr[tr] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
      auto store_transposed_quad = [&](int32_t d_base, uint32_t w0, uint32_t w1,
                                       uint32_t w2, uint32_t w3) {
        uint32_t c0, c1, c2, c3;
        transpose_4x4_s8(w0, w1, w2, w3, c0, c1, c2, c3);
        const int32_t d0 = d_base;
        *reinterpret_cast<uint32_t *>(s_V_T + (d0 + 0) * kBc +
                                      ((v_sw_base ^ ((d0 + 0) & 7)) << 4) +
                                      (v_tok_word << 2)) = c0;
        *reinterpret_cast<uint32_t *>(s_V_T + (d0 + 1) * kBc +
                                      ((v_sw_base ^ ((d0 + 1) & 7)) << 4) +
                                      (v_tok_word << 2)) = c1;
        *reinterpret_cast<uint32_t *>(s_V_T + (d0 + 2) * kBc +
                                      ((v_sw_base ^ ((d0 + 2) & 7)) << 4) +
                                      (v_tok_word << 2)) = c2;
        *reinterpret_cast<uint32_t *>(s_V_T + (d0 + 3) * kBc +
                                      ((v_sw_base ^ ((d0 + 3) & 7)) << 4) +
                                      (v_tok_word << 2)) = c3;
      };
      store_transposed_quad(v_d_start + 0, vr[0].x, vr[1].x, vr[2].x, vr[3].x);
      store_transposed_quad(v_d_start + 4, vr[0].y, vr[1].y, vr[2].y, vr[3].y);
      store_transposed_quad(v_d_start + 8, vr[0].z, vr[1].z, vr[2].z, vr[3].z);
      store_transposed_quad(v_d_start + 12, vr[0].w, vr[1].w, vr[2].w, vr[3].w);
    }
    __syncthreads(); // All warps done with s_K! Both s_m_q AND s_V_T ready!

    // 4. Prefetch NEXT tile's K into s_K NOW (100% overlapped with exp2f,
    //    P-quant, and ALL 512 PV Tensor Core MMAs!!).
    if (kv_tile + 1 < num_kv_tiles) {
      issue_k_tile(kv_tile + 1, next_sc_buf);
    }

    // Online exp2f (in-place on s0/s1), l_q, and pmax_q!
    const float m_prev0 = s_m[r0];
    const float m_prev1 = s_m[r1];
    const float m_tile0 = fmaxf(fmaxf(s_m_q[r0][0], s_m_q[r0][1]),
                                fmaxf(s_m_q[r0][2], s_m_q[r0][3]));
    const float m_tile1 = fmaxf(fmaxf(s_m_q[r1][0], s_m_q[r1][1]),
                                fmaxf(s_m_q[r1][2], s_m_q[r1][3]));
    const float m_new0 = fmaxf(m_prev0, m_tile0);
    const float m_new1 = fmaxf(m_prev1, m_tile1);
    const float alpha0 =
        (m_new0 > -FLT_MAX * 0.5f) ? exp2f(m_prev0 - m_new0) : 1.0f;
    const float alpha1 =
        (m_new1 > -FLT_MAX * 0.5f) ? exp2f(m_prev1 - m_new1) : 1.0f;

    float l0_q = 0.0f, l1_q = 0.0f;
    float pmax0_q = 0.0f, pmax1_q = 0.0f;
    if (full_unmasked) {
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int32_t c0 = cn + ni * 8 + (tid_g << 1);
        const float vs0 = s_vsc[sc_buf][c0];
        const float vs1 = s_vsc[sc_buf][c0 + 1];
        const float p00 = exp2f(s0[ni * 2 + 0] - m_new0);
        const float p01 = exp2f(s0[ni * 2 + 1] - m_new0);
        const float p10 = exp2f(s1[ni * 2 + 0] - m_new1);
        const float p11 = exp2f(s1[ni * 2 + 1] - m_new1);
        l0_q += p00 + p01;
        l1_q += p10 + p11;
        s0[ni * 2 + 0] = p00 * vs0;
        s0[ni * 2 + 1] = p01 * vs1;
        s1[ni * 2 + 0] = p10 * vs0;
        s1[ni * 2 + 1] = p11 * vs1;
        pmax0_q = fmaxf(pmax0_q, fmaxf(s0[ni * 2 + 0], s0[ni * 2 + 1]));
        pmax1_q = fmaxf(pmax1_q, fmaxf(s1[ni * 2 + 0], s1[ni * 2 + 1]));
      }
    } else {
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int32_t c0 = cn + ni * 8 + (tid_g << 1);
        const float vs0 = s_vsc[sc_buf][c0];
        const float vs1 = s_vsc[sc_buf][c0 + 1];
        const float p00 = (s0[ni * 2 + 0] > -FLT_MAX * 0.5f)
                              ? exp2f(s0[ni * 2 + 0] - m_new0)
                              : 0.0f;
        const float p01 = (s0[ni * 2 + 1] > -FLT_MAX * 0.5f)
                              ? exp2f(s0[ni * 2 + 1] - m_new0)
                              : 0.0f;
        const float p10 = (s1[ni * 2 + 0] > -FLT_MAX * 0.5f)
                              ? exp2f(s1[ni * 2 + 0] - m_new1)
                              : 0.0f;
        const float p11 = (s1[ni * 2 + 1] > -FLT_MAX * 0.5f)
                              ? exp2f(s1[ni * 2 + 1] - m_new1)
                              : 0.0f;
        l0_q += p00 + p01;
        l1_q += p10 + p11;
        s0[ni * 2 + 0] = p00 * vs0;
        s0[ni * 2 + 1] = p01 * vs1;
        s1[ni * 2 + 0] = p10 * vs0;
        s1[ni * 2 + 1] = p11 * vs1;
        pmax0_q = fmaxf(pmax0_q, fmaxf(s0[ni * 2 + 0], s0[ni * 2 + 1]));
        pmax1_q = fmaxf(pmax1_q, fmaxf(s1[ni * 2 + 0], s1[ni * 2 + 1]));
      }
    }
    l0_q += __shfl_xor_sync(0xFFFFFFFFu, l0_q, 2, 4);
    l0_q += __shfl_xor_sync(0xFFFFFFFFu, l0_q, 1, 4);
    l1_q += __shfl_xor_sync(0xFFFFFFFFu, l1_q, 2, 4);
    l1_q += __shfl_xor_sync(0xFFFFFFFFu, l1_q, 1, 4);
    pmax0_q = fmaxf(pmax0_q, __shfl_xor_sync(0xFFFFFFFFu, pmax0_q, 2, 4));
    pmax0_q = fmaxf(pmax0_q, __shfl_xor_sync(0xFFFFFFFFu, pmax0_q, 1, 4));
    pmax1_q = fmaxf(pmax1_q, __shfl_xor_sync(0xFFFFFFFFu, pmax1_q, 2, 4));
    pmax1_q = fmaxf(pmax1_q, __shfl_xor_sync(0xFFFFFFFFu, pmax1_q, 1, 4));
    if (tid_g == 0) {
      s_l_q[r0][warp_c] = l0_q;
      s_l_q[r1][warp_c] = l1_q;
      s_pmax_q[r0][warp_c] = pmax0_q;
      s_pmax_q[r1][warp_c] = pmax1_q;
    }
    __syncthreads();

    // 5. Quantize P_scaled -> int8 [0, 127] into 0-conflict s_P[64, 128]!
    const float pmax0 = fmaxf(fmaxf(s_pmax_q[r0][0], s_pmax_q[r0][1]),
                              fmaxf(s_pmax_q[r0][2], s_pmax_q[r0][3]));
    const float pmax1 = fmaxf(fmaxf(s_pmax_q[r1][0], s_pmax_q[r1][1]),
                              fmaxf(s_pmax_q[r1][2], s_pmax_q[r1][3]));
    const float inv_pm0 = (pmax0 > 1e-12f) ? (127.0f / pmax0) : 0.0f;
    const float inv_pm1 = (pmax1 > 1e-12f) ? (127.0f / pmax1) : 0.0f;
    const float psc0 = pmax0 * (1.0f / 127.0f);
    const float psc1 = pmax1 * (1.0f / 127.0f);

    if (warp_c == 0 && tid_g == 0) {
      s_m[r0] = m_new0;
      s_m[r1] = m_new1;
      s_l[r0] = s_l[r0] * alpha0 + s_l_q[r0][0] + s_l_q[r0][1] + s_l_q[r0][2] +
                s_l_q[r0][3];
      s_l[r1] = s_l[r1] * alpha1 + s_l_q[r1][0] + s_l_q[r1][1] + s_l_q[r1][2] +
                s_l_q[r1][3];
    }

#pragma unroll
    for (int cp = 0; cp < 2; ++cp) {
      const int32_t ni0 = cp * 2;
      const int32_t ni1 = ni0 + 1;
      const uint32_t p0_lo =
          static_cast<uint32_t>(
              min(127, __float2int_rn(s0[ni0 * 2 + 0] * inv_pm0))) |
          (static_cast<uint32_t>(
               min(127, __float2int_rn(s0[ni0 * 2 + 1] * inv_pm0)))
           << 8);
      const uint32_t p0_hi =
          static_cast<uint32_t>(
              min(127, __float2int_rn(s0[ni1 * 2 + 0] * inv_pm0))) |
          (static_cast<uint32_t>(
               min(127, __float2int_rn(s0[ni1 * 2 + 1] * inv_pm0)))
           << 8);
      const uint32_t p1_lo =
          static_cast<uint32_t>(
              min(127, __float2int_rn(s1[ni0 * 2 + 0] * inv_pm1))) |
          (static_cast<uint32_t>(
               min(127, __float2int_rn(s1[ni0 * 2 + 1] * inv_pm1)))
           << 8);
      const uint32_t p1_hi =
          static_cast<uint32_t>(
              min(127, __float2int_rn(s1[ni1 * 2 + 0] * inv_pm1))) |
          (static_cast<uint32_t>(
               min(127, __float2int_rn(s1[ni1 * 2 + 1] * inv_pm1)))
           << 8);

      const uint32_t o0_lo = __shfl_xor_sync(0xFFFFFFFFu, p0_lo, 1, 4);
      const uint32_t o0_hi = __shfl_xor_sync(0xFFFFFFFFu, p0_hi, 1, 4);
      const uint32_t o1_lo = __shfl_xor_sync(0xFFFFFFFFu, p1_lo, 1, 4);
      const uint32_t o1_hi = __shfl_xor_sync(0xFFFFFFFFu, p1_hi, 1, 4);

      const uint32_t pack_r0 =
          odd_t ? (o0_hi | (p0_hi << 16)) : (p0_lo | (o0_lo << 16));
      const uint32_t pack_r1 =
          odd_t ? (o1_hi | (p1_hi << 16)) : (p1_lo | (o1_lo << 16));

      const int32_t sw = ((cn >> 4) + cp) ^ sP_rsw;
      *reinterpret_cast<uint32_t *>(s_P + sP_row_a * kBc + (sw << 4) +
                                    sP_in_c) = odd_t ? pack_r1 : pack_r0;
      *reinterpret_cast<uint32_t *>(s_P + sP_row_b * kBc + (sw << 4) +
                                    sP_in_c) = odd_t ? pack_r0 : pack_r1;
    }
    __syncthreads(); // s_P ready!

    // 6. INT8 Tensor Core P @ V: O[16, 64] += P_i8[16, 128] @ V_i8[128, 64]!
    //    Accumulate all 4 k=32 chunks in INT32, then 1x FP32 rescale+FMA per
    //    128 KV tokens (4x fewer FP32/I2F ops per token than Bc=64!).
    uint32_t pa0[4], pa1[4], pa2[4], pa3[4];
    ldmatrix_x4_attn(
        pa0, sP_u32 + static_cast<uint32_t>(
                          ar_p * kBc + (((0 | a_lane_c) ^ (ar_p & 7)) << 4)));
    ldmatrix_x4_attn(
        pa1, sP_u32 + static_cast<uint32_t>(
                          ar_p * kBc + (((2 | a_lane_c) ^ (ar_p & 7)) << 4)));
    ldmatrix_x4_attn(
        pa2, sP_u32 + static_cast<uint32_t>(
                          ar_p * kBc + (((4 | a_lane_c) ^ (ar_p & 7)) << 4)));
    ldmatrix_x4_attn(
        pa3, sP_u32 + static_cast<uint32_t>(
                          ar_p * kBc + (((6 | a_lane_c) ^ (ar_p & 7)) << 4)));

#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int32_t br = dn + np * 16 + b_lane_r;
      const int32_t b_sw = (br & 7) ^ ((br >> 4) & 7);
      const int p0 = np * 2;
      const int p1 = p0 + 1;
      int32_t d0[4] = {0, 0, 0, 0};
      int32_t d1[4] = {0, 0, 0, 0};

      uint32_t vb0[4], vb1[4];
      ldmatrix_x4_attn(
          vb0, sVT_u32 + static_cast<uint32_t>(br * kBc +
                                               (((0 | b_lane_c) ^ b_sw) << 4)));
      ldmatrix_x4_attn(
          vb1, sVT_u32 + static_cast<uint32_t>(br * kBc +
                                               (((2 | b_lane_c) ^ b_sw) << 4)));
      // Rescale o_acc[p0..p1] on idle FP32 pipe while ldmatrix is in flight!
      o_acc[p0][0] *= alpha0;
      o_acc[p0][1] *= alpha0;
      o_acc[p0][2] *= alpha1;
      o_acc[p0][3] *= alpha1;
      o_acc[p1][0] *= alpha0;
      o_acc[p1][1] *= alpha0;
      o_acc[p1][2] *= alpha1;
      o_acc[p1][3] *= alpha1;

      {
        const uint32_t b00[2] = {vb0[0], vb0[1]};
        const uint32_t b01[2] = {vb0[2], vb0[3]};
        const uint32_t b10[2] = {vb1[0], vb1[1]};
        const uint32_t b11[2] = {vb1[2], vb1[3]};
        mma_m16n8k32_s32_s8(d0, pa0, b00, d0);
        mma_m16n8k32_s32_s8(d1, pa0, b01, d1);
        mma_m16n8k32_s32_s8(d0, pa1, b10, d0);
        mma_m16n8k32_s32_s8(d1, pa1, b11, d1);
      }

      ldmatrix_x4_attn(
          vb0, sVT_u32 + static_cast<uint32_t>(br * kBc +
                                               (((4 | b_lane_c) ^ b_sw) << 4)));
      ldmatrix_x4_attn(
          vb1, sVT_u32 + static_cast<uint32_t>(br * kBc +
                                               (((6 | b_lane_c) ^ b_sw) << 4)));
      {
        const uint32_t b20[2] = {vb0[0], vb0[1]};
        const uint32_t b21[2] = {vb0[2], vb0[3]};
        const uint32_t b30[2] = {vb1[0], vb1[1]};
        const uint32_t b31[2] = {vb1[2], vb1[3]};
        mma_m16n8k32_s32_s8(d0, pa2, b20, d0);
        mma_m16n8k32_s32_s8(d1, pa2, b21, d1);
        mma_m16n8k32_s32_s8(d0, pa3, b30, d0);
        mma_m16n8k32_s32_s8(d1, pa3, b31, d1);
      }

      o_acc[p0][0] = fmaf(static_cast<float>(d0[0]), psc0, o_acc[p0][0]);
      o_acc[p0][1] = fmaf(static_cast<float>(d0[1]), psc0, o_acc[p0][1]);
      o_acc[p0][2] = fmaf(static_cast<float>(d0[2]), psc1, o_acc[p0][2]);
      o_acc[p0][3] = fmaf(static_cast<float>(d0[3]), psc1, o_acc[p0][3]);
      o_acc[p1][0] = fmaf(static_cast<float>(d1[0]), psc0, o_acc[p1][0]);
      o_acc[p1][1] = fmaf(static_cast<float>(d1[1]), psc0, o_acc[p1][1]);
      o_acc[p1][2] = fmaf(static_cast<float>(d1[2]), psc1, o_acc[p1][2]);
      o_acc[p1][3] = fmaf(static_cast<float>(d1[3]), psc1, o_acc[p1][3]);
    }

    if (kv_tile + 1 < num_kv_tiles) {
      cp_async_wait<0>();
    }
    __syncthreads();
  }

  // 7. Epilogue: save intermediate strip state or normalize O/l + Gate -> BF16!
  if constexpr (StagedStrip) {
    if (!is_last_strip) {
      if (tid < q_len) {
        const size_t ml_off = static_cast<size_t>(q_start + tid) * H_q + q_head;
        m_accum[ml_off] = s_m[tid];
        l_accum[ml_off] = s_l[tid];
      }
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const int32_t col = dn + ni * 8 + (tid_g << 1);
        if (r0 < q_len) {
          const size_t off =
              (static_cast<size_t>(q_start + r0) * H_q + q_head) * kD + col;
          *reinterpret_cast<float2 *>(o_accum + off) =
              make_float2(o_acc[ni][0], o_acc[ni][1]);
        }
        if (r1 < q_len) {
          const size_t off =
              (static_cast<size_t>(q_start + r1) * H_q + q_head) * kD + col;
          *reinterpret_cast<float2 *>(o_accum + off) =
              make_float2(o_acc[ni][2], o_acc[ni][3]);
        }
      }
      return;
    }
  }
  const float inv_l0 = (r0 < q_len && s_l[r0] > 0.0f) ? (1.0f / s_l[r0]) : 0.0f;
  const float inv_l1 = (r1 < q_len && s_l[r1] > 0.0f) ? (1.0f / s_l[r1]) : 0.0f;
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    const int32_t col = dn + ni * 8 + (tid_g << 1);
    if (r0 < q_len) {
      const size_t off =
          (static_cast<size_t>(q_start + r0) * H_q + q_head) * kD + col;
      float v0 = o_acc[ni][0] * inv_l0;
      float v1 = o_acc[ni][1] * inv_l0;
      if (q_gate != nullptr) {
        const size_t g_off = static_cast<size_t>(q_start + r0) * gate_stride +
                             static_cast<size_t>(q_head) * kD + col;
        const __nv_bfloat162 g2 =
            *reinterpret_cast<const __nv_bfloat162 *>(q_gate + g_off);
        v0 *= sigmoid_f32(__bfloat162float(g2.x));
        v1 *= sigmoid_f32(__bfloat162float(g2.y));
      }
      *reinterpret_cast<__nv_bfloat162 *>(out_bf16 + off) =
          __floats2bfloat162_rn(v0, v1);
    }
    if (r1 < q_len) {
      const size_t off =
          (static_cast<size_t>(q_start + r1) * H_q + q_head) * kD + col;
      float v2 = o_acc[ni][2] * inv_l1;
      float v3 = o_acc[ni][3] * inv_l1;
      if (q_gate != nullptr) {
        const size_t g_off = static_cast<size_t>(q_start + r1) * gate_stride +
                             static_cast<size_t>(q_head) * kD + col;
        const __nv_bfloat162 g2 =
            *reinterpret_cast<const __nv_bfloat162 *>(q_gate + g_off);
        v2 *= sigmoid_f32(__bfloat162float(g2.x));
        v3 *= sigmoid_f32(__bfloat162float(g2.y));
      }
      *reinterpret_cast<__nv_bfloat162 *>(out_bf16 + off) =
          __floats2bfloat162_rn(v2, v3);
    }
  }
}

} // namespace

Status
Sm86Qwen4Backend::launch_qknorm_mrope_kv_append(const AppendArgs &a,
                                                cudaStream_t stream) const {
  if (a.num_tokens <= 0)
    return Status::ok();
  if (a.kv == nullptr || a.cfg == nullptr) {
    return Status::invalid_arg("SparseAttnAppendArgs missing kv or cfg");
  }
  const auto &cfg = *a.cfg;
  const auto &kv = *a.kv;
  if (cfg.head_dim != 256 || cfg.rotary_dim != 64) {
    return Status::invalid_arg(
        "SparseAttn sm_86 requires head_dim=256, rotary=64");
  }
  const int32_t eff_hq = a.kv_only ? 0 : cfg.num_q_heads;
  const int32_t eff_pos_stride =
      (a.pos_stride > 0) ? a.pos_stride : a.num_tokens;
  dim3 grid(static_cast<unsigned int>(a.num_tokens),
            static_cast<unsigned int>(eff_hq + 2 * cfg.num_kv_heads));
  const int32_t q_stride = (cfg.q_row_stride > 0)
                               ? cfg.q_row_stride
                               : (cfg.num_q_heads * cfg.head_dim);
  const int32_t kv_stride = (cfg.kv_row_stride > 0)
                                ? cfg.kv_row_stride
                                : (cfg.num_kv_heads * cfg.head_dim);
  qknorm_mrope_int8_kv_append_kernel<<<grid, 256, 0, stream>>>(
      a.q_in, a.k_in, a.v_in, a.q_norm_w, a.k_norm_w, a.pos_ids, a.slot_mapping,
      a.q_quant_out, a.q_scales_out, kv.k_cache, kv.k_scales, kv.v_cache,
      kv.v_scales, a.num_tokens, eff_pos_stride, a.pos_offset, eff_hq,
      cfg.num_kv_heads, q_stride, kv_stride, cfg.rotary_dim,
      cfg.mrope_section[0], cfg.mrope_section[1], cfg.mrope_section[2],
      cfg.rope_theta, cfg.rms_norm_eps, cfg.rms_weight_offset,
      a.d_valid_accept);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status Sm86Qwen4Backend::launch_indexer_topk_blocks(const IdxTopKArgs &a,
                                                    cudaStream_t stream) const {
  if (a.num_tokens <= 0 || a.num_comp_blocks <= 0)
    return Status::ok();
  if (a.ws == nullptr || a.cfg == nullptr) {
    return Status::invalid_arg("IndexerTopKArgs missing ws or cfg");
  }
  auto &ws = *a.ws;
  const auto &cfg = *a.cfg;
  if (cfg.indexer_n_heads != 4 || cfg.indexer_head_dim != 128) {
    return Status::invalid_arg("Indexer sm_86 requires 4 heads x 128 dim");
  }
  if (a.num_comp_blocks > ws.max_comp_blocks) {
    return Status::invalid_arg("num_comp_blocks exceeds workspace capacity");
  }

  const bool shared_union = a.shared_across_tokens && (a.num_tokens > 1);
  const int32_t out_rows = shared_union ? 1 : a.num_tokens;
  const int32_t keep_local = std::min(a.local_keep_blocks, a.top_k_blocks);
  const int32_t hist_end = std::max(0, a.num_comp_blocks - keep_local);
  const int32_t hist_k = std::max(0, a.top_k_blocks - keep_local);
  const bool use_multi_sm =
      (a.d_kv_len_before == nullptr && ws.idx_scratch != nullptr &&
       a.num_comp_blocks > a.top_k_blocks && hist_k > 0 && hist_end > 8192);

  uint32_t *score_scratch = use_multi_sm ? ws.idx_scratch : nullptr;
  if (a.num_tokens <= 8 && a.num_tokens >= 2) {
    const int32_t tc_blocks = (a.num_comp_blocks + 63) / 64;
    if (shared_union) {
      if (a.num_tokens <= 4) {
        indexer_score_tc_kernel<true, 1><<<tc_blocks, 128, 0, stream>>>(
            a.q_idx_quant, a.q_idx_scales, a.q_idx_w, a.k_comp_quant,
            a.k_comp_scale, ws.idx_scores, score_scratch, a.num_tokens,
            a.num_comp_blocks, hist_end, a.d_kv_len_before, keep_local,
            a.page_table, {}, a.gpu_kv_pages);
      } else {
        indexer_score_tc_kernel<true, 2><<<tc_blocks, 128, 0, stream>>>(
            a.q_idx_quant, a.q_idx_scales, a.q_idx_w, a.k_comp_quant,
            a.k_comp_scale, ws.idx_scores, score_scratch, a.num_tokens,
            a.num_comp_blocks, hist_end, a.d_kv_len_before, keep_local,
            a.page_table, {}, a.gpu_kv_pages);
      }
    } else {
      if (a.num_tokens <= 4) {
        indexer_score_tc_kernel<false, 1><<<tc_blocks, 128, 0, stream>>>(
            a.q_idx_quant, a.q_idx_scales, a.q_idx_w, a.k_comp_quant,
            a.k_comp_scale, ws.idx_scores, score_scratch, a.num_tokens,
            a.num_comp_blocks, hist_end, a.d_kv_len_before, keep_local,
            a.page_table, {}, a.gpu_kv_pages);
      } else {
        indexer_score_tc_kernel<false, 2><<<tc_blocks, 128, 0, stream>>>(
            a.q_idx_quant, a.q_idx_scales, a.q_idx_w, a.k_comp_quant,
            a.k_comp_scale, ws.idx_scores, score_scratch, a.num_tokens,
            a.num_comp_blocks, hist_end, a.d_kv_len_before, keep_local,
            a.page_table, {}, a.gpu_kv_pages);
      }
    }
  } else {
    const int32_t sblocks = (a.num_comp_blocks + 31) / 32;
    if (shared_union) {
      indexer_score_kernel<true><<<sblocks, 256, 0, stream>>>(
          a.q_idx_quant, a.q_idx_scales, a.q_idx_w, a.k_comp_quant,
          a.k_comp_scale, ws.idx_scores, score_scratch, a.num_tokens,
          a.num_comp_blocks, hist_end, a.d_kv_len_before, keep_local,
          a.page_table, {}, a.gpu_kv_pages);
    } else {
      indexer_score_kernel<false><<<sblocks, 256, 0, stream>>>(
          a.q_idx_quant, a.q_idx_scales, a.q_idx_w, a.k_comp_quant,
          a.k_comp_scale, ws.idx_scores, score_scratch, a.num_tokens,
          a.num_comp_blocks, hist_end, a.d_kv_len_before, keep_local,
          a.page_table, {}, a.gpu_kv_pages);
    }
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());

  if (use_multi_sm) {
    // 1024 floats/CTA (1 float4/thread!) -> 8 CTAs @ 32K, 32 CTAs @ 128K!
    constexpr int32_t kChunkSize = 1024;
    const int32_t num_chunks = (hist_end + kChunkSize - 1) / kChunkSize;
    dim3 hgrid(static_cast<unsigned int>(num_chunks),
               static_cast<unsigned int>(out_rows));
    indexer_hist_multi_sm_kernel<<<hgrid, 256, 0, stream>>>(
        ws.idx_scores, ws.idx_scratch, a.num_comp_blocks, hist_end, hist_k,
        kChunkSize, num_chunks);
    EDGENG_CUDA_CHECK(cudaGetLastError());

    indexer_collect_multi_sm_kernel<<<hgrid, 256, 0, stream>>>(
        ws.idx_scores, ws.idx_scratch, ws.selected_blocks, a.num_comp_blocks,
        a.top_k_blocks, hist_end, hist_k, keep_local, kChunkSize, num_chunks);
    EDGENG_CUDA_CHECK(cudaGetLastError());
    if (a.page_hit_counts != nullptr && a.page_hit_capacity > 0) {
      SparsePageHitTargets tgt{};
      tgt.counts[0] = a.page_hit_counts;
      tgt.capacity = a.page_hit_capacity;
      tgt.batch_size = 1;
      record_sparse_page_hits_kernel<<<1, 256, 0, stream>>>(
          ws.selected_blocks, a.top_k_blocks, tgt);
      EDGENG_CUDA_CHECK(cudaGetLastError());
    }
    return Status::ok();
  }

  if (hist_end <= 8192) {
    indexer_topk_hist_kernel<4><<<out_rows, 512, 0, stream>>>(
        ws.idx_scores, ws.selected_blocks, a.num_comp_blocks, a.top_k_blocks,
        a.local_keep_blocks, a.d_kv_len_before, a.num_tokens);
  } else if (hist_end <= 32768) {
    indexer_topk_hist_kernel<16><<<out_rows, 512, 0, stream>>>(
        ws.idx_scores, ws.selected_blocks, a.num_comp_blocks, a.top_k_blocks,
        a.local_keep_blocks, a.d_kv_len_before, a.num_tokens);
  } else {
    indexer_topk_hist_kernel<0><<<out_rows, 512, 0, stream>>>(
        ws.idx_scores, ws.selected_blocks, a.num_comp_blocks, a.top_k_blocks,
        a.local_keep_blocks, a.d_kv_len_before, a.num_tokens);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  if (a.page_hit_counts != nullptr && a.page_hit_capacity > 0) {
    SparsePageHitTargets tgt{};
    tgt.counts[0] = a.page_hit_counts;
    tgt.capacity = a.page_hit_capacity;
    tgt.batch_size = 1;
    record_sparse_page_hits_kernel<<<1, 256, 0, stream>>>(ws.selected_blocks,
                                                          a.top_k_blocks, tgt);
    EDGENG_CUDA_CHECK(cudaGetLastError());
  }
  return Status::ok();
}

Status Sm86Qwen4Backend::launch_kv_flash_decode(const FlashDecodeArgs &a,
                                                cudaStream_t stream) const {
  if (a.num_tokens <= 0 || a.kv_len <= 0)
    return Status::ok();
  if (a.kv == nullptr || a.ws == nullptr || a.cfg == nullptr) {
    return Status::invalid_arg("KvFlashDecodeArgs missing kv, ws, or cfg");
  }
  const auto &kv = *a.kv;
  auto &ws = *a.ws;
  const auto &cfg = *a.cfg;
  if (cfg.head_dim != 256 || (cfg.num_q_heads / cfg.num_kv_heads) != 8) {
    return Status::invalid_arg(
        "FlashDecode sm_86 requires GQA 8:1, head_dim=256");
  }

  const bool is_sparse =
      (a.selected_blocks != nullptr && a.num_selected_blocks > 0);
  const int32_t eff_kv = is_sparse ? (a.num_selected_blocks * 4) : a.kv_len;
  constexpr int32_t kTcTileKV = 32;
  const int32_t total_tiles = (eff_kv + kTcTileKV - 1) / kTcTileKV;

  __half *split_o_f16 = reinterpret_cast<__half *>(ws.split_o);
  int32_t num_splits = 1;

  const bool has_host_uva =
      (kv.host_kv_uva != nullptr && kv.host_page_stride > 0);
  const bool batched_shared =
      (a.num_tokens <= 8) && (!is_sparse || a.shared_selected_blocks);

  if (batched_shared) {
    const int32_t target_splits =
        std::max(16, (64 + cfg.num_kv_heads - 1) / cfg.num_kv_heads);
    num_splits = std::min({target_splits, total_tiles, ws.max_splits});
    dim3 grid(static_cast<unsigned int>(num_splits), 1u,
              static_cast<unsigned int>(cfg.num_kv_heads));
    const int32_t m_tiles = (a.num_tokens * 8 + 15) / 16;
    auto dispatch_batched = [&]<bool kSp, bool kUva>() {
      const int32_t *sb = kSp ? a.selected_blocks : nullptr;
      const int32_t nsb = kSp ? a.num_selected_blocks : 0;
      const uint8_t *huva = kUva ? kv.host_kv_uva : nullptr;
      const size_t hstr = kUva ? kv.host_page_stride : 0;
      if (m_tiles == 1) {
        int8_kv_flash_decode_tc_split_kernel<kSp, false, 1, kUva>
            <<<grid, 128, 0, stream>>>(
                a.q_quant, a.q_scales, kv.k_cache, kv.k_scales, kv.v_cache,
                kv.v_scales, a.page_table, sb, nsb, a.kv_len, a.num_tokens,
                num_splits, cfg.num_q_heads, cfg.num_kv_heads,
                cfg.softmax_scale, split_o_f16, ws.split_m, ws.split_l,
                a.d_kv_len_before, huva, hstr);
      } else if (m_tiles == 2) {
        int8_kv_flash_decode_tc_split_kernel<kSp, false, 2, kUva>
            <<<grid, 256, 0, stream>>>(
                a.q_quant, a.q_scales, kv.k_cache, kv.k_scales, kv.v_cache,
                kv.v_scales, a.page_table, sb, nsb, a.kv_len, a.num_tokens,
                num_splits, cfg.num_q_heads, cfg.num_kv_heads,
                cfg.softmax_scale, split_o_f16, ws.split_m, ws.split_l,
                a.d_kv_len_before, huva, hstr);
      } else if (m_tiles == 3) {
        int8_kv_flash_decode_tc_split_kernel<kSp, false, 3, kUva>
            <<<grid, 384, 0, stream>>>(
                a.q_quant, a.q_scales, kv.k_cache, kv.k_scales, kv.v_cache,
                kv.v_scales, a.page_table, sb, nsb, a.kv_len, a.num_tokens,
                num_splits, cfg.num_q_heads, cfg.num_kv_heads,
                cfg.softmax_scale, split_o_f16, ws.split_m, ws.split_l,
                a.d_kv_len_before, huva, hstr);
      } else {
        int8_kv_flash_decode_tc_split_kernel<kSp, false, 4, kUva>
            <<<grid, 512, 0, stream>>>(
                a.q_quant, a.q_scales, kv.k_cache, kv.k_scales, kv.v_cache,
                kv.v_scales, a.page_table, sb, nsb, a.kv_len, a.num_tokens,
                num_splits, cfg.num_q_heads, cfg.num_kv_heads,
                cfg.softmax_scale, split_o_f16, ws.split_m, ws.split_l,
                a.d_kv_len_before, huva, hstr);
      }
    };
    if (is_sparse && has_host_uva) {
      dispatch_batched.template operator()<true, true>();
    } else if (is_sparse) {
      dispatch_batched.template operator()<true, false>();
    } else if (has_host_uva) {
      dispatch_batched.template operator()<false, true>();
    } else {
      dispatch_batched.template operator()<false, false>();
    }
  } else {
    const int32_t groups = a.num_tokens * cfg.num_kv_heads;
    int32_t target_splits =
        (a.num_tokens == 1) ? (64 / cfg.num_kv_heads) : (136 / groups);
    target_splits = std::max(target_splits, 1);
    num_splits = std::min({target_splits, total_tiles, ws.max_splits});

    dim3 grid(static_cast<unsigned int>(num_splits),
              static_cast<unsigned int>(a.num_tokens),
              static_cast<unsigned int>(cfg.num_kv_heads));
    auto dispatch_per_tok = [&]<bool kSp, bool kUva>() {
      const int32_t *sb = kSp ? a.selected_blocks : nullptr;
      const int32_t nsb = kSp ? a.num_selected_blocks : 0;
      const uint8_t *huva = kUva ? kv.host_kv_uva : nullptr;
      const size_t hstr = kUva ? kv.host_page_stride : 0;
      int8_kv_flash_decode_tc_split_kernel<kSp, true, 1, kUva>
          <<<grid, 128, 0, stream>>>(
              a.q_quant, a.q_scales, kv.k_cache, kv.k_scales, kv.v_cache,
              kv.v_scales, a.page_table, sb, nsb, a.kv_len, a.num_tokens,
              num_splits, cfg.num_q_heads, cfg.num_kv_heads, cfg.softmax_scale,
              split_o_f16, ws.split_m, ws.split_l, a.d_kv_len_before, huva,
              hstr);
    };
    if (is_sparse && has_host_uva) {
      dispatch_per_tok.template operator()<true, true>();
    } else if (is_sparse) {
      dispatch_per_tok.template operator()<true, false>();
    } else if (has_host_uva) {
      dispatch_per_tok.template operator()<false, true>();
    } else {
      dispatch_per_tok.template operator()<false, false>();
    }
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());

  __nv_bfloat16 *bf16_dst =
      (a.out_bf16 != nullptr) ? a.out_bf16 : ws.combine_bf16;
  if (bf16_dst == nullptr) {
    return Status::invalid_arg(
        "FlashDecode requires out_bf16 or ws.combine_bf16");
  }
  const int32_t gate_stride = (cfg.gate_row_stride > 0)
                                  ? cfg.gate_row_stride
                                  : (cfg.num_q_heads * cfg.head_dim);
  dim3 cgrid(static_cast<unsigned int>(a.num_tokens),
             static_cast<unsigned int>(cfg.num_q_heads));
  int8_kv_flash_decode_combine_multi_sm_kernel<<<cgrid, 256, 0, stream>>>(
      split_o_f16, ws.split_m, ws.split_l, a.q_gate, bf16_dst, a.out_quant.data,
      a.out_quant.scales, ws.combine_sync, num_splits, cfg.num_q_heads,
      gate_stride);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  if (a.out_quant.is_valid() && ws.combine_sync == nullptr) {
    const kernels::Sm86KernelBackend kops;
    return kops.quantize_act(bf16_dst, a.out_quant, a.num_tokens,
                             cfg.num_q_heads * cfg.head_dim, stream);
  }
  return Status::ok();
}

Status
Sm86Qwen4Backend::launch_indexer_topk_blocks_batch(const IdxTopKBatchArgs &a,
                                                   cudaStream_t stream) const {
  if (a.batch == nullptr || a.ws == nullptr || a.cfg == nullptr) {
    return Status::invalid_arg("IndexerTopKBatchArgs missing batch/ws/cfg");
  }
  const auto &batch = *a.batch;
  auto &ws = *a.ws;
  if (batch.batch_size <= 0 || a.tokens_per_slot <= 0 ||
      a.max_comp_blocks_bucket <= 0) {
    return Status::ok();
  }
  const int32_t B = batch.batch_size;
  const int32_t keep_local = std::min(a.local_keep_blocks, a.top_k_blocks);
  const int32_t hist_end = std::max(0, a.max_comp_blocks_bucket - keep_local);

  if (a.tokens_per_slot >= 2 && a.tokens_per_slot <= 8) {
    dim3 tc_grid(
        static_cast<unsigned int>((a.max_comp_blocks_bucket + 63) / 64),
        static_cast<unsigned int>(B));
    if (a.tokens_per_slot <= 4) {
      indexer_score_tc_kernel<true, 1><<<tc_grid, 128, 0, stream>>>(
          a.q_idx_quant, a.q_idx_scales, a.q_idx_w, a.k_comp_quant,
          a.k_comp_scale, ws.idx_scores, nullptr, a.tokens_per_slot,
          a.max_comp_blocks_bucket, hist_end, a.d_kv_lens_before, keep_local,
          nullptr, batch, a.gpu_kv_pages);
    } else {
      indexer_score_tc_kernel<true, 2><<<tc_grid, 128, 0, stream>>>(
          a.q_idx_quant, a.q_idx_scales, a.q_idx_w, a.k_comp_quant,
          a.k_comp_scale, ws.idx_scores, nullptr, a.tokens_per_slot,
          a.max_comp_blocks_bucket, hist_end, a.d_kv_lens_before, keep_local,
          nullptr, batch, a.gpu_kv_pages);
    }
  } else {
    dim3 sgrid(static_cast<unsigned int>((a.max_comp_blocks_bucket + 31) / 32),
               static_cast<unsigned int>(B));
    indexer_score_kernel<false><<<sgrid, 256, 0, stream>>>(
        a.q_idx_quant, a.q_idx_scales, a.q_idx_w, a.k_comp_quant,
        a.k_comp_scale, ws.idx_scores, nullptr, a.tokens_per_slot,
        a.max_comp_blocks_bucket, hist_end, a.d_kv_lens_before, keep_local,
        nullptr, batch, a.gpu_kv_pages);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());

  dim3 hgrid(1u, static_cast<unsigned int>(B));
  if (hist_end <= 8192) {
    indexer_topk_hist_kernel<4><<<hgrid, 512, 0, stream>>>(
        ws.idx_scores, ws.selected_blocks, a.max_comp_blocks_bucket,
        a.top_k_blocks, a.local_keep_blocks, a.d_kv_lens_before,
        a.tokens_per_slot, batch);
  } else if (hist_end <= 32768) {
    indexer_topk_hist_kernel<16><<<hgrid, 512, 0, stream>>>(
        ws.idx_scores, ws.selected_blocks, a.max_comp_blocks_bucket,
        a.top_k_blocks, a.local_keep_blocks, a.d_kv_lens_before,
        a.tokens_per_slot, batch);
  } else {
    indexer_topk_hist_kernel<0><<<hgrid, 512, 0, stream>>>(
        ws.idx_scores, ws.selected_blocks, a.max_comp_blocks_bucket,
        a.top_k_blocks, a.local_keep_blocks, a.d_kv_lens_before,
        a.tokens_per_slot, batch);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  if (a.page_hit_capacity > 0) {
    bool any_hits = false;
    SparsePageHitTargets tgt{};
    tgt.capacity = a.page_hit_capacity;
    tgt.batch_size = B;
    for (int32_t b = 0; b < B; ++b) {
      tgt.counts[b] = a.page_hit_counts[b];
      any_hits = any_hits || (tgt.counts[b] != nullptr);
    }
    if (any_hits) {
      record_sparse_page_hits_kernel<<<static_cast<unsigned int>(B), 256, 0,
                                       stream>>>(ws.selected_blocks,
                                                 a.top_k_blocks, tgt);
      EDGENG_CUDA_CHECK(cudaGetLastError());
    }
  }
  return Status::ok();
}

Status
Sm86Qwen4Backend::launch_kv_flash_decode_batch(const FlashDecodeBatchArgs &a,
                                               cudaStream_t stream) const {
  if (a.kv == nullptr || a.batch == nullptr || a.ws == nullptr ||
      a.cfg == nullptr) {
    return Status::invalid_arg(
        "KvFlashDecodeBatchArgs missing kv/batch/ws/cfg");
  }
  const auto &kv = *a.kv;
  const auto &batch = *a.batch;
  auto &ws = *a.ws;
  const auto &cfg = *a.cfg;
  const int32_t B = batch.batch_size;
  const int32_t total_tokens = B * a.tokens_per_slot;
  if (B <= 0 || a.tokens_per_slot <= 0 || a.kv_len_bucket <= 0)
    return Status::ok();

  const bool is_sparse =
      (a.selected_blocks != nullptr && a.num_selected_blocks > 0);
  const int32_t eff_kv =
      is_sparse ? (a.num_selected_blocks * 4) : a.kv_len_bucket;
  constexpr int32_t kTcTileKV = 32;
  const int32_t total_tiles = (eff_kv + kTcTileKV - 1) / kTcTileKV;
  const int32_t target_splits = std::max(8, 64 / (B * cfg.num_kv_heads));
  const int32_t num_splits =
      std::min({target_splits, total_tiles, ws.max_splits});

  __half *split_o_f16 = reinterpret_cast<__half *>(ws.split_o);
  const bool has_host_uva =
      (kv.host_kv_uva != nullptr && kv.host_page_stride > 0);

  dim3 grid(static_cast<unsigned int>(num_splits), static_cast<unsigned int>(B),
            static_cast<unsigned int>(cfg.num_kv_heads));
  const int32_t m_tiles = (a.tokens_per_slot * 8 + 15) / 16;

  auto dispatch = [&]<bool kSp, bool kUva>() {
    const int32_t *sb = kSp ? a.selected_blocks : nullptr;
    const int32_t nsb = kSp ? a.num_selected_blocks : 0;
    const uint8_t *huva = kUva ? kv.host_kv_uva : nullptr;
    const size_t hstr = kUva ? kv.host_page_stride : 0;
    if (m_tiles == 1) {
      int8_kv_flash_decode_tc_split_kernel<kSp, false, 1, kUva>
          <<<grid, 128, 0, stream>>>(
              a.q_quant, a.q_scales, kv.k_cache, kv.k_scales, kv.v_cache,
              kv.v_scales, nullptr, sb, nsb, a.kv_len_bucket, a.tokens_per_slot,
              num_splits, cfg.num_q_heads, cfg.num_kv_heads, cfg.softmax_scale,
              split_o_f16, ws.split_m, ws.split_l, a.d_kv_lens_before, huva,
              hstr, batch);
    } else if (m_tiles == 2) {
      int8_kv_flash_decode_tc_split_kernel<kSp, false, 2, kUva>
          <<<grid, 256, 0, stream>>>(
              a.q_quant, a.q_scales, kv.k_cache, kv.k_scales, kv.v_cache,
              kv.v_scales, nullptr, sb, nsb, a.kv_len_bucket, a.tokens_per_slot,
              num_splits, cfg.num_q_heads, cfg.num_kv_heads, cfg.softmax_scale,
              split_o_f16, ws.split_m, ws.split_l, a.d_kv_lens_before, huva,
              hstr, batch);
    } else if (m_tiles == 3) {
      int8_kv_flash_decode_tc_split_kernel<kSp, false, 3, kUva>
          <<<grid, 384, 0, stream>>>(
              a.q_quant, a.q_scales, kv.k_cache, kv.k_scales, kv.v_cache,
              kv.v_scales, nullptr, sb, nsb, a.kv_len_bucket, a.tokens_per_slot,
              num_splits, cfg.num_q_heads, cfg.num_kv_heads, cfg.softmax_scale,
              split_o_f16, ws.split_m, ws.split_l, a.d_kv_lens_before, huva,
              hstr, batch);
    } else {
      int8_kv_flash_decode_tc_split_kernel<kSp, false, 4, kUva>
          <<<grid, 512, 0, stream>>>(
              a.q_quant, a.q_scales, kv.k_cache, kv.k_scales, kv.v_cache,
              kv.v_scales, nullptr, sb, nsb, a.kv_len_bucket, a.tokens_per_slot,
              num_splits, cfg.num_q_heads, cfg.num_kv_heads, cfg.softmax_scale,
              split_o_f16, ws.split_m, ws.split_l, a.d_kv_lens_before, huva,
              hstr, batch);
    }
  };
  if (is_sparse && has_host_uva) {
    dispatch.template operator()<true, true>();
  } else if (is_sparse) {
    dispatch.template operator()<true, false>();
  } else if (has_host_uva) {
    dispatch.template operator()<false, true>();
  } else {
    dispatch.template operator()<false, false>();
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());

  __nv_bfloat16 *bf16_dst =
      (a.out_bf16 != nullptr) ? a.out_bf16 : ws.combine_bf16;
  if (bf16_dst == nullptr) {
    return Status::invalid_arg(
        "FlashDecode batch requires out_bf16 or combine_bf16");
  }
  const int32_t gate_stride = (cfg.gate_row_stride > 0)
                                  ? cfg.gate_row_stride
                                  : (cfg.num_q_heads * cfg.head_dim);
  dim3 cgrid(static_cast<unsigned int>(total_tokens),
             static_cast<unsigned int>(cfg.num_q_heads));
  int8_kv_flash_decode_combine_multi_sm_kernel<<<cgrid, 256, 0, stream>>>(
      split_o_f16, ws.split_m, ws.split_l, a.q_gate, bf16_dst, a.out_quant.data,
      a.out_quant.scales, ws.combine_sync, num_splits, cfg.num_q_heads,
      gate_stride);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status Sm86Qwen4Backend::launch_kv_prefill_attn(
    const KvElem *q_i8, const KvScale *q_scales, const __nv_bfloat16 *q_gate,
    const PagedKvCache &kv, const int32_t *page_table, int32_t kv_len,
    int32_t num_tokens, __nv_bfloat16 *out_bf16, const QuantAct *out_quant,
    const SparseAttnConfig &cfg, cudaStream_t stream,
    const SparseAttnWs *ws) const {
  if (num_tokens <= 0 || kv_len <= 0)
    return Status::ok();
  if (cfg.head_dim != 256) {
    return Status::error(-1, "Prefill INT8 TC Attn requires head_dim=256");
  }
  constexpr size_t kPrefillSmemBytes =
      (64 * 256) + (128 * 256) * 2 + (64 * 128); // 88 KB
  static std::atomic<uint32_t> smem_dev_mask{0u};
  int dev = 0;
  EDGENG_CUDA_CHECK(cudaGetDevice(&dev));
  const uint32_t bit = 1u << (dev & 31);
  if ((smem_dev_mask.load(std::memory_order_acquire) & bit) == 0u) {
    EDGENG_CUDA_CHECK(
        cudaFuncSetAttribute(int8_kv_prefill_mma_kernel<false, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kPrefillSmemBytes)));
    EDGENG_CUDA_CHECK(
        cudaFuncSetAttribute(int8_kv_prefill_mma_kernel<true, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kPrefillSmemBytes)));
    EDGENG_CUDA_CHECK(
        cudaFuncSetAttribute(int8_kv_prefill_mma_kernel<false, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kPrefillSmemBytes)));
    smem_dev_mask.fetch_or(bit, std::memory_order_release);
  }
  const int32_t gate_stride = (cfg.gate_row_stride > 0)
                                  ? cfg.gate_row_stride
                                  : (cfg.num_q_heads * cfg.head_dim);
  dim3 grid(static_cast<unsigned int>(cfg.num_q_heads),
            static_cast<unsigned int>((num_tokens + 63) / 64));
  const bool has_host_uva =
      (kv.host_kv_uva != nullptr && kv.host_page_stride > 0);
  const bool use_staged_strips =
      has_host_uva && ws != nullptr && ws->prefill_stage_k[0] != nullptr &&
      ws->prefill_stage_v[0] != nullptr && ws->prefill_stage_ks[0] != nullptr &&
      ws->prefill_stage_vs[0] != nullptr && ws->prefill_acc_o != nullptr &&
      ws->prefill_acc_m != nullptr && ws->prefill_acc_l != nullptr &&
      ws->prefill_stage_pages >= 8 && (ws->prefill_stage_pages % 8) == 0 &&
      num_tokens <= ws->prefill_max_tokens;
  if (use_staged_strips) {
    const int32_t strip_cap_pages = ws->prefill_stage_pages;
    const int32_t strip_cap_toks = strip_cap_pages * kKvPageSize;
    const int32_t num_strips = (kv_len + strip_cap_toks - 1) / strip_cap_toks;
    const bool use_double_buf =
        (num_strips > 1 && ws->prefill_prefetch_stream != nullptr &&
         ws->prefill_stage_k[1] != nullptr &&
         ws->prefill_stage_v[1] != nullptr &&
         ws->prefill_stage_ks[1] != nullptr &&
         ws->prefill_stage_vs[1] != nullptr &&
         ws->prefill_gather_done[0] != nullptr &&
         ws->prefill_gather_done[1] != nullptr &&
         ws->prefill_mma_done[0] != nullptr &&
         ws->prefill_mma_done[1] != nullptr);
    auto launch_gather = [&](int32_t strip_idx, int32_t buf_idx,
                             cudaStream_t gstream) -> Status {
      const int32_t start_page = strip_idx * strip_cap_pages;
      const int32_t kv_start = start_page * kKvPageSize;
      const int32_t kv_end = std::min(kv_len, kv_start + strip_cap_toks);
      const int32_t strip_pages =
          (kv_end - kv_start + kKvPageSize - 1) / kKvPageSize;
      dim3 ggrid(static_cast<unsigned int>(strip_pages),
                 static_cast<unsigned int>(cfg.num_kv_heads));
      gather_hybrid_kv_strip_kernel<<<ggrid, 256, 0, gstream>>>(
          kv.k_cache, kv.k_scales, kv.v_cache, kv.v_scales, kv.host_kv_uva,
          kv.host_page_stride, page_table, start_page, cfg.num_kv_heads,
          ws->prefill_stage_k[buf_idx], ws->prefill_stage_ks[buf_idx],
          ws->prefill_stage_v[buf_idx], ws->prefill_stage_vs[buf_idx]);
      EDGENG_CUDA_CHECK(cudaGetLastError());
      return Status::ok();
    };

    if (use_double_buf) {
      cudaStream_t pstream = ws->prefill_prefetch_stream;
      EDGENG_CUDA_CHECK(cudaEventRecord(ws->prefill_mma_done[0], stream));
      EDGENG_CUDA_CHECK(
          cudaStreamWaitEvent(pstream, ws->prefill_mma_done[0], 0));
      EDGENG_TRY(launch_gather(0, 0, pstream));
      EDGENG_CUDA_CHECK(cudaEventRecord(ws->prefill_gather_done[0], pstream));

      for (int32_t s = 0; s < num_strips; ++s) {
        const int32_t buf = s & 1;
        if (s + 1 < num_strips) {
          const int32_t nbuf = (s + 1) & 1;
          if (s + 1 >= 2) {
            EDGENG_CUDA_CHECK(
                cudaStreamWaitEvent(pstream, ws->prefill_mma_done[nbuf], 0));
          }
          EDGENG_TRY(launch_gather(s + 1, nbuf, pstream));
          EDGENG_CUDA_CHECK(
              cudaEventRecord(ws->prefill_gather_done[nbuf], pstream));
        }
        const int32_t kv_start = s * strip_cap_toks;
        const int32_t kv_end = std::min(kv_len, kv_start + strip_cap_toks);
        EDGENG_CUDA_CHECK(
            cudaStreamWaitEvent(stream, ws->prefill_gather_done[buf], 0));
        int8_kv_prefill_mma_kernel<false, true>
            <<<grid, 512, kPrefillSmemBytes, stream>>>(
                q_i8, q_scales, q_gate, ws->prefill_stage_k[buf],
                ws->prefill_stage_ks[buf], ws->prefill_stage_v[buf],
                ws->prefill_stage_vs[buf], nullptr, kv_len, num_tokens,
                cfg.num_q_heads, cfg.num_kv_heads, gate_stride,
                cfg.softmax_scale, out_bf16, nullptr, 0, kv_start, kv_end,
                ws->prefill_acc_o, ws->prefill_acc_m, ws->prefill_acc_l,
                /*is_first_strip=*/(s == 0),
                /*is_last_strip=*/(s + 1 == num_strips));
        EDGENG_CUDA_CHECK(cudaGetLastError());
        if (s + 2 < num_strips) {
          EDGENG_CUDA_CHECK(cudaEventRecord(ws->prefill_mma_done[buf], stream));
        }
      }
    } else {
      for (int32_t s = 0; s < num_strips; ++s) {
        const int32_t kv_start = s * strip_cap_toks;
        const int32_t kv_end = std::min(kv_len, kv_start + strip_cap_toks);
        EDGENG_TRY(launch_gather(s, 0, stream));
        int8_kv_prefill_mma_kernel<false, true>
            <<<grid, 512, kPrefillSmemBytes, stream>>>(
                q_i8, q_scales, q_gate, ws->prefill_stage_k[0],
                ws->prefill_stage_ks[0], ws->prefill_stage_v[0],
                ws->prefill_stage_vs[0], nullptr, kv_len, num_tokens,
                cfg.num_q_heads, cfg.num_kv_heads, gate_stride,
                cfg.softmax_scale, out_bf16, nullptr, 0, kv_start, kv_end,
                ws->prefill_acc_o, ws->prefill_acc_m, ws->prefill_acc_l,
                /*is_first_strip=*/(s == 0),
                /*is_last_strip=*/(s + 1 == num_strips));
        EDGENG_CUDA_CHECK(cudaGetLastError());
      }
    }
  } else if (has_host_uva) {
    int8_kv_prefill_mma_kernel<true, false>
        <<<grid, 512, kPrefillSmemBytes, stream>>>(
            q_i8, q_scales, q_gate, kv.k_cache, kv.k_scales, kv.v_cache,
            kv.v_scales, page_table, kv_len, num_tokens, cfg.num_q_heads,
            cfg.num_kv_heads, gate_stride, cfg.softmax_scale, out_bf16,
            kv.host_kv_uva, kv.host_page_stride);
    EDGENG_CUDA_CHECK(cudaGetLastError());
  } else {
    int8_kv_prefill_mma_kernel<false, false>
        <<<grid, 512, kPrefillSmemBytes, stream>>>(
            q_i8, q_scales, q_gate, kv.k_cache, kv.k_scales, kv.v_cache,
            kv.v_scales, page_table, kv_len, num_tokens, cfg.num_q_heads,
            cfg.num_kv_heads, gate_stride, cfg.softmax_scale, out_bf16);
    EDGENG_CUDA_CHECK(cudaGetLastError());
  }

  if (out_quant != nullptr && out_quant->is_valid()) {
    const kernels::Sm86KernelBackend kops;
    return kops.quantize_act(out_bf16, *out_quant, num_tokens,
                             cfg.num_q_heads * cfg.head_dim, stream);
  }
  return Status::ok();
}

} // namespace edgeng::models::qwen4_moe
