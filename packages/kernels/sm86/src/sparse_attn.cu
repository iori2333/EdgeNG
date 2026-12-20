#include "edgeng/kernels/sm86/sparse_attn.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/sm86/nvfp4_math.cuh"
#include "edgeng/kernels/sm86/nvfp4_moe.h"

namespace edgeng::kernels::sm86 {

namespace {

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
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
    float *__restrict__ v_scales, int32_t T, int32_t H_q, int32_t H_kv,
    int32_t rotary_dim, int32_t sec0, int32_t sec1, int32_t sec2,
    float rope_theta, float eps, float weight_offset) {
  constexpr int32_t kD = 256;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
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
        q_in[(static_cast<size_t>(tok) * H_q + h_local) * kD + d]);
  } else if (is_k) {
    val = __bfloat162float(
        k_in[(static_cast<size_t>(tok) * H_kv + h_local) * kD + d]);
  } else {
    val = __bfloat162float(
        v_in[(static_cast<size_t>(tok) * H_kv + h_local) * kD + d]);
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
      const float pos =
          static_cast<float>(pos_ids[static_cast<size_t>(axis) * T + tok]);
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
// Stage 2: Sparse Indexer INT8 Scoring + O(N) Parallel Histogram Top-K
// ============================================================================
// Multi-token coalesced Indexer scoring: loads k_comp_i8[blk] ONCE from DRAM
// and scores up to 8 verify tokens simultaneously (up to 6x-8x less DRAM BW!).
__global__ void __launch_bounds__(128, 8) indexer_score_kernel(
    const int8_t *__restrict__ q_idx_i8, const float *__restrict__ q_idx_scales,
    const float *__restrict__ q_idx_w, const int8_t *__restrict__ k_comp_i8,
    const float *__restrict__ k_comp_scale, float *__restrict__ scores_out,
    int32_t num_tokens, int32_t num_comp_blocks) {
  const int32_t warp_id = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t blk = static_cast<int32_t>(blockIdx.x) * 4 + warp_id;
  if (blk >= num_comp_blocks)
    return;

  // Each lane holds 4 consecutive int8 of k_comp (32 lanes * 4 = 128 dims!).
  const int k4 = __ldg(reinterpret_cast<const int *>(
                           k_comp_i8 + static_cast<size_t>(blk) * 128) +
                       lane);
  const float ks = __ldg(k_comp_scale + blk);

  for (int32_t tok = 0; tok < num_tokens; ++tok) {
    const int *q_tok = reinterpret_cast<const int *>(
        q_idx_i8 + static_cast<size_t>(tok) * 512);
    float total_score = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const int q4 = __ldg(q_tok + h * 32 + lane);
      int32_t dot = __dp4a(q4, k4, 0);
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset);
      }
      if (lane == 0) {
        const float qs = q_idx_scales[static_cast<size_t>(tok) * 4 + h];
        const float hw = (q_idx_w != nullptr)
                             ? q_idx_w[static_cast<size_t>(tok) * 4 + h]
                             : 1.0f;
        total_score += hw * fmaxf(0.0f, static_cast<float>(dot) * (qs * ks));
      }
    }
    if (lane == 0) {
      scores_out[static_cast<size_t>(tok) * num_comp_blocks + blk] =
          total_score;
    }
  }
}

// O(N) 256-bin FP32 histogram Top-K block selector (1 block / token,
// Graph-safe).
__global__ void indexer_topk_hist_kernel(const float *__restrict__ scores,
                                         int32_t *__restrict__ selected_out,
                                         int32_t num_comp_blocks,
                                         int32_t top_k_blocks,
                                         int32_t local_keep_blocks) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..511
  const float *row = scores + static_cast<size_t>(tok) * num_comp_blocks;
  int32_t *out = selected_out + static_cast<size_t>(tok) * top_k_blocks;

  if (num_comp_blocks <= top_k_blocks) {
    for (int32_t i = tid; i < top_k_blocks; i += blockDim.x) {
      out[i] = (i < num_comp_blocks) ? i : -1;
    }
    return;
  }

  const int32_t keep_local = min(local_keep_blocks, top_k_blocks);
  const int32_t hist_end = num_comp_blocks - keep_local;
  const int32_t hist_k = top_k_blocks - keep_local;

  // 1. Find min/max score over historical blocks [0 .. hist_end - 1].
  float lmin = FLT_MAX;
  float lmax = -FLT_MAX;
  for (int32_t i = tid; i < hist_end; i += blockDim.x) {
    const float v = row[i];
    lmin = fminf(lmin, v);
    lmax = fmaxf(lmax, v);
  }

  __shared__ float s_min[16], s_max[16];
  const int lane = tid & 31;
  const int warp = tid >> 5;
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
    float vmin = (lane < 16) ? s_min[lane] : FLT_MAX;
    float vmax = (lane < 16) ? s_max[lane] : -FLT_MAX;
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
    // Degenerate uniform-score fast path (zero SMEM atomic contention).
    for (int32_t i = tid; i < hist_k; i += blockDim.x) {
      out[i] = i;
    }
    for (int32_t i = tid; i < keep_local; i += blockDim.x) {
      out[hist_k + i] = hist_end + i;
    }
    return;
  }
  const float inv_range = 255.0f / (gmax - gmin);

  // 2. Build 256-bin histogram in SMEM.
  __shared__ uint32_t s_hist[256];
  if (tid < 256)
    s_hist[tid] = 0u;
  __syncthreads();

  for (int32_t i = tid; i < hist_end; i += blockDim.x) {
    int32_t b = __float2int_rd((row[i] - gmin) * inv_range);
    b = max(0, min(255, b));
    atomicAdd(&s_hist[b], 1u);
  }
  __syncthreads();

  // 3. Find threshold bin from top (255 down to 0).
  __shared__ int32_t s_thr_bin;
  __shared__ uint32_t s_out_cnt;
  if (tid == 0) {
    uint32_t cum = 0u;
    int32_t thr = 0;
    for (int32_t b = 255; b >= 0; --b) {
      cum += s_hist[b];
      if (static_cast<int32_t>(cum) >= hist_k) {
        thr = b;
        break;
      }
    }
    s_thr_bin = thr;
    s_out_cnt = 0u;
  }
  __syncthreads();
  const int32_t thr_bin = s_thr_bin;

  // 4. Collect strictly-above-threshold blocks first, then fill from thr_bin.
  for (int32_t i = tid; i < hist_end; i += blockDim.x) {
    int32_t b = __float2int_rd((row[i] - gmin) * inv_range);
    b = max(0, min(255, b));
    if (b > thr_bin) {
      const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
      if (static_cast<int32_t>(pos) < hist_k) {
        out[pos] = i;
      }
    }
  }
  __syncthreads();

  for (int32_t i = tid; i < hist_end; i += blockDim.x) {
    if (static_cast<int32_t>(s_out_cnt) >= hist_k)
      break;
    int32_t b = __float2int_rd((row[i] - gmin) * inv_range);
    b = max(0, min(255, b));
    if (b == thr_bin) {
      const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
      if (static_cast<int32_t>(pos) < hist_k) {
        out[pos] = i;
      }
    }
  }
  __syncthreads();

  // 5. Append guaranteed recent local_keep_blocks.
  for (int32_t i = tid; i < keep_local; i += blockDim.x) {
    out[hist_k + i] = hist_end + i;
  }
}

// ============================================================================
// Stage 3A: GQA 8:1 KV-Shared Split-KV INT8 dp4a FlashDecoding (Decode/Verify)
//   - Grid: (num_splits, num_tokens, H_kv), Block: 256 threads = 8 warps!
//   - Each warp = 1 Q head (all 8 Q heads share ONE load of K/V in SMEM -> 8x
//     KV bandwidth savings!!).
//   - Each lane holds 8 elements of Q (2x int32) and 8 FP32 O accumulators.
//   - Supports BOTH dense (<=2048) and sparse Top-K compressed blocks (up to
//     512K+ context) with exact causal masking for MTP Verify windows!
// ============================================================================
template <bool IsSparse>
__global__ void __launch_bounds__(256, 4) int8_kv_flash_decode_split_kernel(
    const int8_t *__restrict__ q_i8, const float *__restrict__ q_scales,
    const int8_t *__restrict__ k_cache, const float *__restrict__ k_scales,
    const int8_t *__restrict__ v_cache, const float *__restrict__ v_scales,
    const int32_t *__restrict__ page_table,
    const int32_t *__restrict__ selected_blocks, int32_t num_selected_blocks,
    int32_t kv_len, int32_t num_tokens, int32_t num_splits, int32_t H_q,
    int32_t H_kv, float sm_scale, float *__restrict__ split_o,
    float *__restrict__ split_m, float *__restrict__ split_l) {
  constexpr int32_t kD = 256;
  constexpr int32_t kTileKV = 16; // 1 full KV page = 4 compressed blocks

  const int32_t split_id = static_cast<int32_t>(blockIdx.x);
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t h_kv = static_cast<int32_t>(blockIdx.z);
  const int32_t gqa_ratio = H_q / H_kv; // 8

  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255
  const int32_t warp_id = tid >> 5;                      // 0..7
  const int32_t lane = tid & 31;                         // 0..31
  const int32_t q_head = h_kv * gqa_ratio + warp_id;

  // Causal upper bound for token `tok` in the verify window [0 ..
  // num_tokens-1].
  const int32_t causal_end = kv_len - num_tokens + 1 + tok;

  // Determine token/block range owned by this split.
  const int32_t total_items = IsSparse ? (num_selected_blocks * 4) : kv_len;
  const int32_t total_tiles = (total_items + kTileKV - 1) / kTileKV;
  const int32_t tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
  const int32_t tile_begin = split_id * tiles_per_split;
  const int32_t tile_end = min(total_tiles, tile_begin + tiles_per_split);

  // Load this warp's Q head [256 int8] -> 8 int8 per lane (2 int32 regs!).
  const uint2 q_u2 =
      __ldg(reinterpret_cast<const uint2 *>(
                q_i8 + (static_cast<size_t>(tok) * H_q + q_head) * kD) +
            lane);
  const int q0 = static_cast<int>(q_u2.x);
  const int q1 = static_cast<int>(q_u2.y);
  const float q_sc =
      __ldg(q_scales + static_cast<size_t>(tok) * H_q + q_head) * sm_scale;

  float o_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float m_i = -FLT_MAX;
  float l_i = 0.0f;

  // 8 KB SMEM shared across ALL 8 Q heads (0 bank conflicts on uint2 reads!).
  __shared__ alignas(16) int8_t s_K[kTileKV][kD];
  __shared__ alignas(16) int8_t s_V[kTileKV][kD];
  __shared__ float s_ks[kTileKV];
  __shared__ float s_vs[kTileKV];
  __shared__ int32_t s_pos[kTileKV];

  // Cooperative 16B load mapping: 256 threads = 16 rows * 16 chunks(16B) = 4
  // KB!
  const int32_t load_j = tid >> 4;          // 0..15 (token in tile)
  const int32_t load_d16 = (tid & 15) << 4; // 0, 16, ..., 240

  for (int32_t tile = tile_begin; tile < tile_end; ++tile) {
    const int32_t item_base = tile * kTileKV;
    int32_t tok_pos = -1;
    if constexpr (IsSparse) {
      const int32_t item = item_base + load_j;
      const int32_t sb_idx = item >> 2;
      if (sb_idx < num_selected_blocks) {
        const int32_t comp_blk =
            __ldg(selected_blocks +
                  static_cast<size_t>(tok) * num_selected_blocks + sb_idx);
        if (comp_blk >= 0) {
          const int32_t p = (comp_blk << 2) + (item & 3);
          if (p < causal_end)
            tok_pos = p;
        }
      }
    } else {
      const int32_t p = item_base + load_j;
      if (p < causal_end)
        tok_pos = p;
    }

    if ((tid & 15) == 0) {
      s_pos[load_j] = tok_pos;
    }
    if (tok_pos >= 0) {
      const int32_t phys_page = __ldg(page_table + (tok_pos >> 4));
      const int32_t page_off = tok_pos & 15;
      const size_t sc_idx =
          (static_cast<size_t>(phys_page) * H_kv + h_kv) * kKvPageSize +
          page_off;
      const size_t kv_off = sc_idx * kD + load_d16;
      *reinterpret_cast<uint4 *>(&s_K[load_j][load_d16]) =
          __ldg(reinterpret_cast<const uint4 *>(k_cache + kv_off));
      *reinterpret_cast<uint4 *>(&s_V[load_j][load_d16]) =
          __ldg(reinterpret_cast<const uint4 *>(v_cache + kv_off));
      if ((tid & 15) == 0) {
        s_ks[load_j] = __ldg(k_scales + sc_idx);
        s_vs[load_j] = __ldg(v_scales + sc_idx);
      }
    }
    __syncthreads();

    for (int32_t j = 0; j < kTileKV; ++j) {
      if (s_pos[j] < 0)
        continue;

      const uint2 k_u2 = reinterpret_cast<const uint2 *>(&s_K[j][0])[lane];
      int32_t dot = __dp4a(q0, static_cast<int>(k_u2.x), 0);
      dot = __dp4a(q1, static_cast<int>(k_u2.y), dot);
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset);
      }

      const float score = static_cast<float>(dot) * (q_sc * s_ks[j]);
      const float m_new = fmaxf(m_i, score);
      const float alpha = __expf(m_i - m_new);
      const float p = __expf(score - m_new);
      l_i = l_i * alpha + p;
      m_i = m_new;

      const float pv = p * s_vs[j];
      const uint2 v_u2 = reinterpret_cast<const uint2 *>(&s_V[j][0])[lane];
      const auto *v8 = reinterpret_cast<const int8_t *>(&v_u2);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        o_acc[k] = fmaf(o_acc[k], alpha, pv * static_cast<float>(v8[k]));
      }
    }
    __syncthreads();
  }

  // Write partial split results.
  const size_t sp_idx =
      (static_cast<size_t>(tok) * H_q + q_head) * num_splits + split_id;
  if (lane == 0) {
    split_m[sp_idx] = m_i;
    split_l[sp_idx] = l_i;
  }
  float *dst_o = split_o + sp_idx * kD + (lane << 3);
  *reinterpret_cast<float4 *>(dst_o + 0) =
      make_float4(o_acc[0], o_acc[1], o_acc[2], o_acc[3]);
  *reinterpret_cast<float4 *>(dst_o + 4) =
      make_float4(o_acc[4], o_acc[5], o_acc[6], o_acc[7]);
}

// High-Parallelism Split-KV Combine + Fused Sigmoid Output Gate:
//   Grid: (num_tokens, H_q), Block: 256 threads = 8 warps per Q head!
//   All 8 warps reduce `num_splits` in parallel (8x faster than 1-block
//   combine!) then merge 8 warp partials in SMEM (8 KB) and write vectorized
//   BF16.
__global__ void int8_kv_flash_decode_combine_parallel_kernel(
    const float *__restrict__ split_o, const float *__restrict__ split_m,
    const float *__restrict__ split_l, const __nv_bfloat16 *__restrict__ q_gate,
    __nv_bfloat16 *__restrict__ out_bf16, int32_t num_splits, int32_t H_q) {
  constexpr int32_t kD = 256;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255
  const int32_t warp = tid >> 5;                         // 0..7
  const int32_t lane = tid & 31;                         // 0..31 (8 elems/lane)

  const size_t head_base = (static_cast<size_t>(tok) * H_q + h) * num_splits;

  // 1. Warp-local reduction over stride-8 splits.
  float m_w = -FLT_MAX;
  for (int32_t s = warp; s < num_splits; s += 8) {
    m_w = fmaxf(m_w, __ldg(split_m + head_base + s));
  }

  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][kD]; // 8 KB

  if (lane == 0)
    s_m[warp] = m_w;
  __syncthreads();

  // Global max across all 8 warps.
  float m_global = -FLT_MAX;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    m_global = fmaxf(m_global, s_m[w]);
  }

  float l_w = 0.0f;
  float o_w[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t s = warp; s < num_splits; s += 8) {
    const float ls = __ldg(split_l + head_base + s);
    if (ls <= 0.0f)
      continue;
    const float w = __expf(__ldg(split_m + head_base + s) - m_global);
    l_w += ls * w;
    const float *src = split_o + (head_base + s) * kD + (lane << 3);
    const float4 v0 = __ldg(reinterpret_cast<const float4 *>(src + 0));
    const float4 v1 = __ldg(reinterpret_cast<const float4 *>(src + 4));
    o_w[0] = fmaf(v0.x, w, o_w[0]);
    o_w[1] = fmaf(v0.y, w, o_w[1]);
    o_w[2] = fmaf(v0.z, w, o_w[2]);
    o_w[3] = fmaf(v0.w, w, o_w[3]);
    o_w[4] = fmaf(v1.x, w, o_w[4]);
    o_w[5] = fmaf(v1.y, w, o_w[5]);
    o_w[6] = fmaf(v1.z, w, o_w[6]);
    o_w[7] = fmaf(v1.w, w, o_w[7]);
  }

  if (lane == 0)
    s_l[warp] = l_w;
  *reinterpret_cast<float4 *>(&s_o[warp][(lane << 3) + 0]) =
      make_float4(o_w[0], o_w[1], o_w[2], o_w[3]);
  *reinterpret_cast<float4 *>(&s_o[warp][(lane << 3) + 4]) =
      make_float4(o_w[4], o_w[5], o_w[6], o_w[7]);
  __syncthreads();

  // Final merge across 8 warps: 256 threads each finish 1 exact dim d = tid!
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
    val *= sigmoid_f32(__bfloat162float(q_gate[out_idx]));
  }
  out_bf16[out_idx] = __float2bfloat16(val);
}

// ============================================================================
// Stage 3B: Causal FlashAttention-2 Prefill using sm_86 INT8 Tensor Core QK^T!
//   - QK^T: mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (238 TOPS!)
//   - PV:   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
//   - Block Tile: Br = 32, Bc = 32, D = 256, 128 threads (4 warps).
//   - Each warp owns 64 output columns (O[32, 64] = 64 FP32 regs/thread) across
//     the entire KV loop! Fuses Sigmoid Output Gate in the epilogue!
// ============================================================================
__global__ void __launch_bounds__(128, 3) int8_kv_prefill_mma_kernel(
    const int8_t *__restrict__ q_i8, const float *__restrict__ q_scales,
    const __nv_bfloat16 *__restrict__ q_gate,
    const int8_t *__restrict__ k_cache, const float *__restrict__ k_scales,
    const int8_t *__restrict__ v_cache, const float *__restrict__ v_scales,
    const int32_t *__restrict__ page_table, int32_t kv_len, int32_t T,
    int32_t H_q, int32_t H_kv, float sm_scale,
    __nv_bfloat16 *__restrict__ out_bf16) {
  constexpr int32_t kBr = 32;
  constexpr int32_t kBc = 32;
  constexpr int32_t kD = 256;
  constexpr int32_t kDS =
      272; // +16B pad (68 4B banks = 4 mod 32 -> 0 bank conflicts!)
  constexpr int32_t kPS = 34; // odd-bank padded stride for 32x32 bf16

  const int32_t q_blk = static_cast<int32_t>(blockIdx.x);
  const int32_t q_head = static_cast<int32_t>(blockIdx.y);
  const int32_t h_kv = q_head / (H_q / H_kv);
  const int32_t q_start = q_blk * kBr;
  const int32_t q_len = min(kBr, T - q_start);
  if (q_len <= 0)
    return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..127
  const int32_t warp_id = tid >> 5;                      // 0..3
  const int32_t lane = tid & 31;
  const int32_t group_id = lane >> 2;
  const int32_t tid_g = lane & 3;

  __shared__ alignas(16) int8_t s_Q[kBr][kDS]; // 8.7 KB (0 bank conflicts!)
  __shared__ alignas(16) int8_t s_K[kBc][kDS]; // 8.7 KB (0 bank conflicts!)
  __shared__ __nv_bfloat16 s_V_T[128][kPS]; // 8.7 KB (2 passes instead of 4!)
  __shared__ float s_S[kBr][kBc + 1];       // 4.2 KB
  __shared__ __nv_bfloat16 s_P[kBr][kPS];   // 2.2 KB
  __shared__ float s_qsc[kBr];
  __shared__ float s_ksc[kBc];
  __shared__ float s_vsc[kBc];
  __shared__ float s_m[kBr];
  __shared__ float s_l[kBr];
  __shared__ float s_alpha[kBr];

  // 1. Load Q_i8 [32, 256] ONCE into SMEM (512 uint4 -> 4 per thread).
  for (int32_t idx = tid; idx < kBr * (kD / 16); idx += 128) {
    const int32_t r = idx >> 4;
    const int32_t d16 = (idx & 15) << 4;
    if (r < q_len) {
      *reinterpret_cast<uint4 *>(&s_Q[r][d16]) =
          __ldg(reinterpret_cast<const uint4 *>(
              q_i8 + (static_cast<size_t>(q_start + r) * H_q + q_head) * kD +
              d16));
    } else {
      *reinterpret_cast<uint4 *>(&s_Q[r][d16]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (tid < kBr) {
    s_qsc[tid] =
        (tid < q_len)
            ? (__ldg(q_scales + static_cast<size_t>(q_start + tid) * H_q +
                     q_head) *
               sm_scale)
            : 0.0f;
    s_m[tid] = -FLT_MAX;
    s_l[tid] = 0.0f;
  }
  __syncthreads();

  // Register accumulator O: each warp owns 64 D-columns (8 N-tiles of 8 cols)
  // across all 32 Q-rows (2 M-tiles of 16 rows) = 2 * 8 * 4 = 64 floats/thread.
  float o_acc[2][8][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      o_acc[mi][ni][0] = 0.0f;
      o_acc[mi][ni][1] = 0.0f;
      o_acc[mi][ni][2] = 0.0f;
      o_acc[mi][ni][3] = 0.0f;
    }
  }

  const int32_t prefix_offset = kv_len - T;
  const int32_t max_kv_pos = prefix_offset + q_start + q_len;
  const int32_t num_kv_tiles = (min(kv_len, max_kv_pos) + kBc - 1) / kBc;

  for (int32_t kv_tile = 0; kv_tile < num_kv_tiles; ++kv_tile) {
    const int32_t kv_start = kv_tile * kBc;
    const int32_t kv_tile_len = min(kBc, kv_len - kv_start);

    // 2. Load K_i8 [32, 256] from Paged INT8 KV Cache.
    for (int32_t idx = tid; idx < kBc * (kD / 16); idx += 128) {
      const int32_t c = idx >> 4;
      const int32_t d16 = (idx & 15) << 4;
      if (c < kv_tile_len) {
        const int32_t pos = kv_start + c;
        const int32_t phys_page = __ldg(page_table + (pos >> 4));
        const int32_t page_off = pos & 15;
        const size_t sc_idx =
            (static_cast<size_t>(phys_page) * H_kv + h_kv) * kKvPageSize +
            page_off;
        *reinterpret_cast<uint4 *>(&s_K[c][d16]) =
            __ldg(reinterpret_cast<const uint4 *>(k_cache + sc_idx * kD + d16));
        if (d16 == 0) {
          s_ksc[c] = __ldg(k_scales + sc_idx);
          s_vsc[c] = __ldg(v_scales + sc_idx);
        }
      } else {
        *reinterpret_cast<uint4 *>(&s_K[c][d16]) = make_uint4(0u, 0u, 0u, 0u);
        if (d16 == 0) {
          s_ksc[c] = 0.0f;
          s_vsc[c] = 0.0f;
        }
      }
    }
    __syncthreads();

    // 3. INT8 Tensor Core QK^T: S[32, 32] = Q_i8[32, 256] @ K_i8[32, 256]^T!
    //    8 tiles of (16x8) across 4 warps = 2 tiles/warp, 8 K-steps of k=32!
    for (int tile_id = warp_id; tile_id < 8; tile_id += 4) {
      const int32_t tm = (tile_id >> 2) * 16; // 0 or 16
      const int32_t tn = (tile_id & 3) * 8;   // 0, 8, 16, 24

      int32_t acc_s[4] = {0, 0, 0, 0};
      for (int32_t k = 0; k < kD; k += 32) {
        uint32_t a_reg[4], b_reg[2];
        const int32_t k0 = k + (tid_g << 2);
        a_reg[0] = *reinterpret_cast<const uint32_t *>(&s_Q[tm + group_id][k0]);
        a_reg[1] =
            *reinterpret_cast<const uint32_t *>(&s_Q[tm + group_id + 8][k0]);
        a_reg[2] =
            *reinterpret_cast<const uint32_t *>(&s_Q[tm + group_id][k0 + 16]);
        a_reg[3] = *reinterpret_cast<const uint32_t *>(
            &s_Q[tm + group_id + 8][k0 + 16]);

        b_reg[0] = *reinterpret_cast<const uint32_t *>(&s_K[tn + group_id][k0]);
        b_reg[1] =
            *reinterpret_cast<const uint32_t *>(&s_K[tn + group_id][k0 + 16]);

        mma_m16n8k32_s32_s8(acc_s, a_reg, b_reg, acc_s);
      }

      const int32_t r0 = tm + group_id;
      const int32_t r1 = r0 + 8;
      const int32_t c0 = tn + (tid_g << 1);
      const int32_t c1 = c0 + 1;
      auto write_s = [&](int32_t r, int32_t c, int32_t iv) {
        const int32_t q_pos = prefix_offset + q_start + r;
        const int32_t k_pos = kv_start + c;
        if (r < q_len && c < kv_tile_len && k_pos <= q_pos) {
          s_S[r][c] = static_cast<float>(iv) * (s_qsc[r] * s_ksc[c]);
        } else {
          s_S[r][c] = -FLT_MAX;
        }
      };
      write_s(r0, c0, acc_s[0]);
      write_s(r0, c1, acc_s[1]);
      write_s(r1, c0, acc_s[2]);
      write_s(r1, c1, acc_s[3]);
    }
    __syncthreads();

    // 4. Online Softmax across Bc=32 (4 warps handle 8 rows each, 32
    // lanes/row!).
    for (int32_t r = warp_id; r < kBr; r += 4) {
      const float val = s_S[r][lane];
      float row_max = val;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, offset));
      }
      const float m_prev = s_m[r];
      const float m_new = fmaxf(m_prev, row_max);
      const float alpha =
          (m_new > -FLT_MAX * 0.5f) ? __expf(m_prev - m_new) : 1.0f;
      const float p = (val > -FLT_MAX * 0.5f) ? __expf(val - m_new) : 0.0f;
      float row_sum = p;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        row_sum += __shfl_xor_sync(0xFFFFFFFFu, row_sum, offset);
      }
      if (lane == 0) {
        s_m[r] = m_new;
        s_l[r] = s_l[r] * alpha + row_sum;
        s_alpha[r] = alpha;
      }
      // Pre-multiply P[r, c] by v_scale[c] so V dequant is just int8 -> bf16!
      s_P[r][lane] = __float2bfloat16(p * s_vsc[lane]);
    }

    // Load V_i8 [32, 256] into s_K (reusing s_K buffer!).
    for (int32_t idx = tid; idx < kBc * (kD / 16); idx += 128) {
      const int32_t c = idx >> 4;
      const int32_t d16 = (idx & 15) << 4;
      if (c < kv_tile_len) {
        const int32_t pos = kv_start + c;
        const int32_t phys_page = __ldg(page_table + (pos >> 4));
        const int32_t page_off = pos & 15;
        const size_t sc_idx =
            (static_cast<size_t>(phys_page) * H_kv + h_kv) * kKvPageSize +
            page_off;
        *reinterpret_cast<uint4 *>(&s_K[c][d16]) =
            __ldg(reinterpret_cast<const uint4 *>(v_cache + sc_idx * kD + d16));
      } else {
        *reinterpret_cast<uint4 *>(&s_K[c][d16]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    // Rescale existing O accumulators by alpha for this tile.
    const float al0 = s_alpha[0 + group_id];
    const float al1 = s_alpha[8 + group_id];
    const float al2 = s_alpha[16 + group_id];
    const float al3 = s_alpha[24 + group_id];
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      o_acc[0][ni][0] *= al0;
      o_acc[0][ni][1] *= al0;
      o_acc[0][ni][2] *= al1;
      o_acc[0][ni][3] *= al1;
      o_acc[1][ni][0] *= al2;
      o_acc[1][ni][1] *= al2;
      o_acc[1][ni][2] *= al3;
      o_acc[1][ni][3] *= al3;
    }

    // 5. BF16 TC P @ V: 2 passes of 128 D-columns (cuts __syncthreads() in
    // HALF!).
    //    Pass p (0..1) covers d_base = p*128; warp w owns 32 cols [w*32 .. +31]
    //    (4 N-tiles per warp per pass = ALL 4 warps 100% active!).
    for (int p = 0; p < 2; ++p) {
      const int32_t d_base = p * 128;
      for (int32_t idx = tid; idx < kBc * 32; idx += 128) {
        const int32_t c = idx >> 5;
        const int32_t d4 = (idx & 31) << 2;
        const uint32_t v4 =
            *reinterpret_cast<const uint32_t *>(&s_K[c][d_base + d4]);
        const auto *vb = reinterpret_cast<const int8_t *>(&v4);
        s_V_T[d4 + 0][c] = __float2bfloat16(static_cast<float>(vb[0]));
        s_V_T[d4 + 1][c] = __float2bfloat16(static_cast<float>(vb[1]));
        s_V_T[d4 + 2][c] = __float2bfloat16(static_cast<float>(vb[2]));
        s_V_T[d4 + 3][c] = __float2bfloat16(static_cast<float>(vb[3]));
      }
      __syncthreads();

      const int32_t wn_off = warp_id * 32;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int32_t tm = mi * 16;
#pragma unroll
        for (int n_sub = 0; n_sub < 4; ++n_sub) {
          const int32_t ni = p * 4 + n_sub;
          const int32_t tn = wn_off + n_sub * 8;
          for (int32_t k = 0; k < kBc; k += 16) {
            uint32_t a_reg[4], b_reg[2];
            const int32_t k0 = k + (tid_g << 1);
            a_reg[0] =
                *reinterpret_cast<const uint32_t *>(&s_P[tm + group_id][k0]);
            a_reg[1] = *reinterpret_cast<const uint32_t *>(
                &s_P[tm + group_id + 8][k0]);
            a_reg[2] = *reinterpret_cast<const uint32_t *>(
                &s_P[tm + group_id][k0 + 8]);
            a_reg[3] = *reinterpret_cast<const uint32_t *>(
                &s_P[tm + group_id + 8][k0 + 8]);

            b_reg[0] =
                *reinterpret_cast<const uint32_t *>(&s_V_T[tn + group_id][k0]);
            b_reg[1] = *reinterpret_cast<const uint32_t *>(
                &s_V_T[tn + group_id][k0 + 8]);

            mma_m16n8k16_f32_bf16(o_acc[mi][ni], a_reg, b_reg, o_acc[mi][ni]);
          }
        }
      }
      __syncthreads();
    }
  }

  // 6. Epilogue: O / l + Fused Sigmoid Output Gate -> vectorized BF16 store!
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int32_t r0 = mi * 16 + group_id;
    const int32_t r1 = r0 + 8;
    const float inv_l0 =
        (r0 < q_len && s_l[r0] > 0.0f) ? (1.0f / s_l[r0]) : 0.0f;
    const float inv_l1 =
        (r1 < q_len && s_l[r1] > 0.0f) ? (1.0f / s_l[r1]) : 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
      for (int n_sub = 0; n_sub < 4; ++n_sub) {
        const int32_t ni = p * 4 + n_sub;
        const int32_t col = p * 128 + warp_id * 32 + n_sub * 8 + (tid_g << 1);
        if (r0 < q_len) {
          const size_t off =
              (static_cast<size_t>(q_start + r0) * H_q + q_head) * kD + col;
          float v0 = o_acc[mi][ni][0] * inv_l0;
          float v1 = o_acc[mi][ni][1] * inv_l0;
          if (q_gate != nullptr) {
            const __nv_bfloat162 g2 =
                *reinterpret_cast<const __nv_bfloat162 *>(q_gate + off);
            v0 *= sigmoid_f32(__bfloat162float(g2.x));
            v1 *= sigmoid_f32(__bfloat162float(g2.y));
          }
          *reinterpret_cast<__nv_bfloat162 *>(out_bf16 + off) =
              __floats2bfloat162_rn(v0, v1);
        }
        if (r1 < q_len) {
          const size_t off =
              (static_cast<size_t>(q_start + r1) * H_q + q_head) * kD + col;
          float v2 = o_acc[mi][ni][2] * inv_l1;
          float v3 = o_acc[mi][ni][3] * inv_l1;
          if (q_gate != nullptr) {
            const __nv_bfloat162 g2 =
                *reinterpret_cast<const __nv_bfloat162 *>(q_gate + off);
            v2 *= sigmoid_f32(__bfloat162float(g2.x));
            v3 *= sigmoid_f32(__bfloat162float(g2.y));
          }
          *reinterpret_cast<__nv_bfloat162 *>(out_bf16 + off) =
              __floats2bfloat162_rn(v2, v3);
        }
      }
    }
  }
}

} // namespace

Status launch_qknorm_mrope_int8_kv_append(
    const __nv_bfloat16 *q_in, const __nv_bfloat16 *k_in,
    const __nv_bfloat16 *v_in, const __nv_bfloat16 *q_norm_w,
    const __nv_bfloat16 *k_norm_w, const int32_t *pos_ids,
    const int32_t *slot_mapping, int8_t *q_i8_out, float *q_scales_out,
    PagedInt8KvCache &kv, int32_t num_tokens, const SparseAttnConfig &cfg,
    cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  if (cfg.head_dim != 256 || cfg.rotary_dim != 64) {
    return Status::error(-1,
                         "SparseAttn sm_86 requires head_dim=256, rotary=64");
  }
  dim3 grid(static_cast<unsigned int>(num_tokens),
            static_cast<unsigned int>(cfg.num_q_heads + 2 * cfg.num_kv_heads));
  qknorm_mrope_int8_kv_append_kernel<<<grid, 256, 0, stream>>>(
      q_in, k_in, v_in, q_norm_w, k_norm_w, pos_ids, slot_mapping, q_i8_out,
      q_scales_out, kv.k_cache, kv.k_scales, kv.v_cache, kv.v_scales,
      num_tokens, cfg.num_q_heads, cfg.num_kv_heads, cfg.rotary_dim,
      cfg.mrope_section[0], cfg.mrope_section[1], cfg.mrope_section[2],
      cfg.rope_theta, cfg.rms_norm_eps, cfg.rms_weight_offset);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_indexer_topk_blocks(
    const int8_t *q_idx_i8, const float *q_idx_scales, const float *q_idx_w,
    const int8_t *k_comp_i8, const float *k_comp_scale, int32_t num_tokens,
    int32_t num_comp_blocks, int32_t top_k_blocks, int32_t local_keep_blocks,
    SparseAttnWorkspace &ws, const SparseAttnConfig &cfg, cudaStream_t stream) {
  if (num_tokens <= 0 || num_comp_blocks <= 0)
    return Status::ok();
  if (cfg.indexer_n_heads != 4 || cfg.indexer_head_dim != 128) {
    return Status::error(-1, "Indexer sm_86 requires 4 heads x 128 dim");
  }
  if (num_comp_blocks > ws.max_comp_blocks) {
    return Status::error(-1, "num_comp_blocks exceeds workspace capacity");
  }

  const int32_t sblocks = (num_comp_blocks + 3) / 4;
  indexer_score_kernel<<<sblocks, 128, 0, stream>>>(
      q_idx_i8, q_idx_scales, q_idx_w, k_comp_i8, k_comp_scale, ws.idx_scores,
      num_tokens, num_comp_blocks);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  indexer_topk_hist_kernel<<<num_tokens, 512, 0, stream>>>(
      ws.idx_scores, ws.selected_blocks, num_comp_blocks, top_k_blocks,
      local_keep_blocks);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_int8_kv_flash_decode(
    const int8_t *q_i8, const float *q_scales, const __nv_bfloat16 *q_gate,
    const PagedInt8KvCache &kv, const int32_t *page_table, int32_t kv_len,
    const int32_t *selected_blocks, int32_t num_selected_blocks,
    int32_t num_tokens, __nv_bfloat16 *out_bf16, int8_t *out_int8,
    float *out_scales, SparseAttnWorkspace &ws, const SparseAttnConfig &cfg,
    cudaStream_t stream) {
  if (num_tokens <= 0 || kv_len <= 0)
    return Status::ok();
  if (cfg.head_dim != 256 || (cfg.num_q_heads / cfg.num_kv_heads) != 8) {
    return Status::error(-1,
                         "FlashDecode sm_86 requires GQA 8:1, head_dim=256");
  }

  const bool is_sparse =
      (selected_blocks != nullptr && num_selected_blocks > 0);
  const int32_t eff_kv = is_sparse ? (num_selected_blocks * 4) : kv_len;
  const int32_t total_tiles = (eff_kv + kKvPageSize - 1) / kKvPageSize;

  // Target full 68-SM saturation in split kernel (64 splits for T=1, 16 splits
  // for T=6 -> 96 blocks!) paired with 8-warp/head parallel combine!
  int32_t target_splits = (68 + num_tokens * cfg.num_kv_heads - 1) /
                          (num_tokens * cfg.num_kv_heads);
  target_splits = std::max(target_splits, 16);
  const int32_t num_splits =
      std::min({target_splits, total_tiles, ws.max_splits});

  dim3 grid(static_cast<unsigned int>(num_splits),
            static_cast<unsigned int>(num_tokens),
            static_cast<unsigned int>(cfg.num_kv_heads));
  if (is_sparse) {
    int8_kv_flash_decode_split_kernel<true><<<grid, 256, 0, stream>>>(
        q_i8, q_scales, kv.k_cache, kv.k_scales, kv.v_cache, kv.v_scales,
        page_table, selected_blocks, num_selected_blocks, kv_len, num_tokens,
        num_splits, cfg.num_q_heads, cfg.num_kv_heads, cfg.softmax_scale,
        ws.split_o, ws.split_m, ws.split_l);
  } else {
    int8_kv_flash_decode_split_kernel<false><<<grid, 256, 0, stream>>>(
        q_i8, q_scales, kv.k_cache, kv.k_scales, kv.v_cache, kv.v_scales,
        page_table, nullptr, 0, kv_len, num_tokens, num_splits, cfg.num_q_heads,
        cfg.num_kv_heads, cfg.softmax_scale, ws.split_o, ws.split_m,
        ws.split_l);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());

  __nv_bfloat16 *bf16_dst = (out_bf16 != nullptr) ? out_bf16 : ws.combine_bf16;
  if (bf16_dst == nullptr) {
    return Status::error(-1,
                         "FlashDecode requires out_bf16 or ws.combine_bf16");
  }
  dim3 cgrid(static_cast<unsigned int>(num_tokens),
             static_cast<unsigned int>(cfg.num_q_heads));
  int8_kv_flash_decode_combine_parallel_kernel<<<cgrid, 256, 0, stream>>>(
      ws.split_o, ws.split_m, ws.split_l, q_gate, bf16_dst, num_splits,
      cfg.num_q_heads);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  if (out_int8 != nullptr && out_scales != nullptr) {
    return quantize_bf16_to_int8_per_token(
        bf16_dst, out_int8, out_scales, num_tokens,
        cfg.num_q_heads * cfg.head_dim, stream);
  }
  return Status::ok();
}

Status launch_int8_kv_prefill_attn(
    const int8_t *q_i8, const float *q_scales, const __nv_bfloat16 *q_gate,
    const PagedInt8KvCache &kv, const int32_t *page_table, int32_t kv_len,
    int32_t num_tokens, __nv_bfloat16 *out_bf16, int8_t *out_int8,
    float *out_scales, const SparseAttnConfig &cfg, cudaStream_t stream) {
  if (num_tokens <= 0 || kv_len <= 0)
    return Status::ok();
  if (cfg.head_dim != 256) {
    return Status::error(-1, "Prefill INT8 TC Attn requires head_dim=256");
  }
  dim3 grid(static_cast<unsigned int>((num_tokens + 31) / 32),
            static_cast<unsigned int>(cfg.num_q_heads));
  int8_kv_prefill_mma_kernel<<<grid, 128, 0, stream>>>(
      q_i8, q_scales, q_gate, kv.k_cache, kv.k_scales, kv.v_cache, kv.v_scales,
      page_table, kv_len, num_tokens, cfg.num_q_heads, cfg.num_kv_heads,
      cfg.softmax_scale, out_bf16);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  if (out_int8 != nullptr && out_scales != nullptr) {
    return quantize_bf16_to_int8_per_token(
        out_bf16, out_int8, out_scales, num_tokens,
        cfg.num_q_heads * cfg.head_dim, stream);
  }
  return Status::ok();
}

} // namespace edgeng::kernels::sm86
