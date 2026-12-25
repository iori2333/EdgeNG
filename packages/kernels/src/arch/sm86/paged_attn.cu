#include "edgeng/kernels/arch/sm86.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/device_primitives.cuh"

namespace edgeng::kernels {

namespace {

__device__ __forceinline__ int32_t dp4a_s8(uint32_t a, uint32_t b, int32_t c) {
  return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
}

__device__ __forceinline__ int32_t mrope_axis_for_pair(int32_t pair,
                                                       int32_t sec0,
                                                       int32_t sec1,
                                                       int32_t sec2) {
  const int32_t tri = min(sec0, min(sec1, sec2));
  if (pair < 3 * tri) {
    return pair % 3;
  }
  const int32_t rem = pair - 3 * tri;
  if (rem < (sec0 - tri))
    return 0;
  if (rem < (sec0 - tri) + (sec1 - tri))
    return 1;
  return 2;
}

// ============================================================================
// Stage 1: Fused Q/K Per-Head RMSNorm + Interleaved MRoPE + INT8 KV Write
//   Grid: (num_tokens, H_q + 2 * H_kv)  [or (num_tokens, 2 * H_kv) if kv_only]
//   Block: kD threads (128 or 256)
// ============================================================================
template <int kD>
__global__ void paged_attn_write_kv_rope_kernel(
    const __nv_bfloat16 *__restrict__ q_in,
    const __nv_bfloat16 *__restrict__ k_in,
    const __nv_bfloat16 *__restrict__ v_in,
    const __nv_bfloat16 *__restrict__ q_norm_w,
    const __nv_bfloat16 *__restrict__ k_norm_w,
    const int32_t *__restrict__ pos_ids, int32_t pos_stride, int32_t pos_offset,
    const int32_t *__restrict__ d_pos_base, int32_t pos_base,
    const int32_t *__restrict__ slot_mapping,
    const int32_t *__restrict__ page_table,
    const int32_t *__restrict__ d_kv_len_before, int32_t kv_len_before,
    int8_t *__restrict__ q_i8_out, float *__restrict__ q_scales_out,
    int8_t *__restrict__ k_cache, float *__restrict__ k_scales,
    int8_t *__restrict__ v_cache, float *__restrict__ v_scales, int32_t H_q,
    int32_t H_kv, int32_t page_size, int32_t q_stride, int32_t kv_stride,
    int32_t rotary_dim, int32_t sec0, int32_t sec1, int32_t sec2,
    float rope_theta, float eps, float weight_offset, bool kv_only,
    const int32_t *__restrict__ d_valid_tokens) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (d_valid_tokens != nullptr && tok >= *d_valid_tokens)
    return;
  const int32_t blk_h = static_cast<int32_t>(blockIdx.y) + (kv_only ? H_q : 0);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = d & 31;
  const int32_t warp = d >> 5;
  constexpr int32_t kNumWarps = kD / 32;

  const bool is_q = (blk_h < H_q);
  const bool is_k = (blk_h >= H_q && blk_h < H_q + H_kv);
  const int32_t h_local =
      is_q ? blk_h : (is_k ? (blk_h - H_q) : (blk_h - H_q - H_kv));

  __shared__ float s_red[kNumWarps];
  __shared__ float s_rot[kD];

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

  if (is_q || is_k) {
    const __nv_bfloat16 *nw = is_q ? q_norm_w : k_norm_w;
    if (nw != nullptr) {
      float sq = val * val;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, offset);
      }
      if (lane == 0)
        s_red[warp] = sq;
      __syncthreads();
      if (warp == 0) {
        float v = (lane < kNumWarps) ? s_red[lane] : 0.0f;
#pragma unroll
        for (int offset = kNumWarps / 2; offset > 0; offset >>= 1) {
          v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
        }
        if (lane == 0)
          s_red[0] = rsqrtf(v * (1.0f / static_cast<float>(kD)) + eps);
      }
      __syncthreads();
      val = val * s_red[0] * (__bfloat162float(nw[d]) + weight_offset);
    }

    if (rotary_dim > 0) {
      if (d < rotary_dim) {
        s_rot[d] = val;
      }
      __syncthreads();
      if (d < rotary_dim) {
        const int32_t half_r = rotary_dim >> 1;
        const int32_t pair = (d < half_r) ? d : (d - half_r);
        int32_t pos_i = 0;
        if (pos_ids != nullptr) {
          const int32_t axis = (pos_stride > 0)
                                   ? mrope_axis_for_pair(pair, sec0, sec1, sec2)
                                   : 0;
          pos_i = pos_ids[static_cast<size_t>(axis) * pos_stride + tok] +
                  pos_offset;
        } else {
          const int32_t base =
              (d_pos_base != nullptr) ? (*d_pos_base) : pos_base;
          pos_i = base + tok + pos_offset;
        }
        const float inv_freq =
            powf(rope_theta, -2.0f * static_cast<float>(pair) /
                                 static_cast<float>(rotary_dim));
        float sin_a, cos_a;
        __sincosf(static_cast<float>(pos_i) * inv_freq, &sin_a, &cos_a);
        const float x0 = s_rot[pair];
        const float x1 = s_rot[pair + half_r];
        val = (d < half_r) ? (x0 * cos_a - x1 * sin_a)
                           : (x1 * cos_a + x0 * sin_a);
      }
    }
  }

  // Per-token per-head symmetric INT8 quantization.
  float mx = fabsf(val);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
  }
  if (lane == 0)
    s_red[warp] = mx;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kNumWarps) ? s_red[lane] : 0.0f;
#pragma unroll
    for (int offset = kNumWarps / 2; offset > 0; offset >>= 1) {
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
    int32_t slot = -1;
    if (slot_mapping != nullptr) {
      slot = slot_mapping[tok];
    } else if (page_table != nullptr) {
      const int32_t kv_b =
          (d_kv_len_before != nullptr) ? (*d_kv_len_before) : kv_len_before;
      const int32_t log_pos = kv_b + tok;
      const int32_t p_idx = log_pos / page_size;
      const int32_t p_off = log_pos - p_idx * page_size;
      const int32_t phys_p = page_table[p_idx];
      slot = phys_p * page_size + p_off;
    }
    if (slot < 0)
      return;
    const size_t base = (static_cast<size_t>(slot) * H_kv + h_local) * kD + d;
    if (is_k) {
      k_cache[base] = q8;
      if (d == 0) {
        k_scales[static_cast<size_t>(slot) * H_kv + h_local] = scale;
      }
    } else {
      v_cache[base] = q8;
      if (d == 0) {
        v_scales[static_cast<size_t>(slot) * H_kv + h_local] = scale;
      }
    }
  }
}

__device__ __forceinline__ const int32_t *
select_page_table(const PagedAttnBatchDesc &batch, int32_t b) {
  switch (b) {
  case 0:
    return batch.page_tables[0];
  case 1:
    return batch.page_tables[1];
  case 2:
    return batch.page_tables[2];
  default:
    return batch.page_tables[3];
  }
}

__device__ __forceinline__ int32_t
select_kv_len_before(const PagedAttnBatchDesc &batch, int32_t b) {
  if (batch.d_kv_lens_before != nullptr) {
    return batch.d_kv_lens_before[b];
  }
  switch (b) {
  case 0:
    return batch.kv_lens_before[0];
  case 1:
    return batch.kv_lens_before[1];
  case 2:
    return batch.kv_lens_before[2];
  default:
    return batch.kv_lens_before[3];
  }
}

__device__ __forceinline__ int32_t
select_pos_base(const PagedAttnBatchDesc &batch, int32_t b, int32_t kv_b) {
  if (batch.d_pos_bases != nullptr) {
    return batch.d_pos_bases[b];
  }
  int32_t pb = -1;
  switch (b) {
  case 0:
    pb = batch.pos_bases[0];
    break;
  case 1:
    pb = batch.pos_bases[1];
    break;
  case 2:
    pb = batch.pos_bases[2];
    break;
  default:
    pb = batch.pos_bases[3];
    break;
  }
  return (pb >= 0) ? pb : kv_b;
}

// Batched B=1..4 Graph-safe Q/K RMSNorm + 1D/uniform MRoPE + INT8 KV write.
template <int kD>
__global__ void paged_attn_write_kv_rope_batch_kernel(
    const __nv_bfloat16 *__restrict__ q_in,
    const __nv_bfloat16 *__restrict__ k_in,
    const __nv_bfloat16 *__restrict__ v_in,
    const __nv_bfloat16 *__restrict__ q_norm_w,
    const __nv_bfloat16 *__restrict__ k_norm_w, PagedAttnBatchDesc batch,
    int32_t tokens_per_slot, int8_t *__restrict__ q_i8_out,
    float *__restrict__ q_scales_out, int8_t *__restrict__ k_cache,
    float *__restrict__ k_scales, int8_t *__restrict__ v_cache,
    float *__restrict__ v_scales, int32_t H_q, int32_t H_kv, int32_t page_size,
    int32_t q_stride, int32_t kv_stride, int32_t rotary_dim, float rope_theta,
    float eps, float weight_offset) {
  const int32_t flat_tok = static_cast<int32_t>(blockIdx.x);
  const int32_t b = flat_tok / tokens_per_slot;
  const int32_t t_in_slot = flat_tok - b * tokens_per_slot;
  if (b >= batch.batch_size)
    return;

  const int32_t blk_h = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = d & 31;
  const int32_t warp = d >> 5;
  constexpr int32_t kNumWarps = kD / 32;

  const bool is_q = (blk_h < H_q);
  const bool is_k = (blk_h >= H_q && blk_h < H_q + H_kv);
  const int32_t h_local =
      is_q ? blk_h : (is_k ? (blk_h - H_q) : (blk_h - H_q - H_kv));

  __shared__ float s_red[kNumWarps];
  __shared__ float s_rot[kD];

  float val = 0.0f;
  if (is_q) {
    val = __bfloat162float(
        q_in[static_cast<size_t>(flat_tok) * q_stride + h_local * kD + d]);
  } else if (is_k) {
    val = __bfloat162float(
        k_in[static_cast<size_t>(flat_tok) * kv_stride + h_local * kD + d]);
  } else {
    val = __bfloat162float(
        v_in[static_cast<size_t>(flat_tok) * kv_stride + h_local * kD + d]);
  }

  const int32_t kv_b = select_kv_len_before(batch, b);

  if (is_q || is_k) {
    const __nv_bfloat16 *nw = is_q ? q_norm_w : k_norm_w;
    if (nw != nullptr) {
      float sq = val * val;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, offset);
      }
      if (lane == 0)
        s_red[warp] = sq;
      __syncthreads();
      if (warp == 0) {
        float v = (lane < kNumWarps) ? s_red[lane] : 0.0f;
#pragma unroll
        for (int offset = kNumWarps / 2; offset > 0; offset >>= 1) {
          v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
        }
        if (lane == 0)
          s_red[0] = rsqrtf(v * (1.0f / static_cast<float>(kD)) + eps);
      }
      __syncthreads();
      val = val * s_red[0] * (__bfloat162float(nw[d]) + weight_offset);
    }

    if (rotary_dim > 0) {
      if (d < rotary_dim)
        s_rot[d] = val;
      __syncthreads();
      if (d < rotary_dim) {
        const int32_t half_r = rotary_dim >> 1;
        const int32_t pair = (d < half_r) ? d : (d - half_r);
        const int32_t pos_b = select_pos_base(batch, b, kv_b);
        const float pos = static_cast<float>(pos_b + t_in_slot);
        const float inv_freq =
            powf(rope_theta, -2.0f * static_cast<float>(pair) /
                                 static_cast<float>(rotary_dim));
        float sin_a, cos_a;
        __sincosf(pos * inv_freq, &sin_a, &cos_a);
        const float x0 = s_rot[pair];
        const float x1 = s_rot[pair + half_r];
        val = (d < half_r) ? (x0 * cos_a - x1 * sin_a)
                           : (x1 * cos_a + x0 * sin_a);
      }
    }
  }

  float mx = fabsf(val);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
  }
  if (lane == 0)
    s_red[warp] = mx;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kNumWarps) ? s_red[lane] : 0.0f;
#pragma unroll
    for (int offset = kNumWarps / 2; offset > 0; offset >>= 1) {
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
    q_i8_out[(static_cast<size_t>(flat_tok) * H_q + h_local) * kD + d] = q8;
    if (d == 0) {
      q_scales_out[static_cast<size_t>(flat_tok) * H_q + h_local] = scale;
    }
  } else {
    const int32_t log_pos = kv_b + t_in_slot;
    const int32_t p_idx = log_pos / page_size;
    const int32_t p_off = log_pos - p_idx * page_size;
    const int32_t phys_p = select_page_table(batch, b)[p_idx];
    const int32_t slot = phys_p * page_size + p_off;
    const size_t base = (static_cast<size_t>(slot) * H_kv + h_local) * kD + d;
    if (is_k) {
      k_cache[base] = q8;
      if (d == 0) {
        k_scales[static_cast<size_t>(slot) * H_kv + h_local] = scale;
      }
    } else {
      v_cache[base] = q8;
      if (d == 0) {
        v_scales[static_cast<size_t>(slot) * H_kv + h_local] = scale;
      }
    }
  }
}

// ============================================================================
// Stage 2: Dense GQA Causal Prefill on INT8 Paged KV (FlashAttention-2 style)
//   - Grid: (ceil(T_q / 4), H_q), Block: 128 threads (4 warps = 4 Q rows)
//   - Cooperatively loads 16-token KV pages into SMEM (8.2 KB for D=256)
//   - Uses __dp4a for INT8 Q*K^T and online FP32 softmax + V accumulation
//   - Fuses optional sigmoid output gate before BF16 output
// ============================================================================
template <int kD, bool HasGate>
__global__ void __launch_bounds__(128, 4) paged_attn_prefill_kernel(
    const int8_t *__restrict__ q_i8, const float *__restrict__ q_scales,
    const __nv_bfloat16 *__restrict__ gate_bf16,
    const int8_t *__restrict__ k_cache, const float *__restrict__ k_scales,
    const int8_t *__restrict__ v_cache, const float *__restrict__ v_scales,
    const int32_t *__restrict__ page_table, int32_t kv_len_total, int32_t T_q,
    int32_t H_q, int32_t H_kv, int32_t page_size, int32_t gate_stride,
    float softmax_scale, __nv_bfloat16 *__restrict__ out_bf16) {
  constexpr int kPage = 16;
  constexpr int kWarps = 4;
  constexpr int kElemsPerLane = kD / 32; // 8 for D=256, 4 for D=128

  __shared__ alignas(16) int8_t s_K[kPage][kD];
  __shared__ alignas(16) int8_t s_V[kPage][kD];
  __shared__ float s_ks[kPage];
  __shared__ float s_vs[kPage];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;

  const int32_t q_row = static_cast<int32_t>(blockIdx.x) * kWarps + warp_id;
  const int32_t h_q = static_cast<int32_t>(blockIdx.y);
  const int32_t gqa_ratio = H_q / H_kv;
  const int32_t h_kv = h_q / gqa_ratio;

  const int32_t kv_len_before = kv_len_total - T_q;
  const int32_t max_q_in_block =
      min(T_q - 1, static_cast<int32_t>(blockIdx.x) * kWarps + (kWarps - 1));
  const int32_t block_kv_limit = kv_len_before + max_q_in_block + 1;
  const int32_t num_pages = (block_kv_limit + kPage - 1) / kPage;

  // Load this warp's Q vector (kElemsPerLane int8s = 1 or 2 uint32s) in regs.
  uint32_t q_reg[kElemsPerLane / 4];
  float q_sc_scaled = 0.0f;
  const int32_t my_kv_limit = (q_row < T_q) ? (kv_len_before + q_row + 1) : 0;
  if (q_row < T_q) {
    const int8_t *qp = q_i8 + (static_cast<size_t>(q_row) * H_q + h_q) * kD +
                       lane_id * kElemsPerLane;
#pragma unroll
    for (int i = 0; i < kElemsPerLane / 4; ++i) {
      q_reg[i] = reinterpret_cast<const uint32_t *>(qp)[i];
    }
    q_sc_scaled =
        q_scales[static_cast<size_t>(q_row) * H_q + h_q] * softmax_scale;
  }

  float m_i = -FLT_MAX;
  float l_i = 0.0f;
  float o_acc[kElemsPerLane];
#pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i)
    o_acc[i] = 0.0f;

  constexpr int kVec16PerRow = kD / 16; // 16 for D=256, 8 for D=128
  constexpr int kTotalVec16 = kPage * kVec16PerRow;

  for (int32_t p_idx = 0; p_idx < num_pages; ++p_idx) {
    const int32_t phys_p = page_table[p_idx];
    const int32_t page_base_slot = phys_p * page_size;
    const int32_t page_kv_base = p_idx * kPage;
    const int32_t valid_in_page = min(kPage, block_kv_limit - page_kv_base);

    // Cooperative coalesced load of K & V page into SMEM.
    for (int32_t idx = tid; idx < kTotalVec16; idx += 128) {
      const int32_t t = idx / kVec16PerRow;
      const int32_t c = idx - t * kVec16PerRow;
      if (t < valid_in_page) {
        const size_t slot = static_cast<size_t>(page_base_slot + t);
        const size_t off = (slot * H_kv + h_kv) * kD + c * 16;
        reinterpret_cast<uint4 *>(s_K[t])[c] =
            *reinterpret_cast<const uint4 *>(k_cache + off);
        reinterpret_cast<uint4 *>(s_V[t])[c] =
            *reinterpret_cast<const uint4 *>(v_cache + off);
      }
    }
    if (tid < kPage) {
      if (tid < valid_in_page) {
        const size_t sc_off =
            static_cast<size_t>(page_base_slot + tid) * H_kv + h_kv;
        s_ks[tid] = k_scales[sc_off];
        s_vs[tid] = v_scales[sc_off];
      } else {
        s_ks[tid] = 0.0f;
        s_vs[tid] = 0.0f;
      }
    }
    __syncthreads();

    if (q_row < T_q && page_kv_base < my_kv_limit) {
      const int32_t t_lim = min(kPage, my_kv_limit - page_kv_base);
      float scores[kPage];
      float page_max = -FLT_MAX;

      for (int32_t t = 0; t < t_lim; ++t) {
        const auto *kp = reinterpret_cast<const uint32_t *>(
            &s_K[t][lane_id * kElemsPerLane]);
        int32_t dot = 0;
#pragma unroll
        for (int i = 0; i < kElemsPerLane / 4; ++i) {
          dot = dp4a_s8(q_reg[i], kp[i], dot);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset);
        }
        const float s = static_cast<float>(dot) * q_sc_scaled * s_ks[t];
        scores[t] = s;
        page_max = fmaxf(page_max, s);
      }

      const float m_new = fmaxf(m_i, page_max);
      const float alpha = (m_i == -FLT_MAX) ? 0.0f : __expf(m_i - m_new);
      l_i *= alpha;
#pragma unroll
      for (int i = 0; i < kElemsPerLane; ++i)
        o_acc[i] *= alpha;

      for (int32_t t = 0; t < t_lim; ++t) {
        const float p = __expf(scores[t] - m_new);
        l_i += p;
        const float pv = p * s_vs[t];
        const int8_t *vp = &s_V[t][lane_id * kElemsPerLane];
#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
          o_acc[i] = fmaf(pv, static_cast<float>(vp[i]), o_acc[i]);
        }
      }
      m_i = m_new;
    }
    __syncthreads();
  }

  if (q_row >= T_q)
    return;

  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  const size_t out_base =
      (static_cast<size_t>(q_row) * H_q + h_q) * kD + lane_id * kElemsPerLane;
  const __nv_bfloat16 *gp =
      HasGate ? (gate_bf16 + static_cast<size_t>(q_row) * gate_stride +
                 h_q * kD + lane_id * kElemsPerLane)
              : nullptr;

#pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i) {
    float v = o_acc[i] * inv_l;
    if constexpr (HasGate) {
      v *= sigmoid_f32(__bfloat162float(gp[i]));
    }
    out_bf16[out_base + i] = __float2bfloat16(v);
  }
}

// ============================================================================
// Stage 3A: GQA-Shared Split-KV FlashDecoding (Single & Batched B=1..4, W=1..8)
//   - Grid: (num_splits, H_kv, total_q_tokens)
//   - Block: gqa_ratio * 32 threads (1 warp per Q head sharing the same H_kv!)
//   - Every KV page is loaded ONCE from GDDR6X into SMEM and reused across all
//     gqa_ratio Q heads (6x KV bandwidth reuse on Qwen3.5 TP2!).
//   - 100% CUDA Graph safe via device-side d_kv_lens!
// ============================================================================
template <int kD>
__global__ void paged_attn_decode_split_kernel(
    const int8_t *__restrict__ q_i8, const float *__restrict__ q_scales,
    const int8_t *__restrict__ k_cache, const float *__restrict__ k_scales,
    const int8_t *__restrict__ v_cache, const float *__restrict__ v_scales,
    PagedAttnBatchDesc batch, int32_t tokens_per_slot, int32_t num_splits,
    int32_t H_q, int32_t H_kv, int32_t page_size, float softmax_scale,
    float *__restrict__ split_o, float *__restrict__ split_m,
    float *__restrict__ split_l) {
  constexpr int kPage = 16;
  constexpr int kElemsPerLane = kD / 32;

  __shared__ alignas(16) int8_t s_K[kPage][kD];
  __shared__ alignas(16) int8_t s_V[kPage][kD];
  __shared__ float s_ks[kPage];
  __shared__ float s_vs[kPage];

  const int32_t split_id = static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
  const int32_t flat_tok = static_cast<int32_t>(blockIdx.z);
  const int32_t b = flat_tok / tokens_per_slot;
  const int32_t t_in_slot = flat_tok - b * tokens_per_slot;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5; // 0 .. gqa_ratio - 1
  const int32_t lane_id = tid & 31;
  const int32_t gqa_ratio = H_q / H_kv;
  const int32_t h_q = h_kv * gqa_ratio + warp_id;

  const int32_t kv_before = select_kv_len_before(batch, b);
  // Causal verify limit: token t_in_slot sees [0 .. kv_before + t_in_slot].
  const int32_t kv_limit = kv_before + t_in_slot + 1;
  const int32_t total_pages = (kv_limit + kPage - 1) / kPage;

  const int32_t pages_per_split = (total_pages + num_splits - 1) / num_splits;
  const int32_t p_begin = split_id * pages_per_split;
  const int32_t p_end = min(total_pages, p_begin + pages_per_split);

  const size_t meta_idx =
      (static_cast<size_t>(flat_tok) * H_q + h_q) * num_splits + split_id;
  if (p_begin >= p_end) {
    if (lane_id == 0) {
      split_m[meta_idx] = -FLT_MAX;
      split_l[meta_idx] = 0.0f;
    }
    return;
  }

  // Load this warp's Q head into registers.
  uint32_t q_reg[kElemsPerLane / 4];
  const int8_t *qp = q_i8 + (static_cast<size_t>(flat_tok) * H_q + h_q) * kD +
                     lane_id * kElemsPerLane;
#pragma unroll
  for (int i = 0; i < kElemsPerLane / 4; ++i) {
    q_reg[i] = reinterpret_cast<const uint32_t *>(qp)[i];
  }
  const float q_sc_scaled =
      q_scales[static_cast<size_t>(flat_tok) * H_q + h_q] * softmax_scale;

  float m_i = -FLT_MAX;
  float l_i = 0.0f;
  float o_acc[kElemsPerLane];
#pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i)
    o_acc[i] = 0.0f;

  const int32_t *pt = select_page_table(batch, b);
  constexpr int kVec16PerRow = kD / 16;
  constexpr int kTotalVec16 = kPage * kVec16PerRow;

  for (int32_t p_idx = p_begin; p_idx < p_end; ++p_idx) {
    const int32_t phys_p = pt[p_idx];
    const int32_t page_base_slot = phys_p * page_size;
    const int32_t page_kv_base = p_idx * kPage;
    const int32_t valid_in_page = min(kPage, kv_limit - page_kv_base);

    for (int32_t idx = tid; idx < kTotalVec16; idx += blockDim.x) {
      const int32_t t = idx / kVec16PerRow;
      const int32_t c = idx - t * kVec16PerRow;
      if (t < valid_in_page) {
        const size_t slot = static_cast<size_t>(page_base_slot + t);
        const size_t off = (slot * H_kv + h_kv) * kD + c * 16;
        reinterpret_cast<uint4 *>(s_K[t])[c] =
            *reinterpret_cast<const uint4 *>(k_cache + off);
        reinterpret_cast<uint4 *>(s_V[t])[c] =
            *reinterpret_cast<const uint4 *>(v_cache + off);
      }
    }
    if (tid < kPage) {
      if (tid < valid_in_page) {
        const size_t sc_off =
            static_cast<size_t>(page_base_slot + tid) * H_kv + h_kv;
        s_ks[tid] = k_scales[sc_off];
        s_vs[tid] = v_scales[sc_off];
      } else {
        s_ks[tid] = 0.0f;
        s_vs[tid] = 0.0f;
      }
    }
    __syncthreads();

    float scores[kPage];
    float page_max = -FLT_MAX;
    for (int32_t t = 0; t < valid_in_page; ++t) {
      const auto *kp =
          reinterpret_cast<const uint32_t *>(&s_K[t][lane_id * kElemsPerLane]);
      int32_t dot = 0;
#pragma unroll
      for (int i = 0; i < kElemsPerLane / 4; ++i) {
        dot = dp4a_s8(q_reg[i], kp[i], dot);
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset);
      }
      const float s = static_cast<float>(dot) * q_sc_scaled * s_ks[t];
      scores[t] = s;
      page_max = fmaxf(page_max, s);
    }

    const float m_new = fmaxf(m_i, page_max);
    const float alpha = (m_i == -FLT_MAX) ? 0.0f : __expf(m_i - m_new);
    l_i *= alpha;
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i)
      o_acc[i] *= alpha;

    for (int32_t t = 0; t < valid_in_page; ++t) {
      const float p = __expf(scores[t] - m_new);
      l_i += p;
      const float pv = p * s_vs[t];
      const auto *vp4 =
          reinterpret_cast<const uint32_t *>(&s_V[t][lane_id * kElemsPerLane]);
#pragma unroll
      for (int i = 0; i < kElemsPerLane / 4; ++i) {
        const uint32_t w = vp4[i];
        const int8_t b0 = static_cast<int8_t>(w & 0xFFu);
        const int8_t b1 = static_cast<int8_t>((w >> 8) & 0xFFu);
        const int8_t b2 = static_cast<int8_t>((w >> 16) & 0xFFu);
        const int8_t b3 = static_cast<int8_t>((w >> 24) & 0xFFu);
        o_acc[i * 4 + 0] = fmaf(pv, static_cast<float>(b0), o_acc[i * 4 + 0]);
        o_acc[i * 4 + 1] = fmaf(pv, static_cast<float>(b1), o_acc[i * 4 + 1]);
        o_acc[i * 4 + 2] = fmaf(pv, static_cast<float>(b2), o_acc[i * 4 + 2]);
        o_acc[i * 4 + 3] = fmaf(pv, static_cast<float>(b3), o_acc[i * 4 + 3]);
      }
    }
    m_i = m_new;
    __syncthreads();
  }

  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  float *dst_o = split_o + meta_idx * kD + lane_id * kElemsPerLane;
#pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i) {
    dst_o[i] = o_acc[i] * inv_l;
  }
  if (lane_id == 0) {
    split_m[meta_idx] = m_i;
    split_l[meta_idx] = l_i;
  }
}

// ============================================================================
// Stage 3B: Fused Split-KV Combine + Optional Sigmoid Gate + Optional INT8
//   - Grid: total_q_tokens (1 block/token), Block: 256 threads
//   - Writes out_bf16 (if WriteBf16) AND/OR out_i8 + out_scales (if WriteInt8)
//     in a SINGLE pass using SMEM for token-level absmax!
// ============================================================================
template <bool HasGate, bool WriteBf16, bool WriteInt8>
__global__ void __launch_bounds__(256, 4) paged_attn_decode_combine_kernel(
    const float *__restrict__ split_o, const float *__restrict__ split_m,
    const float *__restrict__ split_l,
    const __nv_bfloat16 *__restrict__ gate_bf16, int32_t num_splits,
    int32_t H_q, int32_t D, int32_t gate_stride,
    __nv_bfloat16 *__restrict__ out_bf16, int8_t *__restrict__ out_i8,
    float *__restrict__ out_scales) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t total_elems = H_q * D;

  // Precompute normalized split weights w[h][s] in SMEM once per head so each
  // of the 256 dims skips redundant split_m/split_l loads & expf calls!
  extern __shared__ float s_dyn[];
  float *s_w = s_dyn; // [H_q * num_splits]
  float *s_buf = s_w + static_cast<size_t>(H_q) * num_splits; // [H_q * D]
  __shared__ unsigned s_max[8];

  for (int32_t h = tid; h < H_q; h += 256) {
    const size_t meta_base = (static_cast<size_t>(tok) * H_q + h) * num_splits;
    float m_max = -FLT_MAX;
    for (int32_t s = 0; s < num_splits; ++s) {
      if (split_l[meta_base + s] > 0.0f) {
        m_max = fmaxf(m_max, split_m[meta_base + s]);
      }
    }
    float l_sum = 0.0f;
    for (int32_t s = 0; s < num_splits; ++s) {
      const float ls = split_l[meta_base + s];
      const float w = (ls > 0.0f && m_max > -FLT_MAX)
                          ? (ls * __expf(split_m[meta_base + s] - m_max))
                          : 0.0f;
      s_w[h * num_splits + s] = w;
      l_sum += w;
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (int32_t s = 0; s < num_splits; ++s) {
      s_w[h * num_splits + s] *= inv_l;
    }
  }
  __syncthreads();

  float local_max = 0.0f;
  for (int32_t idx = tid; idx < total_elems; idx += 256) {
    const int32_t h = idx / D;
    const int32_t d = idx - h * D;
    const size_t meta_base = (static_cast<size_t>(tok) * H_q + h) * num_splits;
    const float *hw = s_w + h * num_splits;

    float val = 0.0f;
    for (int32_t s = 0; s < num_splits; ++s) {
      const float w = hw[s];
      if (w > 0.0f) {
        val = fmaf(w, split_o[(meta_base + s) * D + d], val);
      }
    }
    if constexpr (HasGate) {
      const float g = __bfloat162float(
          gate_bf16[static_cast<size_t>(tok) * gate_stride + idx]);
      val *= sigmoid_f32(g);
    }

    if constexpr (WriteBf16) {
      out_bf16[static_cast<size_t>(tok) * total_elems + idx] =
          __float2bfloat16(val);
    }
    if constexpr (WriteInt8) {
      s_buf[idx] = val;
      local_max = fmaxf(local_max, fabsf(val));
    }
  }

  if constexpr (WriteInt8) {
    const unsigned bits = warp_reduce_max_u32(__float_as_uint(local_max));
    if (lane == 0)
      s_max[warp] = bits;
    __syncthreads();
    unsigned v = (lane < 8) ? s_max[lane] : 0u;
    const float gmax = __uint_as_float(warp_reduce_max_u32(v));
    const float scale = (gmax > 1e-8f) ? (gmax / 127.0f) : 1.0f;
    const float inv = (gmax > 1e-8f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0)
      out_scales[tok] = scale;

    int8_t *dst_q = out_i8 + static_cast<size_t>(tok) * total_elems;
    for (int32_t idx = tid; idx < total_elems; idx += 256) {
      int qi = __float2int_rn(s_buf[idx] * inv);
      dst_q[idx] = static_cast<int8_t>(max(-127, min(127, qi)));
    }
  }
}

// ============================================================================
// Stage 3B-Fast: Warp-Per-Head Register-Resident Split-KV Combine + Gate + Q8
//   - Grid: total_q_tokens, Block: H_q * 32 (1 warp / Q head, H_q <= 32)
//   - Parallel warp reduction for split weights + __ballot_sync active mask
//     skips all empty splits with ZERO branches & vectorized float4 loads!
//   - Zero dynamic SMEM (keeps all kD/32 elements in registers until store).
// ============================================================================
template <int kD, bool HasGate, bool WriteBf16, bool WriteInt8>
__global__ void paged_attn_decode_combine_warp_kernel(
    const float *__restrict__ split_o, const float *__restrict__ split_m,
    const float *__restrict__ split_l,
    const __nv_bfloat16 *__restrict__ gate_bf16, int32_t num_splits,
    int32_t H_q, int32_t gate_stride, __nv_bfloat16 *__restrict__ out_bf16,
    int8_t *__restrict__ out_i8, float *__restrict__ out_scales) {
  static_assert(kD == 128 || kD == 256, "kD must be 128 or 256");
  constexpr int kVec4 = kD / 128; // 2 for D=256, 1 for D=128
  constexpr int kElems = kD / 32; // 8 for D=256, 4 for D=128
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t h = tid >> 5;
  const int32_t lane = tid & 31;
  const size_t meta_base = (static_cast<size_t>(tok) * H_q + h) * num_splits;

  // Step 1: Parallel split-weight normalization across 32 lanes of the head's
  // warp (1 coalesced load instead of num_splits serial loads!).
  const bool in_range = (lane < num_splits);
  const float ll = in_range ? split_l[meta_base + lane] : 0.0f;
  const bool active = (ll > 0.0f);
  const float lm = active ? split_m[meta_base + lane] : -FLT_MAX;
  const float m_max = warp_reduce_max_f32(lm);
  const float w_raw =
      (active && m_max > -FLT_MAX) ? (ll * __expf(lm - m_max)) : 0.0f;
  const float l_sum = warp_reduce_sum_f32(w_raw);
  const float w_norm = (l_sum > 0.0f) ? (w_raw / l_sum) : 0.0f;
  uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, w_norm > 0.0f);

  // Step 2: Vectorized float4 accumulation over ONLY active splits!
  float vals[kElems];
#pragma unroll
  for (int i = 0; i < kElems; ++i)
    vals[i] = 0.0f;

  const int32_t d_off = lane * kElems;
  while (active_mask != 0u) {
    const int s = __ffs(active_mask) - 1;
    active_mask &= (active_mask - 1u);
    const float ws = __shfl_sync(0xFFFFFFFFu, w_norm, s);
    const float4 *src4 = reinterpret_cast<const float4 *>(
        split_o + (meta_base + s) * kD + d_off);
#pragma unroll
    for (int v = 0; v < kVec4; ++v) {
      const float4 x = src4[v];
      vals[v * 4 + 0] = fmaf(ws, x.x, vals[v * 4 + 0]);
      vals[v * 4 + 1] = fmaf(ws, x.y, vals[v * 4 + 1]);
      vals[v * 4 + 2] = fmaf(ws, x.z, vals[v * 4 + 2]);
      vals[v * 4 + 3] = fmaf(ws, x.w, vals[v * 4 + 3]);
    }
  }

  // Step 3: Optional vectorized BF16 sigmoid gate.
  if constexpr (HasGate) {
    const __nv_bfloat16 *gp =
        gate_bf16 + static_cast<size_t>(tok) * gate_stride + h * kD + d_off;
    if constexpr (kElems == 8) {
      const uint4 gv = *reinterpret_cast<const uint4 *>(gp);
      const auto *gb = reinterpret_cast<const __nv_bfloat16 *>(&gv);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        vals[i] *= sigmoid_f32(__bfloat162float(gb[i]));
      }
    } else {
      const uint2 gv = *reinterpret_cast<const uint2 *>(gp);
      const auto *gb = reinterpret_cast<const __nv_bfloat16 *>(&gv);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        vals[i] *= sigmoid_f32(__bfloat162float(gb[i]));
      }
    }
  }

  const size_t out_off =
      (static_cast<size_t>(tok) * H_q + h) * kD + static_cast<size_t>(d_off);

  if constexpr (WriteBf16) {
    if constexpr (kElems == 8) {
      uint4 ov;
      auto *ob = reinterpret_cast<__nv_bfloat16 *>(&ov);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        ob[i] = __float2bfloat16(vals[i]);
      *reinterpret_cast<uint4 *>(out_bf16 + out_off) = ov;
    } else {
      uint2 ov;
      auto *ob = reinterpret_cast<__nv_bfloat16 *>(&ov);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        ob[i] = __float2bfloat16(vals[i]);
      *reinterpret_cast<uint2 *>(out_bf16 + out_off) = ov;
    }
  }

  if constexpr (WriteInt8) {
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      local_max = fmaxf(local_max, fabsf(vals[i]));
    }
    __shared__ unsigned s_max[32];
    const unsigned bits = warp_reduce_max_u32(__float_as_uint(local_max));
    if (lane == 0)
      s_max[h] = bits;
    __syncthreads();
    const unsigned v = (lane < H_q) ? s_max[lane] : 0u;
    const float gmax = __uint_as_float(warp_reduce_max_u32(v));
    const float scale = (gmax > 1e-8f) ? (gmax / 127.0f) : 1.0f;
    const float inv = (gmax > 1e-8f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0)
      out_scales[tok] = scale;

    if constexpr (kElems == 8) {
      uint2 packed;
      auto *q = reinterpret_cast<int8_t *>(&packed);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        int qi = __float2int_rn(vals[i] * inv);
        q[i] = static_cast<int8_t>(max(-127, min(127, qi)));
      }
      *reinterpret_cast<uint2 *>(out_i8 + out_off) = packed;
    } else {
      uint32_t packed;
      auto *q = reinterpret_cast<int8_t *>(&packed);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int qi = __float2int_rn(vals[i] * inv);
        q[i] = static_cast<int8_t>(max(-127, min(127, qi)));
      }
      *reinterpret_cast<uint32_t *>(out_i8 + out_off) = packed;
    }
  }
}

Status launch_combine(const float *split_o, const float *split_m,
                      const float *split_l, const __nv_bfloat16 *gate_bf16,
                      int32_t total_tokens, int32_t num_splits, int32_t H_q,
                      int32_t D, int32_t gate_stride, __nv_bfloat16 *out_bf16,
                      const Sm86Traits::QuantAct *out_quant,
                      cudaStream_t stream) {
  const bool has_gate = (gate_bf16 != nullptr);
  const bool w_bf16 = (out_bf16 != nullptr);
  const bool w_i8 = (out_quant != nullptr && out_quant->is_valid());
  if (!w_bf16 && !w_i8) {
    return Status::error(-1,
                         "paged_attn_decode requires out_bf16 or out_quant");
  }
  int8_t *q_ptr = w_i8 ? out_quant->data : nullptr;
  float *s_ptr = w_i8 ? out_quant->scales : nullptr;

  if (H_q <= 32 && num_splits <= 32 && (D == 128 || D == 256) &&
      (!has_gate || (gate_stride % 8) == 0)) {
    const int32_t threads = H_q * 32;
    auto dispatch_warp = [&]<int kD, bool G, bool B, bool I>() {
      paged_attn_decode_combine_warp_kernel<kD, G, B, I>
          <<<total_tokens, threads, 0, stream>>>(
              split_o, split_m, split_l, gate_bf16, num_splits, H_q,
              gate_stride, out_bf16, q_ptr, s_ptr);
    };
    auto dispatch_flags = [&]<int kD>() {
      if (has_gate) {
        if (w_bf16 && w_i8)
          dispatch_warp.template operator()<kD, true, true, true>();
        else if (w_bf16)
          dispatch_warp.template operator()<kD, true, true, false>();
        else
          dispatch_warp.template operator()<kD, true, false, true>();
      } else {
        if (w_bf16 && w_i8)
          dispatch_warp.template operator()<kD, false, true, true>();
        else if (w_bf16)
          dispatch_warp.template operator()<kD, false, true, false>();
        else
          dispatch_warp.template operator()<kD, false, false, true>();
      }
    };
    if (D == 256)
      dispatch_flags.template operator()<256>();
    else
      dispatch_flags.template operator()<128>();
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }

  const size_t smem_bytes = (static_cast<size_t>(H_q) * num_splits +
                             (w_i8 ? static_cast<size_t>(H_q) * D : 0)) *
                            sizeof(float);

#define LAUNCH_COMB(G, B, I)                                                   \
  paged_attn_decode_combine_kernel<G, B, I>                                    \
      <<<total_tokens, 256, smem_bytes, stream>>>(                             \
          split_o, split_m, split_l, gate_bf16, num_splits, H_q, D,            \
          gate_stride, out_bf16, q_ptr, s_ptr)

  if (has_gate) {
    if (w_bf16 && w_i8) {
      LAUNCH_COMB(true, true, true);
    } else if (w_bf16) {
      LAUNCH_COMB(true, true, false);
    } else {
      LAUNCH_COMB(true, false, true);
    }
  } else {
    if (w_bf16 && w_i8) {
      LAUNCH_COMB(false, true, true);
    } else if (w_bf16) {
      LAUNCH_COMB(false, true, false);
    } else {
      LAUNCH_COMB(false, false, true);
    }
  }
#undef LAUNCH_COMB
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

} // namespace

Status Sm86KernelBackend::paged_attn_write_kv_rope(
    const PagedAttnWriteArgs<Sm86Traits> &a, cudaStream_t stream) const {
  if (a.num_tokens <= 0)
    return Status::ok();
  if (!a.cfg || !a.kv || !a.k_in || !a.v_in ||
      (!a.kv_only && (!a.q_in || !a.q_quant_out || !a.q_scales_out))) {
    return Status::error(-1, "Invalid args for sm86 paged_attn_write_kv_rope");
  }
  const auto &c = *a.cfg;
  if (c.head_dim != 128 && c.head_dim != 256) {
    return Status::error(-1, "sm86 paged_attn supports head_dim 128 or 256");
  }
  const int32_t q_stride =
      (c.q_row_stride > 0) ? c.q_row_stride : (c.num_q_heads * c.head_dim);
  const int32_t kv_stride =
      (c.kv_row_stride > 0) ? c.kv_row_stride : (c.num_kv_heads * c.head_dim);
  const int32_t head_blocks =
      a.kv_only ? (2 * c.num_kv_heads) : (c.num_q_heads + 2 * c.num_kv_heads);
  dim3 grid(static_cast<unsigned int>(a.num_tokens),
            static_cast<unsigned int>(head_blocks));

  if (c.head_dim == 256) {
    paged_attn_write_kv_rope_kernel<256><<<grid, 256, 0, stream>>>(
        a.q_in, a.k_in, a.v_in, a.q_norm_w, a.k_norm_w, a.pos_ids, a.pos_stride,
        a.pos_offset, a.d_pos_base, a.pos_base, a.slot_mapping, a.page_table,
        a.d_kv_len_before, a.kv_len_before, a.q_quant_out, a.q_scales_out,
        a.kv->k_cache, a.kv->k_scales, a.kv->v_cache, a.kv->v_scales,
        c.num_q_heads, c.num_kv_heads, a.kv->page_size, q_stride, kv_stride,
        c.rotary_dim, c.mrope_section[0], c.mrope_section[1],
        c.mrope_section[2], c.rope_theta, c.rms_norm_eps, c.rms_weight_offset,
        a.kv_only, a.d_valid_tokens);
  } else {
    paged_attn_write_kv_rope_kernel<128><<<grid, 128, 0, stream>>>(
        a.q_in, a.k_in, a.v_in, a.q_norm_w, a.k_norm_w, a.pos_ids, a.pos_stride,
        a.pos_offset, a.d_pos_base, a.pos_base, a.slot_mapping, a.page_table,
        a.d_kv_len_before, a.kv_len_before, a.q_quant_out, a.q_scales_out,
        a.kv->k_cache, a.kv->k_scales, a.kv->v_cache, a.kv->v_scales,
        c.num_q_heads, c.num_kv_heads, a.kv->page_size, q_stride, kv_stride,
        c.rotary_dim, c.mrope_section[0], c.mrope_section[1],
        c.mrope_section[2], c.rope_theta, c.rms_norm_eps, c.rms_weight_offset,
        a.kv_only, a.d_valid_tokens);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status Sm86KernelBackend::paged_attn_write_kv_rope_batch(
    const __nv_bfloat16 *q_in, const __nv_bfloat16 *k_in,
    const __nv_bfloat16 *v_in, const __nv_bfloat16 *q_norm_w,
    const __nv_bfloat16 *k_norm_w, const PagedAttnBatchDesc &batch,
    int32_t tokens_per_slot, int8_t *q_quant_out, float *q_scales_out,
    Sm86Traits::PagedKvCache &kv, const PagedAttnConfig &cfg,
    cudaStream_t stream) const {
  if (batch.batch_size <= 0 || tokens_per_slot <= 0)
    return Status::ok();
  if (batch.batch_size > kPagedAttnMaxBatch || !q_in || !k_in || !v_in ||
      !q_quant_out || !q_scales_out ||
      (cfg.head_dim != 128 && cfg.head_dim != 256)) {
    return Status::error(-1, "Invalid args for paged_attn_write_kv_rope_batch");
  }
  const int32_t q_stride = (cfg.q_row_stride > 0)
                               ? cfg.q_row_stride
                               : (cfg.num_q_heads * cfg.head_dim);
  const int32_t kv_stride = (cfg.kv_row_stride > 0)
                                ? cfg.kv_row_stride
                                : (cfg.num_kv_heads * cfg.head_dim);
  dim3 grid(static_cast<unsigned int>(batch.batch_size * tokens_per_slot),
            static_cast<unsigned int>(cfg.num_q_heads + 2 * cfg.num_kv_heads));
  if (cfg.head_dim == 256) {
    paged_attn_write_kv_rope_batch_kernel<256><<<grid, 256, 0, stream>>>(
        q_in, k_in, v_in, q_norm_w, k_norm_w, batch, tokens_per_slot,
        q_quant_out, q_scales_out, kv.k_cache, kv.k_scales, kv.v_cache,
        kv.v_scales, cfg.num_q_heads, cfg.num_kv_heads, kv.page_size, q_stride,
        kv_stride, cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps,
        cfg.rms_weight_offset);
  } else {
    paged_attn_write_kv_rope_batch_kernel<128><<<grid, 128, 0, stream>>>(
        q_in, k_in, v_in, q_norm_w, k_norm_w, batch, tokens_per_slot,
        q_quant_out, q_scales_out, kv.k_cache, kv.k_scales, kv.v_cache,
        kv.v_scales, cfg.num_q_heads, cfg.num_kv_heads, kv.page_size, q_stride,
        kv_stride, cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps,
        cfg.rms_weight_offset);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status
Sm86KernelBackend::paged_attn_prefill(const PagedAttnForwardArgs<Sm86Traits> &a,
                                      cudaStream_t stream) const {
  if (a.num_q_tokens <= 0)
    return Status::ok();
  if (!a.cfg || !a.kv || !a.q_quant || !a.q_scales || !a.page_table ||
      (!a.out_bf16 && !(a.out_quant && a.out_quant->is_valid()))) {
    return Status::error(-1, "Invalid args for sm86 paged_attn_prefill");
  }
  const auto &c = *a.cfg;
  if ((c.head_dim != 128 && c.head_dim != 256) ||
      (c.num_q_heads % c.num_kv_heads) != 0 || a.kv->page_size != 16) {
    return Status::error(-1, "Unsupported sm86 paged_attn_prefill geometry");
  }
  if (!a.out_bf16) {
    return Status::error(
        -1, "sm86 paged_attn_prefill requires out_bf16 buffer (also used when "
            "out_quant is requested)");
  }
  const int32_t gate_stride = (c.gate_row_stride > 0)
                                  ? c.gate_row_stride
                                  : (c.num_q_heads * c.head_dim);
  dim3 grid(static_cast<unsigned int>((a.num_q_tokens + 3) / 4),
            static_cast<unsigned int>(c.num_q_heads));
  const bool has_gate = (a.gate_bf16 != nullptr);

  if (c.head_dim == 256) {
    if (has_gate) {
      paged_attn_prefill_kernel<256, true><<<grid, 128, 0, stream>>>(
          a.q_quant, a.q_scales, a.gate_bf16, a.kv->k_cache, a.kv->k_scales,
          a.kv->v_cache, a.kv->v_scales, a.page_table, a.kv_len_total,
          a.num_q_tokens, c.num_q_heads, c.num_kv_heads, a.kv->page_size,
          gate_stride, c.softmax_scale, a.out_bf16);
    } else {
      paged_attn_prefill_kernel<256, false><<<grid, 128, 0, stream>>>(
          a.q_quant, a.q_scales, nullptr, a.kv->k_cache, a.kv->k_scales,
          a.kv->v_cache, a.kv->v_scales, a.page_table, a.kv_len_total,
          a.num_q_tokens, c.num_q_heads, c.num_kv_heads, a.kv->page_size,
          gate_stride, c.softmax_scale, a.out_bf16);
    }
  } else {
    if (has_gate) {
      paged_attn_prefill_kernel<128, true><<<grid, 128, 0, stream>>>(
          a.q_quant, a.q_scales, a.gate_bf16, a.kv->k_cache, a.kv->k_scales,
          a.kv->v_cache, a.kv->v_scales, a.page_table, a.kv_len_total,
          a.num_q_tokens, c.num_q_heads, c.num_kv_heads, a.kv->page_size,
          gate_stride, c.softmax_scale, a.out_bf16);
    } else {
      paged_attn_prefill_kernel<128, false><<<grid, 128, 0, stream>>>(
          a.q_quant, a.q_scales, nullptr, a.kv->k_cache, a.kv->k_scales,
          a.kv->v_cache, a.kv->v_scales, a.page_table, a.kv_len_total,
          a.num_q_tokens, c.num_q_heads, c.num_kv_heads, a.kv->page_size,
          gate_stride, c.softmax_scale, a.out_bf16);
    }
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());

  if (a.out_quant != nullptr && a.out_quant->is_valid()) {
    return quantize_act(a.out_bf16, *a.out_quant, a.num_q_tokens,
                        c.num_q_heads * c.head_dim, stream);
  }
  return Status::ok();
}

Status
Sm86KernelBackend::paged_attn_decode(const PagedAttnForwardArgs<Sm86Traits> &a,
                                     cudaStream_t stream) const {
  if (a.num_q_tokens <= 0)
    return Status::ok();
  if (!a.cfg || !a.kv || !a.ws) {
    return Status::error(-1, "Invalid args for sm86 paged_attn_decode");
  }
  PagedAttnBatchDesc batch{};
  batch.batch_size = 1;
  batch.page_tables[0] = a.page_table;
  // Convert kv_len_total -> kv_len_before for batch kernel:
  // If d_kv_len_total is passed, note batch expects kv_lens_before, so handle
  // single-slot directly when d_kv_len_total != nullptr via caller passing
  // kv_len_before in batch, OR adjust below cleanly.
  if (a.d_kv_len_total != nullptr) {
    // Device-side kv_len_total includes num_q_tokens; we use a tiny trick:
    // caller should pass paged_attn_decode_batch with d_kv_lens_before for
    // Graph capture, or for single-slot we allow d_kv_len_total to mean
    // kv_len_before when tokens_per_slot == 1? Better: make semantics crystal
    // clear! Let's check: in decode_split_kernel, kv_limit = kv_before +
    // t_in_slot + 1. So for single-slot host kv_len_total, kv_before =
    // kv_len_total - num_q_tokens.
    return Status::error(
        -1, "Use paged_attn_decode_batch with d_kv_lens_before for device-side "
            "Graph lengths");
  }
  batch.kv_lens_before[0] = a.kv_len_total - a.num_q_tokens;
  return paged_attn_decode_batch(a.q_quant, a.q_scales, a.gate_bf16, *a.kv,
                                 batch, a.num_q_tokens, a.out_bf16, a.out_quant,
                                 *a.ws, *a.cfg, stream);
}

Status Sm86KernelBackend::paged_attn_decode_batch(
    const int8_t *q_quant, const float *q_scales,
    const __nv_bfloat16 *gate_bf16, const Sm86Traits::PagedKvCache &kv,
    const PagedAttnBatchDesc &batch, int32_t tokens_per_slot,
    __nv_bfloat16 *out_bf16, const QuantAct *out_quant, PagedAttnWorkspace &ws,
    const PagedAttnConfig &cfg, cudaStream_t stream) const {
  if (batch.batch_size <= 0 || tokens_per_slot <= 0)
    return Status::ok();
  const int32_t total_tokens = batch.batch_size * tokens_per_slot;
  const int32_t gqa_ratio = cfg.num_q_heads / cfg.num_kv_heads;
  if (batch.batch_size > kPagedAttnMaxBatch || !q_quant || !q_scales ||
      !ws.split_o || !ws.split_m || !ws.split_l || ws.max_splits <= 0 ||
      ws.max_tokens < total_tokens ||
      (cfg.num_q_heads % cfg.num_kv_heads) != 0 || gqa_ratio <= 0 ||
      gqa_ratio > 16 || kv.page_size != 16 ||
      (cfg.head_dim != 128 && cfg.head_dim != 256)) {
    return Status::error(-1, "Invalid args for sm86 paged_attn_decode_batch");
  }

  int32_t num_splits = std::min<int32_t>(ws.max_splits, 32);
  if (batch.d_kv_lens_before == nullptr) {
    int32_t max_kv = 1;
    for (int32_t b = 0; b < batch.batch_size; ++b) {
      max_kv = std::max(max_kv, batch.kv_lens_before[b] + tokens_per_slot);
    }
    const int32_t max_pages = (max_kv + 15) / 16;
    const int32_t par = std::max<int32_t>(1, cfg.num_kv_heads * total_tokens);
    // Target >= 4 blocks/SM (272 blocks) for long contexts while keeping
    // <= 32 splits for the single-warp ballot combine kernel.
    const int32_t by_sm = (272 + par - 1) / par;
    const int32_t by_pages = (max_pages + 3) / 4;
    const int32_t ideal_splits = std::max<int32_t>(
        1, std::min<int32_t>(max_pages, std::max(by_sm, by_pages)));
    num_splits = std::max<int32_t>(1, std::min(num_splits, ideal_splits));
  } else {
    num_splits = std::min<int32_t>(ws.max_splits, 16);
  }

  dim3 grid(static_cast<unsigned int>(num_splits),
            static_cast<unsigned int>(cfg.num_kv_heads),
            static_cast<unsigned int>(total_tokens));
  const int32_t threads = gqa_ratio * 32;

  if (cfg.head_dim == 256) {
    paged_attn_decode_split_kernel<256><<<grid, threads, 0, stream>>>(
        q_quant, q_scales, kv.k_cache, kv.k_scales, kv.v_cache, kv.v_scales,
        batch, tokens_per_slot, num_splits, cfg.num_q_heads, cfg.num_kv_heads,
        kv.page_size, cfg.softmax_scale, ws.split_o, ws.split_m, ws.split_l);
  } else {
    paged_attn_decode_split_kernel<128><<<grid, threads, 0, stream>>>(
        q_quant, q_scales, kv.k_cache, kv.k_scales, kv.v_cache, kv.v_scales,
        batch, tokens_per_slot, num_splits, cfg.num_q_heads, cfg.num_kv_heads,
        kv.page_size, cfg.softmax_scale, ws.split_o, ws.split_m, ws.split_l);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());

  const int32_t gate_stride = (cfg.gate_row_stride > 0)
                                  ? cfg.gate_row_stride
                                  : (cfg.num_q_heads * cfg.head_dim);
  return launch_combine(ws.split_o, ws.split_m, ws.split_l, gate_bf16,
                        total_tokens, num_splits, cfg.num_q_heads, cfg.head_dim,
                        gate_stride, out_bf16, out_quant, stream);
}

} // namespace edgeng::kernels
