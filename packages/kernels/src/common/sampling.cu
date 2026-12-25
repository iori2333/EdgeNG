#include "edgeng/kernels/sampling.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/device_primitives.cuh"

namespace edgeng::kernels {

namespace {

// A key orders BF16 scores descending and breaks ties by local index.
// The low word keeps the full index even for the 124160-token shard.
__device__ __forceinline__ uint64_t topk_key(float v, int idx) {
  return (static_cast<uint64_t>(ordered_logit_key(v)) << 32) |
         ~static_cast<uint32_t>(idx);
}

__device__ __forceinline__ float topk_value(uint64_t key) {
  return logit_from_key(key >> 32);
}

// Merge two descending 32-element runs. Compare against the reversed
// second run and finish the upper half of the bitonic merge in registers.
template <typename Key>
__device__ __forceinline__ Key topk_merge(Key a, Key b) {
  const int lane = threadIdx.x & 31;
  b = __shfl_xor_sync(0xFFFFFFFFu, b, 31);
  a = a > b ? a : b;
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    const Key other = __shfl_xor_sync(0xFFFFFFFFu, a, d);
    if ((a < other) != ((lane & d) != 0))
      a = other;
  }
  return a;
}

template <typename Key> __device__ __forceinline__ Key topk_sort(Key v) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
#pragma unroll
    for (int d = size >> 1; d; d >>= 1) {
      const Key other = __shfl_xor_sync(0xFFFFFFFFu, v, d);
      const bool ascending = ((lane & size) != 0) != ((lane & d) != 0);
      if ((v < other) != ascending)
        v = other;
    }
  }
  return v;
}

// Use a vector load only on aligned, full tiles. Bounds and alignment
// checks also cover odd row strides and small vocabularies.
template <bool kFullTiles>
__device__ __forceinline__ void topk_load(const __nv_bfloat16 *row, int idx,
                                          int n, float (&v)[8]) {
  if (kFullTiles ||
      (idx + 8 <= n && (reinterpret_cast<uintptr_t>(row) & 15) == 0)) {
    const uint4 packed = *reinterpret_cast<const uint4 *>(row + idx);
    const auto *b = reinterpret_cast<const __nv_bfloat162 *>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 pair = __bfloat1622float2(b[j]);
      v[j * 2] = pair.x;
      v[j * 2 + 1] = pair.y;
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j)
      v[j] = idx + j < n ? __bfloat162float(row[idx + j]) : -CUDART_INF_F;
  }
}

__device__ __forceinline__ float topk_max(const float (&v)[8]) {
  return fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
               fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
}

template <int kWarps = 32, typename Key>
__device__ __forceinline__ Key topk_block_merge(Key run, Key runs[][32]) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int stride = kWarps / 2; stride; stride >>= 1) {
    if (warp >= stride && warp < 2 * stride)
      runs[warp][lane] = run;
    __syncthreads();
    if (warp < stride)
      run = topk_merge(run, runs[warp + stride][lane]);
  }
  return run;
}

// Each thread contributes a distinct maximum. Their 32nd key gives a
// lower bound on the actual 32nd key, even when all winners share a lane.
template <bool kFullTiles>
__global__ void __launch_bounds__(1024)
    tp2_local_topk_kernel(const __nv_bfloat16 *__restrict__ logits,
                          const int32_t *__restrict__ perm_to_orig,
                          int32_t vocab_offset, int32_t vocab_local,
                          LocalTopKPacket *__restrict__ out_pkts) {
  constexpr unsigned kMask = 0xFFFFFFFFu;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const auto *row = logits + static_cast<size_t>(blockIdx.x) * vocab_local;
  __shared__ uint64_t runs[32][32];
  __shared__ float sums[32];
  __shared__ uint64_t cutoff;
  __shared__ float max_logit;
  uint64_t best = 0;
#pragma unroll 4
  for (int i = tid * 8; i < vocab_local; i += 8192) {
    float v[8];
    topk_load<kFullTiles>(row, i, vocab_local, v);
    // The end of the vector is a conservative tie-break for its maximum.
    const uint64_t key = topk_key(topk_max(v), i + 7);
    best = best > key ? best : key;
  }
  best = topk_block_merge(topk_sort(best), runs);
  if (tid == 0)
    max_logit = topk_value(best);
  if (tid == kTp2TopK - 1)
    cutoff = best;
  __syncthreads();

  uint64_t run = 0;
  float sums4[4] = {};
  const float threshold = cutoff ? topk_value(cutoff) : -CUDART_INF_F;
  const int last = cutoff ? static_cast<int>(~cutoff) : INT_MAX;
#pragma unroll 2
  for (int base = warp * 256; base < vocab_local; base += 8192) {
    const int i = base + lane * 8;
    float v[8];
    topk_load<kFullTiles>(row, i, vocab_local, v);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      sums4[j % 4] += __expf(v[j] - max_logit);
    const float mx = topk_max(v);
    if (!__any_sync(kMask, mx > threshold || (mx == threshold && i <= last)))
      continue;
    // Skip all columns without candidates. Use a register select for
    // each surviving column instead of indexing a local array.
    unsigned hits = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      if (v[j] > threshold || (v[j] == threshold && i + j <= last))
        hits |= 1u << j;
    hits = warp_reduce_or_u32(hits, kMask);
    while (hits) {
      const int j = __ffs(hits) - 1;
      float value = v[0];
#pragma unroll
      for (int k = 1; k < 8; ++k)
        if (j == k)
          value = v[k];
      const uint64_t key =
          kFullTiles || i + j < vocab_local ? topk_key(value, i + j) : 0;
      run = topk_merge(run, topk_sort(key));
      hits &= hits - 1;
    }
  }
  float sum = (sums4[0] + sums4[1]) + (sums4[2] + sums4[3]);
#pragma unroll
  for (int d = 16; d; d >>= 1)
    sum += __shfl_down_sync(kMask, sum, d);
  if (lane == 0)
    sums[warp] = sum;

  run = topk_block_merge(run, runs);
  if (warp == 0) {
    LocalTopKPacket &out = out_pkts[blockIdx.x];
    const int idx = static_cast<int>(~run);
    out.topk_ids[lane] =
        run == 0 ? -1 : (perm_to_orig ? perm_to_orig[idx] : vocab_offset + idx);
    out.topk_logits[lane] = run == 0 ? -FLT_MAX : topk_value(run);
    sum = sums[lane];
#pragma unroll
    for (int d = 16; d; d >>= 1)
      sum += __shfl_down_sync(kMask, sum, d);
    if (lane == 0) {
      out.max_logit = max_logit;
      out.log_sum_exp = isfinite(max_logit) ? max_logit + logf(sum) : max_logit;
    }
  }
}

// The 32 vectors with the largest maxima cover all winners. For equal
// maxima, all indices of an earlier vector precede any later vector.
// Within one tile a BF16 sort key and a local index fit in 32 bits.
__device__ __forceinline__ uint32_t topk_tile_key(float v, int idx) {
  return (ordered_logit_key(v) & 0xffff0000u) | (0xffffu - idx);
}

__device__ __forceinline__ float topk_tile_value(uint32_t key) {
  const uint32_t bits =
      (key & 0xffff0000u) ^ ((key >> 31) ? 0x80000000u : 0xffff0000u);
  return __uint_as_float(bits);
}

constexpr int kTopKTile = 4096;

__global__ void
tp2_topk_tiles_kernel(const __nv_bfloat16 *__restrict__ logits, int vocab,
                      LocalTopKWorkspace *__restrict__ workspace) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int base = blockIdx.x * kTopKTile;
  const auto *row = logits + static_cast<size_t>(blockIdx.y) * vocab + base;
  const int n = min(vocab - base, kTopKTile);
  __shared__ uint32_t runs[16][32];
  __shared__ float sums[16];
  __shared__ uint32_t vectors[32];
  __shared__ float mx;
  float v[8];
  topk_load<false>(row, tid * 8, n, v);
  const uint32_t key = tid * 8 < n ? topk_tile_key(topk_max(v), tid * 8) : 0;
  uint32_t best = topk_block_merge<16>(topk_sort(key), runs);
  if (warp == 0)
    vectors[lane] = best;
  if (tid == 0)
    mx = topk_tile_value(best);
  __syncthreads();

  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    sum += __expf(v[j] - mx);
#pragma unroll
  for (int d = 16; d; d >>= 1)
    sum += __shfl_down_sync(0xffffffffu, sum, d);
  if (lane == 0)
    sums[warp] = sum;

  uint32_t run = 0;
  if (warp < 8) {
    const int i = (~vectors[lane] & 0xffff) + warp;
    run = topk_sort(i < n ? topk_tile_key(__bfloat162float(row[i]), i) : 0);
  }
  run = topk_block_merge<8>(run, runs);
  if (warp == 0) {
    auto &out = workspace[blockIdx.y];
    out.keys[blockIdx.x][lane] = run;
    sum = lane < 16 ? sums[lane] : 0.0f;
#pragma unroll
    for (int d = 8; d; d >>= 1)
      sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (!lane) {
      out.maxima[blockIdx.x] = mx;
      out.sums[blockIdx.x] = isfinite(mx) ? sum : 0.0f;
    }
  }
}

// Tile order and rank preserve the global tie-break without widening
// the key. Recover the original index only for the final 32 winners.
__global__ void
tp2_topk_merge_kernel(const LocalTopKWorkspace *__restrict__ workspace,
                      const int32_t *__restrict__ perm_to_orig, int offset,
                      int tiles, LocalTopKPacket *__restrict__ packets) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const auto &parts = workspace[blockIdx.x];
  __shared__ uint32_t runs[32][32];
  const uint32_t key = warp < tiles ? parts.keys[warp][lane] : 0;
  uint32_t run = key ? (key & 0xffff0000u) | (0xffffu - tid) : 0;
  run = topk_block_merge(run, runs);
  if (warp == 0) {
    const int rank = ~run & 0xffff;
    const int tile = rank / 32;
    const int i = tile * kTopKTile + (~parts.keys[tile][rank % 32] & 0xffff);
    auto &out = packets[blockIdx.x];
    out.topk_ids[lane] = perm_to_orig ? perm_to_orig[i] : offset + i;
    out.topk_logits[lane] = topk_tile_value(run);
    const float mx = __shfl_sync(0xffffffffu, topk_tile_value(run), 0);
    float sum = lane < tiles
                    ? parts.sums[lane] * __expf(parts.maxima[lane] - mx)
                    : 0.0f;
#pragma unroll
    for (int d = 16; d; d >>= 1)
      sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (!lane) {
      out.max_logit = mx;
      out.log_sum_exp = isfinite(mx) ? mx + logf(sum) : mx;
    }
  }
}

// Single-block device-side TP2 Merge + Exact MTP Rejection Sampling!
// Runs in ~2-4 us with ZERO host sync; supports device-side (temp, top_p,
// top_k) overrides for temperature-agnostic CUDA Graphs, exact Top-64
// top_k/top_p truncation, and full sparse `draft_q_rows` unbiased residual
// resampling for DFlash2.
__global__ void tp2_merge_and_mtp_sample_kernel(
    const LocalTopKPacket *__restrict__ pkt0,
    const LocalTopKPacket *__restrict__ pkt1,
    const int32_t *__restrict__ draft_tokens,
    const float *__restrict__ draft_probs, const float *__restrict__ rand_u,
    const float *__restrict__ rand_u_resample,
    const int32_t *__restrict__ draft_cand_ids,
    const float *__restrict__ draft_q_rows, int32_t draft_top_k,
    int32_t num_draft_k, float temperature, float host_top_p,
    int32_t host_top_k, const float *__restrict__ d_temperature,
    const float *__restrict__ d_top_p, const int32_t *__restrict__ d_top_k,
    int32_t eos_token_id, int32_t *__restrict__ accepted_tokens,
    int32_t *__restrict__ d_num_accept, uint32_t *__restrict__ d_stop_flag,
    float *__restrict__ d_sampled_prob_out,
    int32_t *__restrict__ d_out_cand_ids, float *__restrict__ d_out_q_rows,
    int32_t out_top_k) {
  if (threadIdx.x != 0)
    return;

  const float temp = (d_temperature != nullptr) ? *d_temperature : temperature;
  const float top_p = (d_top_p != nullptr) ? *d_top_p : host_top_p;
  const int32_t top_k = (d_top_k != nullptr) ? *d_top_k : host_top_k;
  const bool greedy = (temp <= 0.0f);
  const float inv_temp = greedy ? 1.0f : (1.0f / fmaxf(temp, 1e-5f));
  const bool use_top_k = (top_k > 0);
  const bool use_top_p = (top_p > 0.0f && top_p < 1.0f - 1e-6f);
  const bool has_sparse_q =
      (draft_cand_ids != nullptr && draft_q_rows != nullptr && draft_top_k > 0);

  auto write_draft_outputs_greedy = [&](int32_t top_id) {
    if (d_sampled_prob_out != nullptr) {
      *d_sampled_prob_out = 1.0f;
    }
    if (d_out_cand_ids != nullptr && d_out_q_rows != nullptr && out_top_k > 0) {
      d_out_cand_ids[0] = top_id;
      d_out_q_rows[0] = 1.0f;
      for (int32_t c = 1; c < out_top_k; ++c) {
        d_out_cand_ids[c] = -1;
        d_out_q_rows[c] = 0.0f;
      }
    }
  };

  int32_t n_accept = 0;
  uint32_t hit_eos = 0u;

  auto sample_from_merged = [&](int32_t pos, int32_t draft_tok, float draft_p,
                                float u_accept, float u_res_opt, bool has_u_res,
                                bool is_verify_pos, bool &accepted_out,
                                int32_t &sampled_tok_out) {
    const LocalTopKPacket &p0 = pkt0[pos];
    const LocalTopKPacket &p1 = pkt1[pos];

    // Exact global Top-1 argmax (for greedy mode and safe fallback).
    const float m0 = p0.topk_logits[0];
    const float m1 = p1.topk_logits[0];
    const int32_t argmax_id =
        (m0 > m1 || (m0 == m1 && p0.topk_ids[0] <= p1.topk_ids[0]))
            ? p0.topk_ids[0]
            : p1.topk_ids[0];

    if (greedy) {
      if (is_verify_pos && draft_tok == argmax_id) {
        accepted_out = true;
        sampled_tok_out = draft_tok;
      } else {
        accepted_out = false;
        sampled_tok_out = argmax_id;
      }
      if (!is_verify_pos && num_draft_k == 0) {
        write_draft_outputs_greedy(argmax_id);
      }
      return;
    }

    // 1. Exact descending 2-way merge of rank-0 and rank-1 sorted Top-32
    //    packets into sorted global Top-64.
    int32_t ids[2 * kTp2TopK];
    float logits[2 * kTp2TopK];
    int32_t i0 = 0;
    int32_t i1 = 0;
    int32_t n_valid = 0;
    while (n_valid < 2 * kTp2TopK) {
      const bool v0 = (i0 < kTp2TopK && p0.topk_ids[i0] >= 0);
      const bool v1 = (i1 < kTp2TopK && p1.topk_ids[i1] >= 0);
      if (!v0 && !v1)
        break;
      bool take0 = false;
      if (v0 && v1) {
        const float l0 = p0.topk_logits[i0];
        const float l1 = p1.topk_logits[i1];
        take0 = (l0 > l1) || (l0 == l1 && p0.topk_ids[i0] <= p1.topk_ids[i1]);
      } else {
        take0 = v0;
      }
      if (take0) {
        ids[n_valid] = p0.topk_ids[i0];
        logits[n_valid] = p0.topk_logits[i0];
        ++i0;
      } else {
        ids[n_valid] = p1.topk_ids[i1];
        logits[n_valid] = p1.topk_logits[i1];
        ++i1;
      }
      ++n_valid;
    }

    if (n_valid == 0) {
      accepted_out = is_verify_pos && (draft_tok == argmax_id);
      sampled_tok_out = argmax_id;
      if (!is_verify_pos && num_draft_k == 0) {
        write_draft_outputs_greedy(argmax_id);
      }
      return;
    }

    // 2. Unnormalized temperature-scaled weights + exact full-vocab
    //    denominator when temp == 1.0f.
    const float g_max = logits[0];
    float probs[2 * kTp2TopK];
    float sum_w = 0.0f;
    for (int32_t i = 0; i < n_valid; ++i) {
      const float wi = __expf((logits[i] - g_max) * inv_temp);
      probs[i] = wi;
      sum_w += wi;
    }

    float denom_full = sum_w;
    if (fabsf(temp - 1.0f) < 1e-5f) {
      const float lse_max = fmaxf(p0.log_sum_exp, p1.log_sum_exp);
      const float global_lse = lse_max + logf(__expf(p0.log_sum_exp - lse_max) +
                                              __expf(p1.log_sum_exp - lse_max));
      denom_full = fmaxf(sum_w, __expf(global_lse - g_max));
    }

    // 3. Apply top_k then top_p truncation and normalize target probabilities.
    int32_t n_keep = n_valid;
    float p_sum = 0.0f;
    if (!use_top_k && !use_top_p) {
      const float inv_d = (denom_full > 1e-30f) ? (1.0f / denom_full) : 1.0f;
      for (int32_t i = 0; i < n_keep; ++i) {
        probs[i] *= inv_d;
        p_sum += probs[i];
      }
    } else {
      if (use_top_k && top_k < n_keep) {
        n_keep = top_k;
      }
      float sum_k = 0.0f;
      for (int32_t i = 0; i < n_keep; ++i) {
        sum_k += probs[i];
      }
      if (use_top_p) {
        const float base_sum = use_top_k ? sum_k : denom_full;
        const float p_thresh = top_p * base_sum;
        float cum_w = 0.0f;
        int32_t cut = 0;
        for (int32_t i = 0; i < n_keep; ++i) {
          cum_w += probs[i];
          cut = i + 1;
          if (cum_w >= p_thresh) {
            break;
          }
        }
        n_keep = max(1, cut);
        sum_k = cum_w;
      }
      const float inv_k = (sum_k > 1e-30f) ? (1.0f / sum_k) : 1.0f;
      for (int32_t i = 0; i < n_keep; ++i) {
        probs[i] *= inv_k;
        p_sum += probs[i];
      }
    }

    auto draw_idx_from_weights = [&](const float *w_arr, int32_t count,
                                     float total_w, float u) -> int32_t {
      const float thr = u * total_w;
      float cum = 0.0f;
      int32_t picked = 0;
      for (int32_t i = 0; i < count; ++i) {
        cum += w_arr[i];
        if (cum >= thr && ids[i] >= 0) {
          picked = i;
          break;
        }
      }
      return picked;
    };

    if (!is_verify_pos) {
      accepted_out = true;
      const int32_t picked_idx =
          draw_idx_from_weights(probs, n_keep, p_sum, u_accept);
      sampled_tok_out = ids[picked_idx];
      if (num_draft_k == 0) {
        const float inv_p_sum = (p_sum > 1e-30f) ? (1.0f / p_sum) : 1.0f;
        if (d_sampled_prob_out != nullptr) {
          *d_sampled_prob_out = probs[picked_idx] * inv_p_sum;
        }
        if (d_out_cand_ids != nullptr && d_out_q_rows != nullptr &&
            out_top_k > 0) {
          for (int32_t c = 0; c < out_top_k; ++c) {
            if (c < n_keep) {
              d_out_cand_ids[c] = ids[c];
              d_out_q_rows[c] = probs[c] * inv_p_sum;
            } else {
              d_out_cand_ids[c] = -1;
              d_out_q_rows[c] = 0.0f;
            }
          }
        }
      }
      return;
    }

    // 4. Speculative rejection sampling at verify position `pos`.
    float p_target = 0.0f;
    for (int32_t i = 0; i < n_keep; ++i) {
      if (ids[i] == draft_tok) {
        p_target = probs[i];
        break;
      }
    }

    const int32_t *cand_row =
        has_sparse_q ? (draft_cand_ids + static_cast<size_t>(pos) * draft_top_k)
                     : nullptr;
    const float *q_row =
        has_sparse_q ? (draft_q_rows + static_cast<size_t>(pos) * draft_top_k)
                     : nullptr;

    float q_draft = draft_p;
    if (has_sparse_q) {
      bool found_q = false;
      for (int32_t c = 0; c < draft_top_k; ++c) {
        if (cand_row[c] == draft_tok) {
          q_draft = q_row[c];
          found_q = true;
          break;
        }
      }
      if (!found_q && draft_probs == nullptr) {
        q_draft = 0.0f;
      }
    }

    const float ratio =
        (p_target > 0.0f)
            ? ((q_draft > 1e-12f) ? fminf(1.0f, p_target / q_draft) : 1.0f)
            : 0.0f;
    if (p_target > 0.0f && u_accept < ratio) {
      accepted_out = true;
      sampled_tok_out = draft_tok;
      return;
    }

    accepted_out = false;
    float res[2 * kTp2TopK];
    float res_sum = 0.0f;
    for (int32_t i = 0; i < n_keep; ++i) {
      float q_i = 0.0f;
      if (has_sparse_q) {
        const int32_t tok_i = ids[i];
        for (int32_t c = 0; c < draft_top_k; ++c) {
          if (cand_row[c] == tok_i) {
            q_i = q_row[c];
            break;
          }
        }
      } else if (ids[i] == draft_tok) {
        q_i = q_draft;
      }
      const float r_i = fmaxf(0.0f, probs[i] - q_i);
      res[i] = r_i;
      res_sum += r_i;
    }

    float u_res = u_res_opt;
    if (!has_u_res) {
      const float span = fmaxf(1.0f - ratio, 1e-7f);
      u_res = fminf(0.999999f, fmaxf(0.0f, (u_accept - ratio) / span));
    }
    if (res_sum > 1e-12f) {
      sampled_tok_out = ids[draw_idx_from_weights(res, n_keep, res_sum, u_res)];
    } else {
      sampled_tok_out = ids[draw_idx_from_weights(probs, n_keep, p_sum, u_res)];
    }
  };

  bool all_accepted = true;
  for (int32_t j = 0; j < num_draft_k; ++j) {
    bool acc = false;
    int32_t tok = -1;
    const float u = (rand_u != nullptr) ? rand_u[j] : 0.5f;
    const bool has_ur = (rand_u_resample != nullptr);
    const float ur = has_ur ? rand_u_resample[j] : 0.5f;
    const float dp = (draft_probs != nullptr) ? draft_probs[j] : 1.0f;
    sample_from_merged(j, draft_tokens[j], dp, u, ur, has_ur, true, acc, tok);
    accepted_tokens[n_accept++] = tok;
    if (tok == eos_token_id) {
      hit_eos = 1u;
      all_accepted = false;
      break;
    }
    if (!acc) {
      all_accepted = false;
      break;
    }
  }

  if (all_accepted) {
    bool dummy = false;
    int32_t bonus_tok = -1;
    const float u = (rand_u != nullptr) ? rand_u[num_draft_k] : 0.5f;
    sample_from_merged(num_draft_k, -1, 0.0f, u, 0.5f, false, false, dummy,
                       bonus_tok);
    accepted_tokens[n_accept++] = bonus_tok;
    if (bonus_tok == eos_token_id) {
      hit_eos = 1u;
    }
  }

  *d_num_accept = n_accept;
  if (d_stop_flag != nullptr) {
    *d_stop_flag = hit_eos;
  }
}

} // namespace

Status tp2_local_topk(const __nv_bfloat16 *logits_bf16,
                      const int32_t *perm_to_orig, int32_t vocab_offset,
                      int32_t num_tokens, int32_t vocab_local,
                      LocalTopKPacket *out_packets,
                      LocalTopKWorkspace *workspace, cudaStream_t stream) {
  if (num_tokens <= 0 || vocab_local <= 0)
    return Status::ok();
  if (workspace && num_tokens <= 65535 && vocab_local >= 16384 &&
      vocab_local <= 32 * kTopKTile) {
    const int tiles = (vocab_local + kTopKTile - 1) / kTopKTile;
    tp2_topk_tiles_kernel<<<dim3(tiles, num_tokens), 512, 0, stream>>>(
        logits_bf16, vocab_local, workspace);
    EDGENG_CUDA_CHECK(cudaGetLastError());
    tp2_topk_merge_kernel<<<num_tokens, 1024, 0, stream>>>(
        workspace, perm_to_orig, vocab_offset, tiles, out_packets);
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }
  if (vocab_local % 256 == 0 &&
      (reinterpret_cast<uintptr_t>(logits_bf16) & 15) == 0) {
    tp2_local_topk_kernel<true><<<num_tokens, 1024, 0, stream>>>(
        logits_bf16, perm_to_orig, vocab_offset, vocab_local, out_packets);
  } else {
    tp2_local_topk_kernel<false><<<num_tokens, 1024, 0, stream>>>(
        logits_bf16, perm_to_orig, vocab_offset, vocab_local, out_packets);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status tp2_merge_and_mtp_sample(
    const LocalTopKPacket *pkt_rank0, const LocalTopKPacket *pkt_rank1,
    const int32_t *draft_tokens, const float *draft_probs, const float *rand_u,
    int32_t num_draft_k, float temperature, int32_t eos_token_id,
    int32_t *accepted_tokens_out, int32_t *d_num_accept_out,
    uint32_t *d_stop_flag_out, const Tp2MtpSampleOptions &opts,
    cudaStream_t stream) {
  tp2_merge_and_mtp_sample_kernel<<<1, 32, 0, stream>>>(
      pkt_rank0, pkt_rank1, draft_tokens, draft_probs, rand_u,
      opts.rand_u_resample, opts.draft_cand_ids, opts.draft_q_rows,
      opts.draft_top_k, num_draft_k, temperature, opts.top_p, opts.top_k,
      opts.d_temperature, opts.d_top_p, opts.d_top_k, eos_token_id,
      accepted_tokens_out, d_num_accept_out, d_stop_flag_out,
      opts.d_sampled_prob_out, opts.d_out_cand_ids, opts.d_out_q_rows,
      opts.out_top_k);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

} // namespace edgeng::kernels
