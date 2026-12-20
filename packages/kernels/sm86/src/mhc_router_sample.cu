#include "edgeng/kernels/sm86/mhc_router_sample.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/sm86/nvfp4_math.cuh"

namespace edgeng::kernels::sm86 {

namespace {

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

// ============================================================================
// 1. Fused mHC 4-Stream Pre-Mix & Post-Inject
// ============================================================================
// Grid = num_tokens, Block = 256 threads.
// Each thread processes 4 streams * (H / 256) elements with uint4 (8 BF16)
// loads and simultaneously accumulates the 4 dot products for `alpha_inj[t,
// 0..3]`!
__global__ void
mhc_pre_mix_kernel(__nv_bfloat16 *__restrict__ x_hc,
                   const __nv_bfloat16 *__restrict__ mix_up,
                   const __nv_bfloat16 *__restrict__ hc_normed,
                   const __nv_bfloat16 *__restrict__ block_inj_w,
                   __nv_bfloat16 *__restrict__ sub_in,
                   float *__restrict__ alpha_inj, int32_t H) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t H4 = H * kHcStreams; // 8192
  const int32_t vec_h = H >> 3;      // 256 uint4s per stream
  const int32_t vec_h4 = H4 >> 3;    // 1024 uint4s across 4 streams

  auto *x_row = reinterpret_cast<uint4 *>(x_hc + static_cast<size_t>(tok) * H4);
  const auto *m_row =
      reinterpret_cast<const uint4 *>(mix_up + static_cast<size_t>(tok) * H4);
  auto *sub_row =
      reinterpret_cast<uint4 *>(sub_in + static_cast<size_t>(tok) * H);

  // 1. In-place x_hc += mix_up and extract stream 0 into sub_in.
  for (int32_t i = tid; i < vec_h4; i += blockDim.x) {
    const uint4 xv = x_row[i];
    const uint4 mv = m_row[i];
    const auto *xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);
    const auto *mb = reinterpret_cast<const __nv_bfloat162 *>(&mv);
    uint4 out_v;
    auto *ob = reinterpret_cast<__nv_bfloat162 *>(&out_v);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      ob[k] = __hadd2(xb[k], mb[k]);
    }
    x_row[i] = out_v;
    if (i < vec_h) {
      sub_row[i] = out_v;
    }
  }

  // 2. Simultaneously compute alpha_inj[tok, 0..3] = hc_normed @ block_inj_w^T.
  if (hc_normed != nullptr && block_inj_w != nullptr && alpha_inj != nullptr) {
    const auto *n_row = reinterpret_cast<const uint4 *>(
        hc_normed + static_cast<size_t>(tok) * H4);
    float dot[kHcStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int32_t i = tid; i < vec_h4; i += blockDim.x) {
      const uint4 nv = n_row[i];
      const auto *nb = reinterpret_cast<const __nv_bfloat162 *>(&nv);
      float nf[8];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f2 = __bfloat1622float2(nb[k]);
        nf[k * 2 + 0] = f2.x;
        nf[k * 2 + 1] = f2.y;
      }
#pragma unroll
      for (int s = 0; s < kHcStreams; ++s) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(
                                   block_inj_w + static_cast<size_t>(s) * H4) +
                               i);
        const auto *wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 w2 = __bfloat1622float2(wb[k]);
          dot[s] = fmaf(nf[k * 2 + 0], w2.x, dot[s]);
          dot[s] = fmaf(nf[k * 2 + 1], w2.y, dot[s]);
        }
      }
    }

    __shared__ float s_dot[kHcStreams][8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int s = 0; s < kHcStreams; ++s) {
      float v = dot[s];
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
      }
      if (lane == 0)
        s_dot[s][warp] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < kHcStreams) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w)
        total += s_dot[lane][w];
      alpha_inj[static_cast<size_t>(tok) * kHcStreams + lane] = total;
    }
  }
}

// Post-sublayer 3-way fused reduce + shared expert gate + 4-stream inject.
// Grid = num_tokens, Block = 256 threads (each thread handles 8 dims for
// H=2048).
__global__ void
mhc_post_inject_kernel(__nv_bfloat16 *__restrict__ x_hc,
                       const __nv_bfloat16 *__restrict__ sub_out,
                       const __nv_bfloat16 *__restrict__ peer_out,
                       const __nv_bfloat16 *__restrict__ shared_out,
                       const float *__restrict__ shared_gate_logit,
                       const float *__restrict__ alpha_inj, int32_t H) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t vec_h = H >> 3;
  const int32_t H4 = H * kHcStreams;

  const float sg = (shared_out != nullptr && shared_gate_logit != nullptr)
                       ? sigmoid_f32(shared_gate_logit[tok])
                       : 1.0f;
  const float a0 = alpha_inj[static_cast<size_t>(tok) * kHcStreams + 0];
  const float a1 = alpha_inj[static_cast<size_t>(tok) * kHcStreams + 1];
  const float a2 = alpha_inj[static_cast<size_t>(tok) * kHcStreams + 2];
  const float a3 = alpha_inj[static_cast<size_t>(tok) * kHcStreams + 3];
  const float alphas[4] = {a0, a1, a2, a3};

  const auto *sub_v =
      reinterpret_cast<const uint4 *>(sub_out + static_cast<size_t>(tok) * H);
  const auto *peer_v = (peer_out != nullptr)
                           ? reinterpret_cast<const uint4 *>(
                                 peer_out + static_cast<size_t>(tok) * H)
                           : nullptr;
  const auto *sh_v = (shared_out != nullptr)
                         ? reinterpret_cast<const uint4 *>(
                               shared_out + static_cast<size_t>(tok) * H)
                         : nullptr;
  auto *xhc_base =
      reinterpret_cast<uint4 *>(x_hc + static_cast<size_t>(tok) * H4);

  for (int32_t i = tid; i < vec_h; i += blockDim.x) {
    const uint4 sv = sub_v[i];
    const auto *sb = reinterpret_cast<const __nv_bfloat162 *>(&sv);
    float y[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f2 = __bfloat1622float2(sb[k]);
      y[k * 2 + 0] = f2.x;
      y[k * 2 + 1] = f2.y;
    }
    if (peer_v != nullptr) {
      const uint4 pv = peer_v[i];
      const auto *pb = reinterpret_cast<const __nv_bfloat162 *>(&pv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f2 = __bfloat1622float2(pb[k]);
        y[k * 2 + 0] += f2.x;
        y[k * 2 + 1] += f2.y;
      }
    }
    if (sh_v != nullptr) {
      const uint4 gv = sh_v[i];
      const auto *gb = reinterpret_cast<const __nv_bfloat162 *>(&gv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f2 = __bfloat1622float2(gb[k]);
        y[k * 2 + 0] = fmaf(sg, f2.x, y[k * 2 + 0]);
        y[k * 2 + 1] = fmaf(sg, f2.y, y[k * 2 + 1]);
      }
    }

#pragma unroll
    for (int s = 0; s < kHcStreams; ++s) {
      const float al = alphas[s];
      uint4 xv = xhc_base[s * vec_h + i];
      auto *xb = reinterpret_cast<__nv_bfloat162 *>(&xv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 x2 = __bfloat1622float2(xb[k]);
        xb[k] = __floats2bfloat162_rn(fmaf(al, y[k * 2 + 0], x2.x),
                                      fmaf(al, y[k * 2 + 1], x2.y));
      }
      xhc_base[s * vec_h + i] = xv;
    }
  }
}

// ============================================================================
// 2. Fused FP32 MoE Top-8 Router + EP2 Local Filter + Permute Builder
// ============================================================================
// One warp per (token, expert). Independent partial sums hide the FFMA
// latency while the four warps in a CTA share one activation row.
__global__ void moe_router_small_t_gemv_kernel(
    const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ w,
    float *__restrict__ logits, int32_t H, int32_t num_experts) {
  const int lane = threadIdx.x & 31;
  const int e = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (e >= num_experts)
    return;
  const int tok = blockIdx.y;
  const auto *x_row = reinterpret_cast<const uint4 *>(x + tok * H);
  const auto *w_row = reinterpret_cast<const uint4 *>(w + e * H);
  float dot[4] = {};
#pragma unroll 4
  for (int i = lane; i < H / 8; i += 32) {
    const uint4 xv = x_row[i];
    const uint4 wv = w_row[i];
    const auto *xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);
    const auto *wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 xf = __bfloat1622float2(xb[k]);
      const float2 wf = __bfloat1622float2(wb[k]);
      dot[k] = fmaf(xf.y, wf.y, fmaf(xf.x, wf.x, dot[k]));
    }
  }
  float sum = (dot[0] + dot[1]) + (dot[2] + dot[3]);
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, d);
  if (lane == 0)
    logits[tok * num_experts + e] = sum;
}

// Order finite FP32 logits as unsigned integers for SM86 warp REDUX.
__device__ __forceinline__ uint32_t ordered_logit_key(float v) {
  const uint32_t bits = __float_as_uint(v);
  return (v == 0.0f) ? 0x80000000u
                     : bits ^ ((bits >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}

__device__ __forceinline__ float logit_from_key(uint32_t key) {
  return __uint_as_float(key ^ ((key >> 31) ? 0x80000000u : 0xFFFFFFFFu));
}

struct RouterChoice {
  int id;
  float weight;
};

// Rank the logits before exponentiation. For a renormalized Top-8 the
// full softmax denominator cancels, so only eight lanes need an exp.
__device__ __forceinline__ RouterChoice router_select(const float *row,
                                                      int num_experts,
                                                      bool renormalize) {
  constexpr unsigned kMask = 0xFFFFFFFFu;
  const int lane = threadIdx.x & 31;
  uint32_t keys[8];
  float logits[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int e = lane + i * 32;
    logits[i] = e < num_experts ? row[e] : -FLT_MAX;
    keys[i] = e < num_experts ? ordered_logit_key(logits[i]) : 0;
  }

  float mx = 0.0f;
  float selected = 0.0f;
  int id = -1;
#pragma unroll
  for (int k = 0; k < kRouterTopK; ++k) {
    uint32_t best = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      best = max(best, keys[i]);
    best = __reduce_max_sync(kMask, best);
    int e = 256;
#pragma unroll
    for (int i = 7; i >= 0; --i)
      e = keys[i] == best ? lane + i * 32 : e;
    e = __reduce_min_sync(kMask, e);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      if (e == lane + i * 32)
        keys[i] = 0;

    const float v = logit_from_key(best);
    if (k == 0)
      mx = v;
    if (lane == k && best != 0) {
      id = e;
      selected = v;
    }
  }

  const float p = id >= 0 ? __expf(selected - mx) : 0.0f;
  float sum = p;
  if (!renormalize) {
    sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      sum += __expf(logits[i] - mx);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    sum += __shfl_xor_sync(kMask, sum, d);
  return {id, p / sum};
}

__device__ __forceinline__ void router_top8(const float *row, int num_experts,
                                            bool renormalize, int32_t *ids,
                                            float *weights) {
  const RouterChoice choice = router_select(row, num_experts, renormalize);
  const int lane = threadIdx.x & 31;
  if (lane < 8) {
    ids[lane] = choice.id;
    weights[lane] = choice.weight;
  }
}

// Inclusive scan of 256 expert counts. Publish the exclusive cursors for
// scatter and the inclusive offsets for the caller in the same pass.
__device__ __forceinline__ void router_scan_offsets(int *counts, int num_local,
                                                    int *offsets, int *total) {
  __shared__ int warp_totals[8];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int count = tid < 256 ? counts[tid] : 0;
  int sum = count;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int v = __shfl_up_sync(0xFFFFFFFFu, sum, d);
    if (lane >= d)
      sum += v;
  }
  if (tid < 256 && lane == 31)
    warp_totals[warp] = sum;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < 7; ++w)
    if (w < warp)
      sum += warp_totals[w];
  if (tid == 0)
    offsets[0] = 0;
  if (tid < num_local) {
    counts[tid] = sum - count;
    offsets[tid + 1] = sum;
    if (tid + 1 == num_local && total != nullptr)
      *total = sum;
  }
  __syncthreads();
}

__global__ void moe_softmax_top8_ep2_permute_fused_kernel(
    const float *__restrict__ router_logits, int32_t num_tokens,
    int32_t num_experts, int32_t local_e_begin, int32_t num_local_experts,
    bool renormalize, int32_t *__restrict__ expert_offsets,
    int32_t *__restrict__ permuted_tok_ids,
    float *__restrict__ permuted_weights,
    int32_t *__restrict__ d_total_local_assignments) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255 (8 warps)
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ int counts[256];
  if (tid < 256)
    counts[tid] = 0;
  __syncthreads();
  int loc = -1, rank = -1;
  float weight = 0.0f;
  if (warp < num_tokens) {
    const RouterChoice choice = router_select(
        router_logits + warp * num_experts, num_experts, renormalize);
    loc = choice.id - local_e_begin;
    weight = choice.weight;
    if (lane < 8 && loc >= 0 && loc < num_local_experts)
      rank = atomicAdd(&counts[loc], 1);
  }
  __syncthreads();
  router_scan_offsets(counts, num_local_experts, expert_offsets,
                      d_total_local_assignments);
  if (rank >= 0) {
    const int dst = counts[loc] + rank;
    permuted_tok_ids[dst] = warp;
    permuted_weights[dst] = weight;
  }
}

// Permute K identically for both operands. Each lane loads eight contiguous
// BF16 values and feeds two MMAs without shuffling the fragments.
template <int kSplits, int kTiles>
__device__ __forceinline__ void
router_mma_tile(float (&acc)[kTiles][4], const __nv_bfloat16 *w,
                const __nv_bfloat16 *x, int token, int num_tokens, int split) {
  constexpr int kH = 2048;
  const int col = (threadIdx.x & 3) * 8;
  // Stagger prefill CTAs across K chunks while keeping both operands
  // in row-major order. The split-K path already distributes the loads.
  const int chunk_mask = kSplits == 1 ? ((blockIdx.x * 32) & (kH - 1)) : 0;
#pragma unroll(kSplits == 1 ? 64 : 8)
  for (int j = split * 32; j < kH; j += kSplits * 32) {
    const int k = j ^ chunk_mask;
    const uint4 a0 = *reinterpret_cast<const uint4 *>(w + col + k);
    const uint4 a1 = *reinterpret_cast<const uint4 *>(w + 8 * kH + col + k);
    const uint32_t lo_a[4] = {a0.x, a1.x, a0.y, a1.y};
    const uint32_t hi_a[4] = {a0.z, a1.z, a0.w, a1.w};
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
      const size_t row = min(token + t * 8, num_tokens - 1);
      const uint4 b = *reinterpret_cast<const uint4 *>(x + row * kH + col + k);
      const uint32_t lo_b[2] = {b.x, b.y};
      const uint32_t hi_b[2] = {b.z, b.w};
      mma_m16n8k16_f32_bf16(acc[t], lo_a, lo_b, acc[t]);
      mma_m16n8k16_f32_bf16(acc[t], hi_a, hi_b, acc[t]);
    }
  }
}

// A CTA owns 16 experts and splits K across warps for a short verify window.
__global__ void
moe_router_small_t_mma_kernel(const __nv_bfloat16 *__restrict__ x,
                              const __nv_bfloat16 *__restrict__ w,
                              float *__restrict__ logits, int num_tokens) {
  constexpr int kSplits = 16;
  constexpr int kH = 2048;
  const int warp = threadIdx.x >> 5;
  const int group = (threadIdx.x & 31) >> 2;
  const int pair = (threadIdx.x & 3) * 2;
  const int e = blockIdx.x * 16;
  const int base = blockIdx.y * 8;
  float acc[1][4] = {};
  router_mma_tile<kSplits>(acc, w + (e + group) * kH, x, base + group,
                           num_tokens, warp);
  __shared__ float partial[kSplits][128];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    partial[warp][(pair + (i & 1)) * 16 + group + (i / 2) * 8] = acc[0][i];
  __syncthreads();

  const int tid = threadIdx.x;
  if (tid < 128 && base + tid / 16 < num_tokens) {
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < kSplits; ++s)
      sum += partial[s][tid];
    logits[(base + tid / 16) * 256 + e + tid % 16] = sum;
  }
}

// Sixteen tokens per CTA. Share each weight fragment across two
// independent 16x8 products and stage only the logits for warp selection.
__global__ void moe_router_mma_topk8_kernel(const __nv_bfloat16 *__restrict__ x,
                                            const __nv_bfloat16 *__restrict__ w,
                                            int32_t *__restrict__ top8_ids,
                                            float *__restrict__ top8_weights,
                                            int32_t num_tokens,
                                            bool renormalize) {
  constexpr int kH = 2048;
  constexpr int kExperts = 256;
  const int warp = threadIdx.x >> 5;
  const int group = (threadIdx.x & 31) >> 2;
  const int pair = (threadIdx.x & 3) * 2;
  const int base = blockIdx.x * 16;
  const int e = warp * 16 + group;
  float acc[2][4] = {};
  router_mma_tile<1>(acc, w + e * kH, x, base + group, num_tokens, 0);
  __shared__ float logits[16][kExperts + 8];
#pragma unroll
  for (int t = 0; t < 2; ++t) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      logits[t * 8 + pair + j][e] = acc[t][j];
      logits[t * 8 + pair + j][e + 8] = acc[t][j + 2];
    }
  }
  __syncthreads();
  const int tok = base + warp;
  if (tok < num_tokens)
    router_top8(logits[warp], kExperts, renormalize,
                top8_ids + tok * kRouterTopK, top8_weights + tok * kRouterTopK);
}

// Generic router for other hidden sizes and expert counts.
__global__ void __launch_bounds__(256, 4)
    moe_router_fp32_topk8_kernel(const __nv_bfloat16 *__restrict__ x_bf16,
                                 const __nv_bfloat16 *__restrict__ router_w,
                                 int32_t *__restrict__ top8_ids,
                                 float *__restrict__ top8_weights, int32_t H,
                                 int32_t num_experts, bool renormalize) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255
  const int32_t warp = tid >> 5;                         // 0..7
  const int32_t lane = tid & 31;                         // 0..31

  extern __shared__ __nv_bfloat16 s_x[]; // H * 2 bytes (4 KB for H=2048)
  const int32_t vec_h = H >> 3;
  const auto *x_src =
      reinterpret_cast<const uint4 *>(x_bf16 + static_cast<size_t>(tok) * H);
  auto *x_dst = reinterpret_cast<uint4 *>(s_x);
  for (int32_t i = tid; i < vec_h; i += 256) {
    x_dst[i] = x_src[i];
  }
  __syncthreads();

  __shared__ float s_logits[256];
  // Each warp computes `num_experts / 8` experts (32 experts/warp for E=256).
  for (int32_t e = warp; e < num_experts; e += 8) {
    const auto *w_row =
        reinterpret_cast<const uint4 *>(router_w + static_cast<size_t>(e) * H);
    float acc = 0.0f;
    for (int32_t i = lane; i < vec_h; i += 32) {
      const uint4 wv = __ldg(w_row + i);
      const uint4 xv = x_dst[i];
      const auto *wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
      const auto *xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 wf = __bfloat1622float2(wb[k]);
        const float2 xf = __bfloat1622float2(xb[k]);
        acc = fmaf(wf.x, xf.x, acc);
        acc = fmaf(wf.y, xf.y, acc);
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
      s_logits[e] = acc;
    }
  }
  __syncthreads();

  if (warp == 0)
    router_top8(s_logits, num_experts, renormalize,
                top8_ids + tok * kRouterTopK, top8_weights + tok * kRouterTopK);
}

__global__ void
moe_ep2_filter_permute_kernel(const int32_t *__restrict__ top8_ids,
                              const float *__restrict__ top8_weights,
                              int32_t num_tokens, int32_t local_e_begin,
                              int32_t num_local_experts,
                              int32_t *__restrict__ expert_offsets,
                              int32_t *__restrict__ permuted_tok_ids,
                              float *__restrict__ permuted_weights,
                              int32_t *__restrict__ d_total_local_assignments) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t total_entries = num_tokens * kRouterTopK;

  __shared__ int32_t s_counts[256];

  if (tid < 256) {
    s_counts[tid] = 0;
  }
  __syncthreads();

  // Keep each histogram insertion's index. The exclusive scan converts it
  // directly to a scatter address without a second atomic or global read.
  constexpr int kThreads = 1024;
  constexpr int kItems = 4;
  constexpr int kCapacity = kThreads * kItems;
  if (total_entries <= kCapacity) {
    __shared__ int tokens[kCapacity];
    __shared__ float values[kCapacity];
    int experts[kItems], ranks[kItems];
    float weights[kItems];
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
      const int i = tid + j * kThreads;
      experts[j] = i < total_entries ? top8_ids[i] - local_e_begin : -1;
      weights[j] = i < total_entries ? top8_weights[i] : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
      const int e = experts[j];
      ranks[j] =
          e >= 0 && e < num_local_experts ? atomicAdd(&s_counts[e], 1) : -1;
    }
    __syncthreads();
    const int last_count = s_counts[num_local_experts - 1];
    router_scan_offsets(s_counts, num_local_experts, expert_offsets,
                        d_total_local_assignments);
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
      if (ranks[j] >= 0) {
        const int dst = s_counts[experts[j]] + ranks[j];
        tokens[dst] = (tid + j * kThreads) / kRouterTopK;
        values[dst] = weights[j];
      }
    }
    __syncthreads();
    // Drain shared memory in contiguous order.
    const int size = s_counts[num_local_experts - 1] + last_count;
    for (int i = tid; i < size; i += kThreads) {
      permuted_tok_ids[i] = tokens[i];
      permuted_weights[i] = values[i];
    }
    return;
  }

  // Count local expert hits.
  for (int32_t i = tid; i < total_entries; i += blockDim.x) {
    const int32_t e = top8_ids[i] - local_e_begin;
    if (e >= 0 && e < num_local_experts) {
      atomicAdd(&s_counts[e], 1);
    }
  }
  __syncthreads();

  router_scan_offsets(s_counts, num_local_experts, expert_offsets,
                      d_total_local_assignments);

  // Scatter local (tok_id, weight) pairs into expert-contiguous order.
  for (int32_t i = tid; i < total_entries; i += blockDim.x) {
    const int32_t e = top8_ids[i] - local_e_begin;
    if (e >= 0 && e < num_local_experts) {
      const int32_t dst = atomicAdd(&s_counts[e], 1);
      permuted_tok_ids[dst] = i / kRouterTopK;
      permuted_weights[dst] = top8_weights[i];
    }
  }
}

// ============================================================================
// 3. TP2 Local Top-32 + LogSumExp & Device-Side MTP Rejection Sampling
// ============================================================================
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
    hits = __reduce_or_sync(kMask, hits);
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
    int32_t *__restrict__ d_num_accept, uint32_t *__restrict__ d_stop_flag) {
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
      return;
    }

    // 1. Exact descending 2-way merge of rank-0 and rank-1 sorted Top-32
    //    packets into sorted global Top-64 `(ids[0..n_valid-1],
    //    logits[0..n_valid-1])`.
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

    // 3. Apply top_k then top_p truncation and normalize target probabilities
    //    `probs[0..n_keep-1]`.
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

    auto draw_from_weights = [&](const float *w_arr, int32_t count,
                                 float total_w, float u) -> int32_t {
      const float thr = u * total_w;
      float cum = 0.0f;
      int32_t picked = ids[0];
      for (int32_t i = 0; i < count; ++i) {
        cum += w_arr[i];
        if (cum >= thr && ids[i] >= 0) {
          picked = ids[i];
          break;
        }
      }
      return picked;
    };

    if (!is_verify_pos) {
      // Bonus token at position K (or plain decode when K == 0).
      accepted_out = true;
      sampled_tok_out = draw_from_weights(probs, n_keep, p_sum, u_accept);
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
      q_draft = 0.0f;
      for (int32_t c = 0; c < draft_top_k; ++c) {
        if (cand_row[c] == draft_tok) {
          q_draft = q_row[c];
          break;
        }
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

    // Rejection: sample from exact residual distribution norm(max(0, p - q))
    // using an independent uniform draw (or exact conditional rescaling if no
    // separate resample uniform was provided).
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
      sampled_tok_out = draw_from_weights(res, n_keep, res_sum, u_res);
    } else {
      sampled_tok_out = draw_from_weights(probs, n_keep, p_sum, u_res);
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

Status launch_mhc_pre_mix(__nv_bfloat16 *x_hc_inout,
                          const __nv_bfloat16 *mix_up,
                          const __nv_bfloat16 *hc_normed,
                          const __nv_bfloat16 *block_inject_w,
                          __nv_bfloat16 *sub_in_out, float *alpha_inj_out,
                          int32_t num_tokens, int32_t hidden_size,
                          cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  if ((hidden_size % 8) != 0) {
    return Status::error(-1, "mHC hidden_size must be a multiple of 8");
  }
  mhc_pre_mix_kernel<<<num_tokens, 256, 0, stream>>>(
      x_hc_inout, mix_up, hc_normed, block_inject_w, sub_in_out, alpha_inj_out,
      hidden_size);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_mhc_post_inject(__nv_bfloat16 *x_hc_inout,
                              const __nv_bfloat16 *sub_out,
                              const __nv_bfloat16 *peer_out,
                              const __nv_bfloat16 *shared_out,
                              const float *shared_gate_logit,
                              const float *alpha_inj, int32_t num_tokens,
                              int32_t hidden_size, cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  if ((hidden_size % 8) != 0) {
    return Status::error(-1, "mHC hidden_size must be a multiple of 8");
  }
  mhc_post_inject_kernel<<<num_tokens, 256, 0, stream>>>(
      x_hc_inout, sub_out, peer_out, shared_out, shared_gate_logit, alpha_inj,
      hidden_size);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_moe_router_slice_permute(
    const __nv_bfloat16 *x_bf16, const __nv_bfloat16 *router_w,
    int32_t num_tokens, int32_t hidden_size, int32_t num_total_experts,
    int32_t expert_begin, int32_t expert_count, bool renormalize_topk,
    int32_t *expert_offsets_out, int32_t *permuted_tok_ids_out,
    float *permuted_weights_out, int32_t *d_total_local_assignments,
    RouterPermuteWorkspace &ws, cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  if (num_total_experts <= 0 || num_total_experts > 256 || expert_begin < 0 ||
      expert_count <= 0 || expert_begin + expert_count > num_total_experts ||
      hidden_size <= 0 || (hidden_size % 8) != 0) {
    return Status::error(-1, "Invalid MoE router slice dimensions");
  }
  const int32_t num_local = expert_count;
  const int32_t local_begin = expert_begin;

  const bool use_mma = hidden_size == 2048 && num_total_experts == 256;
  if (num_tokens <= 16 && ws.router_logits != nullptr) {
    if (num_tokens >= 4 && use_mma) {
      dim3 grid(16, (num_tokens + 7) / 8);
      moe_router_small_t_mma_kernel<<<grid, 512, 0, stream>>>(
          x_bf16, router_w, ws.router_logits, num_tokens);
    } else {
      dim3 grid((num_total_experts + 3) / 4, num_tokens);
      moe_router_small_t_gemv_kernel<<<grid, 128, 0, stream>>>(
          x_bf16, router_w, ws.router_logits, hidden_size, num_total_experts);
    }
    EDGENG_CUDA_CHECK(cudaGetLastError());

    moe_softmax_top8_ep2_permute_fused_kernel<<<1, num_tokens <= 8 ? 256 : 512,
                                                0, stream>>>(
        ws.router_logits, num_tokens, num_total_experts, local_begin, num_local,
        renormalize_topk, expert_offsets_out, permuted_tok_ids_out,
        permuted_weights_out, d_total_local_assignments);
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }

  if (use_mma) {
    moe_router_mma_topk8_kernel<<<(num_tokens + 15) / 16, 512, 0, stream>>>(
        x_bf16, router_w, ws.top8_ids, ws.top8_weights, num_tokens,
        renormalize_topk);
  } else {
    const size_t smem_bytes =
        static_cast<size_t>(hidden_size) * sizeof(__nv_bfloat16);
    moe_router_fp32_topk8_kernel<<<num_tokens, 256, smem_bytes, stream>>>(
        x_bf16, router_w, ws.top8_ids, ws.top8_weights, hidden_size,
        num_total_experts, renormalize_topk);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());

  moe_ep2_filter_permute_kernel<<<1, 1024, 0, stream>>>(
      ws.top8_ids, ws.top8_weights, num_tokens, local_begin, num_local,
      expert_offsets_out, permuted_tok_ids_out, permuted_weights_out,
      d_total_local_assignments);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_moe_router_ep2_permute(
    const __nv_bfloat16 *x_bf16, const __nv_bfloat16 *router_w,
    int32_t num_tokens, int32_t hidden_size, int32_t num_total_experts,
    int32_t ep_rank, int32_t ep_size, bool renormalize_topk,
    int32_t *expert_offsets_out, int32_t *permuted_tok_ids_out,
    float *permuted_weights_out, int32_t *d_total_local_assignments,
    RouterPermuteWorkspace &ws, cudaStream_t stream) {
  if (ep_size <= 0 || ep_rank < 0 || ep_rank >= ep_size ||
      num_total_experts <= 0 || (num_total_experts % ep_size) != 0) {
    return Status::error(-1, "Invalid MoE router dimensions");
  }
  const int32_t num_local = num_total_experts / ep_size;
  const int32_t local_begin = ep_rank * num_local;
  return launch_moe_router_slice_permute(
      x_bf16, router_w, num_tokens, hidden_size, num_total_experts, local_begin,
      num_local, renormalize_topk, expert_offsets_out, permuted_tok_ids_out,
      permuted_weights_out, d_total_local_assignments, ws, stream);
}

Status launch_tp2_local_topk(const __nv_bfloat16 *logits_bf16,
                             const int32_t *perm_to_orig, int32_t vocab_offset,
                             int32_t num_tokens, int32_t vocab_local,
                             LocalTopKPacket *out_packets,
                             LocalTopKWorkspace *workspace,
                             cudaStream_t stream) {
  if (workspace && num_tokens > 0 && num_tokens <= 65535 &&
      vocab_local >= 16384 && vocab_local <= 32 * kTopKTile) {
    const int tiles = (vocab_local + kTopKTile - 1) / kTopKTile;
    tp2_topk_tiles_kernel<<<dim3(tiles, num_tokens), 512, 0, stream>>>(
        logits_bf16, vocab_local, workspace);
    EDGENG_CUDA_CHECK(cudaGetLastError());
    tp2_topk_merge_kernel<<<num_tokens, 1024, 0, stream>>>(
        workspace, perm_to_orig, vocab_offset, tiles, out_packets);
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }
  return launch_tp2_local_topk(logits_bf16, perm_to_orig, vocab_offset,
                               num_tokens, vocab_local, out_packets, stream);
}

Status launch_tp2_local_topk(const __nv_bfloat16 *logits_bf16,
                             const int32_t *perm_to_orig, int32_t vocab_offset,
                             int32_t num_tokens, int32_t vocab_local,
                             LocalTopKPacket *out_packets,
                             cudaStream_t stream) {
  if (num_tokens <= 0 || vocab_local <= 0)
    return Status::ok();
  // One warp reads 32 vectors of eight BF16 values per iteration.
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

Status launch_tp2_merge_and_mtp_sample(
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
      accepted_tokens_out, d_num_accept_out, d_stop_flag_out);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_tp2_merge_and_mtp_sample(
    const LocalTopKPacket *pkt_rank0, const LocalTopKPacket *pkt_rank1,
    const int32_t *draft_tokens, const float *draft_probs, const float *rand_u,
    int32_t num_draft_k, float temperature, int32_t eos_token_id,
    int32_t *accepted_tokens_out, int32_t *d_num_accept_out,
    uint32_t *d_stop_flag_out, cudaStream_t stream) {
  Tp2MtpSampleOptions opts;
  return launch_tp2_merge_and_mtp_sample(
      pkt_rank0, pkt_rank1, draft_tokens, draft_probs, rand_u, num_draft_k,
      temperature, eos_token_id, accepted_tokens_out, d_num_accept_out,
      d_stop_flag_out, opts, stream);
}

} // namespace edgeng::kernels::sm86
