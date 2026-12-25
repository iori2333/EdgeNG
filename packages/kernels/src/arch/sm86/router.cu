#include "edgeng/kernels/arch/sm86.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/device_primitives.cuh"
#include "mma_ptx.cuh"

namespace edgeng::kernels {

namespace {

using sm86::mma_m16n8k16_f32_bf16;

// ============================================================================
// Fused FP32 MoE Top-8 Router + EP2 Local Filter + Permute Builder (sm_86)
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
    best = warp_reduce_max_u32(best, kMask);
    int e = 256;
#pragma unroll
    for (int i = 7; i >= 0; --i)
      e = keys[i] == best ? lane + i * 32 : e;
    e = static_cast<int>(warp_reduce_min_u32(static_cast<uint32_t>(e), kMask));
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
    const int size = s_counts[num_local_experts - 1] + last_count;
    for (int i = tid; i < size; i += kThreads) {
      permuted_tok_ids[i] = tokens[i];
      permuted_weights[i] = values[i];
    }
    return;
  }

  for (int32_t i = tid; i < total_entries; i += blockDim.x) {
    const int32_t e = top8_ids[i] - local_e_begin;
    if (e >= 0 && e < num_local_experts) {
      atomicAdd(&s_counts[e], 1);
    }
  }
  __syncthreads();

  router_scan_offsets(s_counts, num_local_experts, expert_offsets,
                      d_total_local_assignments);

  for (int32_t i = tid; i < total_entries; i += blockDim.x) {
    const int32_t e = top8_ids[i] - local_e_begin;
    if (e >= 0 && e < num_local_experts) {
      const int32_t dst = atomicAdd(&s_counts[e], 1);
      permuted_tok_ids[dst] = i / kRouterTopK;
      permuted_weights[dst] = top8_weights[i];
    }
  }
}

} // namespace

Status Sm86KernelBackend::router_slice_permute(
    const __nv_bfloat16 *x_bf16, const __nv_bfloat16 *router_w,
    int32_t num_tokens, int32_t hidden_size, int32_t num_total_experts,
    int32_t expert_begin, int32_t expert_count, bool renormalize_topk,
    int32_t *expert_offsets_out, int32_t *permuted_tok_ids_out,
    float *permuted_weights_out, int32_t *d_total_local_assignments,
    RouterPermuteWorkspace &ws, cudaStream_t stream) const {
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

} // namespace edgeng::kernels
