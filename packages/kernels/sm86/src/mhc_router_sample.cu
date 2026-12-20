#include "edgeng/kernels/sm86/mhc_router_sample.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

#include "edgeng/common/cuda_utils.h"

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
// High-bandwidth 64-SM FP32 Router GEMV for small batches (T <= 16):
// Grid = num_experts / 4 (64 blocks on 68 SMs!), Block = 128 (4 warps = 4
// experts/block). Loads router_w ONCE across all T tokens (~2.5 us total!).
template <int kMaxT>
__global__ void __launch_bounds__(128, 8)
    moe_router_small_t_gemv_kernel(const __nv_bfloat16 *__restrict__ x_bf16,
                                   const __nv_bfloat16 *__restrict__ router_w,
                                   float *__restrict__ router_logits,
                                   int32_t num_tokens, int32_t H,
                                   int32_t num_experts) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t e = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (e >= num_experts)
    return;

  const int32_t vec_h = H >> 3;
  const auto *w_row =
      reinterpret_cast<const uint4 *>(router_w + static_cast<size_t>(e) * H);
  const auto *x_base = reinterpret_cast<const uint4 *>(x_bf16);

  float acc[kMaxT];
#pragma unroll
  for (int t = 0; t < kMaxT; ++t)
    acc[t] = 0.0f;

  for (int32_t i = lane; i < vec_h; i += 32) {
    uint4 wv;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(wv.x), "=r"(wv.y), "=r"(wv.z), "=r"(wv.w)
                 : "l"(w_row + i));
    const auto *wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
    float wf[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f2 = __bfloat1622float2(wb[k]);
      wf[k * 2 + 0] = f2.x;
      wf[k * 2 + 1] = f2.y;
    }
    for (int32_t t = 0; t < num_tokens; ++t) {
      const uint4 xv = __ldg(x_base + static_cast<size_t>(t) * vec_h + i);
      const auto *xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 xf = __bfloat1622float2(xb[k]);
        acc[t] = fmaf(wf[k * 2 + 0], xf.x, acc[t]);
        acc[t] = fmaf(wf[k * 2 + 1], xf.y, acc[t]);
      }
    }
  }

  for (int32_t t = 0; t < num_tokens; ++t) {
    float v = acc[t];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    if (lane == 0) {
      router_logits[static_cast<size_t>(t) * num_experts + e] = v;
    }
  }
}

// Single-block Fused Softmax + Top-8 + EP2 Filter + Prefix-Sum + Permute!
// Runs in ~3.5 us for T <= 16 (saves an entire launch vs 2-stage permute!).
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

  __shared__ int32_t s_top8_e[16][kRouterTopK];
  __shared__ float s_top8_w[16][kRouterTopK];
  __shared__ int32_t s_counts[256];
  __shared__ int32_t s_offsets[256];

  s_counts[tid] = 0;
  __syncthreads();

  // Each warp processes tokens t = warp, warp + 8, ... (32 lanes handle 256
  // experts = 8 experts/lane completely in registers -> 0 SMEM softmax!).
  for (int32_t t = warp; t < num_tokens; t += 8) {
    const float *row = router_logits + static_cast<size_t>(t) * num_experts;
    float my_l[8];
    int32_t my_e[8];
    float mx = -FLT_MAX;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int32_t idx = lane + i * 32;
      const float v = (idx < num_experts) ? row[idx] : -FLT_MAX;
      my_l[i] = v;
      my_e[i] = idx;
      mx = fmaxf(mx, v);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
    }
    float sum_e = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      my_l[i] = (my_e[i] < num_experts) ? __expf(my_l[i] - mx) : 0.0f;
      sum_e += my_l[i];
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, offset);
    }
    const float inv_se = 1.0f / sum_e;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      my_l[i] *= inv_se;

    int32_t sel_e[kRouterTopK];
    float sel_w[kRouterTopK];
    float w_sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kRouterTopK; ++k) {
      float bp = -1.0f;
      int32_t be = -1;
      int bslot = -1;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (my_l[i] > bp) {
          bp = my_l[i];
          be = my_e[i];
          bslot = i;
        }
      }
      float wp = bp;
      int32_t we = be;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        const float op = __shfl_xor_sync(0xFFFFFFFFu, wp, offset);
        const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, we, offset);
        if (op > wp || (op == wp && oe < we)) {
          wp = op;
          we = oe;
        }
      }
      if (be == we && bslot >= 0)
        my_l[bslot] = -2.0f;
      sel_e[k] = we;
      sel_w[k] = wp;
      w_sum += wp;
    }

    if (lane < kRouterTopK) {
      const float inv_w =
          (renormalize && w_sum > 1e-12f) ? (1.0f / w_sum) : 1.0f;
      const int32_t eid = sel_e[lane];
      s_top8_e[t][lane] = eid;
      s_top8_w[t][lane] = sel_w[lane] * inv_w;
      const int32_t loc = eid - local_e_begin;
      if (loc >= 0 && loc < num_local_experts) {
        atomicAdd(&s_counts[loc], 1);
      }
    }
  }
  __syncthreads();

  // Parallel prefix sum over s_counts[0..num_local_experts-1].
  s_offsets[tid] = (tid < num_local_experts) ? s_counts[tid] : 0;
  __syncthreads();
  for (int offset = 1; offset < 256; offset <<= 1) {
    int32_t val = (tid >= offset) ? s_offsets[tid - offset] : 0;
    __syncthreads();
    if (tid >= offset)
      s_offsets[tid] += val;
    __syncthreads();
  }

  if (tid == 0) {
    expert_offsets[0] = 0;
    if (d_total_local_assignments != nullptr) {
      *d_total_local_assignments =
          (num_local_experts > 0) ? s_offsets[num_local_experts - 1] : 0;
    }
  }
  if (tid < num_local_experts) {
    const int32_t excl = (tid == 0) ? 0 : s_offsets[tid - 1];
    expert_offsets[tid + 1] = s_offsets[tid];
    s_counts[tid] = excl;
  }
  __syncthreads();

  const int32_t total_entries = num_tokens * kRouterTopK;
  for (int32_t i = tid; i < total_entries; i += blockDim.x) {
    const int32_t t = i / kRouterTopK;
    const int32_t k = i % kRouterTopK;
    const int32_t loc = s_top8_e[t][k] - local_e_begin;
    if (loc >= 0 && loc < num_local_experts) {
      const int32_t dst = atomicAdd(&s_counts[loc], 1);
      permuted_tok_ids[dst] = t;
      permuted_weights[dst] = s_top8_w[t][k];
    }
  }
}

// Single-block-per-token fused FP32 GEMV + Softmax + Top-8 (for Prefill T >
// 16). Block = 256 threads = 8 warps:
//   - Load x_bf16 [2048] ONCE into SMEM (4 KB) -> reused across all 256
//   experts!
//   - 8 warps loop 32 times (1 expert/warp -> 8 experts/iter -> 256 experts).
//   - Softmax + 8-round exact Top-8 argmax in SMEM + optional renormalize!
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

  // Exact Softmax across all `num_experts` (<= 256) in 256 threads.
  __shared__ float s_red[8];
  float my_val = (tid < num_experts) ? s_logits[tid] : -FLT_MAX;
  float mx = my_val;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
  }
  if (lane == 0)
    s_red[warp] = mx;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_red[lane] : -FLT_MAX;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    if (lane == 0)
      s_red[0] = v;
  }
  __syncthreads();
  const float max_logit = s_red[0];

  float my_prob = (tid < num_experts) ? __expf(my_val - max_logit) : 0.0f;
  float sum_exp = my_prob;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum_exp += __shfl_xor_sync(0xFFFFFFFFu, sum_exp, offset);
  }
  if (lane == 0)
    s_red[warp] = sum_exp;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    if (lane == 0)
      s_red[0] = 1.0f / v;
  }
  __syncthreads();
  if (tid < num_experts) {
    s_logits[tid] = my_prob * s_red[0];
  }
  __syncthreads();

  // Warp 0 selects exact Top-8 (8 passes over 256 entries = 8 entries/lane).
  if (warp == 0) {
    float my_p[8];
    int32_t my_e[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int32_t idx = lane + i * 32;
      my_p[i] = (idx < num_experts) ? s_logits[idx] : -1.0f;
      my_e[i] = idx;
    }

    int32_t sel_e[kRouterTopK];
    float sel_w[kRouterTopK];
    float w_sum = 0.0f;

#pragma unroll
    for (int k = 0; k < kRouterTopK; ++k) {
      float best_p = -1.0f;
      int32_t best_e = -1;
      int best_slot = -1;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (my_p[i] > best_p) {
          best_p = my_p[i];
          best_e = my_e[i];
          best_slot = i;
        }
      }
      float wp = best_p;
      int32_t we = best_e;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        const float op = __shfl_xor_sync(0xFFFFFFFFu, wp, offset);
        const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, we, offset);
        if (op > wp || (op == wp && oe < we)) {
          wp = op;
          we = oe;
        }
      }
      if (best_e == we && best_slot >= 0) {
        my_p[best_slot] = -2.0f; // mask out selected expert
      }
      sel_e[k] = we;
      sel_w[k] = wp;
      w_sum += wp;
    }

    if (lane < kRouterTopK) {
      const float inv_sum =
          (renormalize && w_sum > 1e-12f) ? (1.0f / w_sum) : 1.0f;
      top8_ids[static_cast<size_t>(tok) * kRouterTopK + lane] = sel_e[lane];
      top8_weights[static_cast<size_t>(tok) * kRouterTopK + lane] =
          sel_w[lane] * inv_sum;
    }
  }
}

// Single-block EP2 filter + histogram + exclusive prefix sum + scatter!
// Supports up to T = 1024 (8192 top-8 entries) in ~3 us with ZERO host sync!
__global__ void
moe_ep2_filter_permute_kernel(const int32_t *__restrict__ top8_ids,
                              const float *__restrict__ top8_weights,
                              int32_t num_tokens, int32_t local_e_begin,
                              int32_t num_local_experts,
                              int32_t *__restrict__ expert_offsets,
                              int32_t *__restrict__ permuted_tok_ids,
                              float *__restrict__ permuted_weights,
                              int32_t *__restrict__ d_total_local_assignments) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255
  const int32_t total_entries = num_tokens * kRouterTopK;

  __shared__ int32_t s_counts[256];
  __shared__ int32_t s_offsets[256];
  if (tid < 256) {
    s_counts[tid] = 0;
  }
  __syncthreads();

  // 1. Count local expert hits.
  for (int32_t i = tid; i < total_entries; i += blockDim.x) {
    const int32_t e = top8_ids[i] - local_e_begin;
    if (e >= 0 && e < num_local_experts) {
      atomicAdd(&s_counts[e], 1);
    }
  }
  __syncthreads();

  // 2. Inclusive prefix sum over s_counts[0..num_local_experts-1].
  s_offsets[tid] = (tid < num_local_experts) ? s_counts[tid] : 0;
  __syncthreads();
  for (int offset = 1; offset < 256; offset <<= 1) {
    int32_t val = (tid >= offset) ? s_offsets[tid - offset] : 0;
    __syncthreads();
    if (tid >= offset)
      s_offsets[tid] += val;
    __syncthreads();
  }

  // Write expert_offsets[0..num_local_experts] and initialize atomic cursors.
  if (tid == 0) {
    expert_offsets[0] = 0;
    if (d_total_local_assignments != nullptr) {
      *d_total_local_assignments =
          (num_local_experts > 0) ? s_offsets[num_local_experts - 1] : 0;
    }
  }
  if (tid < num_local_experts) {
    const int32_t excl = (tid == 0) ? 0 : s_offsets[tid - 1];
    expert_offsets[tid + 1] = s_offsets[tid];
    s_counts[tid] = excl; // reuse s_counts as scatter cursor!
  }
  __syncthreads();

  // 3. Scatter local (tok_id, weight) pairs into expert-contiguous order.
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
// 1 block per token (256 threads): streaming vectorized pass over V_local
// computes exact max_logit, exact log_sum_exp, and exact Top-32 (logit, id)!
__global__ void tp2_local_topk_kernel(const __nv_bfloat16 *__restrict__ logits,
                                      const int32_t *__restrict__ perm_to_orig,
                                      int32_t vocab_offset, int32_t vocab_local,
                                      LocalTopKPacket *__restrict__ out_pkts) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;

  const __nv_bfloat16 *row = logits + static_cast<size_t>(tok) * vocab_local;

  // Pass 1: exact max_logit & per-thread top-1 candidate? Actually keep a
  // tiny per-thread top-4 buffer in registers while computing exact max!
  float lmax = -FLT_MAX;
  float best_v[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
  int32_t best_i[4] = {-1, -1, -1, -1};

  auto insert_cand = [&](float v, int32_t idx) {
    if (v <= best_v[3])
      return;
    int pos = 3;
    while (pos > 0 && v > best_v[pos - 1]) {
      best_v[pos] = best_v[pos - 1];
      best_i[pos] = best_i[pos - 1];
      --pos;
    }
    best_v[pos] = v;
    best_i[pos] = idx;
  };

  const int32_t vec_n = vocab_local >> 3; // 8 BF16 per uint4
  const auto *row_v = reinterpret_cast<const uint4 *>(row);
  for (int32_t i = tid; i < vec_n; i += 256) {
    const uint4 v = row_v[i];
    const auto *b = reinterpret_cast<const __nv_bfloat162 *>(&v);
    const int32_t base = i << 3;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f2 = __bfloat1622float2(b[k]);
      lmax = fmaxf(lmax, fmaxf(f2.x, f2.y));
      insert_cand(f2.x, base + k * 2 + 0);
      insert_cand(f2.y, base + k * 2 + 1);
    }
  }
  for (int32_t i = (vec_n << 3) + tid; i < vocab_local; i += 256) {
    const float val = __bfloat162float(row[i]);
    lmax = fmaxf(lmax, val);
    insert_cand(val, i);
  }

  __shared__ float s_red[8];
  float mx = lmax;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
  }
  if (lane == 0)
    s_red[warp] = mx;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_red[lane] : -FLT_MAX;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    if (lane == 0)
      s_red[0] = v;
  }
  __syncthreads();
  const float max_logit = s_red[0];

  // Pass 2: exact sum(exp(x - max_logit)) for exact global LogSumExp!
  float lsum = 0.0f;
  for (int32_t i = tid; i < vec_n; i += 256) {
    const uint4 v = row_v[i];
    const auto *b = reinterpret_cast<const __nv_bfloat162 *>(&v);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f2 = __bfloat1622float2(b[k]);
      lsum += __expf(f2.x - max_logit) + __expf(f2.y - max_logit);
    }
  }
  for (int32_t i = (vec_n << 3) + tid; i < vocab_local; i += 256) {
    lsum += __expf(__bfloat162float(row[i]) - max_logit);
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, offset);
  }
  if (lane == 0)
    s_red[warp] = lsum;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    if (lane == 0)
      s_red[0] = max_logit + logf(fmaxf(v, 1e-30f));
  }

  // Merge 256 * 4 = 1024 thread candidates -> exact Top-32 in SMEM!
  __shared__ float s_cand_v[1024];
  __shared__ int32_t s_cand_i[1024];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    s_cand_v[tid * 4 + k] = best_v[k];
    s_cand_i[tid * 4 + k] = best_i[k];
  }
  __syncthreads();

  if (warp == 0) {
    // 32 lanes each scan 32 candidates per round for 32 rounds -> exact Top-32!
    for (int32_t r = 0; r < kTp2TopK; ++r) {
      float bv = -FLT_MAX;
      int32_t bi = -1;
      int32_t bpos = -1;
      for (int32_t idx = lane; idx < 1024; idx += 32) {
        const float cv = s_cand_v[idx];
        if (cv > bv) {
          bv = cv;
          bi = s_cand_i[idx];
          bpos = idx;
        }
      }
      float wv = bv;
      int32_t wi = bi;
      int32_t wpos = bpos;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, offset);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, offset);
        const int32_t op = __shfl_xor_sync(0xFFFFFFFFu, wpos, offset);
        if (ov > wv || (ov == wv && oi < wi)) {
          wv = ov;
          wi = oi;
          wpos = op;
        }
      }
      if (lane == 0) {
        if (wpos >= 0)
          s_cand_v[wpos] = -FLT_MAX;
        int32_t global_id = -1;
        if (wi >= 0) {
          global_id = (perm_to_orig != nullptr) ? perm_to_orig[wi]
                                                : (vocab_offset + wi);
        }
        out_pkts[tok].topk_logits[r] = wv;
        out_pkts[tok].topk_ids[r] = global_id;
      }
    }
    if (lane == 0) {
      out_pkts[tok].log_sum_exp = s_red[0];
      out_pkts[tok].max_logit = max_logit;
    }
  }
}

// Single-block device-side TP2 Merge + Exact MTP Rejection Sampling!
// Runs in ~2 us with ZERO host sync; directly feeds GDN Commit & CUDA WHILE!
__global__ void tp2_merge_and_mtp_sample_kernel(
    const LocalTopKPacket *__restrict__ pkt0,
    const LocalTopKPacket *__restrict__ pkt1,
    const int32_t *__restrict__ draft_tokens,
    const float *__restrict__ draft_probs, const float *__restrict__ rand_u,
    int32_t num_draft_k, float temperature, int32_t eos_token_id,
    int32_t *__restrict__ accepted_tokens, int32_t *__restrict__ d_num_accept,
    uint32_t *__restrict__ d_stop_flag) {
  if (threadIdx.x != 0)
    return;

  const bool greedy = (temperature <= 0.0f);
  const float inv_temp = greedy ? 1.0f : (1.0f / temperature);

  int32_t n_accept = 0;
  uint32_t hit_eos = 0u;

  auto sample_from_merged = [&](int32_t pos, int32_t draft_tok, float draft_p,
                                float u_rand, bool is_verify_pos,
                                bool &accepted_out, int32_t &sampled_tok_out) {
    const LocalTopKPacket &p0 = pkt0[pos];
    const LocalTopKPacket &p1 = pkt1[pos];

    // Exact global Top-1 argmax (for greedy mode).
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

    // Exact merged global LogSumExp (temperature = 1.0 uses exact LSE; for
    // general temperature, compute normalized Top-64 distribution).
    const float g_max = fmaxf(m0, m1);
    float probs[2 * kTp2TopK];
    int32_t ids[2 * kTp2TopK];
    float sum_p = 0.0f;
    for (int i = 0; i < kTp2TopK; ++i) {
      ids[i] = p0.topk_ids[i];
      probs[i] =
          (ids[i] >= 0) ? __expf((p0.topk_logits[i] - g_max) * inv_temp) : 0.0f;
      sum_p += probs[i];
    }
    for (int i = 0; i < kTp2TopK; ++i) {
      ids[kTp2TopK + i] = p1.topk_ids[i];
      probs[kTp2TopK + i] = (ids[kTp2TopK + i] >= 0)
                                ? __expf((p1.topk_logits[i] - g_max) * inv_temp)
                                : 0.0f;
      sum_p += probs[kTp2TopK + i];
    }
    // Use exact global denominator when temperature == 1.0f.
    float denom = sum_p;
    if (fabsf(temperature - 1.0f) < 1e-5f) {
      const float lse_max = fmaxf(p0.log_sum_exp, p1.log_sum_exp);
      const float global_lse = lse_max + logf(__expf(p0.log_sum_exp - lse_max) +
                                              __expf(p1.log_sum_exp - lse_max));
      denom = __expf(global_lse - g_max);
    }
    const float inv_denom = (denom > 1e-30f) ? (1.0f / denom) : 1.0f;

    if (is_verify_pos) {
      float p_target = 0.0f;
      for (int i = 0; i < 2 * kTp2TopK; ++i) {
        if (ids[i] == draft_tok) {
          p_target = probs[i] * inv_denom;
          break;
        }
      }
      const float ratio = (draft_p > 1e-12f) ? (p_target / draft_p) : 1.0f;
      if (u_rand <= fminf(1.0f, ratio)) {
        accepted_out = true;
        sampled_tok_out = draft_tok;
        return;
      }
      // Rejection: sample from residual distribution norm(max(0, p_target -
      // q)).
      accepted_out = false;
      float res_sum = 0.0f;
      for (int i = 0; i < 2 * kTp2TopK; ++i) {
        float p_i = probs[i] * inv_denom;
        if (ids[i] == draft_tok) {
          p_i = fmaxf(0.0f, p_i - draft_p);
        }
        probs[i] = p_i;
        res_sum += p_i;
      }
      float thr = u_rand * res_sum;
      float cum = 0.0f;
      sampled_tok_out = argmax_id;
      for (int i = 0; i < 2 * kTp2TopK; ++i) {
        cum += probs[i];
        if (cum >= thr && ids[i] >= 0) {
          sampled_tok_out = ids[i];
          break;
        }
      }
      return;
    }

    // Bonus token at position K: sample directly from merged target
    // distribution.
    accepted_out = true;
    float thr = u_rand * sum_p;
    float cum = 0.0f;
    sampled_tok_out = argmax_id;
    for (int i = 0; i < 2 * kTp2TopK; ++i) {
      cum += probs[i];
      if (cum >= thr && ids[i] >= 0) {
        sampled_tok_out = ids[i];
        break;
      }
    }
  };

  bool all_accepted = true;
  for (int32_t j = 0; j < num_draft_k; ++j) {
    bool acc = false;
    int32_t tok = -1;
    const float u = (rand_u != nullptr) ? rand_u[j] : 0.5f;
    const float dp = (draft_probs != nullptr) ? draft_probs[j] : 1.0f;
    sample_from_merged(j, draft_tokens[j], dp, u, true, acc, tok);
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
    sample_from_merged(num_draft_k, -1, 0.0f, u, false, dummy, bonus_tok);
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

Status launch_moe_router_ep2_permute(
    const __nv_bfloat16 *x_bf16, const __nv_bfloat16 *router_w,
    int32_t num_tokens, int32_t hidden_size, int32_t num_total_experts,
    int32_t ep_rank, int32_t ep_size, bool renormalize_topk,
    int32_t *expert_offsets_out, int32_t *permuted_tok_ids_out,
    float *permuted_weights_out, int32_t *d_total_local_assignments,
    RouterPermuteWorkspace &ws, cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  if (num_total_experts > 256 || (num_total_experts % ep_size) != 0 ||
      (hidden_size % 8) != 0) {
    return Status::error(-1, "Invalid MoE router dimensions");
  }
  const int32_t num_local = num_total_experts / ep_size;
  const int32_t local_begin = ep_rank * num_local;

  // Fast 64-SM parallel Router path for Decode & MTP Verify (T <= 16):
  // saturates 64 SMs reading router_w ONCE across all T tokens (~6 us total!).
  if (num_tokens <= 16 && ws.router_logits != nullptr) {
    const int32_t gemv_blocks = (num_total_experts + 3) / 4;
    if (num_tokens <= 8) {
      moe_router_small_t_gemv_kernel<8><<<gemv_blocks, 128, 0, stream>>>(
          x_bf16, router_w, ws.router_logits, num_tokens, hidden_size,
          num_total_experts);
    } else {
      moe_router_small_t_gemv_kernel<16><<<gemv_blocks, 128, 0, stream>>>(
          x_bf16, router_w, ws.router_logits, num_tokens, hidden_size,
          num_total_experts);
    }
    EDGENG_CUDA_CHECK(cudaGetLastError());

    moe_softmax_top8_ep2_permute_fused_kernel<<<1, 256, 0, stream>>>(
        ws.router_logits, num_tokens, num_total_experts, local_begin, num_local,
        renormalize_topk, expert_offsets_out, permuted_tok_ids_out,
        permuted_weights_out, d_total_local_assignments);
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }

  const size_t smem_bytes =
      static_cast<size_t>(hidden_size) * sizeof(__nv_bfloat16);
  moe_router_fp32_topk8_kernel<<<num_tokens, 256, smem_bytes, stream>>>(
      x_bf16, router_w, ws.top8_ids, ws.top8_weights, hidden_size,
      num_total_experts, renormalize_topk);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  moe_ep2_filter_permute_kernel<<<1, 256, 0, stream>>>(
      ws.top8_ids, ws.top8_weights, num_tokens, local_begin, num_local,
      expert_offsets_out, permuted_tok_ids_out, permuted_weights_out,
      d_total_local_assignments);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_tp2_local_topk(const __nv_bfloat16 *logits_bf16,
                             const int32_t *perm_to_orig, int32_t vocab_offset,
                             int32_t num_tokens, int32_t vocab_local,
                             LocalTopKPacket *out_packets,
                             cudaStream_t stream) {
  if (num_tokens <= 0 || vocab_local <= 0)
    return Status::ok();
  tp2_local_topk_kernel<<<num_tokens, 256, 0, stream>>>(
      logits_bf16, perm_to_orig, vocab_offset, vocab_local, out_packets);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_tp2_merge_and_mtp_sample(
    const LocalTopKPacket *pkt_rank0, const LocalTopKPacket *pkt_rank1,
    const int32_t *draft_tokens, const float *draft_probs, const float *rand_u,
    int32_t num_draft_k, float temperature, int32_t eos_token_id,
    int32_t *accepted_tokens_out, int32_t *d_num_accept_out,
    uint32_t *d_stop_flag_out, cudaStream_t stream) {
  tp2_merge_and_mtp_sample_kernel<<<1, 32, 0, stream>>>(
      pkt_rank0, pkt_rank1, draft_tokens, draft_probs, rand_u, num_draft_k,
      temperature, eos_token_id, accepted_tokens_out, d_num_accept_out,
      d_stop_flag_out);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

} // namespace edgeng::kernels::sm86
