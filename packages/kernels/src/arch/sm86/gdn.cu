#include "edgeng/kernels/arch/sm86.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/device_primitives.cuh"
#include "mma_ptx.cuh"

namespace edgeng::kernels {

namespace {

using sm86::mma_m16n8k16_f32_bf16;

__device__ __forceinline__ float softplus_f32(float x) {
  return (x > 20.0f) ? x : log1pf(__expf(x));
}

// ============================================================================
// Stage 1: Fused Conv1D (k=4) + SiLU + L2Norm(Q, K) + Alpha/Beta Gate
//   Grid: (total_heads = 2*H_k + H_v, num_t_chunks), Block: 128 threads (D=128)
//   Each thread owns 1 channel inside its head and keeps the 4-tap conv window
//   in registers across its token chunk.
// ============================================================================
template <bool kVerify = false, int kFixedHk = 8, int kFixedHv = 16>
__global__ void gdn_conv_l2norm_gates_kernel(
    const __nv_bfloat16 *__restrict__ qkv_raw,
    const __nv_bfloat16 *__restrict__ a_raw,
    const __nv_bfloat16 *__restrict__ b_raw,
    __nv_bfloat16 *__restrict__ conv_state,
    const __nv_bfloat16 *__restrict__ conv_w,
    const __nv_bfloat16 *__restrict__ conv_bias,
    const float *__restrict__ A_log, const __nv_bfloat16 *__restrict__ dt_bias,
    float *__restrict__ q_f32, float *__restrict__ k_f32,
    float *__restrict__ v_f32, float *__restrict__ alpha_f32,
    float *__restrict__ beta_f32, int32_t T, int32_t t_chunk_size,
    const int32_t *__restrict__ d_commit_steps, bool update_conv_state,
    int32_t H_k, int32_t H_v, int32_t qkv_stride, int32_t ab_stride,
    float l2_eps, float q_scale) {
  constexpr int32_t kD = 128;
  if constexpr (kVerify) {
    H_k = kFixedHk;
    H_v = kFixedHv;
    t_chunk_size = 1;
    update_conv_state = false;
    d_commit_steps = nullptr;
  }
  const int32_t head_global = static_cast<int32_t>(blockIdx.x);
  const int32_t t_begin = static_cast<int32_t>(blockIdx.y) * t_chunk_size;
  const int32_t t_end = kVerify ? t_begin + 1 : min(T, t_begin + t_chunk_size);
  if (t_begin >= t_end)
    return;

  const int32_t d = static_cast<int32_t>(threadIdx.x); // 0..127
  const int32_t c = head_global * kD + d;

  const bool is_q = (head_global < H_k);
  const bool is_k = (head_global >= H_k && head_global < 2 * H_k);
  const bool is_v = (head_global >= 2 * H_k);
  const int32_t local_h =
      is_q ? head_global
           : (is_k ? (head_global - H_k) : (head_global - 2 * H_k));

  // Load 4-tap depthwise conv weights & optional bias once into registers.
  const __nv_bfloat16 *cw = conv_w + static_cast<size_t>(c) * 4;
  const uint2 wp = *reinterpret_cast<const uint2 *>(cw);
  cw = reinterpret_cast<const __nv_bfloat16 *>(&wp);
  const float w0 = __bfloat162float(cw[0]);
  const float w1 = __bfloat162float(cw[1]);
  const float w2 = __bfloat162float(cw[2]);
  const float w3 = __bfloat162float(cw[3]);
  const float cb =
      (conv_bias != nullptr) ? __bfloat162float(conv_bias[c]) : 0.0f;

  // Prime 3-tap history [h1, h2, h3] for token (t_begin - 3, -2, -1).
  float h1, h2, h3;
  auto load_hist = [&](int32_t idx) -> float {
    if (idx < 0) {
      return __bfloat162float(
          conv_state[static_cast<size_t>(c) * 3 + (3 + idx)]);
    }
    return __bfloat162float(qkv_raw[static_cast<size_t>(idx) * qkv_stride + c]);
  };
  h1 = load_hist(t_begin - 3);
  h2 = load_hist(t_begin - 2);
  h3 = load_hist(t_begin - 1);

  const int32_t commit_steps =
      (d_commit_steps != nullptr) ? min(T, *d_commit_steps) : T;

  // For V-heads, lane 0 also computes alpha[t, h] & beta[t, h] (zero extra
  // launch!).
  const float neg_exp_a = (is_v && d == 0) ? (-__expf(A_log[local_h])) : 0.0f;
  const float dt_b =
      (is_v && d == 0) ? __bfloat162float(dt_bias[local_h]) : 0.0f;

  __shared__ float smem_sq[4];
  const int lane = d & 31;
  const int warp = d >> 5;

  for (int32_t t = t_begin; t < t_end; ++t) {
    const float x_cur =
        __bfloat162float(qkv_raw[static_cast<size_t>(t) * qkv_stride + c]);
    const float h0 = h1;
    h1 = h2;
    h2 = h3;
    h3 = x_cur;

    const float conv_val =
        fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, fmaf(h3, w3, cb))));
    const float act = silu_f32(conv_val);

    if (is_v) {
      v_f32[(static_cast<size_t>(t) * H_v + local_h) * kD + d] = act;
      if (d == 0) {
        const float a_v = __bfloat162float(
            a_raw[static_cast<size_t>(t) * ab_stride + local_h]);
        const float b_v = __bfloat162float(
            b_raw[static_cast<size_t>(t) * ab_stride + local_h]);
        const float g = neg_exp_a * softplus_f32(a_v + dt_b);
        alpha_f32[static_cast<size_t>(t) * H_v + local_h] = __expf(g);
        beta_f32[static_cast<size_t>(t) * H_v + local_h] =
            1.0f / (1.0f + __expf(-b_v));
      }
    } else {
      // L2 normalization across D=128 threads.
      float sq = act * act;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, offset);
      }
      if (lane == 0)
        smem_sq[warp] = sq;
      __syncthreads();
      // All threads read the same four warp sums. Complete those reads
      // before warp zero can reuse its slot on the next iteration.
      const float total = (smem_sq[0] + smem_sq[1]) + (smem_sq[2] + smem_sq[3]);
      if (t + 1 < t_end)
        __syncthreads();
      const float norm_val =
          act * rsqrtf(total + l2_eps) * (is_q ? q_scale : 1.0f);
      if (is_q) {
        q_f32[(static_cast<size_t>(t) * H_k + local_h) * kD + d] = norm_val;
      } else {
        k_f32[(static_cast<size_t>(t) * H_k + local_h) * kD + d] = norm_val;
      }
    }

    // Update conv_state right at the final committed token.
    if (update_conv_state && (t + 1 == commit_steps)) {
      __nv_bfloat16 *cs = conv_state + static_cast<size_t>(c) * 3;
      cs[0] = __float2bfloat16(h1);
      cs[1] = __float2bfloat16(h2);
      cs[2] = __float2bfloat16(h3);
    }
  }
}

__global__ void
gdn_commit_conv_state_kernel(const __nv_bfloat16 *__restrict__ qkv_raw,
                             __nv_bfloat16 *__restrict__ conv_state,
                             const int32_t *__restrict__ d_num_accept,
                             int32_t static_steps, int32_t D_qkv,
                             int32_t qkv_stride) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= D_qkv)
    return;
  const int32_t n = (d_num_accept != nullptr) ? *d_num_accept : static_steps;
  if (n <= 0)
    return;

  __nv_bfloat16 *cs = conv_state + static_cast<size_t>(c) * 3;
  const __nv_bfloat16 old0 = cs[0];
  const __nv_bfloat16 old1 = cs[1];
  const __nv_bfloat16 old2 = cs[2];

  auto fetch = [&](int32_t idx) -> __nv_bfloat16 {
    if (idx == -3)
      return old0;
    if (idx == -2)
      return old1;
    if (idx == -1)
      return old2;
    return qkv_raw[static_cast<size_t>(idx) * qkv_stride + c];
  };

  cs[0] = fetch(n - 3);
  cs[1] = fetch(n - 2);
  cs[2] = fetch(n - 1);
}

// ============================================================================
__device__ __forceinline__ unsigned bf16x2_as_u32(__nv_bfloat162 v) {
  return *reinterpret_cast<unsigned *>(&v);
}
template <int kSteps, int kRows, int kHk = 8, int kHv = 16>
__global__ void
gdn_verify_kernel(const float *__restrict__ q, const float *__restrict__ k,
                  const float *__restrict__ v, const float *__restrict__ alpha,
                  const float *__restrict__ beta,
                  const float *__restrict__ state, float *__restrict__ out) {
  constexpr int kGqa = kHv / kHk;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int group = tid % 32 / 4;
  const int lane = tid % 4;
  const int hv = blockIdx.y;
  const int first = blockIdx.x * kRows;
  const int t = min(group, kSteps - 1);
  const int off = (t * kHk + hv / kGqa) * 128;
  const float *src =
      warp == kRows / 8 ? k + off
                        : state + ((hv * 128 + first + warp * 8 + group) * 128);
  __shared__ float proj[16][kRows + 8];
  float a[kSteps], b[kSteps], values[kSteps];
#pragma unroll
  for (int i = 0; i < kSteps; ++i) {
    a[i] = alpha[i * kHv + hv];
    b[i] = beta[i * kHv + hv];
    values[i] = v[(i * kHv + hv) * 128 + first + tid % kRows];
  }
  float acc[4] = {};
#pragma unroll
  for (int j = 0; j < 128; j += 16) {
    const int c = j + lane * 4;
    const float4 x = *reinterpret_cast<const float4 *>(k + off + c);
    const float4 y = *reinterpret_cast<const float4 *>(q + off + c);
    const float4 z = *reinterpret_cast<const float4 *>(src + c);
    const uint32_t ka[4] = {bf16x2_as_u32(__floats2bfloat162_rn(x.x, x.y)),
                            bf16x2_as_u32(__floats2bfloat162_rn(y.x, y.y)),
                            bf16x2_as_u32(__floats2bfloat162_rn(x.z, x.w)),
                            bf16x2_as_u32(__floats2bfloat162_rn(y.z, y.w))};
    const uint32_t sb[2] = {bf16x2_as_u32(__floats2bfloat162_rn(z.x, z.y)),
                            bf16x2_as_u32(__floats2bfloat162_rn(z.z, z.w))};
    mma_m16n8k16_f32_bf16(acc, ka, sb, acc);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    proj[group + i / 2 * 8][warp * 8 + lane * 2 + i % 2] = acc[i];
  __syncthreads();
  // Track decayed update coefficients without dividing by a gate.
  if (tid < kRows) {
    float d[kSteps];
    float decay = 1.0f;
#pragma unroll
    for (int i = 0; i < kSteps; ++i) {
      decay *= a[i];
      float pred = proj[i][tid] * decay;
      float y = proj[i + 8][tid] * decay;
#pragma unroll
      for (int j = 0; j < i; ++j)
        d[j] *= a[i];
#pragma unroll
      for (int j = 0; j < i; ++j) {
        pred += proj[i][kRows + j] * d[j];
        y += proj[i + 8][kRows + j] * d[j];
      }
      d[i] = b[i] * (values[i] - pred);
      out[(i * kHv + hv) * 128 + first + tid] =
          y + proj[i + 8][kRows + i] * d[i];
    }
  }
}

// ============================================================================
// Stage 2A-Fast: 32-Lane/Row Zero-SMEM Zero-Sync FP32 GDN Recurrence (2<=T<=8)
//   - 1 full warp (32 lanes) = 1 v-row (128 dims = 32 float4s -> 1 float4/lane)
//   - 4 warps/block (128 threads = 4 v-rows/block) -> 768 blocks for H_v=24!
//   - Works for both single-slot (B=1) and batched (B=1..4) with identical
//     reduction order (0.000e+00 bit-exact between single and batched!).
// ============================================================================
template <bool WriteState, bool WriteOutput, int kFixedSteps = 0>
__global__ void __launch_bounds__(128, 12) gdn_recurrence_warp_fp32_kernel(
    const float *__restrict__ q_f32, const float *__restrict__ k_f32,
    const float *__restrict__ v_f32, const float *__restrict__ alpha_f32,
    const float *__restrict__ beta_f32, float *__restrict__ state_s,
    float *__restrict__ o_f32, int32_t max_steps,
    const int32_t *__restrict__ d_num_steps, int32_t H_k, int32_t H_v) {
  constexpr int32_t kD = 128;
  constexpr int32_t kWarps = 4;

  const int32_t steps =
      kFixedSteps ? kFixedSteps
                  : ((d_num_steps != nullptr) ? min(max_steps, *d_num_steps)
                                              : max_steps);
  if (steps <= 0)
    return;

  const int32_t warp_id = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t global_row =
      static_cast<int32_t>(blockIdx.x) * kWarps + warp_id;
  const int32_t h_v = global_row >> 7;    // / 128
  const int32_t v_row = global_row & 127; // % 128
  if (h_v >= H_v)
    return;
  const int32_t h_k = h_v / (H_v / H_k);

  float4 *s_row4 = reinterpret_cast<float4 *>(
      state_s + (static_cast<size_t>(h_v) * kD + v_row) * kD);

  float4 s;
  if constexpr (WriteState) {
    s = s_row4[lane];
  } else {
    s = ld_global_cs_f4(s_row4 + lane);
  }

  const float4 *k4_base = reinterpret_cast<const float4 *>(k_f32);
  const float4 *q4_base = reinterpret_cast<const float4 *>(q_f32);

#pragma unroll 1
  for (int32_t t = 0; t < steps; ++t) {
    const size_t ab_idx = static_cast<size_t>(t) * H_v + h_v;
    const float alpha = __ldg(alpha_f32 + ab_idx);
    const float beta = __ldg(beta_f32 + ab_idx);
    const float v_val = __ldg(v_f32 + ab_idx * kD + v_row);

    const size_t qk_off = (static_cast<size_t>(t) * H_k + h_k) * 32 + lane;
    const float4 kv = __ldg(k4_base + qk_off);

    float dot_k = s.x * kv.x + s.y * kv.y + s.z * kv.z + s.w * kv.w;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot_k += __shfl_xor_sync(0xFFFFFFFFu, dot_k, offset);
    }

    const float delta = beta * (v_val - alpha * dot_k);
    s.x = fmaf(alpha, s.x, delta * kv.x);
    s.y = fmaf(alpha, s.y, delta * kv.y);
    s.z = fmaf(alpha, s.z, delta * kv.z);
    s.w = fmaf(alpha, s.w, delta * kv.w);

    if constexpr (WriteOutput) {
      const float4 qv = __ldg(q4_base + qk_off);
      float dot_q = s.x * qv.x + s.y * qv.y + s.z * qv.z + s.w * qv.w;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        dot_q += __shfl_xor_sync(0xFFFFFFFFu, dot_q, offset);
      }
      if (lane == 0) {
        o_f32[ab_idx * kD + v_row] = dot_q;
      }
    }
  }

  if constexpr (WriteState) {
    s_row4[lane] = s;
  }
}

template <bool WriteState, bool WriteOutput>
__global__ void __launch_bounds__(128, 12)
    gdn_recurrence_warp_fp32_batch_kernel(
        GdnBatchSlots slots, int32_t max_steps,
        const int32_t *__restrict__ d_num_steps_arr, int32_t H_k, int32_t H_v) {
  constexpr int32_t kD = 128;
  constexpr int32_t kWarps = 4;
  const int32_t b_idx = static_cast<int32_t>(blockIdx.y);
  if (b_idx >= slots.batch_size)
    return;
  const int32_t steps = (d_num_steps_arr != nullptr)
                            ? min(max_steps, d_num_steps_arr[b_idx])
                            : max_steps;
  if (steps <= 0)
    return;

  const int32_t warp_id = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t global_row =
      static_cast<int32_t>(blockIdx.x) * kWarps + warp_id;
  const int32_t h_v = global_row >> 7;
  const int32_t v_row = global_row & 127;
  if (h_v >= H_v)
    return;
  const int32_t h_k = h_v / (H_v / H_k);

  const float *q_f32 = slots.q_f32[b_idx];
  const float *k_f32 = slots.k_f32[b_idx];
  const float *v_f32 = slots.v_f32[b_idx];
  const float *alpha_f32 = slots.alpha_f32[b_idx];
  const float *beta_f32 = slots.beta_f32[b_idx];
  float *state_s = slots.state_s[b_idx];
  float *o_f32 = slots.o_f32[b_idx];

  float4 *s_row4 = reinterpret_cast<float4 *>(
      state_s + (static_cast<size_t>(h_v) * kD + v_row) * kD);

  float4 s;
  if constexpr (WriteState) {
    s = s_row4[lane];
  } else {
    s = ld_global_cs_f4(s_row4 + lane);
  }

  const float4 *k4_base = reinterpret_cast<const float4 *>(k_f32);
  const float4 *q4_base = reinterpret_cast<const float4 *>(q_f32);

#pragma unroll 1
  for (int32_t t = 0; t < steps; ++t) {
    const size_t ab_idx = static_cast<size_t>(t) * H_v + h_v;
    const float alpha = __ldg(alpha_f32 + ab_idx);
    const float beta = __ldg(beta_f32 + ab_idx);
    const float v_val = __ldg(v_f32 + ab_idx * kD + v_row);

    const size_t qk_off = (static_cast<size_t>(t) * H_k + h_k) * 32 + lane;
    const float4 kv = __ldg(k4_base + qk_off);

    float dot_k = s.x * kv.x + s.y * kv.y + s.z * kv.z + s.w * kv.w;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot_k += __shfl_xor_sync(0xFFFFFFFFu, dot_k, offset);
    }

    const float delta = beta * (v_val - alpha * dot_k);
    s.x = fmaf(alpha, s.x, delta * kv.x);
    s.y = fmaf(alpha, s.y, delta * kv.y);
    s.z = fmaf(alpha, s.z, delta * kv.z);
    s.w = fmaf(alpha, s.w, delta * kv.w);

    if constexpr (WriteOutput) {
      const float4 qv = __ldg(q4_base + qk_off);
      float dot_q = s.x * qv.x + s.y * qv.y + s.z * qv.z + s.w * qv.w;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        dot_q += __shfl_xor_sync(0xFFFFFFFFu, dot_q, offset);
      }
      if (lane == 0) {
        o_f32[ab_idx * kD + v_row] = dot_q;
      }
    }
  }

  if constexpr (WriteState) {
    s_row4[lane] = s;
  }
}

__device__ __forceinline__ const GdnLayerCommitPointers *
select_slot_layers(const GdnMultiLayerCommitDesc &desc, int32_t b_idx) {
  switch (b_idx) {
  case 0:
    return desc.slot_layers[0];
  case 1:
    return desc.slot_layers[1];
  case 2:
    return desc.slot_layers[2];
  default:
    return desc.slot_layers[3];
  }
}

// Fused Multi-Layer Conv-State Commit across all L independent GDN layers and
// B = 1..4 slots in ONE launch (eliminates L-1 wave-tail launches!).
__global__ void
gdn_commit_conv_state_layers_kernel(GdnMultiLayerCommitDesc desc,
                                    const int32_t *__restrict__ d_num_accept,
                                    int32_t D_qkv, int32_t qkv_stride) {
  const int32_t b_idx = static_cast<int32_t>(blockIdx.z);
  const int32_t l_idx = static_cast<int32_t>(blockIdx.y);
  if (b_idx >= desc.batch_size || l_idx >= desc.num_layers)
    return;
  const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= D_qkv)
    return;
  const int32_t n = d_num_accept[b_idx];
  if (n <= 0)
    return;

  const GdnLayerCommitPointers *lp = select_slot_layers(desc, b_idx) + l_idx;
  __nv_bfloat16 *cs = lp->conv_state + static_cast<size_t>(c) * 3;
  const __nv_bfloat16 *qkv_raw = lp->qkv_raw_save;
  const __nv_bfloat16 old0 = cs[0];
  const __nv_bfloat16 old1 = cs[1];
  const __nv_bfloat16 old2 = cs[2];

  auto fetch = [&](int32_t idx) -> __nv_bfloat16 {
    if (idx == -3)
      return old0;
    if (idx == -2)
      return old1;
    if (idx == -1)
      return old2;
    return qkv_raw[static_cast<size_t>(idx) * qkv_stride + c];
  };

  cs[0] = fetch(n - 3);
  cs[1] = fetch(n - 2);
  cs[2] = fetch(n - 1);
}

// Fused Multi-Layer 32-Lane/Row FP32 State-S Commit across all L independent
// GDN layers in ONE continuous DRAM stream (zero inter-layer barrier drains!).
__global__ void __launch_bounds__(128, 12)
    gdn_recurrence_warp_fp32_commit_layers_kernel(
        GdnMultiLayerCommitDesc desc, int32_t max_steps,
        const int32_t *__restrict__ d_num_accept, int32_t H_k, int32_t H_v) {
  constexpr int32_t kD = 128;
  constexpr int32_t kWarps = 4;
  const int32_t b_idx = static_cast<int32_t>(blockIdx.z);
  const int32_t l_idx = static_cast<int32_t>(blockIdx.y);
  if (b_idx >= desc.batch_size || l_idx >= desc.num_layers)
    return;
  const int32_t steps = min(max_steps, d_num_accept[b_idx]);
  if (steps <= 0)
    return;

  const int32_t warp_id = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t global_row =
      static_cast<int32_t>(blockIdx.x) * kWarps + warp_id;
  const int32_t h_v = global_row >> 7;
  const int32_t v_row = global_row & 127;
  if (h_v >= H_v)
    return;
  const int32_t h_k = h_v / (H_v / H_k);

  const GdnLayerCommitPointers *lp = select_slot_layers(desc, b_idx) + l_idx;
  float4 *s_row4 = reinterpret_cast<float4 *>(
      lp->state_s + (static_cast<size_t>(h_v) * kD + v_row) * kD);
  float4 s = s_row4[lane];

  const float4 *k4_base = reinterpret_cast<const float4 *>(lp->k_f32);
  const float *alpha_f32 = lp->alpha_f32;
  const float *beta_f32 = lp->beta_f32;
  const float *v_f32 = lp->v_f32;

#pragma unroll 1
  for (int32_t t = 0; t < steps; ++t) {
    const size_t ab_idx = static_cast<size_t>(t) * H_v + h_v;
    const float alpha = __ldg(alpha_f32 + ab_idx);
    const float beta = __ldg(beta_f32 + ab_idx);
    const float v_val = __ldg(v_f32 + ab_idx * kD + v_row);

    const size_t qk_off = (static_cast<size_t>(t) * H_k + h_k) * 32 + lane;
    const float4 kv = __ldg(k4_base + qk_off);

    float dot_k = s.x * kv.x + s.y * kv.y + s.z * kv.z + s.w * kv.w;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot_k += __shfl_xor_sync(0xFFFFFFFFu, dot_k, offset);
    }

    const float delta = beta * (v_val - alpha * dot_k);
    s.x = fmaf(alpha, s.x, delta * kv.x);
    s.y = fmaf(alpha, s.y, delta * kv.y);
    s.z = fmaf(alpha, s.z, delta * kv.z);
    s.w = fmaf(alpha, s.w, delta * kv.w);
  }

  s_row4[lane] = s;
}

// Stage 2A: Low-Latency Register-Resident GDN Recurrence (Decode/Verify/Commit)
//   - 8 lanes per v-row (3 shuffles/dot), 64 threads/block = 8 v-rows ->
//     256 blocks for TP2 H_v=16. SMEM-cached Q/K/V for T <= 8.
//   - WriteState=false enables Read-Only MTP Verify (cuts state BW in HALF!).
// ============================================================================
template <bool WriteState, bool WriteOutput, int kSteps = 0>
__global__ void __launch_bounds__(64, kSteps ? 4 : 12) gdn_recurrence_kernel(
    const float *__restrict__ q_f32, const float *__restrict__ k_f32,
    const float *__restrict__ v_f32, const float *__restrict__ alpha_f32,
    const float *__restrict__ beta_f32, float *__restrict__ state_s,
    float *__restrict__ o_f32, int32_t max_steps,
    const int32_t *__restrict__ d_num_steps, int32_t H_k, int32_t H_v) {
  constexpr int32_t kD = 128;
  constexpr int32_t kVRowsPerBlock = 8;
  constexpr int32_t kChunkT = 8;

  const int32_t steps = kSteps ? kSteps
                        : (d_num_steps != nullptr)
                            ? min(max_steps, *d_num_steps)
                            : max_steps;
  if (steps <= 0)
    return;

  const int32_t blocks_per_head = kD / kVRowsPerBlock; // 16
  const int32_t h_v = static_cast<int32_t>(blockIdx.x) / blocks_per_head;
  const int32_t v_blk = static_cast<int32_t>(blockIdx.x) % blocks_per_head;
  const int32_t h_k = h_v / (H_v / H_k);

  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..63
  const int32_t sub_id = tid >> 3;                       // 0..7 (v-row in blk)
  const int32_t sub_lane = tid & 7;                      // 0..7 (8 lanes/row)
  const int32_t v_row = v_blk * kVRowsPerBlock + sub_id;

  float4 *s_row4 = reinterpret_cast<float4 *>(
      state_s + (static_cast<size_t>(h_v) * kD + v_row) * kD);

  float4 s0, s1, s2, s3;
  if constexpr (WriteState) {
    s0 = s_row4[sub_lane + 0];
    s1 = s_row4[sub_lane + 8];
    s2 = s_row4[sub_lane + 16];
    s3 = s_row4[sub_lane + 24];
  } else {
    s0 = ld_global_cs_f4(s_row4 + sub_lane + 0);
    s1 = ld_global_cs_f4(s_row4 + sub_lane + 8);
    s2 = ld_global_cs_f4(s_row4 + sub_lane + 16);
    s3 = ld_global_cs_f4(s_row4 + sub_lane + 24);
  }

  __shared__ float4 s_q[kChunkT][32];            // 4 KB
  __shared__ float4 s_k[kChunkT][32];            // 4 KB
  __shared__ float s_v[kChunkT][kVRowsPerBlock]; // 256 B
  __shared__ float s_alpha[kChunkT];
  __shared__ float s_beta[kChunkT];

  for (int32_t t_base = 0; t_base < steps; t_base += kChunkT) {
    const int32_t chunk = min(kChunkT, steps - t_base);

    const int32_t total_f4 = chunk * 32;
    for (int32_t idx = tid; idx < total_f4; idx += 64) {
      const int32_t ct = idx >> 5;
      const int32_t c4 = idx & 31;
      const int32_t t = t_base + ct;
      const size_t qk_base = (static_cast<size_t>(t) * H_k + h_k) * 32;
      if constexpr (WriteOutput)
        s_q[ct][c4] =
            __ldg(reinterpret_cast<const float4 *>(q_f32) + qk_base + c4);
      s_k[ct][c4] =
          __ldg(reinterpret_cast<const float4 *>(k_f32) + qk_base + c4);
    }
    if (tid < chunk * kVRowsPerBlock) {
      const int32_t ct = tid >> 3;
      const int32_t vr_local = tid & 7;
      s_v[ct][vr_local] =
          __ldg(v_f32 + (static_cast<size_t>(t_base + ct) * H_v + h_v) * kD +
                v_blk * kVRowsPerBlock + vr_local);
    }
    if (tid < chunk) {
      const size_t ab_idx = static_cast<size_t>(t_base + tid) * H_v + h_v;
      s_alpha[tid] = __ldg(alpha_f32 + ab_idx);
      s_beta[tid] = __ldg(beta_f32 + ab_idx);
    }
    __syncthreads();

    for (int32_t ct = 0; ct < chunk; ++ct) {
      const float alpha = s_alpha[ct];
      const float beta = s_beta[ct];

      const float4 k0 = s_k[ct][sub_lane + 0];
      const float4 k1 = s_k[ct][sub_lane + 8];
      const float4 k2 = s_k[ct][sub_lane + 16];
      const float4 k3 = s_k[ct][sub_lane + 24];

      float dot_k = s0.x * k0.x + s0.y * k0.y + s0.z * k0.z + s0.w * k0.w;
      dot_k = fmaf(s1.x, k1.x,
                   fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, fmaf(s1.w, k1.w, dot_k))));
      dot_k = fmaf(s2.x, k2.x,
                   fmaf(s2.y, k2.y, fmaf(s2.z, k2.z, fmaf(s2.w, k2.w, dot_k))));
      dot_k = fmaf(s3.x, k3.x,
                   fmaf(s3.y, k3.y, fmaf(s3.z, k3.z, fmaf(s3.w, k3.w, dot_k))));
      dot_k += __shfl_xor_sync(0xFFFFFFFFu, dot_k, 4, 8);
      dot_k += __shfl_xor_sync(0xFFFFFFFFu, dot_k, 2, 8);
      dot_k += __shfl_xor_sync(0xFFFFFFFFu, dot_k, 1, 8);

      const float delta = beta * (s_v[ct][sub_id] - alpha * dot_k);

      s0.x = fmaf(alpha, s0.x, delta * k0.x);
      s0.y = fmaf(alpha, s0.y, delta * k0.y);
      s0.z = fmaf(alpha, s0.z, delta * k0.z);
      s0.w = fmaf(alpha, s0.w, delta * k0.w);

      s1.x = fmaf(alpha, s1.x, delta * k1.x);
      s1.y = fmaf(alpha, s1.y, delta * k1.y);
      s1.z = fmaf(alpha, s1.z, delta * k1.z);
      s1.w = fmaf(alpha, s1.w, delta * k1.w);

      s2.x = fmaf(alpha, s2.x, delta * k2.x);
      s2.y = fmaf(alpha, s2.y, delta * k2.y);
      s2.z = fmaf(alpha, s2.z, delta * k2.z);
      s2.w = fmaf(alpha, s2.w, delta * k2.w);

      s3.x = fmaf(alpha, s3.x, delta * k3.x);
      s3.y = fmaf(alpha, s3.y, delta * k3.y);
      s3.z = fmaf(alpha, s3.z, delta * k3.z);
      s3.w = fmaf(alpha, s3.w, delta * k3.w);

      if constexpr (WriteOutput) {
        const float4 q0 = s_q[ct][sub_lane + 0];
        const float4 q1 = s_q[ct][sub_lane + 8];
        const float4 q2 = s_q[ct][sub_lane + 16];
        const float4 q3 = s_q[ct][sub_lane + 24];

        float dot_q = s0.x * q0.x + s0.y * q0.y + s0.z * q0.z + s0.w * q0.w;
        dot_q =
            fmaf(s1.x, q1.x,
                 fmaf(s1.y, q1.y, fmaf(s1.z, q1.z, fmaf(s1.w, q1.w, dot_q))));
        dot_q =
            fmaf(s2.x, q2.x,
                 fmaf(s2.y, q2.y, fmaf(s2.z, q2.z, fmaf(s2.w, q2.w, dot_q))));
        dot_q =
            fmaf(s3.x, q3.x,
                 fmaf(s3.y, q3.y, fmaf(s3.z, q3.z, fmaf(s3.w, q3.w, dot_q))));
        dot_q += __shfl_xor_sync(0xFFFFFFFFu, dot_q, 4, 8);
        dot_q += __shfl_xor_sync(0xFFFFFFFFu, dot_q, 2, 8);
        dot_q += __shfl_xor_sync(0xFFFFFFFFu, dot_q, 1, 8);

        if (sub_lane == 0) {
          o_f32[(static_cast<size_t>(t_base + ct) * H_v + h_v) * kD + v_row] =
              dot_q;
        }
      }
    }

    if (t_base + kChunkT < steps) {
      __syncthreads();
    }
  }

  if constexpr (WriteState) {
    s_row4[sub_lane + 0] = s0;
    s_row4[sub_lane + 8] = s1;
    s_row4[sub_lane + 16] = s2;
    s_row4[sub_lane + 24] = s3;
  }
}

// ============================================================================
// Batched Multi-Slot GDN Kernels (B = 1..4 in ONE kernel launch!)
//   - Eliminates 4x serialized low-occupancy wave tails & graph node barriers.
//   - Fuses strided qkv_raw capture straight into conv1d (eliminates 120 copy
//     kernels/step at B=4).
// ============================================================================
template <bool kVerify = false, int kFixedHk = 8, int kFixedHv = 16>
__global__ void gdn_conv_l2norm_gates_batch_kernel(
    const __nv_bfloat16 *__restrict__ qkv_packed,
    const __nv_bfloat16 *__restrict__ a_packed,
    const __nv_bfloat16 *__restrict__ b_packed, GdnBatchSlots slots,
    const __nv_bfloat16 *__restrict__ conv_w,
    const __nv_bfloat16 *__restrict__ conv_bias,
    const float *__restrict__ A_log, const __nv_bfloat16 *__restrict__ dt_bias,
    int32_t W, int32_t t_chunk_size,
    const int32_t *__restrict__ d_commit_steps_arr, bool update_conv_state,
    int32_t H_k, int32_t H_v, int32_t qkv_stride, int32_t ab_stride,
    float l2_eps, float q_scale) {
  constexpr int32_t kD = 128;
  if constexpr (kVerify) {
    H_k = kFixedHk;
    H_v = kFixedHv;
    t_chunk_size = 1;
    update_conv_state = false;
    d_commit_steps_arr = nullptr;
  }
  const int32_t b_idx = static_cast<int32_t>(blockIdx.z);
  if (b_idx >= slots.batch_size)
    return;

  const int32_t head_global = static_cast<int32_t>(blockIdx.x);
  const int32_t t_begin = static_cast<int32_t>(blockIdx.y) * t_chunk_size;
  const int32_t t_end =
      kVerify ? (t_begin + 1) : min(W, t_begin + t_chunk_size);
  if (t_begin >= t_end)
    return;

  const int32_t d = static_cast<int32_t>(threadIdx.x);
  const int32_t c = head_global * kD + d;
  const int32_t D_qkv = (2 * H_k + H_v) * kD;

  const __nv_bfloat16 *qkv_raw =
      qkv_packed + static_cast<size_t>(b_idx) * W * qkv_stride;
  const __nv_bfloat16 *a_raw =
      a_packed + static_cast<size_t>(b_idx) * W * ab_stride;
  const __nv_bfloat16 *b_raw =
      b_packed + static_cast<size_t>(b_idx) * W * ab_stride;
  __nv_bfloat16 *conv_state = slots.conv_state[b_idx];
  __nv_bfloat16 *qkv_save = slots.qkv_raw_save[b_idx];
  float *q_f32 = slots.q_f32[b_idx];
  float *k_f32 = slots.k_f32[b_idx];
  float *v_f32 = slots.v_f32[b_idx];
  float *alpha_f32 = slots.alpha_f32[b_idx];
  float *beta_f32 = slots.beta_f32[b_idx];

  const bool is_q = (head_global < H_k);
  const bool is_k = (head_global >= H_k && head_global < 2 * H_k);
  const bool is_v = (head_global >= 2 * H_k);
  const int32_t local_h =
      is_q ? head_global
           : (is_k ? (head_global - H_k) : (head_global - 2 * H_k));

  const __nv_bfloat16 *cw = conv_w + static_cast<size_t>(c) * 4;
  const uint2 wp = *reinterpret_cast<const uint2 *>(cw);
  cw = reinterpret_cast<const __nv_bfloat16 *>(&wp);
  const float w0 = __bfloat162float(cw[0]);
  const float w1 = __bfloat162float(cw[1]);
  const float w2 = __bfloat162float(cw[2]);
  const float w3 = __bfloat162float(cw[3]);
  const float cb =
      (conv_bias != nullptr) ? __bfloat162float(conv_bias[c]) : 0.0f;

  auto load_hist = [&](int32_t idx) -> float {
    if (idx < 0) {
      return __bfloat162float(
          conv_state[static_cast<size_t>(c) * 3 + (3 + idx)]);
    }
    return __bfloat162float(qkv_raw[static_cast<size_t>(idx) * qkv_stride + c]);
  };
  float h1 = load_hist(t_begin - 3);
  float h2 = load_hist(t_begin - 2);
  float h3 = load_hist(t_begin - 1);

  const int32_t commit_steps =
      (d_commit_steps_arr != nullptr) ? min(W, d_commit_steps_arr[b_idx]) : W;

  const float neg_exp_a = (is_v && d == 0) ? (-__expf(A_log[local_h])) : 0.0f;
  const float dt_b =
      (is_v && d == 0) ? __bfloat162float(dt_bias[local_h]) : 0.0f;

  __shared__ float smem_sq[4];
  const int lane = d & 31;
  const int warp = d >> 5;

  for (int32_t t = t_begin; t < t_end; ++t) {
    const __nv_bfloat16 x_bf16 =
        qkv_raw[static_cast<size_t>(t) * qkv_stride + c];
    if (qkv_save != nullptr) {
      qkv_save[static_cast<size_t>(t) * D_qkv + c] = x_bf16;
    }
    const float x_cur = __bfloat162float(x_bf16);
    const float h0 = h1;
    h1 = h2;
    h2 = h3;
    h3 = x_cur;

    const float conv_val =
        fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, fmaf(h3, w3, cb))));
    const float act = silu_f32(conv_val);

    if (is_v) {
      v_f32[(static_cast<size_t>(t) * H_v + local_h) * kD + d] = act;
      if (d == 0) {
        const float a_v = __bfloat162float(
            a_raw[static_cast<size_t>(t) * ab_stride + local_h]);
        const float b_v = __bfloat162float(
            b_raw[static_cast<size_t>(t) * ab_stride + local_h]);
        const float g = neg_exp_a * softplus_f32(a_v + dt_b);
        alpha_f32[static_cast<size_t>(t) * H_v + local_h] = __expf(g);
        beta_f32[static_cast<size_t>(t) * H_v + local_h] =
            1.0f / (1.0f + __expf(-b_v));
      }
    } else {
      float sq = act * act;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, offset);
      }
      if (lane == 0)
        smem_sq[warp] = sq;
      __syncthreads();
      const float total = (smem_sq[0] + smem_sq[1]) + (smem_sq[2] + smem_sq[3]);
      if (t + 1 < t_end)
        __syncthreads();
      const float norm_val =
          act * rsqrtf(total + l2_eps) * (is_q ? q_scale : 1.0f);
      if (is_q) {
        q_f32[(static_cast<size_t>(t) * H_k + local_h) * kD + d] = norm_val;
      } else {
        k_f32[(static_cast<size_t>(t) * H_k + local_h) * kD + d] = norm_val;
      }
    }

    if (update_conv_state && (t + 1 == commit_steps)) {
      __nv_bfloat16 *cs = conv_state + static_cast<size_t>(c) * 3;
      cs[0] = __float2bfloat16(h1);
      cs[1] = __float2bfloat16(h2);
      cs[2] = __float2bfloat16(h3);
    }
  }
}

__global__ void
gdn_commit_conv_state_batch_kernel(GdnBatchSlots slots,
                                   const int32_t *__restrict__ d_num_accept_arr,
                                   int32_t D_qkv, int32_t qkv_stride) {
  const int32_t b_idx = static_cast<int32_t>(blockIdx.y);
  if (b_idx >= slots.batch_size)
    return;
  const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= D_qkv)
    return;
  const int32_t n = d_num_accept_arr[b_idx];
  if (n <= 0)
    return;

  const __nv_bfloat16 *qkv_raw = slots.qkv_raw_save[b_idx];
  __nv_bfloat16 *cs = slots.conv_state[b_idx] + static_cast<size_t>(c) * 3;
  const __nv_bfloat16 old0 = cs[0];
  const __nv_bfloat16 old1 = cs[1];
  const __nv_bfloat16 old2 = cs[2];

  auto fetch = [&](int32_t idx) -> __nv_bfloat16 {
    if (idx == -3)
      return old0;
    if (idx == -2)
      return old1;
    if (idx == -1)
      return old2;
    return qkv_raw[static_cast<size_t>(idx) * qkv_stride + c];
  };

  cs[0] = fetch(n - 3);
  cs[1] = fetch(n - 2);
  cs[2] = fetch(n - 1);
}

template <bool WriteState, bool WriteOutput>
__global__ void __launch_bounds__(64, 12)
    gdn_recurrence_batch_kernel(GdnBatchSlots slots, int32_t max_steps,
                                const int32_t *__restrict__ d_num_steps_arr,
                                int32_t H_k, int32_t H_v) {
  constexpr int32_t kD = 128;
  constexpr int32_t kVRowsPerBlock = 8;
  constexpr int32_t kChunkT = 8;

  const int32_t b_idx = static_cast<int32_t>(blockIdx.y);
  if (b_idx >= slots.batch_size)
    return;

  const int32_t steps = (d_num_steps_arr != nullptr)
                            ? min(max_steps, d_num_steps_arr[b_idx])
                            : max_steps;
  if (steps <= 0)
    return;

  const float *q_f32 = slots.q_f32[b_idx];
  const float *k_f32 = slots.k_f32[b_idx];
  const float *v_f32 = slots.v_f32[b_idx];
  const float *alpha_f32 = slots.alpha_f32[b_idx];
  const float *beta_f32 = slots.beta_f32[b_idx];
  float *state_s = slots.state_s[b_idx];
  float *o_f32 = slots.o_f32[b_idx];

  const int32_t blocks_per_head = kD / kVRowsPerBlock; // 16
  const int32_t h_v = static_cast<int32_t>(blockIdx.x) / blocks_per_head;
  const int32_t v_blk = static_cast<int32_t>(blockIdx.x) % blocks_per_head;
  const int32_t h_k = h_v / (H_v / H_k);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t sub_id = tid >> 3;
  const int32_t sub_lane = tid & 7;
  const int32_t v_row = v_blk * kVRowsPerBlock + sub_id;

  float4 *s_row4 = reinterpret_cast<float4 *>(
      state_s + (static_cast<size_t>(h_v) * kD + v_row) * kD);

  float4 s0, s1, s2, s3;
  if constexpr (WriteState) {
    s0 = s_row4[sub_lane + 0];
    s1 = s_row4[sub_lane + 8];
    s2 = s_row4[sub_lane + 16];
    s3 = s_row4[sub_lane + 24];
  } else {
    s0 = ld_global_cs_f4(s_row4 + sub_lane + 0);
    s1 = ld_global_cs_f4(s_row4 + sub_lane + 8);
    s2 = ld_global_cs_f4(s_row4 + sub_lane + 16);
    s3 = ld_global_cs_f4(s_row4 + sub_lane + 24);
  }

  __shared__ float4 s_q[kChunkT][32];
  __shared__ float4 s_k[kChunkT][32];
  __shared__ float s_v[kChunkT][kVRowsPerBlock];
  __shared__ float s_alpha[kChunkT];
  __shared__ float s_beta[kChunkT];

  for (int32_t t_base = 0; t_base < steps; t_base += kChunkT) {
    const int32_t chunk = min(kChunkT, steps - t_base);

    const int32_t total_f4 = chunk * 32;
    for (int32_t idx = tid; idx < total_f4; idx += 64) {
      const int32_t ct = idx >> 5;
      const int32_t c4 = idx & 31;
      const int32_t t = t_base + ct;
      const size_t qk_base = (static_cast<size_t>(t) * H_k + h_k) * 32;
      if constexpr (WriteOutput)
        s_q[ct][c4] =
            __ldg(reinterpret_cast<const float4 *>(q_f32) + qk_base + c4);
      s_k[ct][c4] =
          __ldg(reinterpret_cast<const float4 *>(k_f32) + qk_base + c4);
    }
    if (tid < chunk * kVRowsPerBlock) {
      const int32_t ct = tid >> 3;
      const int32_t vr_local = tid & 7;
      s_v[ct][vr_local] =
          __ldg(v_f32 + (static_cast<size_t>(t_base + ct) * H_v + h_v) * kD +
                v_blk * kVRowsPerBlock + vr_local);
    }
    if (tid < chunk) {
      const size_t ab_idx = static_cast<size_t>(t_base + tid) * H_v + h_v;
      s_alpha[tid] = __ldg(alpha_f32 + ab_idx);
      s_beta[tid] = __ldg(beta_f32 + ab_idx);
    }
    __syncthreads();

    for (int32_t ct = 0; ct < chunk; ++ct) {
      const float alpha = s_alpha[ct];
      const float beta = s_beta[ct];

      const float4 k0 = s_k[ct][sub_lane + 0];
      const float4 k1 = s_k[ct][sub_lane + 8];
      const float4 k2 = s_k[ct][sub_lane + 16];
      const float4 k3 = s_k[ct][sub_lane + 24];

      float dot_k = s0.x * k0.x + s0.y * k0.y + s0.z * k0.z + s0.w * k0.w;
      dot_k = fmaf(s1.x, k1.x,
                   fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, fmaf(s1.w, k1.w, dot_k))));
      dot_k = fmaf(s2.x, k2.x,
                   fmaf(s2.y, k2.y, fmaf(s2.z, k2.z, fmaf(s2.w, k2.w, dot_k))));
      dot_k = fmaf(s3.x, k3.x,
                   fmaf(s3.y, k3.y, fmaf(s3.z, k3.z, fmaf(s3.w, k3.w, dot_k))));
      dot_k += __shfl_xor_sync(0xFFFFFFFFu, dot_k, 4, 8);
      dot_k += __shfl_xor_sync(0xFFFFFFFFu, dot_k, 2, 8);
      dot_k += __shfl_xor_sync(0xFFFFFFFFu, dot_k, 1, 8);

      const float delta = beta * (s_v[ct][sub_id] - alpha * dot_k);

      s0.x = fmaf(alpha, s0.x, delta * k0.x);
      s0.y = fmaf(alpha, s0.y, delta * k0.y);
      s0.z = fmaf(alpha, s0.z, delta * k0.z);
      s0.w = fmaf(alpha, s0.w, delta * k0.w);

      s1.x = fmaf(alpha, s1.x, delta * k1.x);
      s1.y = fmaf(alpha, s1.y, delta * k1.y);
      s1.z = fmaf(alpha, s1.z, delta * k1.z);
      s1.w = fmaf(alpha, s1.w, delta * k1.w);

      s2.x = fmaf(alpha, s2.x, delta * k2.x);
      s2.y = fmaf(alpha, s2.y, delta * k2.y);
      s2.z = fmaf(alpha, s2.z, delta * k2.z);
      s2.w = fmaf(alpha, s2.w, delta * k2.w);

      s3.x = fmaf(alpha, s3.x, delta * k3.x);
      s3.y = fmaf(alpha, s3.y, delta * k3.y);
      s3.z = fmaf(alpha, s3.z, delta * k3.z);
      s3.w = fmaf(alpha, s3.w, delta * k3.w);

      if constexpr (WriteOutput) {
        const float4 q0 = s_q[ct][sub_lane + 0];
        const float4 q1 = s_q[ct][sub_lane + 8];
        const float4 q2 = s_q[ct][sub_lane + 16];
        const float4 q3 = s_q[ct][sub_lane + 24];

        float dot_q = s0.x * q0.x + s0.y * q0.y + s0.z * q0.z + s0.w * q0.w;
        dot_q =
            fmaf(s1.x, q1.x,
                 fmaf(s1.y, q1.y, fmaf(s1.z, q1.z, fmaf(s1.w, q1.w, dot_q))));
        dot_q =
            fmaf(s2.x, q2.x,
                 fmaf(s2.y, q2.y, fmaf(s2.z, q2.z, fmaf(s2.w, q2.w, dot_q))));
        dot_q =
            fmaf(s3.x, q3.x,
                 fmaf(s3.y, q3.y, fmaf(s3.z, q3.z, fmaf(s3.w, q3.w, dot_q))));
        dot_q += __shfl_xor_sync(0xFFFFFFFFu, dot_q, 4, 8);
        dot_q += __shfl_xor_sync(0xFFFFFFFFu, dot_q, 2, 8);
        dot_q += __shfl_xor_sync(0xFFFFFFFFu, dot_q, 1, 8);

        if (sub_lane == 0) {
          o_f32[(static_cast<size_t>(t_base + ct) * H_v + h_v) * kD + v_row] =
              dot_q;
        }
      }
    }

    if (t_base + kChunkT < steps) {
      __syncthreads();
    }
  }

  if constexpr (WriteState) {
    s_row4[sub_lane + 0] = s0;
    s_row4[sub_lane + 8] = s1;
    s_row4[sub_lane + 16] = s2;
    s_row4[sub_lane + 24] = s3;
  }
}

// ============================================================================
// Stage 2B: Chunk-32 Parallel WY-Representation GDN Prefill (BF16 Tensor Core)
//   Uses ldmatrix.x4/x2 + cp.async.cg + mma.m16n8k16.f32.bf16 with XOR-swizzled
//   SMEM and register-resident FP32 state S[32, 128] (0 SMEM bank conflicts!).
// ============================================================================
__device__ __forceinline__ uint32_t gdn_smem_u32(const void *ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void gdn_cp_async_cg_16(uint32_t smem_addr,
                                                   const void *gmem_ptr) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void
gdn_cp_async_cg_16_z(uint32_t smem_addr, const void *gmem_ptr, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void gdn_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N> __device__ __forceinline__ void gdn_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N));
}

__device__ __forceinline__ void gdn_ldmatrix_x4(uint32_t r[4],
                                                uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(smem_addr));
}

__device__ __forceinline__ void gdn_ldmatrix_x2(uint32_t r[2],
                                                uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(smem_addr));
}

// Kernel 1 (100% parallel across all chunks & heads):
//   Computes intra-chunk G (cumsum log alpha), M = strict_tril(beta *
//   exp(G_i-G_j) K K^T), L = tril(exp(G_i-G_j) Q K^T), 4-warp divide-and-
//   conquer FP32 A_inv = (I + M)^(-1), W = A_inv @ (beta * exp(G) * K),
//   and U = A_inv @ (beta * V) in single-pass 128-col ldmatrix.x4 GEMMs!
__global__ void __launch_bounds__(128, 3) gdn_chunk32_wy_prep_kernel(
    const float *__restrict__ q_f32, const float *__restrict__ k_f32,
    const float *__restrict__ v_f32, const float *__restrict__ alpha_f32,
    const float *__restrict__ beta_f32, __nv_bfloat16 *__restrict__ chunk_w,
    __nv_bfloat16 *__restrict__ chunk_u, __nv_bfloat16 *__restrict__ chunk_l,
    float *__restrict__ chunk_g, int32_t T, int32_t H_k, int32_t H_v) {
  constexpr int32_t kC = 32;
  constexpr int32_t kD = 128;

  const int32_t h_v = static_cast<int32_t>(blockIdx.x);
  const int32_t c_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t h_k = h_v / (H_v / H_k);
  const int32_t t_start = c_idx * kC;
  const int32_t c_len = min(kC, T - t_start);

  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..127
  const int32_t warp_id = tid >> 5;                      // 0..3
  const int32_t lane = tid & 31;
  const int32_t group_id = lane >> 2;
  const int32_t tid_g = lane & 3;

  // Compact XOR-swizzled SMEM (28.4 KB -> 3 blocks/SM!):
  //   s_K / s_Q : [32][128] bf16, swizzle c16 ^ (r & 7)
  //   s_Ainv    : [32][32]  bf16, swizzle c16 ^ ((r >> 1) & 3)
  //   s_BT      : aliases s_Q as [128][32] bf16, swizzle c16 ^
  //   (((d>>1)^(d>>3))&3)
  __shared__ alignas(16) __nv_bfloat16 s_K[kC][kD];    // 8.19 KB
  __shared__ alignas(16) __nv_bfloat16 s_Q[kC][kD];    // 8.19 KB (reused s_BT)
  __shared__ float s_G[kC];                            // 0.13 KB
  __shared__ float s_beta[kC];                         // 0.13 KB
  __shared__ float s_M[kC][kC + 1];                    // 4.22 KB
  __shared__ float s_Ainv_f32[kC][kC + 1];             // 4.22 KB
  __shared__ float s_tmp[16][17];                      // 1.09 KB
  __shared__ alignas(16) __nv_bfloat16 s_Ainv[kC][kC]; // 2.05 KB

  // 1. Load alpha/beta -> inclusive prefix sum G[0..31].
  if (tid < kC) {
    const int32_t t = t_start + tid;
    const float al = (tid < c_len)
                         ? __ldg(alpha_f32 + static_cast<size_t>(t) * H_v + h_v)
                         : 1.0f;
    const float be = (tid < c_len)
                         ? __ldg(beta_f32 + static_cast<size_t>(t) * H_v + h_v)
                         : 0.0f;
    float g = logf(fmaxf(al, 1e-20f));
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const float up = __shfl_up_sync(0xFFFFFFFFu, g, offset);
      if (tid >= offset)
        g += up;
    }
    s_G[tid] = g;
    s_beta[tid] = be;
    if (tid < c_len) {
      chunk_g[static_cast<size_t>(t) * H_v + h_v] = g;
    }
  }

  // Load K and Q into XOR-swizzled SMEM as BF16 (0-padded past c_len).
  for (int32_t idx = tid; idx < kC * (kD / 4); idx += 128) {
    const int32_t r = idx >> 5;
    const int32_t d4 = idx & 31;
    const int32_t c16 = d4 >> 1;
    const int32_t half4 = d4 & 1;
    const int32_t sw_col = ((c16 ^ (r & 7)) << 3) + (half4 << 2);
    if (r < c_len) {
      const size_t base =
          (static_cast<size_t>(t_start + r) * H_k + h_k) * kD + (d4 << 2);
      const float4 kv = __ldg(reinterpret_cast<const float4 *>(k_f32 + base));
      const float4 qv = __ldg(reinterpret_cast<const float4 *>(q_f32 + base));
      uint2 kp, qp;
      *reinterpret_cast<__nv_bfloat162 *>(&kp.x) =
          __floats2bfloat162_rn(kv.x, kv.y);
      *reinterpret_cast<__nv_bfloat162 *>(&kp.y) =
          __floats2bfloat162_rn(kv.z, kv.w);
      *reinterpret_cast<__nv_bfloat162 *>(&qp.x) =
          __floats2bfloat162_rn(qv.x, qv.y);
      *reinterpret_cast<__nv_bfloat162 *>(&qp.y) =
          __floats2bfloat162_rn(qv.z, qv.w);
      *reinterpret_cast<uint2 *>(&s_K[r][sw_col]) = kp;
      *reinterpret_cast<uint2 *>(&s_Q[r][sw_col]) = qp;
    } else {
      *reinterpret_cast<uint2 *>(&s_K[r][sw_col]) = make_uint2(0u, 0u);
      *reinterpret_cast<uint2 *>(&s_Q[r][sw_col]) = make_uint2(0u, 0u);
    }
  }
  __syncthreads();

  // 2. Compute M = strict_tril(beta_i * exp(G_i - G_j) * K K^T) and
  //    L = tril(exp(G_i - G_j) * Q K^T) via ldmatrix.x4 (1 16x16 pair/warp!).
  const uint32_t sK_u32 = gdn_smem_u32(s_K);
  const uint32_t sQ_u32 = gdn_smem_u32(s_Q);
  const size_t l_chunk_base =
      (static_cast<size_t>(c_idx) * H_v + h_v) * (kC * kC);
  __nv_bfloat16 *L_out = chunk_l + l_chunk_base;

  {
    const int32_t tm = (warp_id >> 1) * 16; // 0 or 16
    const int32_t tn = (warp_id & 1) * 16;  // 0 or 16 (two 8-col N-tiles!)
    const int32_t a_r = tm + (lane & 15);
    const int32_t a_c = lane >> 4;
    const int32_t b_r = tn + (((lane >> 4) << 3) | (lane & 7));
    const int32_t b_c = (lane >> 3) & 1;

    float acc_m[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float acc_l[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

#pragma unroll
    for (int k_step = 0; k_step < 8; ++k_step) {
      const int32_t c_base = k_step << 1;
      uint32_t ak[4], aq[4], bk[4];
      const uint32_t a_off = static_cast<uint32_t>(
          (a_r * kD + (((c_base | a_c) ^ (a_r & 7)) << 3)) * 2);
      const uint32_t b_off = static_cast<uint32_t>(
          (b_r * kD + (((c_base | b_c) ^ (b_r & 7)) << 3)) * 2);
      gdn_ldmatrix_x4(ak, sK_u32 + a_off);
      gdn_ldmatrix_x4(aq, sQ_u32 + a_off);
      gdn_ldmatrix_x4(bk, sK_u32 + b_off);
      uint32_t b0[2] = {bk[0], bk[1]};
      uint32_t b1[2] = {bk[2], bk[3]};
      mma_m16n8k16_f32_bf16(acc_m[0], ak, b0, acc_m[0]);
      mma_m16n8k16_f32_bf16(acc_m[1], ak, b1, acc_m[1]);
      mma_m16n8k16_f32_bf16(acc_l[0], aq, b0, acc_l[0]);
      mma_m16n8k16_f32_bf16(acc_l[1], aq, b1, acc_l[1]);
    }

    const int32_t r0 = tm + group_id;
    const int32_t r1 = r0 + 8;
    auto store_ml = [&](int32_t r, int32_t c, float km, float kl) {
      if (r > c && r < c_len) {
        const float decay = __expf(s_G[r] - s_G[c]);
        s_M[r][c] = s_beta[r] * decay * km;
        L_out[r * kC + c] = __float2bfloat16(decay * kl);
      } else if (r == c && r < c_len) {
        s_M[r][c] = 0.0f;
        L_out[r * kC + c] = __float2bfloat16(kl);
      } else {
        s_M[r][c] = 0.0f;
        L_out[r * kC + c] = __float2bfloat16(0.0f);
      }
    };
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int32_t c0 = tn + ni * 8 + (tid_g << 1);
      const int32_t c1 = c0 + 1;
      store_ml(r0, c0, acc_m[ni][0], acc_l[ni][0]);
      store_ml(r0, c1, acc_m[ni][1], acc_l[ni][1]);
      store_ml(r1, c0, acc_m[ni][2], acc_l[ni][2]);
      store_ml(r1, c1, acc_m[ni][3], acc_l[ni][3]);
    }
  }
  __syncthreads();

  // 3. 4-Warp Parallel FP32 Divide-and-Conquer Inversion of A = I + M (32x32):
  //    3a: 4 warps invert the four 8x8 diagonal blocks in registers (7 steps).
  {
    const int32_t base = warp_id * 8;
    for (int32_t idx = lane; idx < 8 * kC; idx += 32) {
      s_Ainv_f32[base + (idx >> 5)][idx & 31] = 0.0f;
    }
    __syncwarp();
    if (lane < 8) {
      float col[8];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        col[i] = (i == lane) ? 1.0f : 0.0f;
#pragma unroll
      for (int i = 1; i < 8; ++i) {
        if (lane < i) {
          float sum = 0.0f;
#pragma unroll
          for (int m = 0; m < i; ++m) {
            sum = fmaf(s_M[base + i][base + m], col[m], sum);
          }
          col[i] = -sum;
        }
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        s_Ainv_f32[base + i][base + lane] = col[i];
      }
    }
  }
  __syncthreads();

  //    3b: Merge into two 16x16 inverses (2 warps per 8x8 off-diagonal block):
  //        X_10 = -D_1^-1 M_10 D_0^-1  and  X_32 = -D_3^-1 M_32 D_2^-1.
  {
    const int32_t half = tid >> 6; // 0 or 1
    const int32_t h_base = half * 16;
    const int32_t local = tid & 63;
    const int32_t r = local >> 3;
    const int32_t c = local & 7;

    float t_val = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      t_val = fmaf(s_Ainv_f32[h_base + 8 + r][h_base + 8 + k],
                   s_M[h_base + 8 + k][h_base + c], t_val);
    }
    s_tmp[half * 8 + r][c] = -t_val;
    __syncthreads();

    float x_val = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      x_val = fmaf(s_tmp[half * 8 + r][k], s_Ainv_f32[h_base + k][h_base + c],
                   x_val);
    }
    s_Ainv_f32[h_base + 8 + r][h_base + c] = x_val;
  }
  __syncthreads();

  //    3c: Merge into full 32x32 inverse (all 4 warps on 16x16 lower-left):
  //        X_20 = -A_11^-1 M_20 A_00^-1.
  {
    const int32_t r = tid >> 3;        // 0..15
    const int32_t c0 = (tid & 7) << 1; // 0, 2, ..., 14
    const int32_t c1 = c0 + 1;

    float t0 = 0.0f, t1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float a11 = s_Ainv_f32[16 + r][16 + k];
      t0 = fmaf(a11, s_M[16 + k][c0], t0);
      t1 = fmaf(a11, s_M[16 + k][c1], t1);
    }
    s_tmp[r][c0] = -t0;
    s_tmp[r][c1] = -t1;
    __syncthreads();

    float x0 = 0.0f, x1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float tk = s_tmp[r][k];
      x0 = fmaf(tk, s_Ainv_f32[k][c0], x0);
      x1 = fmaf(tk, s_Ainv_f32[k][c1], x1);
    }
    s_Ainv_f32[16 + r][c0] = x0;
    s_Ainv_f32[16 + r][c1] = x1;
  }
  __syncthreads();

  // Cast s_Ainv_f32[32][32] -> XOR-swizzled s_Ainv[32][32] for ldmatrix.x4!
  for (int32_t idx = tid; idx < kC * (kC / 2); idx += 128) {
    const int32_t r = idx >> 4;
    const int32_t col2 = (idx & 15) << 1;
    const int32_t sw_c16 = (col2 >> 3) ^ ((r >> 1) & 3);
    *reinterpret_cast<__nv_bfloat162 *>(
        &s_Ainv[r][(sw_c16 << 3) + (col2 & 7)]) =
        __floats2bfloat162_rn(s_Ainv_f32[r][col2], s_Ainv_f32[r][col2 + 1]);
  }

  // 4. Single-pass 128-col W & U GEMMs reusing s_Q as s_BT[128][32] (8.19 KB)!
  __nv_bfloat16 *s_BT = &s_Q[0][0];
  const uint32_t sAinv_u32 = gdn_smem_u32(s_Ainv);
  const uint32_t sBT_u32 = gdn_smem_u32(s_BT);

  // 4A. Transpose & scale K_scaled -> s_BT[128][32] (uint2 STS.64, 1 pass!).
  for (int32_t rg = warp_id; rg < 8; rg += 4) {
    const int32_t r0 = rg << 2;
    const int32_t d4 = lane;
    const int32_t k_c16 = d4 >> 1;
    const int32_t k_half = d4 & 1;
    const int32_t bt_c16 = rg >> 1;
    const int32_t bt_half = rg & 1;

    float4 km[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int32_t r = r0 + m;
      const float sc = s_beta[r] * __expf(s_G[r]);
      const int32_t sw_col = ((k_c16 ^ (r & 7)) << 3) + (k_half << 2);
      const uint2 kv = *reinterpret_cast<const uint2 *>(&s_K[r][sw_col]);
      const float2 f0 =
          __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&kv.x));
      const float2 f1 =
          __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&kv.y));
      km[m] = make_float4(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc);
    }
    const bool flip = ((d4 >> 2) & 1) != 0;
    auto store_bt_row = [&](int32_t k_idx, float a0, float a1, float a2,
                            float a3) {
      const int32_t d_row = (d4 << 2) + k_idx;
      const int32_t sw_c = bt_c16 ^ (((d_row >> 1) ^ (d_row >> 3)) & 3);
      uint2 out_u2;
      *reinterpret_cast<__nv_bfloat162 *>(&out_u2.x) =
          __floats2bfloat162_rn(a0, a1);
      *reinterpret_cast<__nv_bfloat162 *>(&out_u2.y) =
          __floats2bfloat162_rn(a2, a3);
      *reinterpret_cast<uint2 *>(s_BT + d_row * kC + (sw_c << 3) +
                                 (bt_half << 2)) = out_u2;
    };
    store_bt_row(flip ? 1 : 0, flip ? km[0].y : km[0].x,
                 flip ? km[1].y : km[1].x, flip ? km[2].y : km[2].x,
                 flip ? km[3].y : km[3].x);
    store_bt_row(flip ? 0 : 1, flip ? km[0].x : km[0].y,
                 flip ? km[1].x : km[1].y, flip ? km[2].x : km[2].y,
                 flip ? km[3].x : km[3].y);
    store_bt_row(flip ? 3 : 2, flip ? km[0].w : km[0].z,
                 flip ? km[1].w : km[1].z, flip ? km[2].w : km[2].z,
                 flip ? km[3].w : km[3].z);
    store_bt_row(flip ? 2 : 3, flip ? km[0].z : km[0].w,
                 flip ? km[1].z : km[1].w, flip ? km[2].z : km[2].w,
                 flip ? km[3].z : km[3].w);
  }
  __syncthreads();

  auto gemm_ainv_bt_to_out = [&](__nv_bfloat16 *dst_out) {
    // 2 M-tiles (0, 16) x 8 N-pairs (16 cols each) = 16 pairs -> 4 pairs/warp!
    const int32_t a_lane_r = lane & 15;
    const int32_t a_lane_c = lane >> 4;
    const int32_t b_lane_r = ((lane >> 4) << 3) | (lane & 7);
    const int32_t b_lane_c = (lane >> 3) & 1;

    for (int pair_id = warp_id; pair_id < 16; pair_id += 4) {
      const int32_t tm = (pair_id >> 3) * 16;
      const int32_t tn = (pair_id & 7) * 16;
      const int32_t ar = tm + a_lane_r;
      const int32_t br = tn + b_lane_r;

      float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
      for (int k_step = 0; k_step < 2; ++k_step) {
        const int32_t c_base = k_step << 1;
        uint32_t a_reg[4], b_reg[4];
        const int32_t a_sw = (c_base | a_lane_c) ^ ((ar >> 1) & 3);
        const int32_t b_sw =
            (c_base | b_lane_c) ^ (((br >> 1) ^ (br >> 3)) & 3);
        gdn_ldmatrix_x4(a_reg, sAinv_u32 + static_cast<uint32_t>(
                                               (ar * kC + (a_sw << 3)) * 2));
        gdn_ldmatrix_x4(b_reg, sBT_u32 + static_cast<uint32_t>(
                                             (br * kC + (b_sw << 3)) * 2));
        uint32_t b0[2] = {b_reg[0], b_reg[1]};
        uint32_t b1[2] = {b_reg[2], b_reg[3]};
        mma_m16n8k16_f32_bf16(acc0, a_reg, b0, acc0);
        mma_m16n8k16_f32_bf16(acc1, a_reg, b1, acc1);
      }

      const int32_t r0 = tm + group_id;
      const int32_t r1 = r0 + 8;
      const int32_t c0 = tn + (tid_g << 1);
      const int32_t c1 = tn + 8 + (tid_g << 1);
      if (r0 < c_len) {
        __nv_bfloat16 *row_ptr =
            dst_out + (static_cast<size_t>(t_start + r0) * H_v + h_v) * kD;
        *reinterpret_cast<__nv_bfloat162 *>(row_ptr + c0) =
            __floats2bfloat162_rn(acc0[0], acc0[1]);
        *reinterpret_cast<__nv_bfloat162 *>(row_ptr + c1) =
            __floats2bfloat162_rn(acc1[0], acc1[1]);
      }
      if (r1 < c_len) {
        __nv_bfloat16 *row_ptr =
            dst_out + (static_cast<size_t>(t_start + r1) * H_v + h_v) * kD;
        *reinterpret_cast<__nv_bfloat162 *>(row_ptr + c0) =
            __floats2bfloat162_rn(acc0[2], acc0[3]);
        *reinterpret_cast<__nv_bfloat162 *>(row_ptr + c1) =
            __floats2bfloat162_rn(acc1[2], acc1[3]);
      }
    }
  };

  gemm_ainv_bt_to_out(chunk_w);
  __syncthreads();

  // 4B. Coalesced float4 load of V_f32 -> transpose into s_BT[128][32] (1
  // pass).
  for (int32_t rg = warp_id; rg < 8; rg += 4) {
    const int32_t r0 = rg << 2;
    const int32_t d4 = lane;
    const int32_t bt_c16 = rg >> 1;
    const int32_t bt_half = rg & 1;

    float4 vm[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int32_t r = r0 + m;
      if (r < c_len) {
        const float be = s_beta[r];
        const float4 vv = __ldg(reinterpret_cast<const float4 *>(
            v_f32 + (static_cast<size_t>(t_start + r) * H_v + h_v) * kD +
            (d4 << 2)));
        vm[m] = make_float4(vv.x * be, vv.y * be, vv.z * be, vv.w * be);
      } else {
        vm[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
    const bool flip = ((d4 >> 2) & 1) != 0;
    auto store_bt_row = [&](int32_t k_idx, float a0, float a1, float a2,
                            float a3) {
      const int32_t d_row = (d4 << 2) + k_idx;
      const int32_t sw_c = bt_c16 ^ (((d_row >> 1) ^ (d_row >> 3)) & 3);
      uint2 out_u2;
      *reinterpret_cast<__nv_bfloat162 *>(&out_u2.x) =
          __floats2bfloat162_rn(a0, a1);
      *reinterpret_cast<__nv_bfloat162 *>(&out_u2.y) =
          __floats2bfloat162_rn(a2, a3);
      *reinterpret_cast<uint2 *>(s_BT + d_row * kC + (sw_c << 3) +
                                 (bt_half << 2)) = out_u2;
    };
    store_bt_row(flip ? 1 : 0, flip ? vm[0].y : vm[0].x,
                 flip ? vm[1].y : vm[1].x, flip ? vm[2].y : vm[2].x,
                 flip ? vm[3].y : vm[3].x);
    store_bt_row(flip ? 0 : 1, flip ? vm[0].x : vm[0].y,
                 flip ? vm[1].x : vm[1].y, flip ? vm[2].x : vm[2].y,
                 flip ? vm[3].x : vm[3].y);
    store_bt_row(flip ? 3 : 2, flip ? vm[0].w : vm[0].z,
                 flip ? vm[1].w : vm[1].z, flip ? vm[2].w : vm[2].z,
                 flip ? vm[3].w : vm[3].z);
    store_bt_row(flip ? 2 : 3, flip ? vm[0].z : vm[0].w,
                 flip ? vm[1].z : vm[1].w, flip ? vm[2].z : vm[2].w,
                 flip ? vm[3].z : vm[3].w);
  }
  __syncthreads();

  gemm_ainv_bt_to_out(chunk_u);
}

// Kernel 2 (Inter-chunk FP32 state recurrence + Tensor Core GEMM outputs):
//   - Grid: H_v * 4 = 64 blocks (1 clean wave on 68 SMs, 2x less W/Q/K/L
//   traffic!)
//   - Block: 256 threads (8 warps), each owns 32 V-rows of S[32, 128].
//   - FP32 state S[32, 128] lives 100% in registers (16 floats/thread = 0
//   SMEM!)
//   - Double-buffered cp.async.cg for W/U/L + register-preloaded q_f32/k_f32
//     overlapped with ldmatrix.x4/x2 BF16 Tensor Core MMAs!
template <bool WriteState>
__global__ void __launch_bounds__(256, 1)
    gdn_chunk32_state_gemm_kernel(const float *__restrict__ q_f32,
                                  const float *__restrict__ k_f32,
                                  const __nv_bfloat16 *__restrict__ chunk_w,
                                  const __nv_bfloat16 *__restrict__ chunk_u,
                                  const __nv_bfloat16 *__restrict__ chunk_l,
                                  const float *__restrict__ chunk_g,
                                  float *__restrict__ state_s,
                                  float *__restrict__ o_f32, int32_t T,
                                  int32_t H_k, int32_t H_v) {
  constexpr int32_t kC = 32;
  constexpr int32_t kD = 128;
  constexpr int32_t kVB = 32; // 32 V-rows/block -> 64 blocks (1 full wave!)

  const int32_t h_v = static_cast<int32_t>(blockIdx.x) >> 2;
  const int32_t v_blk = static_cast<int32_t>(blockIdx.x) & 3; // 0..3
  const int32_t v_off = v_blk * kVB;
  const int32_t h_k = h_v / (H_v / H_k);

  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255
  const int32_t warp_id = tid >> 5;                      // 0..7
  const int32_t warp_m = warp_id >> 2;                   // 0..1
  const int32_t warp_n = warp_id & 3;                    // 0..3
  const int32_t lane = tid & 31;
  const int32_t group_id = lane >> 2; // 0..7
  const int32_t tid_g = lane & 3;     // 0..3

  // Compact XOR-swizzled SMEM = 42.25 KB (<= 48 KB static SMEM, 0 spills!):
  __shared__ alignas(16) __nv_bfloat16 s_S_bf16[kVB][kD]; // 8.19 KB
  __shared__ alignas(16) __nv_bfloat16 s_W[2][kC][kD];    // 16.38 KB
  __shared__ alignas(16) __nv_bfloat16 s_Q[kC][kD];     // 8.19 KB (reused s_KT)
  __shared__ alignas(16) __nv_bfloat16 s_U[2][kC][kVB]; // 4.10 KB
  __shared__ alignas(16) __nv_bfloat16 s_L[2][kC][kC];  // 4.10 KB
  __shared__ alignas(16) __nv_bfloat16 s_Unew_T[kVB][kC]; // 2.05 KB
  __shared__ float s_G[2][kC];                            // 0.25 KB

  const uint32_t sS_u32 = gdn_smem_u32(s_S_bf16);
  const uint32_t sW0_u32 = gdn_smem_u32(s_W[0]);
  const uint32_t sW1_u32 = gdn_smem_u32(s_W[1]);
  const uint32_t sQ_u32 = gdn_smem_u32(s_Q);
  const uint32_t sU0_u32 = gdn_smem_u32(s_U[0]);
  const uint32_t sU1_u32 = gdn_smem_u32(s_U[1]);
  const uint32_t sL0_u32 = gdn_smem_u32(s_L[0]);
  const uint32_t sL1_u32 = gdn_smem_u32(s_L[1]);
  const uint32_t sUnew_u32 = gdn_smem_u32(s_Unew_T);
  __nv_bfloat16 *s_KT = &s_Q[0][0];

  const int32_t num_chunks = (T + kC - 1) / kC;

  // Helper: issue async cp.async.cg loads for chunk `c` into double-buffer
  // `st`.
  auto issue_chunk_wul = [&](int32_t c, int32_t st) {
    const int32_t t0 = c * kC;
    const int32_t cl = min(kC, T - t0);
    const uint32_t w_base = (st == 0) ? sW0_u32 : sW1_u32;
    const uint32_t u_base = (st == 0) ? sU0_u32 : sU1_u32;
    const uint32_t l_base = (st == 0) ? sL0_u32 : sL1_u32;

    // 1. W[32, 128] = 512 x 16B -> 2 loads/thread (swizzle c16 ^ (r & 7)).
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int32_t idx = step * 256 + tid;
      const int32_t r = idx >> 4;
      const int32_t c16 = idx & 15;
      const int32_t sw_c = c16 ^ (r & 7);
      const uint32_t dst =
          w_base + static_cast<uint32_t>((r * kD + (sw_c << 3)) * 2);
      const __nv_bfloat16 *src =
          chunk_w +
          (static_cast<size_t>(t0 + min(r, cl - 1)) * H_v + h_v) * kD +
          (c16 << 3);
      gdn_cp_async_cg_16_z(dst, src, (r < cl) ? 16 : 0);
    }

    // 2. U[32, 32] (tid < 128) & L[32, 32] (tid >= 128) in parallel!
    if (tid < 128) {
      const int32_t r = tid >> 2;
      const int32_t c16 = tid & 3;
      const uint32_t dst =
          u_base + static_cast<uint32_t>((r * kVB + (c16 << 3)) * 2);
      const __nv_bfloat16 *src =
          chunk_u +
          (static_cast<size_t>(t0 + min(r, cl - 1)) * H_v + h_v) * kD + v_off +
          (c16 << 3);
      gdn_cp_async_cg_16_z(dst, src, (r < cl) ? 16 : 0);
    } else {
      const int32_t lidx = tid - 128;
      const int32_t r = lidx >> 2;
      const int32_t c16 = lidx & 3;
      const int32_t sw_c = c16 ^ ((r >> 1) & 3);
      const uint32_t dst =
          l_base + static_cast<uint32_t>((r * kC + (sw_c << 3)) * 2);
      const __nv_bfloat16 *src =
          chunk_l + (static_cast<size_t>(c) * H_v + h_v) * (kC * kC) + r * kC +
          (c16 << 3);
      gdn_cp_async_cg_16(dst, src);
    }
    gdn_cp_async_commit();

    if (tid < kC) {
      s_G[st][tid] =
          (tid < cl)
              ? __ldg(chunk_g + static_cast<size_t>(t0 + tid) * H_v + h_v)
              : 0.0f;
    }
  };

  // Register-preload helper for q_f32 / k_f32 (4 coalesced float4s/thread).
  const int32_t qk_r0 = warp_id << 2;
  const int32_t qk_d4 = lane;
  auto preload_qk = [&](const float *src_f32, int32_t c, float4 out_r[4]) {
    const int32_t t0 = c * kC;
    const int32_t cl = min(kC, T - t0);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int32_t r = qk_r0 + m;
      if (r < cl) {
        out_r[m] = __ldg(reinterpret_cast<const float4 *>(
            src_f32 + (static_cast<size_t>(t0 + r) * H_k + h_k) * kD +
            (qk_d4 << 2)));
      } else {
        out_r[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
  };

  // Prologue: start chunk 0 async W/U/L while loading initial S into registers!
  issue_chunk_wul(0, 0);

  // Register-resident FP32 state S[32, 128]: each thread owns 4 tiles x 4 elems
  // matching the exact mma.m16n8k16 accumulator layout!
  const int32_t s_vr0 = warp_m * 16 + group_id;
  const int32_t s_vr1 = s_vr0 + 8;
  const int32_t s_kc_base = warp_n * 32 + (tid_g << 1);
  float *g_S_head = state_s + (static_cast<size_t>(h_v) * kD + v_off) * kD;

  float s_reg[4][4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int32_t kc = s_kc_base + ni * 8;
    const float2 f0 =
        *reinterpret_cast<const float2 *>(g_S_head + s_vr0 * kD + kc);
    const float2 f1 =
        *reinterpret_cast<const float2 *>(g_S_head + s_vr1 * kD + kc);
    s_reg[ni][0] = f0.x;
    s_reg[ni][1] = f0.y;
    s_reg[ni][2] = f1.x;
    s_reg[ni][3] = f1.y;

    const int32_t c16 = kc >> 3;
    const int32_t in_c = kc & 7;
    const int32_t sw0 = ((c16 ^ (s_vr0 & 7)) << 3) + in_c;
    const int32_t sw1 = ((c16 ^ (s_vr1 & 7)) << 3) + in_c;
    *reinterpret_cast<__nv_bfloat162 *>(&s_S_bf16[s_vr0][sw0]) =
        __floats2bfloat162_rn(f0.x, f0.y);
    *reinterpret_cast<__nv_bfloat162 *>(&s_S_bf16[s_vr1][sw1]) =
        __floats2bfloat162_rn(f1.x, f1.y);
  }

  float4 q_reg[4];
  preload_qk(q_f32, 0, q_reg);
  gdn_cp_async_wait<0>();
  __syncthreads();

  // Precompute constant lane indices for ldmatrix.x4 / x2.
  const int32_t tm = warp_m * 16; // 0 or 16
  const int32_t tn = warp_n * 8;  // 0, 8, 16, 24
  const int32_t r0 = tm + group_id;
  const int32_t r1 = r0 + 8;
  const int32_t v0 = tn + (tid_g << 1);
  const int32_t v1 = v0 + 1;

  const int32_t a128_r = tm + (lane & 15);
  const int32_t a128_c = lane >> 4;
  const int32_t b128_r = tn + (lane & 7);
  const int32_t b128_c = (lane >> 3) & 1;

  const int32_t s_a_r = warp_m * 16 + (lane & 15);
  const int32_t s_a_c = lane >> 4;
  const int32_t s_b_r_base = warp_n * 32 + (((lane >> 4) << 3) | (lane & 7));
  const int32_t s_b_c = (lane >> 3) & 1;

  for (int32_t c_idx = 0; c_idx < num_chunks; ++c_idx) {
    const int32_t cur = c_idx & 1;
    const int32_t nxt = cur ^ 1;
    const int32_t t_start = c_idx * kC;
    const int32_t c_len = min(kC, T - t_start);
    const uint32_t curW_u32 = (cur == 0) ? sW0_u32 : sW1_u32;
    const uint32_t curL_u32 = (cur == 0) ? sL0_u32 : sL1_u32;

    // 1. Scale preloaded q_reg[0..3] -> XOR-swizzled s_Q[32][128] (0
    // conflicts).
    {
      const int32_t q_c16 = qk_d4 >> 1;
      const int32_t q_half = qk_d4 & 1;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int32_t r = qk_r0 + m;
        const int32_t sw_col = ((q_c16 ^ (r & 7)) << 3) + (q_half << 2);
        if (r < c_len) {
          const float eg = __expf(s_G[cur][r]);
          uint2 qp;
          *reinterpret_cast<__nv_bfloat162 *>(&qp.x) =
              __floats2bfloat162_rn(q_reg[m].x * eg, q_reg[m].y * eg);
          *reinterpret_cast<__nv_bfloat162 *>(&qp.y) =
              __floats2bfloat162_rn(q_reg[m].z * eg, q_reg[m].w * eg);
          *reinterpret_cast<uint2 *>(&s_Q[r][sw_col]) = qp;
        } else {
          *reinterpret_cast<uint2 *>(&s_Q[r][sw_col]) = make_uint2(0u, 0u);
        }
      }
    }
    __syncthreads();

    // 2. Overlap next chunk's W/U/L cp.async.cg + current chunk's k_f32 preload
    //    behind all 16 BF16 Tensor Core MMAs of (W @ S^T) and (Q @ S^T)!
    if (c_idx + 1 < num_chunks) {
      issue_chunk_wul(c_idx + 1, nxt);
    }
    float4 k_reg[4];
    preload_qk(k_f32, c_idx, k_reg);

    float acc_ws[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k_step = 0; k_step < 8; ++k_step) {
      const int32_t c_base = k_step << 1;
      uint32_t aw[4], aq[4], bs[2];
      const uint32_t a_off = static_cast<uint32_t>(
          (a128_r * kD + (((c_base | a128_c) ^ (a128_r & 7)) << 3)) * 2);
      const uint32_t b_off = static_cast<uint32_t>(
          (b128_r * kD + (((c_base | b128_c) ^ (b128_r & 7)) << 3)) * 2);
      gdn_ldmatrix_x4(aw, curW_u32 + a_off);
      gdn_ldmatrix_x4(aq, sQ_u32 + a_off);
      gdn_ldmatrix_x2(bs, sS_u32 + b_off);
      mma_m16n8k16_f32_bf16(acc_ws, aw, bs, acc_ws);
      mma_m16n8k16_f32_bf16(acc_o, aq, bs, acc_o);
    }

    auto write_unew = [&](int32_t r, int32_t vl, float ws_val) {
      const int32_t sw_c = (r >> 3) ^ ((vl >> 1) & 3);
      const __nv_bfloat16 val =
          (r < c_len)
              ? __float2bfloat16(__bfloat162float(s_U[cur][r][vl]) - ws_val)
              : __float2bfloat16(0.0f);
      s_Unew_T[vl][(sw_c << 3) + (r & 7)] = val;
    };
    write_unew(r0, v0, acc_ws[0]);
    write_unew(r0, v1, acc_ws[1]);
    write_unew(r1, v0, acc_ws[2]);
    write_unew(r1, v1, acc_ws[3]);
    __syncthreads();

    // 3. Finish O = O_inter + L @ U_new (2 ldmatrix MMAs/warp!) & write o_f32.
#pragma unroll
    for (int k_step = 0; k_step < 2; ++k_step) {
      const int32_t c_base = k_step << 1;
      uint32_t al[4], bu[2];
      const int32_t a_sw = (c_base | a128_c) ^ ((a128_r >> 1) & 3);
      const int32_t b_sw = (c_base | b128_c) ^ ((b128_r >> 1) & 3);
      gdn_ldmatrix_x4(al, curL_u32 + static_cast<uint32_t>(
                                         (a128_r * kC + (a_sw << 3)) * 2));
      gdn_ldmatrix_x2(bu, sUnew_u32 + static_cast<uint32_t>(
                                          (b128_r * kC + (b_sw << 3)) * 2));
      mma_m16n8k16_f32_bf16(acc_o, al, bu, acc_o);
    }
    if (r0 < c_len) {
      *reinterpret_cast<float2 *>(
          o_f32 + (static_cast<size_t>(t_start + r0) * H_v + h_v) * kD + v_off +
          v0) = make_float2(acc_o[0], acc_o[1]);
    }
    if (r1 < c_len) {
      *reinterpret_cast<float2 *>(
          o_f32 + (static_cast<size_t>(t_start + r1) * H_v + h_v) * kD + v_off +
          v0) = make_float2(acc_o[2], acc_o[3]);
    }

    // 4. Pack preloaded k_reg[0..3] into XOR-swizzled s_KT[128][32] (reusing
    //    s_Q, safe because Step 2's __syncthreads() already finished s_Q!).
    const float g_last = s_G[cur][c_len - 1];
    const float s_decay = __expf(g_last);
    {
      const int32_t bt_c16 = warp_id >> 1;
      const int32_t bt_half = warp_id & 1;
      float4 km[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int32_t r = qk_r0 + m;
        const float sc = (r < c_len) ? __expf(g_last - s_G[cur][r]) : 0.0f;
        km[m] = make_float4(k_reg[m].x * sc, k_reg[m].y * sc, k_reg[m].z * sc,
                            k_reg[m].w * sc);
      }
      const bool flip = ((qk_d4 >> 2) & 1) != 0;
      auto store_kt_row = [&](int32_t k_idx, float a0, float a1, float a2,
                              float a3) {
        const int32_t d_row = (qk_d4 << 2) + k_idx;
        const int32_t sw_c = bt_c16 ^ (((d_row >> 1) ^ (d_row >> 3)) & 3);
        uint2 out_u2;
        *reinterpret_cast<__nv_bfloat162 *>(&out_u2.x) =
            __floats2bfloat162_rn(a0, a1);
        *reinterpret_cast<__nv_bfloat162 *>(&out_u2.y) =
            __floats2bfloat162_rn(a2, a3);
        *reinterpret_cast<uint2 *>(s_KT + d_row * kC + (sw_c << 3) +
                                   (bt_half << 2)) = out_u2;
      };
      store_kt_row(flip ? 1 : 0, flip ? km[0].y : km[0].x,
                   flip ? km[1].y : km[1].x, flip ? km[2].y : km[2].x,
                   flip ? km[3].y : km[3].x);
      store_kt_row(flip ? 0 : 1, flip ? km[0].x : km[0].y,
                   flip ? km[1].x : km[1].y, flip ? km[2].x : km[2].y,
                   flip ? km[3].x : km[3].y);
      store_kt_row(flip ? 3 : 2, flip ? km[0].w : km[0].z,
                   flip ? km[1].w : km[1].z, flip ? km[2].w : km[2].z,
                   flip ? km[3].w : km[3].z);
      store_kt_row(flip ? 2 : 3, flip ? km[0].z : km[0].w,
                   flip ? km[1].z : km[1].w, flip ? km[2].z : km[2].w,
                   flip ? km[3].z : km[3].w);
    }
    if (c_idx + 1 < num_chunks) {
      preload_qk(q_f32, c_idx + 1, q_reg);
    }
    __syncthreads();

    // Update register-resident S[32, 128] (4 tiles/warp via 2x ldmatrix.x4 on
    // s_KT!) and fuse s_S -> s_S_bf16 write directly into the epilogue!
    float acc_s[4][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
    };
#pragma unroll
    for (int k_step = 0; k_step < 2; ++k_step) {
      const int32_t c_base = k_step << 1;
      uint32_t au[4], bk0[4], bk1[4];
      const int32_t a_sw = (c_base | s_a_c) ^ ((s_a_r >> 1) & 3);
      gdn_ldmatrix_x4(au, sUnew_u32 + static_cast<uint32_t>(
                                          (s_a_r * kC + (a_sw << 3)) * 2));

      const int32_t br0 = s_b_r_base;
      const int32_t br1 = s_b_r_base + 16;
      const int32_t b_sw0 = (c_base | s_b_c) ^ (((br0 >> 1) ^ (br0 >> 3)) & 3);
      const int32_t b_sw1 = (c_base | s_b_c) ^ (((br1 >> 1) ^ (br1 >> 3)) & 3);
      gdn_ldmatrix_x4(
          bk0, sQ_u32 + static_cast<uint32_t>((br0 * kC + (b_sw0 << 3)) * 2));
      gdn_ldmatrix_x4(
          bk1, sQ_u32 + static_cast<uint32_t>((br1 * kC + (b_sw1 << 3)) * 2));

      uint32_t b0[2] = {bk0[0], bk0[1]};
      uint32_t b1[2] = {bk0[2], bk0[3]};
      uint32_t b2[2] = {bk1[0], bk1[1]};
      uint32_t b3[2] = {bk1[2], bk1[3]};
      mma_m16n8k16_f32_bf16(acc_s[0], au, b0, acc_s[0]);
      mma_m16n8k16_f32_bf16(acc_s[1], au, b1, acc_s[1]);
      mma_m16n8k16_f32_bf16(acc_s[2], au, b2, acc_s[2]);
      mma_m16n8k16_f32_bf16(acc_s[3], au, b3, acc_s[3]);
    }

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      s_reg[ni][0] = fmaf(s_decay, s_reg[ni][0], acc_s[ni][0]);
      s_reg[ni][1] = fmaf(s_decay, s_reg[ni][1], acc_s[ni][1]);
      s_reg[ni][2] = fmaf(s_decay, s_reg[ni][2], acc_s[ni][2]);
      s_reg[ni][3] = fmaf(s_decay, s_reg[ni][3], acc_s[ni][3]);
      if (c_idx + 1 < num_chunks) {
        const int32_t kc = s_kc_base + ni * 8;
        const int32_t c16 = kc >> 3;
        const int32_t in_c = kc & 7;
        const int32_t sw0 = ((c16 ^ (s_vr0 & 7)) << 3) + in_c;
        const int32_t sw1 = ((c16 ^ (s_vr1 & 7)) << 3) + in_c;
        *reinterpret_cast<__nv_bfloat162 *>(&s_S_bf16[s_vr0][sw0]) =
            __floats2bfloat162_rn(s_reg[ni][0], s_reg[ni][1]);
        *reinterpret_cast<__nv_bfloat162 *>(&s_S_bf16[s_vr1][sw1]) =
            __floats2bfloat162_rn(s_reg[ni][2], s_reg[ni][3]);
      }
    }

    if (c_idx + 1 < num_chunks) {
      gdn_cp_async_wait<0>();
      __syncthreads();
    }
  }

  if constexpr (WriteState) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int32_t kc = s_kc_base + ni * 8;
      *reinterpret_cast<float2 *>(g_S_head + s_vr0 * kD + kc) =
          make_float2(s_reg[ni][0], s_reg[ni][1]);
      *reinterpret_cast<float2 *>(g_S_head + s_vr1 * kD + kc) =
          make_float2(s_reg[ni][2], s_reg[ni][3]);
    }
  }
}

// ============================================================================
// Stage 3: Single-Pass Register-Resident Per-Head RMSNorm(o) * SiLU(z) + INT8
//   - Grid = num_tokens, Block = H_v * 16 (256 for TP2 H_v=16, 512 for H_v=32)
//   - Each half-warp (16 lanes) owns 1 head (128 dims -> 8 elements/thread).
//   - Zero intermediate BF16 round-trip between GDN Norm and W8A8 out_proj!
// ============================================================================
template <bool WriteInt8, bool WriteBf16, bool UseSigmoid = false>
__global__ void gdn_rmsnorm_gated_quant_kernel(
    const float *__restrict__ o_f32, const __nv_bfloat16 *__restrict__ z_bf16,
    const __nv_bfloat16 *__restrict__ norm_weight, int8_t *__restrict__ out_q,
    float *__restrict__ out_scales, __nv_bfloat16 *__restrict__ out_bf16,
    int32_t H_v, int32_t z_stride, float eps) {
  constexpr int32_t kD = 128;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t h = tid >> 4;      // 0 .. H_v - 1
  const int32_t lane16 = tid & 15; // 0 .. 15 (each owns 8 contiguous elems)

  const size_t base = (static_cast<size_t>(tok) * H_v + h) * kD + (lane16 << 3);
  const size_t z_base = static_cast<size_t>(tok) * z_stride +
                        static_cast<size_t>(h) * kD + (lane16 << 3);
  const float4 o0 = *reinterpret_cast<const float4 *>(o_f32 + base);
  const float4 o1 = *reinterpret_cast<const float4 *>(o_f32 + base + 4);
  const uint4 z_v = *reinterpret_cast<const uint4 *>(z_bf16 + z_base);
  const uint4 w_v =
      *reinterpret_cast<const uint4 *>(norm_weight + (lane16 << 3));

  const auto *zb = reinterpret_cast<const __nv_bfloat16 *>(&z_v);
  const auto *wb = reinterpret_cast<const __nv_bfloat16 *>(&w_v);

  float vals[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
  float sum_sq = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    sum_sq = fmaf(vals[k], vals[k], sum_sq);
  }
#pragma unroll
  for (int offset = 8; offset > 0; offset >>= 1) {
    sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset, 16);
  }
  const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kD)) + eps);

  float local_max = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float w = __bfloat162float(wb[k]);
    const float zv = __bfloat162float(zb[k]);
    const float g = UseSigmoid ? sigmoid_f32(zv) : silu_f32(zv);
    const float y = (vals[k] * inv_rms * w) * g;
    vals[k] = y;
    if constexpr (WriteInt8) {
      local_max = fmaxf(local_max, fabsf(y));
    }
  }

  if constexpr (WriteBf16) {
    uint4 out_v;
    auto *ob = reinterpret_cast<__nv_bfloat16 *>(&out_v);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      ob[k] = __float2bfloat16(vals[k]);
    }
    *reinterpret_cast<uint4 *>(out_bf16 + base) = out_v;
  }

  if constexpr (WriteInt8) {
    // Absolute values are non-negative, so unsigned REDUX preserves order.
    __shared__ unsigned smem_max[32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    const unsigned mask = __activemask();
    const unsigned bits = warp_reduce_max_u32(__float_as_uint(local_max), mask);
    if (lane == 0)
      smem_max[warp] = bits;
    __syncthreads();
    unsigned v = lane < num_warps ? smem_max[lane] : 0;
    if (lane + 16 < num_warps)
      v = max(v, smem_max[lane + 16]);
    const float max_val = __uint_as_float(warp_reduce_max_u32(v, mask));
    const float scale = (max_val > 1e-8f) ? (max_val / 127.0f) : 1.0f;
    const float inv_scale = (max_val > 1e-8f) ? (127.0f / max_val) : 0.0f;
    if (tid == 0) {
      out_scales[tok] = scale;
    }
    int8_t q[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int qi = __float2int_rn(vals[k] * inv_scale);
      qi = max(-127, min(127, qi));
      q[k] = static_cast<int8_t>(qi);
    }
    *reinterpret_cast<uint2 *>(out_q + base) =
        *reinterpret_cast<const uint2 *>(q);
  }
}

} // namespace

Status Sm86KernelBackend::gdn_conv_l2norm_gates(
    const __nv_bfloat16 *qkv_raw, const __nv_bfloat16 *a_raw,
    const __nv_bfloat16 *b_raw, __nv_bfloat16 *conv_state,
    const __nv_bfloat16 *conv_w, const __nv_bfloat16 *conv_bias,
    const float *A_log, const __nv_bfloat16 *dt_bias, GdnWorkspace &ws,
    int32_t num_tokens, const int32_t *d_commit_steps, bool update_conv_state,
    const GdnConfig &cfg, cudaStream_t stream) const {
  if (num_tokens <= 0)
    return Status::ok();
  if (cfg.head_dim != 128 || cfg.conv_kernel_size != 4) {
    return Status::error(-1,
                         "GDN sm_86 kernel requires head_dim=128, conv_k=4");
  }
  const int32_t total_heads = 2 * cfg.num_k_heads + cfg.num_v_heads;
  const int32_t D_qkv = total_heads * cfg.head_dim;
  const int32_t qkv_stride =
      (cfg.qkv_row_stride > 0) ? cfg.qkv_row_stride : D_qkv;
  const int32_t ab_stride =
      (cfg.ab_row_stride > 0) ? cfg.ab_row_stride : cfg.num_v_heads;
  // Read-only verification has no history write hazards. Parallelize
  // independent positions instead of serializing their block reductions.
  const int32_t t_chunk =
      num_tokens >= 64 ? 4 : (update_conv_state ? num_tokens : 1);
  const int32_t num_t_chunks = (num_tokens + t_chunk - 1) / t_chunk;
  // Avoid cross-CTA race on conv_state when num_t_chunks > 1: update in-place
  // only for single-chunk Decode/Verify; use explicit commit for multi-chunk.
  const bool inplace_update = update_conv_state && (num_t_chunks == 1);
  dim3 grid(static_cast<unsigned int>(total_heads),
            static_cast<unsigned int>(num_t_chunks));
  if (!update_conv_state && t_chunk == 1 && cfg.num_k_heads == 8 &&
      cfg.num_v_heads == 16) {
    gdn_conv_l2norm_gates_kernel<true, 8, 16><<<grid, 128, 0, stream>>>(
        qkv_raw, a_raw, b_raw, conv_state, conv_w, conv_bias, A_log, dt_bias,
        ws.q_f32, ws.k_f32, ws.v_f32, ws.alpha_f32, ws.beta_f32, num_tokens,
        t_chunk, d_commit_steps, inplace_update, cfg.num_k_heads,
        cfg.num_v_heads, qkv_stride, ab_stride, cfg.l2_norm_eps, cfg.q_scale);
  } else if (!update_conv_state && t_chunk == 1 && cfg.num_k_heads == 8 &&
             cfg.num_v_heads == 24) {
    gdn_conv_l2norm_gates_kernel<true, 8, 24><<<grid, 128, 0, stream>>>(
        qkv_raw, a_raw, b_raw, conv_state, conv_w, conv_bias, A_log, dt_bias,
        ws.q_f32, ws.k_f32, ws.v_f32, ws.alpha_f32, ws.beta_f32, num_tokens,
        t_chunk, d_commit_steps, inplace_update, cfg.num_k_heads,
        cfg.num_v_heads, qkv_stride, ab_stride, cfg.l2_norm_eps, cfg.q_scale);
  } else {
    gdn_conv_l2norm_gates_kernel<<<grid, 128, 0, stream>>>(
        qkv_raw, a_raw, b_raw, conv_state, conv_w, conv_bias, A_log, dt_bias,
        ws.q_f32, ws.k_f32, ws.v_f32, ws.alpha_f32, ws.beta_f32, num_tokens,
        t_chunk, d_commit_steps, inplace_update, cfg.num_k_heads,
        cfg.num_v_heads, qkv_stride, ab_stride, cfg.l2_norm_eps, cfg.q_scale);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());

  if (update_conv_state && !inplace_update) {
    const int32_t blocks = (D_qkv + 255) / 256;
    gdn_commit_conv_state_kernel<<<blocks, 256, 0, stream>>>(
        qkv_raw, conv_state, d_commit_steps, num_tokens, D_qkv, qkv_stride);
    EDGENG_CUDA_CHECK(cudaGetLastError());
  }
  return Status::ok();
}

Status Sm86KernelBackend::gdn_commit_conv_state(const __nv_bfloat16 *qkv_raw,
                                                __nv_bfloat16 *conv_state,
                                                const int32_t *d_num_accept,
                                                const GdnConfig &cfg,
                                                cudaStream_t stream) const {
  const int32_t D_qkv = (2 * cfg.num_k_heads + cfg.num_v_heads) * cfg.head_dim;
  const int32_t qkv_stride =
      (cfg.qkv_row_stride > 0) ? cfg.qkv_row_stride : D_qkv;
  const int32_t blocks = (D_qkv + 255) / 256;
  gdn_commit_conv_state_kernel<<<blocks, 256, 0, stream>>>(
      qkv_raw, conv_state, d_num_accept, 0, D_qkv, qkv_stride);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status Sm86KernelBackend::gdn_recurrence(const GdnWorkspace &ws, float *state_s,
                                         int32_t num_tokens,
                                         const int32_t *d_num_steps,
                                         bool write_state, bool write_output,
                                         const GdnConfig &cfg,
                                         cudaStream_t stream) const {
  if (num_tokens <= 0)
    return Status::ok();
  if (cfg.head_dim != 128 || (cfg.num_v_heads % cfg.num_k_heads) != 0) {
    return Status::error(-1, "Invalid GDN recurrence config");
  }
  // Tensor Core Chunk-32 WY Prefill path when T >= 32 and scratch is provided!
  const bool use_chunk32 =
      (num_tokens >= 32) && (d_num_steps == nullptr) && write_output &&
      (ws.chunk_w_bf16 != nullptr) && (ws.chunk_u_bf16 != nullptr) &&
      (ws.chunk_l_bf16 != nullptr) && (ws.chunk_g_f32 != nullptr);
  if (use_chunk32) {
    const int32_t num_chunks = (num_tokens + 31) / 32;
    dim3 prep_grid(static_cast<unsigned int>(cfg.num_v_heads),
                   static_cast<unsigned int>(num_chunks));
    gdn_chunk32_wy_prep_kernel<<<prep_grid, 128, 0, stream>>>(
        ws.q_f32, ws.k_f32, ws.v_f32, ws.alpha_f32, ws.beta_f32,
        ws.chunk_w_bf16, ws.chunk_u_bf16, ws.chunk_l_bf16, ws.chunk_g_f32,
        num_tokens, cfg.num_k_heads, cfg.num_v_heads);
    EDGENG_CUDA_CHECK(cudaGetLastError());

    const int32_t state_blocks =
        cfg.num_v_heads * 4; // 64 blocks for TP2 H_v=16 (1 full wave!)
    if (write_state) {
      gdn_chunk32_state_gemm_kernel<true><<<state_blocks, 256, 0, stream>>>(
          ws.q_f32, ws.k_f32, ws.chunk_w_bf16, ws.chunk_u_bf16, ws.chunk_l_bf16,
          ws.chunk_g_f32, state_s, ws.o_f32, num_tokens, cfg.num_k_heads,
          cfg.num_v_heads);
    } else {
      gdn_chunk32_state_gemm_kernel<false><<<state_blocks, 256, 0, stream>>>(
          ws.q_f32, ws.k_f32, ws.chunk_w_bf16, ws.chunk_u_bf16, ws.chunk_l_bf16,
          ws.chunk_g_f32, state_s, ws.o_f32, num_tokens, cfg.num_k_heads,
          cfg.num_v_heads);
    }
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }

  // Fast 32-lane/row zero-SMEM zero-sync FP32 warp kernel for 1 <= T <= 8
  // (Decode, Verify, Commit): saturates SM warp occupancy (94% vs 23.5%),
  // 100% coalesced 512B float4 transactions, and identical FP32 reduction
  // order across K=0 (T=1) and MTP Verify (T=2..8)!
  const int32_t warp_grid = (cfg.num_v_heads * cfg.head_dim + 3) / 4;
  if (num_tokens <= 8) {
    if (write_state && write_output) {
      if (d_num_steps == nullptr && num_tokens == 1) {
        gdn_recurrence_warp_fp32_kernel<true, true, 1>
            <<<warp_grid, 128, 0, stream>>>(ws.q_f32, ws.k_f32, ws.v_f32,
                                            ws.alpha_f32, ws.beta_f32, state_s,
                                            ws.o_f32, 1, nullptr,
                                            cfg.num_k_heads, cfg.num_v_heads);
      } else {
        gdn_recurrence_warp_fp32_kernel<true, true, 0>
            <<<warp_grid, 128, 0, stream>>>(ws.q_f32, ws.k_f32, ws.v_f32,
                                            ws.alpha_f32, ws.beta_f32, state_s,
                                            ws.o_f32, num_tokens, d_num_steps,
                                            cfg.num_k_heads, cfg.num_v_heads);
      }
    } else if (!write_state && write_output) {
      if (!d_num_steps && !cfg.force_fp32_verify && cfg.num_k_heads == 8 &&
          cfg.num_v_heads == 16 && (num_tokens == 6 || num_tokens == 8)) {
        constexpr int kRows = 32;
        dim3 grid(128 / kRows, 16);
        if (num_tokens == 6)
          gdn_verify_kernel<6, kRows, 8, 16>
              <<<grid, (kRows / 8 + 1) * 32, 0, stream>>>(
                  ws.q_f32, ws.k_f32, ws.v_f32, ws.alpha_f32, ws.beta_f32,
                  state_s, ws.o_f32);
        else
          gdn_verify_kernel<8, kRows, 8, 16>
              <<<grid, (kRows / 8 + 1) * 32, 0, stream>>>(
                  ws.q_f32, ws.k_f32, ws.v_f32, ws.alpha_f32, ws.beta_f32,
                  state_s, ws.o_f32);
      } else if (d_num_steps == nullptr && num_tokens == 4) {
        gdn_recurrence_warp_fp32_kernel<false, true, 4>
            <<<warp_grid, 128, 0, stream>>>(ws.q_f32, ws.k_f32, ws.v_f32,
                                            ws.alpha_f32, ws.beta_f32, state_s,
                                            ws.o_f32, 4, nullptr,
                                            cfg.num_k_heads, cfg.num_v_heads);
      } else {
        gdn_recurrence_warp_fp32_kernel<false, true, 0>
            <<<warp_grid, 128, 0, stream>>>(ws.q_f32, ws.k_f32, ws.v_f32,
                                            ws.alpha_f32, ws.beta_f32, state_s,
                                            ws.o_f32, num_tokens, d_num_steps,
                                            cfg.num_k_heads, cfg.num_v_heads);
      }
    } else if (write_state && !write_output) {
      gdn_recurrence_warp_fp32_kernel<true, false, 0>
          <<<warp_grid, 128, 0, stream>>>(ws.q_f32, ws.k_f32, ws.v_f32,
                                          ws.alpha_f32, ws.beta_f32, state_s,
                                          nullptr, num_tokens, d_num_steps,
                                          cfg.num_k_heads, cfg.num_v_heads);
    }
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }

  const int32_t grid_blocks = cfg.num_v_heads * (cfg.head_dim / 8);
  if (write_state && write_output) {
    gdn_recurrence_kernel<true, true><<<grid_blocks, 64, 0, stream>>>(
        ws.q_f32, ws.k_f32, ws.v_f32, ws.alpha_f32, ws.beta_f32, state_s,
        ws.o_f32, num_tokens, d_num_steps, cfg.num_k_heads, cfg.num_v_heads);
  } else if (!write_state && write_output) {
    gdn_recurrence_kernel<false, true><<<grid_blocks, 64, 0, stream>>>(
        ws.q_f32, ws.k_f32, ws.v_f32, ws.alpha_f32, ws.beta_f32, state_s,
        ws.o_f32, num_tokens, d_num_steps, cfg.num_k_heads, cfg.num_v_heads);
  } else if (write_state && !write_output) {
    gdn_recurrence_kernel<true, false><<<grid_blocks, 64, 0, stream>>>(
        ws.q_f32, ws.k_f32, ws.v_f32, ws.alpha_f32, ws.beta_f32, state_s,
        nullptr, num_tokens, d_num_steps, cfg.num_k_heads, cfg.num_v_heads);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status Sm86KernelBackend::gdn_rmsnorm_gated_quant(
    const float *o_f32, const __nv_bfloat16 *z_bf16,
    const __nv_bfloat16 *norm_weight, const QuantAct *out_quant,
    __nv_bfloat16 *out_bf16, int32_t num_tokens, const GdnConfig &cfg,
    cudaStream_t stream) const {
  if (num_tokens <= 0)
    return Status::ok();
  if (cfg.head_dim != 128) {
    return Status::error(-1, "GDN RMSNormGated requires head_dim=128");
  }
  const int32_t threads = cfg.num_v_heads * 16; // 256 (TP2) or 512 (full)
  const int32_t z_stride = (cfg.z_row_stride > 0)
                               ? cfg.z_row_stride
                               : (cfg.num_v_heads * cfg.head_dim);
  int8_t *out_int8 = (out_quant != nullptr) ? out_quant->data : nullptr;
  float *out_scales = (out_quant != nullptr) ? out_quant->scales : nullptr;
  const bool w_i8 = (out_int8 != nullptr && out_scales != nullptr);
  const bool w_bf16 = (out_bf16 != nullptr);
  auto dispatch = [&]<bool UseSig>() {
    if (w_i8 && w_bf16) {
      gdn_rmsnorm_gated_quant_kernel<true, true, UseSig>
          <<<num_tokens, threads, 0, stream>>>(
              o_f32, z_bf16, norm_weight, out_int8, out_scales, out_bf16,
              cfg.num_v_heads, z_stride, cfg.rms_norm_eps);
    } else if (w_i8) {
      gdn_rmsnorm_gated_quant_kernel<true, false, UseSig>
          <<<num_tokens, threads, 0, stream>>>(
              o_f32, z_bf16, norm_weight, out_int8, out_scales, nullptr,
              cfg.num_v_heads, z_stride, cfg.rms_norm_eps);
    } else if (w_bf16) {
      gdn_rmsnorm_gated_quant_kernel<false, true, UseSig>
          <<<num_tokens, threads, 0, stream>>>(
              o_f32, z_bf16, norm_weight, nullptr, nullptr, out_bf16,
              cfg.num_v_heads, z_stride, cfg.rms_norm_eps);
    }
  };
  if (cfg.output_gate_sigmoid) {
    dispatch.template operator()<true>();
  } else {
    dispatch.template operator()<false>();
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status Sm86KernelBackend::gdn_conv_l2norm_gates_batch(
    const __nv_bfloat16 *qkv_raw_packed, const __nv_bfloat16 *a_raw_packed,
    const __nv_bfloat16 *b_raw_packed, const GdnBatchSlots &slots,
    const __nv_bfloat16 *conv_w, const __nv_bfloat16 *conv_bias,
    const float *A_log, const __nv_bfloat16 *dt_bias, int32_t tokens_per_slot,
    const int32_t *d_commit_steps_arr, bool update_conv_state,
    const GdnConfig &cfg, cudaStream_t stream) const {
  if (tokens_per_slot <= 0 || slots.batch_size <= 0)
    return Status::ok();
  if (slots.batch_size > kGdnMaxBatch || cfg.head_dim != 128 ||
      cfg.conv_kernel_size != 4) {
    return Status::error(-1, "Invalid batched GDN conv config");
  }
  const int32_t total_heads = 2 * cfg.num_k_heads + cfg.num_v_heads;
  const int32_t D_qkv = total_heads * cfg.head_dim;
  const int32_t qkv_stride =
      (cfg.qkv_row_stride > 0) ? cfg.qkv_row_stride : D_qkv;
  const int32_t ab_stride =
      (cfg.ab_row_stride > 0) ? cfg.ab_row_stride : cfg.num_v_heads;
  const int32_t t_chunk = update_conv_state ? tokens_per_slot : 1;
  const int32_t num_t_chunks = (tokens_per_slot + t_chunk - 1) / t_chunk;
  dim3 grid(static_cast<unsigned int>(total_heads),
            static_cast<unsigned int>(num_t_chunks),
            static_cast<unsigned int>(slots.batch_size));
  if (!update_conv_state && t_chunk == 1 && cfg.num_k_heads == 8 &&
      cfg.num_v_heads == 16) {
    gdn_conv_l2norm_gates_batch_kernel<true, 8, 16><<<grid, 128, 0, stream>>>(
        qkv_raw_packed, a_raw_packed, b_raw_packed, slots, conv_w, conv_bias,
        A_log, dt_bias, tokens_per_slot, t_chunk, d_commit_steps_arr, false,
        cfg.num_k_heads, cfg.num_v_heads, qkv_stride, ab_stride,
        cfg.l2_norm_eps, cfg.q_scale);
  } else if (!update_conv_state && t_chunk == 1 && cfg.num_k_heads == 8 &&
             cfg.num_v_heads == 24) {
    gdn_conv_l2norm_gates_batch_kernel<true, 8, 24><<<grid, 128, 0, stream>>>(
        qkv_raw_packed, a_raw_packed, b_raw_packed, slots, conv_w, conv_bias,
        A_log, dt_bias, tokens_per_slot, t_chunk, d_commit_steps_arr, false,
        cfg.num_k_heads, cfg.num_v_heads, qkv_stride, ab_stride,
        cfg.l2_norm_eps, cfg.q_scale);
  } else {
    gdn_conv_l2norm_gates_batch_kernel<false><<<grid, 128, 0, stream>>>(
        qkv_raw_packed, a_raw_packed, b_raw_packed, slots, conv_w, conv_bias,
        A_log, dt_bias, tokens_per_slot, t_chunk, d_commit_steps_arr,
        update_conv_state, cfg.num_k_heads, cfg.num_v_heads, qkv_stride,
        ab_stride, cfg.l2_norm_eps, cfg.q_scale);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status Sm86KernelBackend::gdn_commit_conv_state_batch(
    const GdnBatchSlots &slots, const int32_t *d_num_accept_arr,
    const GdnConfig &cfg, cudaStream_t stream) const {
  if (slots.batch_size <= 0)
    return Status::ok();
  if (slots.batch_size > kGdnMaxBatch)
    return Status::error(-1, "Invalid batch_size in commit_conv_state_batch");
  const int32_t D_qkv = (2 * cfg.num_k_heads + cfg.num_v_heads) * cfg.head_dim;
  const int32_t qkv_stride =
      (cfg.qkv_row_stride > 0) ? cfg.qkv_row_stride : D_qkv;
  dim3 grid(static_cast<unsigned int>((D_qkv + 255) / 256),
            static_cast<unsigned int>(slots.batch_size));
  gdn_commit_conv_state_batch_kernel<<<grid, 256, 0, stream>>>(
      slots, d_num_accept_arr, D_qkv, qkv_stride);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status Sm86KernelBackend::gdn_recurrence_batch(
    const GdnBatchSlots &slots, int32_t tokens_per_slot,
    const int32_t *d_num_steps_arr, bool write_state, bool write_output,
    const GdnConfig &cfg, cudaStream_t stream) const {
  if (tokens_per_slot <= 0 || slots.batch_size <= 0)
    return Status::ok();
  if (slots.batch_size > kGdnMaxBatch || cfg.head_dim != 128 ||
      (cfg.num_v_heads % cfg.num_k_heads) != 0) {
    return Status::error(-1, "Invalid batched GDN recurrence config");
  }
  if (slots.batch_size == 1) {
    GdnWorkspace ws{};
    ws.q_f32 = slots.q_f32[0];
    ws.k_f32 = slots.k_f32[0];
    ws.v_f32 = slots.v_f32[0];
    ws.alpha_f32 = slots.alpha_f32[0];
    ws.beta_f32 = slots.beta_f32[0];
    ws.o_f32 = slots.o_f32[0];
    return gdn_recurrence(ws, slots.state_s[0], tokens_per_slot,
                          d_num_steps_arr, write_state, write_output, cfg,
                          stream);
  }
  if (tokens_per_slot <= 8) {
    dim3 warp_grid(
        static_cast<unsigned int>((cfg.num_v_heads * cfg.head_dim + 3) / 4),
        static_cast<unsigned int>(slots.batch_size));
    if (write_state && write_output) {
      gdn_recurrence_warp_fp32_batch_kernel<true, true>
          <<<warp_grid, 128, 0, stream>>>(slots, tokens_per_slot,
                                          d_num_steps_arr, cfg.num_k_heads,
                                          cfg.num_v_heads);
    } else if (!write_state && write_output) {
      gdn_recurrence_warp_fp32_batch_kernel<false, true>
          <<<warp_grid, 128, 0, stream>>>(slots, tokens_per_slot,
                                          d_num_steps_arr, cfg.num_k_heads,
                                          cfg.num_v_heads);
    } else if (write_state && !write_output) {
      gdn_recurrence_warp_fp32_batch_kernel<true, false>
          <<<warp_grid, 128, 0, stream>>>(slots, tokens_per_slot,
                                          d_num_steps_arr, cfg.num_k_heads,
                                          cfg.num_v_heads);
    }
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }
  dim3 grid(static_cast<unsigned int>(cfg.num_v_heads * (cfg.head_dim / 8)),
            static_cast<unsigned int>(slots.batch_size));
  if (write_state && write_output) {
    gdn_recurrence_batch_kernel<true, true>
        <<<grid, 64, 0, stream>>>(slots, tokens_per_slot, d_num_steps_arr,
                                  cfg.num_k_heads, cfg.num_v_heads);
  } else if (!write_state && write_output) {
    gdn_recurrence_batch_kernel<false, true>
        <<<grid, 64, 0, stream>>>(slots, tokens_per_slot, d_num_steps_arr,
                                  cfg.num_k_heads, cfg.num_v_heads);
  } else if (write_state && !write_output) {
    gdn_recurrence_batch_kernel<true, false>
        <<<grid, 64, 0, stream>>>(slots, tokens_per_slot, d_num_steps_arr,
                                  cfg.num_k_heads, cfg.num_v_heads);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status Sm86KernelBackend::gdn_commit_layers_batch(
    const GdnMultiLayerCommitDesc &desc, int32_t tokens_per_slot,
    const int32_t *d_num_accept_arr, const GdnConfig &cfg,
    cudaStream_t stream) const {
  if (desc.batch_size <= 0 || desc.num_layers <= 0 || tokens_per_slot <= 0)
    return Status::ok();
  if (desc.batch_size > kGdnMaxBatch || !d_num_accept_arr ||
      cfg.head_dim != 128 || (cfg.num_v_heads % cfg.num_k_heads) != 0) {
    return Status::error(-1, "Invalid args for gdn_commit_layers_batch");
  }
  const int32_t D_qkv = (2 * cfg.num_k_heads + cfg.num_v_heads) * cfg.head_dim;
  const int32_t qkv_stride =
      (cfg.qkv_row_stride > 0) ? cfg.qkv_row_stride : D_qkv;

  dim3 conv_grid(static_cast<unsigned int>((D_qkv + 255) / 256),
                 static_cast<unsigned int>(desc.num_layers),
                 static_cast<unsigned int>(desc.batch_size));
  gdn_commit_conv_state_layers_kernel<<<conv_grid, 256, 0, stream>>>(
      desc, d_num_accept_arr, D_qkv, qkv_stride);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  dim3 state_grid(
      static_cast<unsigned int>((cfg.num_v_heads * cfg.head_dim + 3) / 4),
      static_cast<unsigned int>(desc.num_layers),
      static_cast<unsigned int>(desc.batch_size));
  gdn_recurrence_warp_fp32_commit_layers_kernel<<<state_grid, 128, 0, stream>>>(
      desc, tokens_per_slot, d_num_accept_arr, cfg.num_k_heads,
      cfg.num_v_heads);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

} // namespace edgeng::kernels
