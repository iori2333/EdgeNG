#include "edgeng/kernels/sm86/gdn.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/sm86/nvfp4_math.cuh"

namespace edgeng::kernels::sm86 {

namespace {

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
  return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float4 ld_global_cs_f4(const float4 *ptr) {
  float4 v;
  asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr));
  return v;
}

// ============================================================================
// Stage 1: Fused Conv1D (k=4) + SiLU + L2Norm(Q, K) + Alpha/Beta Gate
//   Grid: (total_heads = 2*H_k + H_v, num_t_chunks), Block: 128 threads (D=128)
//   Each thread owns 1 channel inside its head and keeps the 4-tap conv window
//   in registers across its token chunk.
// ============================================================================
template <bool kVerify = false>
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
    int32_t H_k, int32_t H_v, float l2_eps, float q_scale) {
  constexpr int32_t kD = 128;
  if constexpr (kVerify) {
    H_k = 8;
    H_v = 16;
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
  const int32_t D_qkv = (2 * H_k + H_v) * kD;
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
    return __bfloat162float(qkv_raw[static_cast<size_t>(idx) * D_qkv + c]);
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
        __bfloat162float(qkv_raw[static_cast<size_t>(t) * D_qkv + c]);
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
        const float a_v =
            __bfloat162float(a_raw[static_cast<size_t>(t) * H_v + local_h]);
        const float b_v =
            __bfloat162float(b_raw[static_cast<size_t>(t) * H_v + local_h]);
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
                             int32_t static_steps, int32_t D_qkv) {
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
    return qkv_raw[static_cast<size_t>(idx) * D_qkv + c];
  };

  cs[0] = fetch(n - 3);
  cs[1] = fetch(n - 2);
  cs[2] = fetch(n - 1);
}

// ============================================================================
__device__ __forceinline__ unsigned bf16x2_as_u32(__nv_bfloat162 v) {
  return *reinterpret_cast<unsigned *>(&v);
}
template <int kSteps, int kRows>
__global__ void
gdn_verify_kernel(const float *__restrict__ q, const float *__restrict__ k,
                  const float *__restrict__ v, const float *__restrict__ alpha,
                  const float *__restrict__ beta,
                  const float *__restrict__ state, float *__restrict__ out) {
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int group = tid % 32 / 4;
  const int lane = tid % 4;
  const int hv = blockIdx.y;
  const int first = blockIdx.x * kRows;
  const int t = min(group, kSteps - 1);
  const int off = (t * 8 + hv / 2) * 128;
  const float *src =
      warp == kRows / 8 ? k + off
                        : state + ((hv * 128 + first + warp * 8 + group) * 128);
  __shared__ float proj[16][kRows + 8];
  float a[kSteps], b[kSteps], values[kSteps];
#pragma unroll
  for (int i = 0; i < kSteps; ++i) {
    a[i] = alpha[i * 16 + hv];
    b[i] = beta[i * 16 + hv];
    values[i] = v[(i * 16 + hv) * 128 + first + tid % kRows];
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
      out[(i * 16 + hv) * 128 + first + tid] =
          y + proj[i + 8][kRows + i] * d[i];
    }
  }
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
// Stage 2B: Chunk-32 Parallel WY-Representation GDN Prefill (BF16 Tensor Core)
//   Uses mma.m16n8k16.f32.bf16 to convert O(T*D^2) serial shuffles into pure
//   Tensor Core GEMMs while keeping FP32 state S[32, 128] resident in SMEM!
// ============================================================================
__device__ __forceinline__ uint32_t load_bf16x2_u32(const __nv_bfloat16 *p) {
  return *reinterpret_cast<const uint32_t *>(p);
}

// Helper: D(16x8 f32) += A(16 x K bf16, stride sA) @ B(8 x K bf16, stride sB)^T
__device__ __forceinline__ void
mma_tile_16x8_bf16(float acc[4], const __nv_bfloat16 *A_base, int32_t stride_a,
                   const __nv_bfloat16 *B_base, int32_t stride_b, int32_t K,
                   int32_t group_id, int32_t tid_g) {
  for (int32_t k = 0; k < K; k += 16) {
    uint32_t a_reg[4], b_reg[2];
    const int32_t k0 = k + (tid_g << 1);
    a_reg[0] = load_bf16x2_u32(A_base + group_id * stride_a + k0);
    a_reg[1] = load_bf16x2_u32(A_base + (group_id + 8) * stride_a + k0);
    a_reg[2] = load_bf16x2_u32(A_base + group_id * stride_a + k0 + 8);
    a_reg[3] = load_bf16x2_u32(A_base + (group_id + 8) * stride_a + k0 + 8);

    b_reg[0] = load_bf16x2_u32(B_base + group_id * stride_b + k0);
    b_reg[1] = load_bf16x2_u32(B_base + group_id * stride_b + k0 + 8);

    mma_m16n8k16_f32_bf16(acc, a_reg, b_reg, acc);
  }
}

// Kernel 1 (100% parallel across all chunks & heads):
//   Computes intra-chunk G (cumsum log alpha), M = strict_tril(beta *
//   exp(G_i-G_j) K K^T), L = tril(exp(G_i-G_j) Q K^T), A_inv = (I + M)^(-1), W
//   = A_inv @ (beta * exp(G) * K), U = A_inv @ (beta * V).
__global__ void __launch_bounds__(128, 3) gdn_chunk32_wy_prep_kernel(
    const float *__restrict__ q_f32, const float *__restrict__ k_f32,
    const float *__restrict__ v_f32, const float *__restrict__ alpha_f32,
    const float *__restrict__ beta_f32, __nv_bfloat16 *__restrict__ chunk_w,
    __nv_bfloat16 *__restrict__ chunk_u, __nv_bfloat16 *__restrict__ chunk_l,
    float *__restrict__ chunk_g, int32_t T, int32_t H_k, int32_t H_v) {
  constexpr int32_t kC = 32;
  constexpr int32_t kD = 128;
  constexpr int32_t kDS = 136; // padded stride (multiple of 8 bf16 = 16B)
  constexpr int32_t kCS =
      34; // odd-bank stride (17 4B banks) -> minimal bank conflicts!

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

  __shared__ __nv_bfloat16 s_K[kC][kDS]; // 8.7 KB
  __shared__ __nv_bfloat16 s_Q[kC][kDS]; // 8.7 KB
  __shared__ float s_G[kC];
  __shared__ float s_beta[kC];
  __shared__ float s_M[kC][kC + 1]; // 4.2 KB
  __shared__ float
      s_Ainv_f32[kC][kC + 1]; // 4.2 KB (eliminates 1.43M local spills!)
  __shared__ __nv_bfloat16 s_Ainv[kC][kCS]; // 2.5 KB

  // 1. Load alpha/beta and compute intra-chunk inclusive prefix sum G[0..31].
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

  // Load K and Q into SMEM as BF16 (0-padded past c_len).
  for (int32_t idx = tid; idx < kC * (kD / 4); idx += 128) {
    const int32_t r = idx >> 5;
    const int32_t d4 = (idx & 31) << 2;
    if (r < c_len) {
      const size_t base =
          (static_cast<size_t>(t_start + r) * H_k + h_k) * kD + d4;
      const float4 kv = *reinterpret_cast<const float4 *>(k_f32 + base);
      const float4 qv = *reinterpret_cast<const float4 *>(q_f32 + base);
      *reinterpret_cast<__nv_bfloat162 *>(&s_K[r][d4 + 0]) =
          __floats2bfloat162_rn(kv.x, kv.y);
      *reinterpret_cast<__nv_bfloat162 *>(&s_K[r][d4 + 2]) =
          __floats2bfloat162_rn(kv.z, kv.w);
      *reinterpret_cast<__nv_bfloat162 *>(&s_Q[r][d4 + 0]) =
          __floats2bfloat162_rn(qv.x, qv.y);
      *reinterpret_cast<__nv_bfloat162 *>(&s_Q[r][d4 + 2]) =
          __floats2bfloat162_rn(qv.z, qv.w);
    } else {
      *reinterpret_cast<uint2 *>(&s_K[r][d4]) = make_uint2(0u, 0u);
      *reinterpret_cast<uint2 *>(&s_Q[r][d4]) = make_uint2(0u, 0u);
    }
  }
  __syncthreads();

  // 2. Compute M = strict_tril(beta_i * exp(G_i - G_j) * K K^T) and
  //    L = tril(exp(G_i - G_j) * Q K^T) using mma.m16n8k16 (2 tiles/warp).
  const size_t l_chunk_base =
      (static_cast<size_t>(c_idx) * H_v + h_v) * (kC * kC);
  __nv_bfloat16 *L_out = chunk_l + l_chunk_base;

  for (int tile_id = warp_id; tile_id < 8; tile_id += 4) {
    const int32_t tm = (tile_id >> 2) * 16; // 0 or 16
    const int32_t tn = (tile_id & 3) * 8;   // 0, 8, 16, 24

    float acc_m[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    mma_tile_16x8_bf16(acc_m, &s_K[tm][0], kDS, &s_K[tn][0], kDS, kD, group_id,
                       tid_g);
    mma_tile_16x8_bf16(acc_l, &s_Q[tm][0], kDS, &s_K[tn][0], kDS, kD, group_id,
                       tid_g);

    const int32_t r0 = tm + group_id;
    const int32_t r1 = r0 + 8;
    const int32_t c0 = tn + (tid_g << 1);
    const int32_t c1 = c0 + 1;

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
    store_ml(r0, c0, acc_m[0], acc_l[0]);
    store_ml(r0, c1, acc_m[1], acc_l[1]);
    store_ml(r1, c0, acc_m[2], acc_l[2]);
    store_ml(r1, c1, acc_m[3], acc_l[3]);
  }
  __syncthreads();

  // 3. Invert unit lower-triangular A = I + M (32x32) in warp 0 (0 spills!).
  //    Each lane j (0..31) solves column j in SMEM s_Ainv_f32[32][33].
  if (warp_id == 0) {
#pragma unroll
    for (int i = 0; i < kC; ++i) {
      s_Ainv_f32[i][lane] = (i == lane) ? 1.0f : 0.0f;
    }
    for (int i = 1; i < kC; ++i) {
      float val = (i == lane) ? 1.0f : 0.0f;
      if (lane < i) {
        float sum = 0.0f;
        for (int m = lane; m < i; ++m) {
          sum = fmaf(s_M[i][m], s_Ainv_f32[m][lane], sum);
        }
        val = -sum;
      }
      s_Ainv_f32[i][lane] = val;
    }
#pragma unroll
    for (int i = 0; i < kC; ++i) {
      s_Ainv[i][lane] = __float2bfloat16(s_Ainv_f32[i][lane]);
    }
  }
  __syncthreads();

  // 4. Prepare K_scaled^T [128, 32] (actually reuse s_Q as V_scaled_T and
  //    s_K as K_scaled_T? Even simpler: store K_scaled^T in s_K_T [128][40]
  //    by reusing s_K + s_Q (17.4 KB >= 2 * 10.2 KB? 128*40*2 = 10.24 KB!)
  //    Wait: do W first in s_Q (recast as [128][40] = 10.24 KB? No, s_Q is
  //    8.7 KB -> transpose in 2 halves of 64 D-cols = 64*40*2 = 5.12 KB!).
  //    Compute W[32, 128] = A_inv[32, 32] @ (beta * exp(G) * K)[32, 128]
  //    and     U[32, 128] = A_inv[32, 32] @ (beta * V)[32, 128]
  //    in 2 passes of 64 D-columns using s_Q as transposed [64][40] buffer!
  __nv_bfloat16 *s_BT = &s_Q[0][0]; // 32*136 = 4352 bf16 >= 64*40 = 2560 bf16!

  // Pass for W (two 64-col halves).
  for (int d_half = 0; d_half < 2; ++d_half) {
    const int32_t d_off = d_half * 64;
    for (int32_t idx = tid; idx < kC * 64; idx += 128) {
      const int32_t r = idx >> 6;
      const int32_t d = idx & 63;
      const float sc = s_beta[r] * __expf(s_G[r]);
      const float kv = __bfloat162float(s_K[r][d_off + d]) * sc;
      s_BT[d * kCS + r] = __float2bfloat16(kv);
    }
    __syncthreads();

    // W[32, 64] = A_inv[32, 32] @ s_BT[64, 32]^T (2 * 8 = 16 tiles -> 4/warp).
    for (int tile_id = warp_id; tile_id < 16; tile_id += 4) {
      const int32_t tm = (tile_id >> 3) * 16;
      const int32_t tn = (tile_id & 7) * 8;
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      mma_tile_16x8_bf16(acc, &s_Ainv[tm][0], kCS, &s_BT[tn * kCS], kCS, kC,
                         group_id, tid_g);
      const int32_t r0 = tm + group_id;
      const int32_t r1 = r0 + 8;
      const int32_t c0 = d_off + tn + (tid_g << 1);
      if (r0 < c_len) {
        *reinterpret_cast<__nv_bfloat162 *>(
            chunk_w + (static_cast<size_t>(t_start + r0) * H_v + h_v) * kD +
            c0) = __floats2bfloat162_rn(acc[0], acc[1]);
      }
      if (r1 < c_len) {
        *reinterpret_cast<__nv_bfloat162 *>(
            chunk_w + (static_cast<size_t>(t_start + r1) * H_v + h_v) * kD +
            c0) = __floats2bfloat162_rn(acc[2], acc[3]);
      }
    }
    __syncthreads();
  }

  // Pass for U (two 64-col halves, load V directly from v_f32).
  for (int d_half = 0; d_half < 2; ++d_half) {
    const int32_t d_off = d_half * 64;
    for (int32_t idx = tid; idx < kC * 64; idx += 128) {
      const int32_t r = idx >> 6;
      const int32_t d = idx & 63;
      const float val =
          (r < c_len)
              ? (__ldg(v_f32 +
                       (static_cast<size_t>(t_start + r) * H_v + h_v) * kD +
                       d_off + d) *
                 s_beta[r])
              : 0.0f;
      s_BT[d * kCS + r] = __float2bfloat16(val);
    }
    __syncthreads();

    for (int tile_id = warp_id; tile_id < 16; tile_id += 4) {
      const int32_t tm = (tile_id >> 3) * 16;
      const int32_t tn = (tile_id & 7) * 8;
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      mma_tile_16x8_bf16(acc, &s_Ainv[tm][0], kCS, &s_BT[tn * kCS], kCS, kC,
                         group_id, tid_g);
      const int32_t r0 = tm + group_id;
      const int32_t r1 = r0 + 8;
      const int32_t c0 = d_off + tn + (tid_g << 1);
      if (r0 < c_len) {
        *reinterpret_cast<__nv_bfloat162 *>(
            chunk_u + (static_cast<size_t>(t_start + r0) * H_v + h_v) * kD +
            c0) = __floats2bfloat162_rn(acc[0], acc[1]);
      }
      if (r1 < c_len) {
        *reinterpret_cast<__nv_bfloat162 *>(
            chunk_u + (static_cast<size_t>(t_start + r1) * H_v + h_v) * kD +
            c0) = __floats2bfloat162_rn(acc[2], acc[3]);
      }
    }
    __syncthreads();
  }
}

// Kernel 2 (Inter-chunk FP32 state recurrence + Tensor Core GEMM outputs):
//   Grid: H_v * 8 = 128 blocks (~2 blocks/SM on 68 SMs!), each owns 16 V-rows
//   of S[16, 128]. 128 threads (4 warps). Overlaps W+U+Q+L+K loads to cut
//   global stalls & __syncthreads() in half!
template <bool WriteState>
__global__ void __launch_bounds__(128, 3)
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
  constexpr int32_t kVB = 16; // 16 V-rows/block -> 128 blocks (2 blocks/SM!)
  constexpr int32_t kDS = 136;
  constexpr int32_t kCS = 40; // 16B-aligned stride for s_L uint4 load
  constexpr int32_t kCST =
      34; // odd-bank stride (17 4B banks) for s_Unew_T & s_KT!

  const int32_t h_v = static_cast<int32_t>(blockIdx.x) >> 3;
  const int32_t v_blk = static_cast<int32_t>(blockIdx.x) & 7; // 0..7
  const int32_t v_off = v_blk * kVB;
  const int32_t h_k = h_v / (H_v / H_k);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t group_id = lane >> 2;
  const int32_t tid_g = lane & 3;

  __shared__ float s_S[kVB][kD + 4]; // 8.25 KB (+4 pad: 0 bank conflicts!)
  __shared__ __nv_bfloat16 s_S_bf16[kVB][kDS];  // 4.35 KB BF16 view of S
  __shared__ __nv_bfloat16 s_W[kC][kDS];        // 8.7 KB (reused for K_T!)
  __shared__ __nv_bfloat16 s_Q[kC][kDS];        // 8.7 KB (Q_scaled)
  __shared__ __nv_bfloat16 s_U[kC][kVB];        // 1.0 KB [32_t, 16_v]
  __shared__ __nv_bfloat16 s_Unew_T[kVB][kCST]; // 1.09 KB [16_v, 32_t]
  __shared__ __nv_bfloat16 s_L[kC][kCS];        // 2.56 KB [32_t, 32_t]
  __shared__ float s_G[kC];
  // Total SMEM = 34.7 KB (fits 2 blocks/SM = 69.4 KB <= 100 KB!).

  // Load initial FP32 state slice S[h_v, v_off..v_off+15, 0..127] ONCE.
  float4 *g_S4 = reinterpret_cast<float4 *>(
      state_s + (static_cast<size_t>(h_v) * kD + v_off) * kD);
  for (int32_t idx = tid; idx < kVB * (kD / 4); idx += 128) {
    const int32_t vr = idx >> 5;
    const int32_t c4 = idx & 31;
    *reinterpret_cast<float4 *>(&s_S[vr][c4 << 2]) = g_S4[idx];
  }
  __syncthreads();

  const int32_t num_chunks = (T + kC - 1) / kC;
  for (int32_t c_idx = 0; c_idx < num_chunks; ++c_idx) {
    const int32_t t_start = c_idx * kC;
    const int32_t c_len = min(kC, T - t_start);

    // 1. Single overlapped load phase: G + W + U + Q_scaled + L + S->BF16!
    if (tid < kC) {
      s_G[tid] =
          (tid < c_len)
              ? __ldg(chunk_g + static_cast<size_t>(t_start + tid) * H_v + h_v)
              : 0.0f;
    }
    __syncthreads();

    // Cast s_S -> s_S_bf16 (16*32 = 512 float4s -> 4/thread).
    for (int32_t idx = tid; idx < kVB * (kD / 4); idx += 128) {
      const int32_t r = idx >> 5;
      const int32_t d4 = (idx & 31) << 2;
      const float4 sv = *reinterpret_cast<const float4 *>(&s_S[r][d4]);
      *reinterpret_cast<__nv_bfloat162 *>(&s_S_bf16[r][d4 + 0]) =
          __floats2bfloat162_rn(sv.x, sv.y);
      *reinterpret_cast<__nv_bfloat162 *>(&s_S_bf16[r][d4 + 2]) =
          __floats2bfloat162_rn(sv.z, sv.w);
    }
    // Load W[32,128] (uint4 = 8 bf16) & Q_scaled[32,128] (2x float4).
    for (int32_t idx = tid; idx < kC * (kD / 8); idx += 128) {
      const int32_t r = idx >> 4;
      const int32_t d8 = (idx & 15) << 3;
      if (r < c_len) {
        *reinterpret_cast<uint4 *>(&s_W[r][d8]) =
            __ldg(reinterpret_cast<const uint4 *>(
                chunk_w + (static_cast<size_t>(t_start + r) * H_v + h_v) * kD +
                d8));
        const float eg = __expf(s_G[r]);
        const size_t q_base =
            (static_cast<size_t>(t_start + r) * H_k + h_k) * kD + d8;
        const float4 q0 =
            __ldg(reinterpret_cast<const float4 *>(q_f32 + q_base));
        const float4 q1 =
            __ldg(reinterpret_cast<const float4 *>(q_f32 + q_base + 4));
        *reinterpret_cast<__nv_bfloat162 *>(&s_Q[r][d8 + 0]) =
            __floats2bfloat162_rn(q0.x * eg, q0.y * eg);
        *reinterpret_cast<__nv_bfloat162 *>(&s_Q[r][d8 + 2]) =
            __floats2bfloat162_rn(q0.z * eg, q0.w * eg);
        *reinterpret_cast<__nv_bfloat162 *>(&s_Q[r][d8 + 4]) =
            __floats2bfloat162_rn(q1.x * eg, q1.y * eg);
        *reinterpret_cast<__nv_bfloat162 *>(&s_Q[r][d8 + 6]) =
            __floats2bfloat162_rn(q1.z * eg, q1.w * eg);
      } else {
        *reinterpret_cast<uint4 *>(&s_W[r][d8]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4 *>(&s_Q[r][d8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    // Load U[32, 16] (64 uint2s -> tid < 64) & L[32, 32] (128 uint4s ->
    // 1/thread!).
    if (tid < kC * (kVB / 8)) {
      const int32_t r = tid >> 1;
      const int32_t v8 = (tid & 1) << 3;
      if (r < c_len) {
        *reinterpret_cast<uint4 *>(&s_U[r][v8]) =
            __ldg(reinterpret_cast<const uint4 *>(
                chunk_u + (static_cast<size_t>(t_start + r) * H_v + h_v) * kD +
                v_off + v8));
      } else {
        *reinterpret_cast<uint4 *>(&s_U[r][v8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    {
      const __nv_bfloat16 *g_L =
          chunk_l + (static_cast<size_t>(c_idx) * H_v + h_v) * (kC * kC);
      const int32_t r = tid >> 2;
      const int32_t c8 = (tid & 3) << 3;
      *reinterpret_cast<uint4 *>(&s_L[r][c8]) =
          __ldg(reinterpret_cast<const uint4 *>(g_L + r * kC + c8));
    }
    __syncthreads();

    // 2. Compute U_new[32_t, 16_v] = U - W @ S^T (4 tiles = 1 tile per warp!)
    //    AND simultaneously compute O_inter[32_t, 16_v] = Q_scaled @ S^T!
    const int32_t tm = (warp_id >> 1) * 16; // 0 or 16
    const int32_t tn = (warp_id & 1) * 8;   // 0 or 8

    float acc_ws[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    mma_tile_16x8_bf16(acc_ws, &s_W[tm][0], kDS, &s_S_bf16[tn][0], kDS, kD,
                       group_id, tid_g);
    mma_tile_16x8_bf16(acc_o, &s_Q[tm][0], kDS, &s_S_bf16[tn][0], kDS, kD,
                       group_id, tid_g);

    const int32_t r0 = tm + group_id;
    const int32_t r1 = r0 + 8;
    const int32_t v0 = tn + (tid_g << 1);
    const int32_t v1 = v0 + 1;
    auto write_unew = [&](int32_t r, int32_t vl, float ws_val) {
      if (r < c_len) {
        s_Unew_T[vl][r] =
            __float2bfloat16(__bfloat162float(s_U[r][vl]) - ws_val);
      } else {
        s_Unew_T[vl][r] = __float2bfloat16(0.0f);
      }
    };
    write_unew(r0, v0, acc_ws[0]);
    write_unew(r0, v1, acc_ws[1]);
    write_unew(r1, v0, acc_ws[2]);
    write_unew(r1, v1, acc_ws[3]);
    __syncthreads();

    // 3. Finish O = O_inter + L @ U_new (2 MMAs/warp!) & write o_f32!
    mma_tile_16x8_bf16(acc_o, &s_L[tm][0], kCS, &s_Unew_T[tn][0], kCST, kC,
                       group_id, tid_g);
    if (r0 < c_len) {
      float *dst = o_f32 +
                   (static_cast<size_t>(t_start + r0) * H_v + h_v) * kD +
                   v_off + v0;
      dst[0] = acc_o[0];
      dst[1] = acc_o[1];
    }
    if (r1 < c_len) {
      float *dst = o_f32 +
                   (static_cast<size_t>(t_start + r1) * H_v + h_v) * kD +
                   v_off + v0;
      dst[0] = acc_o[2];
      dst[1] = acc_o[3];
    }

    // 4. Load K_scaled_T[128_k, 32_t] ONCE into s_W + s_Q (17.4 KB >= 10.24 KB)
    //    and update FP32 S[16, 128] = decay * S + U_new_T @ K_scaled_T^T!
    const float g_last = s_G[c_len - 1];
    const float s_decay = __expf(g_last);
    __nv_bfloat16 *s_KT0 = &s_W[0][0]; // 64 * 40 = 2560 bf16 (5.12 KB)
    __nv_bfloat16 *s_KT1 = &s_Q[0][0]; // 64 * 40 = 2560 bf16 (5.12 KB)

    for (int32_t idx = tid; idx < kC * (kD / 4); idx += 128) {
      const int32_t r = idx >> 5;
      const int32_t d4 = (idx & 31) << 2;
      float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
      if (r < c_len) {
        const float sc = __expf(g_last - s_G[r]);
        const float4 kv = __ldg(reinterpret_cast<const float4 *>(
            k_f32 + (static_cast<size_t>(t_start + r) * H_k + h_k) * kD + d4));
        k0 = kv.x * sc;
        k1 = kv.y * sc;
        k2 = kv.z * sc;
        k3 = kv.w * sc;
      }
      __nv_bfloat16 *dst_kt = (d4 < 64) ? s_KT0 : s_KT1;
      const int32_t dl = d4 & 63;
      dst_kt[(dl + 0) * kCST + r] = __float2bfloat16(k0);
      dst_kt[(dl + 1) * kCST + r] = __float2bfloat16(k1);
      dst_kt[(dl + 2) * kCST + r] = __float2bfloat16(k2);
      dst_kt[(dl + 3) * kCST + r] = __float2bfloat16(k3);
    }
    __syncthreads();

    // Update S[16, 128]: 16 tiles of 16x8 -> 4 tiles/warp (2 in KT0, 2 in KT1).
    for (int tile_id = warp_id; tile_id < 16; tile_id += 4) {
      const int32_t k_off = tile_id * 8;
      const __nv_bfloat16 *b_ptr =
          (k_off < 64) ? &s_KT0[k_off * kCST] : &s_KT1[(k_off - 64) * kCST];
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      mma_tile_16x8_bf16(acc, &s_Unew_T[0][0], kCST, b_ptr, kCST, kC, group_id,
                         tid_g);
      const int32_t vr0 = group_id;
      const int32_t vr1 = vr0 + 8;
      const int32_t kc0 = k_off + (tid_g << 1);
      s_S[vr0][kc0 + 0] = fmaf(s_decay, s_S[vr0][kc0 + 0], acc[0]);
      s_S[vr0][kc0 + 1] = fmaf(s_decay, s_S[vr0][kc0 + 1], acc[1]);
      s_S[vr1][kc0 + 0] = fmaf(s_decay, s_S[vr1][kc0 + 0], acc[2]);
      s_S[vr1][kc0 + 1] = fmaf(s_decay, s_S[vr1][kc0 + 1], acc[3]);
    }
  }

  if constexpr (WriteState) {
    __syncthreads();
    for (int32_t idx = tid; idx < kVB * (kD / 4); idx += 128) {
      const int32_t vr = idx >> 5;
      const int32_t c4 = idx & 31;
      g_S4[idx] = *reinterpret_cast<const float4 *>(&s_S[vr][c4 << 2]);
    }
  }
}

// ============================================================================
// Stage 3: Single-Pass Register-Resident Per-Head RMSNorm(o) * SiLU(z) + INT8
//   - Grid = num_tokens, Block = H_v * 16 (256 for TP2 H_v=16, 512 for H_v=32)
//   - Each half-warp (16 lanes) owns 1 head (128 dims -> 8 elements/thread).
//   - Zero intermediate BF16 round-trip between GDN Norm and W8A8 out_proj!
// ============================================================================
template <bool WriteInt8, bool WriteBf16>
__global__ void gdn_rmsnorm_gated_quant_kernel(
    const float *__restrict__ o_f32, const __nv_bfloat16 *__restrict__ z_bf16,
    const __nv_bfloat16 *__restrict__ norm_weight, int8_t *__restrict__ out_q,
    float *__restrict__ out_scales, __nv_bfloat16 *__restrict__ out_bf16,
    int32_t H_v, float eps) {
  constexpr int32_t kD = 128;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t h = tid >> 4;      // 0 .. H_v - 1
  const int32_t lane16 = tid & 15; // 0 .. 15 (each owns 8 contiguous elems)

  const size_t base = (static_cast<size_t>(tok) * H_v + h) * kD + (lane16 << 3);
  const float4 o0 = *reinterpret_cast<const float4 *>(o_f32 + base);
  const float4 o1 = *reinterpret_cast<const float4 *>(o_f32 + base + 4);
  const uint4 z_v = *reinterpret_cast<const uint4 *>(z_bf16 + base);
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
    const float y = (vals[k] * inv_rms * w) * silu_f32(zv);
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
    const unsigned bits = __reduce_max_sync(mask, __float_as_uint(local_max));
    if (lane == 0)
      smem_max[warp] = bits;
    __syncthreads();
    unsigned v = lane < num_warps ? smem_max[lane] : 0;
    if (lane + 16 < num_warps)
      v = max(v, smem_max[lane + 16]);
    const float max_val = __uint_as_float(__reduce_max_sync(mask, v));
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

Status launch_gdn_conv_l2norm_gates(
    const __nv_bfloat16 *qkv_raw, const __nv_bfloat16 *a_raw,
    const __nv_bfloat16 *b_raw, __nv_bfloat16 *conv_state,
    const __nv_bfloat16 *conv_w, const __nv_bfloat16 *conv_bias,
    const float *A_log, const __nv_bfloat16 *dt_bias, GdnWorkspace &ws,
    int32_t num_tokens, const int32_t *d_commit_steps, bool update_conv_state,
    const GdnConfig &cfg, cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  if (cfg.head_dim != 128 || cfg.conv_kernel_size != 4) {
    return Status::error(-1,
                         "GDN sm_86 kernel requires head_dim=128, conv_k=4");
  }
  const int32_t total_heads = 2 * cfg.num_k_heads + cfg.num_v_heads;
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
    gdn_conv_l2norm_gates_kernel<true><<<grid, 128, 0, stream>>>(
        qkv_raw, a_raw, b_raw, conv_state, conv_w, conv_bias, A_log, dt_bias,
        ws.q_f32, ws.k_f32, ws.v_f32, ws.alpha_f32, ws.beta_f32, num_tokens,
        t_chunk, d_commit_steps, inplace_update, cfg.num_k_heads,
        cfg.num_v_heads, cfg.l2_norm_eps, cfg.q_scale);
  } else {
    gdn_conv_l2norm_gates_kernel<<<grid, 128, 0, stream>>>(
        qkv_raw, a_raw, b_raw, conv_state, conv_w, conv_bias, A_log, dt_bias,
        ws.q_f32, ws.k_f32, ws.v_f32, ws.alpha_f32, ws.beta_f32, num_tokens,
        t_chunk, d_commit_steps, inplace_update, cfg.num_k_heads,
        cfg.num_v_heads, cfg.l2_norm_eps, cfg.q_scale);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());

  if (update_conv_state && !inplace_update) {
    const int32_t D_qkv = total_heads * cfg.head_dim;
    const int32_t blocks = (D_qkv + 255) / 256;
    gdn_commit_conv_state_kernel<<<blocks, 256, 0, stream>>>(
        qkv_raw, conv_state, d_commit_steps, num_tokens, D_qkv);
    EDGENG_CUDA_CHECK(cudaGetLastError());
  }
  return Status::ok();
}

Status launch_gdn_commit_conv_state(const __nv_bfloat16 *qkv_raw,
                                    __nv_bfloat16 *conv_state,
                                    const int32_t *d_num_accept,
                                    const GdnConfig &cfg, cudaStream_t stream) {
  const int32_t D_qkv = (2 * cfg.num_k_heads + cfg.num_v_heads) * cfg.head_dim;
  const int32_t blocks = (D_qkv + 255) / 256;
  gdn_commit_conv_state_kernel<<<blocks, 256, 0, stream>>>(
      qkv_raw, conv_state, d_num_accept, 0, D_qkv);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_gdn_recurrence(const GdnWorkspace &ws, float *state_s,
                             int32_t num_tokens, const int32_t *d_num_steps,
                             bool write_state, bool write_output,
                             const GdnConfig &cfg, cudaStream_t stream) {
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
        cfg.num_v_heads * 8; // 128 blocks for TP2 H_v=16
    if (write_state) {
      gdn_chunk32_state_gemm_kernel<true><<<state_blocks, 128, 0, stream>>>(
          ws.q_f32, ws.k_f32, ws.chunk_w_bf16, ws.chunk_u_bf16, ws.chunk_l_bf16,
          ws.chunk_g_f32, state_s, ws.o_f32, num_tokens, cfg.num_k_heads,
          cfg.num_v_heads);
    } else {
      gdn_chunk32_state_gemm_kernel<false><<<state_blocks, 128, 0, stream>>>(
          ws.q_f32, ws.k_f32, ws.chunk_w_bf16, ws.chunk_u_bf16, ws.chunk_l_bf16,
          ws.chunk_g_f32, state_s, ws.o_f32, num_tokens, cfg.num_k_heads,
          cfg.num_v_heads);
    }
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }

  const int32_t grid_blocks = cfg.num_v_heads * (cfg.head_dim / 8);
  if (write_state && write_output) {
    gdn_recurrence_kernel<true, true><<<grid_blocks, 64, 0, stream>>>(
        ws.q_f32, ws.k_f32, ws.v_f32, ws.alpha_f32, ws.beta_f32, state_s,
        ws.o_f32, num_tokens, d_num_steps, cfg.num_k_heads, cfg.num_v_heads);
  } else if (!write_state && write_output && !d_num_steps &&
             cfg.num_v_heads == 16 && cfg.num_k_heads == 8 &&
             (num_tokens == 6 || num_tokens == 8)) {
    constexpr int kRows = 32;
    dim3 grid(128 / kRows, 16);
    if (num_tokens == 6)
      gdn_verify_kernel<6, kRows><<<grid, (kRows / 8 + 1) * 32, 0, stream>>>(
          ws.q_f32, ws.k_f32, ws.v_f32, ws.alpha_f32, ws.beta_f32, state_s,
          ws.o_f32);
    else
      gdn_verify_kernel<8, kRows><<<grid, (kRows / 8 + 1) * 32, 0, stream>>>(
          ws.q_f32, ws.k_f32, ws.v_f32, ws.alpha_f32, ws.beta_f32, state_s,
          ws.o_f32);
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

Status launch_gdn_rmsnorm_gated_quant(const float *o_f32,
                                      const __nv_bfloat16 *z_bf16,
                                      const __nv_bfloat16 *norm_weight,
                                      int8_t *out_int8, float *out_scales,
                                      __nv_bfloat16 *out_bf16,
                                      int32_t num_tokens, const GdnConfig &cfg,
                                      cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  if (cfg.head_dim != 128) {
    return Status::error(-1, "GDN RMSNormGated requires head_dim=128");
  }
  const int32_t threads = cfg.num_v_heads * 16; // 256 (TP2) or 512 (full)
  const bool w_i8 = (out_int8 != nullptr);
  const bool w_bf16 = (out_bf16 != nullptr);
  if (w_i8 && w_bf16) {
    gdn_rmsnorm_gated_quant_kernel<true, true>
        <<<num_tokens, threads, 0, stream>>>(o_f32, z_bf16, norm_weight,
                                             out_int8, out_scales, out_bf16,
                                             cfg.num_v_heads, cfg.rms_norm_eps);
  } else if (w_i8) {
    gdn_rmsnorm_gated_quant_kernel<true, false>
        <<<num_tokens, threads, 0, stream>>>(o_f32, z_bf16, norm_weight,
                                             out_int8, out_scales, nullptr,
                                             cfg.num_v_heads, cfg.rms_norm_eps);
  } else if (w_bf16) {
    gdn_rmsnorm_gated_quant_kernel<false, true>
        <<<num_tokens, threads, 0, stream>>>(o_f32, z_bf16, norm_weight,
                                             nullptr, nullptr, out_bf16,
                                             cfg.num_v_heads, cfg.rms_norm_eps);
  }
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

} // namespace edgeng::kernels::sm86
