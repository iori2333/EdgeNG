#include "edgeng/models/qwen4_moe/vision_encoder.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "edgeng/common/cuda_utils.h"

namespace edgeng::models::qwen4_moe {

namespace {

#define EDGENG_CUBLAS_CHECK(expr)                                              \
  do {                                                                         \
    cublasStatus_t _st = (expr);                                               \
    if (_st != CUBLAS_STATUS_SUCCESS) {                                        \
      return Status::error(static_cast<int>(_st),                              \
                           "cuBLAS error in Qwen4VisionEncoder");              \
    }                                                                          \
  } while (0)

__device__ __forceinline__ float gelu_tanh_f32(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

__device__ __forceinline__ float gelu_exact_f32(float x) {
  constexpr float kInvSqrt2 = 0.7071067811865475f;
  return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

// Adds patch_embed bias + 48x48 align_corners=True bilinear pos_embed!
// Grid = N_patches, Block = 256 threads.
__global__ void
vit_add_bias_and_pos_embed_kernel(__nv_bfloat16 *__restrict__ x,
                                  const __nv_bfloat16 *__restrict__ patch_bias,
                                  const __nv_bfloat16 *__restrict__ pos_embed,
                                  int32_t H_p, int32_t W_p, int32_t D) {
  const int32_t p = static_cast<int32_t>(blockIdx.x);
  const int32_t local = p % (H_p * W_p);
  const int32_t h_blk = local / (2 * W_p);
  const int32_t rem = local - h_blk * (2 * W_p);
  const int32_t w_blk = rem >> 2;
  const int32_t sub = rem & 3;
  const int32_t h = (h_blk << 1) + (sub >> 1);
  const int32_t w = (w_blk << 1) + (sub & 1);

  const float fy =
      (H_p > 1) ? (static_cast<float>(h) * 47.0f / static_cast<float>(H_p - 1))
                : 0.0f;
  const float fx =
      (W_p > 1) ? (static_cast<float>(w) * 47.0f / static_cast<float>(W_p - 1))
                : 0.0f;
  const int32_t y0 = min(47, static_cast<int32_t>(floorf(fy)));
  const int32_t y1 = min(47, y0 + 1);
  const int32_t x0 = min(47, static_cast<int32_t>(floorf(fx)));
  const int32_t x1 = min(47, x0 + 1);
  const float wy = fy - static_cast<float>(y0);
  const float wx = fx - static_cast<float>(x0);

  const float w00 = (1.0f - wy) * (1.0f - wx);
  const float w01 = (1.0f - wy) * wx;
  const float w10 = wy * (1.0f - wx);
  const float w11 = wy * wx;

  const __nv_bfloat16 *e00 = pos_embed + static_cast<size_t>(y0 * 48 + x0) * D;
  const __nv_bfloat16 *e01 = pos_embed + static_cast<size_t>(y0 * 48 + x1) * D;
  const __nv_bfloat16 *e10 = pos_embed + static_cast<size_t>(y1 * 48 + x0) * D;
  const __nv_bfloat16 *e11 = pos_embed + static_cast<size_t>(y1 * 48 + x1) * D;
  __nv_bfloat16 *row = x + static_cast<size_t>(p) * D;

  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < D;
       d += static_cast<int32_t>(blockDim.x)) {
    const float pos =
        w00 * __bfloat162float(e00[d]) + w01 * __bfloat162float(e01[d]) +
        w10 * __bfloat162float(e10[d]) + w11 * __bfloat162float(e11[d]);
    const float v =
        __bfloat162float(row[d]) + __bfloat162float(patch_bias[d]) + pos;
    row[d] = __float2bfloat16(v);
  }
}

// Standard LayerNorm(D, eps=1e-6) with weight and bias: Grid = N, Block = 256.
__global__ void vit_layernorm_kernel(const __nv_bfloat16 *__restrict__ x,
                                     const __nv_bfloat16 *__restrict__ weight,
                                     const __nv_bfloat16 *__restrict__ bias,
                                     __nv_bfloat16 *__restrict__ out, int32_t D,
                                     float eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const __nv_bfloat16 *src = x + static_cast<size_t>(tok) * D;
  __nv_bfloat16 *dst = out + static_cast<size_t>(tok) * D;

  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (int32_t d = tid; d < D; d += static_cast<int32_t>(blockDim.x)) {
    const float v = __bfloat162float(src[d]);
    sum += v;
    sum_sq = fmaf(v, v, sum_sq);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
  }
  __shared__ float s_sum[8];
  __shared__ float s_sq[8];
  if (lane == 0) {
    s_sum[warp] = sum;
    s_sq[warp] = sum_sq;
  }
  __syncthreads();
  float tot_sum = (lane < 8) ? s_sum[lane] : 0.0f;
  float tot_sq = (lane < 8) ? s_sq[lane] : 0.0f;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    tot_sum += __shfl_xor_sync(0xFFFFFFFFu, tot_sum, off);
    tot_sq += __shfl_xor_sync(0xFFFFFFFFu, tot_sq, off);
  }
  const float inv_d = 1.0f / static_cast<float>(D);
  const float mean = tot_sum * inv_d;
  const float var = fmaxf(0.0f, tot_sq * inv_d - mean * mean);
  const float inv_std = rsqrtf(var + eps);

  for (int32_t d = tid; d < D; d += static_cast<int32_t>(blockDim.x)) {
    const float xn = (__bfloat162float(src[d]) - mean) * inv_std;
    dst[d] = __float2bfloat16(
        fmaf(xn, __bfloat162float(weight[d]), __bfloat162float(bias[d])));
  }
}

// Adds qkv bias, splits [N, 3, 16, 72] into head-major Q/K/V [16, N, 72], and
// applies exact 2D Axial Vision RoPE (head_dim=72, spatial_dim=36, theta=1e4).
// Grid = (N, 16), Block = 72 threads!
__global__ void vit_qkv_bias_rope_split_kernel(
    const __nv_bfloat16 *__restrict__ qkv,
    const __nv_bfloat16 *__restrict__ qkv_bias, __nv_bfloat16 *__restrict__ q_o,
    __nv_bfloat16 *__restrict__ k_o, __nv_bfloat16 *__restrict__ v_o, int32_t N,
    int32_t H_p, int32_t W_p, int32_t num_heads, float rope_theta) {
  constexpr int32_t kHd = 72;
  constexpr int32_t kHalf = 36;
  constexpr int32_t kAxis = 18;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t h_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(threadIdx.x); // 0..71

  const int32_t D = num_heads * kHd; // 1152
  const int32_t local = tok % (H_p * W_p);
  const int32_t h_blk = local / (2 * W_p);
  const int32_t rem = local - h_blk * (2 * W_p);
  const int32_t w_blk = rem >> 2;
  const int32_t sub = rem & 3;
  const float pos_h = static_cast<float>((h_blk << 1) + (sub >> 1));
  const float pos_w = static_cast<float>((w_blk << 1) + (sub & 1));

  const size_t base = static_cast<size_t>(tok) * (3 * D);
  const int32_t ch = h_idx * kHd + d;

  const float q_val = __bfloat162float(qkv[base + 0 * D + ch]) +
                      __bfloat162float(qkv_bias[0 * D + ch]);
  const float k_val = __bfloat162float(qkv[base + 1 * D + ch]) +
                      __bfloat162float(qkv_bias[1 * D + ch]);
  const float v_val = __bfloat162float(qkv[base + 2 * D + ch]) +
                      __bfloat162float(qkv_bias[2 * D + ch]);

  __shared__ float s_q[kHd];
  __shared__ float s_k[kHd];
  s_q[d] = q_val;
  s_k[d] = k_val;
  __syncthreads();

  const int32_t pair = (d < kHalf) ? d : (d - kHalf); // 0..35
  const bool is_w = (pair >= kAxis);
  const int32_t freq_i = is_w ? (pair - kAxis) : pair; // 0..17
  const float inv_freq =
      powf(rope_theta, -2.0f * static_cast<float>(freq_i) / 36.0f);
  const float angle = (is_w ? pos_w : pos_h) * inv_freq;
  float sin_a, cos_a;
  __sincosf(angle, &sin_a, &cos_a);

  const float q0 = s_q[pair], q1 = s_q[pair + kHalf];
  const float k0 = s_k[pair], k1 = s_k[pair + kHalf];
  const float qr =
      (d < kHalf) ? (q0 * cos_a - q1 * sin_a) : (q1 * cos_a + q0 * sin_a);
  const float kr =
      (d < kHalf) ? (k0 * cos_a - k1 * sin_a) : (k1 * cos_a + k0 * sin_a);

  const size_t dst =
      (static_cast<size_t>(h_idx) * N + static_cast<size_t>(tok)) * kHd + d;
  q_o[dst] = __float2bfloat16(qr);
  k_o[dst] = __float2bfloat16(kr);
  v_o[dst] = __float2bfloat16(v_val);
}

// Tiled Bidirectional FlashAttention for ViT (head_dim=72, num_heads=16).
// Zero O(N^2) global score matrix! Grid = ((N + 3) / 4, 16), Block = 128 (4
// warps = 4 query tokens/CTA; each lane holds 3 dims of 72 in registers!).
__global__ void vit_sdpa_bidirectional_kernel(
    const __nv_bfloat16 *__restrict__ Q, const __nv_bfloat16 *__restrict__ K,
    const __nv_bfloat16 *__restrict__ V, __nv_bfloat16 *__restrict__ out,
    int32_t N, int32_t num_heads, float scale) {
  constexpr int32_t kHd = 72;
  constexpr int32_t kBc = 32;
  const int32_t q_base = static_cast<int32_t>(blockIdx.x) * 4;
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..127
  const int32_t warp = tid >> 5;                         // 0..3
  const int32_t lane = tid & 31;                         // 0..31
  const int32_t q_tok = q_base + warp;
  const bool q_valid = (q_tok < N);

  const __nv_bfloat16 *Q_h = Q + static_cast<size_t>(h) * N * kHd;
  const __nv_bfloat16 *K_h = K + static_cast<size_t>(h) * N * kHd;
  const __nv_bfloat16 *V_h = V + static_cast<size_t>(h) * N * kHd;

  const int32_t d0 = lane;
  const int32_t d1 = lane + 32;
  const int32_t d2 = lane + 64; // valid iff lane < 8

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
  if (q_valid) {
    const __nv_bfloat16 *qr = Q_h + static_cast<size_t>(q_tok) * kHd;
    q0 = __bfloat162float(qr[d0]) * scale;
    q1 = __bfloat162float(qr[d1]) * scale;
    if (d2 < kHd)
      q2 = __bfloat162float(qr[d2]) * scale;
  }

  __shared__ __nv_bfloat16 s_K[kBc][kHd];
  __shared__ __nv_bfloat16 s_V[kBc][kHd];

  float m_i = -FLT_MAX;
  float l_i = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

  for (int32_t kb = 0; kb < N; kb += kBc) {
    const int32_t k_len = min(kBc, N - kb);
    const int32_t total = k_len * kHd;
    for (int32_t idx = tid; idx < total; idx += 128) {
      const int32_t r = idx / kHd;
      const int32_t c = idx - r * kHd;
      const size_t g = static_cast<size_t>(kb + r) * kHd + c;
      s_K[r][c] = K_h[g];
      s_V[r][c] = V_h[g];
    }
    __syncthreads();

    if (q_valid) {
      for (int32_t r = 0; r < k_len; ++r) {
        float dot = q0 * __bfloat162float(s_K[r][d0]) +
                    q1 * __bfloat162float(s_K[r][d1]);
        if (d2 < kHd)
          dot = fmaf(q2, __bfloat162float(s_K[r][d2]), dot);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
          dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

        const float m_new = fmaxf(m_i, dot);
        const float alpha = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        const float p = __expf(dot - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        o0 = fmaf(p, __bfloat162float(s_V[r][d0]), o0 * alpha);
        o1 = fmaf(p, __bfloat162float(s_V[r][d1]), o1 * alpha);
        if (d2 < kHd)
          o2 = fmaf(p, __bfloat162float(s_V[r][d2]), o2 * alpha);
      }
    }
    __syncthreads();
  }

  if (q_valid) {
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    __nv_bfloat16 *dst =
        out + static_cast<size_t>(q_tok) * (num_heads * kHd) + h * kHd;
    dst[d0] = __float2bfloat16(o0 * inv_l);
    dst[d1] = __float2bfloat16(o1 * inv_l);
    if (d2 < kHd)
      dst[d2] = __float2bfloat16(o2 * inv_l);
  }
}

template <bool kExactGelu>
__global__ void vit_bias_gelu_kernel(__nv_bfloat16 *__restrict__ x,
                                     const __nv_bfloat16 *__restrict__ bias,
                                     int32_t N, int32_t D) {
  const int32_t idx =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
      static_cast<int32_t>(threadIdx.x);
  if (idx >= N * D)
    return;
  const float v = __bfloat162float(x[idx]) + __bfloat162float(bias[idx % D]);
  x[idx] = __float2bfloat16(kExactGelu ? gelu_exact_f32(v) : gelu_tanh_f32(v));
}

__global__ void vit_bias_add_residual_kernel(
    __nv_bfloat16 *__restrict__ residual, const __nv_bfloat16 *__restrict__ sub,
    const __nv_bfloat16 *__restrict__ bias, int32_t N, int32_t D) {
  const int32_t idx =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
      static_cast<int32_t>(threadIdx.x);
  if (idx >= N * D)
    return;
  const float v = __bfloat162float(residual[idx]) + __bfloat162float(sub[idx]) +
                  __bfloat162float(bias[idx % D]);
  residual[idx] = __float2bfloat16(v);
}

__global__ void vit_add_bias_kernel(__nv_bfloat16 *__restrict__ x,
                                    const __nv_bfloat16 *__restrict__ bias,
                                    int32_t N, int32_t D) {
  const int32_t idx =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
      static_cast<int32_t>(threadIdx.x);
  if (idx >= N * D)
    return;
  x[idx] = __float2bfloat16(__bfloat162float(x[idx]) +
                            __bfloat162float(bias[idx % D]));
}

struct VitBlockWeights {
  __nv_bfloat16 *norm1_w = nullptr;
  __nv_bfloat16 *norm1_b = nullptr;
  __nv_bfloat16 *qkv_w = nullptr;  // [3456, 1152]
  __nv_bfloat16 *qkv_b = nullptr;  // [3456]
  __nv_bfloat16 *proj_w = nullptr; // [1152, 1152]
  __nv_bfloat16 *proj_b = nullptr; // [1152]
  __nv_bfloat16 *norm2_w = nullptr;
  __nv_bfloat16 *norm2_b = nullptr;
  __nv_bfloat16 *fc1_w = nullptr; // [4304, 1152]
  __nv_bfloat16 *fc1_b = nullptr; // [4304]
  __nv_bfloat16 *fc2_w = nullptr; // [1152, 4304]
  __nv_bfloat16 *fc2_b = nullptr; // [1152]
};

} // namespace

Status load_qwen4_vision_config(const std::string &model_dir,
                                Qwen4VisionConfig &out) {
  namespace fs = std::filesystem;
  JsonValue root;
  auto st =
      parse_json_file((fs::path(model_dir) / "config.json").string(), root);
  if (!st.is_ok())
    return st;
  out = Qwen4VisionConfig{};
  const JsonValue *vc = root.get("vision_config");
  if (!vc || !vc->is_object())
    return Status::ok();

  auto get_i32 = [&](const char *k, int32_t &dst) {
    if (const JsonValue *v = vc->get(k)) {
      if (v->is_number())
        dst = static_cast<int32_t>(v->as_int(dst));
    }
  };
  get_i32("depth", out.depth);
  get_i32("hidden_size", out.hidden_size);
  get_i32("intermediate_size", out.intermediate_size);
  get_i32("num_heads", out.num_heads);
  get_i32("in_channels", out.in_channels);
  get_i32("patch_size", out.patch_size);
  get_i32("spatial_merge_size", out.spatial_merge_size);
  get_i32("temporal_patch_size", out.temporal_patch_size);
  get_i32("num_position_embeddings", out.num_position_embeddings);
  get_i32("out_hidden_size", out.out_hidden_size);
  if (const JsonValue *rp = vc->get("rope_parameters")) {
    if (const JsonValue *th = rp->get("rope_theta")) {
      out.rope_theta = static_cast<float>(th->as_double(out.rope_theta));
    }
  }
  return Status::ok();
}

struct Qwen4VisionEncoder::Impl {
  static constexpr size_t kMaxCacheEntries = 16;

  struct StageState {
    int device_id = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    StaticArena weight_arena;
    StaticArena scratch_arena;

    // Aliased scratch views (d_attn_o aliases d_norm; d_work is shared across
    // mutually exclusive phases: pixels | qkv+q+k+v | mlp | m_fc1+m_out).
    __nv_bfloat16 *d_x = nullptr;
    __nv_bfloat16 *d_norm = nullptr;
    __nv_bfloat16 *d_attn_o = nullptr;
    __nv_bfloat16 *d_sub = nullptr;
    __nv_bfloat16 *d_work = nullptr;
    __nv_bfloat16 *d_pixels = nullptr;
    __nv_bfloat16 *d_qkv = nullptr;
    __nv_bfloat16 *d_q = nullptr;
    __nv_bfloat16 *d_k = nullptr;
    __nv_bfloat16 *d_v = nullptr;
    __nv_bfloat16 *d_mlp = nullptr;
    __nv_bfloat16 *d_m_fc1 = nullptr;
    __nv_bfloat16 *d_m_out = nullptr;

    void release() {
      CudaDeviceGuard guard(device_id);
      if (cublas) {
        cublasDestroy(cublas);
        cublas = nullptr;
      }
      if (stream) {
        cudaStreamDestroy(stream);
        stream = nullptr;
      }
      scratch_arena.release();
      weight_arena.release();
    }

    Status init_runtime(int dev_id, size_t weight_bytes, int32_t max_patches,
                        const Qwen4VisionConfig &cfg) {
      device_id = dev_id;
      CudaDeviceGuard guard(device_id);
      EDGENG_CUDA_CHECK(
          cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      EDGENG_CUBLAS_CHECK(cublasCreate(&cublas));
      EDGENG_CUBLAS_CHECK(cublasSetStream(cublas, stream));

      auto st = weight_arena.init(device_id, weight_bytes);
      if (!st.is_ok())
        return st;

      const size_t mp = static_cast<size_t>(max_patches);
      const size_t D = static_cast<size_t>(cfg.hidden_size);
      const size_t I = static_cast<size_t>(cfg.intermediate_size);
      const size_t Pin = static_cast<size_t>(cfg.patch_input_dim());
      const size_t Mdim = static_cast<size_t>(cfg.merged_hidden_size());
      const size_t out_H = static_cast<size_t>(cfg.out_hidden_size);

      // Work buffer sized to max of mutually exclusive phases:
      //   - PatchEmbed input: mp * Pin
      //   - Attention QKV + Q/K/V split: 6 * mp * D
      //   - MLP hidden: mp * I
      //   - Merger fc1 + out: (mp / 4) * (Mdim + out_H)
      const size_t work_elems =
          std::max({mp * Pin, 6 * mp * D, mp * I, (mp / 4) * (Mdim + out_H)});
      const size_t scratch_need =
          (3 * mp * D + work_elems) * sizeof(__nv_bfloat16) +
          4ULL * 1024 * 1024;
      st = scratch_arena.init(device_id, scratch_need);
      if (!st.is_ok())
        return st;

      auto salloc = [&](size_t elems) -> __nv_bfloat16 * {
        return static_cast<__nv_bfloat16 *>(
            scratch_arena.allocate(elems * sizeof(__nv_bfloat16)));
      };
      d_x = salloc(mp * D);
      d_norm = salloc(mp * D);
      d_attn_o = d_norm; // Safe alias: d_norm is dead after QKV GEMM.
      d_sub = salloc(mp * D);
      d_work = salloc(work_elems);
      if (!d_x || !d_norm || !d_sub || !d_work) {
        return Status::error(-1, "Vision scratch arena OOM");
      }
      d_pixels = d_work;
      d_qkv = d_work;
      d_q = d_work + 3 * mp * D;
      d_k = d_work + 4 * mp * D;
      d_v = d_work + 5 * mp * D;
      d_mlp = d_work;
      d_m_fc1 = d_work;
      d_m_out = d_work + (mp / 4) * Mdim;
      return Status::ok();
    }

    Status load_bf16(const SafetensorsArchive &arch, const std::string &name,
                     size_t expected_elems, __nv_bfloat16 *&out_ptr) {
      const SafetensorInfo *t = arch.find(name);
      if (!t || t->dtype != DType::BF16 ||
          static_cast<size_t>(t->numel()) != expected_elems) {
        return Status::error(-1, "Missing/mismatched vision tensor: " + name);
      }
      out_ptr = static_cast<__nv_bfloat16 *>(
          weight_arena.allocate(expected_elems * sizeof(__nv_bfloat16)));
      if (!out_ptr)
        return Status::error(-1, "Vision weight arena OOM");
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(out_ptr, t->data,
                                        expected_elems * sizeof(__nv_bfloat16),
                                        cudaMemcpyHostToDevice, stream));
      return Status::ok();
    }

    // Row-major C[M, N] = A[M, K] @ B[N, K]^T using BF16 Tensor Core cuBLAS.
    Status gemm_nt(const __nv_bfloat16 *A, const __nv_bfloat16 *B,
                   __nv_bfloat16 *C, int32_t M, int32_t N, int32_t K) {
      const float alpha = 1.0f;
      const float beta = 0.0f;
      EDGENG_CUBLAS_CHECK(
          cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B,
                       CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta, C, CUDA_R_16BF,
                       N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      return Status::ok();
    }
  };

  int32_t max_patches = 6400;
  std::vector<Qwen4VisionStageSpec> stage_specs;
  std::vector<std::unique_ptr<StageState>> stages;
  uint16_t *h_stage_handoff = nullptr; // Pinned [max_patches, D] for PP relay

  // Weights (stage 0: patch/pos; each stage owns its [layer_begin, +count);
  //          final stage: PatchMerger).
  __nv_bfloat16 *patch_w = nullptr;   // [1152, 1536]
  __nv_bfloat16 *patch_b = nullptr;   // [1152]
  __nv_bfloat16 *pos_embed = nullptr; // [2304, 1152]
  std::vector<VitBlockWeights> blocks;
  __nv_bfloat16 *merger_norm_w = nullptr; // [1152]
  __nv_bfloat16 *merger_norm_b = nullptr; // [1152]
  __nv_bfloat16 *merger_fc1_w = nullptr;  // [4608, 4608]
  __nv_bfloat16 *merger_fc1_b = nullptr;  // [4608]
  __nv_bfloat16 *merger_fc2_w = nullptr;  // [2048, 4608]
  __nv_bfloat16 *merger_fc2_b = nullptr;  // [2048]

  // Host LRU feature cache keyed by 64-bit image_hash.
  std::list<uint64_t> lru_keys;
  std::unordered_map<
      uint64_t, std::pair<std::vector<uint16_t>, std::list<uint64_t>::iterator>>
      cache;

  ~Impl() {
    if (h_stage_handoff != nullptr) {
      cudaFreeHost(h_stage_handoff);
      h_stage_handoff = nullptr;
    }
    for (auto &stg : stages) {
      if (stg)
        stg->release();
    }
    stages.clear();
  }

  Status run_block(StageState &st_s, const VitBlockWeights &bw, int32_t N,
                   int32_t H_p, int32_t W_p, const Qwen4VisionConfig &cfg,
                   float attn_scale) {
    cudaStream_t s = st_s.stream;
    const int32_t D = cfg.hidden_size;
    const int32_t I = cfg.intermediate_size;

    // Attn: LayerNorm -> QKV -> 2D Axial RoPE -> Bidirectional SDPA -> Proj ->
    // Add
    vit_layernorm_kernel<<<N, 256, 0, s>>>(st_s.d_x, bw.norm1_w, bw.norm1_b,
                                           st_s.d_norm, D, cfg.layer_norm_eps);
    auto st = st_s.gemm_nt(st_s.d_norm, bw.qkv_w, st_s.d_qkv, N, 3 * D, D);
    if (!st.is_ok())
      return st;

    dim3 rgrid(static_cast<unsigned int>(N),
               static_cast<unsigned int>(cfg.num_heads));
    vit_qkv_bias_rope_split_kernel<<<rgrid, cfg.head_dim(), 0, s>>>(
        st_s.d_qkv, bw.qkv_b, st_s.d_q, st_s.d_k, st_s.d_v, N, H_p, W_p,
        cfg.num_heads, cfg.rope_theta);
    EDGENG_CUDA_CHECK(cudaGetLastError());

    dim3 agrid(static_cast<unsigned int>((N + 3) / 4),
               static_cast<unsigned int>(cfg.num_heads));
    vit_sdpa_bidirectional_kernel<<<agrid, 128, 0, s>>>(
        st_s.d_q, st_s.d_k, st_s.d_v, st_s.d_attn_o, N, cfg.num_heads,
        attn_scale);
    EDGENG_CUDA_CHECK(cudaGetLastError());

    st = st_s.gemm_nt(st_s.d_attn_o, bw.proj_w, st_s.d_sub, N, D, D);
    if (!st.is_ok())
      return st;
    vit_bias_add_residual_kernel<<<(N * D + 255) / 256, 256, 0, s>>>(
        st_s.d_x, st_s.d_sub, bw.proj_b, N, D);

    // MLP: LayerNorm -> fc1 -> gelu_pytorch_tanh -> fc2 -> Add
    vit_layernorm_kernel<<<N, 256, 0, s>>>(st_s.d_x, bw.norm2_w, bw.norm2_b,
                                           st_s.d_norm, D, cfg.layer_norm_eps);
    st = st_s.gemm_nt(st_s.d_norm, bw.fc1_w, st_s.d_mlp, N, I, D);
    if (!st.is_ok())
      return st;
    vit_bias_gelu_kernel<false>
        <<<(N * I + 255) / 256, 256, 0, s>>>(st_s.d_mlp, bw.fc1_b, N, I);
    st = st_s.gemm_nt(st_s.d_mlp, bw.fc2_w, st_s.d_sub, N, D, I);
    if (!st.is_ok())
      return st;
    vit_bias_add_residual_kernel<<<(N * D + 255) / 256, 256, 0, s>>>(
        st_s.d_x, st_s.d_sub, bw.fc2_b, N, D);
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }
};

Qwen4VisionEncoder::Qwen4VisionEncoder() = default;
Qwen4VisionEncoder::~Qwen4VisionEncoder() = default;

Status Qwen4VisionEncoder::init_stages(
    const SafetensorsArchive &archive, const Qwen4VisionConfig &cfg,
    const std::vector<Qwen4VisionStageSpec> &stage_specs, int32_t max_patches) {
  cfg_ = cfg;
  initialized_ = false;
  if (!archive.has("model.visual.patch_embed.proj.weight")) {
    return Status::ok(); // Text-only checkpoint (no vision tower).
  }
  if (stage_specs.empty()) {
    return Status::error(-1, "Qwen4VisionEncoder: empty stage_specs");
  }

  int32_t total_layers = 0;
  for (const auto &sp : stage_specs) {
    if (sp.layer_begin != total_layers || sp.layer_count <= 0) {
      return Status::error(-1,
                           "Qwen4VisionEncoder: non-contiguous or empty stage");
    }
    total_layers += sp.layer_count;
  }
  if (total_layers != cfg_.depth) {
    return Status::error(-1,
                         "Qwen4VisionEncoder: stage layer sum != vision depth");
  }

  impl_ = std::make_unique<Impl>();
  impl_->max_patches = max_patches;
  impl_->stage_specs = stage_specs;
  const int32_t n_stg = static_cast<int32_t>(stage_specs.size());

  const size_t D = static_cast<size_t>(cfg_.hidden_size);
  const size_t I = static_cast<size_t>(cfg_.intermediate_size);
  const size_t Pin = static_cast<size_t>(cfg_.patch_input_dim());
  const size_t Mdim = static_cast<size_t>(cfg_.merged_hidden_size());
  const size_t out_H = static_cast<size_t>(cfg_.out_hidden_size);

  auto align256 = [](size_t b) { return (b + 255ULL) & ~255ULL; };
  auto tbytes = [&](size_t elems) {
    return align256(elems * sizeof(__nv_bfloat16));
  };
  const size_t patch_bytes =
      tbytes(D * Pin) + tbytes(D) +
      tbytes(static_cast<size_t>(cfg_.num_position_embeddings) * D);
  const size_t block_bytes = tbytes(D) * 4 + tbytes(3 * D * D) + tbytes(3 * D) +
                             tbytes(D * D) + tbytes(D) + tbytes(I * D) +
                             tbytes(I) + tbytes(D * I) + tbytes(D);
  const size_t merger_bytes = tbytes(D) * 2 + tbytes(Mdim * Mdim) +
                              tbytes(Mdim) + tbytes(out_H * Mdim) +
                              tbytes(out_H);
  constexpr size_t kArenaMargin = 4ULL * 1024 * 1024;

  impl_->stages.resize(static_cast<size_t>(n_stg));
  for (int32_t si = 0; si < n_stg; ++si) {
    const auto &sp = stage_specs[static_cast<size_t>(si)];
    size_t w_bytes =
        static_cast<size_t>(sp.layer_count) * block_bytes + kArenaMargin;
    if (si == 0)
      w_bytes += patch_bytes;
    if (si == n_stg - 1)
      w_bytes += merger_bytes;
    impl_->stages[static_cast<size_t>(si)] =
        std::make_unique<Impl::StageState>();
    auto st = impl_->stages[static_cast<size_t>(si)]->init_runtime(
        sp.device_id, w_bytes, max_patches, cfg_);
    if (!st.is_ok())
      return st;
  }

  if (n_stg > 1) {
    EDGENG_CUDA_CHECK(
        cudaHostAlloc(&impl_->h_stage_handoff,
                      static_cast<size_t>(max_patches) * D * sizeof(uint16_t),
                      cudaHostAllocPortable));
  }

  // Load Stage 0 patch/pos embeddings.
  Status st;
  {
    auto &s0 = *impl_->stages[0];
    CudaDeviceGuard guard(s0.device_id);
    st = s0.load_bf16(archive, "model.visual.patch_embed.proj.weight", D * Pin,
                      impl_->patch_w);
    if (!st.is_ok())
      return st;
    st = s0.load_bf16(archive, "model.visual.patch_embed.proj.bias", D,
                      impl_->patch_b);
    if (!st.is_ok())
      return st;
    st = s0.load_bf16(archive, "model.visual.pos_embed.weight",
                      static_cast<size_t>(cfg_.num_position_embeddings) * D,
                      impl_->pos_embed);
    if (!st.is_ok())
      return st;
  }

  // Load ViT blocks onto their assigned pipeline stages.
  impl_->blocks.resize(static_cast<size_t>(cfg_.depth));
  for (int32_t si = 0; si < n_stg; ++si) {
    auto &stg = *impl_->stages[static_cast<size_t>(si)];
    const auto &sp = stage_specs[static_cast<size_t>(si)];
    CudaDeviceGuard guard(stg.device_id);
    for (int32_t b = sp.layer_begin; b < sp.layer_begin + sp.layer_count; ++b) {
      const std::string bp = "model.visual.blocks." + std::to_string(b) + ".";
      auto &bw = impl_->blocks[static_cast<size_t>(b)];
      st = stg.load_bf16(archive, bp + "norm1.weight", D, bw.norm1_w);
      if (!st.is_ok())
        return st;
      st = stg.load_bf16(archive, bp + "norm1.bias", D, bw.norm1_b);
      if (!st.is_ok())
        return st;
      st = stg.load_bf16(archive, bp + "attn.qkv.weight", 3 * D * D, bw.qkv_w);
      if (!st.is_ok())
        return st;
      st = stg.load_bf16(archive, bp + "attn.qkv.bias", 3 * D, bw.qkv_b);
      if (!st.is_ok())
        return st;
      st = stg.load_bf16(archive, bp + "attn.proj.weight", D * D, bw.proj_w);
      if (!st.is_ok())
        return st;
      st = stg.load_bf16(archive, bp + "attn.proj.bias", D, bw.proj_b);
      if (!st.is_ok())
        return st;
      st = stg.load_bf16(archive, bp + "norm2.weight", D, bw.norm2_w);
      if (!st.is_ok())
        return st;
      st = stg.load_bf16(archive, bp + "norm2.bias", D, bw.norm2_b);
      if (!st.is_ok())
        return st;
      st =
          stg.load_bf16(archive, bp + "mlp.linear_fc1.weight", I * D, bw.fc1_w);
      if (!st.is_ok())
        return st;
      st = stg.load_bf16(archive, bp + "mlp.linear_fc1.bias", I, bw.fc1_b);
      if (!st.is_ok())
        return st;
      st =
          stg.load_bf16(archive, bp + "mlp.linear_fc2.weight", D * I, bw.fc2_w);
      if (!st.is_ok())
        return st;
      st = stg.load_bf16(archive, bp + "mlp.linear_fc2.bias", D, bw.fc2_b);
      if (!st.is_ok())
        return st;
    }
  }

  // Load PatchMerger on final stage.
  {
    auto &sf = *impl_->stages[static_cast<size_t>(n_stg - 1)];
    CudaDeviceGuard guard(sf.device_id);
    st = sf.load_bf16(archive, "model.visual.merger.norm.weight", D,
                      impl_->merger_norm_w);
    if (!st.is_ok())
      return st;
    st = sf.load_bf16(archive, "model.visual.merger.norm.bias", D,
                      impl_->merger_norm_b);
    if (!st.is_ok())
      return st;
    st = sf.load_bf16(archive, "model.visual.merger.linear_fc1.weight",
                      Mdim * Mdim, impl_->merger_fc1_w);
    if (!st.is_ok())
      return st;
    st = sf.load_bf16(archive, "model.visual.merger.linear_fc1.bias", Mdim,
                      impl_->merger_fc1_b);
    if (!st.is_ok())
      return st;
    st = sf.load_bf16(archive, "model.visual.merger.linear_fc2.weight",
                      out_H * Mdim, impl_->merger_fc2_w);
    if (!st.is_ok())
      return st;
    st = sf.load_bf16(archive, "model.visual.merger.linear_fc2.bias", out_H,
                      impl_->merger_fc2_b);
    if (!st.is_ok())
      return st;
  }

  for (int32_t si = 0; si < n_stg; ++si) {
    CudaDeviceGuard guard(impl_->stages[static_cast<size_t>(si)]->device_id);
    EDGENG_CUDA_CHECK(
        cudaStreamSynchronize(impl_->stages[static_cast<size_t>(si)]->stream));
  }
  initialized_ = true;
  return Status::ok();
}

Status Qwen4VisionEncoder::init(const SafetensorsArchive &archive,
                                const Qwen4VisionConfig &cfg, int device_id,
                                int32_t max_patches, int secondary_device_id) {
  std::vector<Qwen4VisionStageSpec> specs;
  const bool dual_pipe = (secondary_device_id >= 0 &&
                          secondary_device_id != device_id && cfg.depth >= 2);
  if (dual_pipe) {
    const int32_t split = (cfg.depth + 1) / 2;
    specs.push_back({0, device_id, 0, split});
    specs.push_back({1, secondary_device_id, split, cfg.depth - split});
  } else {
    specs.push_back({0, device_id, 0, cfg.depth});
  }
  return init_stages(archive, cfg, specs, max_patches);
}

Status Qwen4VisionEncoder::encode_image(const uint16_t *pixels_bf16,
                                        const std::array<int32_t, 3> &grid_thw,
                                        uint64_t image_hash,
                                        std::vector<uint16_t> &out_bf16) {
  if (!initialized_) {
    return Status::error(-1, "Qwen4VisionEncoder is not initialized");
  }
  const int32_t T_p = grid_thw[0];
  const int32_t H_p = grid_thw[1];
  const int32_t W_p = grid_thw[2];
  if (T_p <= 0 || H_p <= 0 || W_p <= 0 || (H_p % 2) != 0 || (W_p % 2) != 0) {
    return Status::error(-1, "Invalid vision grid_thw (H_p, W_p must be even)");
  }
  const int32_t N = T_p * H_p * W_p;
  if (N > impl_->max_patches) {
    return Status::error(-1, "Image patch count exceeds max_patches");
  }

  // LRU cache lookup by 64-bit image_hash!
  if (image_hash != 0) {
    auto it = impl_->cache.find(image_hash);
    if (it != impl_->cache.end()) {
      impl_->lru_keys.erase(it->second.second);
      impl_->lru_keys.push_front(image_hash);
      it->second.second = impl_->lru_keys.begin();
      out_bf16 = it->second.first;
      return Status::ok();
    }
  }

  const int32_t D = cfg_.hidden_size; // 1152
  const int32_t Pin = cfg_.patch_input_dim();
  const int32_t Mdim = cfg_.merged_hidden_size();
  const int32_t N_merged = N / 4;
  const float attn_scale =
      1.0f / std::sqrt(static_cast<float>(cfg_.head_dim()));

  const int32_t n_stg = static_cast<int32_t>(impl_->stages.size());
  for (int32_t si = 0; si < n_stg; ++si) {
    auto &stg = *impl_->stages[static_cast<size_t>(si)];
    const auto &sp = impl_->stage_specs[static_cast<size_t>(si)];
    CudaDeviceGuard guard(stg.device_id);
    cudaStream_t s = stg.stream;

    if (si == 0) {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(stg.d_pixels, pixels_bf16,
                          static_cast<size_t>(N) * Pin * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, s));
      auto st = stg.gemm_nt(stg.d_pixels, impl_->patch_w, stg.d_x, N, D, Pin);
      if (!st.is_ok())
        return st;
      vit_add_bias_and_pos_embed_kernel<<<N, 256, 0, s>>>(
          stg.d_x, impl_->patch_b, impl_->pos_embed, H_p, W_p, D);
      EDGENG_CUDA_CHECK(cudaGetLastError());
    } else {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(stg.d_x, impl_->h_stage_handoff,
                          static_cast<size_t>(N) * D * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, s));
    }

    for (int32_t b = sp.layer_begin; b < sp.layer_begin + sp.layer_count; ++b) {
      auto st = impl_->run_block(stg, impl_->blocks[static_cast<size_t>(b)], N,
                                 H_p, W_p, cfg_, attn_scale);
      if (!st.is_ok())
        return st;
    }

    if (si + 1 < n_stg) {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(impl_->h_stage_handoff, stg.d_x,
                          static_cast<size_t>(N) * D * sizeof(uint16_t),
                          cudaMemcpyDeviceToHost, s));
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(s));
    } else {
      // Final stage: PatchMerger + D2H copy.
      vit_layernorm_kernel<<<N, 256, 0, s>>>(stg.d_x, impl_->merger_norm_w,
                                             impl_->merger_norm_b, stg.d_norm,
                                             D, cfg_.layer_norm_eps);
      auto st = stg.gemm_nt(stg.d_norm, impl_->merger_fc1_w, stg.d_m_fc1,
                            N_merged, Mdim, Mdim);
      if (!st.is_ok())
        return st;
      vit_bias_gelu_kernel<true><<<(N_merged * Mdim + 255) / 256, 256, 0, s>>>(
          stg.d_m_fc1, impl_->merger_fc1_b, N_merged, Mdim);
      st = stg.gemm_nt(stg.d_m_fc1, impl_->merger_fc2_w, stg.d_m_out, N_merged,
                       cfg_.out_hidden_size, Mdim);
      if (!st.is_ok())
        return st;
      vit_add_bias_kernel<<<(N_merged * cfg_.out_hidden_size + 255) / 256, 256,
                            0, s>>>(stg.d_m_out, impl_->merger_fc2_b, N_merged,
                                    cfg_.out_hidden_size);
      EDGENG_CUDA_CHECK(cudaGetLastError());

      out_bf16.resize(static_cast<size_t>(N_merged) * cfg_.out_hidden_size);
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(out_bf16.data(), stg.d_m_out,
                                        out_bf16.size() * sizeof(uint16_t),
                                        cudaMemcpyDeviceToHost, s));
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(s));
    }
  }

  if (image_hash != 0) {
    if (impl_->cache.size() >= Impl::kMaxCacheEntries &&
        !impl_->lru_keys.empty()) {
      impl_->cache.erase(impl_->lru_keys.back());
      impl_->lru_keys.pop_back();
    }
    impl_->lru_keys.push_front(image_hash);
    impl_->cache[image_hash] = {out_bf16, impl_->lru_keys.begin()};
  }
  return Status::ok();
}

size_t Qwen4VisionEncoder::weight_bytes_used(int stage) const {
  if (!impl_)
    return 0;
  if (stage < 0) {
    size_t tot = 0;
    for (const auto &stg : impl_->stages) {
      if (stg)
        tot += stg->weight_arena.used_bytes();
    }
    return tot;
  }
  if (static_cast<size_t>(stage) >= impl_->stages.size() ||
      !impl_->stages[static_cast<size_t>(stage)]) {
    return 0;
  }
  return impl_->stages[static_cast<size_t>(stage)]->weight_arena.used_bytes();
}

size_t Qwen4VisionEncoder::weight_bytes_for_device(int device_id) const {
  if (!impl_)
    return 0;
  size_t tot = 0;
  for (const auto &stg : impl_->stages) {
    if (stg && stg->device_id == device_id) {
      tot += stg->weight_arena.used_bytes();
    }
  }
  return tot;
}

} // namespace edgeng::models::qwen4_moe
