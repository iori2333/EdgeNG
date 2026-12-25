#include "edgeng/models/qwen4_moe/qwen4_ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/device_primitives.cuh"

namespace edgeng::models::qwen4_moe {

namespace {

using edgeng::kernels::kTp2TopK;
using edgeng::kernels::ld_global_cs_v4;
using edgeng::kernels::LocalTopKPacket;
using edgeng::kernels::sigmoid_f32;
using edgeng::kernels::silu_f32;
using edgeng::kernels::warp_reduce_max_f32;
using edgeng::kernels::warp_reduce_sum_f32;

// ============================================================================
// 1. Init 4-Stream Hyper-Connection Buffer: [T, 2048] -> [T, 8192]
// ============================================================================
__global__ void qwen4_init_hc_kernel(const __nv_bfloat16 *__restrict__ embed,
                                     __nv_bfloat16 *__restrict__ x_hc,
                                     int32_t H) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t vec_h = H >> 3;
  const auto *src =
      reinterpret_cast<const uint4 *>(embed + static_cast<size_t>(tok) * H);
  auto *dst =
      reinterpret_cast<uint4 *>(x_hc + static_cast<size_t>(tok) * H * 4);
  for (int32_t i = tid; i < vec_h; i += blockDim.x) {
    const uint4 v = src[i];
    dst[0 * vec_h + i] = v;
    dst[1 * vec_h + i] = v;
    dst[2 * vec_h + i] = v;
    dst[3 * vec_h + i] = v;
  }
}

// ============================================================================
// 2. Standalone BF16 mHC 4-Stream Pre-Mix & Post-Inject
// ============================================================================
__global__ void
mhc_pre_mix_kernel(__nv_bfloat16 *__restrict__ x_hc,
                   const __nv_bfloat16 *__restrict__ mix_up,
                   const __nv_bfloat16 *__restrict__ hc_normed,
                   const __nv_bfloat16 *__restrict__ block_inj_w,
                   __nv_bfloat16 *__restrict__ sub_in,
                   float *__restrict__ alpha_inj, int32_t H) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t H4 = H * kHcStreams;
  const int32_t vec_h = H >> 3;
  const int32_t vec_h4 = H4 >> 3;

  auto *x_row = reinterpret_cast<uint4 *>(x_hc + static_cast<size_t>(tok) * H4);
  const auto *m_row =
      reinterpret_cast<const uint4 *>(mix_up + static_cast<size_t>(tok) * H4);
  auto *sub_row =
      reinterpret_cast<uint4 *>(sub_in + static_cast<size_t>(tok) * H);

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
  const float alphas[4] = {
      alpha_inj[static_cast<size_t>(tok) * kHcStreams + 0],
      alpha_inj[static_cast<size_t>(tok) * kHcStreams + 1],
      alpha_inj[static_cast<size_t>(tok) * kHcStreams + 2],
      alpha_inj[static_cast<size_t>(tok) * kHcStreams + 3],
  };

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
// 3. Exact Layer 1 Qwen4MoeTextPLELayer BF16 Kernels
// ============================================================================
__global__ void
qwen4_ple_gate_and_norm_kernel(const __nv_bfloat16 *__restrict__ x_hc,
                               const __nv_bfloat16 *__restrict__ ple_k,
                               const __nv_bfloat16 *__restrict__ ple_v,
                               const __nv_bfloat16 *__restrict__ norm_key_w,
                               const __nv_bfloat16 *__restrict__ norm_query_w,
                               const __nv_bfloat16 *__restrict__ norm_conv_w,
                               __nv_bfloat16 *__restrict__ gv_out,
                               __nv_bfloat16 *__restrict__ gv_normed_out,
                               float eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..1023
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t hc_s = tid >> 8;
  const int32_t warp_in_s = warp & 7;
  const int32_t d8 = tid & 255;
  const int32_t idx = tok * 1024 + tid;

  const uint4 qv = reinterpret_cast<const uint4 *>(x_hc)[idx];
  const uint4 kv = reinterpret_cast<const uint4 *>(ple_k)[idx];
  const uint4 vv = reinterpret_cast<const uint4 *>(ple_v)[tok * 256 + d8];
  const uint4 nkw = reinterpret_cast<const uint4 *>(norm_key_w)[tid];
  const uint4 nqw = reinterpret_cast<const uint4 *>(norm_query_w)[tid];
  const uint4 ncw = reinterpret_cast<const uint4 *>(norm_conv_w)[tid];

  const auto *qb = reinterpret_cast<const __nv_bfloat16 *>(&qv);
  const auto *kb = reinterpret_cast<const __nv_bfloat16 *>(&kv);
  const auto *vb = reinterpret_cast<const __nv_bfloat16 *>(&vv);
  const auto *nkb = reinterpret_cast<const __nv_bfloat16 *>(&nkw);
  const auto *nqb = reinterpret_cast<const __nv_bfloat16 *>(&nqw);
  const auto *ncb = reinterpret_cast<const __nv_bfloat16 *>(&ncw);

  float qf[8], kf[8], vf[8];
  float sq_q = 0.0f, sq_k = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    qf[i] = __bfloat162float(qb[i]);
    kf[i] = __bfloat162float(kb[i]);
    vf[i] = __bfloat162float(vb[i]);
    sq_q = fmaf(qf[i], qf[i], sq_q);
    sq_k = fmaf(kf[i], kf[i], sq_k);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    sq_q += __shfl_xor_sync(0xFFFFFFFFu, sq_q, d);
    sq_k += __shfl_xor_sync(0xFFFFFFFFu, sq_k, d);
  }

  __shared__ float s_red[4][8];
  __shared__ float s_red2[4][8];
  __shared__ float s_inv_q[4];
  __shared__ float s_inv_k[4];
  __shared__ float s_gate[4];
  __shared__ float s_inv_c[4];

  if (lane == 0) {
    s_red[hc_s][warp_in_s] = sq_q;
    s_red2[hc_s][warp_in_s] = sq_k;
  }
  __syncthreads();

  if (warp_in_s == 0 && lane < 8) {
    float vq = s_red[hc_s][lane];
    float vk = s_red2[hc_s][lane];
#pragma unroll
    for (int d = 4; d > 0; d >>= 1) {
      vq += __shfl_xor_sync(0xFFu, vq, d, 8);
      vk += __shfl_xor_sync(0xFFu, vk, d, 8);
    }
    if (lane == 0) {
      s_inv_q[hc_s] = rsqrtf(vq * (1.0f / 2048.0f) + eps);
      s_inv_k[hc_s] = rsqrtf(vk * (1.0f / 2048.0f) + eps);
    }
  }
  __syncthreads();

  const float inv_q = s_inv_q[hc_s];
  const float inv_k = s_inv_k[hc_s];
  float dot = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float qn = qf[i] * inv_q * (1.0f + __bfloat162float(nqb[i]));
    const float kn = kf[i] * inv_k * (1.0f + __bfloat162float(nkb[i]));
    dot = fmaf(qn, kn, dot);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, d);
  if (lane == 0)
    s_red[hc_s][warp_in_s] = dot;
  __syncthreads();

  if (warp_in_s == 0 && lane < 8) {
    float vd = s_red[hc_s][lane];
#pragma unroll
    for (int d = 4; d > 0; d >>= 1)
      vd += __shfl_xor_sync(0xFFu, vd, d, 8);
    if (lane == 0) {
      const float g_raw = vd * 0.0220970869f; // 1 / sqrt(2048)
      const float sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
      const float g_sh = sqrtf(fmaxf(fabsf(g_raw), 1e-6f)) * sgn;
      s_gate[hc_s] = sigmoid_f32(g_sh);
    }
  }
  __syncthreads();

  const float gate = s_gate[hc_s];
  float gvf[8];
  float sq_c = 0.0f;
  uint4 gv_u4;
  auto *gvb2 = reinterpret_cast<__nv_bfloat162 *>(&gv_u4);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    gvf[i] = gate * vf[i];
    sq_c = fmaf(gvf[i], gvf[i], sq_c);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    gvb2[k] = __floats2bfloat162_rn(gvf[k * 2 + 0], gvf[k * 2 + 1]);
  }
  reinterpret_cast<uint4 *>(gv_out)[idx] = gv_u4;

#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    sq_c += __shfl_xor_sync(0xFFFFFFFFu, sq_c, d);
  if (lane == 0)
    s_red[hc_s][warp_in_s] = sq_c;
  __syncthreads();

  if (warp_in_s == 0 && lane < 8) {
    float vc = s_red[hc_s][lane];
#pragma unroll
    for (int d = 4; d > 0; d >>= 1)
      vc += __shfl_xor_sync(0xFFu, vc, d, 8);
    if (lane == 0)
      s_inv_c[hc_s] = rsqrtf(vc * (1.0f / 2048.0f) + eps);
  }
  __syncthreads();

  const float inv_c = s_inv_c[hc_s];
  uint4 gvn_u4;
  auto *gvnb2 = reinterpret_cast<__nv_bfloat162 *>(&gvn_u4);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float v0 =
        gvf[k * 2 + 0] * inv_c * (1.0f + __bfloat162float(ncb[k * 2 + 0]));
    const float v1 =
        gvf[k * 2 + 1] * inv_c * (1.0f + __bfloat162float(ncb[k * 2 + 1]));
    gvnb2[k] = __floats2bfloat162_rn(v0, v1);
  }
  reinterpret_cast<uint4 *>(gv_normed_out)[idx] = gvn_u4;
}

__global__ void qwen4_ple_dilated_conv_add_kernel(
    __nv_bfloat16 *__restrict__ x_hc, const __nv_bfloat16 *__restrict__ gv,
    const __nv_bfloat16 *__restrict__ gv_normed,
    const __nv_bfloat16 *__restrict__ conv_w,
    __nv_bfloat16 *__restrict__ conv_state, int32_t T, bool update_conv_state) {
  constexpr int32_t kC = 8192;
  constexpr int32_t kStateLen = 9;
  const int32_t c =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
      static_cast<int32_t>(threadIdx.x);
  if (c >= kC)
    return;

  const uint2 wp =
      *reinterpret_cast<const uint2 *>(conv_w + static_cast<size_t>(c) * 4);
  const auto *wb = reinterpret_cast<const __nv_bfloat16 *>(&wp);
  const float w0 = __bfloat162float(wb[0]);
  const float w1 = __bfloat162float(wb[1]);
  const float w2 = __bfloat162float(wb[2]);
  const float w3 = __bfloat162float(wb[3]);

  __nv_bfloat16 *st = conv_state + static_cast<size_t>(c) * kStateLen;
  float hist[kStateLen];
#pragma unroll
  for (int i = 0; i < kStateLen; ++i) {
    hist[i] = __bfloat162float(st[i]);
  }

  for (int32_t t = 0; t < T; ++t) {
    const size_t off = static_cast<size_t>(t) * kC + c;
    const float cur = __bfloat162float(gv_normed[off]);
    const float conv_val =
        fmaf(hist[0], w0, fmaf(hist[3], w1, fmaf(hist[6], w2, cur * w3)));
    const float out_delta = __bfloat162float(gv[off]) + silu_f32(conv_val);
    x_hc[off] = __float2bfloat16(__bfloat162float(x_hc[off]) + out_delta);

#pragma unroll
    for (int i = 0; i < kStateLen - 1; ++i) {
      hist[i] = hist[i + 1];
    }
    hist[kStateLen - 1] = cur;
  }

  if (update_conv_state) {
#pragma unroll
    for (int i = 0; i < kStateLen; ++i) {
      st[i] = __float2bfloat16(hist[i]);
    }
  }
}

__global__ void
qwen4_ple_commit_conv_state_kernel(const __nv_bfloat16 *__restrict__ gv_normed,
                                   __nv_bfloat16 *__restrict__ conv_state,
                                   const int32_t *__restrict__ d_num_accept,
                                   int32_t static_steps) {
  constexpr int32_t kC = 8192;
  constexpr int32_t kStateLen = 9;
  const int32_t c =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
      static_cast<int32_t>(threadIdx.x);
  if (c >= kC)
    return;
  const int32_t n = (d_num_accept != nullptr) ? *d_num_accept : static_steps;
  if (n <= 0)
    return;

  __nv_bfloat16 *st = conv_state + static_cast<size_t>(c) * kStateLen;
  __nv_bfloat16 old[kStateLen];
#pragma unroll
  for (int i = 0; i < kStateLen; ++i)
    old[i] = st[i];

#pragma unroll
  for (int i = 0; i < kStateLen; ++i) {
    const int32_t idx = n - kStateLen + i;
    if (idx < 0) {
      st[i] = old[kStateLen + idx];
    } else {
      st[i] = gv_normed[static_cast<size_t>(idx) * kC + c];
    }
  }
}

// ============================================================================
// 4. Row Selection, UVA Draft Prep & MTP Catch-Up Packing
// ============================================================================
__global__ void
qwen4_select_row_kernel(const __nv_bfloat16 *__restrict__ src,
                        __nv_bfloat16 *__restrict__ dst,
                        const int32_t *__restrict__ d_num_accept,
                        int32_t static_row, int32_t row_elems) {
  const int32_t row =
      (d_num_accept != nullptr) ? max(0, (*d_num_accept) - 1) : static_row;
  const int32_t tid =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
      static_cast<int32_t>(threadIdx.x);
  const int32_t vec_n = row_elems >> 3;
  if (tid < vec_n) {
    reinterpret_cast<uint4 *>(dst)[tid] = reinterpret_cast<const uint4 *>(
        src + static_cast<size_t>(row) * row_elems)[tid];
  }
}

__global__ void qwen4_uva_draft_prep_kernel(
    const uint16_t *__restrict__ d_embed_uva, int32_t vocab_size,
    int32_t hidden_size, const int32_t *__restrict__ d_sampled_tokens,
    int32_t *__restrict__ d_draft_tokens,
    __nv_bfloat16 *__restrict__ draft_embed_dev,
    __nv_bfloat16 *__restrict__ verify_embed_dev,
    int32_t *__restrict__ d_kv_lens, int32_t *__restrict__ d_pos_ids,
    int32_t *__restrict__ d_slot_mapping, Qwen4DraftUvaSlots slots,
    int32_t draft_step, int32_t K, int32_t W, bool advance_state) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= slots.batch_size)
    return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  int32_t tok = d_sampled_tokens[b];
  if (tok < 0)
    tok = 0;
  if (tok >= vocab_size)
    tok = vocab_size - 1;

  const size_t n_vec = static_cast<size_t>(hidden_size) >> 3;
  const auto *src_v = reinterpret_cast<const uint4 *>(
      d_embed_uva + static_cast<size_t>(tok) * hidden_size);
  auto *ver_v = reinterpret_cast<uint4 *>(
      verify_embed_dev +
      static_cast<size_t>(b * W + draft_step + 1) * hidden_size);
  auto *drf_v =
      (draft_embed_dev != nullptr)
          ? reinterpret_cast<uint4 *>(draft_embed_dev +
                                      static_cast<size_t>(b) * hidden_size)
          : nullptr;

  for (size_t i = tid; i < n_vec; i += blockDim.x) {
    const uint4 v = ld_global_cs_v4(src_v + i);
    ver_v[i] = v;
    if (drf_v != nullptr) {
      drf_v[i] = v;
    }
  }

  if (tid == 0) {
    d_draft_tokens[b * K + draft_step] = tok;
    if (advance_state) {
      const int32_t new_mkv = d_kv_lens[b] + 1;
      d_kv_lens[b] = new_mkv;
      d_pos_ids[b * 3 + 0] += 1;
      d_pos_ids[b * 3 + 1] += 1;
      d_pos_ids[b * 3 + 2] += 1;
      const int32_t *pt = slots.page_tables[b];
      d_slot_mapping[b] = pt[new_mkv >> 4] * 16 + (new_mkv & 15);
    }
  }
}

__global__ void
qwen4_pack_mtp_catchup_kernel(const __nv_bfloat16 *__restrict__ embed_verify,
                              const __nv_bfloat16 *__restrict__ hc_verify,
                              __nv_bfloat16 *__restrict__ embed_packed,
                              __nv_bfloat16 *__restrict__ hc_packed, int32_t B,
                              int32_t K, int32_t W, int32_t H, int32_t hc_dim) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x);
  const int32_t b = idx / K;
  const int32_t k = idx % K;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (b >= B)
    return;

  const size_t h_vec = static_cast<size_t>(H) >> 3;
  const auto *esrc = reinterpret_cast<const uint4 *>(
      embed_verify + static_cast<size_t>(b * W + k + 1) * H);
  auto *edst =
      reinterpret_cast<uint4 *>(embed_packed + static_cast<size_t>(idx) * H);
  for (size_t i = tid; i < h_vec; i += blockDim.x) {
    edst[i] = esrc[i];
  }

  const size_t hc_vec = static_cast<size_t>(hc_dim) >> 3;
  const auto *hsrc = reinterpret_cast<const uint4 *>(
      hc_verify + static_cast<size_t>(b * W + k) * hc_dim);
  auto *hdst =
      reinterpret_cast<uint4 *>(hc_packed + static_cast<size_t>(idx) * hc_dim);
  for (size_t i = tid; i < hc_vec; i += blockDim.x) {
    hdst[i] = hsrc[i];
  }
}

// ============================================================================
// 5. Architecture-Agnostic DFlash2 BF16/FP32 Kernels
// ============================================================================
__global__ void dflash2_pack_aux_tap_kernel(const __nv_bfloat16 *__restrict__ s,
                                            __nv_bfloat16 *__restrict__ d,
                                            int32_t tap_idx, int32_t num_taps,
                                            int32_t H) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t vec_h = H >> 3;
  const auto *src =
      reinterpret_cast<const uint4 *>(s + static_cast<size_t>(t) * H);
  auto *dst = reinterpret_cast<uint4 *>(
      d + (static_cast<size_t>(t) * num_taps + tap_idx) * H);
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < vec_h;
       i += static_cast<int32_t>(blockDim.x)) {
    dst[i] = __ldg(src + i);
  }
}

__global__ void dflash2_prepare_block_embeds_kernel(
    const __nv_bfloat16 *__restrict__ embed_table_uva,
    const int32_t *__restrict__ d_anchor_tokens, int32_t mask_token_id,
    int32_t block_size, int32_t H, __nv_bfloat16 *__restrict__ out_embeds) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t b = row / block_size;
  const int32_t j = row - b * block_size;
  const int32_t tok = (j == 0) ? d_anchor_tokens[b] : mask_token_id;
  const int32_t vec_h = H >> 3;
  const auto *src = reinterpret_cast<const uint4 *>(
      embed_table_uva + static_cast<size_t>(tok) * H);
  auto *dst =
      reinterpret_cast<uint4 *>(out_embeds + static_cast<size_t>(row) * H);
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < vec_h;
       i += static_cast<int32_t>(blockDim.x)) {
    dst[i] = src[i];
  }
}

__device__ __forceinline__ void apply_d128_norm_neox_rope_pair(
    float &x0, float &x1, const __nv_bfloat16 *__restrict__ norm_w, int32_t i,
    int32_t pos, float eps, float rope_theta) {
  float sq = x0 * x0 + x1 * x1;
  sq = warp_reduce_sum_f32(sq);
  __shared__ float s_w[2];
  const int32_t warp = i >> 5;
  const int32_t lane = i & 31;
  if (lane == 0) {
    s_w[warp] = sq;
  }
  __syncthreads();
  const float inv_rms = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);
  const float w0 = __bfloat162float(__ldg(norm_w + i));
  const float w1 = __bfloat162float(__ldg(norm_w + i + 64));
  const float n0 = x0 * inv_rms * w0;
  const float n1 = x1 * inv_rms * w1;

  const float freq =
      powf(rope_theta, -static_cast<float>(2 * i) * (1.0f / 128.0f));
  const float angle = static_cast<float>(pos) * freq;
  float s, c;
  sincosf(angle, &s, &c);
  x0 = n0 * c - n1 * s;
  x1 = n1 * c + n0 * s;
}

__global__ void __launch_bounds__(64, 8) dflash2_context_kv_write_kernel(
    const __nv_bfloat16 *__restrict__ kv_in,
    const __nv_bfloat16 *__restrict__ k_norm_w,
    __nv_bfloat16 *__restrict__ k_ring, __nv_bfloat16 *__restrict__ v_ring,
    int32_t h_kv_l, int32_t ring_cap, int32_t pos_start_host,
    const int32_t *__restrict__ d_pos_start,
    const int32_t *__restrict__ d_num_valid, float eps, float rope_theta) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t i = static_cast<int32_t>(threadIdx.x); // 0..63

  if (d_num_valid != nullptr && t >= *d_num_valid) {
    return;
  }
  const int32_t pos_start =
      (d_pos_start != nullptr) ? *d_pos_start : pos_start_host;
  const int32_t pos = pos_start + t;
  const int32_t slot = pos & (ring_cap - 1);

  const int32_t kv_stride = 2 * h_kv_l * 128;
  const __nv_bfloat16 *k_src =
      kv_in + static_cast<size_t>(t) * kv_stride + h * 128;
  const __nv_bfloat16 *v_src =
      kv_in + static_cast<size_t>(t) * kv_stride + (h_kv_l + h) * 128;

  float k0 = __bfloat162float(__ldg(k_src + i));
  float k1 = __bfloat162float(__ldg(k_src + i + 64));
  apply_d128_norm_neox_rope_pair(k0, k1, k_norm_w, i, pos, eps, rope_theta);

  const size_t dst_off = (static_cast<size_t>(slot) * h_kv_l + h) * 128;
  k_ring[dst_off + i] = __float2bfloat16(k0);
  k_ring[dst_off + i + 64] = __float2bfloat16(k1);
  v_ring[dst_off + i] = __ldg(v_src + i);
  v_ring[dst_off + i + 64] = __ldg(v_src + i + 64);
}

__global__ void __launch_bounds__(64, 8) dflash2_context_kv_write_batch_kernel(
    const __nv_bfloat16 *__restrict__ kv_in,
    const __nv_bfloat16 *__restrict__ k_norm_w,
    __nv_bfloat16 *const *__restrict__ d_k_rings,
    __nv_bfloat16 *const *__restrict__ d_v_rings,
    const int32_t *__restrict__ d_pos_starts,
    const int32_t *__restrict__ d_num_valid, int32_t stride_tokens,
    int32_t h_kv_l, int32_t ring_cap, float eps, float rope_theta) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t b = row / stride_tokens;
  const int32_t t = row - b * stride_tokens;
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t i = static_cast<int32_t>(threadIdx.x); // 0..63

  if (d_num_valid != nullptr && t >= d_num_valid[b]) {
    return;
  }
  const int32_t pos = d_pos_starts[b] + t;
  const int32_t slot = pos & (ring_cap - 1);

  const int32_t kv_stride = 2 * h_kv_l * 128;
  const __nv_bfloat16 *k_src =
      kv_in + static_cast<size_t>(row) * kv_stride + h * 128;
  const __nv_bfloat16 *v_src =
      kv_in + static_cast<size_t>(row) * kv_stride + (h_kv_l + h) * 128;

  float k0 = __bfloat162float(__ldg(k_src + i));
  float k1 = __bfloat162float(__ldg(k_src + i + 64));
  apply_d128_norm_neox_rope_pair(k0, k1, k_norm_w, i, pos, eps, rope_theta);

  const size_t dst_off = (static_cast<size_t>(slot) * h_kv_l + h) * 128;
  __nv_bfloat16 *k_ring = d_k_rings[b];
  __nv_bfloat16 *v_ring = d_v_rings[b];
  k_ring[dst_off + i] = __float2bfloat16(k0);
  k_ring[dst_off + i + 64] = __float2bfloat16(k1);
  v_ring[dst_off + i] = __ldg(v_src + i);
  v_ring[dst_off + i + 64] = __ldg(v_src + i + 64);
}

__global__ void __launch_bounds__(64, 8)
    dflash2_qk_norm_rope_kernel(const __nv_bfloat16 *__restrict__ qkv_in,
                                const __nv_bfloat16 *__restrict__ q_norm_w,
                                const __nv_bfloat16 *__restrict__ k_norm_w,
                                const int32_t *__restrict__ d_prefix_lens,
                                int32_t block_size, int32_t h_q_l,
                                int32_t h_kv_l, float eps, float rope_theta,
                                __nv_bfloat16 *__restrict__ q_out,
                                __nv_bfloat16 *__restrict__ k_out,
                                __nv_bfloat16 *__restrict__ v_out) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t head_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t i = static_cast<int32_t>(threadIdx.x); // 0..63

  const int32_t b = row / block_size;
  const int32_t j = row - b * block_size;
  const int32_t pos = d_prefix_lens[b] + j;
  const int32_t qkv_stride = (h_q_l + 2 * h_kv_l) * 128;

  if (head_idx < h_q_l) {
    const __nv_bfloat16 *src =
        qkv_in + static_cast<size_t>(row) * qkv_stride + head_idx * 128;
    float x0 = __bfloat162float(__ldg(src + i));
    float x1 = __bfloat162float(__ldg(src + i + 64));
    apply_d128_norm_neox_rope_pair(x0, x1, q_norm_w, i, pos, eps, rope_theta);
    __nv_bfloat16 *dst =
        q_out + (static_cast<size_t>(row) * h_q_l + head_idx) * 128;
    dst[i] = __float2bfloat16(x0);
    dst[i + 64] = __float2bfloat16(x1);
  } else {
    const int32_t h_kv = head_idx - h_q_l;
    const __nv_bfloat16 *k_src =
        qkv_in + static_cast<size_t>(row) * qkv_stride + (h_q_l + h_kv) * 128;
    const __nv_bfloat16 *v_src = qkv_in +
                                 static_cast<size_t>(row) * qkv_stride +
                                 (h_q_l + h_kv_l + h_kv) * 128;
    float k0 = __bfloat162float(__ldg(k_src + i));
    float k1 = __bfloat162float(__ldg(k_src + i + 64));
    apply_d128_norm_neox_rope_pair(k0, k1, k_norm_w, i, pos, eps, rope_theta);
    const size_t dst_off = (static_cast<size_t>(row) * h_kv_l + h_kv) * 128;
    k_out[dst_off + i] = __float2bfloat16(k0);
    k_out[dst_off + i + 64] = __float2bfloat16(k1);
    v_out[dst_off + i] = __ldg(v_src + i);
    v_out[dst_off + i + 64] = __ldg(v_src + i + 64);
  }
}

__global__ void dflash2_selector_merge_topk_kernel(
    const LocalTopKPacket *__restrict__ pkt_rank0,
    const LocalTopKPacket *__restrict__ pkt_rank1, int32_t top_k,
    float output_multiplier, int32_t *__restrict__ cand_ids_out,
    float *__restrict__ unary_logits_out) {
  if (threadIdx.x != 0)
    return;
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const LocalTopKPacket &p0 = pkt_rank0[row];
  int32_t *dst_ids = cand_ids_out + static_cast<size_t>(row) * top_k;
  float *dst_vals = unary_logits_out + static_cast<size_t>(row) * top_k;

  if (pkt_rank1 == nullptr) {
    for (int32_t k = 0; k < top_k; ++k) {
      dst_ids[k] = p0.topk_ids[k];
      dst_vals[k] = p0.topk_logits[k] * output_multiplier;
    }
    return;
  }

  const LocalTopKPacket &p1 = pkt_rank1[row];
  int32_t i0 = 0;
  int32_t i1 = 0;
  for (int32_t k = 0; k < top_k; ++k) {
    const bool v0_ok = (i0 < kTp2TopK && p0.topk_ids[i0] >= 0);
    const bool v1_ok = (i1 < kTp2TopK && p1.topk_ids[i1] >= 0);
    bool take0 = false;
    if (v0_ok && v1_ok) {
      const float l0 = p0.topk_logits[i0];
      const float l1 = p1.topk_logits[i1];
      take0 = (l0 > l1) || (l0 == l1 && p0.topk_ids[i0] < p1.topk_ids[i1]);
    } else {
      take0 = v0_ok;
    }
    if (take0) {
      dst_ids[k] = p0.topk_ids[i0];
      dst_vals[k] = p0.topk_logits[i0] * output_multiplier;
      ++i0;
    } else {
      dst_ids[k] = p1.topk_ids[i1];
      dst_vals[k] = p1.topk_logits[i1] * output_multiplier;
      ++i1;
    }
  }
}

__global__ void __launch_bounds__(256, 2) dflash2_selector_score_edges_kernel(
    const int32_t *__restrict__ cand_ids,
    const float *__restrict__ unary_logits,
    const __nv_bfloat16 *__restrict__ h_sel,
    const int32_t *__restrict__ d_anchor_tokens,
    const __nv_bfloat16 *__restrict__ pred_codebook,
    const __nv_bfloat16 *__restrict__ succ_codebook, int32_t gamma,
    int32_t rank, int32_t top_k, float *__restrict__ edge_scores) {
  const int32_t e = static_cast<int32_t>(blockIdx.x);
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row = b * gamma + e;

  __shared__ alignas(16) float s_h[256];
  __shared__ float s_unary[kDFlash2MaxTopK];
  __shared__ alignas(16) float s_A[kDFlash2MaxTopK][256];
  __shared__ alignas(16) __nv_bfloat16 s_B[kDFlash2MaxTopK][256];

  if (tid < rank) {
    s_h[tid] = __bfloat162float(h_sel[static_cast<size_t>(row) * rank + tid]);
  }
  if (tid < top_k) {
    s_unary[tid] = unary_logits[static_cast<size_t>(row) * top_k + tid];
  }
  __syncthreads();

  const int32_t num_pred_rows = (e == 0) ? 1 : top_k;

  if (rank == 256) {
    const int32_t p0 = warp;
    const int32_t p1 = warp + 8;
    const int32_t c0 = warp;
    const int32_t c1 = warp + 8;

    const int32_t pid0 =
        (p0 < num_pred_rows)
            ? ((e == 0) ? d_anchor_tokens[b]
                        : cand_ids[static_cast<size_t>(row - 1) * top_k + p0])
            : -1;
    const int32_t pid1 =
        (p1 < num_pred_rows)
            ? cand_ids[static_cast<size_t>(row - 1) * top_k + p1]
            : -1;
    const int32_t cid0 =
        (c0 < top_k) ? cand_ids[static_cast<size_t>(row) * top_k + c0] : -1;
    const int32_t cid1 =
        (c1 < top_k) ? cand_ids[static_cast<size_t>(row) * top_k + c1] : -1;

    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    const uint4 up0 =
        (pid0 >= 0)
            ? ld_global_cs_v4(reinterpret_cast<const uint4 *>(
                  pred_codebook + static_cast<size_t>(pid0) * 256 + lane * 8))
            : zero_u4;
    const uint4 up1 =
        (pid1 >= 0)
            ? ld_global_cs_v4(reinterpret_cast<const uint4 *>(
                  pred_codebook + static_cast<size_t>(pid1) * 256 + lane * 8))
            : zero_u4;
    const uint4 uc0 =
        (cid0 >= 0)
            ? ld_global_cs_v4(reinterpret_cast<const uint4 *>(
                  succ_codebook + static_cast<size_t>(cid0) * 256 + lane * 8))
            : zero_u4;
    const uint4 uc1 =
        (cid1 >= 0)
            ? ld_global_cs_v4(reinterpret_cast<const uint4 *>(
                  succ_codebook + static_cast<size_t>(cid1) * 256 + lane * 8))
            : zero_u4;

    const float4 h0 = *reinterpret_cast<const float4 *>(&s_h[lane * 8 + 0]);
    const float4 h1 = *reinterpret_cast<const float4 *>(&s_h[lane * 8 + 4]);

    auto store_pred = [&](int32_t p_idx, const uint4 &uv) {
      const auto *b2 = reinterpret_cast<const __nv_bfloat162 *>(&uv);
      const float2 f0 = __bfloat1622float2(b2[0]);
      const float2 f1 = __bfloat1622float2(b2[1]);
      const float2 f2 = __bfloat1622float2(b2[2]);
      const float2 f3 = __bfloat1622float2(b2[3]);
      *reinterpret_cast<float4 *>(&s_A[p_idx][lane * 8 + 0]) =
          make_float4(f0.x * h0.x, f0.y * h0.y, f1.x * h0.z, f1.y * h0.w);
      *reinterpret_cast<float4 *>(&s_A[p_idx][lane * 8 + 4]) =
          make_float4(f2.x * h1.x, f2.y * h1.y, f3.x * h1.z, f3.y * h1.w);
    };

    if (p0 < num_pred_rows)
      store_pred(p0, up0);
    if (p1 < num_pred_rows)
      store_pred(p1, up1);
    if (c0 < top_k)
      *reinterpret_cast<uint4 *>(&s_B[c0][lane * 8]) = uc0;
    if (c1 < top_k)
      *reinterpret_cast<uint4 *>(&s_B[c1][lane * 8]) = uc1;
  } else {
    for (int32_t p = 0; p < num_pred_rows; ++p) {
      const int32_t pid =
          (e == 0) ? d_anchor_tokens[b]
                   : cand_ids[static_cast<size_t>(row - 1) * top_k + p];
      if (tid < rank) {
        const float av =
            (pid >= 0)
                ? __bfloat162float(
                      pred_codebook[static_cast<size_t>(pid) * rank + tid])
                : 0.0f;
        s_A[p][tid] = av * s_h[tid];
      }
    }
    for (int32_t c = 0; c < top_k; ++c) {
      const int32_t cid = cand_ids[static_cast<size_t>(row) * top_k + c];
      if (tid < rank) {
        s_B[c][tid] = (cid >= 0)
                          ? succ_codebook[static_cast<size_t>(cid) * rank + tid]
                          : __float2bfloat16(0.0f);
      }
    }
  }
  __syncthreads();

  const int32_t p = tid / top_k;
  const int32_t c = tid - p * top_k;
  if (p < num_pred_rows && c < top_k) {
    float dot = 0.0f;
    if (rank == 256) {
#pragma unroll 4
      for (int32_t r = 0; r < 256; r += 8) {
        const float4 a0 = *reinterpret_cast<const float4 *>(&s_A[p][r + 0]);
        const float4 a1 = *reinterpret_cast<const float4 *>(&s_A[p][r + 4]);
        const uint4 bv = *reinterpret_cast<const uint4 *>(&s_B[c][r]);
        const auto *b2 = reinterpret_cast<const __nv_bfloat162 *>(&bv);
        const float2 bf0 = __bfloat1622float2(b2[0]);
        const float2 bf1 = __bfloat1622float2(b2[1]);
        const float2 bf2 = __bfloat1622float2(b2[2]);
        const float2 bf3 = __bfloat1622float2(b2[3]);
        dot = fmaf(a0.x, bf0.x, dot);
        dot = fmaf(a0.y, bf0.y, dot);
        dot = fmaf(a0.z, bf1.x, dot);
        dot = fmaf(a0.w, bf1.y, dot);
        dot = fmaf(a1.x, bf2.x, dot);
        dot = fmaf(a1.y, bf2.y, dot);
        dot = fmaf(a1.z, bf3.x, dot);
        dot = fmaf(a1.w, bf3.y, dot);
      }
    } else {
      for (int32_t r = 0; r < rank; ++r) {
        dot = fmaf(s_A[p][r], __bfloat162float(s_B[c][r]), dot);
      }
    }
    edge_scores[(static_cast<size_t>(row) * top_k + p) * top_k + c] =
        s_unary[c] + dot;
  }
}

__global__ void dflash2_selector_walk_kernel(
    const float *__restrict__ edge_scores, const int32_t *__restrict__ cand_ids,
    const float *__restrict__ d_rand_u,
    const float *__restrict__ d_temperatures, int32_t gamma, int32_t top_k,
    float temperature, int32_t *__restrict__ draft_tokens_out,
    float *__restrict__ draft_probs_out, float *__restrict__ q_rows_out) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const float req_temp =
      (d_temperatures != nullptr) ? d_temperatures[b] : temperature;
  const bool greedy = (req_temp <= 0.0f);
  const float inv_temp = greedy ? 1.0f : (1.0f / fmaxf(req_temp, 1e-5f));

  int32_t prev = 0;
  for (int32_t e = 0; e < gamma; ++e) {
    const int32_t row = b * gamma + e;
    const float sc =
        (lane < top_k)
            ? edge_scores[(static_cast<size_t>(row) * top_k + prev) * top_k +
                          lane]
            : -INFINITY;

    int32_t picked = 0;
    float picked_prob = 1.0f;
    float lane_q = 0.0f;

    if (greedy) {
      float best_v = sc;
      int32_t best_i = (lane < top_k) ? lane : top_k;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
          best_v = ov;
          best_i = oi;
        }
      }
      picked = best_i;
      picked_prob = 1.0f;
      lane_q = (lane == picked) ? 1.0f : 0.0f;
    } else {
      const float max_s = warp_reduce_max_f32(sc);
      const float ex = (lane < top_k) ? __expf((sc - max_s) * inv_temp) : 0.0f;
      const float sum_ex = warp_reduce_sum_f32(ex);
      const float p = (sum_ex > 0.0f) ? (ex / sum_ex) : 0.0f;

      float cdf = p;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const float prev_c = __shfl_up_sync(0xFFFFFFFFu, cdf, off);
        if (lane >= off) {
          cdf += prev_c;
        }
      }
      const float u = (d_rand_u != nullptr) ? d_rand_u[row] : 0.5f;
      const unsigned mask =
          __ballot_sync(0xFFFFFFFFu, (lane < top_k) && (u >= cdf));
      picked = min(__popc(mask), top_k - 1);
      picked_prob = __shfl_sync(0xFFFFFFFFu, p, picked);
      lane_q = p;
    }

    if (q_rows_out != nullptr && lane < top_k) {
      q_rows_out[static_cast<size_t>(row) * top_k + lane] = lane_q;
    }
    if (lane == 0) {
      draft_tokens_out[row] =
          cand_ids[static_cast<size_t>(row) * top_k + picked];
      draft_probs_out[row] = picked_prob;
    }
    prev = picked;
  }
}

} // namespace

Status launch_qwen4_init_hc(const __nv_bfloat16 *embed_bf16,
                            __nv_bfloat16 *x_hc, int32_t num_tokens,
                            int32_t hidden_size, cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  qwen4_init_hc_kernel<<<num_tokens, 256, 0, stream>>>(embed_bf16, x_hc,
                                                       hidden_size);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_mhc_pre_mix(__nv_bfloat16 *x_hc_inout,
                          const __nv_bfloat16 *mix_up,
                          const __nv_bfloat16 *hc_normed,
                          const __nv_bfloat16 *block_inject_w,
                          __nv_bfloat16 *sub_in_out, float *alpha_inj_out,
                          int32_t num_tokens, int32_t hidden_size,
                          cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  if ((hidden_size % 8) != 0)
    return Status::error(-1, "mHC hidden_size must be a multiple of 8");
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
  if ((hidden_size % 8) != 0)
    return Status::error(-1, "mHC hidden_size must be a multiple of 8");
  mhc_post_inject_kernel<<<num_tokens, 256, 0, stream>>>(
      x_hc_inout, sub_out, peer_out, shared_out, shared_gate_logit, alpha_inj,
      hidden_size);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_qwen4_ple_gate_conv_bf16(
    __nv_bfloat16 *x_hc, const __nv_bfloat16 *k_bf16,
    const __nv_bfloat16 *v_bf16, const __nv_bfloat16 *norm_key_w,
    const __nv_bfloat16 *norm_query_w, const __nv_bfloat16 *norm_conv_w,
    const __nv_bfloat16 *conv1d_w, __nv_bfloat16 *gv_bf16,
    __nv_bfloat16 *gv_normed, __nv_bfloat16 *ple_conv_state, int32_t num_tokens,
    float eps, bool update_conv_state, cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  qwen4_ple_gate_and_norm_kernel<<<num_tokens, 1024, 0, stream>>>(
      x_hc, k_bf16, v_bf16, norm_key_w, norm_query_w, norm_conv_w, gv_bf16,
      gv_normed, eps);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  qwen4_ple_dilated_conv_add_kernel<<<32, 256, 0, stream>>>(
      x_hc, gv_bf16, gv_normed, conv1d_w, ple_conv_state, num_tokens,
      update_conv_state);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_qwen4_ple_commit_conv_state(const __nv_bfloat16 *gv_normed,
                                          __nv_bfloat16 *ple_conv_state,
                                          const int32_t *d_num_accept,
                                          int32_t static_steps,
                                          cudaStream_t stream) {
  qwen4_ple_commit_conv_state_kernel<<<32, 256, 0, stream>>>(
      gv_normed, ple_conv_state, d_num_accept, static_steps);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_qwen4_select_row(const __nv_bfloat16 *src, __nv_bfloat16 *dst,
                               const int32_t *d_num_accept, int32_t static_row,
                               int32_t row_elems, cudaStream_t stream) {
  const int32_t vec_n = row_elems >> 3;
  qwen4_select_row_kernel<<<(vec_n + 255) / 256, 256, 0, stream>>>(
      src, dst, d_num_accept, static_row, row_elems);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_qwen4_uva_draft_prep(const Qwen4UvaDraftPrepArgs &a,
                                   cudaStream_t stream) {
  if (a.slots.batch_size <= 0)
    return Status::ok();
  qwen4_uva_draft_prep_kernel<<<a.slots.batch_size, 256, 0, stream>>>(
      a.d_embed_uva, a.vocab_size, a.hidden_size, a.d_sampled_tokens,
      a.d_draft_tokens, a.draft_embed_dev, a.verify_embed_dev, a.d_kv_lens,
      a.d_pos_ids, a.d_slot_mapping, a.slots, a.draft_step, a.K, a.W,
      a.advance_state);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_qwen4_pack_mtp_catchup(const __nv_bfloat16 *embed_verify,
                                     const __nv_bfloat16 *hc_verify,
                                     __nv_bfloat16 *embed_packed,
                                     __nv_bfloat16 *hc_packed, int32_t B,
                                     int32_t K, int32_t W, int32_t H,
                                     int32_t hc_dim, cudaStream_t stream) {
  const int32_t total = B * K;
  if (total <= 0)
    return Status::ok();
  qwen4_pack_mtp_catchup_kernel<<<total, 256, 0, stream>>>(
      embed_verify, hc_verify, embed_packed, hc_packed, B, K, W, H, hc_dim);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_dflash2_pack_aux_tap(const __nv_bfloat16 *src,
                                   __nv_bfloat16 *dst_concat,
                                   int32_t num_tokens, int32_t tap_idx,
                                   int32_t num_taps, int32_t hidden_size,
                                   cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  if ((hidden_size % 8) != 0 || tap_idx < 0 || tap_idx >= num_taps) {
    return Status::error(-1, "Invalid dflash2_pack_aux_tap dimensions");
  }
  dflash2_pack_aux_tap_kernel<<<num_tokens, 256, 0, stream>>>(
      src, dst_concat, tap_idx, num_taps, hidden_size);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_dflash2_prepare_block_embeds(
    const __nv_bfloat16 *embed_table_uva, const int32_t *d_anchor_tokens,
    int32_t mask_token_id, int32_t batch_size, int32_t block_size,
    int32_t hidden_size, __nv_bfloat16 *out_embeds, cudaStream_t stream) {
  if (batch_size <= 0 || block_size <= 0)
    return Status::ok();
  if ((hidden_size % 8) != 0) {
    return Status::error(-1,
                         "dflash2_prepare_block_embeds requires H % 8 == 0");
  }
  dflash2_prepare_block_embeds_kernel<<<batch_size * block_size, 256, 0,
                                        stream>>>(
      embed_table_uva, d_anchor_tokens, mask_token_id, block_size, hidden_size,
      out_embeds);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_dflash2_context_kv_write(const DFlash2ContextKvWriteArgs &a,
                                       cudaStream_t stream) {
  if (a.num_tokens <= 0)
    return Status::ok();
  if (a.head_dim != 128 || a.ring_cap <= 0 ||
      (a.ring_cap & (a.ring_cap - 1)) != 0 || a.h_kv_l <= 0) {
    return Status::invalid_arg("dflash2_context_kv_write requires D=128 and "
                               "power-of-two ring_cap");
  }
  dim3 grid(static_cast<unsigned>(a.num_tokens),
            static_cast<unsigned>(a.h_kv_l));
  dflash2_context_kv_write_kernel<<<grid, 64, 0, stream>>>(
      a.kv_in, a.k_norm_w, a.k_ring, a.v_ring, a.h_kv_l, a.ring_cap,
      a.pos_start_host, a.d_pos_start, a.d_num_valid, a.eps, a.rope_theta);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status
launch_dflash2_context_kv_write_batch(const DFlash2ContextKvWriteBatchArgs &a,
                                      cudaStream_t stream) {
  if (a.batch_size <= 0 || a.stride_tokens <= 0)
    return Status::ok();
  if (a.head_dim != 128 || a.ring_cap <= 0 ||
      (a.ring_cap & (a.ring_cap - 1)) != 0 || a.h_kv_l <= 0) {
    return Status::invalid_arg("dflash2_context_kv_write_batch requires D=128 "
                               "and power-of-two ring_cap");
  }
  dim3 grid(static_cast<unsigned>(a.batch_size * a.stride_tokens),
            static_cast<unsigned>(a.h_kv_l));
  dflash2_context_kv_write_batch_kernel<<<grid, 64, 0, stream>>>(
      a.kv_in, a.k_norm_w, a.d_k_rings, a.d_v_rings, a.d_pos_starts,
      a.d_num_valid, a.stride_tokens, a.h_kv_l, a.ring_cap, a.eps,
      a.rope_theta);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_dflash2_qk_norm_rope(const DFlash2QkNormRopeArgs &a,
                                   cudaStream_t stream) {
  if (a.batch_size <= 0 || a.block_size <= 0)
    return Status::ok();
  if (a.head_dim != 128 || a.h_q_l <= 0 || a.h_kv_l <= 0) {
    return Status::invalid_arg("dflash2_qk_norm_rope requires head_dim == 128");
  }
  dim3 grid(static_cast<unsigned>(a.batch_size * a.block_size),
            static_cast<unsigned>(a.h_q_l + a.h_kv_l));
  dflash2_qk_norm_rope_kernel<<<grid, 64, 0, stream>>>(
      a.qkv_in, a.q_norm_w, a.k_norm_w, a.d_prefix_lens, a.block_size, a.h_q_l,
      a.h_kv_l, a.eps, a.rope_theta, a.q_out, a.k_out, a.v_out);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_dflash2_selector_merge_score_walk(const DFlash2SelectorArgs &a,
                                                cudaStream_t stream) {
  if (a.batch_size <= 0 || a.gamma <= 0)
    return Status::ok();
  if (a.ws == nullptr || a.top_k <= 0 || a.top_k > kDFlash2MaxTopK ||
      a.selector_rank <= 0 || a.selector_rank > 256) {
    return Status::invalid_arg("Invalid dflash2_selector configuration");
  }

  dflash2_selector_merge_topk_kernel<<<a.batch_size * a.gamma, 32, 0, stream>>>(
      a.pkt_rank0, a.pkt_rank1, a.top_k, a.output_multiplier, a.ws->cand_ids,
      a.ws->unary_logits);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  dim3 grid_score(static_cast<unsigned>(a.gamma),
                  static_cast<unsigned>(a.batch_size));
  dflash2_selector_score_edges_kernel<<<grid_score, 256, 0, stream>>>(
      a.ws->cand_ids, a.ws->unary_logits, a.h_sel, a.d_anchor_tokens,
      a.predecessor_codebook, a.successor_codebook, a.gamma, a.selector_rank,
      a.top_k, a.ws->edge_scores);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  dflash2_selector_walk_kernel<<<a.batch_size, 32, 0, stream>>>(
      a.ws->edge_scores, a.ws->cand_ids, a.d_rand_u, a.d_temperatures, a.gamma,
      a.top_k, a.temperature, a.draft_tokens_out, a.draft_probs_out,
      a.ws->q_rows);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

} // namespace edgeng::models::qwen4_moe
