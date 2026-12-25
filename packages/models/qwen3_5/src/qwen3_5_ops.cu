#include "edgeng/models/qwen3_5/qwen3_5_ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/sampling.h"

namespace edgeng::models::qwen3_5 {

namespace {

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + __expf(-x));
}

__global__ void embed_lookup_uva_kernel(const __nv_bfloat16 *__restrict__ emb,
                                        const int32_t *__restrict__ token_ids,
                                        __nv_bfloat16 *__restrict__ out,
                                        int32_t H, int32_t V) {
  const int32_t tok_idx = static_cast<int32_t>(blockIdx.x);
  int32_t tok = token_ids[tok_idx];
  if (tok < 0)
    tok = 0;
  if (tok >= V)
    tok = V - 1;
  const int32_t vec8 = H >> 3;
  const auto *src =
      reinterpret_cast<const uint4 *>(emb + static_cast<size_t>(tok) * H);
  auto *dst = reinterpret_cast<uint4 *>(out + static_cast<size_t>(tok_idx) * H);
  for (int32_t i = threadIdx.x; i < vec8; i += blockDim.x) {
    dst[i] = src[i];
  }
}

__global__ void residual_add_bf16_kernel(__nv_bfloat16 *__restrict__ dst,
                                         const __nv_bfloat16 *__restrict__ src,
                                         size_t num_bf162) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_bf162)
    return;
  auto *d2 = reinterpret_cast<__nv_bfloat162 *>(dst);
  const auto *s2 = reinterpret_cast<const __nv_bfloat162 *>(src);
  d2[idx] = __hadd2(d2[idx], s2[idx]);
}

__global__ void swiglu_bf16_kernel(const __nv_bfloat16 *__restrict__ gate_up,
                                   __nv_bfloat16 *__restrict__ out,
                                   int32_t inter) {
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t col = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                      static_cast<int32_t>(threadIdx.x);
  if (col >= inter)
    return;
  const size_t base = static_cast<size_t>(tok) * (2 * inter);
  const float g = __bfloat162float(gate_up[base + col]);
  const float u = __bfloat162float(gate_up[base + inter + col]);
  out[static_cast<size_t>(tok) * inter + col] =
      __float2bfloat16(silu_f32(g) * u);
}

__global__ void
mtp_concat_rmsnorm_kernel(const __nv_bfloat16 *__restrict__ emb,
                          const __nv_bfloat16 *__restrict__ hid,
                          const __nv_bfloat16 *__restrict__ emb_w,
                          const __nv_bfloat16 *__restrict__ hid_w,
                          __nv_bfloat16 *__restrict__ out_2h, int32_t H,
                          float eps, float weight_offset) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const bool is_hid = (blockIdx.y == 1);
  const __nv_bfloat16 *src =
      (is_hid ? hid : emb) + static_cast<size_t>(tok) * H;
  const __nv_bfloat16 *nw = is_hid ? hid_w : emb_w;
  __nv_bfloat16 *dst =
      out_2h + static_cast<size_t>(tok) * (2 * H) + (is_hid ? H : 0);

  const int32_t vec8 = H >> 3;
  const auto *src_v = reinterpret_cast<const uint4 *>(src);
  const auto *w_v = reinterpret_cast<const uint4 *>(nw);
  auto *dst_v = reinterpret_cast<uint4 *>(dst);

  float sq = 0.0f;
  for (int32_t i = threadIdx.x; i < vec8; i += blockDim.x) {
    const uint4 v = src_v[i];
    const auto *b = reinterpret_cast<const __nv_bfloat16 *>(&v);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float fv = __bfloat162float(b[k]);
      sq = fmaf(fv, fv, sq);
    }
  }

  __shared__ float s_red[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, offset);
  }
  if (lane == 0)
    s_red[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0f;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    if (lane == 0)
      s_red[0] = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();

  const float inv_rms = s_red[0];
  for (int32_t i = threadIdx.x; i < vec8; i += blockDim.x) {
    const uint4 v = src_v[i];
    const uint4 w = w_v[i];
    const auto *b = reinterpret_cast<const __nv_bfloat16 *>(&v);
    const auto *wb = reinterpret_cast<const __nv_bfloat16 *>(&w);
    uint4 o;
    auto *ob = reinterpret_cast<__nv_bfloat16 *>(&o);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float y = __bfloat162float(b[k]) * inv_rms *
                      (__bfloat162float(wb[k]) + weight_offset);
      ob[k] = __float2bfloat16(y);
    }
    dst_v[i] = o;
  }
}

__global__ void select_row_bf16_kernel(const __nv_bfloat16 *__restrict__ src,
                                       const int32_t *__restrict__ d_row_idx,
                                       __nv_bfloat16 *__restrict__ dst,
                                       int32_t H) {
  const int32_t row = *d_row_idx;
  const int32_t vec8 = H >> 3;
  const auto *s =
      reinterpret_cast<const uint4 *>(src + static_cast<size_t>(row) * H);
  auto *d = reinterpret_cast<uint4 *>(dst);
  for (int32_t i = threadIdx.x; i < vec8; i += blockDim.x) {
    d[i] = s[i];
  }
}

__global__ void
compute_accept_minus1_kernel(const int32_t *__restrict__ d_num_accept,
                             int32_t *__restrict__ d_out, int32_t batch_size) {
  const int32_t i = static_cast<int32_t>(threadIdx.x);
  if (i < batch_size) {
    const int32_t n = d_num_accept[i];
    d_out[i] = (n > 1) ? (n - 1) : 0;
  }
}

__global__ void
fill_empty_topk_packets_kernel(kernels::LocalTopKPacket *__restrict__ pkts,
                               int32_t num_pkts) {
  const int32_t p = static_cast<int32_t>(blockIdx.x);
  if (p >= num_pkts)
    return;
  if (threadIdx.x == 0) {
    pkts[p].log_sum_exp = -1e30f;
    pkts[p].max_logit = -1e30f;
  }
  if (threadIdx.x < kernels::kTp2TopK) {
    pkts[p].topk_logits[threadIdx.x] = -1e30f;
    pkts[p].topk_ids[threadIdx.x] = -1;
  }
}

__global__ void gather_strided_i32_kernel(const int32_t *__restrict__ src,
                                          int32_t *__restrict__ dst,
                                          int32_t batch_size,
                                          int32_t src_stride, int32_t offset,
                                          int32_t count) {
  const int32_t idx = static_cast<int32_t>(threadIdx.x);
  if (idx >= batch_size * count)
    return;
  const int32_t b = idx / count;
  const int32_t j = idx - b * count;
  dst[idx] = src[b * src_stride + offset + j];
}

__global__ void gather_slot_rows_bf16_kernel(Qwen35RowPtrPack src_ptrs,
                                             __nv_bfloat16 *__restrict__ dst,
                                             int32_t H) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t vec8 = H >> 3;
  const auto *s = reinterpret_cast<const uint4 *>(src_ptrs.ptrs[b]);
  auto *d = reinterpret_cast<uint4 *>(dst + static_cast<size_t>(b) * H);
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < vec8;
       i += static_cast<int32_t>(blockDim.x)) {
    d[i] = s[i];
  }
}

__global__ void gather_strided_rows_bf16_kernel(
    const __nv_bfloat16 *__restrict__ src, __nv_bfloat16 *__restrict__ dst,
    int32_t src_stride_rows, int32_t count_per_slot, int32_t H) {
  const int32_t out_row = static_cast<int32_t>(blockIdx.x);
  const int32_t b = out_row / count_per_slot;
  const int32_t j = out_row - b * count_per_slot;
  const int32_t src_row = b * src_stride_rows + j;
  const int32_t vec8 = H >> 3;
  const auto *s =
      reinterpret_cast<const uint4 *>(src + static_cast<size_t>(src_row) * H);
  auto *d = reinterpret_cast<uint4 *>(dst + static_cast<size_t>(out_row) * H);
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < vec8;
       i += static_cast<int32_t>(blockDim.x)) {
    d[i] = s[i];
  }
}

} // namespace

Status launch_embed_lookup_uva(const __nv_bfloat16 *embed_uva,
                               const int32_t *d_token_ids,
                               __nv_bfloat16 *out_bf16, int32_t num_tokens,
                               int32_t hidden_size, int32_t vocab_size,
                               cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  if (!embed_uva || !d_token_ids || !out_bf16 || (hidden_size % 8) != 0) {
    return Status::error(-1, "Invalid args for launch_embed_lookup_uva");
  }
  embed_lookup_uva_kernel<<<num_tokens, 256, 0, stream>>>(
      embed_uva, d_token_ids, out_bf16, hidden_size, vocab_size);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_residual_add_bf16(__nv_bfloat16 *dst_inout,
                                const __nv_bfloat16 *src, int32_t num_tokens,
                                int32_t hidden_size, cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  const size_t n2 = (static_cast<size_t>(num_tokens) * hidden_size) >> 1;
  const int32_t blocks = static_cast<int32_t>((n2 + 255) / 256);
  residual_add_bf16_kernel<<<blocks, 256, 0, stream>>>(dst_inout, src, n2);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_swiglu_bf16(const __nv_bfloat16 *gate_up, __nv_bfloat16 *out,
                          int32_t num_tokens, int32_t inter,
                          cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  dim3 grid(static_cast<unsigned int>((inter + 255) / 256),
            static_cast<unsigned int>(num_tokens));
  swiglu_bf16_kernel<<<grid, 256, 0, stream>>>(gate_up, out, inter);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_mtp_concat_rmsnorm(const __nv_bfloat16 *emb_bf16,
                                 const __nv_bfloat16 *hid_bf16,
                                 const __nv_bfloat16 *emb_norm_w,
                                 const __nv_bfloat16 *hid_norm_w,
                                 __nv_bfloat16 *out_2h_bf16, int32_t num_tokens,
                                 int32_t hidden_size, float eps,
                                 float weight_offset, cudaStream_t stream) {
  if (num_tokens <= 0)
    return Status::ok();
  if (!emb_bf16 || !hid_bf16 || !emb_norm_w || !hid_norm_w || !out_2h_bf16 ||
      (hidden_size % 8) != 0) {
    return Status::error(-1, "Invalid args for launch_mtp_concat_rmsnorm");
  }
  dim3 grid(static_cast<unsigned int>(num_tokens), 2);
  mtp_concat_rmsnorm_kernel<<<grid, 256, 0, stream>>>(
      emb_bf16, hid_bf16, emb_norm_w, hid_norm_w, out_2h_bf16, hidden_size, eps,
      weight_offset);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_select_row_bf16(const __nv_bfloat16 *src,
                              const int32_t *d_row_idx, __nv_bfloat16 *dst,
                              int32_t hidden_size, cudaStream_t stream) {
  if (!src || !d_row_idx || !dst || (hidden_size % 8) != 0) {
    return Status::error(-1, "Invalid args for launch_select_row_bf16");
  }
  select_row_bf16_kernel<<<1, 256, 0, stream>>>(src, d_row_idx, dst,
                                                hidden_size);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_compute_accept_minus1(const int32_t *d_num_accept,
                                    int32_t *d_accept_minus1,
                                    int32_t batch_size, cudaStream_t stream) {
  if (batch_size <= 0)
    return Status::ok();
  compute_accept_minus1_kernel<<<1, 32, 0, stream>>>(
      d_num_accept, d_accept_minus1, batch_size);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_fill_empty_topk_packets(void *d_pkts, int32_t num_pkts,
                                      cudaStream_t stream) {
  if (num_pkts <= 0)
    return Status::ok();
  fill_empty_topk_packets_kernel<<<num_pkts, 32, 0, stream>>>(
      static_cast<kernels::LocalTopKPacket *>(d_pkts), num_pkts);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_gather_strided_i32(const int32_t *src, int32_t *dst,
                                 int32_t batch_size, int32_t src_stride,
                                 int32_t offset, int32_t count,
                                 cudaStream_t stream) {
  const int32_t total = batch_size * count;
  if (total <= 0)
    return Status::ok();
  if (!src || !dst || total > 32) {
    return Status::error(-1, "Invalid args for launch_gather_strided_i32");
  }
  gather_strided_i32_kernel<<<1, 32, 0, stream>>>(src, dst, batch_size,
                                                  src_stride, offset, count);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_gather_slot_rows_bf16(const Qwen35RowPtrPack &src_ptrs,
                                    int32_t batch_size, __nv_bfloat16 *dst,
                                    int32_t hidden_size, cudaStream_t stream) {
  if (batch_size <= 0)
    return Status::ok();
  if (batch_size > 4 || !dst || (hidden_size % 8) != 0) {
    return Status::error(-1, "Invalid args for launch_gather_slot_rows_bf16");
  }
  gather_slot_rows_bf16_kernel<<<batch_size, 256, 0, stream>>>(src_ptrs, dst,
                                                               hidden_size);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_gather_strided_rows_bf16(const __nv_bfloat16 *src,
                                       __nv_bfloat16 *dst, int32_t batch_size,
                                       int32_t src_stride_rows,
                                       int32_t count_per_slot,
                                       int32_t hidden_size,
                                       cudaStream_t stream) {
  const int32_t total = batch_size * count_per_slot;
  if (total <= 0)
    return Status::ok();
  if (!src || !dst || (hidden_size % 8) != 0) {
    return Status::error(-1,
                         "Invalid args for launch_gather_strided_rows_bf16");
  }
  gather_strided_rows_bf16_kernel<<<total, 256, 0, stream>>>(
      src, dst, src_stride_rows, count_per_slot, hidden_size);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

} // namespace edgeng::models::qwen3_5
