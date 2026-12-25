#include "edgeng/models/qwen3_5/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/common/host_utils.h"
#include "edgeng/kernels/dispatch.h"

namespace edgeng::models::qwen3_5 {

namespace {

template <typename KernelsT> class StagingLoader {
public:
  using LinearWeight = typename KernelsT::LinearWeight;

  StagingLoader(const KernelsT &kops, int device_id, StaticArena &arena,
                cudaStream_t stream)
      : kops_(kops), device_id_(device_id), arena_(arena), stream_(stream) {}

  Status init(size_t max_bf16_elems, size_t max_fp8_bytes,
              size_t max_nvfp4_w_bytes, size_t max_nvfp4_s_bytes) {
    EDGENG_TRY(d_bf16_stage_.allocate(device_id_, max_bf16_elems));
    EDGENG_TRY(d_fp8_stage_.allocate(device_id_, max_fp8_bytes));
    EDGENG_TRY(d_nvfp4_w_stage_.allocate(device_id_, max_nvfp4_w_bytes));
    EDGENG_TRY(d_nvfp4_s_stage_.allocate(device_id_, max_nvfp4_s_bytes));
    const size_t pin_bytes = std::max(
        {max_bf16_elems * sizeof(uint16_t), max_fp8_bytes, max_nvfp4_w_bytes});
    EDGENG_TRY(h_pin_stage_.allocate(pin_bytes));
    EDGENG_TRY(h_pin_scale_stage_.allocate(max_nvfp4_s_bytes));
    return Status::ok();
  }

  // Copies `bytes` from unpinned host memory (mmap or std::vector) to `dst_dev`
  // via pinned bounce buffer for full PCIe DMA throughput.
  Status copy_h2d_pinned(void *dst_dev, const void *src_host, size_t bytes) {
    if (bytes == 0)
      return Status::ok();
    if (bytes <= h_pin_stage_.size()) {
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream_));
      std::memcpy(h_pin_stage_.data(), src_host, bytes);
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(dst_dev, h_pin_stage_.data(), bytes,
                                        cudaMemcpyHostToDevice, stream_));
      return Status::ok();
    }
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(dst_dev, src_host, bytes,
                                      cudaMemcpyHostToDevice, stream_));
    return Status::ok();
  }

  Status copy_h2d_scale_pinned(void *dst_dev, const void *src_host,
                               size_t bytes) {
    if (bytes == 0)
      return Status::ok();
    if (bytes <= h_pin_scale_stage_.size()) {
      std::memcpy(h_pin_scale_stage_.data(), src_host, bytes);
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(dst_dev, h_pin_scale_stage_.data(),
                                        bytes, cudaMemcpyHostToDevice,
                                        stream_));
      return Status::ok();
    }
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(dst_dev, src_host, bytes,
                                      cudaMemcpyHostToDevice, stream_));
    return Status::ok();
  }

  Status copy_bf16_to_arena(const void *host_src, size_t num_elems,
                            __nv_bfloat16 *&out_ptr) {
    out_ptr = arena_.alloc<__nv_bfloat16>(num_elems);
    if (!out_ptr)
      return Status::oom("Qwen3.5 weight arena OOM (BF16)");
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(out_ptr, host_src,
                                      num_elems * sizeof(__nv_bfloat16),
                                      cudaMemcpyHostToDevice, stream_));
    return Status::ok();
  }

  Status copy_f32_to_arena(const float *host_src, size_t num_elems,
                           float *&out_ptr) {
    out_ptr = arena_.alloc<float>(num_elems);
    if (!out_ptr)
      return Status::oom("Qwen3.5 weight arena OOM (F32)");
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(out_ptr, host_src,
                                      num_elems * sizeof(float),
                                      cudaMemcpyHostToDevice, stream_));
    return Status::ok();
  }

  Status load_bf16_tensor(const SafetensorsArchive &arch,
                          const std::string &name, size_t expected_elems,
                          __nv_bfloat16 *&out_ptr) {
    const SafetensorInfo *t = arch.find(name);
    if (!t || t->dtype != DType::BF16 ||
        static_cast<size_t>(t->numel()) != expected_elems) {
      return Status::error(-1, "Missing or mismatched BF16 tensor: " + name);
    }
    return copy_bf16_to_arena(t->data, expected_elems, out_ptr);
  }

  Status alloc_linear(int32_t N, int32_t K, LinearWeight &out) {
    const auto fp = kops_.weight_footprint(N, K);
    void *w_data = arena_.allocate(fp.data_bytes);
    void *w_scales = arena_.allocate(fp.scale_bytes);
    if (!w_data || !w_scales) {
      return Status::oom("Qwen3.5 weight arena OOM (quantized linear)");
    }
    out = kops_.bind_weight(N, K, w_data, w_scales);
    return Status::ok();
  }

  Status quantize_bf16_rows_into(const uint16_t *host_bf16, int32_t dst_row0,
                                 int32_t num_rows, int32_t K,
                                 LinearWeight &dst) {
    const int32_t max_rows =
        std::max<int32_t>(1, static_cast<int32_t>(d_bf16_stage_.size() / K));
    for (int32_t r = 0; r < num_rows; r += max_rows) {
      const int32_t chunk = std::min(max_rows, num_rows - r);
      const size_t elems = static_cast<size_t>(chunk) * K;
      EDGENG_TRY(copy_h2d_pinned(d_bf16_stage_.data(),
                                 host_bf16 + static_cast<size_t>(r) * K,
                                 elems * sizeof(uint16_t)));
      EDGENG_TRY(kops_.quantize_weight_rows(d_bf16_stage_.data(), dst,
                                            dst_row0 + r, chunk, stream_));
    }
    return Status::ok();
  }

  Status quantize_fp8_rows_into(const uint8_t *host_fp8, float w_scale,
                                int32_t dst_row0, int32_t num_rows, int32_t K,
                                LinearWeight &dst) {
    const int32_t max_rows =
        std::max<int32_t>(1, static_cast<int32_t>(d_fp8_stage_.size() / K));
    for (int32_t r = 0; r < num_rows; r += max_rows) {
      const int32_t chunk = std::min(max_rows, num_rows - r);
      const size_t bytes = static_cast<size_t>(chunk) * K;
      EDGENG_TRY(copy_h2d_pinned(d_fp8_stage_.data(),
                                 host_fp8 + static_cast<size_t>(r) * K, bytes));
      EDGENG_TRY(kops_.quantize_fp8_weight_rows(
          d_fp8_stage_.data(), w_scale, dst, dst_row0 + r, chunk, stream_));
    }
    return Status::ok();
  }

  static Status read_f32_scalar(const SafetensorsArchive &arch,
                                const std::string &name, float &out) {
    const SafetensorInfo *t = arch.find(name);
    if (!t || t->nbytes < sizeof(float)) {
      return Status::error(-1, "Missing F32 scale tensor: " + name);
    }
    if (t->dtype == DType::FP32) {
      std::memcpy(&out, t->data, sizeof(float));
      return Status::ok();
    }
    if (t->dtype == DType::BF16) {
      uint16_t bits = 0;
      std::memcpy(&bits, t->data, sizeof(uint16_t));
      out = bf16_bits_to_f32(bits);
      return Status::ok();
    }
    return Status::error(-1, "Unsupported scale dtype for: " + name);
  }

  // Loads a slice of rows [src_row0 .. src_row0 + num_rows) from an FP8 or BF16
  // tensor into dst[dst_row0 .. dst_row0 + num_rows).
  Status load_tensor_rows_into(const SafetensorsArchive &arch,
                               const std::string &base_name, int32_t expected_N,
                               int32_t K, int32_t src_row0, int32_t num_rows,
                               int32_t dst_row0, LinearWeight &dst) {
    const SafetensorInfo *t = arch.find(base_name + ".weight");
    if (!t || t->shape.size() != 2 || t->shape[0] != expected_N ||
        t->shape[1] != K) {
      return Status::error(-1, "Missing or shape mismatch: " + base_name +
                                   ".weight");
    }
    if (t->dtype == DType::FP8_E4M3) {
      float ws = 1.0f;
      EDGENG_TRY(read_f32_scalar(arch, base_name + ".weight_scale", ws));
      return quantize_fp8_rows_into(t->data + static_cast<size_t>(src_row0) * K,
                                    ws, dst_row0, num_rows, K, dst);
    }
    if (t->dtype == DType::BF16) {
      const auto *src = reinterpret_cast<const uint16_t *>(t->data);
      return quantize_bf16_rows_into(src + static_cast<size_t>(src_row0) * K,
                                     dst_row0, num_rows, K, dst);
    }
    return Status::error(-1, "Unsupported linear weight dtype: " + base_name);
  }

  // Loads a column-parallel slice [N, col_start .. col_start + K_local) from an
  // FP8 or BF16 [N, K_full] tensor into `out`.
  Status load_linear_col_shard(const SafetensorsArchive &arch,
                               const std::string &base_name, int32_t N,
                               int32_t K_full, int32_t col_start,
                               int32_t K_local, LinearWeight &out) {
    const SafetensorInfo *t = arch.find(base_name + ".weight");
    if (!t || t->shape.size() != 2 || t->shape[0] != N ||
        t->shape[1] != K_full) {
      return Status::error(-1,
                           "Missing or shape mismatch col-shard: " + base_name);
    }
    EDGENG_TRY(alloc_linear(N, K_local, out));
    if (t->dtype == DType::FP8_E4M3) {
      float ws = 1.0f;
      EDGENG_TRY(read_f32_scalar(arch, base_name + ".weight_scale", ws));
      host_u8_scratch_.resize(static_cast<size_t>(N) * K_local);
      for (int32_t r = 0; r < N; ++r) {
        std::memcpy(host_u8_scratch_.data() + static_cast<size_t>(r) * K_local,
                    t->data + static_cast<size_t>(r) * K_full + col_start,
                    static_cast<size_t>(K_local));
      }
      EDGENG_TRY(quantize_fp8_rows_into(host_u8_scratch_.data(), ws, 0, N,
                                        K_local, out));
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream_));
      return Status::ok();
    }
    if (t->dtype == DType::BF16) {
      const auto *src = reinterpret_cast<const uint16_t *>(t->data);
      host_u16_scratch_.resize(static_cast<size_t>(N) * K_local);
      for (int32_t r = 0; r < N; ++r) {
        std::memcpy(host_u16_scratch_.data() + static_cast<size_t>(r) * K_local,
                    src + static_cast<size_t>(r) * K_full + col_start,
                    static_cast<size_t>(K_local) * sizeof(uint16_t));
      }
      EDGENG_TRY(quantize_bf16_rows_into(host_u16_scratch_.data(), 0, N,
                                         K_local, out));
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream_));
      return Status::ok();
    }
    return Status::error(-1, "Unsupported col-shard dtype: " + base_name);
  }

  Status load_full_attn(const SafetensorsArchive &arch,
                        const std::string &attn_pfx, const Qwen35Config &cfg,
                        int32_t hq_start, int32_t hq_l, int32_t hkv_start,
                        int32_t hkv_l,
                        Qwen35FullAttnLayerWeights<KernelsT> &out) {
    const int32_t H = cfg.hidden_size;
    const int32_t D = cfg.head_dim;
    const int32_t q_mult = cfg.attn_output_gate ? 2 : 1;
    const int32_t fused_n = (q_mult * hq_l + 2 * hkv_l) * D;
    EDGENG_TRY(alloc_linear(fused_n, H, out.qgkv_proj));

    const std::string q_base = attn_pfx + "q_proj";
    const SafetensorInfo *qt = arch.find(q_base + ".weight");
    if (!qt || qt->shape.size() != 2 ||
        qt->shape[0] != q_mult * cfg.num_attention_heads * D ||
        qt->shape[1] != H) {
      return Status::error(-1, "Missing or invalid q_proj: " + q_base);
    }

    // De-interleave per-head [q_h, g_h] -> contiguous [Q_l (hq_l*D), Gate_l
    // (hq_l*D)]
    const size_t head_rows = static_cast<size_t>(D);
    if (qt->dtype == DType::FP8_E4M3) {
      float q_ws = 1.0f;
      EDGENG_TRY(read_f32_scalar(arch, q_base + ".weight_scale", q_ws));
      const size_t head_bytes = head_rows * H;
      host_u8_scratch_.resize(static_cast<size_t>(q_mult * hq_l) * head_bytes);
      uint8_t *q_dst = host_u8_scratch_.data();
      uint8_t *g_dst = q_dst + static_cast<size_t>(hq_l) * head_bytes;
      for (int32_t h = 0; h < hq_l; ++h) {
        const int32_t gh = hq_start + h;
        std::memcpy(q_dst + static_cast<size_t>(h) * head_bytes,
                    qt->data +
                        static_cast<size_t>(gh * q_mult + 0) * head_bytes,
                    head_bytes);
        if (cfg.attn_output_gate) {
          std::memcpy(g_dst + static_cast<size_t>(h) * head_bytes,
                      qt->data +
                          static_cast<size_t>(gh * q_mult + 1) * head_bytes,
                      head_bytes);
        }
      }
      EDGENG_TRY(quantize_fp8_rows_into(host_u8_scratch_.data(), q_ws, 0,
                                        q_mult * hq_l * D, H, out.qgkv_proj));
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream_));
    } else if (qt->dtype == DType::BF16) {
      const auto *q_src = reinterpret_cast<const uint16_t *>(qt->data);
      const size_t head_elems = head_rows * H;
      host_u16_scratch_.resize(static_cast<size_t>(q_mult * hq_l) * head_elems);
      uint16_t *q_dst = host_u16_scratch_.data();
      uint16_t *g_dst = q_dst + static_cast<size_t>(hq_l) * head_elems;
      for (int32_t h = 0; h < hq_l; ++h) {
        const int32_t gh = hq_start + h;
        std::memcpy(q_dst + static_cast<size_t>(h) * head_elems,
                    q_src + static_cast<size_t>(gh * q_mult + 0) * head_elems,
                    head_elems * sizeof(uint16_t));
        if (cfg.attn_output_gate) {
          std::memcpy(g_dst + static_cast<size_t>(h) * head_elems,
                      q_src + static_cast<size_t>(gh * q_mult + 1) * head_elems,
                      head_elems * sizeof(uint16_t));
        }
      }
      EDGENG_TRY(quantize_bf16_rows_into(host_u16_scratch_.data(), 0,
                                         q_mult * hq_l * D, H, out.qgkv_proj));
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream_));
    } else {
      return Status::error(-1, "Unsupported q_proj dtype: " + q_base);
    }

    EDGENG_TRY(load_tensor_rows_into(
        arch, attn_pfx + "k_proj", cfg.num_key_value_heads * D, H,
        hkv_start * D, hkv_l * D, q_mult * hq_l * D, out.qgkv_proj));
    EDGENG_TRY(load_tensor_rows_into(
        arch, attn_pfx + "v_proj", cfg.num_key_value_heads * D, H,
        hkv_start * D, hkv_l * D, (q_mult * hq_l + hkv_l) * D, out.qgkv_proj));
    EDGENG_TRY(kops_.slice_weight_rows(out.qgkv_proj, q_mult * hq_l * D,
                                       2 * hkv_l * D, out.kv_proj));

    EDGENG_TRY(load_linear_col_shard(arch, attn_pfx + "o_proj", H,
                                     cfg.num_attention_heads * D, hq_start * D,
                                     hq_l * D, out.o_proj));
    EDGENG_TRY(
        load_bf16_tensor(arch, attn_pfx + "q_norm.weight", D, out.q_norm_w));
    return load_bf16_tensor(arch, attn_pfx + "k_norm.weight", D, out.k_norm_w);
  }

  Status load_nvfp4_linear_row_shard(const SafetensorsArchive &arch,
                                     const std::string &base_name,
                                     int32_t expected_N, int32_t K,
                                     int32_t row_start, int32_t row_count,
                                     kernels::Nvfp4LinearWeight &out) {
    const SafetensorInfo *wt = arch.find(base_name + ".weight");
    const SafetensorInfo *st = arch.find(base_name + ".weight_scale");
    if (!wt || !st || wt->dtype != DType::UINT8 ||
        st->dtype != DType::FP8_E4M3 || wt->shape.size() != 2 ||
        wt->shape[0] != expected_N || wt->shape[1] != K / 2 ||
        st->shape[0] != expected_N || st->shape[1] != K / 16) {
      return Status::error(-1, "Missing or invalid NVFP4 linear: " + base_name);
    }
    float gs = 1.0f;
    EDGENG_TRY(read_f32_scalar(arch, base_name + ".weight_scale_2", gs));

    const auto fp = kops_.nvfp4_weight_footprint(row_count, K);
    void *w_data = arena_.allocate(fp.data_bytes);
    void *w_scales = arena_.allocate(fp.scale_bytes);
    if (!w_data || !w_scales) {
      return Status::oom("Qwen3.5 weight arena OOM (NVFP4 linear)");
    }
    out = kops_.bind_nvfp4_weight(row_count, K, w_data, w_scales, gs);

    const size_t w_row_b = static_cast<size_t>(K >> 1);
    const size_t s_row_b = static_cast<size_t>(K >> 4);
    const int32_t max_rows = std::max<int32_t>(
        1, static_cast<int32_t>(std::min(d_nvfp4_w_stage_.size() / w_row_b,
                                         d_nvfp4_s_stage_.size() / s_row_b)));
    for (int32_t r = 0; r < row_count; r += max_rows) {
      const int32_t chunk = std::min(max_rows, row_count - r);
      const size_t sr = static_cast<size_t>(row_start + r);
      EDGENG_TRY(copy_h2d_pinned(d_nvfp4_w_stage_.data(),
                                 wt->data + sr * w_row_b, chunk * w_row_b));
      EDGENG_TRY(copy_h2d_scale_pinned(
          d_nvfp4_s_stage_.data(), st->data + sr * s_row_b, chunk * s_row_b));
      EDGENG_TRY(kops_.repack_nvfp4_weight_rows(d_nvfp4_w_stage_.data(),
                                                d_nvfp4_s_stage_.data(), out, r,
                                                chunk, stream_));
    }
    return Status::ok();
  }

  Status load_nvfp4_linear_col_shard(const SafetensorsArchive &arch,
                                     const std::string &base_name, int32_t N,
                                     int32_t K_full, int32_t col_start,
                                     int32_t K_local,
                                     kernels::Nvfp4LinearWeight &out) {
    const SafetensorInfo *wt = arch.find(base_name + ".weight");
    const SafetensorInfo *st = arch.find(base_name + ".weight_scale");
    if (!wt || !st || wt->dtype != DType::UINT8 ||
        st->dtype != DType::FP8_E4M3 || wt->shape.size() != 2 ||
        wt->shape[0] != N || wt->shape[1] != K_full / 2 || st->shape[0] != N ||
        st->shape[1] != K_full / 16 || (col_start % 16) != 0 ||
        (K_local % 64) != 0) {
      return Status::error(-1,
                           "Missing or invalid NVFP4 col-shard: " + base_name);
    }
    float gs = 1.0f;
    EDGENG_TRY(read_f32_scalar(arch, base_name + ".weight_scale_2", gs));

    const auto fp = kops_.nvfp4_weight_footprint(N, K_local);
    void *w_data = arena_.allocate(fp.data_bytes);
    void *w_scales = arena_.allocate(fp.scale_bytes);
    if (!w_data || !w_scales) {
      return Status::oom("Qwen3.5 weight arena OOM (NVFP4 col-shard)");
    }
    out = kops_.bind_nvfp4_weight(N, K_local, w_data, w_scales, gs);

    const size_t full_wb = static_cast<size_t>(K_full >> 1);
    const size_t loc_wb = static_cast<size_t>(K_local >> 1);
    const size_t full_sb = static_cast<size_t>(K_full >> 4);
    const size_t loc_sb = static_cast<size_t>(K_local >> 4);
    const size_t col_wb = static_cast<size_t>(col_start >> 1);
    const size_t col_sb = static_cast<size_t>(col_start >> 4);

    host_u8_scratch_.resize(static_cast<size_t>(N) * loc_wb);
    host_s_scratch_.resize(static_cast<size_t>(N) * loc_sb);
    for (int32_t r = 0; r < N; ++r) {
      std::memcpy(host_u8_scratch_.data() + static_cast<size_t>(r) * loc_wb,
                  wt->data + static_cast<size_t>(r) * full_wb + col_wb, loc_wb);
      std::memcpy(host_s_scratch_.data() + static_cast<size_t>(r) * loc_sb,
                  st->data + static_cast<size_t>(r) * full_sb + col_sb, loc_sb);
    }

    const int32_t max_rows = std::max<int32_t>(
        1, static_cast<int32_t>(std::min(d_nvfp4_w_stage_.size() / loc_wb,
                                         d_nvfp4_s_stage_.size() / loc_sb)));
    for (int32_t r = 0; r < N; r += max_rows) {
      const int32_t chunk = std::min(max_rows, N - r);
      EDGENG_TRY(copy_h2d_pinned(d_nvfp4_w_stage_.data(),
                                 host_u8_scratch_.data() +
                                     static_cast<size_t>(r) * loc_wb,
                                 chunk * loc_wb));
      EDGENG_TRY(copy_h2d_scale_pinned(d_nvfp4_s_stage_.data(),
                                       host_s_scratch_.data() +
                                           static_cast<size_t>(r) * loc_sb,
                                       chunk * loc_sb));
      EDGENG_TRY(kops_.repack_nvfp4_weight_rows(d_nvfp4_w_stage_.data(),
                                                d_nvfp4_s_stage_.data(), out, r,
                                                chunk, stream_));
    }
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return Status::ok();
  }

  Status load_mlp(const SafetensorsArchive &arch, const std::string &mlp_pfx,
                  int32_t H, int32_t inter_full, int32_t inter_start,
                  int32_t inter_l, Qwen35MlpWeights<KernelsT> &out) {
    const std::string g_base = mlp_pfx + "gate_proj";
    const std::string u_base = mlp_pfx + "up_proj";
    const std::string d_base = mlp_pfx + "down_proj";

    if (arch.has(g_base + ".weight_scale_2")) {
      out.is_nvfp4 = true;
      const SafetensorInfo *gw = arch.find(g_base + ".weight");
      const SafetensorInfo *gs = arch.find(g_base + ".weight_scale");
      const SafetensorInfo *uw = arch.find(u_base + ".weight");
      const SafetensorInfo *us = arch.find(u_base + ".weight_scale");
      if (!gw || !gs || !uw || !us) {
        return Status::error(-1, "Missing NVFP4 MLP gate/up under " + mlp_pfx);
      }
      float g_s2 = 1.0f, u_s2 = 1.0f;
      EDGENG_TRY(read_f32_scalar(arch, g_base + ".weight_scale_2", g_s2));
      EDGENG_TRY(read_f32_scalar(arch, u_base + ".weight_scale_2", u_s2));

      const auto fp = kops_.nvfp4_weight_footprint(2 * inter_l, H);
      void *gu_w = arena_.allocate(fp.data_bytes);
      void *gu_s = arena_.allocate(fp.scale_bytes);
      if (!gu_w || !gu_s) {
        return Status::oom("Qwen3.5 weight arena OOM (NVFP4 gate_up)");
      }
      out.nvfp4_gate_up =
          kops_.bind_nvfp4_gate_up(inter_l, H, gu_w, gu_s, g_s2, u_s2);

      const size_t w_rb = static_cast<size_t>(H >> 1);
      const size_t s_rb = static_cast<size_t>(H >> 4);
      const size_t half_w_stage = d_nvfp4_w_stage_.size() / 2;
      const size_t half_s_stage = d_nvfp4_s_stage_.size() / 2;
      uint8_t *g_w_stage = d_nvfp4_w_stage_.data();
      uint8_t *u_w_stage = d_nvfp4_w_stage_.data() + half_w_stage;
      uint8_t *g_s_stage = d_nvfp4_s_stage_.data();
      uint8_t *u_s_stage = d_nvfp4_s_stage_.data() + half_s_stage;
      const int32_t max_rows =
          std::max<int32_t>(1, static_cast<int32_t>(std::min(
                                   half_w_stage / w_rb, half_s_stage / s_rb)));
      for (int32_t r = 0; r < inter_l; r += max_rows) {
        const int32_t chunk = std::min(max_rows, inter_l - r);
        const size_t sr = static_cast<size_t>(inter_start + r);
        EDGENG_TRY(
            copy_h2d_pinned(g_w_stage, gw->data + sr * w_rb, chunk * w_rb));
        EDGENG_TRY(copy_h2d_scale_pinned(g_s_stage, gs->data + sr * s_rb,
                                         chunk * s_rb));
        EDGENG_TRY(
            copy_h2d_pinned(u_w_stage, uw->data + sr * w_rb, chunk * w_rb));
        EDGENG_TRY(copy_h2d_scale_pinned(u_s_stage, us->data + sr * s_rb,
                                         chunk * s_rb));
        EDGENG_TRY(kops_.repack_nvfp4_gate_up_rows(
            g_w_stage, g_s_stage, u_w_stage, u_s_stage, out.nvfp4_gate_up, r,
            chunk, stream_));
      }

      return load_nvfp4_linear_col_shard(arch, d_base, H, inter_full,
                                         inter_start, inter_l, out.nvfp4_down);
    }

    // BF16 / FP8 MLP fallback (used by built-in MTP layer or BF16 checkpoints)
    out.is_nvfp4 = false;
    EDGENG_TRY(alloc_linear(2 * inter_l, H, out.linear_gate_up));
    EDGENG_TRY(load_tensor_rows_into(arch, g_base, inter_full, H, inter_start,
                                     inter_l, 0, out.linear_gate_up));
    EDGENG_TRY(load_tensor_rows_into(arch, u_base, inter_full, H, inter_start,
                                     inter_l, inter_l, out.linear_gate_up));
    return load_linear_col_shard(arch, d_base, H, inter_full, inter_start,
                                 inter_l, out.linear_down);
  }

  std::vector<uint16_t> &host_u16_scratch() { return host_u16_scratch_; }

private:
  const KernelsT &kops_;
  int device_id_ = 0;
  StaticArena &arena_;
  cudaStream_t stream_ = nullptr;
  DeviceBuffer<__nv_bfloat16> d_bf16_stage_;
  DeviceBuffer<uint8_t> d_fp8_stage_;
  DeviceBuffer<uint8_t> d_nvfp4_w_stage_;
  DeviceBuffer<uint8_t> d_nvfp4_s_stage_;
  PinnedHostBuffer<uint8_t> h_pin_stage_;
  PinnedHostBuffer<uint8_t> h_pin_scale_stage_;
  std::vector<uint8_t> host_u8_scratch_;
  std::vector<uint8_t> host_s_scratch_;
  std::vector<uint16_t> host_u16_scratch_;
};

} // namespace

template <typename KernelsT>
Status load_qwen3_5_rank_weights(const KernelsT &kops,
                                 const SafetensorsArchive &archive,
                                 const Qwen35Config &cfg,
                                 const Qwen35RankShardDesc &desc,
                                 StaticArena &weight_arena,
                                 Qwen35RankWeights<KernelsT> &out,
                                 cudaStream_t stream, bool load_mtp) {
  const int32_t device_id = desc.device_id;
  CudaDeviceGuard guard(device_id);
  out = Qwen35RankWeights<KernelsT>{};
  out.rank = desc.rank;
  out.world_size = desc.world_size;
  out.device_id = device_id;
  out.vocab_start = desc.vocab_begin;
  out.vocab_local = desc.vocab_count;

  const int32_t H = cfg.hidden_size;
  StagingLoader<KernelsT> loader(kops, device_id, weight_arena, stream);
  // Modest staging buffers (~112 MiB peak, freed immediately after init).
  EDGENG_TRY(loader.init(16ULL << 20, 32ULL << 20, 48ULL << 20, 8ULL << 20));

  out.layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
  int32_t gdn_counter = 0;
  int32_t attn_counter = 0;

  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    auto &lw = out.layers[static_cast<size_t>(l)];
    lw.type = cfg.layer_types[static_cast<size_t>(l)];
    const std::string lpfx =
        "model.language_model.layers." + std::to_string(l) + ".";

    EDGENG_TRY(loader.load_bf16_tensor(archive, lpfx + "input_layernorm.weight",
                                       H, lw.input_ln_w));
    EDGENG_TRY(loader.load_bf16_tensor(archive,
                                       lpfx + "post_attention_layernorm.weight",
                                       H, lw.post_attn_ln_w));

    if (lw.type == LayerType::LinearAttention) {
      lw.gdn_idx = gdn_counter++;
      const std::string gpfx = lpfx + "linear_attn.";
      const int32_t dk_full =
          cfg.linear_num_key_heads * cfg.linear_key_head_dim;
      const int32_t dv_full =
          cfg.linear_num_value_heads * cfg.linear_value_head_dim;
      const int32_t dk_start = desc.gdn_k_head_begin * cfg.linear_key_head_dim;
      const int32_t dk_l = desc.gdn_k_head_count * cfg.linear_key_head_dim;
      const int32_t dv_start =
          desc.gdn_v_head_begin * cfg.linear_value_head_dim;
      const int32_t dv_l = desc.gdn_v_head_count * cfg.linear_value_head_dim;
      const int32_t hv_start = desc.gdn_v_head_begin;
      const int32_t hv_l = desc.gdn_v_head_count;

      // Fused [Q_l, K_l, V_l, Z_l, a_l, b_l] projection in a single
      // LinearWeight
      const int32_t fused_n = 2 * dk_l + 2 * dv_l + 2 * hv_l;
      EDGENG_TRY(loader.alloc_linear(fused_n, H, lw.gdn.qkvzab_proj));
      const int32_t qkv_full_n = 2 * dk_full + dv_full;
      EDGENG_TRY(loader.load_tensor_rows_into(archive, gpfx + "in_proj_qkv",
                                              qkv_full_n, H, dk_start, dk_l, 0,
                                              lw.gdn.qkvzab_proj));
      EDGENG_TRY(loader.load_tensor_rows_into(archive, gpfx + "in_proj_qkv",
                                              qkv_full_n, H, dk_full + dk_start,
                                              dk_l, dk_l, lw.gdn.qkvzab_proj));
      EDGENG_TRY(loader.load_tensor_rows_into(
          archive, gpfx + "in_proj_qkv", qkv_full_n, H, 2 * dk_full + dv_start,
          dv_l, 2 * dk_l, lw.gdn.qkvzab_proj));
      EDGENG_TRY(loader.load_tensor_rows_into(
          archive, gpfx + "in_proj_z", dv_full, H, dv_start, dv_l,
          2 * dk_l + dv_l, lw.gdn.qkvzab_proj));
      EDGENG_TRY(loader.load_tensor_rows_into(
          archive, gpfx + "in_proj_a", cfg.linear_num_value_heads, H, hv_start,
          hv_l, 2 * dk_l + 2 * dv_l, lw.gdn.qkvzab_proj));
      EDGENG_TRY(loader.load_tensor_rows_into(
          archive, gpfx + "in_proj_b", cfg.linear_num_value_heads, H, hv_start,
          hv_l, 2 * dk_l + 2 * dv_l + hv_l, lw.gdn.qkvzab_proj));

      // Slice conv1d.weight [2*dk_full + dv_full, 4]
      const SafetensorInfo *cw_t = archive.find(gpfx + "conv1d.weight");
      if (!cw_t)
        return Status::error(-1, "Missing GDN conv1d.weight");
      const auto *cw_s = reinterpret_cast<const uint16_t *>(cw_t->data);
      const int32_t dqkv_l = 2 * dk_l + dv_l;
      auto &hs = loader.host_u16_scratch();
      hs.resize(static_cast<size_t>(dqkv_l) * 4);
      std::memcpy(hs.data(), cw_s + static_cast<size_t>(dk_start) * 4,
                  static_cast<size_t>(dk_l) * 8);
      std::memcpy(hs.data() + static_cast<size_t>(dk_l) * 4,
                  cw_s + static_cast<size_t>(dk_full + dk_start) * 4,
                  static_cast<size_t>(dk_l) * 8);
      std::memcpy(hs.data() + static_cast<size_t>(2 * dk_l) * 4,
                  cw_s + static_cast<size_t>(2 * dk_full + dv_start) * 4,
                  static_cast<size_t>(dv_l) * 8);
      EDGENG_TRY(loader.copy_bf16_to_arena(
          hs.data(), static_cast<size_t>(dqkv_l) * 4, lw.gdn.conv1d_w));
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));

      // A_log (BF16 or F32 -> F32) + dt_bias (BF16)
      const SafetensorInfo *al_t = archive.find(gpfx + "A_log");
      const SafetensorInfo *dt_t = archive.find(gpfx + "dt_bias");
      if (!al_t || !dt_t)
        return Status::error(-1, "Missing GDN A_log or dt_bias");
      std::vector<float> a_log_f32(static_cast<size_t>(hv_l));
      if (al_t->dtype == DType::FP32) {
        std::memcpy(a_log_f32.data(),
                    reinterpret_cast<const float *>(al_t->data) + hv_start,
                    static_cast<size_t>(hv_l) * 4);
      } else {
        const auto *al_bf = reinterpret_cast<const uint16_t *>(al_t->data);
        for (int32_t i = 0; i < hv_l; ++i) {
          a_log_f32[static_cast<size_t>(i)] =
              bf16_bits_to_f32(al_bf[hv_start + i]);
        }
      }
      EDGENG_TRY(
          loader.copy_f32_to_arena(a_log_f32.data(), hv_l, lw.gdn.A_log));
      EDGENG_TRY(loader.copy_bf16_to_arena(
          reinterpret_cast<const uint16_t *>(dt_t->data) + hv_start, hv_l,
          lw.gdn.dt_bias));
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));

      EDGENG_TRY(loader.load_bf16_tensor(archive, gpfx + "norm.weight",
                                         cfg.linear_value_head_dim,
                                         lw.gdn.norm_w));
      EDGENG_TRY(loader.load_linear_col_shard(archive, gpfx + "out_proj", H,
                                              dv_full, dv_start, dv_l,
                                              lw.gdn.out_proj));
    } else {
      lw.attn_idx = attn_counter++;
      EDGENG_TRY(loader.load_full_attn(
          archive, lpfx + "self_attn.", cfg, desc.attn_q_head_begin,
          desc.attn_q_head_count, desc.attn_kv_head_begin,
          desc.attn_kv_head_count, lw.attn));
    }

    EDGENG_TRY(loader.load_mlp(archive, lpfx + "mlp.", H, cfg.intermediate_size,
                               desc.mlp_inter_begin, desc.mlp_inter_count,
                               lw.mlp));
  }

  EDGENG_TRY(loader.load_bf16_tensor(
      archive, "model.language_model.norm.weight", H, out.final_norm_w));

  // LMHead: NVFP4 if quantized, else BF16/FP8 (or tied embed_tokens).
  if (archive.has("lm_head.weight_scale_2")) {
    out.lm_head_is_nvfp4 = true;
    EDGENG_TRY(loader.load_nvfp4_linear_row_shard(
        archive, "lm_head", cfg.vocab_size, H, out.vocab_start, out.vocab_local,
        out.lm_head_nvfp4));
  } else {
    out.lm_head_is_nvfp4 = false;
    const std::string lm_base = archive.has("lm_head.weight")
                                    ? "lm_head"
                                    : "model.language_model.embed_tokens";
    EDGENG_TRY(loader.alloc_linear(out.vocab_local, H, out.lm_head_linear));
    EDGENG_TRY(loader.load_tensor_rows_into(archive, lm_base, cfg.vocab_size, H,
                                            out.vocab_start, out.vocab_local, 0,
                                            out.lm_head_linear));
  }

  // Built-in 1L MTP
  if (load_mtp && archive.has("mtp.fc.weight")) {
    out.mtp.present = true;
    EDGENG_TRY(loader.load_bf16_tensor(archive,
                                       "mtp.pre_fc_norm_embedding.weight", H,
                                       out.mtp.pre_fc_norm_emb_w));
    EDGENG_TRY(loader.load_bf16_tensor(archive, "mtp.pre_fc_norm_hidden.weight",
                                       H, out.mtp.pre_fc_norm_hid_w));
    if (out.world_size == 2) {
      out.mtp.fc_is_tp2_sharded = true;
      EDGENG_TRY(loader.load_linear_col_shard(archive, "mtp.fc", H, 2 * H,
                                              out.rank * H, H, out.mtp.fc));
    } else {
      out.mtp.fc_is_tp2_sharded = false;
      EDGENG_TRY(loader.alloc_linear(H, 2 * H, out.mtp.fc));
      EDGENG_TRY(loader.load_tensor_rows_into(archive, "mtp.fc", H, 2 * H, 0, H,
                                              0, out.mtp.fc));
    }
    EDGENG_TRY(loader.load_bf16_tensor(
        archive, "mtp.layers.0.input_layernorm.weight", H, out.mtp.input_ln_w));
    EDGENG_TRY(loader.load_bf16_tensor(
        archive, "mtp.layers.0.post_attention_layernorm.weight", H,
        out.mtp.post_attn_ln_w));
    EDGENG_TRY(loader.load_full_attn(
        archive, "mtp.layers.0.self_attn.", cfg, desc.attn_q_head_begin,
        desc.attn_q_head_count, desc.attn_kv_head_begin,
        desc.attn_kv_head_count, out.mtp.attn));
    EDGENG_TRY(loader.load_mlp(archive, "mtp.layers.0.mlp.", H,
                               cfg.intermediate_size, desc.mlp_inter_begin,
                               desc.mlp_inter_count, out.mtp.mlp));
    EDGENG_TRY(
        loader.load_bf16_tensor(archive, "mtp.norm.weight", H, out.mtp.norm_w));
  }

  EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
  return Status::ok();
}

#define EDGENG_INST_QWEN3_5_WEIGHT_LOADER(KernelsT)                            \
  template Status load_qwen3_5_rank_weights<KernelsT>(                         \
      const KernelsT &, const SafetensorsArchive &, const Qwen35Config &,      \
      const Qwen35RankShardDesc &, StaticArena &,                              \
      Qwen35RankWeights<KernelsT> &, cudaStream_t, bool);

#ifdef EDGENG_KERNELS_HAS_SM86
EDGENG_INST_QWEN3_5_WEIGHT_LOADER(kernels::Sm86KernelBackend)
#endif
#undef EDGENG_INST_QWEN3_5_WEIGHT_LOADER

} // namespace edgeng::models::qwen3_5
