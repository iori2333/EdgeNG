#include "edgeng/models/qwen4_moe/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "edgeng/common/cuda_utils.h"

namespace edgeng::models::qwen4_moe {

namespace {

inline float bf16_bits_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

class StagingLoader {
public:
  StagingLoader(int device_id, StaticArena &arena, cudaStream_t stream)
      : device_id_(device_id), arena_(arena), stream_(stream) {}

  ~StagingLoader() { release(); }

  Status init(size_t max_bf16_elems, size_t max_nvfp4_w_bytes,
              size_t max_nvfp4_s_bytes) {
    CudaDeviceGuard guard(device_id_);
    EDGENG_CUDA_CHECK(
        cudaMalloc(&d_bf16_stage_, max_bf16_elems * sizeof(__nv_bfloat16)));
    EDGENG_CUDA_CHECK(cudaMalloc(&d_raw_gate_u8_, max_nvfp4_w_bytes));
    EDGENG_CUDA_CHECK(cudaMalloc(&d_raw_up_u8_, max_nvfp4_w_bytes));
    EDGENG_CUDA_CHECK(cudaMalloc(&d_raw_gate_s_, max_nvfp4_s_bytes));
    EDGENG_CUDA_CHECK(cudaMalloc(&d_raw_up_s_, max_nvfp4_s_bytes));
    d_bf16_cap_ = max_bf16_elems;
    return Status::ok();
  }

  void release() {
    CudaDeviceGuard guard(device_id_);
    if (d_bf16_stage_)
      cudaFree(d_bf16_stage_);
    if (d_raw_gate_u8_)
      cudaFree(d_raw_gate_u8_);
    if (d_raw_up_u8_)
      cudaFree(d_raw_up_u8_);
    if (d_raw_gate_s_)
      cudaFree(d_raw_gate_s_);
    if (d_raw_up_s_)
      cudaFree(d_raw_up_s_);
    d_bf16_stage_ = nullptr;
    d_raw_gate_u8_ = nullptr;
    d_raw_up_u8_ = nullptr;
    d_raw_gate_s_ = nullptr;
    d_raw_up_s_ = nullptr;
  }

  Status copy_bf16_to_arena(const void *host_src, size_t num_elems,
                            __nv_bfloat16 *&out_ptr) {
    out_ptr = static_cast<__nv_bfloat16 *>(
        arena_.allocate(num_elems * sizeof(__nv_bfloat16)));
    if (!out_ptr)
      return Status::error(-1, "Weight arena OOM (BF16 tensor)");
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(out_ptr, host_src,
                                      num_elems * sizeof(__nv_bfloat16),
                                      cudaMemcpyHostToDevice, stream_));
    return Status::ok();
  }

  Status copy_f32_to_arena(const float *host_src, size_t num_elems,
                           float *&out_ptr) {
    out_ptr = static_cast<float *>(arena_.allocate(num_elems * sizeof(float)));
    if (!out_ptr)
      return Status::error(-1, "Weight arena OOM (F32 tensor)");
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(out_ptr, host_src,
                                      num_elems * sizeof(float),
                                      cudaMemcpyHostToDevice, stream_));
    return Status::ok();
  }

  // Quantizes host BF16 [N, K] on GPU into arena W8A8 INT8 linear weights
  // (and optional per-64-group INT4 draft copy in the same single H2D pass!).
  Status load_int8_linear_from_host(const uint16_t *host_bf16, int32_t N,
                                    int32_t K,
                                    kernels::sm86::Sm86Int8LinearWeights &out,
                                    Qwen4Int4G64Weights *opt_i4_out = nullptr) {
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    out.out_features = N;
    out.in_features = K;
    out.bias = nullptr;
    out.weight = static_cast<int8_t *>(arena_.allocate(total));
    out.w_scales =
        static_cast<float *>(arena_.allocate(static_cast<size_t>(N) * 4));
    if (!out.weight || !out.w_scales) {
      return Status::error(-1, "Weight arena OOM (INT8 linear)");
    }

    if (opt_i4_out != nullptr && K == 2048) {
      opt_i4_out->out_features = N;
      opt_i4_out->in_features = K;
      opt_i4_out->w_q4 = static_cast<uint4 *>(
          arena_.allocate(static_cast<size_t>(N) * 64 * sizeof(uint4)));
      opt_i4_out->w_scales = static_cast<__nv_bfloat16 *>(
          arena_.allocate(static_cast<size_t>(N) * 32 * sizeof(__nv_bfloat16)));
      if (!opt_i4_out->w_q4 || !opt_i4_out->w_scales) {
        return Status::error(-1, "Weight arena OOM (INT4-G64 draft lm_head)");
      }
    }

    // Stream in row chunks if larger than staging buffer (e.g. lm_head 124K).
    // Align chunk size down to a multiple of 16 when quantizing INT4-G64 TC
    // tiles (`[N/16, 32, 32]` uint4).
    int32_t max_rows =
        std::max<int32_t>(1, static_cast<int32_t>(d_bf16_cap_ / K));
    if (opt_i4_out != nullptr && K == 2048 && max_rows >= 16) {
      max_rows &= ~15;
    }
    for (int32_t r0 = 0; r0 < N; r0 += max_rows) {
      const int32_t chunk_n = std::min(max_rows, N - r0);
      const size_t elems = static_cast<size_t>(chunk_n) * K;
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(
          d_bf16_stage_, host_bf16 + static_cast<size_t>(r0) * K,
          elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream_));
      auto st = kernels::sm86::quantize_bf16_weights_per_channel_int8(
          d_bf16_stage_, out.weight + static_cast<size_t>(r0) * K,
          out.w_scales + r0, chunk_n, K, stream_);
      if (!st.is_ok())
        return st;
      if (opt_i4_out != nullptr && K == 2048) {
        st = quantize_bf16_weights_int4_g64(
            d_bf16_stage_, opt_i4_out->w_q4 + static_cast<size_t>(r0) * 64,
            opt_i4_out->w_scales + static_cast<size_t>(r0) * 32, chunk_n, K,
            stream_);
        if (!st.is_ok())
          return st;
      }
    }
    return Status::ok();
  }

  Status load_int8_linear(const SafetensorsArchive &arch,
                          const std::string &name, int32_t N, int32_t K,
                          kernels::sm86::Sm86Int8LinearWeights &out) {
    const SafetensorInfo *t = arch.find(name);
    if (!t || t->dtype != DType::BF16 || t->shape.size() != 2 ||
        t->shape[0] != N || t->shape[1] != K) {
      return Status::error(-1, "Missing or shape mismatch tensor: " + name);
    }
    return load_int8_linear_from_host(
        reinterpret_cast<const uint16_t *>(t->data), N, K, out);
  }

  // Column-parallel slice [N, K_local] from BF16 [N, K_full].
  Status load_int8_linear_col_shard(const SafetensorsArchive &arch,
                                    const std::string &name, int32_t N,
                                    int32_t K_full, int32_t col_start,
                                    int32_t K_local,
                                    kernels::sm86::Sm86Int8LinearWeights &out) {
    const SafetensorInfo *t = arch.find(name);
    if (!t || t->dtype != DType::BF16 || t->shape.size() != 2 ||
        t->shape[0] != N || t->shape[1] != K_full) {
      return Status::error(-1, "Missing or shape mismatch col-shard: " + name);
    }
    const auto *src = reinterpret_cast<const uint16_t *>(t->data);
    host_scratch_.resize(static_cast<size_t>(N) * K_local);
    for (int32_t r = 0; r < N; ++r) {
      std::memcpy(host_scratch_.data() + static_cast<size_t>(r) * K_local,
                  src + static_cast<size_t>(r) * K_full + col_start,
                  static_cast<size_t>(K_local) * sizeof(uint16_t));
    }
    auto st = load_int8_linear_from_host(host_scratch_.data(), N, K_local, out);
    if (!st.is_ok())
      return st;
    // Synchronize stream before reusing host_scratch_ for next tensor!
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream_));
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

  Status load_gated_residual(const SafetensorsArchive &arch,
                             const std::string &pfx, bool has_inject,
                             int32_t hc_dim, int32_t lowrank,
                             Qwen4GatedResidualWeights &out) {
    auto st = load_bf16_tensor(arch, pfx + "hc_norm.weight",
                               static_cast<size_t>(hc_dim), out.hc_norm_w);
    if (!st.is_ok())
      return st;
    if (has_inject) {
      st =
          load_bf16_tensor(arch, pfx + "block_inject_weight.weight",
                           static_cast<size_t>(4 * hc_dim), out.block_inject_w);
      if (!st.is_ok())
        return st;
    } else {
      out.block_inject_w = nullptr;
    }
    st = load_int8_linear(arch, pfx + "input_mix_weight_down.weight", lowrank,
                          hc_dim, out.down);
    if (!st.is_ok())
      return st;
    return load_int8_linear(arch, pfx + "input_mix_weight_up.weight", hc_dim,
                            lowrank, out.up);
  }

  Status load_shared_and_router(const SafetensorsArchive &arch,
                                const std::string &mlp_pfx, int32_t H,
                                int32_t num_experts, int32_t shared_inter,
                                Qwen4SharedAndRouterWeights &out) {
    auto st =
        load_bf16_tensor(arch, mlp_pfx + "gate.weight",
                         static_cast<size_t>(num_experts) * H, out.router_w);
    if (!st.is_ok())
      return st;
    st = load_bf16_tensor(arch, mlp_pfx + "shared_expert_gate.weight",
                          static_cast<size_t>(H), out.shared_gate_w);
    if (!st.is_ok())
      return st;

    // Fuse shared_expert.gate_proj [512, 2048] + up_proj [512, 2048] -> [1024,
    // 2048]
    const SafetensorInfo *gp =
        arch.find(mlp_pfx + "shared_expert.gate_proj.weight");
    const SafetensorInfo *up =
        arch.find(mlp_pfx + "shared_expert.up_proj.weight");
    if (!gp || !up || gp->dtype != DType::BF16 || up->dtype != DType::BF16) {
      return Status::error(-1,
                           "Missing shared_expert gate/up under " + mlp_pfx);
    }
    const size_t half_elems = static_cast<size_t>(shared_inter) * H;
    host_scratch_.resize(2 * half_elems);
    std::memcpy(host_scratch_.data(), gp->data, half_elems * 2);
    std::memcpy(host_scratch_.data() + half_elems, up->data, half_elems * 2);
    st = load_int8_linear_from_host(host_scratch_.data(), 2 * shared_inter, H,
                                    out.shared_gate_up);
    if (!st.is_ok())
      return st;
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream_));

    return load_int8_linear(arch, mlp_pfx + "shared_expert.down_proj.weight", H,
                            shared_inter, out.shared_down);
  }

  Status load_full_attn(const SafetensorsArchive &arch,
                        const std::string &attn_pfx, const Qwen4Config &cfg,
                        int32_t hq_start, int32_t hq_l, int32_t hkv_start,
                        int32_t hkv_l, Qwen4FullAttnLayerWeights &out) {
    const int32_t H = cfg.hidden_size;
    const int32_t D = cfg.head_dim;

    const SafetensorInfo *qt = arch.find(attn_pfx + "q_proj.weight");
    const SafetensorInfo *kt = arch.find(attn_pfx + "k_proj.weight");
    const SafetensorInfo *vt = arch.find(attn_pfx + "v_proj.weight");
    if (!qt || !kt || !vt) {
      return Status::error(-1, "Missing Q/K/V proj under " + attn_pfx);
    }

    // De-interleave q_proj [H_q, 2*D, H] -> [Q_local(hq_l*D),
    // Gate_local(hq_l*D)] and fuse with K_local(hkv_l*D), V_local(hkv_l*D)!
    const int32_t fused_n = (2 * hq_l + 2 * hkv_l) * D;
    host_scratch_.resize(static_cast<size_t>(fused_n) * H);
    const auto *q_src = reinterpret_cast<const uint16_t *>(qt->data);
    const auto *k_src = reinterpret_cast<const uint16_t *>(kt->data);
    const auto *v_src = reinterpret_cast<const uint16_t *>(vt->data);

    const size_t head_elems = static_cast<size_t>(D) * H;
    uint16_t *q_dst = host_scratch_.data();
    uint16_t *g_dst = q_dst + static_cast<size_t>(hq_l) * head_elems;
    uint16_t *k_dst = g_dst + static_cast<size_t>(hq_l) * head_elems;
    uint16_t *v_dst = k_dst + static_cast<size_t>(hkv_l) * head_elems;

    for (int32_t h = 0; h < hq_l; ++h) {
      const int32_t gh = hq_start + h;
      std::memcpy(q_dst + static_cast<size_t>(h) * head_elems,
                  q_src + static_cast<size_t>(gh * 2 + 0) * head_elems,
                  head_elems * 2);
      std::memcpy(g_dst + static_cast<size_t>(h) * head_elems,
                  q_src + static_cast<size_t>(gh * 2 + 1) * head_elems,
                  head_elems * 2);
    }
    std::memcpy(k_dst, k_src + static_cast<size_t>(hkv_start) * head_elems,
                static_cast<size_t>(hkv_l) * head_elems * 2);
    std::memcpy(v_dst, v_src + static_cast<size_t>(hkv_start) * head_elems,
                static_cast<size_t>(hkv_l) * head_elems * 2);

    auto st = load_int8_linear_from_host(host_scratch_.data(), fused_n, H,
                                         out.qgkv_proj);
    if (!st.is_ok())
      return st;
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream_));

    st = load_int8_linear_col_shard(arch, attn_pfx + "o_proj.weight", H,
                                    cfg.num_attention_heads * D, hq_start * D,
                                    hq_l * D, out.o_proj);
    if (!st.is_ok())
      return st;

    st = load_bf16_tensor(arch, attn_pfx + "q_norm.weight", D, out.q_norm_w);
    if (!st.is_ok())
      return st;
    st = load_bf16_tensor(arch, attn_pfx + "k_norm.weight", D, out.k_norm_w);
    if (!st.is_ok())
      return st;

    const int32_t idx_n =
        (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    st = load_int8_linear(arch, attn_pfx + "indexer.index_qk_proj.weight",
                          idx_n, H, out.index_qk_proj);
    if (!st.is_ok())
      return st;
    st = load_bf16_tensor(arch, attn_pfx + "indexer.q_layernorm.weight",
                          cfg.indexer_head_dim, out.idx_q_ln_w);
    if (!st.is_ok())
      return st;
    return load_bf16_tensor(arch, attn_pfx + "indexer.k_layernorm.weight",
                            cfg.indexer_head_dim, out.idx_k_ln_w);
  }

  Status load_nvfp4_experts(const SafetensorsArchive &arch,
                            const std::string &exp_pfx, int32_t e_start,
                            int32_t e_local, int32_t inter, int32_t H,
                            kernels::sm86::Sm86Nvfp4MoeWeights &out) {
    out.num_local_experts = e_local;
    out.hidden_size = H;
    out.intermediate_size = inter;

    const size_t gu_w_bytes_e = static_cast<size_t>(inter) * (H / 2);
    const size_t gu_s_bytes_e = static_cast<size_t>(inter) * (H / 16);
    const size_t dn_w_bytes_e = static_cast<size_t>(H) * (inter / 2);
    const size_t dn_s_bytes_e = static_cast<size_t>(H) * (inter / 16);

    const size_t total_gu_w = static_cast<size_t>(e_local) * 2 * gu_w_bytes_e;
    const size_t total_gu_s = static_cast<size_t>(e_local) * 2 * gu_s_bytes_e;
    const size_t total_dn_w = static_cast<size_t>(e_local) * dn_w_bytes_e;
    const size_t total_dn_s = static_cast<size_t>(e_local) * dn_s_bytes_e;

    out.w_gate_up = static_cast<uint32_t *>(arena_.allocate(total_gu_w));
    out.s_gate_up = static_cast<uint8_t *>(arena_.allocate(total_gu_s));
    out.gscale_gate_up = static_cast<float *>(
        arena_.allocate(static_cast<size_t>(e_local) * 2 * sizeof(float)));
    out.w_down = static_cast<uint32_t *>(arena_.allocate(total_dn_w));
    out.s_down = static_cast<uint8_t *>(arena_.allocate(total_dn_s));
    out.gscale_down =
        static_cast<float *>(arena_.allocate(static_cast<size_t>(e_local) * 4));
    if (!out.w_gate_up || !out.s_gate_up || !out.gscale_gate_up ||
        !out.w_down || !out.s_down || !out.gscale_down) {
      return Status::error(-1, "Weight arena OOM (NVFP4 routed experts)");
    }

    std::vector<uint8_t> h_gw(static_cast<size_t>(e_local) * gu_w_bytes_e);
    std::vector<uint8_t> h_uw(static_cast<size_t>(e_local) * gu_w_bytes_e);
    std::vector<uint8_t> h_gs(static_cast<size_t>(e_local) * gu_s_bytes_e);
    std::vector<uint8_t> h_us(static_cast<size_t>(e_local) * gu_s_bytes_e);
    std::vector<float> h_gu_s2(static_cast<size_t>(e_local) * 2);
    std::vector<uint8_t> h_dw(static_cast<size_t>(e_local) * dn_w_bytes_e);
    std::vector<uint8_t> h_ds(static_cast<size_t>(e_local) * dn_s_bytes_e);
    std::vector<float> h_dn_s2(static_cast<size_t>(e_local));

    for (int32_t le = 0; le < e_local; ++le) {
      const std::string ep = exp_pfx + std::to_string(e_start + le) + ".";
      const SafetensorInfo *gw = arch.find(ep + "gate_proj.weight");
      const SafetensorInfo *gs = arch.find(ep + "gate_proj.weight_scale");
      const SafetensorInfo *gs2 = arch.find(ep + "gate_proj.weight_scale_2");
      const SafetensorInfo *uw = arch.find(ep + "up_proj.weight");
      const SafetensorInfo *us = arch.find(ep + "up_proj.weight_scale");
      const SafetensorInfo *us2 = arch.find(ep + "up_proj.weight_scale_2");
      const SafetensorInfo *dw = arch.find(ep + "down_proj.weight");
      const SafetensorInfo *ds = arch.find(ep + "down_proj.weight_scale");
      const SafetensorInfo *ds2 = arch.find(ep + "down_proj.weight_scale_2");
      if (!gw || !gs || !gs2 || !uw || !us || !us2 || !dw || !ds || !ds2) {
        return Status::error(-1, "Missing NVFP4 expert tensor under " + ep);
      }
      std::memcpy(h_gw.data() + static_cast<size_t>(le) * gu_w_bytes_e,
                  gw->data, gu_w_bytes_e);
      std::memcpy(h_gs.data() + static_cast<size_t>(le) * gu_s_bytes_e,
                  gs->data, gu_s_bytes_e);
      std::memcpy(&h_gu_s2[static_cast<size_t>(le) * 2 + 0], gs2->data,
                  sizeof(float));
      std::memcpy(&h_gu_s2[static_cast<size_t>(le) * 2 + 1], us2->data,
                  sizeof(float));
      std::memcpy(h_uw.data() + static_cast<size_t>(le) * gu_w_bytes_e,
                  uw->data, gu_w_bytes_e);
      std::memcpy(h_us.data() + static_cast<size_t>(le) * gu_s_bytes_e,
                  us->data, gu_s_bytes_e);
      std::memcpy(h_dw.data() + static_cast<size_t>(le) * dn_w_bytes_e,
                  dw->data, dn_w_bytes_e);
      std::memcpy(h_ds.data() + static_cast<size_t>(le) * dn_s_bytes_e,
                  ds->data, dn_s_bytes_e);
      std::memcpy(&h_dn_s2[static_cast<size_t>(le)], ds2->data, sizeof(float));
    }

    // Upload raw gate/up + repack directly into Int8TensorCore layout on GPU!
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(d_raw_gate_u8_, h_gw.data(), h_gw.size(),
                                      cudaMemcpyHostToDevice, stream_));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(d_raw_up_u8_, h_uw.data(), h_uw.size(),
                                      cudaMemcpyHostToDevice, stream_));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(d_raw_gate_s_, h_gs.data(), h_gs.size(),
                                      cudaMemcpyHostToDevice, stream_));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(d_raw_up_s_, h_us.data(), h_us.size(),
                                      cudaMemcpyHostToDevice, stream_));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(out.gscale_gate_up, h_gu_s2.data(),
                                      h_gu_s2.size() * 4,
                                      cudaMemcpyHostToDevice, stream_));
    auto st = kernels::sm86::repack_nvfp4_gate_up_sm86(
        d_raw_gate_u8_, d_raw_gate_s_, d_raw_up_u8_, d_raw_up_s_, out.w_gate_up,
        out.s_gate_up, e_local, inter, H,
        kernels::sm86::Nvfp4ComputeMode::Int8TensorCore, stream_);
    if (!st.is_ok())
      return st;

    // Upload raw down + repack on GPU!
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(d_raw_gate_u8_, h_dw.data(), h_dw.size(),
                                      cudaMemcpyHostToDevice, stream_));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(d_raw_gate_s_, h_ds.data(), h_ds.size(),
                                      cudaMemcpyHostToDevice, stream_));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(out.gscale_down, h_dn_s2.data(),
                                      h_dn_s2.size() * 4,
                                      cudaMemcpyHostToDevice, stream_));
    st = kernels::sm86::repack_nvfp4_down_sm86(
        d_raw_gate_u8_, d_raw_gate_s_, out.w_down, out.s_down, e_local, H,
        inter, kernels::sm86::Nvfp4ComputeMode::Int8TensorCore, stream_);
    if (!st.is_ok())
      return st;

    // Wait for stream before freeing temporary host vectors!
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return Status::ok();
  }

  std::vector<uint16_t> &host_scratch() { return host_scratch_; }

private:
  int device_id_ = 0;
  StaticArena &arena_;
  cudaStream_t stream_ = nullptr;
  __nv_bfloat16 *d_bf16_stage_ = nullptr;
  size_t d_bf16_cap_ = 0;
  uint8_t *d_raw_gate_u8_ = nullptr;
  uint8_t *d_raw_up_u8_ = nullptr;
  uint8_t *d_raw_gate_s_ = nullptr;
  uint8_t *d_raw_up_s_ = nullptr;
  std::vector<uint16_t> host_scratch_;
};

} // namespace

Status load_qwen4_rank_weights(const SafetensorsArchive &archive,
                               const Qwen4Config &cfg,
                               const Qwen4RankShardDesc &desc,
                               StaticArena &weight_arena, Qwen4RankWeights &out,
                               cudaStream_t stream, bool load_builtin_mtp) {
  if (desc.world_size <= 0 || desc.rank < 0 || desc.rank >= desc.world_size ||
      desc.expert_begin < 0 || desc.expert_count <= 0 ||
      desc.expert_begin + desc.expert_count > cfg.num_experts ||
      desc.attn_q_head_begin < 0 || desc.attn_q_head_count <= 0 ||
      desc.attn_q_head_begin + desc.attn_q_head_count >
          cfg.num_attention_heads ||
      desc.attn_kv_head_begin < 0 || desc.attn_kv_head_count <= 0 ||
      desc.attn_kv_head_begin + desc.attn_kv_head_count >
          cfg.num_key_value_heads ||
      desc.gdn_k_head_begin < 0 || desc.gdn_k_head_count <= 0 ||
      desc.gdn_k_head_begin + desc.gdn_k_head_count >
          cfg.linear_num_key_heads ||
      desc.gdn_v_head_begin < 0 || desc.gdn_v_head_count <= 0 ||
      desc.gdn_v_head_begin + desc.gdn_v_head_count >
          cfg.linear_num_value_heads ||
      desc.vocab_begin < 0 || desc.vocab_count <= 0 ||
      desc.vocab_begin + desc.vocab_count > cfg.vocab_size) {
    return Status::error(-1, "Invalid Qwen4RankShardDesc slice ranges");
  }

  const int32_t device_id = desc.device_id;
  CudaDeviceGuard guard(device_id);
  out = Qwen4RankWeights{};
  out.rank = desc.rank;
  out.world_size = desc.world_size;
  out.device_id = device_id;
  out.vocab_start = desc.vocab_begin;
  out.vocab_local = desc.vocab_count;
  out.expert_start = desc.expert_begin;
  out.expert_local = desc.expert_count;

  const int32_t H = cfg.hidden_size;
  const int32_t hc_dim = cfg.hc_hidden_size();
  const int32_t e_local = desc.expert_count;
  const int32_t e_start = desc.expert_begin;

  StagingLoader loader(device_id, weight_arena, stream);
  const size_t max_nvfp4_w =
      static_cast<size_t>(e_local) * cfg.moe_intermediate_size * (H / 2);
  const size_t max_nvfp4_s =
      static_cast<size_t>(e_local) * cfg.moe_intermediate_size * (H / 16);
  // 32M BF16 elements = 64 MB staging buffer (handles lm_head in 8 fast
  // chunks).
  auto st = loader.init(32ULL * 1024 * 1024, max_nvfp4_w, max_nvfp4_s);
  if (!st.is_ok())
    return st;

  out.layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
  int32_t gdn_counter = 0;
  int32_t attn_counter = 0;

  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    auto &lw = out.layers[static_cast<size_t>(l)];
    lw.type = cfg.layer_types[static_cast<size_t>(l)];
    const std::string lpfx =
        "model.language_model.layers." + std::to_string(l) + ".";

    // 1. Optional PLE layer (Layer 1).
    if (cfg.is_ple_layer(l)) {
      lw.ple.present = true;
      const std::string ppfx = lpfx + "ple.";
      st = loader.load_int8_linear(archive, ppfx + "key_proj.weight", hc_dim, H,
                                   lw.ple.key_proj);
      if (!st.is_ok())
        return st;
      st = loader.load_int8_linear(archive, ppfx + "value_proj.weight", H, H,
                                   lw.ple.value_proj);
      if (!st.is_ok())
        return st;
      st = loader.load_bf16_tensor(archive, ppfx + "norm_key.weight", hc_dim,
                                   lw.ple.norm_key_w);
      if (!st.is_ok())
        return st;
      st = loader.load_bf16_tensor(archive, ppfx + "norm_query.weight", hc_dim,
                                   lw.ple.norm_query_w);
      if (!st.is_ok())
        return st;
      st = loader.load_bf16_tensor(archive, ppfx + "norm_conv.weight", hc_dim,
                                   lw.ple.norm_conv_w);
      if (!st.is_ok())
        return st;
      st = loader.load_bf16_tensor(archive, ppfx + "conv1d.weight",
                                   static_cast<size_t>(hc_dim) *
                                       cfg.ple_conv_kernel_size,
                                   lw.ple.conv1d_w);
      if (!st.is_ok())
        return st;
    }

    // 2. Attention sublayer GatedResidual.
    st = loader.load_gated_residual(archive, lpfx + "attn_hyper_connection.",
                                    true, hc_dim, cfg.hc_lowrank, lw.attn_hc);
    if (!st.is_ok())
      return st;

    // 3. Attention or GDN sublayer (sliced per RankShardDesc).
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

      const SafetensorInfo *qkv_t = archive.find(gpfx + "in_proj_qkv.weight");
      const SafetensorInfo *z_t = archive.find(gpfx + "in_proj_z.weight");
      const SafetensorInfo *a_t = archive.find(gpfx + "in_proj_a.weight");
      const SafetensorInfo *b_t = archive.find(gpfx + "in_proj_b.weight");
      if (!qkv_t || !z_t || !a_t || !b_t) {
        return Status::error(-1, "Missing GDN in_proj tensors under " + gpfx);
      }

      // Fuse [Q_l(dk_l), K_l(dk_l), V_l(dv_l), Z_l(dv_l), A_l(hv_l), B_l(hv_l)]
      const int32_t fused_n = 2 * dk_l + 2 * dv_l + 2 * hv_l;
      auto &hs = loader.host_scratch();
      hs.resize(static_cast<size_t>(fused_n) * H);
      const auto *qkv_s = reinterpret_cast<const uint16_t *>(qkv_t->data);
      const auto *z_s = reinterpret_cast<const uint16_t *>(z_t->data);
      const auto *a_s = reinterpret_cast<const uint16_t *>(a_t->data);
      const auto *b_s = reinterpret_cast<const uint16_t *>(b_t->data);

      size_t off = 0;
      auto append_rows = [&](const uint16_t *src, int32_t r_start, int32_t nr) {
        std::memcpy(hs.data() + off, src + static_cast<size_t>(r_start) * H,
                    static_cast<size_t>(nr) * H * 2);
        off += static_cast<size_t>(nr) * H;
      };
      append_rows(qkv_s, dk_start, dk_l);
      append_rows(qkv_s, dk_full + dk_start, dk_l);
      append_rows(qkv_s, 2 * dk_full + dv_start, dv_l);
      append_rows(z_s, dv_start, dv_l);
      append_rows(a_s, hv_start, hv_l);
      append_rows(b_s, hv_start, hv_l);

      st = loader.load_int8_linear_from_host(hs.data(), fused_n, H,
                                             lw.gdn.qkvzab_proj);
      if (!st.is_ok())
        return st;
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));

      // Shard conv1d.weight [8192, 1, 4] matching [Q_l, K_l, V_l].
      const SafetensorInfo *cw_t = archive.find(gpfx + "conv1d.weight");
      if (!cw_t)
        return Status::error(-1, "Missing GDN conv1d.weight");
      const auto *cw_s = reinterpret_cast<const uint16_t *>(cw_t->data);
      const int32_t dqkv_l = 2 * dk_l + dv_l;
      hs.resize(static_cast<size_t>(dqkv_l) * 4);
      std::memcpy(hs.data(), cw_s + static_cast<size_t>(dk_start) * 4,
                  static_cast<size_t>(dk_l) * 8);
      std::memcpy(hs.data() + static_cast<size_t>(dk_l) * 4,
                  cw_s + static_cast<size_t>(dk_full + dk_start) * 4,
                  static_cast<size_t>(dk_l) * 8);
      std::memcpy(hs.data() + static_cast<size_t>(2 * dk_l) * 4,
                  cw_s + static_cast<size_t>(2 * dk_full + dv_start) * 4,
                  static_cast<size_t>(dv_l) * 8);
      st = loader.copy_bf16_to_arena(hs.data(), static_cast<size_t>(dqkv_l) * 4,
                                     lw.gdn.conv1d_w);
      if (!st.is_ok())
        return st;
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));

      // Shard A_log (convert BF16/F32 -> FP32) and dt_bias (BF16).
      const SafetensorInfo *al_t = archive.find(gpfx + "A_log");
      const SafetensorInfo *dt_t = archive.find(gpfx + "dt_bias");
      if (!al_t || !dt_t)
        return Status::error(-1, "Missing A_log or dt_bias");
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
      st = loader.copy_f32_to_arena(a_log_f32.data(), hv_l, lw.gdn.A_log);
      if (!st.is_ok())
        return st;
      st = loader.copy_bf16_to_arena(
          reinterpret_cast<const uint16_t *>(dt_t->data) + hv_start, hv_l,
          lw.gdn.dt_bias);
      if (!st.is_ok())
        return st;
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));

      st = loader.load_bf16_tensor(archive, gpfx + "norm.weight",
                                   cfg.linear_value_head_dim, lw.gdn.norm_w);
      if (!st.is_ok())
        return st;

      st = loader.load_int8_linear_col_shard(archive, gpfx + "out_proj.weight",
                                             H, dv_full, dv_start, dv_l,
                                             lw.gdn.out_proj);
      if (!st.is_ok())
        return st;
    } else {
      lw.attn_idx = attn_counter++;
      st = loader.load_full_attn(archive, lpfx + "self_attn.", cfg,
                                 desc.attn_q_head_begin, desc.attn_q_head_count,
                                 desc.attn_kv_head_begin,
                                 desc.attn_kv_head_count, lw.attn);
      if (!st.is_ok())
        return st;
    }

    // 4. MLP sublayer GatedResidual + Shared/Router + EP2 NVFP4 Experts.
    st = loader.load_gated_residual(archive, lpfx + "mlp_hyper_connection.",
                                    true, hc_dim, cfg.hc_lowrank, lw.mlp_hc);
    if (!st.is_ok())
      return st;
    st = loader.load_shared_and_router(
        archive, lpfx + "mlp.", H, cfg.num_experts,
        cfg.shared_expert_intermediate_size, lw.moe_common);
    if (!st.is_ok())
      return st;
    st = loader.load_nvfp4_experts(archive, lpfx + "mlp.experts.", e_start,
                                   e_local, cfg.moe_intermediate_size, H,
                                   lw.nvfp4_experts);
    if (!st.is_ok())
      return st;
  }

  // 5. Final hyper_connection_mixer & TP2 lm_head.
  st = loader.load_gated_residual(
      archive, "model.language_model.hyper_connection_mixer.", false, hc_dim,
      cfg.hc_lowrank, out.final_mixer);
  if (!st.is_ok())
    return st;

  const SafetensorInfo *lmh = archive.find("lm_head.weight");
  if (!lmh || lmh->dtype != DType::BF16) {
    return Status::error(-1, "Missing lm_head.weight");
  }
  st = loader.load_int8_linear_from_host(
      reinterpret_cast<const uint16_t *>(lmh->data) +
          static_cast<size_t>(out.vocab_start) * H,
      out.vocab_local, H, out.lm_head, &out.lm_head_draft_i4);
  if (!st.is_ok())
    return st;

  // 6. Optional 1-layer MTP weights (mtp.*). Skipped when external DFlash2
  // drafter is enabled, freeing ~0.42 GB/GPU.
  if (load_builtin_mtp && archive.has("mtp.fc_embedding.weight")) {
    out.mtp.present = true;
    st = loader.load_bf16_tensor(archive, "mtp.pre_fc_norm_embedding.weight", H,
                                 out.mtp.pre_fc_norm_emb_w);
    if (!st.is_ok())
      return st;
    st = loader.load_bf16_tensor(archive, "mtp.pre_fc_norm_hidden.weight",
                                 hc_dim, out.mtp.pre_fc_norm_hid_w);
    if (!st.is_ok())
      return st;
    st = loader.load_int8_linear(archive, "mtp.fc_embedding.weight", H, H,
                                 out.mtp.fc_embedding);
    if (!st.is_ok())
      return st;
    st = loader.load_int8_linear(archive, "mtp.fc_hidden.weight", H, H,
                                 out.mtp.fc_hidden);
    if (!st.is_ok())
      return st;
    st = loader.load_gated_residual(archive,
                                    "mtp.layers.0.attn_hyper_connection.", true,
                                    hc_dim, cfg.hc_lowrank, out.mtp.attn_hc);
    if (!st.is_ok())
      return st;
    st = loader.load_full_attn(archive, "mtp.layers.0.self_attn.", cfg,
                               desc.attn_q_head_begin, desc.attn_q_head_count,
                               desc.attn_kv_head_begin, desc.attn_kv_head_count,
                               out.mtp.attn);
    if (!st.is_ok())
      return st;
    st = loader.load_gated_residual(archive,
                                    "mtp.layers.0.mlp_hyper_connection.", true,
                                    hc_dim, cfg.hc_lowrank, out.mtp.mlp_hc);
    if (!st.is_ok())
      return st;
    st = loader.load_shared_and_router(
        archive, "mtp.layers.0.mlp.", H, cfg.num_experts,
        cfg.shared_expert_intermediate_size, out.mtp.moe_common);
    if (!st.is_ok())
      return st;

    // Quantize local EP2 slice of MTP BF16 experts -> W8A8 INT8 (0.40 GB/GPU)!
    const SafetensorInfo *m_gu =
        archive.find("mtp.layers.0.mlp.experts.gate_up_proj");
    const SafetensorInfo *m_dn =
        archive.find("mtp.layers.0.mlp.experts.down_proj");
    if (!m_gu || !m_dn) {
      return Status::error(-1, "Missing MTP expert weights");
    }
    const int32_t gu_n = 2 * cfg.moe_intermediate_size; // 1024
    kernels::sm86::Sm86Int8LinearWeights tmp_gu{}, tmp_dn{};
    st = loader.load_int8_linear_from_host(
        reinterpret_cast<const uint16_t *>(m_gu->data) +
            static_cast<size_t>(e_start) * gu_n * H,
        e_local * gu_n, H, tmp_gu);
    if (!st.is_ok())
      return st;
    out.mtp.experts_gate_up_i8 = tmp_gu.weight;
    out.mtp.experts_gate_up_scales = tmp_gu.w_scales;

    st = loader.load_int8_linear_from_host(
        reinterpret_cast<const uint16_t *>(m_dn->data) +
            static_cast<size_t>(e_start) * H * cfg.moe_intermediate_size,
        e_local * H, cfg.moe_intermediate_size, tmp_dn);
    if (!st.is_ok())
      return st;
    out.mtp.experts_down_i8 = tmp_dn.weight;
    out.mtp.experts_down_scales = tmp_dn.w_scales;

    st = loader.load_gated_residual(archive, "mtp.hyper_connection_mixer.",
                                    false, hc_dim, cfg.hc_lowrank,
                                    out.mtp.final_mixer);
    if (!st.is_ok())
      return st;
  }

  EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
  return Status::ok();
}

Status load_qwen4_rank_weights(const SafetensorsArchive &archive,
                               const Qwen4Config &cfg, int32_t rank,
                               int32_t world_size, int32_t device_id,
                               StaticArena &weight_arena, Qwen4RankWeights &out,
                               cudaStream_t stream, bool load_builtin_mtp) {
  if (world_size <= 0 || rank < 0 || rank >= world_size ||
      (cfg.num_experts % world_size) != 0 ||
      (cfg.num_key_value_heads % world_size) != 0 ||
      (cfg.linear_num_key_heads % world_size) != 0 ||
      (cfg.vocab_size % world_size) != 0) {
    return Status::error(-1,
                         "Unsupported world_size for Qwen4 Plan B sharding");
  }
  Qwen4RankShardDesc desc;
  desc.rank = rank;
  desc.world_size = world_size;
  desc.device_id = device_id;
  desc.gdn_tp_rank = rank;
  desc.gdn_tp_size = world_size;
  desc.gdn_k_head_count = cfg.linear_num_key_heads / world_size;
  desc.gdn_k_head_begin = rank * desc.gdn_k_head_count;
  desc.gdn_v_head_count = cfg.linear_num_value_heads / world_size;
  desc.gdn_v_head_begin = rank * desc.gdn_v_head_count;
  desc.attn_tp_rank = rank;
  desc.attn_tp_size = world_size;
  desc.attn_q_head_count = cfg.num_attention_heads / world_size;
  desc.attn_q_head_begin = rank * desc.attn_q_head_count;
  desc.attn_kv_head_count = cfg.num_key_value_heads / world_size;
  desc.attn_kv_head_begin = rank * desc.attn_kv_head_count;
  desc.moe_ep_rank = rank;
  desc.moe_ep_size = world_size;
  desc.expert_count = cfg.num_experts / world_size;
  desc.expert_begin = rank * desc.expert_count;
  desc.lm_tp_rank = rank;
  desc.lm_tp_size = world_size;
  desc.vocab_count = cfg.vocab_size / world_size;
  desc.vocab_begin = rank * desc.vocab_count;
  return load_qwen4_rank_weights(archive, cfg, desc, weight_arena, out, stream,
                                 load_builtin_mtp);
}

} // namespace edgeng::models::qwen4_moe
