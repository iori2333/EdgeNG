#include "edgeng/models/qwen4_moe/dflash2.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "edgeng/common/cuda_utils.h"

namespace edgeng::models::qwen4_moe {

namespace {

// Packs `src [B, block_size, H]` positions `j = 1..block_size-1` into
// contiguous `dst [B * (block_size - 1), H]` for batched LMHead & selector.
__global__ void
dflash2_pack_pred_hidden_kernel(const __nv_bfloat16 *__restrict__ src,
                                __nv_bfloat16 *__restrict__ dst,
                                int32_t block_size, int32_t H) {
  const int32_t gamma = block_size - 1;
  const int32_t dst_row = static_cast<int32_t>(blockIdx.x);
  const int32_t b = dst_row / gamma;
  const int32_t e = dst_row - b * gamma;
  const int32_t src_row = b * block_size + (e + 1);
  const int32_t vec_h = H >> 3;
  const auto *s =
      reinterpret_cast<const uint4 *>(src + static_cast<size_t>(src_row) * H);
  auto *d = reinterpret_cast<uint4 *>(dst + static_cast<size_t>(dst_row) * H);
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < vec_h;
       i += static_cast<int32_t>(blockDim.x)) {
    d[i] = __ldg(s + i);
  }
}

Status run_dflash2_linear(const __nv_bfloat16 *x_bf16, const int8_t *x_i8,
                          const float *x_sc, __nv_bfloat16 *out_bf16, int32_t M,
                          const DFlash2LinearWeight &w, bool use_bf16,
                          cublasHandle_t cublas,
                          const kernels::sm86::Int8LinearWorkspace *lin_ws,
                          cudaStream_t stream) {
  if (M <= 0)
    return Status::ok();
  if (use_bf16) {
    if (!cublas || !w.bf16 || !x_bf16) {
      return Status::error(-1, "DFlash2 BF16 linear missing handle or buffer");
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t cst = cublasSetStream(cublas, stream);
    if (cst != CUBLAS_STATUS_SUCCESS) {
      return Status::error(-1, "cublasSetStream failed in DFlash2");
    }
    // Row-major Y[M, N] = X[M, K] * W[N, K]^T
    // Col-major Y^T[N, M] = W^T^T * X^T = (W_col)^T * X_col
    cst = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, w.out_features, M,
                       w.in_features, &alpha, w.bf16, CUDA_R_16BF,
                       w.in_features, x_bf16, CUDA_R_16BF, w.in_features, &beta,
                       out_bf16, CUDA_R_16BF, w.out_features,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (cst != CUBLAS_STATUS_SUCCESS) {
      return Status::error(-1, "cublasGemmEx failed in DFlash2");
    }
    return Status::ok();
  }
  return kernels::sm86::launch_int8_linear(x_i8, x_sc, out_bf16, nullptr, M,
                                           w.i8, lin_ws, stream);
}

const SafetensorInfo *
find_tensor_with_optional_model_prefix(const SafetensorsArchive &archive,
                                       const std::string &name) {
  if (const SafetensorInfo *t = archive.find(name)) {
    return t;
  }
  return archive.find("model." + name);
}

template <typename T> T *arena_alloc_typed(StaticArena &arena, size_t count) {
  return static_cast<T *>(arena.allocate(count * sizeof(T)));
}

class DFlash2WeightLoader {
public:
  DFlash2WeightLoader(int32_t device_id, bool use_bf16, StaticArena &arena,
                      cudaStream_t stream)
      : device_id_(device_id), use_bf16_(use_bf16), arena_(arena),
        stream_(stream) {}

  ~DFlash2WeightLoader() { release(); }

  Status init(size_t max_bf16_elems) {
    CudaDeviceGuard guard(device_id_);
    if (!use_bf16_) {
      EDGENG_CUDA_CHECK(
          cudaMalloc(&d_stage_, max_bf16_elems * sizeof(__nv_bfloat16)));
      stage_cap_ = max_bf16_elems;
    }
    return Status::ok();
  }

  void release() {
    CudaDeviceGuard guard(device_id_);
    if (d_stage_) {
      cudaFree(d_stage_);
      d_stage_ = nullptr;
    }
  }

  Status load_bf16_raw(const void *host_src, size_t elems,
                       __nv_bfloat16 *&out_ptr) {
    out_ptr = arena_alloc_typed<__nv_bfloat16>(arena_, elems);
    if (!out_ptr) {
      return Status::error(-1, "DFlash2 weight arena OOM (BF16)");
    }
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(out_ptr, host_src,
                                      elems * sizeof(__nv_bfloat16),
                                      cudaMemcpyHostToDevice, stream_));
    return Status::ok();
  }

  Status load_bf16_tensor(const SafetensorsArchive &archive,
                          const std::string &name, size_t expected_elems,
                          __nv_bfloat16 *&out_ptr) {
    const SafetensorInfo *t =
        find_tensor_with_optional_model_prefix(archive, name);
    if (!t || t->dtype != DType::BF16 ||
        t->nbytes != expected_elems * sizeof(__nv_bfloat16)) {
      return Status::error(-1, "Missing or mismatched DFlash2 BF16 tensor: " +
                                   name);
    }
    return load_bf16_raw(t->data, expected_elems, out_ptr);
  }

  Status load_linear_from_host(const uint16_t *host_bf16, int32_t N, int32_t K,
                               DFlash2LinearWeight &out) {
    out.out_features = N;
    out.in_features = K;
    if (use_bf16_) {
      return load_bf16_raw(host_bf16, static_cast<size_t>(N) * K, out.bf16);
    }
    out.i8.out_features = N;
    out.i8.in_features = K;
    out.i8.bias = nullptr;
    out.i8.weight =
        arena_alloc_typed<int8_t>(arena_, static_cast<size_t>(N) * K);
    out.i8.w_scales = arena_alloc_typed<float>(arena_, static_cast<size_t>(N));
    if (!out.i8.weight || !out.i8.w_scales) {
      return Status::error(-1, "DFlash2 weight arena OOM (INT8 linear)");
    }
    const int32_t max_rows =
        std::max<int32_t>(1, static_cast<int32_t>(stage_cap_ / K));
    for (int32_t r0 = 0; r0 < N; r0 += max_rows) {
      const int32_t chunk_n = std::min(max_rows, N - r0);
      const size_t elems = static_cast<size_t>(chunk_n) * K;
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(
          d_stage_, host_bf16 + static_cast<size_t>(r0) * K,
          elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream_));
      auto st = kernels::sm86::quantize_bf16_weights_per_channel_int8(
          d_stage_, out.i8.weight + static_cast<size_t>(r0) * K,
          out.i8.w_scales + r0, chunk_n, K, stream_);
      if (!st.is_ok())
        return st;
    }
    return Status::ok();
  }

  Status load_linear(const SafetensorsArchive &archive, const std::string &name,
                     int32_t N, int32_t K, DFlash2LinearWeight &out) {
    const SafetensorInfo *t =
        find_tensor_with_optional_model_prefix(archive, name);
    if (!t || t->dtype != DType::BF16 ||
        t->nbytes != static_cast<size_t>(N) * K * sizeof(__nv_bfloat16)) {
      return Status::error(-1, "Missing or mismatched DFlash2 linear: " + name);
    }
    return load_linear_from_host(reinterpret_cast<const uint16_t *>(t->data), N,
                                 K, out);
  }

  // Loads column-sharded [N, K_full] -> rank's [N, K_local] slice.
  Status load_col_sharded_linear(const SafetensorsArchive &archive,
                                 const std::string &name, int32_t N,
                                 int32_t K_full, int32_t rank,
                                 int32_t world_size, DFlash2LinearWeight &out) {
    const SafetensorInfo *t =
        find_tensor_with_optional_model_prefix(archive, name);
    if (!t || t->dtype != DType::BF16 ||
        t->nbytes != static_cast<size_t>(N) * K_full * sizeof(__nv_bfloat16)) {
      return Status::error(
          -1, "Missing or mismatched DFlash2 col-sharded linear: " + name);
    }
    const int32_t K_local = K_full / world_size;
    const int32_t col_off = rank * K_local;
    std::vector<uint16_t> packed(static_cast<size_t>(N) * K_local);
    const auto *src = reinterpret_cast<const uint16_t *>(t->data);
    for (int32_t r = 0; r < N; ++r) {
      std::memcpy(packed.data() + static_cast<size_t>(r) * K_local,
                  src + static_cast<size_t>(r) * K_full + col_off,
                  static_cast<size_t>(K_local) * sizeof(uint16_t));
    }
    return load_linear_from_host(packed.data(), N, K_local, out);
  }

private:
  int32_t device_id_ = 0;
  bool use_bf16_ = false;
  StaticArena &arena_;
  cudaStream_t stream_ = nullptr;
  __nv_bfloat16 *d_stage_ = nullptr;
  size_t stage_cap_ = 0;
};

} // namespace

Status load_dflash2_config(const std::string &draft_model_dir,
                           DFlash2Config &out) {
  namespace fs = std::filesystem;
  const fs::path cfg_path = fs::path(draft_model_dir) / "config.json";
  JsonValue root;
  auto st = parse_json_file(cfg_path.string(), root);
  if (!st.is_ok()) {
    return st;
  }

  out = DFlash2Config{};
  auto get_i32 = [](const JsonValue *obj, const char *key, int32_t &dst) {
    if (!obj || !obj->is_object())
      return;
    if (const JsonValue *v = obj->get(key)) {
      if (v->is_number())
        dst = static_cast<int32_t>(v->as_int(dst));
    }
  };
  auto get_f32 = [](const JsonValue *obj, const char *key, float &dst) {
    if (!obj || !obj->is_object())
      return;
    if (const JsonValue *v = obj->get(key)) {
      if (v->is_number())
        dst = static_cast<float>(v->as_double(dst));
    }
  };

  get_i32(&root, "hidden_size", out.hidden_size);
  get_i32(&root, "vocab_size", out.vocab_size);
  get_i32(&root, "num_hidden_layers", out.num_hidden_layers);
  get_i32(&root, "intermediate_size", out.intermediate_size);
  get_i32(&root, "num_attention_heads", out.num_attention_heads);
  get_i32(&root, "num_key_value_heads", out.num_key_value_heads);
  get_i32(&root, "head_dim", out.head_dim);
  get_i32(&root, "sliding_window", out.sliding_window);
  get_i32(&root, "max_position_embeddings", out.max_position_embeddings);
  get_f32(&root, "rms_norm_eps", out.rms_norm_eps);
  get_f32(&root, "rope_theta", out.rope_theta);
  get_i32(&root, "block_size", out.block_size);

  if (const JsonValue *dc = root.get("dflash_config")) {
    if (dc->is_object()) {
      get_i32(dc, "block_size", out.block_size);
      get_i32(dc, "mask_token_id", out.mask_token_id);
      get_i32(dc, "conv_kernel_size", out.conv_kernel_size);
      get_i32(dc, "conv_group_size", out.conv_group_size);
      get_i32(dc, "selector_rank", out.selector_rank);
      get_i32(dc, "selector_top_k", out.selector_top_k);
      get_f32(dc, "output_multiplier", out.output_multiplier);

      if (const JsonValue *tl = dc->get("target_layer_ids")) {
        if (tl->is_array() && !tl->arr_val.empty()) {
          out.target_layer_ids.clear();
          out.target_layer_ids.reserve(tl->arr_val.size());
          for (const auto &e : tl->arr_val) {
            out.target_layer_ids.push_back(static_cast<int32_t>(e.as_int()));
          }
        }
      }
    }
  }

  if (out.hidden_size != 2048 || out.head_dim != 128 ||
      out.sliding_window <= 0 ||
      (out.sliding_window & (out.sliding_window - 1)) != 0 ||
      out.block_size < 2 || out.block_size > 8 || out.num_taps() <= 0) {
    return Status::error(-1, "Unsupported DFlash2 config geometry");
  }
  return Status::ok();
}

Status DFlash2HostCodebooks::load(const SafetensorsArchive &archive,
                                  const DFlash2Config &cfg) {
  release();
  const size_t elems = static_cast<size_t>(cfg.vocab_size) * cfg.selector_rank;
  const size_t bytes = elems * sizeof(__nv_bfloat16);

  const SafetensorInfo *tp = find_tensor_with_optional_model_prefix(
      archive, "candidate_selector.predecessor_codebook");
  const SafetensorInfo *ts = find_tensor_with_optional_model_prefix(
      archive, "candidate_selector.successor_codebook");
  if (!tp || !ts || tp->dtype != DType::BF16 || ts->dtype != DType::BF16 ||
      tp->nbytes != bytes || ts->nbytes != bytes) {
    return Status::error(
        -1, "Missing or invalid DFlash2 candidate_selector codebooks");
  }

  const unsigned flags = cudaHostAllocMapped | cudaHostAllocPortable;
  EDGENG_CUDA_CHECK(cudaHostAlloc(&h_pred_, bytes, flags));
  EDGENG_CUDA_CHECK(cudaHostAlloc(&h_succ_, bytes, flags));
  std::memcpy(h_pred_, tp->data, bytes);
  std::memcpy(h_succ_, ts->data, bytes);
  EDGENG_CUDA_CHECK(cudaHostGetDevicePointer(&d_pred_uva_, h_pred_, 0));
  EDGENG_CUDA_CHECK(cudaHostGetDevicePointer(&d_succ_uva_, h_succ_, 0));
  return Status::ok();
}

void DFlash2HostCodebooks::release() {
  if (h_pred_) {
    cudaFreeHost(h_pred_);
    h_pred_ = nullptr;
  }
  if (h_succ_) {
    cudaFreeHost(h_succ_);
    h_succ_ = nullptr;
  }
  d_pred_uva_ = nullptr;
  d_succ_uva_ = nullptr;
}

size_t dflash2_slot_kv_bytes(const DFlash2Config &cfg, int32_t world_size) {
  const int32_t h_kv_l = std::max(1, cfg.num_key_value_heads / world_size);
  return static_cast<size_t>(cfg.num_hidden_layers) * 2ULL *
         static_cast<size_t>(cfg.sliding_window) * h_kv_l * cfg.head_dim *
         sizeof(__nv_bfloat16);
}

Status load_dflash2_rank_weights(const SafetensorsArchive &archive,
                                 const DFlash2Config &cfg, int32_t rank,
                                 int32_t world_size, int32_t device_id,
                                 bool use_bf16_backbone,
                                 StaticArena &weight_arena,
                                 DFlash2RankWeights &out, cudaStream_t stream) {
  CudaDeviceGuard guard(device_id);
  out = DFlash2RankWeights{};
  out.loaded = true;
  out.use_bf16_backbone = use_bf16_backbone;
  out.rank = rank;
  out.world_size = world_size;

  if ((cfg.num_attention_heads % world_size) != 0 ||
      (cfg.num_key_value_heads % world_size) != 0 ||
      (cfg.intermediate_size % world_size) != 0) {
    return Status::error(-1,
                         "DFlash2 heads/intermediate must divide world_size");
  }

  const int32_t H = cfg.hidden_size;
  const int32_t D = cfg.head_dim;
  const int32_t h_q_l = cfg.num_attention_heads / world_size;
  const int32_t h_kv_l = cfg.num_key_value_heads / world_size;
  const int32_t I_l = cfg.intermediate_size / world_size;
  const int32_t num_groups = H / cfg.conv_group_size;
  const int32_t conv_proj_n = 2 * cfg.conv_kernel_size * num_groups;

  out.h_q_l = h_q_l;
  out.h_kv_l = h_kv_l;
  out.intermediate_l = I_l;

  DFlash2WeightLoader loader(device_id, use_bf16_backbone, weight_arena,
                             stream);
  const size_t max_elems =
      std::max<size_t>(static_cast<size_t>(H) * cfg.num_taps() * H,
                       static_cast<size_t>(2 * I_l) * H);
  auto st = loader.init(max_elems);
  if (!st.is_ok())
    return st;

  // Global projection, norms, and selector hidden projection.
  st = loader.load_linear(archive, "fc.weight", H, cfg.num_taps() * H, out.fc);
  if (!st.is_ok())
    return st;
  st = loader.load_bf16_tensor(archive, "hidden_norm.weight", H,
                               out.hidden_norm_w);
  if (!st.is_ok())
    return st;
  st = loader.load_bf16_tensor(archive, "norm.weight", H, out.norm_w);
  if (!st.is_ok())
    return st;
  st =
      loader.load_linear(archive, "candidate_selector.hidden_projection.weight",
                         cfg.selector_rank, H, out.selector_hidden_proj);
  if (!st.is_ok())
    return st;

  out.layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    auto &lw = out.layers[static_cast<size_t>(l)];
    const std::string pfx = "layers." + std::to_string(l) + ".";

    st = loader.load_bf16_tensor(archive, pfx + "input_layernorm.weight", H,
                                 lw.input_layernorm_w);
    if (!st.is_ok())
      return st;
    st = loader.load_bf16_tensor(archive,
                                 pfx + "post_attention_layernorm.weight", H,
                                 lw.post_attention_layernorm_w);
    if (!st.is_ok())
      return st;
    st = loader.load_bf16_tensor(archive, pfx + "self_attn.q_norm.weight", D,
                                 lw.q_norm_w);
    if (!st.is_ok())
      return st;
    st = loader.load_bf16_tensor(archive, pfx + "self_attn.k_norm.weight", D,
                                 lw.k_norm_w);
    if (!st.is_ok())
      return st;

    const size_t base_elems = static_cast<size_t>(2) * cfg.conv_kernel_size * H;
    st = loader.load_bf16_tensor(archive, pfx + "attention_conv.base_kernel",
                                 base_elems, lw.attn_conv_base);
    if (!st.is_ok())
      return st;
    st = loader.load_linear(archive,
                            pfx + "attention_conv.kernel_projection.weight",
                            conv_proj_n, H, lw.attn_conv_proj);
    if (!st.is_ok())
      return st;

    st = loader.load_bf16_tensor(archive, pfx + "mlp_conv.base_kernel",
                                 base_elems, lw.mlp_conv_base);
    if (!st.is_ok())
      return st;
    st = loader.load_linear(archive, pfx + "mlp_conv.kernel_projection.weight",
                            conv_proj_n, H, lw.mlp_conv_proj);
    if (!st.is_ok())
      return st;

    // Fused TP2 QKV projection: [q_size_l, k_size_l, v_size_l] x H.
    const SafetensorInfo *tq = find_tensor_with_optional_model_prefix(
        archive, pfx + "self_attn.q_proj.weight");
    const SafetensorInfo *tk = find_tensor_with_optional_model_prefix(
        archive, pfx + "self_attn.k_proj.weight");
    const SafetensorInfo *tv = find_tensor_with_optional_model_prefix(
        archive, pfx + "self_attn.v_proj.weight");
    if (!tq || !tk || !tv || tq->dtype != DType::BF16 ||
        tk->dtype != DType::BF16 || tv->dtype != DType::BF16) {
      return Status::error(-1, "Missing DFlash2 q/k/v_proj in layer " +
                                   std::to_string(l));
    }
    const int32_t q_rows_l = h_q_l * D;
    const int32_t kv_rows_l = h_kv_l * D;
    const int32_t qkv_rows_l = q_rows_l + 2 * kv_rows_l;
    std::vector<uint16_t> qkv_host(static_cast<size_t>(qkv_rows_l) * H);
    const auto *qp = reinterpret_cast<const uint16_t *>(tq->data) +
                     static_cast<size_t>(rank) * q_rows_l * H;
    const auto *kp = reinterpret_cast<const uint16_t *>(tk->data) +
                     static_cast<size_t>(rank) * kv_rows_l * H;
    const auto *vp = reinterpret_cast<const uint16_t *>(tv->data) +
                     static_cast<size_t>(rank) * kv_rows_l * H;
    std::memcpy(qkv_host.data(), qp,
                static_cast<size_t>(q_rows_l) * H * sizeof(uint16_t));
    std::memcpy(qkv_host.data() + static_cast<size_t>(q_rows_l) * H, kp,
                static_cast<size_t>(kv_rows_l) * H * sizeof(uint16_t));
    std::memcpy(qkv_host.data() + static_cast<size_t>(q_rows_l + kv_rows_l) * H,
                vp, static_cast<size_t>(kv_rows_l) * H * sizeof(uint16_t));
    st = loader.load_linear_from_host(qkv_host.data(), qkv_rows_l, H,
                                      lw.qkv_proj);
    if (!st.is_ok())
      return st;

    // Zero-copy slice of K+V rows for context KV materialization.
    lw.kv_proj.out_features = 2 * kv_rows_l;
    lw.kv_proj.in_features = H;
    if (use_bf16_backbone) {
      lw.kv_proj.bf16 = lw.qkv_proj.bf16 + static_cast<size_t>(q_rows_l) * H;
    } else {
      lw.kv_proj.i8.out_features = 2 * kv_rows_l;
      lw.kv_proj.i8.in_features = H;
      lw.kv_proj.i8.weight =
          lw.qkv_proj.i8.weight + static_cast<size_t>(q_rows_l) * H;
      lw.kv_proj.i8.w_scales = lw.qkv_proj.i8.w_scales + q_rows_l;
      lw.kv_proj.i8.bias = nullptr;
    }

    st = loader.load_col_sharded_linear(
        archive, pfx + "self_attn.o_proj.weight", H,
        cfg.num_attention_heads * D, rank, world_size, lw.o_proj);
    if (!st.is_ok())
      return st;

    // Fused TP2 gate_up_proj: [I_l (gate), I_l (up)] x H.
    const SafetensorInfo *tg = find_tensor_with_optional_model_prefix(
        archive, pfx + "mlp.gate_proj.weight");
    const SafetensorInfo *tu = find_tensor_with_optional_model_prefix(
        archive, pfx + "mlp.up_proj.weight");
    if (!tg || !tu || tg->dtype != DType::BF16 || tu->dtype != DType::BF16) {
      return Status::error(-1, "Missing DFlash2 gate/up_proj in layer " +
                                   std::to_string(l));
    }
    std::vector<uint16_t> gu_host(static_cast<size_t>(2 * I_l) * H);
    const auto *gp = reinterpret_cast<const uint16_t *>(tg->data) +
                     static_cast<size_t>(rank) * I_l * H;
    const auto *up = reinterpret_cast<const uint16_t *>(tu->data) +
                     static_cast<size_t>(rank) * I_l * H;
    std::memcpy(gu_host.data(), gp,
                static_cast<size_t>(I_l) * H * sizeof(uint16_t));
    std::memcpy(gu_host.data() + static_cast<size_t>(I_l) * H, up,
                static_cast<size_t>(I_l) * H * sizeof(uint16_t));
    st = loader.load_linear_from_host(gu_host.data(), 2 * I_l, H,
                                      lw.gate_up_proj);
    if (!st.is_ok())
      return st;

    st = loader.load_col_sharded_linear(archive, pfx + "mlp.down_proj.weight",
                                        H, cfg.intermediate_size, rank,
                                        world_size, lw.down_proj);
    if (!st.is_ok())
      return st;
  }

  EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
  return Status::ok();
}

Status DFlash2RankRuntime::init_runtime(
    const DFlash2Config &dcfg, int32_t dev_id, int32_t rk, int32_t ws_size,
    int32_t num_slots, int32_t max_chunk, bool bf16_backbone,
    bool int4_draft_head, StaticArena &scratch_arena, cudaStream_t stream) {
  CudaDeviceGuard guard(dev_id);
  active = true;
  use_bf16_backbone = bf16_backbone;
  use_int4_draft_lm_head = int4_draft_head;
  device_id = dev_id;
  rank = rk;
  world_size = ws_size;
  max_slots = num_slots;
  max_chunk_tokens = max_chunk;
  cfg = dcfg;
  ring_cap = cfg.sliding_window;

  if (use_bf16_backbone && !cublas) {
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
      return Status::error(-1, "cublasCreate failed for DFlash2");
    }
  }

  const int32_t H = cfg.hidden_size;
  const int32_t D = cfg.head_dim;
  const int32_t L = cfg.num_hidden_layers;
  const int32_t h_q_l = weights.h_q_l;
  const int32_t h_kv_l = weights.h_kv_l;
  const int32_t I_l = weights.intermediate_l;

  slot_kv_bytes = dflash2_slot_kv_bytes(cfg, world_size);
  layer_half_elems = static_cast<size_t>(ring_cap) * h_kv_l * D;
  slot_kv_rings.resize(static_cast<size_t>(max_slots), nullptr);
  for (int32_t s = 0; s < max_slots; ++s) {
    slot_kv_rings[static_cast<size_t>(s)] = arena_alloc_typed<__nv_bfloat16>(
        scratch_arena, slot_kv_bytes / sizeof(__nv_bfloat16));
    if (!slot_kv_rings[static_cast<size_t>(s)]) {
      return Status::error(-1, "Scratch arena OOM allocating DFlash2 KV ring");
    }
    EDGENG_CUDA_CHECK(cudaMemsetAsync(slot_kv_rings[static_cast<size_t>(s)], 0,
                                      slot_kv_bytes, stream));
  }

  d_k_ring_ptrs = arena_alloc_typed<__nv_bfloat16 *>(
      scratch_arena, static_cast<size_t>(L) * kMaxSlots);
  d_v_ring_ptrs = arena_alloc_typed<__nv_bfloat16 *>(
      scratch_arena, static_cast<size_t>(L) * kMaxSlots);
  EDGENG_CUDA_CHECK(cudaHostAlloc(&h_k_ring_ptrs_pin,
                                  static_cast<size_t>(L) * kMaxSlots *
                                      sizeof(__nv_bfloat16 *),
                                  cudaHostAllocDefault));
  EDGENG_CUDA_CHECK(cudaHostAlloc(&h_v_ring_ptrs_pin,
                                  static_cast<size_t>(L) * kMaxSlots *
                                      sizeof(__nv_bfloat16 *),
                                  cudaHostAllocDefault));
  d_anchor_tokens = arena_alloc_typed<int32_t>(scratch_arena, kMaxSlots);
  d_prefix_lens = arena_alloc_typed<int32_t>(scratch_arena, kMaxSlots);

  aux_hidden = arena_alloc_typed<__nv_bfloat16>(
      scratch_arena,
      static_cast<size_t>(max_chunk_tokens) * cfg.num_taps() * H);
  aux_i8 = arena_alloc_typed<int8_t>(scratch_arena,
                                     static_cast<size_t>(max_chunk_tokens) *
                                         cfg.num_taps() * H);
  aux_sc = arena_alloc_typed<float>(scratch_arena,
                                    static_cast<size_t>(max_chunk_tokens));
  ctx_hidden = arena_alloc_typed<__nv_bfloat16>(
      scratch_arena, static_cast<size_t>(max_chunk_tokens) * H);
  ctx_i8 = arena_alloc_typed<int8_t>(scratch_arena,
                                     static_cast<size_t>(max_chunk_tokens) * H);
  ctx_sc = arena_alloc_typed<float>(scratch_arena,
                                    static_cast<size_t>(max_chunk_tokens));
  kv_buf = arena_alloc_typed<__nv_bfloat16>(
      scratch_arena, static_cast<size_t>(max_chunk_tokens) * 2 * h_kv_l * D);

  const size_t kT = static_cast<size_t>(kMaxDraftTokens);
  const int32_t conv_proj_n =
      2 * cfg.conv_kernel_size * (H / cfg.conv_group_size);
  blk_h = arena_alloc_typed<__nv_bfloat16>(scratch_arena, kT * H);
  blk_res = arena_alloc_typed<__nv_bfloat16>(scratch_arena, kT * H);
  blk_conv = arena_alloc_typed<__nv_bfloat16>(scratch_arena, kT * H);
  blk_delta = arena_alloc_typed<__nv_bfloat16>(scratch_arena, kT * conv_proj_n);
  blk_qkv = arena_alloc_typed<__nv_bfloat16>(scratch_arena,
                                             kT * (h_q_l + 2 * h_kv_l) * D);
  blk_q = arena_alloc_typed<__nv_bfloat16>(scratch_arena, kT * h_q_l * D);
  blk_k = arena_alloc_typed<__nv_bfloat16>(scratch_arena, kT * h_kv_l * D);
  blk_v = arena_alloc_typed<__nv_bfloat16>(scratch_arena, kT * h_kv_l * D);
  blk_attn_out =
      arena_alloc_typed<__nv_bfloat16>(scratch_arena, kT * h_q_l * D);
  blk_gate_up = arena_alloc_typed<__nv_bfloat16>(scratch_arena, kT * 2 * I_l);
  blk_swiglu = arena_alloc_typed<__nv_bfloat16>(scratch_arena, kT * I_l);
  blk_sub_local = arena_alloc_typed<__nv_bfloat16>(scratch_arena, kT * H);
  blk_sub_reduced = arena_alloc_typed<__nv_bfloat16>(scratch_arena, kT * H);
  blk_pred_h = arena_alloc_typed<__nv_bfloat16>(scratch_arena, kT * H);
  blk_h_sel =
      arena_alloc_typed<__nv_bfloat16>(scratch_arena, kT * cfg.selector_rank);
  blk_i8 = arena_alloc_typed<int8_t>(scratch_arena, kT * std::max(H, I_l));
  blk_sc = arena_alloc_typed<float>(scratch_arena, kT);

  const size_t n_parts = kT * h_q_l * kernels::sm86::kDFlash2AttnSplits;
  ws.attn_part_m = arena_alloc_typed<float>(scratch_arena, n_parts);
  ws.attn_part_l = arena_alloc_typed<float>(scratch_arena, n_parts);
  ws.attn_part_o = arena_alloc_typed<float>(scratch_arena, n_parts * D);
  ws.cand_ids = arena_alloc_typed<int32_t>(scratch_arena,
                                           kT * kernels::sm86::kDFlash2MaxTopK);
  ws.unary_logits = arena_alloc_typed<float>(
      scratch_arena, kT * kernels::sm86::kDFlash2MaxTopK);
  ws.q_rows = arena_alloc_typed<float>(scratch_arena,
                                       kT * kernels::sm86::kDFlash2MaxTopK);
  ws.edge_scores = arena_alloc_typed<float>(
      scratch_arena,
      kT * kernels::sm86::kDFlash2MaxTopK * kernels::sm86::kDFlash2MaxTopK);

  if (!ws.edge_scores || !blk_i8 || !aux_hidden) {
    return Status::error(-1, "Scratch arena OOM in DFlash2RankRuntime");
  }

  // Bind default slot 0 pointers.
  int32_t s0 = 0;
  return bind_slots(&s0, 1, stream);
}

void DFlash2RankRuntime::destroy() {
  if (h_k_ring_ptrs_pin) {
    cudaFreeHost(h_k_ring_ptrs_pin);
    h_k_ring_ptrs_pin = nullptr;
  }
  if (h_v_ring_ptrs_pin) {
    cudaFreeHost(h_v_ring_ptrs_pin);
    h_v_ring_ptrs_pin = nullptr;
  }
  if (cublas) {
    CudaDeviceGuard guard(device_id);
    cublasDestroy(cublas);
    cublas = nullptr;
  }
  active = false;
}

Status DFlash2RankRuntime::clear_slot(int32_t slot, cudaStream_t stream) {
  if (!active || slot < 0 || slot >= max_slots)
    return Status::ok();
  EDGENG_CUDA_CHECK(cudaMemsetAsync(slot_kv_rings[static_cast<size_t>(slot)], 0,
                                    slot_kv_bytes, stream));
  return Status::ok();
}

Status DFlash2RankRuntime::bind_slots(const int32_t *slot_ids,
                                      int32_t batch_size, cudaStream_t stream) {
  if (!active || batch_size <= 0)
    return Status::ok();
  if (batch_size == bound_batch_size) {
    bool same = true;
    for (int32_t b = 0; b < batch_size; ++b) {
      if (bound_slot_ids[b] != slot_ids[b]) {
        same = false;
        break;
      }
    }
    if (same)
      return Status::ok();
  }
  const int32_t L = cfg.num_hidden_layers;
  const size_t total = static_cast<size_t>(L) * kMaxSlots;
  for (int32_t l = 0; l < L; ++l) {
    for (int32_t b = 0; b < batch_size; ++b) {
      h_k_ring_ptrs_pin[static_cast<size_t>(l) * kMaxSlots + b] =
          k_ring_ptr(slot_ids[b], l);
      h_v_ring_ptrs_pin[static_cast<size_t>(l) * kMaxSlots + b] =
          v_ring_ptr(slot_ids[b], l);
    }
  }
  EDGENG_CUDA_CHECK(cudaMemcpyAsync(d_k_ring_ptrs, h_k_ring_ptrs_pin,
                                    total * sizeof(__nv_bfloat16 *),
                                    cudaMemcpyHostToDevice, stream));
  EDGENG_CUDA_CHECK(cudaMemcpyAsync(d_v_ring_ptrs, h_v_ring_ptrs_pin,
                                    total * sizeof(__nv_bfloat16 *),
                                    cudaMemcpyHostToDevice, stream));
  bound_batch_size = batch_size;
  for (int32_t b = 0; b < batch_size; ++b) {
    bound_slot_ids[b] = slot_ids[b];
  }
  return Status::ok();
}

Status DFlash2RankRuntime::materialize_context_kv_single(
    int32_t slot, int32_t num_tokens, int32_t pos_start_host,
    const int32_t *d_pos_start, const int32_t *d_num_valid,
    const kernels::sm86::Int8LinearWorkspace *lin_ws, cudaStream_t stream) {
  if (!active || num_tokens <= 0)
    return Status::ok();
  const int32_t H = cfg.hidden_size;
  const int32_t aux_dim = cfg.num_taps() * H;

  if (!use_bf16_backbone) {
    auto st = kernels::sm86::launch_dflash2_quant_int8(
        aux_hidden, aux_i8, aux_sc, num_tokens, aux_dim, stream);
    if (!st.is_ok())
      return st;
  }
  auto st =
      run_dflash2_linear(aux_hidden, aux_i8, aux_sc, ctx_hidden, num_tokens,
                         weights.fc, use_bf16_backbone, cublas, lin_ws, stream);
  if (!st.is_ok())
    return st;

  st = kernels::sm86::launch_dflash2_rmsnorm(
      ctx_hidden, nullptr, weights.hidden_norm_w,
      use_bf16_backbone ? ctx_hidden : nullptr,
      use_bf16_backbone ? nullptr : ctx_i8,
      use_bf16_backbone ? nullptr : ctx_sc, num_tokens, H, cfg.rms_norm_eps,
      stream);
  if (!st.is_ok())
    return st;

  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const auto &lw = weights.layers[static_cast<size_t>(l)];
    st = run_dflash2_linear(ctx_hidden, ctx_i8, ctx_sc, kv_buf, num_tokens,
                            lw.kv_proj, use_bf16_backbone, cublas, lin_ws,
                            stream);
    if (!st.is_ok())
      return st;
    st = kernels::sm86::launch_dflash2_context_kv_write(
        kv_buf, lw.k_norm_w, k_ring_ptr(slot, l), v_ring_ptr(slot, l),
        num_tokens, weights.h_kv_l, cfg.head_dim, ring_cap, pos_start_host,
        d_pos_start, d_num_valid, cfg.rms_norm_eps, cfg.rope_theta, stream);
    if (!st.is_ok())
      return st;
  }
  return Status::ok();
}

Status DFlash2RankRuntime::materialize_context_kv_batch(
    int32_t batch_size, int32_t stride_tokens, const int32_t *d_pos_starts,
    const int32_t *d_num_valid,
    const kernels::sm86::Int8LinearWorkspace *lin_ws, cudaStream_t stream) {
  if (!active || batch_size <= 0 || stride_tokens <= 0)
    return Status::ok();
  const int32_t total_t = batch_size * stride_tokens;
  const int32_t H = cfg.hidden_size;
  const int32_t aux_dim = cfg.num_taps() * H;

  if (!use_bf16_backbone) {
    auto st = kernels::sm86::launch_dflash2_quant_int8(
        aux_hidden, aux_i8, aux_sc, total_t, aux_dim, stream);
    if (!st.is_ok())
      return st;
  }
  auto st =
      run_dflash2_linear(aux_hidden, aux_i8, aux_sc, ctx_hidden, total_t,
                         weights.fc, use_bf16_backbone, cublas, lin_ws, stream);
  if (!st.is_ok())
    return st;

  st = kernels::sm86::launch_dflash2_rmsnorm(
      ctx_hidden, nullptr, weights.hidden_norm_w,
      use_bf16_backbone ? ctx_hidden : nullptr,
      use_bf16_backbone ? nullptr : ctx_i8,
      use_bf16_backbone ? nullptr : ctx_sc, total_t, H, cfg.rms_norm_eps,
      stream);
  if (!st.is_ok())
    return st;

  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const auto &lw = weights.layers[static_cast<size_t>(l)];
    st = run_dflash2_linear(ctx_hidden, ctx_i8, ctx_sc, kv_buf, total_t,
                            lw.kv_proj, use_bf16_backbone, cublas, lin_ws,
                            stream);
    if (!st.is_ok())
      return st;
    st = kernels::sm86::launch_dflash2_context_kv_write_batch(
        kv_buf, lw.k_norm_w, d_k_ring_ptrs + static_cast<size_t>(l) * kMaxSlots,
        d_v_ring_ptrs + static_cast<size_t>(l) * kMaxSlots, d_pos_starts,
        d_num_valid, batch_size, stride_tokens, weights.h_kv_l, cfg.head_dim,
        ring_cap, cfg.rms_norm_eps, cfg.rope_theta, stream);
    if (!st.is_ok())
      return st;
  }
  return Status::ok();
}

Status DFlash2RankRuntime::draft_step(
    int32_t batch_size, int32_t block_size,
    const __nv_bfloat16 *embed_table_uva, const DFlash2HostCodebooks &codebooks,
    const kernels::sm86::Sm86Int8LinearWeights &target_lm_head_i8,
    const Qwen4Int4G64Weights &target_lm_head_i4, int32_t vocab_start,
    int32_t vocab_local, __nv_bfloat16 *lm_logits_buf,
    kernels::sm86::LocalTopKWorkspace *topk_ws,
    kernels::sm86::LocalTopKPacket *local_pkts,
    kernels::sm86::LocalTopKPacket *pkt_rank0,
    kernels::sm86::LocalTopKPacket *pkt_rank1,
    const DFlash2PacketExchanger &pkt_exchanger, ICommunicator *comm,
    const kernels::sm86::Int8LinearWorkspace *lin_ws, const float *d_rand_u,
    float temperature, int32_t *d_draft_tokens_out, float *d_draft_probs_out,
    cudaStream_t stream, const float *d_temperatures) {
  if (!active || batch_size <= 0 || block_size < 2)
    return Status::ok();

  const int32_t T = batch_size * block_size;
  const int32_t gamma = block_size - 1;
  const int32_t M_pred = batch_size * gamma;
  const int32_t H = cfg.hidden_size;
  const int32_t D = cfg.head_dim;
  const int32_t L = cfg.num_hidden_layers;

  // 1. Prepare [B * block_size, H] BF16 embeddings directly from Host UVA.
  auto st = kernels::sm86::launch_dflash2_prepare_block_embeds(
      embed_table_uva, d_anchor_tokens, cfg.mask_token_id, batch_size,
      block_size, H, blk_res, stream);
  if (!st.is_ok())
    return st;

  // Layer 0 input_layernorm (residual = blk_res, h = input_layernorm(blk_res)).
  st = kernels::sm86::launch_dflash2_rmsnorm(
      blk_res, nullptr, weights.layers[0].input_layernorm_w, blk_h,
      use_bf16_backbone ? nullptr : blk_i8,
      use_bf16_backbone ? nullptr : blk_sc, T, H, cfg.rms_norm_eps, stream);
  if (!st.is_ok())
    return st;

  // 2. Five causal sliding-window GQA + grouped dynamic conv + SwiGLU layers.
  for (int32_t l = 0; l < L; ++l) {
    const auto &lw = weights.layers[static_cast<size_t>(l)];

    // 2a. Attention conv prepare: kernel_projection(blk_h) ->
    // grouped_conv(side=0)
    st = run_dflash2_linear(blk_h, blk_i8, blk_sc, blk_delta, T,
                            lw.attn_conv_proj, use_bf16_backbone, cublas,
                            lin_ws, stream);
    if (!st.is_ok())
      return st;
    st = kernels::sm86::launch_dflash2_grouped_conv(
        blk_h, blk_delta, lw.attn_conv_base, 0, T, H, block_size,
        cfg.conv_kernel_size, cfg.conv_group_size, nullptr, nullptr,
        cfg.rms_norm_eps, use_bf16_backbone ? blk_conv : nullptr,
        use_bf16_backbone ? nullptr : blk_i8,
        use_bf16_backbone ? nullptr : blk_sc, stream);
    if (!st.is_ok())
      return st;

    // 2b. Self-Attention: QKV -> QK-Norm + NeoX RoPE -> Sliding GQA -> o_proj
    //     -> TP2 AllReduce.
    st = run_dflash2_linear(blk_conv, blk_i8, blk_sc, blk_qkv, T, lw.qkv_proj,
                            use_bf16_backbone, cublas, lin_ws, stream);
    if (!st.is_ok())
      return st;
    st = kernels::sm86::launch_dflash2_qk_norm_rope(
        blk_qkv, lw.q_norm_w, lw.k_norm_w, d_prefix_lens, batch_size,
        block_size, weights.h_q_l, weights.h_kv_l, D, cfg.rms_norm_eps,
        cfg.rope_theta, blk_q, blk_k, blk_v, stream);
    if (!st.is_ok())
      return st;
    st = kernels::sm86::launch_dflash2_sliding_attn(
        blk_q, blk_k, blk_v, d_k_ring_ptrs + static_cast<size_t>(l) * kMaxSlots,
        d_v_ring_ptrs + static_cast<size_t>(l) * kMaxSlots, d_prefix_lens,
        batch_size, block_size, weights.h_q_l, weights.h_kv_l, D,
        cfg.sliding_window, ring_cap, ws, blk_attn_out, stream);
    if (!st.is_ok())
      return st;

    if (!use_bf16_backbone) {
      st = kernels::sm86::launch_dflash2_quant_int8(
          blk_attn_out, blk_i8, blk_sc, T, weights.h_q_l * D, stream);
      if (!st.is_ok())
        return st;
    }
    st = run_dflash2_linear(blk_attn_out, blk_i8, blk_sc, blk_sub_local, T,
                            lw.o_proj, use_bf16_backbone, cublas, lin_ws,
                            stream);
    if (!st.is_ok())
      return st;
    const __nv_bfloat16 *attn_reduced = blk_sub_local;
    if (comm != nullptr && world_size > 1) {
      st = comm->all_reduce_sum(blk_sub_local, blk_sub_reduced,
                                static_cast<size_t>(T) * H, DType::BF16, rank,
                                stream);
      if (!st.is_ok())
        return st;
      attn_reduced = blk_sub_reduced;
    }

    // 2c. Fused attn_conv.finish + residual add + post_attention_layernorm!
    st = kernels::sm86::launch_dflash2_grouped_conv(
        attn_reduced, blk_delta, lw.attn_conv_base, 1, T, H, block_size,
        cfg.conv_kernel_size, cfg.conv_group_size, blk_res,
        lw.post_attention_layernorm_w, cfg.rms_norm_eps, blk_h,
        use_bf16_backbone ? nullptr : blk_i8,
        use_bf16_backbone ? nullptr : blk_sc, stream);
    if (!st.is_ok())
      return st;

    // 2d. MLP conv prepare -> gate_up -> SwiGLU -> down -> TP2 AllReduce.
    st = run_dflash2_linear(blk_h, blk_i8, blk_sc, blk_delta, T,
                            lw.mlp_conv_proj, use_bf16_backbone, cublas, lin_ws,
                            stream);
    if (!st.is_ok())
      return st;
    st = kernels::sm86::launch_dflash2_grouped_conv(
        blk_h, blk_delta, lw.mlp_conv_base, 0, T, H, block_size,
        cfg.conv_kernel_size, cfg.conv_group_size, nullptr, nullptr,
        cfg.rms_norm_eps, use_bf16_backbone ? blk_conv : nullptr,
        use_bf16_backbone ? nullptr : blk_i8,
        use_bf16_backbone ? nullptr : blk_sc, stream);
    if (!st.is_ok())
      return st;

    st = run_dflash2_linear(blk_conv, blk_i8, blk_sc, blk_gate_up, T,
                            lw.gate_up_proj, use_bf16_backbone, cublas, lin_ws,
                            stream);
    if (!st.is_ok())
      return st;
    st = kernels::sm86::launch_dflash2_swiglu(
        blk_gate_up, use_bf16_backbone ? blk_swiglu : nullptr,
        use_bf16_backbone ? nullptr : blk_i8,
        use_bf16_backbone ? nullptr : blk_sc, T, weights.intermediate_l,
        stream);
    if (!st.is_ok())
      return st;
    st = run_dflash2_linear(blk_swiglu, blk_i8, blk_sc, blk_sub_local, T,
                            lw.down_proj, use_bf16_backbone, cublas, lin_ws,
                            stream);
    if (!st.is_ok())
      return st;
    const __nv_bfloat16 *mlp_reduced = blk_sub_local;
    if (comm != nullptr && world_size > 1) {
      st = comm->all_reduce_sum(blk_sub_local, blk_sub_reduced,
                                static_cast<size_t>(T) * H, DType::BF16, rank,
                                stream);
      if (!st.is_ok())
        return st;
      mlp_reduced = blk_sub_reduced;
    }

    // 2e. Fused mlp_conv.finish + residual add + next norm (either next
    //     layer's input_layernorm or final model.norm)!
    const __nv_bfloat16 *next_norm_w =
        (l + 1 < L)
            ? weights.layers[static_cast<size_t>(l + 1)].input_layernorm_w
            : weights.norm_w;
    st = kernels::sm86::launch_dflash2_grouped_conv(
        mlp_reduced, blk_delta, lw.mlp_conv_base, 1, T, H, block_size,
        cfg.conv_kernel_size, cfg.conv_group_size, blk_res, next_norm_w,
        cfg.rms_norm_eps, blk_h,
        (l + 1 < L && !use_bf16_backbone) ? blk_i8 : nullptr,
        (l + 1 < L && !use_bf16_backbone) ? blk_sc : nullptr, stream);
    if (!st.is_ok())
      return st;
  }

  // 3. Extract the `B * (block_size - 1)` non-anchor hidden rows `pred_hidden`.
  const __nv_bfloat16 *pred_bf16 = nullptr;
  if (batch_size == 1) {
    pred_bf16 = blk_h + H; // zero-copy slice [1..block_size-1]
  } else {
    dflash2_pack_pred_hidden_kernel<<<M_pred, 256, 0, stream>>>(
        blk_h, blk_pred_h, block_size, H);
    EDGENG_CUDA_CHECK(cudaGetLastError());
    pred_bf16 = blk_pred_h;
  }

  // Quantize `pred_hidden` once for target LMHead (and selector proj if W8A8).
  st = kernels::sm86::launch_dflash2_quant_int8(pred_bf16, blk_i8, blk_sc,
                                                M_pred, H, stream);
  if (!st.is_ok())
    return st;

  // 4. Candidate selector hidden projection: [M_pred, 256].
  st = run_dflash2_linear(pred_bf16, blk_i8, blk_sc, blk_h_sel, M_pred,
                          weights.selector_hidden_proj, use_bf16_backbone,
                          cublas, lin_ws, stream);
  if (!st.is_ok())
    return st;

  // 5. Target LMHead -> local Top-32 -> TP2 packet exchange.
  if (use_int4_draft_lm_head && target_lm_head_i4.w_q4 != nullptr &&
      M_pred <= 8) {
    st = launch_qwen4_int4_g64_gemv(blk_i8, blk_sc, lm_logits_buf,
                                    target_lm_head_i4, stream, M_pred);
  } else {
    st = kernels::sm86::launch_int8_linear(blk_i8, blk_sc, lm_logits_buf,
                                           nullptr, M_pred, target_lm_head_i8,
                                           lin_ws, stream);
  }
  if (!st.is_ok())
    return st;

  st = kernels::sm86::launch_tp2_local_topk(lm_logits_buf, nullptr, vocab_start,
                                            M_pred, vocab_local, local_pkts,
                                            topk_ws, stream);
  if (!st.is_ok())
    return st;

  const kernels::sm86::LocalTopKPacket *p0 = local_pkts;
  const kernels::sm86::LocalTopKPacket *p1 = nullptr;
  if (pkt_exchanger.exchange_fn != nullptr) {
    const int32_t ex_rank =
        (pkt_exchanger.lm_rank >= 0) ? pkt_exchanger.lm_rank : rank;
    st = pkt_exchanger.exchange_fn(pkt_exchanger.ctx, local_pkts, pkt_rank0,
                                   pkt_rank1, M_pred, ex_rank, stream);
    if (!st.is_ok())
      return st;
    p0 = pkt_rank0;
    p1 = pkt_rank1;
  }

  // 6. Merge global Top-16 -> score K x K edges (Host UVA codebooks) -> walk!
  return kernels::sm86::launch_dflash2_selector_merge_score_walk(
      p0, p1, blk_h_sel, d_anchor_tokens, codebooks.pred_device_ptr(),
      codebooks.succ_device_ptr(), d_rand_u, batch_size, gamma,
      cfg.selector_rank, cfg.selector_top_k, cfg.output_multiplier, temperature,
      ws, d_draft_tokens_out, d_draft_probs_out, stream, d_temperatures);
}

} // namespace edgeng::models::qwen4_moe
