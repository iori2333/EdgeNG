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
    EDGENG_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    // Row-major Y[M, N] = X[M, K] * W[N, K]^T
    // Col-major Y^T[N, M] = W^T^T * X^T = (W_col)^T * X_col
    EDGENG_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N, w.out_features, M, w.in_features,
        &alpha, w.bf16, CUDA_R_16BF, w.in_features, x_bf16, CUDA_R_16BF,
        w.in_features, &beta, out_bf16, CUDA_R_16BF, w.out_features,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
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

class DFlash2WeightLoader {
public:
  DFlash2WeightLoader(int32_t device_id, bool use_bf16, StaticArena &arena,
                      cudaStream_t stream)
      : device_id_(device_id), use_bf16_(use_bf16), arena_(arena),
        stream_(stream) {}

  Status init(size_t max_bf16_elems) {
    if (!use_bf16_) {
      EDGENG_TRY(d_stage_.allocate(device_id_, max_bf16_elems));
    }
    return Status::ok();
  }

  Status load_bf16_raw(const void *host_src, size_t elems,
                       __nv_bfloat16 *&out_ptr) {
    out_ptr = arena_.alloc<__nv_bfloat16>(elems);
    if (!out_ptr) {
      return Status::oom("DFlash2 weight arena OOM (BF16)");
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
    out.i8.weight = arena_.alloc<int8_t>(static_cast<size_t>(N) * K);
    out.i8.w_scales = arena_.alloc<float>(static_cast<size_t>(N));
    if (!out.i8.weight || !out.i8.w_scales) {
      return Status::oom("DFlash2 weight arena OOM (INT8 linear)");
    }
    const int32_t max_rows =
        std::max<int32_t>(1, static_cast<int32_t>(d_stage_.size() / K));
    for (int32_t r0 = 0; r0 < N; r0 += max_rows) {
      const int32_t chunk_n = std::min(max_rows, N - r0);
      const size_t elems = static_cast<size_t>(chunk_n) * K;
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(
          d_stage_.data(), host_bf16 + static_cast<size_t>(r0) * K,
          elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream_));
      EDGENG_TRY(kernels::sm86::quantize_bf16_weights_per_channel_int8(
          d_stage_.data(), out.i8.weight + static_cast<size_t>(r0) * K,
          out.i8.w_scales + r0, chunk_n, K, stream_));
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
  DeviceBuffer<__nv_bfloat16> d_stage_;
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
  EDGENG_TRY(h_pred_.allocate(elems, flags));
  EDGENG_TRY(h_succ_.allocate(elems, flags));
  std::memcpy(h_pred_.data(), tp->data, bytes);
  std::memcpy(h_succ_.data(), ts->data, bytes);
  EDGENG_CUDA_CHECK(cudaHostGetDevicePointer(&d_pred_uva_, h_pred_.data(), 0));
  EDGENG_CUDA_CHECK(cudaHostGetDevicePointer(&d_succ_uva_, h_succ_.data(), 0));
  return Status::ok();
}

void DFlash2HostCodebooks::release() {
  h_pred_.reset();
  h_succ_.reset();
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
  EDGENG_TRY(loader.init(max_elems));

  // Global projection, norms, and selector hidden projection.
  EDGENG_TRY(
      loader.load_linear(archive, "fc.weight", H, cfg.num_taps() * H, out.fc));
  EDGENG_TRY(loader.load_bf16_tensor(archive, "hidden_norm.weight", H,
                                     out.hidden_norm_w));
  EDGENG_TRY(loader.load_bf16_tensor(archive, "norm.weight", H, out.norm_w));
  EDGENG_TRY(
      loader.load_linear(archive, "candidate_selector.hidden_projection.weight",
                         cfg.selector_rank, H, out.selector_hidden_proj));

  out.layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    auto &lw = out.layers[static_cast<size_t>(l)];
    const std::string pfx = "layers." + std::to_string(l) + ".";

    EDGENG_TRY(loader.load_bf16_tensor(archive, pfx + "input_layernorm.weight",
                                       H, lw.input_layernorm_w));
    EDGENG_TRY(loader.load_bf16_tensor(archive,
                                       pfx + "post_attention_layernorm.weight",
                                       H, lw.post_attention_layernorm_w));
    EDGENG_TRY(loader.load_bf16_tensor(archive, pfx + "self_attn.q_norm.weight",
                                       D, lw.q_norm_w));
    EDGENG_TRY(loader.load_bf16_tensor(archive, pfx + "self_attn.k_norm.weight",
                                       D, lw.k_norm_w));

    const size_t base_elems = static_cast<size_t>(2) * cfg.conv_kernel_size * H;
    EDGENG_TRY(loader.load_bf16_tensor(archive,
                                       pfx + "attention_conv.base_kernel",
                                       base_elems, lw.attn_conv_base));
    EDGENG_TRY(loader.load_linear(
        archive, pfx + "attention_conv.kernel_projection.weight", conv_proj_n,
        H, lw.attn_conv_proj));

    EDGENG_TRY(loader.load_bf16_tensor(archive, pfx + "mlp_conv.base_kernel",
                                       base_elems, lw.mlp_conv_base));
    EDGENG_TRY(loader.load_linear(archive,
                                  pfx + "mlp_conv.kernel_projection.weight",
                                  conv_proj_n, H, lw.mlp_conv_proj));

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
    EDGENG_TRY(loader.load_linear_from_host(qkv_host.data(), qkv_rows_l, H,
                                            lw.qkv_proj));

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

    EDGENG_TRY(loader.load_col_sharded_linear(
        archive, pfx + "self_attn.o_proj.weight", H,
        cfg.num_attention_heads * D, rank, world_size, lw.o_proj));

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
    EDGENG_TRY(loader.load_linear_from_host(gu_host.data(), 2 * I_l, H,
                                            lw.gate_up_proj));

    EDGENG_TRY(loader.load_col_sharded_linear(
        archive, pfx + "mlp.down_proj.weight", H, cfg.intermediate_size, rank,
        world_size, lw.down_proj));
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
    EDGENG_TRY(cublas.create(dev_id));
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
    slot_kv_rings[static_cast<size_t>(s)] = scratch_arena.alloc<__nv_bfloat16>(
        slot_kv_bytes / sizeof(__nv_bfloat16));
    if (!slot_kv_rings[static_cast<size_t>(s)]) {
      return Status::oom("Scratch arena OOM allocating DFlash2 KV ring");
    }
    EDGENG_CUDA_CHECK(cudaMemsetAsync(slot_kv_rings[static_cast<size_t>(s)], 0,
                                      slot_kv_bytes, stream));
  }

  const size_t ring_tbl_len = static_cast<size_t>(L) * kMaxSlots;
  d_k_ring_ptrs = scratch_arena.alloc<__nv_bfloat16 *>(ring_tbl_len);
  d_v_ring_ptrs = scratch_arena.alloc<__nv_bfloat16 *>(ring_tbl_len);
  EDGENG_TRY(h_k_ring_ptrs_pin.allocate(ring_tbl_len, cudaHostAllocDefault));
  EDGENG_TRY(h_v_ring_ptrs_pin.allocate(ring_tbl_len, cudaHostAllocDefault));
  d_anchor_tokens = scratch_arena.alloc<int32_t>(kMaxSlots);
  d_prefix_lens = scratch_arena.alloc<int32_t>(kMaxSlots);

  aux_hidden = scratch_arena.alloc<__nv_bfloat16>(
      static_cast<size_t>(max_chunk_tokens) * cfg.num_taps() * H);
  aux_i8 = scratch_arena.alloc<int8_t>(static_cast<size_t>(max_chunk_tokens) *
                                       cfg.num_taps() * H);
  aux_sc = scratch_arena.alloc<float>(static_cast<size_t>(max_chunk_tokens));
  ctx_hidden = scratch_arena.alloc<__nv_bfloat16>(
      static_cast<size_t>(max_chunk_tokens) * H);
  ctx_i8 =
      scratch_arena.alloc<int8_t>(static_cast<size_t>(max_chunk_tokens) * H);
  ctx_sc = scratch_arena.alloc<float>(static_cast<size_t>(max_chunk_tokens));
  kv_buf = scratch_arena.alloc<__nv_bfloat16>(
      static_cast<size_t>(max_chunk_tokens) * 2 * h_kv_l * D);

  const size_t kT = static_cast<size_t>(kMaxDraftTokens);
  const int32_t conv_proj_n =
      2 * cfg.conv_kernel_size * (H / cfg.conv_group_size);
  blk_h = scratch_arena.alloc<__nv_bfloat16>(kT * H);
  blk_res = scratch_arena.alloc<__nv_bfloat16>(kT * H);
  blk_conv = scratch_arena.alloc<__nv_bfloat16>(kT * H);
  blk_delta = scratch_arena.alloc<__nv_bfloat16>(kT * conv_proj_n);
  blk_qkv = scratch_arena.alloc<__nv_bfloat16>(kT * (h_q_l + 2 * h_kv_l) * D);
  blk_q = scratch_arena.alloc<__nv_bfloat16>(kT * h_q_l * D);
  blk_k = scratch_arena.alloc<__nv_bfloat16>(kT * h_kv_l * D);
  blk_v = scratch_arena.alloc<__nv_bfloat16>(kT * h_kv_l * D);
  blk_attn_out = scratch_arena.alloc<__nv_bfloat16>(kT * h_q_l * D);
  blk_gate_up = scratch_arena.alloc<__nv_bfloat16>(kT * 2 * I_l);
  blk_swiglu = scratch_arena.alloc<__nv_bfloat16>(kT * I_l);
  blk_sub_local = scratch_arena.alloc<__nv_bfloat16>(kT * H);
  blk_sub_reduced = scratch_arena.alloc<__nv_bfloat16>(kT * H);
  blk_pred_h = scratch_arena.alloc<__nv_bfloat16>(kT * H);
  blk_h_sel = scratch_arena.alloc<__nv_bfloat16>(kT * cfg.selector_rank);
  blk_i8 = scratch_arena.alloc<int8_t>(kT * std::max(H, I_l));
  blk_sc = scratch_arena.alloc<float>(kT);

  const size_t n_parts = kT * h_q_l * kernels::sm86::kDFlash2AttnSplits;
  ws.attn_part_m = scratch_arena.alloc<float>(n_parts);
  ws.attn_part_l = scratch_arena.alloc<float>(n_parts);
  ws.attn_part_o = scratch_arena.alloc<float>(n_parts * D);
  ws.cand_ids =
      scratch_arena.alloc<int32_t>(kT * kernels::sm86::kDFlash2MaxTopK);
  ws.unary_logits =
      scratch_arena.alloc<float>(kT * kernels::sm86::kDFlash2MaxTopK);
  ws.q_rows = scratch_arena.alloc<float>(kT * kernels::sm86::kDFlash2MaxTopK);
  ws.edge_scores = scratch_arena.alloc<float>(
      kT * kernels::sm86::kDFlash2MaxTopK * kernels::sm86::kDFlash2MaxTopK);

  if (!ws.edge_scores || !blk_i8 || !aux_hidden) {
    return Status::oom("Scratch arena OOM in DFlash2RankRuntime");
  }

  // Bind default slot 0 pointers.
  const int32_t s0 = 0;
  return bind_slots(std::span<const int32_t>{&s0, 1}, stream);
}

void DFlash2RankRuntime::destroy() {
  h_k_ring_ptrs_pin.reset();
  h_v_ring_ptrs_pin.reset();
  cublas.reset();
  active = false;
}

Status DFlash2RankRuntime::clear_slot(int32_t slot, cudaStream_t stream) {
  if (!active || slot < 0 || slot >= max_slots)
    return Status::ok();
  EDGENG_CUDA_CHECK(cudaMemsetAsync(slot_kv_rings[static_cast<size_t>(slot)], 0,
                                    slot_kv_bytes, stream));
  return Status::ok();
}

Status DFlash2RankRuntime::bind_slots(std::span<const int32_t> slot_ids,
                                      cudaStream_t stream) {
  const int32_t batch_size = static_cast<int32_t>(slot_ids.size());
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
  EDGENG_CUDA_CHECK(cudaMemcpyAsync(d_k_ring_ptrs, h_k_ring_ptrs_pin.data(),
                                    total * sizeof(__nv_bfloat16 *),
                                    cudaMemcpyHostToDevice, stream));
  EDGENG_CUDA_CHECK(cudaMemcpyAsync(d_v_ring_ptrs, h_v_ring_ptrs_pin.data(),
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
    EDGENG_TRY(kernels::sm86::launch_dflash2_quant_int8(
        aux_hidden, aux_i8, aux_sc, num_tokens, aux_dim, stream));
  }
  EDGENG_TRY(run_dflash2_linear(aux_hidden, aux_i8, aux_sc, ctx_hidden,
                                num_tokens, weights.fc, use_bf16_backbone,
                                cublas.get(), lin_ws, stream));

  EDGENG_TRY(kernels::sm86::launch_dflash2_rmsnorm(
      ctx_hidden, nullptr, weights.hidden_norm_w,
      use_bf16_backbone ? ctx_hidden : nullptr,
      use_bf16_backbone ? nullptr : ctx_i8,
      use_bf16_backbone ? nullptr : ctx_sc, num_tokens, H, cfg.rms_norm_eps,
      stream));

  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const auto &lw = weights.layers[static_cast<size_t>(l)];
    EDGENG_TRY(run_dflash2_linear(ctx_hidden, ctx_i8, ctx_sc, kv_buf,
                                  num_tokens, lw.kv_proj, use_bf16_backbone,
                                  cublas.get(), lin_ws, stream));
    EDGENG_TRY(kernels::sm86::launch_dflash2_context_kv_write(
        {.kv_in = kv_buf,
         .k_norm_w = lw.k_norm_w,
         .k_ring = k_ring_ptr(slot, l),
         .v_ring = v_ring_ptr(slot, l),
         .num_tokens = num_tokens,
         .h_kv_l = weights.h_kv_l,
         .head_dim = cfg.head_dim,
         .ring_cap = ring_cap,
         .pos_start_host = pos_start_host,
         .d_pos_start = d_pos_start,
         .d_num_valid = d_num_valid,
         .eps = cfg.rms_norm_eps,
         .rope_theta = cfg.rope_theta},
        stream));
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
    EDGENG_TRY(kernels::sm86::launch_dflash2_quant_int8(
        aux_hidden, aux_i8, aux_sc, total_t, aux_dim, stream));
  }
  EDGENG_TRY(run_dflash2_linear(aux_hidden, aux_i8, aux_sc, ctx_hidden, total_t,
                                weights.fc, use_bf16_backbone, cublas.get(),
                                lin_ws, stream));

  EDGENG_TRY(kernels::sm86::launch_dflash2_rmsnorm(
      ctx_hidden, nullptr, weights.hidden_norm_w,
      use_bf16_backbone ? ctx_hidden : nullptr,
      use_bf16_backbone ? nullptr : ctx_i8,
      use_bf16_backbone ? nullptr : ctx_sc, total_t, H, cfg.rms_norm_eps,
      stream));

  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const auto &lw = weights.layers[static_cast<size_t>(l)];
    EDGENG_TRY(run_dflash2_linear(ctx_hidden, ctx_i8, ctx_sc, kv_buf, total_t,
                                  lw.kv_proj, use_bf16_backbone, cublas.get(),
                                  lin_ws, stream));
    EDGENG_TRY(kernels::sm86::launch_dflash2_context_kv_write_batch(
        {.kv_in = kv_buf,
         .k_norm_w = lw.k_norm_w,
         .d_k_rings = d_k_ring_ptrs + static_cast<size_t>(l) * kMaxSlots,
         .d_v_rings = d_v_ring_ptrs + static_cast<size_t>(l) * kMaxSlots,
         .d_pos_starts = d_pos_starts,
         .d_num_valid = d_num_valid,
         .batch_size = batch_size,
         .stride_tokens = stride_tokens,
         .h_kv_l = weights.h_kv_l,
         .head_dim = cfg.head_dim,
         .ring_cap = ring_cap,
         .eps = cfg.rms_norm_eps,
         .rope_theta = cfg.rope_theta},
        stream));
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
  EDGENG_TRY(kernels::sm86::launch_dflash2_prepare_block_embeds(
      embed_table_uva, d_anchor_tokens, cfg.mask_token_id, batch_size,
      block_size, H, blk_res, stream));

  // Layer 0 input_layernorm (residual = blk_res, h = input_layernorm(blk_res)).
  EDGENG_TRY(kernels::sm86::launch_dflash2_rmsnorm(
      blk_res, nullptr, weights.layers[0].input_layernorm_w, blk_h,
      use_bf16_backbone ? nullptr : blk_i8,
      use_bf16_backbone ? nullptr : blk_sc, T, H, cfg.rms_norm_eps, stream));

  // 2. Five causal sliding-window GQA + grouped dynamic conv + SwiGLU layers.
  for (int32_t l = 0; l < L; ++l) {
    const auto &lw = weights.layers[static_cast<size_t>(l)];

    // 2a. Attention conv prepare: kernel_projection(blk_h) ->
    // grouped_conv(side=0)
    EDGENG_TRY(run_dflash2_linear(blk_h, blk_i8, blk_sc, blk_delta, T,
                                  lw.attn_conv_proj, use_bf16_backbone,
                                  cublas.get(), lin_ws, stream));
    EDGENG_TRY(kernels::sm86::launch_dflash2_grouped_conv(
        {.x = blk_h,
         .delta_all = blk_delta,
         .base_kernel = lw.attn_conv_base,
         .side = 0,
         .num_tokens = T,
         .hidden_size = H,
         .block_size = block_size,
         .taps = cfg.conv_kernel_size,
         .group_size = cfg.conv_group_size,
         .eps = cfg.rms_norm_eps,
         .out_bf16 = use_bf16_backbone ? blk_conv : nullptr,
         .out_int8 = use_bf16_backbone ? nullptr : blk_i8,
         .out_scales = use_bf16_backbone ? nullptr : blk_sc},
        stream));

    // 2b. Self-Attention: QKV -> QK-Norm + NeoX RoPE -> Sliding GQA -> o_proj
    //     -> TP2 AllReduce.
    EDGENG_TRY(run_dflash2_linear(blk_conv, blk_i8, blk_sc, blk_qkv, T,
                                  lw.qkv_proj, use_bf16_backbone, cublas.get(),
                                  lin_ws, stream));
    EDGENG_TRY(kernels::sm86::launch_dflash2_qk_norm_rope(
        {.qkv_in = blk_qkv,
         .q_norm_w = lw.q_norm_w,
         .k_norm_w = lw.k_norm_w,
         .d_prefix_lens = d_prefix_lens,
         .batch_size = batch_size,
         .block_size = block_size,
         .h_q_l = weights.h_q_l,
         .h_kv_l = weights.h_kv_l,
         .head_dim = D,
         .eps = cfg.rms_norm_eps,
         .rope_theta = cfg.rope_theta,
         .q_out = blk_q,
         .k_out = blk_k,
         .v_out = blk_v},
        stream));
    EDGENG_TRY(kernels::sm86::launch_dflash2_sliding_attn(
        {.q_blk = blk_q,
         .k_blk = blk_k,
         .v_blk = blk_v,
         .d_k_rings = d_k_ring_ptrs + static_cast<size_t>(l) * kMaxSlots,
         .d_v_rings = d_v_ring_ptrs + static_cast<size_t>(l) * kMaxSlots,
         .d_prefix_lens = d_prefix_lens,
         .batch_size = batch_size,
         .block_size = block_size,
         .h_q_l = weights.h_q_l,
         .h_kv_l = weights.h_kv_l,
         .head_dim = D,
         .window_size = cfg.sliding_window,
         .ring_cap = ring_cap,
         .ws = &ws,
         .attn_out = blk_attn_out},
        stream));

    if (!use_bf16_backbone) {
      EDGENG_TRY(kernels::sm86::launch_dflash2_quant_int8(
          blk_attn_out, blk_i8, blk_sc, T, weights.h_q_l * D, stream));
    }
    EDGENG_TRY(run_dflash2_linear(blk_attn_out, blk_i8, blk_sc, blk_sub_local,
                                  T, lw.o_proj, use_bf16_backbone, cublas.get(),
                                  lin_ws, stream));
    const __nv_bfloat16 *attn_reduced = blk_sub_local;
    if (comm != nullptr && world_size > 1) {
      EDGENG_TRY(comm->all_reduce_sum(blk_sub_local, blk_sub_reduced,
                                      static_cast<size_t>(T) * H, DType::BF16,
                                      rank, stream));
      attn_reduced = blk_sub_reduced;
    }

    // 2c. Fused attn_conv.finish + residual add + post_attention_layernorm!
    EDGENG_TRY(kernels::sm86::launch_dflash2_grouped_conv(
        {.x = attn_reduced,
         .delta_all = blk_delta,
         .base_kernel = lw.attn_conv_base,
         .side = 1,
         .num_tokens = T,
         .hidden_size = H,
         .block_size = block_size,
         .taps = cfg.conv_kernel_size,
         .group_size = cfg.conv_group_size,
         .residual_inout = blk_res,
         .norm_w = lw.post_attention_layernorm_w,
         .eps = cfg.rms_norm_eps,
         .out_bf16 = blk_h,
         .out_int8 = use_bf16_backbone ? nullptr : blk_i8,
         .out_scales = use_bf16_backbone ? nullptr : blk_sc},
        stream));

    // 2d. MLP conv prepare -> gate_up -> SwiGLU -> down -> TP2 AllReduce.
    EDGENG_TRY(run_dflash2_linear(blk_h, blk_i8, blk_sc, blk_delta, T,
                                  lw.mlp_conv_proj, use_bf16_backbone,
                                  cublas.get(), lin_ws, stream));
    EDGENG_TRY(kernels::sm86::launch_dflash2_grouped_conv(
        {.x = blk_h,
         .delta_all = blk_delta,
         .base_kernel = lw.mlp_conv_base,
         .side = 0,
         .num_tokens = T,
         .hidden_size = H,
         .block_size = block_size,
         .taps = cfg.conv_kernel_size,
         .group_size = cfg.conv_group_size,
         .eps = cfg.rms_norm_eps,
         .out_bf16 = use_bf16_backbone ? blk_conv : nullptr,
         .out_int8 = use_bf16_backbone ? nullptr : blk_i8,
         .out_scales = use_bf16_backbone ? nullptr : blk_sc},
        stream));

    EDGENG_TRY(run_dflash2_linear(blk_conv, blk_i8, blk_sc, blk_gate_up, T,
                                  lw.gate_up_proj, use_bf16_backbone,
                                  cublas.get(), lin_ws, stream));
    EDGENG_TRY(kernels::sm86::launch_dflash2_swiglu(
        blk_gate_up, use_bf16_backbone ? blk_swiglu : nullptr,
        use_bf16_backbone ? nullptr : blk_i8,
        use_bf16_backbone ? nullptr : blk_sc, T, weights.intermediate_l,
        stream));
    EDGENG_TRY(run_dflash2_linear(blk_swiglu, blk_i8, blk_sc, blk_sub_local, T,
                                  lw.down_proj, use_bf16_backbone, cublas.get(),
                                  lin_ws, stream));
    const __nv_bfloat16 *mlp_reduced = blk_sub_local;
    if (comm != nullptr && world_size > 1) {
      EDGENG_TRY(comm->all_reduce_sum(blk_sub_local, blk_sub_reduced,
                                      static_cast<size_t>(T) * H, DType::BF16,
                                      rank, stream));
      mlp_reduced = blk_sub_reduced;
    }

    // 2e. Fused mlp_conv.finish + residual add + next norm (either next
    //     layer's input_layernorm or final model.norm)!
    const __nv_bfloat16 *next_norm_w =
        (l + 1 < L)
            ? weights.layers[static_cast<size_t>(l + 1)].input_layernorm_w
            : weights.norm_w;
    EDGENG_TRY(kernels::sm86::launch_dflash2_grouped_conv(
        {.x = mlp_reduced,
         .delta_all = blk_delta,
         .base_kernel = lw.mlp_conv_base,
         .side = 1,
         .num_tokens = T,
         .hidden_size = H,
         .block_size = block_size,
         .taps = cfg.conv_kernel_size,
         .group_size = cfg.conv_group_size,
         .residual_inout = blk_res,
         .norm_w = next_norm_w,
         .eps = cfg.rms_norm_eps,
         .out_bf16 = blk_h,
         .out_int8 = (l + 1 < L && !use_bf16_backbone) ? blk_i8 : nullptr,
         .out_scales = (l + 1 < L && !use_bf16_backbone) ? blk_sc : nullptr},
        stream));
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
  EDGENG_TRY(kernels::sm86::launch_dflash2_quant_int8(pred_bf16, blk_i8, blk_sc,
                                                      M_pred, H, stream));

  // 4. Candidate selector hidden projection: [M_pred, 256].
  EDGENG_TRY(run_dflash2_linear(pred_bf16, blk_i8, blk_sc, blk_h_sel, M_pred,
                                weights.selector_hidden_proj, use_bf16_backbone,
                                cublas.get(), lin_ws, stream));

  // 5. Target LMHead -> local Top-32 -> TP2 packet exchange.
  if (use_int4_draft_lm_head && target_lm_head_i4.w_q4 != nullptr &&
      M_pred <= 8) {
    EDGENG_TRY(launch_qwen4_int4_g64_gemv(blk_i8, blk_sc, lm_logits_buf,
                                          target_lm_head_i4, stream, M_pred));
  } else {
    EDGENG_TRY(kernels::sm86::launch_int8_linear(
        blk_i8, blk_sc, lm_logits_buf, nullptr, M_pred, target_lm_head_i8,
        lin_ws, stream));
  }

  EDGENG_TRY(kernels::sm86::launch_tp2_local_topk(
      lm_logits_buf, nullptr, vocab_start, M_pred, vocab_local, local_pkts,
      topk_ws, stream));

  const kernels::sm86::LocalTopKPacket *p0 = local_pkts;
  const kernels::sm86::LocalTopKPacket *p1 = nullptr;
  if (pkt_exchanger.exchanger != nullptr) {
    const int32_t ex_rank =
        (pkt_exchanger.lm_rank >= 0) ? pkt_exchanger.lm_rank : rank;
    EDGENG_TRY(pkt_exchanger.exchanger->exchange(
        local_pkts, pkt_rank0, pkt_rank1, M_pred, ex_rank, stream));
    p0 = pkt_rank0;
    p1 = pkt_rank1;
  }

  // 6. Merge global Top-16 -> score K x K edges (Host UVA codebooks) -> walk!
  return kernels::sm86::launch_dflash2_selector_merge_score_walk(
      {.pkt_rank0 = p0,
       .pkt_rank1 = p1,
       .h_sel = blk_h_sel,
       .d_anchor_tokens = d_anchor_tokens,
       .predecessor_codebook = codebooks.pred_device_ptr(),
       .successor_codebook = codebooks.succ_device_ptr(),
       .d_rand_u = d_rand_u,
       .batch_size = batch_size,
       .gamma = gamma,
       .selector_rank = cfg.selector_rank,
       .top_k = cfg.selector_top_k,
       .output_multiplier = cfg.output_multiplier,
       .temperature = temperature,
       .d_temperatures = d_temperatures,
       .ws = &ws,
       .draft_tokens_out = d_draft_tokens_out,
       .draft_probs_out = d_draft_probs_out},
      stream);
}

} // namespace edgeng::models::qwen4_moe
