#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <unistd.h>
#include <vector>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/common/host_utils.h"
#include "edgeng/io/safetensors.h"
#include "edgeng/models/qwen4_moe/arch_dispatch.h"
#include "edgeng/models/qwen4_moe/config.h"
#include "edgeng/models/qwen4_moe/parallel_plan.h"
#include "edgeng/models/qwen4_moe/ple_host_table.h"
#include "edgeng/models/qwen4_moe/prefix_cache.h"
#include "edgeng/models/qwen4_moe/qwen4_ops.h"
#include "edgeng/models/qwen4_moe/vision_encoder.h"
#include "edgeng/spi/model_runner.h"

using namespace edgeng;
using namespace edgeng::models::qwen4_moe;

namespace {

inline float f_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float f_silu(float x) { return x / (1.0f + std::exp(-x)); }

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  return dot / (std::sqrt(na * nb) + 1e-12);
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

std::vector<__nv_bfloat16> rand_bf16(size_t n, float scale, std::mt19937 &rng) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<__nv_bfloat16> v(n);
  for (size_t i = 0; i < n; ++i)
    v[i] = __float2bfloat16(dist(rng));
  return v;
}

std::vector<float> bf16_to_f32(const std::vector<__nv_bfloat16> &v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i)
    out[i] = __bfloat162float(v[i]);
  return out;
}

template <typename T> T *gpu_alloc_copy(const std::vector<T> &h) {
  T *d = nullptr;
  cudaMalloc(&d, h.size() * sizeof(T));
  cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
  return d;
}

template <typename T> T *gpu_alloc(size_t n) {
  T *d = nullptr;
  cudaMalloc(&d, n * sizeof(T));
  cudaMemset(d, 0, n * sizeof(T));
  return d;
}

void *gpu_alloc_bytes(size_t bytes) {
  void *d = nullptr;
  cudaMalloc(&d, bytes > 0 ? bytes : 16);
  if (bytes > 0)
    cudaMemset(d, 0, bytes);
  return d;
}

template <typename KernelsT> struct OwnedQuantWeight {
  void *data_buf = nullptr;
  void *scale_buf = nullptr;
  typename KernelsT::LinearWeight view{};

  void init(const KernelsT &kops, const __nv_bfloat16 *d_bf16, int32_t N,
            int32_t K) {
    const auto fp = kops.weight_footprint(N, K);
    data_buf = gpu_alloc_bytes(fp.data_bytes);
    scale_buf = gpu_alloc_bytes(fp.scale_bytes);
    view = kops.bind_weight(N, K, data_buf, scale_buf);
    kops.quantize_weight_rows(d_bf16, view, 0, N, nullptr);
  }
  ~OwnedQuantWeight() {
    if (data_buf)
      cudaFree(data_buf);
    if (scale_buf)
      cudaFree(scale_buf);
  }
};

template <typename KernelsT> struct OwnedQuantAct {
  void *data_buf = nullptr;
  void *scale_buf = nullptr;
  typename KernelsT::QuantAct view{};

  void init(const KernelsT &kops, int32_t M, int32_t K) {
    data_buf = gpu_alloc_bytes(kops.act_data_bytes(M, K));
    scale_buf = gpu_alloc_bytes(kops.act_scale_bytes(M, K));
    view = kops.bind_act(data_buf, scale_buf);
  }
  ~OwnedQuantAct() {
    if (data_buf)
      cudaFree(data_buf);
    if (scale_buf)
      cudaFree(scale_buf);
  }
};

template <typename Qwen4T> struct OwnedDraftLmHead {
  void *data_buf = nullptr;
  void *scale_buf = nullptr;
  typename Qwen4T::DraftLmHeadWeights view{};

  Status init(const Qwen4T &qops, const __nv_bfloat16 *d_bf16, int32_t N,
              int32_t K) {
    const auto fp = qops.draft_lm_head_footprint(N, K);
    data_buf = gpu_alloc_bytes(fp.data_bytes);
    scale_buf = gpu_alloc_bytes(fp.scale_bytes);
    view = qops.bind_draft_lm_head(N, K, data_buf, scale_buf);
    return qops.quantize_draft_lm_head_bf16_rows(d_bf16, view, 0, N, nullptr);
  }
  ~OwnedDraftLmHead() {
    if (data_buf)
      cudaFree(data_buf);
    if (scale_buf)
      cudaFree(scale_buf);
  }
};

// ============================================================================
// Test 1: Qwen4GatedResidual (with and without fused PostInject)
// ============================================================================
template <typename KernelsT, typename Qwen4T>
bool test_gated_residual_impl(const KernelsT &kops, const Qwen4T &qops,
                              std::mt19937 &rng) {
  constexpr int32_t T = 6;
  constexpr int32_t H = 2048;
  constexpr int32_t H4 = 8192;
  constexpr int32_t R = 256;
  constexpr float eps = 1e-6f;

  auto h_xhc = rand_bf16(T * H4, 0.5f, rng);
  auto h_sub = rand_bf16(T * H, 0.3f, rng);
  auto h_shr = rand_bf16(T * H, 0.2f, rng);
  std::vector<float> h_sg(T), h_prev_a(T * 4);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  for (int i = 0; i < T; ++i)
    h_sg[i] = u(rng);
  for (int i = 0; i < T * 4; ++i)
    h_prev_a[i] = 0.5f + 0.5f * u(rng);

  auto h_norm_w = rand_bf16(H4, 0.2f, rng);
  auto h_inj_w = rand_bf16(4 * H4, 0.05f, rng);
  auto h_down_bf = rand_bf16(R * H4, 0.05f, rng);
  auto h_up_bf = rand_bf16(H4 * R, 0.05f, rng);

  // CPU FP64 Reference.
  auto ref_xhc = bf16_to_f32(h_xhc);
  auto f_sub = bf16_to_f32(h_sub);
  auto f_shr = bf16_to_f32(h_shr);
  auto f_nw = bf16_to_f32(h_norm_w);
  auto f_iw = bf16_to_f32(h_inj_w);
  auto f_dw = bf16_to_f32(h_down_bf);
  auto f_uw = bf16_to_f32(h_up_bf);

  std::vector<float> ref_out(T * H, 0.0f);
  std::vector<float> ref_next_a(T * 4, 0.0f);

  for (int t = 0; t < T; ++t) {
    float sg = f_sigmoid(h_sg[t]);
    for (int s = 0; s < 4; ++s) {
      float al = h_prev_a[t * 4 + s];
      for (int d = 0; d < H; ++d) {
        float y = f_sub[t * H + d] + sg * f_shr[t * H + d];
        ref_xhc[t * H4 + s * H + d] += al * y;
      }
    }
    // 4 independent 2048-dim RMSNorms.
    std::vector<float> xn(H4);
    for (int s = 0; s < 4; ++s) {
      double sq = 0.0;
      for (int d = 0; d < H; ++d) {
        double v = ref_xhc[t * H4 + s * H + d];
        sq += v * v;
      }
      double inv = 1.0 / std::sqrt(sq / H + eps);
      for (int d = 0; d < H; ++d) {
        int idx = s * H + d;
        xn[idx] =
            static_cast<float>(ref_xhc[t * H4 + idx] * inv * (1.0 + f_nw[idx]));
      }
    }
    for (int s = 0; s < 4; ++s) {
      double dot = 0.0;
      for (int i = 0; i < H4; ++i)
        dot += xn[i] * f_iw[s * H4 + i];
      ref_next_a[t * 4 + s] = 2.0f * f_sigmoid(static_cast<float>(dot * 0.25));
    }
    std::vector<float> wd(R);
    for (int r = 0; r < R; ++r) {
      double dot = 0.0;
      for (int i = 0; i < H4; ++i)
        dot += xn[i] * f_dw[r * H4 + i];
      wd[r] = f_silu(static_cast<float>(dot * 0.25));
    }
    std::vector<float> wu(H4);
    for (int i = 0; i < H4; ++i) {
      double dot = 0.0;
      for (int r = 0; r < R; ++r)
        dot += wd[r] * f_uw[i * R + r];
      wu[i] = f_sigmoid(static_cast<float>(dot));
    }
    for (int d = 0; d < H; ++d) {
      double acc = 0.0;
      for (int s = 0; s < 4; ++s)
        acc += wu[s * H + d] * xn[s * H + d];
      ref_out[t * H + d] = static_cast<float>(acc * 0.25);
    }
  }

  // GPU execution.
  auto *d_xhc = gpu_alloc_copy(h_xhc);
  auto *d_sub = gpu_alloc_copy(h_sub);
  auto *d_shr = gpu_alloc_copy(h_shr);
  auto *d_sg = gpu_alloc_copy(h_sg);
  auto *d_pa = gpu_alloc_copy(h_prev_a);
  auto *d_nw = gpu_alloc_copy(h_norm_w);
  auto *d_iw = gpu_alloc_copy(h_inj_w);
  auto *d_dbf = gpu_alloc_copy(h_down_bf);
  auto *d_ubf = gpu_alloc_copy(h_up_bf);

  OwnedQuantWeight<KernelsT> w_down, w_up;
  w_down.init(kops, d_dbf, R, H4);
  w_up.init(kops, d_ubf, H4, R);

  OwnedQuantAct<KernelsT> xn_q, dn_q, out_q;
  xn_q.init(kops, T, H4);
  dn_q.init(kops, T, R);
  out_q.init(kops, T, H);

  Qwen4GatedResidualWorkspace<KernelsT> ws{};
  ws.x_norm_bf16 = gpu_alloc<__nv_bfloat16>(T * H4);
  ws.x_norm_quant = xn_q.view;
  ws.down_bf16 = gpu_alloc<__nv_bfloat16>(T * R);
  ws.down_quant = dn_q.view;
  ws.up_bf16 = gpu_alloc<__nv_bfloat16>(T * H4);
  kernels::LinearWorkspace lws{gpu_alloc<float>(T * H4 * 8), T * H4 * 8};

  auto *d_out_bf = gpu_alloc<__nv_bfloat16>(T * H);
  auto *d_next_a = gpu_alloc<float>(T * 4);

  auto st = qops.launch_gated_residual({.x_hc = d_xhc,
                                        .prev_sub_out = d_sub,
                                        .prev_shared_out = d_shr,
                                        .prev_shared_gate_logit = d_sg,
                                        .prev_alpha_inj = d_pa,
                                        .hc_norm_w = d_nw,
                                        .block_inject_w = d_iw,
                                        .down_w = &w_down.view,
                                        .up_w = &w_up.view,
                                        .out_bf16 = d_out_bf,
                                        .out_quant = out_q.view,
                                        .next_alpha_inj = d_next_a,
                                        .num_tokens = T,
                                        .eps = eps,
                                        .ws = &ws,
                                        .lin_ws = &lws},
                                       nullptr);
  cudaDeviceSynchronize();
  if (!st.is_ok()) {
    std::printf("GatedResidual launch failed: %s\n", st.message.c_str());
    return false;
  }

  std::vector<__nv_bfloat16> h_out_bf(T * H), h_xhc_out(T * H4);
  std::vector<float> h_na(T * 4);
  cudaMemcpy(h_out_bf.data(), d_out_bf, T * H * 2, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_xhc_out.data(), d_xhc, T * H4 * 2, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_na.data(), d_next_a, T * 4 * 4, cudaMemcpyDeviceToHost);

  const double cos_out = cosine_sim(bf16_to_f32(h_out_bf), ref_out);
  const double cos_xhc = cosine_sim(bf16_to_f32(h_xhc_out), ref_xhc);
  const float err_a = max_abs_diff(h_na, ref_next_a);
  std::printf("[Test 1] Qwen4GatedResidual+PostInject: cos_out=%.6f "
              "cos_xhc=%.6f max_err_alpha=%.6f\n",
              cos_out, cos_xhc, err_a);

  cudaFree(d_xhc);
  cudaFree(d_sub);
  cudaFree(d_shr);
  cudaFree(d_sg);
  cudaFree(d_pa);
  cudaFree(d_nw);
  cudaFree(d_iw);
  cudaFree(d_dbf);
  cudaFree(d_ubf);
  cudaFree(ws.x_norm_bf16);
  cudaFree(ws.down_bf16);
  cudaFree(ws.up_bf16);
  cudaFree(lws.splitk_acc);
  cudaFree(d_out_bf);
  cudaFree(d_next_a);

  return cos_out > 0.999 && cos_xhc > 0.9999 && err_a < 1e-2f;
}

bool test_gated_residual(std::mt19937 &rng) {
  bool ok = false;
  auto st = dispatch_current_device_qwen4_arch([&](auto kops, auto qops) {
    ok = test_gated_residual_impl(kops, qops, rng);
    return Status::ok();
  });
  return st.is_ok() && ok;
}

// ============================================================================
// Test 2: Layer 1 PLE (Dilated Conv k=4 d=3 + Sqrt-Sign Gate + Verify/Commit)
// ============================================================================
template <typename KernelsT>
bool test_ple_layer_impl(const KernelsT &kops, std::mt19937 &rng) {
  constexpr int32_t T = 12;
  constexpr int32_t H = 2048;
  constexpr int32_t H4 = 8192;
  constexpr int32_t S = 9;
  constexpr float eps = 1e-6f;

  auto h_xhc0 = rand_bf16(T * H4, 0.4f, rng);
  auto h_emb = rand_bf16(T * H, 0.4f, rng);
  auto h_kw = rand_bf16(H4 * H, 0.04f, rng);
  auto h_vw = rand_bf16(H * H, 0.04f, rng);
  auto h_nk = rand_bf16(H4, 0.2f, rng);
  auto h_nq = rand_bf16(H4, 0.2f, rng);
  auto h_nc = rand_bf16(H4, 0.2f, rng);
  auto h_cw = rand_bf16(H4 * 4, 0.3f, rng);
  auto h_state0 = rand_bf16(H4 * S, 0.2f, rng);

  auto *d_kw_bf = gpu_alloc_copy(h_kw);
  auto *d_vw_bf = gpu_alloc_copy(h_vw);
  OwnedQuantWeight<KernelsT> w_k, w_v;
  w_k.init(kops, d_kw_bf, H4, H);
  w_v.init(kops, d_vw_bf, H, H);

  auto *d_nk = gpu_alloc_copy(h_nk);
  auto *d_nq = gpu_alloc_copy(h_nq);
  auto *d_nc = gpu_alloc_copy(h_nc);
  auto *d_cw = gpu_alloc_copy(h_cw);

  OwnedQuantAct<KernelsT> emb_q;
  emb_q.init(kops, T, H);
  Qwen4PleWorkspace<KernelsT> ws{};
  ws.emb_quant = emb_q.view;
  ws.k_bf16 = gpu_alloc<__nv_bfloat16>(T * H4);
  ws.v_bf16 = gpu_alloc<__nv_bfloat16>(T * H);
  ws.gv_bf16 = gpu_alloc<__nv_bfloat16>(T * H4);
  ws.gv_normed = gpu_alloc<__nv_bfloat16>(T * H4);
  kernels::LinearWorkspace lws{gpu_alloc<float>(T * H4 * 8), T * H4 * 8};

  // Run full 12-token update in one shot.
  auto *d_xhc_full = gpu_alloc_copy(h_xhc0);
  auto *d_emb_full = gpu_alloc_copy(h_emb);
  auto *d_st_full = gpu_alloc_copy(h_state0);
  auto st = launch_qwen4_ple_layer(
      kops,
      Qwen4PleLayerArgs<KernelsT>{.x_hc = d_xhc_full,
                                  .ple_emb_bf16 = d_emb_full,
                                  .key_proj = &w_k.view,
                                  .value_proj = &w_v.view,
                                  .norm_key_w = d_nk,
                                  .norm_query_w = d_nq,
                                  .norm_conv_w = d_nc,
                                  .conv1d_w = d_cw,
                                  .ple_conv_state = d_st_full,
                                  .num_tokens = T,
                                  .eps = eps,
                                  .update_conv_state = true,
                                  .ws = &ws,
                                  .lin_ws = &lws},
      nullptr);
  cudaDeviceSynchronize();
  if (!st.is_ok())
    return false;

  // Run split: first 5 tokens (commit), then read-only verify 7 tokens + commit
  // 4 tokens, then last 3 tokens -> MUST match full 12-token output & state!
  auto *d_xhc_split = gpu_alloc_copy(h_xhc0);
  auto *d_st_split = gpu_alloc_copy(h_state0);
  launch_qwen4_ple_layer(
      kops,
      Qwen4PleLayerArgs<KernelsT>{.x_hc = d_xhc_split,
                                  .ple_emb_bf16 = d_emb_full,
                                  .key_proj = &w_k.view,
                                  .value_proj = &w_v.view,
                                  .norm_key_w = d_nk,
                                  .norm_query_w = d_nq,
                                  .norm_conv_w = d_nc,
                                  .conv1d_w = d_cw,
                                  .ple_conv_state = d_st_split,
                                  .num_tokens = 5,
                                  .eps = eps,
                                  .update_conv_state = true,
                                  .ws = &ws,
                                  .lin_ws = &lws},
      nullptr);
  // Read-only verify tokens [5..11] (7 tokens), then commit only 4 tokens!
  launch_qwen4_ple_layer(
      kops,
      Qwen4PleLayerArgs<KernelsT>{.x_hc = d_xhc_split + 5 * H4,
                                  .ple_emb_bf16 = d_emb_full + 5 * H,
                                  .key_proj = &w_k.view,
                                  .value_proj = &w_v.view,
                                  .norm_key_w = d_nk,
                                  .norm_query_w = d_nq,
                                  .norm_conv_w = d_nc,
                                  .conv1d_w = d_cw,
                                  .ple_conv_state = d_st_split,
                                  .num_tokens = 7,
                                  .eps = eps,
                                  .update_conv_state = false,
                                  .ws = &ws,
                                  .lin_ws = &lws},
      nullptr);
  int32_t *d_acc = gpu_alloc_copy(std::vector<int32_t>{4});
  launch_qwen4_ple_commit_conv_state(ws.gv_normed, d_st_split, d_acc, 7,
                                     nullptr);
  // Reset tokens [9..11] in d_xhc_split and re-run them from committed state!
  cudaMemcpy(d_xhc_split + 9 * H4, h_xhc0.data() + 9 * H4, 3 * H4 * 2,
             cudaMemcpyHostToDevice);
  launch_qwen4_ple_layer(
      kops,
      Qwen4PleLayerArgs<KernelsT>{.x_hc = d_xhc_split + 9 * H4,
                                  .ple_emb_bf16 = d_emb_full + 9 * H,
                                  .key_proj = &w_k.view,
                                  .value_proj = &w_v.view,
                                  .norm_key_w = d_nk,
                                  .norm_query_w = d_nq,
                                  .norm_conv_w = d_nc,
                                  .conv1d_w = d_cw,
                                  .ple_conv_state = d_st_split,
                                  .num_tokens = 3,
                                  .eps = eps,
                                  .update_conv_state = true,
                                  .ws = &ws,
                                  .lin_ws = &lws},
      nullptr);
  cudaDeviceSynchronize();

  std::vector<__nv_bfloat16> o_full(T * H4), o_split(T * H4);
  std::vector<__nv_bfloat16> s_full(H4 * S), s_split(H4 * S);
  cudaMemcpy(o_full.data(), d_xhc_full, T * H4 * 2, cudaMemcpyDeviceToHost);
  cudaMemcpy(o_split.data(), d_xhc_split, T * H4 * 2, cudaMemcpyDeviceToHost);
  cudaMemcpy(s_full.data(), d_st_full, H4 * S * 2, cudaMemcpyDeviceToHost);
  cudaMemcpy(s_split.data(), d_st_split, H4 * S * 2, cudaMemcpyDeviceToHost);

  const double cos_o = cosine_sim(bf16_to_f32(o_full), bf16_to_f32(o_split));
  const float err_s = max_abs_diff(bf16_to_f32(s_full), bf16_to_f32(s_split));
  std::printf("[Test 2] Qwen4PLE (k=4, d=3) Full vs Verify+Commit: cos=%.6f "
              "state_max_err=%.6f\n",
              cos_o, err_s);

  cudaFree(d_kw_bf);
  cudaFree(d_vw_bf);
  cudaFree(d_nk);
  cudaFree(d_nq);
  cudaFree(d_nc);
  cudaFree(d_cw);
  cudaFree(ws.k_bf16);
  cudaFree(ws.v_bf16);
  cudaFree(ws.gv_bf16);
  cudaFree(ws.gv_normed);
  cudaFree(lws.splitk_acc);
  cudaFree(d_xhc_full);
  cudaFree(d_emb_full);
  cudaFree(d_st_full);
  cudaFree(d_xhc_split);
  cudaFree(d_st_split);
  cudaFree(d_acc);

  return cos_o > 0.9999 && err_s < 1e-2f;
}

bool test_ple_layer(std::mt19937 &rng) {
  bool ok = false;
  auto st = dispatch_current_device_qwen4_arch([&](auto kops, auto /*qops*/) {
    ok = test_ple_layer_impl(kops, rng);
    return Status::ok();
  });
  return st.is_ok() && ok;
}

// ============================================================================
// Test 3: MTP Input Fusion + MTP Quantized Routed Experts
// ============================================================================
template <typename KernelsT, typename Qwen4T>
bool test_mtp_ops_impl(const KernelsT &kops, const Qwen4T &qops,
                       std::mt19937 &rng) {
  constexpr int32_t T = 4;
  constexpr int32_t H = 2048;
  constexpr int32_t H4 = 8192;
  constexpr int32_t E = 16;
  constexpr int32_t I = 512;
  constexpr float eps = 1e-6f;

  auto h_emb = rand_bf16(T * H, 0.5f, rng);
  auto h_hc = rand_bf16(T * H4, 0.5f, rng);
  auto h_ne = rand_bf16(H, 0.2f, rng);
  auto h_nh = rand_bf16(H4, 0.2f, rng);
  auto h_fe = rand_bf16(H * H, 0.04f, rng);
  auto h_fh = rand_bf16(H * H, 0.04f, rng);

  // CPU ref for MTP input fusion.
  auto f_emb = bf16_to_f32(h_emb);
  auto f_hc = bf16_to_f32(h_hc);
  auto f_ne = bf16_to_f32(h_ne);
  auto f_nh = bf16_to_f32(h_nh);
  auto f_fe = bf16_to_f32(h_fe);
  auto f_fh = bf16_to_f32(h_fh);
  std::vector<float> ref_out(T * H4, 0.0f);
  for (int t = 0; t < T; ++t) {
    double sqe = 0.0;
    for (int d = 0; d < H; ++d)
      sqe += f_emb[t * H + d] * f_emb[t * H + d];
    double inve = 1.0 / std::sqrt(sqe / H + eps);
    std::vector<float> en(H), ep(H);
    for (int d = 0; d < H; ++d)
      en[d] = static_cast<float>(f_emb[t * H + d] * inve * (1.0 + f_ne[d]));
    for (int r = 0; r < H; ++r) {
      double dot = 0.0;
      for (int c = 0; c < H; ++c)
        dot += en[c] * f_fe[r * H + c];
      ep[r] = static_cast<float>(dot);
    }

    double sqh = 0.0;
    for (int i = 0; i < H4; ++i)
      sqh += f_hc[t * H4 + i] * f_hc[t * H4 + i];
    double invh = 1.0 / std::sqrt(sqh / H4 + eps);
    for (int s = 0; s < 4; ++s) {
      std::vector<float> hn(H);
      for (int d = 0; d < H; ++d)
        hn[d] = static_cast<float>(f_hc[t * H4 + s * H + d] * invh *
                                   (1.0 + f_nh[s * H + d]));
      for (int r = 0; r < H; ++r) {
        double dot = 0.0;
        for (int c = 0; c < H; ++c)
          dot += hn[c] * f_fh[r * H + c];
        ref_out[t * H4 + s * H + r] = ep[r] + static_cast<float>(dot);
      }
    }
  }

  auto *d_emb = gpu_alloc_copy(h_emb);
  auto *d_hc = gpu_alloc_copy(h_hc);
  auto *d_ne = gpu_alloc_copy(h_ne);
  auto *d_nh = gpu_alloc_copy(h_nh);
  auto *d_fe_bf = gpu_alloc_copy(h_fe);
  auto *d_fh_bf = gpu_alloc_copy(h_fh);
  OwnedQuantWeight<KernelsT> w_fe, w_fh;
  w_fe.init(kops, d_fe_bf, H, H);
  w_fh.init(kops, d_fh_bf, H, H);

  OwnedQuantAct<KernelsT> emb_q, h_q;
  emb_q.init(kops, T, H);
  h_q.init(kops, T * 4, H);
  Qwen4MtpFuseWorkspace<KernelsT> fws{};
  fws.emb_quant = emb_q.view;
  fws.e_proj = gpu_alloc<__nv_bfloat16>(T * H);
  fws.h_quant = h_q.view;
  kernels::LinearWorkspace lws{gpu_alloc<float>(T * H4 * 8), T * H4 * 8};
  auto *d_out = gpu_alloc<__nv_bfloat16>(T * H4);

  auto st =
      qops.launch_mtp_input_fuse(d_emb, d_hc, d_ne, d_nh, w_fe.view, w_fh.view,
                                 d_out, T, eps, fws, &lws, nullptr);
  cudaDeviceSynchronize();
  if (!st.is_ok())
    return false;
  std::vector<__nv_bfloat16> h_out(T * H4);
  cudaMemcpy(h_out.data(), d_out, T * H4 * 2, cudaMemcpyDeviceToHost);
  const double cos_fuse = cosine_sim(bf16_to_f32(h_out), ref_out);

  // Also test MTP quantized experts!
  auto h_x = rand_bf16(T * H, 0.5f, rng);
  auto h_gu = rand_bf16(E * 2 * I * H, 0.04f, rng);
  auto h_dn = rand_bf16(E * H * I, 0.04f, rng);
  std::vector<int32_t> h_off(E + 1, 0);
  std::vector<int32_t> h_toks = {0, 1, 2, 3, 0, 2, 1, 3};
  std::vector<float> h_wts = {0.6f, 0.4f, 0.7f, 0.3f, 0.5f, 0.5f, 0.8f, 0.2f};
  // Assign 2 pairs to expert 0, 2 to expert 3, 2 to expert 7, 2 to expert 15.
  for (int e = 0; e < E; ++e) {
    int c = (e == 0 || e == 3 || e == 7 || e == 15) ? 2 : 0;
    h_off[e + 1] = h_off[e] + c;
  }
  const int32_t total_p = h_off[E];

  auto f_x = bf16_to_f32(h_x);
  auto f_gu = bf16_to_f32(h_gu);
  auto f_dn = bf16_to_f32(h_dn);
  std::vector<float> ref_moe(T * H, 0.0f);
  for (int e = 0; e < E; ++e) {
    for (int p = h_off[e]; p < h_off[e + 1]; ++p) {
      int tok = h_toks[p];
      float rw = h_wts[p];
      std::vector<float> inter(I);
      for (int i = 0; i < I; ++i) {
        double g = 0.0, u = 0.0;
        for (int k = 0; k < H; ++k) {
          g += f_x[tok * H + k] * f_gu[(e * 2 * I + i) * H + k];
          u += f_x[tok * H + k] * f_gu[(e * 2 * I + I + i) * H + k];
        }
        inter[i] = f_silu(static_cast<float>(g)) * static_cast<float>(u);
      }
      for (int r = 0; r < H; ++r) {
        double dot = 0.0;
        for (int i = 0; i < I; ++i)
          dot += inter[i] * f_dn[(e * H + r) * I + i];
        ref_moe[tok * H + r] += rw * static_cast<float>(dot);
      }
    }
  }

  auto *d_x_bf = gpu_alloc_copy(h_x);
  OwnedQuantAct<KernelsT> x_q, inter_q;
  x_q.init(kops, T, H);
  inter_q.init(kops, T * 8, I);
  kops.quantize_act(d_x_bf, x_q.view, T, H, nullptr);

  auto *d_gu_bf = gpu_alloc_copy(h_gu);
  auto *d_dn_bf = gpu_alloc_copy(h_dn);
  OwnedQuantWeight<KernelsT> w_gu, w_dn;
  w_gu.init(kops, d_gu_bf, E * 2 * I, H);
  w_dn.init(kops, d_dn_bf, E * H, I);

  auto *d_off = gpu_alloc_copy(h_off);
  auto *d_toks = gpu_alloc_copy(h_toks);
  auto *d_wts = gpu_alloc_copy(h_wts);
  auto *d_tot = gpu_alloc_copy(std::vector<int32_t>{total_p});
  auto *d_moe_out = gpu_alloc<__nv_bfloat16>(T * H);
  Qwen4MtpMoeWorkspace<KernelsT> mws{};
  mws.inter_f32 = gpu_alloc<float>(T * 8 * I);
  mws.inter_quant = inter_q.view;
  mws.pair_to_expert = gpu_alloc<int32_t>(T * 8);
  mws.out_f32 = gpu_alloc<float>(T * H);

  st = qops.launch_mtp_experts({.x = x_q.view,
                                .gate_up = w_gu.view,
                                .down = w_dn.view,
                                .expert_offsets = d_off,
                                .permuted_tok_ids = d_toks,
                                .permuted_weights = d_wts,
                                .d_total_local_assignments = d_tot,
                                .out_bf16 = d_moe_out,
                                .ws = &mws,
                                .num_tokens = T,
                                .num_local_experts = E},
                               nullptr);
  cudaDeviceSynchronize();
  if (!st.is_ok())
    return false;

  std::vector<__nv_bfloat16> h_moe_out(T * H);
  cudaMemcpy(h_moe_out.data(), d_moe_out, T * H * 2, cudaMemcpyDeviceToHost);
  const double cos_moe = cosine_sim(bf16_to_f32(h_moe_out), ref_moe);
  std::printf("[Test 3] Qwen4MtpInputFuse: cos=%.6f | MtpExperts: "
              "cos=%.6f\n",
              cos_fuse, cos_moe);

  cudaFree(d_emb);
  cudaFree(d_hc);
  cudaFree(d_ne);
  cudaFree(d_nh);
  cudaFree(d_fe_bf);
  cudaFree(d_fh_bf);
  cudaFree(fws.e_proj);
  cudaFree(lws.splitk_acc);
  cudaFree(d_out);
  cudaFree(d_x_bf);
  cudaFree(d_gu_bf);
  cudaFree(d_dn_bf);
  cudaFree(d_off);
  cudaFree(d_toks);
  cudaFree(d_wts);
  cudaFree(d_tot);
  cudaFree(d_moe_out);
  cudaFree(mws.inter_f32);
  cudaFree(mws.pair_to_expert);
  cudaFree(mws.out_f32);

  return cos_fuse > 0.999 && cos_moe > 0.995;
}

bool test_mtp_ops(std::mt19937 &rng) {
  bool ok = false;
  auto st = dispatch_current_device_qwen4_arch([&](auto kops, auto qops) {
    ok = test_mtp_ops_impl(kops, qops, rng);
    return Status::ok();
  });
  return st.is_ok() && ok;
}

// ============================================================================
// Test 4: Real Config + Host PLE N-gram Table Binding (if snapshot exists)
// ============================================================================
bool test_real_config_and_ple() {
  const std::string snap = resolve_cached_hf_snapshot(
      "RadixArk/Qwen4-35B-A3B-NVFP4", "EDGENG_QWEN4_MODEL_DIR");
  if (snap.empty() || !std::filesystem::exists(snap + "/config.json")) {
    std::printf(
        "[Test 4] Snapshot not found, skipping real config/PLE test.\n");
    return true;
  }
  Qwen4Config cfg;
  auto st = load_qwen4_config(snap, cfg);
  if (!st.is_ok()) {
    std::printf("load_qwen4_config failed: %s\n", st.message.c_str());
    return false;
  }
  bool ok =
      (cfg.vocab_size == 248320 && cfg.hidden_size == 2048 &&
       cfg.num_hidden_layers == 40 && cfg.num_experts == 256 &&
       cfg.output_gate_sigmoid && cfg.is_ple_layer(1) && !cfg.is_ple_layer(0));
  if (!ok) {
    std::printf("Unexpected Qwen4Config values!\n");
    return false;
  }

  // Verify ModelFactoryRegistry registration.
  auto models = ModelFactoryRegistry::instance().list_models();
  bool registered =
      std::find(models.begin(), models.end(), "qwen4_moe") != models.end();
  std::printf("[Test 4] Real Qwen4Config OK (40L, V=%d, PLE=L1, "
              "sigmoid_gate=%d, spi_registered=%d)\n",
              cfg.vocab_size, cfg.output_gate_sigmoid ? 1 : 0,
              registered ? 1 : 0);
  return registered;
}

// ============================================================================
// Test 5: Low-bit Draft LMHead Quantize + GEMV vs FP64 Reference
// ============================================================================
template <typename KernelsT, typename Qwen4T>
bool test_int4_g64_lm_head_impl(const KernelsT &kops, const Qwen4T &qops,
                                std::mt19937 &rng) {
  constexpr int32_t N = 512;
  constexpr int32_t K = 2048;
  auto h_x = rand_bf16(K, 0.5f, rng);
  auto h_w = rand_bf16(N * K, 0.1f, rng);
  auto f_x = bf16_to_f32(h_x);
  auto f_w = bf16_to_f32(h_w);

  std::vector<float> ref(N, 0.0f);
  for (int r = 0; r < N; ++r) {
    double acc = 0.0;
    for (int k = 0; k < K; ++k)
      acc += static_cast<double>(f_x[k]) * f_w[r * K + k];
    ref[r] = static_cast<float>(acc);
  }

  auto *d_x_bf = gpu_alloc_copy(h_x);
  OwnedQuantAct<KernelsT> x_q;
  x_q.init(kops, 1, K);
  kops.quantize_act(d_x_bf, x_q.view, 1, K, nullptr);

  auto *d_w_bf = gpu_alloc_copy(h_w);
  OwnedDraftLmHead<Qwen4T> wi4;
  auto st = wi4.init(qops, d_w_bf, N, K);
  if (!st.is_ok()) {
    cudaFree(d_x_bf);
    cudaFree(d_w_bf);
    return false;
  }
  auto *d_out = gpu_alloc<__nv_bfloat16>(N);
  st = qops.launch_draft_lm_head_gemv(x_q.view, d_out, wi4.view, nullptr);
  cudaDeviceSynchronize();
  if (!st.is_ok()) {
    cudaFree(d_x_bf);
    cudaFree(d_w_bf);
    cudaFree(d_out);
    return false;
  }

  std::vector<__nv_bfloat16> h_out(N);
  cudaMemcpy(h_out.data(), d_out, N * 2, cudaMemcpyDeviceToHost);
  const double cos_i4 = cosine_sim(bf16_to_f32(h_out), ref);
  std::printf("[Test 5] Qwen4 Draft LMHead: cos=%.6f\n", cos_i4);

  cudaFree(d_x_bf);
  cudaFree(d_w_bf);
  cudaFree(d_out);
  return cos_i4 > 0.992;
}

bool test_int4_g64_lm_head(std::mt19937 &rng) {
  bool ok = false;
  auto st = dispatch_current_device_qwen4_arch([&](auto kops, auto qops) {
    ok = test_int4_g64_lm_head_impl(kops, qops, rng);
    return Status::ok();
  });
  return st.is_ok() && ok;
}

// ============================================================================
// Test 6: Qwen4VisionEncoder (1-block ViT + 48x48 Bilinear PosEmbed +
//         2D Axial RoPE + Bidirectional SDPA + 2x2 PatchMerger vs FP32 CPU Ref)
// ============================================================================
bool test_vision_encoder(std::mt19937 &rng) {
  Qwen4VisionConfig vcfg;
  vcfg.depth = 1; // 1 block exercises every single ViT kernel at real dims!
  const int32_t D = vcfg.hidden_size;             // 1152
  const int32_t I = vcfg.intermediate_size;       // 4304
  const int32_t H = vcfg.num_heads;               // 16
  const int32_t Hd = vcfg.head_dim();             // 72
  const int32_t Pin = vcfg.patch_input_dim();     // 1536
  const int32_t Mdim = vcfg.merged_hidden_size(); // 4608
  const int32_t OutD = vcfg.out_hidden_size;      // 2048
  const int32_t H_p = 4, W_p = 6;
  const int32_t N = H_p * W_p; // 24 patches -> 6 merged tokens

  struct TensorRec {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<__nv_bfloat16> data;
  };
  std::vector<TensorRec> recs;
  recs.reserve(32);
  auto add_t = [&](const std::string &name, std::vector<int64_t> shape,
                   float scale) -> const std::vector<__nv_bfloat16> & {
    size_t n = 1;
    for (int64_t s : shape)
      n *= static_cast<size_t>(s);
    recs.push_back(TensorRec{name, std::move(shape), rand_bf16(n, scale, rng)});
    return recs.back().data;
  };

  const auto &patch_w =
      add_t("model.visual.patch_embed.proj.weight", {D, 3, 2, 16, 16}, 0.03f);
  const auto &patch_b = add_t("model.visual.patch_embed.proj.bias", {D}, 0.1f);
  const auto &pos_e = add_t("model.visual.pos_embed.weight", {2304, D}, 0.1f);
  const auto &n1_w = add_t("model.visual.blocks.0.norm1.weight", {D}, 0.5f);
  const auto &n1_b = add_t("model.visual.blocks.0.norm1.bias", {D}, 0.05f);
  const auto &qkv_w =
      add_t("model.visual.blocks.0.attn.qkv.weight", {3 * D, D}, 0.03f);
  const auto &qkv_b =
      add_t("model.visual.blocks.0.attn.qkv.bias", {3 * D}, 0.05f);
  const auto &proj_w =
      add_t("model.visual.blocks.0.attn.proj.weight", {D, D}, 0.03f);
  const auto &proj_b =
      add_t("model.visual.blocks.0.attn.proj.bias", {D}, 0.05f);
  const auto &n2_w = add_t("model.visual.blocks.0.norm2.weight", {D}, 0.5f);
  const auto &n2_b = add_t("model.visual.blocks.0.norm2.bias", {D}, 0.05f);
  const auto &fc1_w =
      add_t("model.visual.blocks.0.mlp.linear_fc1.weight", {I, D}, 0.03f);
  const auto &fc1_b =
      add_t("model.visual.blocks.0.mlp.linear_fc1.bias", {I}, 0.05f);
  const auto &fc2_w =
      add_t("model.visual.blocks.0.mlp.linear_fc2.weight", {D, I}, 0.03f);
  const auto &fc2_b =
      add_t("model.visual.blocks.0.mlp.linear_fc2.bias", {D}, 0.05f);
  const auto &mn_w = add_t("model.visual.merger.norm.weight", {D}, 0.5f);
  const auto &mn_b = add_t("model.visual.merger.norm.bias", {D}, 0.05f);
  const auto &mfc1_w =
      add_t("model.visual.merger.linear_fc1.weight", {Mdim, Mdim}, 0.02f);
  const auto &mfc1_b =
      add_t("model.visual.merger.linear_fc1.bias", {Mdim}, 0.05f);
  const auto &mfc2_w =
      add_t("model.visual.merger.linear_fc2.weight", {OutD, Mdim}, 0.02f);
  const auto &mfc2_b =
      add_t("model.visual.merger.linear_fc2.bias", {OutD}, 0.05f);

  // Serialize to a temporary single-file safetensors archive.
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() /
                           ("edgeng_vit_test_" + std::to_string(::getpid()));
  fs::remove_all(tmp_dir);
  fs::create_directories(tmp_dir);
  const fs::path sf_path = tmp_dir / "model.safetensors";
  {
    std::ostringstream hdr;
    hdr << "{";
    size_t offset = 0;
    for (size_t idx = 0; idx < recs.size(); ++idx) {
      const auto &r = recs[idx];
      const size_t nbytes = r.data.size() * 2;
      if (idx > 0)
        hdr << ",";
      hdr << "\"" << r.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
      for (size_t s = 0; s < r.shape.size(); ++s) {
        if (s > 0)
          hdr << ",";
        hdr << r.shape[s];
      }
      hdr << "],\"data_offsets\":[" << offset << "," << (offset + nbytes)
          << "]}";
      offset += nbytes;
    }
    hdr << "}";
    std::string hstr = hdr.str();
    while (hstr.size() % 8 != 0)
      hstr.push_back(' ');
    uint64_t hlen = hstr.size();
    std::ofstream ofs(sf_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char *>(&hlen), 8);
    ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto &r : recs) {
      ofs.write(reinterpret_cast<const char *>(r.data.data()),
                static_cast<std::streamsize>(r.data.size() * 2));
    }
  }

  SafetensorsArchive arch;
  auto st = arch.open_dir(tmp_dir.string());
  if (!st.is_ok()) {
    std::fprintf(stderr, "ViT test archive open failed: %s\n",
                 st.message.c_str());
    return false;
  }

  Qwen4VisionEncoder enc;
  st = enc.init(arch, vcfg, 0, 256);
  if (!st.is_ok() || !enc.is_initialized()) {
    std::fprintf(stderr, "ViT encoder init failed: %s\n", st.message.c_str());
    return false;
  }

  auto h_pix = rand_bf16(static_cast<size_t>(N) * Pin, 0.5f, rng);
  std::vector<uint16_t> pix_u16(h_pix.size());
  std::memcpy(pix_u16.data(), h_pix.data(), h_pix.size() * 2);

  std::vector<uint16_t> gpu_out, gpu_cached;
  st = enc.encode_image(pix_u16.data(), {1, H_p, W_p}, 0x123456789ABCDEF0ULL,
                        gpu_out);
  if (!st.is_ok()) {
    std::fprintf(stderr, "ViT encode_image failed: %s\n", st.message.c_str());
    return false;
  }
  st = enc.encode_image(pix_u16.data(), {1, H_p, W_p}, 0x123456789ABCDEF0ULL,
                        gpu_cached);
  if (!st.is_ok() || gpu_cached != gpu_out) {
    std::fprintf(stderr, "ViT LRU cache mismatch\n");
    return false;
  }

  // Exact FP32 CPU reference!
  auto linear_nt = [](const std::vector<float> &a, const std::vector<float> &w,
                      const std::vector<float> &b, int32_t M, int32_t No,
                      int32_t K) {
    std::vector<float> y(static_cast<size_t>(M) * No, 0.0f);
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t n = 0; n < No; ++n) {
        double acc = b[n];
        for (int32_t k = 0; k < K; ++k)
          acc += static_cast<double>(a[m * K + k]) * w[n * K + k];
        y[m * No + n] = static_cast<float>(acc);
      }
    }
    return y;
  };
  auto layernorm = [&](const std::vector<float> &x, const std::vector<float> &w,
                       const std::vector<float> &b, int32_t M, int32_t Dim) {
    std::vector<float> y(static_cast<size_t>(M) * Dim, 0.0f);
    for (int32_t m = 0; m < M; ++m) {
      double s = 0.0, sq = 0.0;
      for (int32_t d = 0; d < Dim; ++d) {
        double v = x[m * Dim + d];
        s += v;
        sq += v * v;
      }
      double mu = s / Dim;
      double var = std::max(0.0, sq / Dim - mu * mu);
      double inv = 1.0 / std::sqrt(var + vcfg.layer_norm_eps);
      for (int32_t d = 0; d < Dim; ++d)
        y[m * Dim + d] =
            static_cast<float>((x[m * Dim + d] - mu) * inv * w[d] + b[d]);
    }
    return y;
  };

  auto f_pix = bf16_to_f32(h_pix);
  auto f_pe = bf16_to_f32(pos_e);
  auto x =
      linear_nt(f_pix, bf16_to_f32(patch_w), bf16_to_f32(patch_b), N, D, Pin);
  std::vector<int32_t> ph(N), pw(N);
  for (int32_t p = 0; p < N; ++p) {
    int32_t hb = p / (2 * W_p);
    int32_t rem = p - hb * (2 * W_p);
    int32_t wb = rem >> 2;
    int32_t sub = rem & 3;
    ph[p] = (hb << 1) + (sub >> 1);
    pw[p] = (wb << 1) + (sub & 1);
    float fy = static_cast<float>(ph[p]) * 47.0f / static_cast<float>(H_p - 1);
    float fx = static_cast<float>(pw[p]) * 47.0f / static_cast<float>(W_p - 1);
    int32_t y0 = std::min(47, static_cast<int32_t>(std::floor(fy)));
    int32_t y1 = std::min(47, y0 + 1);
    int32_t x0 = std::min(47, static_cast<int32_t>(std::floor(fx)));
    int32_t x1 = std::min(47, x0 + 1);
    float wy = fy - y0, wx = fx - x0;
    for (int32_t d = 0; d < D; ++d) {
      x[p * D + d] += (1 - wy) * (1 - wx) * f_pe[(y0 * 48 + x0) * D + d] +
                      (1 - wy) * wx * f_pe[(y0 * 48 + x1) * D + d] +
                      wy * (1 - wx) * f_pe[(y1 * 48 + x0) * D + d] +
                      wy * wx * f_pe[(y1 * 48 + x1) * D + d];
    }
  }

  auto xn1 = layernorm(x, bf16_to_f32(n1_w), bf16_to_f32(n1_b), N, D);
  auto qkv =
      linear_nt(xn1, bf16_to_f32(qkv_w), bf16_to_f32(qkv_b), N, 3 * D, D);
  std::vector<float> Q(H * N * Hd), K(H * N * Hd), V(H * N * Hd);
  for (int32_t p = 0; p < N; ++p) {
    for (int32_t h = 0; h < H; ++h) {
      for (int32_t pair = 0; pair < 36; ++pair) {
        bool is_w = (pair >= 18);
        int32_t fi = is_w ? (pair - 18) : pair;
        double inv_f =
            std::pow(static_cast<double>(vcfg.rope_theta), -2.0 * fi / 36.0);
        double ang = (is_w ? pw[p] : ph[p]) * inv_f;
        float c = static_cast<float>(std::cos(ang));
        float s = static_cast<float>(std::sin(ang));
        int32_t c0 = h * Hd + pair, c1 = h * Hd + pair + 36;
        float q0 = qkv[p * 3 * D + c0], q1 = qkv[p * 3 * D + c1];
        float k0 = qkv[p * 3 * D + D + c0], k1 = qkv[p * 3 * D + D + c1];
        Q[(h * N + p) * Hd + pair] = q0 * c - q1 * s;
        Q[(h * N + p) * Hd + pair + 36] = q1 * c + q0 * s;
        K[(h * N + p) * Hd + pair] = k0 * c - k1 * s;
        K[(h * N + p) * Hd + pair + 36] = k1 * c + k0 * s;
        V[(h * N + p) * Hd + pair] = qkv[p * 3 * D + 2 * D + c0];
        V[(h * N + p) * Hd + pair + 36] = qkv[p * 3 * D + 2 * D + c1];
      }
    }
  }
  std::vector<float> ao(N * D, 0.0f);
  const float scale = 1.0f / std::sqrt(static_cast<float>(Hd));
  for (int32_t h = 0; h < H; ++h) {
    for (int32_t qi = 0; qi < N; ++qi) {
      std::vector<float> sc(N);
      float mx = -1e30f;
      for (int32_t ki = 0; ki < N; ++ki) {
        double dot = 0.0;
        for (int32_t d = 0; d < Hd; ++d)
          dot += Q[(h * N + qi) * Hd + d] * K[(h * N + ki) * Hd + d];
        sc[ki] = static_cast<float>(dot) * scale;
        mx = std::max(mx, sc[ki]);
      }
      double denom = 0.0;
      for (int32_t ki = 0; ki < N; ++ki) {
        sc[ki] = std::exp(sc[ki] - mx);
        denom += sc[ki];
      }
      for (int32_t d = 0; d < Hd; ++d) {
        double acc = 0.0;
        for (int32_t ki = 0; ki < N; ++ki)
          acc += (sc[ki] / denom) * V[(h * N + ki) * Hd + d];
        ao[qi * D + h * Hd + d] = static_cast<float>(acc);
      }
    }
  }
  auto ap = linear_nt(ao, bf16_to_f32(proj_w), bf16_to_f32(proj_b), N, D, D);
  for (size_t i = 0; i < x.size(); ++i)
    x[i] += ap[i];

  auto xn2 = layernorm(x, bf16_to_f32(n2_w), bf16_to_f32(n2_b), N, D);
  auto m1 = linear_nt(xn2, bf16_to_f32(fc1_w), bf16_to_f32(fc1_b), N, I, D);
  for (float &v : m1) {
    v = 0.5f * v *
        (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
  }
  auto m2 = linear_nt(m1, bf16_to_f32(fc2_w), bf16_to_f32(fc2_b), N, D, I);
  for (size_t i = 0; i < x.size(); ++i)
    x[i] += m2[i];

  // PatchMerger
  auto mn = layernorm(x, bf16_to_f32(mn_w), bf16_to_f32(mn_b), N, D);
  auto mf1 = linear_nt(mn, bf16_to_f32(mfc1_w), bf16_to_f32(mfc1_b), N / 4,
                       Mdim, Mdim);
  for (float &v : mf1)
    v = 0.5f * v * (1.0f + std::erff(v * 0.7071067812f));
  auto ref_out = linear_nt(mf1, bf16_to_f32(mfc2_w), bf16_to_f32(mfc2_b), N / 4,
                           OutD, Mdim);

  std::vector<__nv_bfloat16> gpu_bf(gpu_out.size());
  std::memcpy(gpu_bf.data(), gpu_out.data(), gpu_out.size() * 2);
  const double cos_vit = cosine_sim(bf16_to_f32(gpu_bf), ref_out);

  // Also test 2-GPU pipeline-split ViT (depth=2: block 0 on GPU 0, block 1 +
  // merger on GPU 1) bit-exact vs 1-GPU depth=2 when >= 2 GPUs are available.
  int dev_count = 0;
  bool pipe_ok = true;
  if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count >= 2) {
    // Duplicate block 0 tensors as block 1 into a 2-block safetensors archive.
    std::vector<TensorRec> recs2 = recs;
    const size_t base_n = recs.size();
    for (size_t i = 0; i < base_n; ++i) {
      const std::string p0 = "model.visual.blocks.0.";
      if (recs[i].name.rfind(p0, 0) == 0) {
        TensorRec r1 = recs[i];
        r1.name = "model.visual.blocks.1." + recs[i].name.substr(p0.size());
        recs2.push_back(std::move(r1));
      }
    }
    const fs::path tmp_dir2 = tmp_dir / "pipe2";
    fs::create_directories(tmp_dir2);
    const fs::path st2_path = tmp_dir2 / "vit2.safetensors";
    {
      std::string hdr = "{";
      size_t off = 0;
      for (size_t i = 0; i < recs2.size(); ++i) {
        if (i > 0)
          hdr += ",";
        const size_t nbytes = recs2[i].data.size() * sizeof(__nv_bfloat16);
        hdr += "\"" + recs2[i].name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t s = 0; s < recs2[i].shape.size(); ++s) {
          if (s > 0)
            hdr += ",";
          hdr += std::to_string(recs2[i].shape[s]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," +
               std::to_string(off + nbytes) + "]}";
        off += nbytes;
      }
      hdr += "}";
      const uint64_t hlen = hdr.size();
      std::ofstream ofs(st2_path, std::ios::binary);
      ofs.write(reinterpret_cast<const char *>(&hlen), sizeof(hlen));
      ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
      for (const auto &r : recs2) {
        ofs.write(reinterpret_cast<const char *>(r.data.data()),
                  static_cast<std::streamsize>(r.data.size() * 2));
      }
    }
    SafetensorsArchive arch2;
    if (!arch2.open_dir(tmp_dir2.string()).is_ok())
      pipe_ok = false;
    Qwen4VisionConfig vcfg2 = vcfg;
    vcfg2.depth = 2;
    Qwen4VisionEncoder enc_1gpu, enc_2gpu;
    std::vector<uint16_t> out_1gpu, out_2gpu;
    if (pipe_ok) {
      pipe_ok =
          enc_1gpu.init(arch2, vcfg2, 0, 256, -1).is_ok() &&
          enc_2gpu.init(arch2, vcfg2, 0, 256, 1).is_ok() &&
          enc_1gpu.encode_image(pix_u16.data(), {1, H_p, W_p}, 0, out_1gpu)
              .is_ok() &&
          enc_2gpu.encode_image(pix_u16.data(), {1, H_p, W_p}, 0, out_2gpu)
              .is_ok() &&
          out_1gpu == out_2gpu && enc_2gpu.weight_bytes_used(0) > 0 &&
          enc_2gpu.weight_bytes_used(1) > 0;
    }
  }

  std::printf("[Test 6] Qwen4VisionEncoder (ViT+RoPE+SDPA+Merger): cos=%.6f "
              "| 2GPU_pipe_exact=%d\n",
              cos_vit, pipe_ok ? 1 : 0);
  fs::remove_all(tmp_dir);
  return cos_vit > 0.9995 && pipe_ok;
}

// ============================================================================
// Test 7: Qwen4PrefixCache (Unified Physical Paged GPU KV Pool + Zero-Copy
//         Cross-Slot Hit + Non-Aligned COW Tail Restore + Tier-2 Host Spill &
//         Promotion + Image Hash Isolation)
// ============================================================================
bool test_prefix_cache(std::mt19937 &rng) {
  constexpr int32_t kNumGdn = 4;
  constexpr int32_t kNumAttn = 3; // 2 main + 1 MTP
  constexpr int32_t kHv = 4;
  constexpr int32_t kDqkv = 256;
  constexpr int32_t kHkv = 1;
  constexpr int32_t kHd = 256;
  constexpr int32_t kTotalGpuPages = 10; // Shared unified pool across 2 slots!
  constexpr int32_t kTotalComp = kTotalGpuPages * 4;

  const size_t gdn_st_elems = static_cast<size_t>(kHv) * 128 * 128;
  const size_t gdn_cv_elems = static_cast<size_t>(kDqkv) * 3;
  const size_t kv_page_elems = static_cast<size_t>(kHkv) * 16 * kHd;
  const size_t kv_elems = static_cast<size_t>(kTotalGpuPages) * kv_page_elems;
  const size_t sc_elems = static_cast<size_t>(kTotalGpuPages) * kHkv * 16;

  // Shared physical KV arrays across both slots on rank 0.
  std::vector<int8_t *> shared_k(kNumAttn), shared_v(kNumAttn),
      shared_k_comp_i8(kNumAttn);
  std::vector<float *> shared_ks(kNumAttn), shared_vs(kNumAttn),
      shared_k_comp_sc(kNumAttn);
  for (int i = 0; i < kNumAttn; ++i) {
    shared_k[i] = gpu_alloc<int8_t>(kv_elems);
    shared_v[i] = gpu_alloc<int8_t>(kv_elems);
    shared_ks[i] = gpu_alloc<float>(sc_elems);
    shared_vs[i] = gpu_alloc<float>(sc_elems);
    shared_k_comp_i8[i] =
        gpu_alloc<int8_t>(static_cast<size_t>(kTotalComp) * 128);
    shared_k_comp_sc[i] = gpu_alloc<float>(kTotalComp);
  }

  std::vector<RankStatePointers> slot_ptrs(2);
  for (int s = 0; s < 2; ++s) {
    auto &rp = slot_ptrs[static_cast<size_t>(s)];
    rp.rank = 0;
    rp.device_id = 0;
    rp.num_gdn_layers = kNumGdn;
    rp.gdn_hv_local = kHv;
    rp.gdn_dqkv_local = kDqkv;
    rp.num_attn_layers = kNumAttn;
    rp.attn_hkv_local = kHkv;
    rp.attn_head_dim = kHd;
    rp.kv_elem_bytes = sizeof(int8_t);
    rp.kv_scale_bytes = sizeof(float);
    rp.idx_elem_bytes = sizeof(int8_t);
    rp.idx_scale_bytes = sizeof(float);
    rp.has_mtp = true;
    for (int i = 0; i < kNumGdn; ++i) {
      rp.gdn_states.push_back(gpu_alloc<float>(gdn_st_elems));
      rp.gdn_convs.push_back(gpu_alloc<__nv_bfloat16>(gdn_cv_elems));
    }
    rp.ple_conv_state = gpu_alloc<__nv_bfloat16>(8192 * 9);
    rp.last_hc = gpu_alloc<__nv_bfloat16>(8192);
    for (int i = 0; i < kNumAttn; ++i) {
      rp.k_cache.push_back(reinterpret_cast<uint8_t *>(shared_k[i]));
      rp.v_cache.push_back(reinterpret_cast<uint8_t *>(shared_v[i]));
      rp.k_scales.push_back(reinterpret_cast<uint8_t *>(shared_ks[i]));
      rp.v_scales.push_back(reinterpret_cast<uint8_t *>(shared_vs[i]));
      rp.k_comp.push_back(reinterpret_cast<uint8_t *>(shared_k_comp_i8[i]));
      rp.k_comp_scale.push_back(
          reinterpret_cast<uint8_t *>(shared_k_comp_sc[i]));
      rp.k_raw_ring.push_back(gpu_alloc<float>(1024 * 128));
      rp.k_pos_ring.push_back(gpu_alloc<int32_t>(1024 * 3));
    }
  }

  auto cleanup = [&]() {
    for (int s = 0; s < 2; ++s) {
      auto &rp = slot_ptrs[static_cast<size_t>(s)];
      for (int i = 0; i < kNumGdn; ++i) {
        cudaFree(rp.gdn_states[i]);
        cudaFree(rp.gdn_convs[i]);
      }
      cudaFree(rp.ple_conv_state);
      cudaFree(rp.last_hc);
      for (int i = 0; i < kNumAttn; ++i) {
        cudaFree(rp.k_raw_ring[i]);
        cudaFree(rp.k_pos_ring[i]);
      }
    }
    for (int i = 0; i < kNumAttn; ++i) {
      cudaFree(shared_k[i]);
      cudaFree(shared_v[i]);
      cudaFree(shared_ks[i]);
      cudaFree(shared_vs[i]);
      cudaFree(shared_k_comp_i8[i]);
      cudaFree(shared_k_comp_sc[i]);
    }
  };

  Qwen4PrefixCacheConfig cfg;
  cfg.prefix_caching_enabled = true;
  cfg.total_gpu_kv_pages = kTotalGpuPages;
  cfg.max_gpu_entries = 2;
  cfg.max_host_entries = 4;
  cfg.max_host_kv_pages = 16;
  cfg.min_prefix_tokens = 32;

  Qwen4PrefixCache cache;
  auto st = cache.init_multi_slot(cfg, {slot_ptrs});
  if (!st.is_ok()) {
    std::fprintf(stderr, "PrefixCache init failed: %s\n", st.message.c_str());
    cleanup();
    return false;
  }

  // Deterministic patterns for slot 0 prefix A (len=73: 4 full pages + 1
  // partial tail page covering tokens 64..72; 2 valid 4-tok comp sub-blocks in
  // the tail page!).
  std::vector<float> h_gdn_a(gdn_st_elems);
  for (size_t i = 0; i < h_gdn_a.size(); ++i)
    h_gdn_a[i] = static_cast<float>((i * 17 + 3) % 97) * 0.01f;
  std::vector<std::vector<int8_t>> h_k_logical(
      8, std::vector<int8_t>(kv_page_elems));
  for (int p = 0; p < 8; ++p) {
    for (size_t i = 0; i < kv_page_elems; ++i)
      h_k_logical[p][i] = static_cast<int8_t>(((p * 131 + i * 31 + 7) % 127));
  }
  std::vector<float> h_ring_a(1024 * 128);
  for (size_t i = 0; i < h_ring_a.size(); ++i)
    h_ring_a[i] = static_cast<float>(i % 251) * 0.125f;
  std::vector<int32_t> h_pos_a(1024 * 3);
  for (size_t i = 0; i < h_pos_a.size(); ++i)
    h_pos_a[i] = static_cast<int32_t>(i);
  auto h_hc_a = rand_bf16(8192, 0.5f, rng);
  auto h_ple_a = rand_bf16(8192 * 9, 0.5f, rng);

  // Allocate 5 pages for slot 0 (A, len=73).
  std::vector<int32_t> slot0_pt;
  st = cache.allocate_pages(5, slot0_pt);
  if (!st.is_ok() || slot0_pt.size() != 5) {
    std::fprintf(stderr, "allocate_pages(5) failed: %s\n", st.message.c_str());
    cleanup();
    return false;
  }

  auto &rp0 = slot_ptrs[0];
  for (int i = 0; i < kNumGdn; ++i) {
    cudaMemcpy(rp0.gdn_states[i], h_gdn_a.data(), gdn_st_elems * 4,
               cudaMemcpyHostToDevice);
    cudaMemset(rp0.gdn_convs[i], 0x22 + i, gdn_cv_elems * 2);
  }
  cudaMemcpy(rp0.ple_conv_state, h_ple_a.data(), 8192 * 9 * 2,
             cudaMemcpyHostToDevice);
  cudaMemcpy(rp0.last_hc, h_hc_a.data(), 8192 * 2, cudaMemcpyHostToDevice);
  std::array<float, 4> nonzero_sc = {1.5f, 2.5f, 3.5f, 4.5f};
  for (int i = 0; i < kNumAttn; ++i) {
    for (int lp = 0; lp < 5; ++lp) {
      const int32_t pp = slot0_pt[static_cast<size_t>(lp)];
      cudaMemcpy(shared_k[i] + static_cast<size_t>(pp) * kv_page_elems,
                 h_k_logical[lp].data(), kv_page_elems, cudaMemcpyHostToDevice);
      cudaMemset(shared_v[i] + static_cast<size_t>(pp) * kv_page_elems,
                 0x33 + lp, kv_page_elems);
      cudaMemset(shared_ks[i] + static_cast<size_t>(pp) * kHkv * 16, 0x3F,
                 kHkv * 16 * sizeof(float));
      cudaMemset(shared_vs[i] + static_cast<size_t>(pp) * kHkv * 16, 0x3E,
                 kHkv * 16 * sizeof(float));
      cudaMemset(shared_k_comp_i8[i] + static_cast<size_t>(pp) * 4 * 128,
                 0x11 + lp, 4 * 128);
      cudaMemcpy(shared_k_comp_sc[i] + static_cast<size_t>(pp) * 4,
                 nonzero_sc.data(), 4 * sizeof(float), cudaMemcpyHostToDevice);
    }
    cudaMemcpy(rp0.k_raw_ring[i], h_ring_a.data(), 1024 * 128 * 4,
               cudaMemcpyHostToDevice);
    cudaMemcpy(rp0.k_pos_ring[i], h_pos_a.data(), 1024 * 3 * 4,
               cudaMemcpyHostToDevice);
  }

  // Save A (len=73, with 1 image sig) in-place (zero KV copy!).
  std::vector<int32_t> tok_b(115);
  for (int i = 0; i < 115; ++i)
    tok_b[i] = 1000 + i;
  std::vector<PrefixImageSig> imgs_a = {PrefixImageSig{0xCAFEBABEULL, 10, 16}};

  int32_t eid_a = cache.begin_save_paged(tok_b.data(), 73, imgs_a, slot0_pt, 61,
                                         -12, {1071, 1072});
  if (eid_a < 0 || !cache.save_rank(0, eid_a, nullptr, 0).is_ok()) {
    cleanup();
    return false;
  }
  cudaDeviceSynchronize();
  cache.commit_save(eid_a);

  // Extend slot 0 to 115 tokens (allocate 3 more pages -> 8 total: 7 full + 1
  // tail) and save B -> shares A's 4 physical full pages zero-copy!
  std::vector<int32_t> extra_pt;
  st = cache.allocate_pages(3, extra_pt);
  if (!st.is_ok()) {
    cleanup();
    return false;
  }
  slot0_pt.insert(slot0_pt.end(), extra_pt.begin(), extra_pt.end());
  for (int i = 0; i < kNumAttn; ++i) {
    for (int lp = 5; lp < 8; ++lp) {
      const int32_t pp = slot0_pt[static_cast<size_t>(lp)];
      cudaMemcpy(shared_k[i] + static_cast<size_t>(pp) * kv_page_elems,
                 h_k_logical[lp].data(), kv_page_elems, cudaMemcpyHostToDevice);
    }
  }
  int32_t eid_b = cache.begin_save_paged(tok_b.data(), 115, imgs_a, slot0_pt,
                                         103, -12, {1113, 1114});
  if (eid_b < 0 || !cache.save_rank(0, eid_b, nullptr, 0).is_ok()) {
    cleanup();
    return false;
  }
  cudaDeviceSynchronize();
  cache.commit_save(eid_b);

  // Release slot 0: all 7 full cached pages remain hot in VRAM (`active=0`,
  // `cached=7`, `free=3`), and ALL 10 pages remain available for new requests!
  std::vector<int32_t> orig_a_full(slot0_pt.begin(), slot0_pt.begin() + 4);
  cache.release_pages(slot0_pt);
  auto st_rel = cache.stats();
  if (st_rel.active_gpu_kv_pages != 0 || st_rel.cached_gpu_kv_pages != 7 ||
      st_rel.free_gpu_kv_pages != 3 ||
      cache.available_gpu_pages() != kTotalGpuPages) {
    std::fprintf(stderr,
                 "PrefixCache release accounting mismatch: active=%d cached=%d "
                 "free=%d avail=%d\n",
                 st_rel.active_gpu_kv_pages, st_rel.cached_gpu_kv_pages,
                 st_rel.free_gpu_kv_pages, cache.available_gpu_pages());
    cleanup();
    return false;
  }

  // 1) Cross-slot ZERO-COPY GPU hit on slot 1 for A (len=73 < query len=90):
  // MUST return the EXACT SAME 4 physical page IDs + 1 fresh COW tail page!
  std::vector<int32_t> q_a(tok_b.begin(), tok_b.begin() + 90);
  std::vector<int32_t> hit1_full;
  int32_t hit1_tail = -1;
  auto hit1 =
      cache.lookup_and_pin(q_a.data(), 90, imgs_a, hit1_full, hit1_tail);
  if (!hit1.hit || hit1.from_host_tier || hit1.matched_tokens != 73 ||
      hit1_full != orig_a_full || hit1_tail < 0) {
    std::fprintf(stderr,
                 "PrefixCache zero-copy GPU hit mismatch: hit=%d host=%d "
                 "len=%d same_phys=%d tail=%d\n",
                 hit1.hit, hit1.from_host_tier, hit1.matched_tokens,
                 (hit1_full == orig_a_full) ? 1 : 0, hit1_tail);
    cleanup();
    return false;
  }
  // Poison trailing k_comp_scale in hit1_tail before restore to verify zeroing.
  cudaMemcpy(shared_k_comp_sc[0] + static_cast<size_t>(hit1_tail) * 4,
             nonzero_sc.data(), 4 * sizeof(float), cudaMemcpyHostToDevice);
  st = cache.restore_rank(0, hit1.entry_id, hit1_tail, nullptr, 1);
  cudaDeviceSynchronize();
  if (!st.is_ok()) {
    cleanup();
    return false;
  }
  std::array<float, 4> tail_sc{};
  cudaMemcpy(tail_sc.data(),
             shared_k_comp_sc[0] + static_cast<size_t>(hit1_tail) * 4,
             4 * sizeof(float), cudaMemcpyDeviceToHost);
  // 73 % 16 = 9 -> sub-blocks 0 & 1 valid, sub-blocks 2 & 3 MUST be 0.0f!
  const bool ok_tail_sc = (tail_sc[0] == 1.5f && tail_sc[1] == 2.5f &&
                           tail_sc[2] == 0.0f && tail_sc[3] == 0.0f);
  std::vector<int32_t> slot1_pt = hit1_full;
  slot1_pt.push_back(hit1_tail);
  cache.release_pages(slot1_pt);

  // 2) Active request pressure forces D2H spill of cached pages to Tier-2 Host:
  // Allocating 9 private pages out of 10 MUST evict & spill 6 cached pages!
  std::vector<int32_t> pressure_pt;
  st = cache.allocate_pages(9, pressure_pt);
  if (!st.is_ok()) {
    std::fprintf(stderr,
                 "allocate_pages(9) under eviction pressure failed: %s\n",
                 st.message.c_str());
    cleanup();
    return false;
  }
  // Overwrite all 9 allocated private pages in GPU VRAM so subsequent hit
  // MUST come back cleanly from Tier-2 Pinned Host KV Pool!
  for (int pp : pressure_pt) {
    cudaMemset(shared_k[0] + static_cast<size_t>(pp) * kv_page_elems, 0x5A,
               kv_page_elems);
  }
  cudaDeviceSynchronize();
  auto st_spill = cache.stats();
  if (st_spill.active_gpu_kv_pages != 9 || st_spill.used_host_kv_pages < 6) {
    std::fprintf(stderr,
                 "PrefixCache Tier-2 Host KV spill mismatch: active=%d "
                 "host_pg=%d\n",
                 st_spill.active_gpu_kv_pages, st_spill.used_host_kv_pages);
    cleanup();
    return false;
  }
  cache.release_pages(pressure_pt);

  // 3) Image hash isolation: same tokens + different image_hash -> MISS!
  std::vector<int32_t> miss_full;
  int32_t miss_tail = -1;
  auto miss_img = cache.lookup_and_pin(q_a.data(), 90,
                                       {PrefixImageSig{0xDEADBEEFULL, 10, 16}},
                                       miss_full, miss_tail);
  if (miss_img.hit) {
    std::fprintf(stderr,
                 "PrefixCache false hit across different image_hash!\n");
    cleanup();
    return false;
  }

  // 4) Clobber slot 1 recurrent state, lookup A with `defer_host_h2d = true` ->
  //    MUST stream Tier-2 Host pages + GDN asynchronously on `h2d_stream` and
  //    synchronize via LayerRestoreEvents onto a non-blocking compute stream!
  auto &rp1 = slot_ptrs[1];
  for (int i = 0; i < kNumGdn; ++i) {
    cudaMemset(rp1.gdn_states[i], 0x5A, gdn_st_elems * 4);
    cudaMemset(rp1.gdn_convs[i], 0x5A, gdn_cv_elems * 2);
  }
  cudaMemset(rp1.ple_conv_state, 0x5A, 8192 * 9 * 2);
  cudaMemset(rp1.last_hc, 0x5A, 8192 * 2);
  for (int i = 0; i < kNumAttn; ++i) {
    cudaMemset(rp1.k_raw_ring[i], 0x5A, 1024 * 128 * 4);
    cudaMemset(rp1.k_pos_ring[i], 0x5A, 1024 * 3 * 4);
  }
  cudaDeviceSynchronize();

  std::vector<int32_t> hit2_full;
  int32_t hit2_tail = -1;
  auto hit2 = cache.lookup_and_pin(q_a.data(), 90, imgs_a, hit2_full, hit2_tail,
                                   /*defer_host_h2d=*/true);
  if (!hit2.hit || !hit2.from_host_tier || !hit2.async_pending ||
      hit2.matched_tokens != 73 || hit2.next_text_pos != 61 ||
      hit2.mrope_pos_delta != -12 || hit2_full.size() != 4 || hit2_tail < 0 ||
      cache.host_kv_uva_layer_ptr(0, 0) == nullptr) {
    std::fprintf(stderr,
                 "PrefixCache async Tier-2 promote mismatch: hit=%d host=%d "
                 "async=%d len=%d full=%zu tail=%d\n",
                 hit2.hit, hit2.from_host_tier, hit2.async_pending,
                 hit2.matched_tokens, hit2_full.size(), hit2_tail);
    cleanup();
    return false;
  }
  cudaStream_t cmp_stream = nullptr;
  cudaStreamCreateWithFlags(&cmp_stream, cudaStreamNonBlocking);
  LayerRestoreEvents evts{};
  st = cache.restore_rank_async(0, hit2.entry_id, hit2_tail, cmp_stream, 1,
                                evts);
  if (!st.is_ok() || !evts.active || !evts.meta_ready || !evts.all_done) {
    std::fprintf(stderr, "PrefixCache restore_rank_async failed: %s\n",
                 st.message.c_str());
    cudaStreamDestroy(cmp_stream);
    cleanup();
    return false;
  }
  cudaStreamWaitEvent(cmp_stream, evts.meta_ready, 0);
  for (int g = 0; g < evts.num_gdn_groups; ++g)
    cudaStreamWaitEvent(cmp_stream, evts.gdn_grp_ready[g], 0);
  for (int l = 0; l < evts.num_attn_layers; ++l)
    cudaStreamWaitEvent(cmp_stream, evts.attn_ready[l], 0);
  cudaStreamSynchronize(cmp_stream);
  st = cache.finalize_async_restore(hit2.entry_id);
  cudaStreamDestroy(cmp_stream);
  if (!st.is_ok()) {
    std::fprintf(stderr, "PrefixCache finalize_async_restore failed: %s\n",
                 st.message.c_str());
    cleanup();
    return false;
  }

  std::vector<float> got_gdn(gdn_st_elems);
  cudaMemcpy(got_gdn.data(), rp1.gdn_states[0], gdn_st_elems * 4,
             cudaMemcpyDeviceToHost);
  std::vector<__nv_bfloat16> got_hc(8192);
  cudaMemcpy(got_hc.data(), rp1.last_hc, 8192 * 2, cudaMemcpyDeviceToHost);
  std::vector<float> got_ring(1024 * 128);
  cudaMemcpy(got_ring.data(), rp1.k_raw_ring[0], 1024 * 128 * 4,
             cudaMemcpyDeviceToHost);

  const bool ok_gdn =
      (std::memcmp(got_gdn.data(), h_gdn_a.data(), gdn_st_elems * 4) == 0);
  const bool ok_hc = (std::memcmp(got_hc.data(), h_hc_a.data(), 8192 * 2) == 0);
  bool ok_kv = true;
  std::vector<int8_t> got_pg(kv_page_elems);
  std::vector<int32_t> check_pt = hit2_full;
  check_pt.push_back(hit2_tail);
  for (int lp = 0; lp < 5; ++lp) {
    const int32_t pp = check_pt[static_cast<size_t>(lp)];
    cudaMemcpy(got_pg.data(),
               shared_k[0] + static_cast<size_t>(pp) * kv_page_elems,
               kv_page_elems, cudaMemcpyDeviceToHost);
    if (std::memcmp(got_pg.data(), h_k_logical[lp].data(), kv_page_elems) != 0)
      ok_kv = false;
  }
  const bool ok_ring = (std::memcmp(got_ring.data() + 72 * 128,
                                    h_ring_a.data() + 72 * 128, 128 * 4) == 0);

  cache.release_pages(check_pt);
  cache.clear();
  const bool ok_clear = (cache.stats().free_gpu_kv_pages == kTotalGpuPages);

  std::printf("[Test 7] Qwen4PrefixCache (unified pool, zero-copy GPU hit, "
              "Tier2Host spill=%dpg->promote, bit-exact gdn=%d hc=%d kv=%d "
              "ring=%d tail_sc=%d clear=%d)\n",
              st_spill.used_host_kv_pages, ok_gdn, ok_hc, ok_kv, ok_ring,
              ok_tail_sc, ok_clear);

  cleanup();
  return ok_gdn && ok_hc && ok_kv && ok_ring && ok_tail_sc && ok_clear;
}

template <typename KernelsT, typename Qwen4T>
bool test_batched_int4_g64_and_uva_prep_impl(const KernelsT &kops,
                                             const Qwen4T &qops,
                                             std::mt19937 &rng) {
  constexpr int32_t N = 2048, K = 2048, M = 7;
  auto h_x = rand_bf16(M * K, 1.0f, rng);
  auto h_w = rand_bf16(N * K, 0.1f, rng);
  auto *d_x = gpu_alloc_copy(h_x);
  auto *d_w = gpu_alloc_copy(h_w);
  OwnedQuantAct<KernelsT> x_q;
  x_q.init(kops, M, K);
  kops.quantize_act(d_x, x_q.view, M, K, nullptr);
  OwnedDraftLmHead<Qwen4T> w;
  auto st = w.init(qops, d_w, N, K);
  auto *d_out_b = gpu_alloc<__nv_bfloat16>(M * N);
  auto *d_out_1 = gpu_alloc<__nv_bfloat16>(M * N);

  if (st.is_ok()) {
    st = qops.launch_draft_lm_head_gemv(x_q.view, d_out_b, w.view, nullptr, M);
  }
  for (int m = 0; m < M; ++m) {
    auto x_row = kops.slice_act_rows(x_q.view, m, K);
    qops.launch_draft_lm_head_gemv(x_row, d_out_1 + m * N, w.view, nullptr, 1);
  }
  cudaDeviceSynchronize();
  std::vector<__nv_bfloat16> ob(M * N), o1(M * N);
  cudaMemcpy(ob.data(), d_out_b, ob.size() * 2, cudaMemcpyDeviceToHost);
  cudaMemcpy(o1.data(), d_out_1, o1.size() * 2, cudaMemcpyDeviceToHost);
  const bool ok_i4 =
      st.is_ok() && (std::memcmp(ob.data(), o1.data(), ob.size() * 2) == 0);

  // Test UVA draft prep + MTP catch-up packer
  constexpr int32_t B = 2, K_d = 2, W_d = 3, H = 2048, V = 64;
  uint16_t *h_uva = nullptr, *d_uva = nullptr;
  cudaHostAlloc(&h_uva, V * H * 2, cudaHostAllocMapped | cudaHostAllocPortable);
  cudaHostGetDevicePointer(&d_uva, h_uva, 0);
  for (int i = 0; i < V * H; ++i)
    h_uva[i] = static_cast<uint16_t>(0x3F80 + (i & 0x3F));

  std::vector<int32_t> pt0 = {10, 20, 30, 40}, pt1 = {50, 60, 70, 80};
  auto *d_pt0 = gpu_alloc_copy(pt0);
  auto *d_pt1 = gpu_alloc_copy(pt1);
  std::vector<int32_t> h_samp = {17, 42}, h_kvl = {15, 31},
                       h_pos = {15, 15, 15, 31, 31, 31}, h_sm = {0, 0};
  auto *d_samp = gpu_alloc_copy(h_samp);
  auto *d_dtok = gpu_alloc<int32_t>(B * K_d);
  auto *d_demb = gpu_alloc<__nv_bfloat16>(B * H);
  auto *d_vemb = gpu_alloc<__nv_bfloat16>(B * W_d * H);
  auto *d_kvl = gpu_alloc_copy(h_kvl);
  auto *d_pos = gpu_alloc_copy(h_pos);
  auto *d_sm = gpu_alloc_copy(h_sm);

  Qwen4DraftUvaSlots us{};
  us.batch_size = B;
  us.page_tables[0] = d_pt0;
  us.page_tables[1] = d_pt1;
  st = launch_qwen4_uva_draft_prep({.d_embed_uva = d_uva,
                                    .vocab_size = V,
                                    .hidden_size = H,
                                    .d_sampled_tokens = d_samp,
                                    .d_draft_tokens = d_dtok,
                                    .draft_embed_dev = d_demb,
                                    .verify_embed_dev = d_vemb,
                                    .d_kv_lens = d_kvl,
                                    .d_pos_ids = d_pos,
                                    .d_slot_mapping = d_sm,
                                    .slots = us,
                                    .draft_step = 0,
                                    .K = K_d,
                                    .W = W_d,
                                    .advance_state = true},
                                   nullptr);
  cudaDeviceSynchronize();
  std::vector<uint16_t> got_de(B * H);
  std::vector<int32_t> got_kvl(B), got_sm(B), got_dt(B * K_d);
  cudaMemcpy(got_de.data(), d_demb, B * H * 2, cudaMemcpyDeviceToHost);
  cudaMemcpy(got_kvl.data(), d_kvl, B * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(got_sm.data(), d_sm, B * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(got_dt.data(), d_dtok, B * K_d * 4, cudaMemcpyDeviceToHost);
  const bool ok_uva =
      st.is_ok() && std::memcmp(got_de.data(), h_uva + 17 * H, H * 2) == 0 &&
      std::memcmp(got_de.data() + H, h_uva + 42 * H, H * 2) == 0 &&
      got_kvl[0] == 16 && got_kvl[1] == 32 && got_sm[0] == 20 * 16 + 0 &&
      got_sm[1] == 70 * 16 + 0 && got_dt[0] == 17 && got_dt[2] == 42;

  std::printf("[Test 8] Batched DraftHead (M=7 bit-exact=%d) & UVA DraftPrep "
              "(exact=%d)\n",
              ok_i4, ok_uva);

  cudaFreeHost(h_uva);
  cudaFree(d_x);
  cudaFree(d_w);
  cudaFree(d_out_b);
  cudaFree(d_out_1);
  cudaFree(d_pt0);
  cudaFree(d_pt1);
  cudaFree(d_samp);
  cudaFree(d_dtok);
  cudaFree(d_demb);
  cudaFree(d_vemb);
  cudaFree(d_kvl);
  cudaFree(d_pos);
  cudaFree(d_sm);
  return ok_i4 && ok_uva;
}

bool test_batched_int4_g64_and_uva_prep(std::mt19937 &rng) {
  bool ok = false;
  auto st = dispatch_current_device_qwen4_arch([&](auto kops, auto qops) {
    ok = test_batched_int4_g64_and_uva_prep_impl(kops, qops, rng);
    return Status::ok();
  });
  return st.is_ok() && ok;
}

bool test_qwen4_parallel_planner() {
  Qwen4Config cfg{};
  cfg.layer_types.resize(40, LayerType::LinearAttention);
  for (int i = 3; i < 40; i += 4)
    cfg.layer_types[static_cast<size_t>(i)] = LayerType::FullAttention;
  Qwen4VisionConfig vcfg{};
  DFlash2Config dcfg{};

  DeviceMesh mesh2 = DeviceMesh::from_specs(
      {GpuDeviceInfo{0, "RTX3080", 8, 6, 20ULL << 30, 19ULL << 30, true, true},
       GpuDeviceInfo{1, "RTX3080", 8, 6, 20ULL << 30, 19ULL << 30, true, true}},
      64ULL << 30, 48ULL << 30);
  DeviceMesh mesh1 =
      DeviceMesh::from_specs({GpuDeviceInfo{0, "RTX5090", 12, 0, 32ULL << 30,
                                            31ULL << 30, true, true}},
                             64ULL << 30, 48ULL << 30);
  DeviceMesh mesh4 = DeviceMesh::from_specs(
      {GpuDeviceInfo{0, "G0", 8, 6, 20ULL << 30, 19ULL << 30, true, true},
       GpuDeviceInfo{1, "G1", 8, 6, 20ULL << 30, 19ULL << 30, true, true},
       GpuDeviceInfo{2, "G2", 8, 6, 20ULL << 30, 19ULL << 30, true, true},
       GpuDeviceInfo{3, "G3", 8, 6, 20ULL << 30, 19ULL << 30, true, true}});

  // 1. Default 2-GPU Auto-Planner (Plan-B + DFlash2).
  ParallelPlan empty_plan;
  Qwen4ResolvedParallelPlan rp2;
  auto st = Qwen4ParallelPlanner::resolve(mesh2, cfg, &vcfg, &dcfg, true, false,
                                          true, empty_plan, rp2);
  bool ok =
      st.is_ok() && rp2.world_size() == 2 && rp2.vision.enabled &&
      rp2.vision.mode == ParallelMode::PP && rp2.vision.num_stages() == 2 &&
      rp2.vision.stages[0].layer_count == 14 &&
      rp2.vision.stages[1].layer_count == 13 &&
      rp2.ranks[0].gdn_out_op == TransitionOp::AllReduce &&
      rp2.ranks[0].attn_out_op == TransitionOp::AllReduce &&
      rp2.ranks[0].moe_out_op == TransitionOp::SplitPushOverlapWait &&
      rp2.ranks[0].lm_out_op == TransitionOp::TpTopKPacket &&
      rp2.ranks[0].expert_begin == 0 && rp2.ranks[0].expert_count == 128 &&
      rp2.ranks[1].expert_begin == 128 && rp2.ranks[1].expert_count == 128;
  const size_t w0_sym = Qwen4ParallelPlanner::estimate_rank_weight_arena_bytes(
      cfg, &dcfg, rp2.ranks[0], false, true, false);
  const size_t w1_sym = Qwen4ParallelPlanner::estimate_rank_weight_arena_bytes(
      cfg, &dcfg, rp2.ranks[1], false, true, false);
  ok &=
      (w0_sym == w1_sym && w0_sym >= (10ULL << 30) && w0_sym <= (11ULL << 30));

  // 2. Default 1-GPU Auto-Planner (all NoOp transitions).
  Qwen4ResolvedParallelPlan rp1;
  st = Qwen4ParallelPlanner::resolve(mesh1, cfg, &vcfg, &dcfg, true, false,
                                     true, empty_plan, rp1);
  ok &= st.is_ok() && rp1.world_size() == 1 &&
        rp1.vision.mode == ParallelMode::Single &&
        rp1.vision.stages[0].layer_count == 27 &&
        rp1.ranks[0].gdn_out_op == TransitionOp::NoOp &&
        rp1.ranks[0].attn_out_op == TransitionOp::NoOp &&
        rp1.ranks[0].moe_out_op == TransitionOp::NoOp &&
        rp1.ranks[0].lm_out_op == TransitionOp::NoOp &&
        rp1.ranks[0].dflash_out_op == TransitionOp::NoOp &&
        rp1.ranks[0].expert_count == 256;

  // 3. Asymmetric heterogeneous plan: EP 152+104, ViT PP 20+7, replicated
  //    LMHead, host_mmap embed (builtin MTP). Also verify DFlash2 + host_mmap
  //    fails fast.
  ParallelPlan asym_plan;
  ok &= apply_parallel_override(asym_plan, "moe_routed=ep:152,104").is_ok();
  ok &= apply_parallel_override(asym_plan, "vision=pp:20+7").is_ok();
  ok &= apply_parallel_override(asym_plan, "lm_head=replicated").is_ok();
  ok &= apply_parallel_override(asym_plan, "embed=host_mmap").is_ok();
  Qwen4ResolvedParallelPlan rp_asym;
  ok &= !Qwen4ParallelPlanner::resolve(mesh2, cfg, &vcfg, &dcfg, true, false,
                                       true, asym_plan, rp_asym)
             .is_ok();
  st = Qwen4ParallelPlanner::resolve(mesh2, cfg, &vcfg, nullptr, true, true,
                                     false, asym_plan, rp_asym);
  const size_t w0_asym = Qwen4ParallelPlanner::estimate_rank_weight_arena_bytes(
      cfg, nullptr, rp_asym.ranks[0], true, false, false);
  const size_t w1_asym = Qwen4ParallelPlanner::estimate_rank_weight_arena_bytes(
      cfg, nullptr, rp_asym.ranks[1], true, false, false);
  ok &= st.is_ok() && rp_asym.ranks[0].expert_begin == 0 &&
        rp_asym.ranks[0].expert_count == 152 &&
        rp_asym.ranks[1].expert_begin == 152 &&
        rp_asym.ranks[1].expert_count == 104 &&
        rp_asym.ranks[0].lm_out_op == TransitionOp::NoOp &&
        rp_asym.ranks[0].vocab_count == cfg.vocab_size &&
        rp_asym.ranks[1].vocab_begin == 0 &&
        rp_asym.ranks[0].embed_mode == ParallelMode::HostMmap &&
        rp_asym.vision.stages[0].layer_count == 20 &&
        rp_asym.vision.stages[1].layer_count == 7 && (w0_asym > w1_asym);

  // 4. ViT single:1 placement.
  ParallelPlan vit1_plan;
  ok &= apply_parallel_override(vit1_plan, "vision=single:1").is_ok();
  Qwen4ResolvedParallelPlan rp_vit1;
  st = Qwen4ParallelPlanner::resolve(mesh2, cfg, &vcfg, &dcfg, true, false,
                                     true, vit1_plan, rp_vit1);
  ok &= st.is_ok() && rp_vit1.vision.mode == ParallelMode::Single &&
        rp_vit1.vision.stages[0].mesh_rank == 1 &&
        rp_vit1.vision.estimate_rank_weight_bytes(vcfg, 0) == 0 &&
        rp_vit1.vision.estimate_rank_weight_bytes(vcfg, 1) > 0;

  // 5. Fail-fast validation cases.
  ParallelPlan bad_comp;
  ok &= apply_parallel_override(bad_comp, "nonexistent=tp:2").is_ok();
  ok &= !Qwen4ParallelPlanner::resolve(mesh2, cfg, &vcfg, &dcfg, true, false,
                                       true, bad_comp, rp2)
             .is_ok();

  ParallelPlan bad_ep;
  ok &= apply_parallel_override(bad_ep, "moe_routed=ep:100,100").is_ok();
  ok &= !Qwen4ParallelPlanner::resolve(mesh2, cfg, &vcfg, &dcfg, true, false,
                                       true, bad_ep, rp2)
             .is_ok();

  ParallelPlan bad_vit;
  ok &= apply_parallel_override(bad_vit, "vision=pp:10+10").is_ok();
  ok &= !Qwen4ParallelPlanner::resolve(mesh2, cfg, &vcfg, &dcfg, true, false,
                                       true, bad_vit, rp2)
             .is_ok();

  ok &= !Qwen4ParallelPlanner::resolve(mesh4, cfg, &vcfg, &dcfg, true, false,
                                       true, empty_plan, rp2)
             .is_ok();

  std::printf("[Test 9] Qwen4ParallelPlanner (ok=%d | sym=%.2fGiB | "
              "asym=%.2f/%.2fGiB | %s)\n",
              ok, static_cast<double>(w0_sym) / (1024.0 * 1024.0 * 1024.0),
              static_cast<double>(w0_asym) / (1024.0 * 1024.0 * 1024.0),
              static_cast<double>(w1_asym) / (1024.0 * 1024.0 * 1024.0),
              rp_asym.summary.c_str());
  return ok;
}

// ============================================================================
// Test 10: Active Host-UVA Offload + GPU k_comp Mirror + Direct-UVA
//          Tier-2 Host Prefix Hit
// ============================================================================
bool test_hybrid_uva_offload_and_direct_hit(std::mt19937 &rng) {
  constexpr int32_t kNumGdn = 4;
  constexpr int32_t kNumAttn = 3; // 2 main + 1 MTP
  constexpr int32_t kHv = 4;
  constexpr int32_t kDqkv = 256;
  constexpr int32_t kHkv = 1;
  constexpr int32_t kHd = 256;
  constexpr int32_t kGpuPages = 8;
  constexpr int32_t kHostPages = 16;
  constexpr int32_t kTotalCompPages = kGpuPages + kHostPages;

  const size_t gdn_st_elems = static_cast<size_t>(kHv) * 128 * 128;
  const size_t gdn_cv_elems = static_cast<size_t>(kDqkv) * 3;
  const size_t kv_page_elems = static_cast<size_t>(kHkv) * 16 * kHd;
  const size_t kv_elems = static_cast<size_t>(kGpuPages) * kv_page_elems;
  const size_t sc_elems = static_cast<size_t>(kGpuPages) * kHkv * 16;
  const size_t comp_blocks = static_cast<size_t>(kTotalCompPages) * 4;

  std::vector<int8_t *> shared_k(kNumAttn), shared_v(kNumAttn),
      shared_k_comp_i8(kNumAttn);
  std::vector<float *> shared_ks(kNumAttn), shared_vs(kNumAttn),
      shared_k_comp_sc(kNumAttn);
  for (int i = 0; i < kNumAttn; ++i) {
    shared_k[i] = gpu_alloc<int8_t>(kv_elems);
    shared_v[i] = gpu_alloc<int8_t>(kv_elems);
    shared_ks[i] = gpu_alloc<float>(sc_elems);
    shared_vs[i] = gpu_alloc<float>(sc_elems);
    shared_k_comp_i8[i] = gpu_alloc<int8_t>(comp_blocks * 128);
    shared_k_comp_sc[i] = gpu_alloc<float>(comp_blocks);
    cudaMemset(shared_k_comp_i8[i], 0, comp_blocks * 128);
    cudaMemset(shared_k_comp_sc[i], 0, comp_blocks * sizeof(float));
  }

  RankStatePointers rp{};
  rp.rank = 0;
  rp.device_id = 0;
  rp.num_gdn_layers = kNumGdn;
  rp.gdn_hv_local = kHv;
  rp.gdn_dqkv_local = kDqkv;
  rp.num_attn_layers = kNumAttn;
  rp.attn_hkv_local = kHkv;
  rp.attn_head_dim = kHd;
  rp.kv_elem_bytes = sizeof(int8_t);
  rp.kv_scale_bytes = sizeof(float);
  rp.idx_elem_bytes = sizeof(int8_t);
  rp.idx_scale_bytes = sizeof(float);
  rp.k_comp_capacity_pages = kTotalCompPages;
  rp.has_mtp = true;
  for (int i = 0; i < kNumGdn; ++i) {
    rp.gdn_states.push_back(gpu_alloc<float>(gdn_st_elems));
    rp.gdn_convs.push_back(gpu_alloc<__nv_bfloat16>(gdn_cv_elems));
    cudaMemset(rp.gdn_states[i], 0x11 + i, gdn_st_elems * sizeof(float));
    cudaMemset(rp.gdn_convs[i], 0x22 + i, gdn_cv_elems * sizeof(__nv_bfloat16));
  }
  rp.ple_conv_state = gpu_alloc<__nv_bfloat16>(8192 * 9);
  rp.last_hc = gpu_alloc<__nv_bfloat16>(8192);
  cudaMemset(rp.ple_conv_state, 0x33, 8192 * 9 * sizeof(__nv_bfloat16));
  cudaMemset(rp.last_hc, 0x44, 8192 * sizeof(__nv_bfloat16));
  for (int i = 0; i < kNumAttn; ++i) {
    rp.k_cache.push_back(reinterpret_cast<uint8_t *>(shared_k[i]));
    rp.v_cache.push_back(reinterpret_cast<uint8_t *>(shared_v[i]));
    rp.k_scales.push_back(reinterpret_cast<uint8_t *>(shared_ks[i]));
    rp.v_scales.push_back(reinterpret_cast<uint8_t *>(shared_vs[i]));
    rp.k_comp.push_back(reinterpret_cast<uint8_t *>(shared_k_comp_i8[i]));
    rp.k_comp_scale.push_back(reinterpret_cast<uint8_t *>(shared_k_comp_sc[i]));
    rp.k_raw_ring.push_back(gpu_alloc<float>(1024 * 128));
    rp.k_pos_ring.push_back(gpu_alloc<int32_t>(1024 * 3));
    cudaMemset(rp.k_raw_ring[i], 0, 1024 * 128 * sizeof(float));
    cudaMemset(rp.k_pos_ring[i], 0, 1024 * 3 * sizeof(int32_t));
  }

  cudaStream_t cmp_stream = nullptr;
  cudaStreamCreateWithFlags(&cmp_stream, cudaStreamNonBlocking);

  auto cleanup = [&]() {
    if (cmp_stream)
      cudaStreamDestroy(cmp_stream);
    for (int i = 0; i < kNumGdn; ++i) {
      cudaFree(rp.gdn_states[i]);
      cudaFree(rp.gdn_convs[i]);
    }
    cudaFree(rp.ple_conv_state);
    cudaFree(rp.last_hc);
    for (int i = 0; i < kNumAttn; ++i) {
      cudaFree(rp.k_raw_ring[i]);
      cudaFree(rp.k_pos_ring[i]);
      cudaFree(shared_k[i]);
      cudaFree(shared_v[i]);
      cudaFree(shared_ks[i]);
      cudaFree(shared_vs[i]);
      cudaFree(shared_k_comp_i8[i]);
      cudaFree(shared_k_comp_sc[i]);
    }
  };

  Qwen4PrefixCacheConfig cfg;
  cfg.prefix_caching_enabled = true;
  cfg.total_gpu_kv_pages = kGpuPages;
  cfg.max_gpu_entries = 2;
  cfg.max_host_entries = 4;
  cfg.max_host_kv_pages = kHostPages;
  cfg.min_prefix_tokens = 32;

  Qwen4PrefixCache cache;
  auto st = cache.init(cfg, {rp});
  if (!st.is_ok()) {
    std::fprintf(stderr, "Test 10 init failed: %s\n", st.message.c_str());
    cleanup();
    return false;
  }

  // Allocate 6 GPU pages (covering 90 tokens: 5 full + 1 tail).
  std::vector<int32_t> pt;
  st = cache.allocate_pages(6, pt);
  if (!st.is_ok() || pt.size() != 6) {
    cleanup();
    return false;
  }

  std::uniform_int_distribution<int> byte_dist(-120, 120);
  std::vector<std::vector<int8_t>> ref_k(6, std::vector<int8_t>(kv_page_elems));
  std::vector<std::vector<int8_t>> ref_v(6, std::vector<int8_t>(kv_page_elems));
  std::vector<std::vector<float>> ref_ks(6, std::vector<float>(kHkv * 16));
  std::vector<std::vector<float>> ref_vs(6, std::vector<float>(kHkv * 16));
  std::vector<std::vector<int8_t>> ref_kc(6, std::vector<int8_t>(4 * 128));
  std::vector<std::vector<float>> ref_kcs(6, std::vector<float>(4));
  for (int p = 0; p < 6; ++p) {
    for (size_t i = 0; i < kv_page_elems; ++i) {
      ref_k[p][i] = static_cast<int8_t>(byte_dist(rng));
      ref_v[p][i] = static_cast<int8_t>(byte_dist(rng));
    }
    for (int i = 0; i < kHkv * 16; ++i) {
      ref_ks[p][i] = 0.01f * static_cast<float>(p * 16 + i + 1);
      ref_vs[p][i] = 0.02f * static_cast<float>(p * 16 + i + 1);
    }
    for (int i = 0; i < 4 * 128; ++i) {
      ref_kc[p][i] = static_cast<int8_t>(byte_dist(rng));
    }
    for (int i = 0; i < 4; ++i) {
      ref_kcs[p][i] = 0.5f * static_cast<float>(p * 4 + i + 1);
    }
    const int32_t pp = pt[static_cast<size_t>(p)];
    for (int l = 0; l < kNumAttn; ++l) {
      cudaMemcpy(shared_k[l] + static_cast<size_t>(pp) * kv_page_elems,
                 ref_k[p].data(), kv_page_elems, cudaMemcpyHostToDevice);
      cudaMemcpy(shared_v[l] + static_cast<size_t>(pp) * kv_page_elems,
                 ref_v[p].data(), kv_page_elems, cudaMemcpyHostToDevice);
      cudaMemcpy(shared_ks[l] + static_cast<size_t>(pp) * kHkv * 16,
                 ref_ks[p].data(), kHkv * 16 * sizeof(float),
                 cudaMemcpyHostToDevice);
      cudaMemcpy(shared_vs[l] + static_cast<size_t>(pp) * kHkv * 16,
                 ref_vs[p].data(), kHkv * 16 * sizeof(float),
                 cudaMemcpyHostToDevice);
      cudaMemcpy(shared_k_comp_i8[l] + static_cast<size_t>(pp) * 4 * 128,
                 ref_kc[p].data(), 4 * 128, cudaMemcpyHostToDevice);
      cudaMemcpy(shared_k_comp_sc[l] + static_cast<size_t>(pp) * 4,
                 ref_kcs[p].data(), 4 * sizeof(float), cudaMemcpyHostToDevice);
    }
  }
  cudaDeviceSynchronize();

  // 1. Offload the oldest 4 active pages [0..3] to Host UVA!
  std::vector<int32_t> victims(pt.begin(), pt.begin() + 4);
  std::vector<int32_t> neg_pages;
  st = cache.offload_active_pages(victims, {cmp_stream}, neg_pages);
  cudaStreamSynchronize(cmp_stream);
  bool ok_offload = st.is_ok() && neg_pages.size() == 4 &&
                    cache.available_gpu_pages() == 6 &&
                    cache.stats().active_host_kv_pages == 4 &&
                    cache.stats().active_offload_pages == 4;

  // Overwrite the freed original GPU pages to prove Host UVA + GPU k_comp
  // mirror are fully decoupled from original GPU slots.
  for (int32_t vp : victims) {
    for (int l = 0; l < kNumAttn; ++l) {
      cudaMemset(shared_k[l] + static_cast<size_t>(vp) * kv_page_elems, 0x5A,
                 kv_page_elems);
      cudaMemset(shared_k_comp_i8[l] + static_cast<size_t>(vp) * 4 * 128, 0x5A,
                 4 * 128);
    }
  }
  cudaDeviceSynchronize();

  // Verify bit-exact GPU k_comp mirror AND Host UVA slab contents.
  bool ok_mirror = true;
  bool ok_uva_slab = true;
  const size_t stride = cache.host_layer_page_bytes(0);
  for (int p = 0; p < 4; ++p) {
    const int32_t neg = neg_pages[static_cast<size_t>(p)];
    if (neg >= 0) {
      ok_offload = false;
      continue;
    }
    const int32_t hp = -(neg + 1);
    const int32_t mirror_pg = kGpuPages + hp;
    for (int l = 0; l < kNumAttn; ++l) {
      std::vector<int8_t> got_kc(4 * 128);
      std::vector<float> got_kcs(4);
      cudaMemcpy(got_kc.data(),
                 shared_k_comp_i8[l] + static_cast<size_t>(mirror_pg) * 4 * 128,
                 4 * 128, cudaMemcpyDeviceToHost);
      cudaMemcpy(got_kcs.data(),
                 shared_k_comp_sc[l] + static_cast<size_t>(mirror_pg) * 4,
                 4 * sizeof(float), cudaMemcpyDeviceToHost);
      if (got_kc != ref_kc[p] || got_kcs != ref_kcs[p])
        ok_mirror = false;

      const uint8_t *uva_base =
          cache.host_kv_uva_layer_ptr(0, l) + static_cast<size_t>(hp) * stride;
      std::vector<uint8_t> slab(stride);
      cudaMemcpy(slab.data(), uva_base, stride, cudaMemcpyDeviceToHost);
      const size_t k_off = 0;
      const size_t v_off = kv_page_elems;
      const size_t ks_off = 2 * kv_page_elems;
      const size_t vs_off = ks_off + kHkv * 16 * sizeof(float);
      if (std::memcmp(slab.data() + k_off, ref_k[p].data(), kv_page_elems) !=
              0 ||
          std::memcmp(slab.data() + v_off, ref_v[p].data(), kv_page_elems) !=
              0 ||
          std::memcmp(slab.data() + ks_off, ref_ks[p].data(),
                      kHkv * 16 * sizeof(float)) != 0 ||
          std::memcmp(slab.data() + vs_off, ref_vs[p].data(),
                      kHkv * 16 * sizeof(float)) != 0) {
        ok_uva_slab = false;
      }
    }
  }

  // 2. Save prefix checkpoint on the hybrid page table (4 Host UVA + 2 GPU)!
  std::vector<int32_t> hybrid_pt = neg_pages;
  hybrid_pt.push_back(pt[4]);
  hybrid_pt.push_back(pt[5]);
  std::vector<int32_t> toks(100);
  for (int i = 0; i < 100; ++i)
    toks[i] = 5000 + i;

  const int32_t eid = cache.begin_save_paged(toks.data(), 90, {}, hybrid_pt, 90,
                                             0, {5088, 5089});
  bool ok_save = (eid >= 0) && cache.save_rank(0, eid, cmp_stream, 0).is_ok();
  cudaStreamSynchronize(cmp_stream);
  if (eid >= 0)
    cache.commit_save(eid);
  cache.release_pages(hybrid_pt);
  ok_save &= (cache.stats().active_host_kv_pages == 0);

  // 3. Lookup with force_direct_uva = true -> zero KV H2D copy!
  std::vector<int32_t> hit_full;
  int32_t hit_tail = -1;
  auto hit = cache.lookup_and_pin(toks.data(), 100, {}, hit_full, hit_tail,
                                  /*defer_host_h2d=*/true,
                                  /*force_direct_uva=*/true);
  bool ok_direct = hit.hit && hit.from_host_tier && hit.matched_tokens == 90 &&
                   hit.direct_uva_pages == 4 && hit.promoted_host_pages == 0 &&
                   hit_full.size() == 5 && hit_full[0] < 0 && hit_full[3] < 0 &&
                   hit_full[4] >= 0 && hit_tail >= 0 &&
                   cache.stats().active_host_kv_pages == 4;
  if (hit.hit) {
    LayerRestoreEvents evts{};
    ok_direct &=
        cache.restore_rank_async(0, hit.entry_id, hit_tail, cmp_stream, 0, evts)
            .is_ok();
    cudaStreamSynchronize(cmp_stream);
    ok_direct &= cache.finalize_async_restore(hit.entry_id).is_ok();
    std::vector<int32_t> rel = hit_full;
    rel.push_back(hit_tail);
    cache.release_pages(rel);
  }

  // 4. Adaptive Partial Direct-UVA + Sink/Tail promotion:
  //    Evict page 4 from GPU so all 5 full pages live on Host only; lookup
  //    with adaptive policy (keep_sink=1, keep_hot_tail=2, max_frac=0.50 ->
  //    5 > 4 triggers adaptive partial promotion: promotes page 0 [sink] +
  //    pages 3,4 [tail] = 3 pages to GPU, keeps cold middle pages 1,2 in UVA!).
  std::vector<int32_t> flush_gpu;
  bool ok_adaptive = cache.allocate_pages(kGpuPages, flush_gpu).is_ok();
  cache.release_pages(flush_gpu);
  std::vector<int32_t> adapt_full;
  int32_t adapt_tail = -1;
  PrefixLookupOptions aopts;
  aopts.defer_host_h2d = true;
  aopts.enable_adaptive_direct_uva = true;
  aopts.keep_sink_pages = 1;
  aopts.keep_hot_tail_pages = 2;
  aopts.max_promote_pool_fraction = 0.50f;
  auto ahit =
      cache.lookup_and_pin(toks.data(), 100, {}, adapt_full, adapt_tail, aopts);
  ok_adaptive &= ahit.hit && ahit.from_host_tier &&
                 ahit.promoted_host_pages == 3 && ahit.direct_uva_pages == 2 &&
                 adapt_full.size() == 5 && adapt_full[0] >= 0 &&
                 adapt_full[1] < 0 && adapt_full[2] < 0 && adapt_full[3] >= 0 &&
                 adapt_full[4] >= 0 && adapt_tail >= 0;
  if (ahit.hit) {
    LayerRestoreEvents evts{};
    ok_adaptive &= cache
                       .restore_rank_async(0, ahit.entry_id, adapt_tail,
                                           cmp_stream, 0, evts)
                       .is_ok();
    if (evts.active && evts.all_done) {
      cudaStreamWaitEvent(cmp_stream, evts.all_done, 0);
    }
    cudaStreamSynchronize(cmp_stream);
    ok_adaptive &= cache.finalize_async_restore(ahit.entry_id).is_ok();
    // Verify promoted sink page 0 K bytes match original ref_k[0] bit-exact!
    std::vector<int8_t> got_sink_k(kv_page_elems);
    cudaMemcpy(got_sink_k.data(),
               shared_k[0] + static_cast<size_t>(adapt_full[0]) * kv_page_elems,
               kv_page_elems, cudaMemcpyDeviceToHost);
    ok_adaptive &= (got_sink_k == ref_k[0]);
    std::vector<int32_t> rel = adapt_full;
    rel.push_back(adapt_tail);
    cache.release_pages(rel);
  }

  // 4b. Background Copy-Engine sparse hot-page promotion + cancel:
  //     Re-offload 2 active GPU pages to Host UVA, promote them asynchronously
  //     via `begin_promote_host_pages_async`, verify bit-exact K/V/k_comp on
  //     the promoted GPU slots + Host unpin, and test cancel path.
  std::vector<int32_t> prom_src_gp;
  bool ok_promote = cache.allocate_pages(2, prom_src_gp).is_ok();
  for (int p = 0; p < 2 && ok_promote; ++p) {
    const int32_t pp = prom_src_gp[static_cast<size_t>(p)];
    for (int l = 0; l < kNumAttn; ++l) {
      cudaMemcpy(shared_k[l] + static_cast<size_t>(pp) * kv_page_elems,
                 ref_k[p].data(), kv_page_elems, cudaMemcpyHostToDevice);
      cudaMemcpy(shared_v[l] + static_cast<size_t>(pp) * kv_page_elems,
                 ref_v[p].data(), kv_page_elems, cudaMemcpyHostToDevice);
      cudaMemcpy(shared_ks[l] + static_cast<size_t>(pp) * kHkv * 16,
                 ref_ks[p].data(), kHkv * 16 * sizeof(float),
                 cudaMemcpyHostToDevice);
      cudaMemcpy(shared_vs[l] + static_cast<size_t>(pp) * kHkv * 16,
                 ref_vs[p].data(), kHkv * 16 * sizeof(float),
                 cudaMemcpyHostToDevice);
      cudaMemcpy(shared_k_comp_i8[l] + static_cast<size_t>(pp) * 4 * 128,
                 ref_kc[p].data(), 4 * 128, cudaMemcpyHostToDevice);
      cudaMemcpy(shared_k_comp_sc[l] + static_cast<size_t>(pp) * 4,
                 ref_kcs[p].data(), 4 * sizeof(float), cudaMemcpyHostToDevice);
    }
  }
  cudaDeviceSynchronize();
  std::vector<int32_t> prom_neg;
  ok_promote &=
      cache.offload_active_pages(prom_src_gp, {cmp_stream}, prom_neg).is_ok();
  cudaStreamSynchronize(cmp_stream);
  // Clobber freed GPU slots to ensure promoted data comes strictly from Host.
  for (int32_t pp : prom_src_gp) {
    for (int l = 0; l < kNumAttn; ++l) {
      cudaMemset(shared_k[l] + static_cast<size_t>(pp) * kv_page_elems, 0x5A,
                 kv_page_elems);
      cudaMemset(shared_k_comp_i8[l] + static_cast<size_t>(pp) * 4 * 128, 0x5A,
                 4 * 128);
    }
  }
  cudaDeviceSynchronize();
  // First test cancel path on prom_neg[0]: must restore available GPU pages.
  const int32_t avail_before_prom = cache.available_gpu_pages();
  std::vector<int32_t> cancel_prom_gp;
  ok_promote &=
      cache.begin_promote_host_pages_async({prom_neg[0]}, cancel_prom_gp)
          .is_ok();
  cache.cancel_promote_host_pages(cancel_prom_gp);
  ok_promote &= (cache.available_gpu_pages() == avail_before_prom);

  // Now promote both pages + duplicate reference to test shared refcounting!
  std::vector<int32_t> prom_req = {prom_neg[0], prom_neg[1], prom_neg[0]};
  std::vector<int32_t> prom_dst_gp;
  const uint64_t prom_stat_before = cache.stats().sparse_promote_pages;
  ok_promote &=
      cache.begin_promote_host_pages_async(prom_req, prom_dst_gp).is_ok();
  ok_promote &= (prom_dst_gp.size() == 3 && prom_dst_gp[0] == prom_dst_gp[2] &&
                 prom_dst_gp[0] != prom_dst_gp[1]);
  ok_promote &= cache.wait_promote_done(nullptr).is_ok();
  ok_promote &= cache.is_promote_ready();
  // Complete unpins only the 2 distinct active Host pins (not the extra dup).
  cache.complete_promote_host_pages(prom_neg);
  ok_promote &= (cache.stats().sparse_promote_pages >= prom_stat_before + 2);
  for (int p = 0; p < 2 && ok_promote; ++p) {
    const int32_t gp = prom_dst_gp[static_cast<size_t>(p)];
    std::vector<int8_t> got_k(kv_page_elems), got_v(kv_page_elems),
        got_kc(4 * 128);
    std::vector<float> got_kcs(4);
    for (int l = 0; l < kNumAttn; ++l) {
      cudaMemcpy(got_k.data(),
                 shared_k[l] + static_cast<size_t>(gp) * kv_page_elems,
                 kv_page_elems, cudaMemcpyDeviceToHost);
      cudaMemcpy(got_v.data(),
                 shared_v[l] + static_cast<size_t>(gp) * kv_page_elems,
                 kv_page_elems, cudaMemcpyDeviceToHost);
      cudaMemcpy(got_kc.data(),
                 shared_k_comp_i8[l] + static_cast<size_t>(gp) * 4 * 128,
                 4 * 128, cudaMemcpyDeviceToHost);
      cudaMemcpy(got_kcs.data(),
                 shared_k_comp_sc[l] + static_cast<size_t>(gp) * 4,
                 4 * sizeof(float), cudaMemcpyDeviceToHost);
      if (got_k != ref_k[p] || got_v != ref_v[p] || got_kc != ref_kc[p] ||
          got_kcs != ref_kcs[p]) {
        ok_promote = false;
      }
    }
  }
  cache.release_pages(prom_dst_gp);

  // 5. Proactive non-blocking async offload + cancel + Host eviction cascade
  //    cleanup of orphaned (zombie) PrefixEntry snapshots!
  //    First flush GPU so the saved entry relies solely on Host pages.
  flush_gpu.clear();
  bool ok_async = cache.allocate_pages(kGpuPages, flush_gpu).is_ok();
  cache.release_pages(flush_gpu);

  std::vector<int32_t> ap;
  ok_async &= cache.allocate_pages(3, ap).is_ok();
  const int32_t avail_before_async = cache.available_gpu_pages();
  std::vector<int32_t> async_neg;
  uint64_t async_ep = 0;
  ok_async &= cache
                  .begin_offload_active_pages_async(
                      {ap[0], ap[1]}, {cmp_stream}, async_neg, async_ep)
                  .is_ok();
  // GPU pages must remain held until `complete_offload_active_pages`!
  ok_async &= (cache.available_gpu_pages() == avail_before_async &&
               async_neg.size() == 2);
  ok_async &= cache.wait_offload_epoch(async_ep, nullptr).is_ok();
  ok_async &= cache.is_offload_epoch_ready(async_ep);
  cache.complete_offload_active_pages({ap[0], ap[1]});
  ok_async &= (cache.available_gpu_pages() == avail_before_async + 2);

  // Test cancel path on ap[2]: releases Host page while keeping GPU page held.
  std::vector<int32_t> cancel_neg;
  uint64_t cancel_ep = 0;
  const int32_t active_host_before_cancel = cache.stats().active_host_kv_pages;
  ok_async &= cache
                  .begin_offload_active_pages_async({ap[2]}, {cmp_stream},
                                                    cancel_neg, cancel_ep)
                  .is_ok();
  cache.cancel_offload_active_pages(cancel_ep, cancel_neg);
  ok_async &=
      (cache.stats().active_host_kv_pages == active_host_before_cancel &&
       cache.available_gpu_pages() == avail_before_async + 2);
  cache.release_pages({ap[2]});
  cache.release_pages(async_neg);

  // Overflow kHostPages=16 with pinned anonymous offloads so at least one page
  // of the saved Host-only entry is evicted -> entry must be cascade-reclaimed
  // IMMEDIATELY (before any lookup)!
  bool ok_cascade = (cache.stats().active_entries == 1);
  std::vector<int32_t> held_host;
  for (int batch = 0; batch < 3; ++batch) {
    std::vector<int32_t> gp, hp;
    ok_cascade &= cache.allocate_pages(5, gp).is_ok();
    ok_cascade &= cache.offload_active_pages(gp, {cmp_stream}, hp).is_ok();
    held_host.insert(held_host.end(), hp.begin(), hp.end());
  }
  cudaStreamSynchronize(cmp_stream);
  const auto st_after_overflow = cache.stats();
  ok_cascade &= (st_after_overflow.zombie_entries_reclaimed >= 1 &&
                 st_after_overflow.active_entries == 0);
  cache.release_pages(held_host);

  cache.clear();
  const bool ok_clean = (cache.stats().active_host_kv_pages == 0 &&
                         cache.stats().free_gpu_kv_pages == kGpuPages);

  std::printf("[Test 10] Hybrid UVA Offload & Direct-UVA Hit "
              "(offload=%d mirror=%d slab=%d save=%d direct=%d adaptive=%d "
              "promote=%d async=%d cascade=%d clean=%d)\n",
              ok_offload, ok_mirror, ok_uva_slab, ok_save, ok_direct,
              ok_adaptive, ok_promote, ok_async, ok_cascade, ok_clean);
  cleanup();
  return ok_offload && ok_mirror && ok_uva_slab && ok_save && ok_direct &&
         ok_adaptive && ok_promote && ok_async && ok_cascade && ok_clean;
}

} // namespace

int main() {
  std::mt19937 rng(42);
  bool all_ok = true;
  all_ok &= test_gated_residual(rng);
  all_ok &= test_ple_layer(rng);
  all_ok &= test_mtp_ops(rng);
  all_ok &= test_real_config_and_ple();
  all_ok &= test_int4_g64_lm_head(rng);
  all_ok &= test_vision_encoder(rng);
  all_ok &= test_prefix_cache(rng);
  all_ok &= test_batched_int4_g64_and_uva_prep(rng);
  all_ok &= test_qwen4_parallel_planner();
  all_ok &= test_hybrid_uva_offload_and_direct_hit(rng);
  if (!all_ok) {
    std::printf("FAIL: test_qwen4_ops\n");
    return 1;
  }
  std::printf("ALL PASSED: test_qwen4_ops\n");
  return 0;
}
