#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <type_traits>
#include <vector>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/dispatch.h"

namespace {

using namespace edgeng::kernels;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "FAILED: %s\n", msg);
    std::exit(1);
  }
}

float silu_host(float x) { return x / (1.0f + std::exp(-x)); }
float softplus_host(float x) {
  return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

struct CpuGdnRef {
  std::vector<float> out_f32;
  std::vector<float> final_s;
  std::vector<float> final_conv;
};

CpuGdnRef run_cpu_gdn(const std::vector<__nv_bfloat16> &qkv_raw,
                      const std::vector<__nv_bfloat16> &a_raw,
                      const std::vector<__nv_bfloat16> &b_raw,
                      const std::vector<__nv_bfloat16> &z_raw,
                      const std::vector<__nv_bfloat16> &init_conv,
                      const std::vector<__nv_bfloat16> &conv_w,
                      const std::vector<float> &A_log,
                      const std::vector<__nv_bfloat16> &dt_bias,
                      const std::vector<__nv_bfloat16> &norm_w,
                      const std::vector<float> &init_s, int32_t T,
                      int32_t commit_steps, const GdnConfig &cfg) {
  const int32_t D = cfg.head_dim;
  const int32_t H_k = cfg.num_k_heads;
  const int32_t H_v = cfg.num_v_heads;
  const int32_t D_qkv = (2 * H_k + H_v) * D;

  std::vector<float> conv_st(D_qkv * 3);
  for (size_t i = 0; i < conv_st.size(); ++i)
    conv_st[i] = __bfloat162float(init_conv[i]);

  std::vector<float> q(T * H_k * D), k(T * H_k * D), v(T * H_v * D);
  std::vector<float> alpha(T * H_v), beta(T * H_v);

  std::vector<float> conv_after_commit(D_qkv * 3);
  for (int32_t t = 0; t < T; ++t) {
    std::vector<float> act(D_qkv);
    for (int32_t c = 0; c < D_qkv; ++c) {
      float h0 = conv_st[c * 3 + 0];
      float h1 = conv_st[c * 3 + 1];
      float h2 = conv_st[c * 3 + 2];
      float h3 = __bfloat162float(qkv_raw[t * D_qkv + c]);
      float y = h0 * __bfloat162float(conv_w[c * 4 + 0]) +
                h1 * __bfloat162float(conv_w[c * 4 + 1]) +
                h2 * __bfloat162float(conv_w[c * 4 + 2]) +
                h3 * __bfloat162float(conv_w[c * 4 + 3]);
      act[c] = silu_host(y);
      conv_st[c * 3 + 0] = h1;
      conv_st[c * 3 + 1] = h2;
      conv_st[c * 3 + 2] = h3;
    }
    if (t + 1 == commit_steps) {
      conv_after_commit = conv_st;
    }

    for (int32_t h = 0; h < H_k; ++h) {
      float sq_q = 0.0f, sq_k = 0.0f;
      for (int32_t d = 0; d < D; ++d) {
        sq_q += act[h * D + d] * act[h * D + d];
        sq_k += act[(H_k + h) * D + d] * act[(H_k + h) * D + d];
      }
      float iq = cfg.q_scale / std::sqrt(sq_q + cfg.l2_norm_eps);
      float ik = 1.0f / std::sqrt(sq_k + cfg.l2_norm_eps);
      for (int32_t d = 0; d < D; ++d) {
        q[(t * H_k + h) * D + d] = act[h * D + d] * iq;
        k[(t * H_k + h) * D + d] = act[(H_k + h) * D + d] * ik;
      }
    }
    for (int32_t h = 0; h < H_v; ++h) {
      for (int32_t d = 0; d < D; ++d) {
        v[(t * H_v + h) * D + d] = act[(2 * H_k + h) * D + d];
      }
      float av = __bfloat162float(a_raw[t * H_v + h]);
      float bv = __bfloat162float(b_raw[t * H_v + h]);
      float g = -std::exp(A_log[h]) *
                softplus_host(av + __bfloat162float(dt_bias[h]));
      alpha[t * H_v + h] = std::exp(g);
      beta[t * H_v + h] = 1.0f / (1.0f + std::exp(-bv));
    }
  }

  std::vector<float> S = init_s;
  std::vector<float> S_after_commit = init_s;
  std::vector<float> out(T * H_v * D, 0.0f);

  for (int32_t t = 0; t < T; ++t) {
    for (int32_t hv = 0; hv < H_v; ++hv) {
      const int32_t hk = hv / (H_v / H_k);
      const float al = alpha[t * H_v + hv];
      const float be = beta[t * H_v + hv];
      std::vector<float> o_head(D, 0.0f);
      for (int32_t vr = 0; vr < D; ++vr) {
        float dot_k = 0.0f;
        for (int32_t kd = 0; kd < D; ++kd) {
          dot_k += S[(hv * D + vr) * D + kd] * k[(t * H_k + hk) * D + kd];
        }
        float delta = be * (v[(t * H_v + hv) * D + vr] - al * dot_k);
        float dot_q = 0.0f;
        for (int32_t kd = 0; kd < D; ++kd) {
          float nv = al * S[(hv * D + vr) * D + kd] +
                     delta * k[(t * H_k + hk) * D + kd];
          S[(hv * D + vr) * D + kd] = nv;
          dot_q += nv * q[(t * H_k + hk) * D + kd];
        }
        o_head[vr] = dot_q;
      }
      float sum_sq = 0.0f;
      for (int32_t d = 0; d < D; ++d)
        sum_sq += o_head[d] * o_head[d];
      float inv_rms = 1.0f / std::sqrt(sum_sq / D + cfg.rms_norm_eps);
      for (int32_t d = 0; d < D; ++d) {
        float w = __bfloat162float(norm_w[d]);
        float zv = __bfloat162float(z_raw[(t * H_v + hv) * D + d]);
        out[(t * H_v + hv) * D + d] = (o_head[d] * inv_rms * w) * silu_host(zv);
      }
    }
    if (t + 1 == commit_steps) {
      S_after_commit = S;
    }
  }

  return CpuGdnRef{std::move(out), std::move(S_after_commit),
                   std::move(conv_after_commit)};
}

template <typename BackendT>
void test_gdn_scenario(const BackendT &ops, const char *name, int32_t T,
                       int32_t accept_steps, bool read_only_verify_then_commit,
                       int32_t num_k_heads = 8, int32_t num_v_heads = 16) {
  GdnConfig cfg{};
  cfg.num_k_heads = num_k_heads;
  cfg.num_v_heads = num_v_heads;
  const int32_t D = cfg.head_dim;
  const int32_t H_k = cfg.num_k_heads;
  const int32_t H_v = cfg.num_v_heads;
  const int32_t D_qkv = (2 * H_k + H_v) * D;

  std::mt19937 rng(42 + T * 17 + accept_steps);
  std::normal_distribution<float> dist(0.0f, 0.35f);

  std::vector<__nv_bfloat16> h_qkv(T * D_qkv), h_a(T * H_v), h_b(T * H_v),
      h_z(T * H_v * D), h_conv_st(D_qkv * 3), h_conv_w(D_qkv * 4),
      h_dt_bias(H_v), h_norm_w(D);
  std::vector<float> h_A_log(H_v), h_S(H_v * D * D);

  for (auto &v : h_qkv)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_a)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_b)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_z)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_conv_st)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_conv_w)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_dt_bias)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_norm_w)
    v = __float2bfloat16(1.0f + dist(rng) * 0.2f);
  for (auto &v : h_A_log)
    v = -2.0f + dist(rng);
  for (auto &v : h_S)
    v = dist(rng) * 0.2f;

  auto ref = run_cpu_gdn(h_qkv, h_a, h_b, h_z, h_conv_st, h_conv_w, h_A_log,
                         h_dt_bias, h_norm_w, h_S, T, accept_steps, cfg);

  // Allocate GPU buffers.
  __nv_bfloat16 *d_qkv, *d_a, *d_b, *d_z, *d_conv_st, *d_conv_w, *d_dt_bias,
      *d_norm_w, *d_out_bf16;
  float *d_A_log, *d_S;
  void *d_out_q = nullptr, *d_out_scales = nullptr;
  int32_t *d_accept;
  GdnWorkspace ws{};

  EDGENG_CUDA_ABORT(cudaMalloc(&d_qkv, h_qkv.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_a, h_a.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_b, h_b.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_z, h_z.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_conv_st, h_conv_st.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_conv_w, h_conv_w.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_dt_bias, h_dt_bias.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_norm_w, h_norm_w.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_A_log, h_A_log.size() * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_S, h_S.size() * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_out_bf16, T * H_v * D * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_out_q, ops.act_data_bytes(T, H_v * D)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_out_scales, ops.act_scale_bytes(T, H_v * D)));
  auto out_q = ops.bind_act(d_out_q, d_out_scales);
  EDGENG_CUDA_ABORT(cudaMalloc(&d_accept, 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.q_f32, T * H_k * D * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.k_f32, T * H_k * D * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.v_f32, T * H_v * D * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.alpha_f32, T * H_v * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.beta_f32, T * H_v * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.o_f32, T * H_v * D * 4));
  const int32_t num_chunks = (T + 31) / 32;
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.chunk_w_bf16, T * H_v * D * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.chunk_u_bf16, T * H_v * D * 2));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.chunk_l_bf16, num_chunks * H_v * 32 * 32 * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.chunk_g_f32, T * H_v * 4));

  EDGENG_CUDA_ABORT(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_b, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_z, h_z.data(), h_z.size() * 2, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_conv_st, h_conv_st.data(),
                               h_conv_st.size() * 2, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_conv_w, h_conv_w.data(), h_conv_w.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_dt_bias, h_dt_bias.data(),
                               h_dt_bias.size() * 2, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_norm_w, h_norm_w.data(), h_norm_w.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_A_log, h_A_log.data(), h_A_log.size() * 4,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_S, h_S.data(), h_S.size() * 4, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_accept, &accept_steps, 4, cudaMemcpyHostToDevice));

  if (read_only_verify_then_commit) {
    check(ops.gdn_conv_l2norm_gates(d_qkv, d_a, d_b, d_conv_st, d_conv_w,
                                    nullptr, d_A_log, d_dt_bias, ws, T, nullptr,
                                    false, cfg, nullptr)
              .is_ok(),
          "conv verify");
    check(ops.gdn_recurrence(ws, d_S, T, nullptr, false, true, cfg, nullptr)
              .is_ok(),
          "rec verify");
    check(ops.gdn_rmsnorm_gated_quant(ws.o_f32, d_z, d_norm_w, &out_q,
                                      d_out_bf16, T, cfg, nullptr)
              .is_ok(),
          "norm quant");
    EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

    std::vector<float> s_check(h_S.size());
    EDGENG_CUDA_ABORT(cudaMemcpy(s_check.data(), d_S, h_S.size() * 4,
                                 cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < h_S.size(); ++i) {
      check(s_check[i] == h_S[i], "Read-only verify modified state_s!");
    }

    check(ops.gdn_commit_conv_state(d_qkv, d_conv_st, d_accept, cfg, nullptr)
              .is_ok(),
          "commit conv");
    check(ops.gdn_recurrence(ws, d_S, T, d_accept, true, false, cfg, nullptr)
              .is_ok(),
          "commit S");
  } else {
    check(ops.gdn_conv_l2norm_gates(d_qkv, d_a, d_b, d_conv_st, d_conv_w,
                                    nullptr, d_A_log, d_dt_bias, ws, T, nullptr,
                                    true, cfg, nullptr)
              .is_ok(),
          "conv full");
    check(ops.gdn_recurrence(ws, d_S, T, nullptr, true, true, cfg, nullptr)
              .is_ok(),
          "rec full");
    check(ops.gdn_rmsnorm_gated_quant(ws.o_f32, d_z, d_norm_w, &out_q,
                                      d_out_bf16, T, cfg, nullptr)
              .is_ok(),
          "norm quant");
  }
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> got_bf16(T * H_v * D);
  std::vector<int8_t> got_i8(T * H_v * D);
  std::vector<float> got_sc(T), got_S(h_S.size());
  std::vector<__nv_bfloat16> got_conv(h_conv_st.size());
  EDGENG_CUDA_ABORT(cudaMemcpy(got_bf16.data(), d_out_bf16, got_bf16.size() * 2,
                               cudaMemcpyDeviceToHost));
#ifdef EDGENG_KERNELS_HAS_SM86
  if constexpr (std::is_same_v<BackendT, Sm86KernelBackend>) {
    EDGENG_CUDA_ABORT(cudaMemcpy(got_i8.data(), d_out_q, got_i8.size(),
                                 cudaMemcpyDeviceToHost));
    EDGENG_CUDA_ABORT(
        cudaMemcpy(got_sc.data(), d_out_scales, T * 4, cudaMemcpyDeviceToHost));
  }
#endif
  EDGENG_CUDA_ABORT(
      cudaMemcpy(got_S.data(), d_S, got_S.size() * 4, cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(got_conv.data(), d_conv_st, got_conv.size() * 2,
                               cudaMemcpyDeviceToHost));

  double dot_bf = 0.0, dot_i8 = 0.0, nr = 0.0, ng_bf = 0.0, ng_i8 = 0.0;
  for (int32_t t = 0; t < T; ++t) {
    for (int32_t i = 0; i < H_v * D; ++i) {
      const float r = ref.out_f32[t * H_v * D + i];
      const float g_bf = __bfloat162float(got_bf16[t * H_v * D + i]);
      const float g_i8 =
          static_cast<float>(got_i8[t * H_v * D + i]) * got_sc[t];
      dot_bf += static_cast<double>(r) * g_bf;
      dot_i8 += static_cast<double>(r) * g_i8;
      nr += static_cast<double>(r) * r;
      ng_bf += static_cast<double>(g_bf) * g_bf;
      ng_i8 += static_cast<double>(g_i8) * g_i8;
    }
  }
  const double cos_bf = dot_bf / (std::sqrt(nr) * std::sqrt(ng_bf) + 1e-12);
  const double cos_i8 = dot_i8 / (std::sqrt(nr) * std::sqrt(ng_i8) + 1e-12);

  float max_s_err = 0.0f;
  for (size_t i = 0; i < got_S.size(); ++i) {
    max_s_err = std::max(max_s_err, std::fabs(got_S[i] - ref.final_s[i]));
  }
  float max_c_err = 0.0f;
  for (size_t i = 0; i < got_conv.size(); ++i) {
    max_c_err = std::max(max_c_err, std::fabs(__bfloat162float(got_conv[i]) -
                                              ref.final_conv[i]));
  }

  std::printf(
      "[PASS] %-28s | cos_bf16=%.6f | cos_i8=%.6f | S_err=%.2e | C_err=%.2e\n",
      name, cos_bf, cos_i8, max_s_err, max_c_err);
  check(cos_bf >= 0.9995, "GDN BF16 output mismatch");
  check(cos_i8 >= 0.9990, "GDN INT8 output mismatch");
  check(max_s_err < 2e-2f, "GDN committed state S mismatch");
  check(max_c_err < 1e-4f, "GDN committed conv_state mismatch");

  cudaFree(ws.chunk_w_bf16);
  cudaFree(ws.chunk_u_bf16);
  cudaFree(ws.chunk_l_bf16);
  cudaFree(ws.chunk_g_f32);

  cudaFree(d_qkv);
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_z);
  cudaFree(d_conv_st);
  cudaFree(d_conv_w);
  cudaFree(d_dt_bias);
  cudaFree(d_norm_w);
  cudaFree(d_A_log);
  cudaFree(d_S);
  cudaFree(d_out_bf16);
  cudaFree(d_out_q);
  cudaFree(d_out_scales);
  cudaFree(d_accept);
  cudaFree(ws.q_f32);
  cudaFree(ws.k_f32);
  cudaFree(ws.v_f32);
  cudaFree(ws.alpha_f32);
  cudaFree(ws.beta_f32);
  cudaFree(ws.o_f32);
}

template <typename BackendT> void test_gdn_batch_slots(const BackendT &ops) {
  constexpr int32_t B = 4;
  constexpr int32_t W = 2;
  GdnConfig cfg;
  const int32_t H_k = cfg.num_k_heads;
  const int32_t H_v = cfg.num_v_heads;
  const int32_t D = cfg.head_dim;
  const int32_t D_qkv = (2 * H_k + H_v) * D;
  const int32_t qkvzab_dim = D_qkv + H_v * D + 2 * H_v;
  cfg.qkv_row_stride = qkvzab_dim;
  cfg.ab_row_stride = qkvzab_dim;

  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
  std::vector<__nv_bfloat16> h_proj(B * W * qkvzab_dim), h_cw(D_qkv * 4),
      h_dt(H_v);
  std::vector<float> h_A(H_v);
  for (auto &v : h_proj)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_cw)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_dt)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_A)
    v = dist(rng) - 1.0f;

  __nv_bfloat16 *d_proj, *d_cw, *d_dt;
  float *d_A;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_proj, h_proj.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_cw, h_cw.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_dt, h_dt.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_A, h_A.size() * 4));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * 2, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * 2, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_A, h_A.data(), h_A.size() * 4, cudaMemcpyHostToDevice));

  const int32_t h_acc[B] = {1, 2, 1, 2};
  int32_t *d_acc;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_acc, B * sizeof(int32_t)));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_acc, h_acc, B * sizeof(int32_t), cudaMemcpyHostToDevice));

  GdnBatchSlots batch_slots;
  batch_slots.batch_size = B;
  float *d_S_ref[B];
  __nv_bfloat16 *d_cs_ref[B];
  float *d_o_ref;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_o_ref, B * W * H_v * D * 4));

  for (int b = 0; b < B; ++b) {
    std::vector<float> h_S(H_v * D * D);
    std::vector<__nv_bfloat16> h_cs(D_qkv * 3);
    for (auto &v : h_S)
      v = dist(rng) * 0.25f;
    for (auto &v : h_cs)
      v = __float2bfloat16(dist(rng));

    EDGENG_CUDA_ABORT(cudaMalloc(&batch_slots.state_s[b], h_S.size() * 4));
    EDGENG_CUDA_ABORT(cudaMalloc(&d_S_ref[b], h_S.size() * 4));
    EDGENG_CUDA_ABORT(cudaMemcpy(batch_slots.state_s[b], h_S.data(),
                                 h_S.size() * 4, cudaMemcpyHostToDevice));
    EDGENG_CUDA_ABORT(cudaMemcpy(d_S_ref[b], h_S.data(), h_S.size() * 4,
                                 cudaMemcpyHostToDevice));

    EDGENG_CUDA_ABORT(cudaMalloc(&batch_slots.conv_state[b], h_cs.size() * 2));
    EDGENG_CUDA_ABORT(cudaMalloc(&d_cs_ref[b], h_cs.size() * 2));
    EDGENG_CUDA_ABORT(cudaMemcpy(batch_slots.conv_state[b], h_cs.data(),
                                 h_cs.size() * 2, cudaMemcpyHostToDevice));
    EDGENG_CUDA_ABORT(cudaMemcpy(d_cs_ref[b], h_cs.data(), h_cs.size() * 2,
                                 cudaMemcpyHostToDevice));

    EDGENG_CUDA_ABORT(cudaMalloc(&batch_slots.qkv_raw_save[b], W * D_qkv * 2));
    EDGENG_CUDA_ABORT(cudaMalloc(&batch_slots.q_f32[b], W * H_k * D * 4));
    EDGENG_CUDA_ABORT(cudaMalloc(&batch_slots.k_f32[b], W * H_k * D * 4));
    EDGENG_CUDA_ABORT(cudaMalloc(&batch_slots.v_f32[b], W * H_v * D * 4));
    EDGENG_CUDA_ABORT(cudaMalloc(&batch_slots.alpha_f32[b], W * H_v * 4));
    EDGENG_CUDA_ABORT(cudaMalloc(&batch_slots.beta_f32[b], W * H_v * 4));
    EDGENG_CUDA_ABORT(cudaMalloc(&batch_slots.o_f32[b], W * H_v * D * 4));
  }

  const int32_t a_off = D_qkv + H_v * D;
  const int32_t b_off = a_off + H_v;
  // 1. Batched Verify -> Batched Fast Commit
  check(ops.gdn_conv_l2norm_gates_batch(d_proj, d_proj + a_off, d_proj + b_off,
                                        batch_slots, d_cw, nullptr, d_A, d_dt,
                                        W, nullptr, false, cfg, nullptr)
            .is_ok(),
        "batch conv verify");
  check(ops.gdn_recurrence_batch(batch_slots, W, nullptr, false, true, cfg,
                                 nullptr)
            .is_ok(),
        "batch rec verify");
  GdnConfig commit_cfg = cfg;
  commit_cfg.qkv_row_stride = D_qkv;
  check(ops.gdn_commit_conv_state_batch(batch_slots, d_acc, commit_cfg, nullptr)
            .is_ok(),
        "batch commit conv");
  check(ops.gdn_recurrence_batch(batch_slots, W, d_acc, true, false, commit_cfg,
                                 nullptr)
            .is_ok(),
        "batch commit rec");

  // 2. Single-slot reference per slot
  GdnWorkspace rws{};
  EDGENG_CUDA_ABORT(cudaMalloc(&rws.q_f32, W * H_k * D * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&rws.k_f32, W * H_k * D * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&rws.v_f32, W * H_v * D * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&rws.alpha_f32, W * H_v * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&rws.beta_f32, W * H_v * 4));

  for (int b = 0; b < B; ++b) {
    rws.o_f32 = d_o_ref + b * W * H_v * D;
    const __nv_bfloat16 *pb = d_proj + b * W * qkvzab_dim;
    check(ops.gdn_conv_l2norm_gates(pb, pb + a_off, pb + b_off, d_cs_ref[b],
                                    d_cw, nullptr, d_A, d_dt, rws, W, nullptr,
                                    false, cfg, nullptr)
              .is_ok(),
          "ref conv");
    check(ops.gdn_recurrence(rws, d_S_ref[b], W, nullptr, false, true, cfg,
                             nullptr)
              .is_ok(),
          "ref rec verify");
    check(ops.gdn_commit_conv_state(pb, d_cs_ref[b], d_acc + b, cfg, nullptr)
              .is_ok(),
          "ref commit conv");
    check(ops.gdn_recurrence(rws, d_S_ref[b], W, d_acc + b, true, false, cfg,
                             nullptr)
              .is_ok(),
          "ref commit rec");
  }
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  float max_o_diff = 0.0f, max_s_diff = 0.0f;
  int conv_mismatches = 0;
  std::vector<float> got_o(W * H_v * D), ref_o(W * H_v * D), got_s(H_v * D * D),
      ref_s(H_v * D * D);
  std::vector<uint16_t> got_c(D_qkv * 3), ref_c(D_qkv * 3);
  for (int b = 0; b < B; ++b) {
    EDGENG_CUDA_ABORT(cudaMemcpy(got_o.data(), batch_slots.o_f32[b],
                                 got_o.size() * 4, cudaMemcpyDeviceToHost));
    EDGENG_CUDA_ABORT(cudaMemcpy(ref_o.data(), d_o_ref + b * W * H_v * D,
                                 ref_o.size() * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < got_o.size(); ++i)
      max_o_diff = std::max(max_o_diff, std::fabs(got_o[i] - ref_o[i]));

    EDGENG_CUDA_ABORT(cudaMemcpy(got_s.data(), batch_slots.state_s[b],
                                 got_s.size() * 4, cudaMemcpyDeviceToHost));
    EDGENG_CUDA_ABORT(cudaMemcpy(ref_s.data(), d_S_ref[b], ref_s.size() * 4,
                                 cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < got_s.size(); ++i)
      max_s_diff = std::max(max_s_diff, std::fabs(got_s[i] - ref_s[i]));

    EDGENG_CUDA_ABORT(cudaMemcpy(got_c.data(), batch_slots.conv_state[b],
                                 got_c.size() * 2, cudaMemcpyDeviceToHost));
    EDGENG_CUDA_ABORT(cudaMemcpy(ref_c.data(), d_cs_ref[b], ref_c.size() * 2,
                                 cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < got_c.size(); ++i)
      if (got_c[i] != ref_c[i])
        ++conv_mismatches;
  }
  std::printf("[GDN Batch B=4 W=2 Verify->Commit] max_o_diff=%.3e "
              "max_s_diff=%.3e conv_mismatches=%d\n",
              max_o_diff, max_s_diff, conv_mismatches);
  check(max_o_diff == 0.0f && max_s_diff == 0.0f && conv_mismatches == 0,
        "Batched GDN must match single-slot reference bit-exact");

  for (int b = 0; b < B; ++b) {
    cudaFree(batch_slots.state_s[b]);
    cudaFree(d_S_ref[b]);
    cudaFree(batch_slots.conv_state[b]);
    cudaFree(d_cs_ref[b]);
    cudaFree(batch_slots.qkv_raw_save[b]);
    cudaFree(batch_slots.q_f32[b]);
    cudaFree(batch_slots.k_f32[b]);
    cudaFree(batch_slots.v_f32[b]);
    cudaFree(batch_slots.alpha_f32[b]);
    cudaFree(batch_slots.beta_f32[b]);
    cudaFree(batch_slots.o_f32[b]);
  }
  cudaFree(d_o_ref);
  cudaFree(rws.q_f32);
  cudaFree(rws.k_f32);
  cudaFree(rws.v_f32);
  cudaFree(rws.alpha_f32);
  cudaFree(rws.beta_f32);
  cudaFree(d_proj);
  cudaFree(d_cw);
  cudaFree(d_dt);
  cudaFree(d_A);
  cudaFree(d_acc);
}

template <typename BackendT>
void test_gdn_commit_layers_batch(const BackendT &ops, int32_t B) {
  constexpr int32_t L = 4;
  constexpr int32_t W = 4;
  GdnConfig cfg{};
  cfg.num_k_heads = 8;
  cfg.num_v_heads = 24;
  cfg.head_dim = 128;
  const int32_t H_k = cfg.num_k_heads;
  const int32_t H_v = cfg.num_v_heads;
  const int32_t D = cfg.head_dim;
  const int32_t D_qkv = (2 * H_k + H_v) * D;
  cfg.qkv_row_stride = D_qkv;

  std::mt19937 rng(991 + B * 31);
  std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

  std::vector<int32_t> h_acc(B);
  for (int b = 0; b < B; ++b)
    h_acc[b] = (b % W) + 1;
  int32_t *d_acc = nullptr;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_acc, B * sizeof(int32_t)));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_acc, h_acc.data(), B * sizeof(int32_t),
                               cudaMemcpyHostToDevice));

  std::vector<GdnBatchSlots> ref_slots(L);
  std::vector<std::vector<GdnLayerCommitPointers>> h_ptrs(
      B, std::vector<GdnLayerCommitPointers>(L));
  std::vector<GdnLayerCommitPointers *> d_ptrs(B, nullptr);

  // Per-slot, per-layer buffers (ref and fused share read-only saved inputs,
  // separate mutable conv_state and state_s).
  std::vector<std::vector<__nv_bfloat16 *>> d_conv_fused(
      B, std::vector<__nv_bfloat16 *>(L, nullptr));
  std::vector<std::vector<float *>> d_s_fused(B,
                                              std::vector<float *>(L, nullptr));

  for (int l = 0; l < L; ++l) {
    ref_slots[l].batch_size = B;
    for (int b = 0; b < B; ++b) {
      std::vector<__nv_bfloat16> h_cs(D_qkv * 3), h_qkv(W * D_qkv);
      std::vector<float> h_s(H_v * D * D), h_k(W * H_k * D), h_v(W * H_v * D),
          h_al(W * H_v), h_be(W * H_v);
      for (auto &x : h_cs)
        x = __float2bfloat16(dist(rng));
      for (auto &x : h_qkv)
        x = __float2bfloat16(dist(rng));
      for (auto &x : h_s)
        x = dist(rng) * 0.2f;
      for (auto &x : h_k)
        x = dist(rng);
      for (auto &x : h_v)
        x = dist(rng);
      for (auto &x : h_al)
        x = 0.7f + 0.2f * dist(rng);
      for (auto &x : h_be)
        x = 0.4f + 0.3f * dist(rng);

      EDGENG_CUDA_ABORT(
          cudaMalloc(&ref_slots[l].conv_state[b], h_cs.size() * 2));
      EDGENG_CUDA_ABORT(cudaMalloc(&d_conv_fused[b][l], h_cs.size() * 2));
      EDGENG_CUDA_ABORT(cudaMemcpy(ref_slots[l].conv_state[b], h_cs.data(),
                                   h_cs.size() * 2, cudaMemcpyHostToDevice));
      EDGENG_CUDA_ABORT(cudaMemcpy(d_conv_fused[b][l], h_cs.data(),
                                   h_cs.size() * 2, cudaMemcpyHostToDevice));

      EDGENG_CUDA_ABORT(cudaMalloc(&ref_slots[l].state_s[b], h_s.size() * 4));
      EDGENG_CUDA_ABORT(cudaMalloc(&d_s_fused[b][l], h_s.size() * 4));
      EDGENG_CUDA_ABORT(cudaMemcpy(ref_slots[l].state_s[b], h_s.data(),
                                   h_s.size() * 4, cudaMemcpyHostToDevice));
      EDGENG_CUDA_ABORT(cudaMemcpy(d_s_fused[b][l], h_s.data(), h_s.size() * 4,
                                   cudaMemcpyHostToDevice));

      EDGENG_CUDA_ABORT(
          cudaMalloc(&ref_slots[l].qkv_raw_save[b], h_qkv.size() * 2));
      EDGENG_CUDA_ABORT(cudaMemcpy(ref_slots[l].qkv_raw_save[b], h_qkv.data(),
                                   h_qkv.size() * 2, cudaMemcpyHostToDevice));

      EDGENG_CUDA_ABORT(cudaMalloc(&ref_slots[l].k_f32[b], h_k.size() * 4));
      EDGENG_CUDA_ABORT(cudaMemcpy(ref_slots[l].k_f32[b], h_k.data(),
                                   h_k.size() * 4, cudaMemcpyHostToDevice));

      EDGENG_CUDA_ABORT(cudaMalloc(&ref_slots[l].v_f32[b], h_v.size() * 4));
      EDGENG_CUDA_ABORT(cudaMemcpy(ref_slots[l].v_f32[b], h_v.data(),
                                   h_v.size() * 4, cudaMemcpyHostToDevice));

      EDGENG_CUDA_ABORT(
          cudaMalloc(&ref_slots[l].alpha_f32[b], h_al.size() * 4));
      EDGENG_CUDA_ABORT(cudaMemcpy(ref_slots[l].alpha_f32[b], h_al.data(),
                                   h_al.size() * 4, cudaMemcpyHostToDevice));

      EDGENG_CUDA_ABORT(cudaMalloc(&ref_slots[l].beta_f32[b], h_be.size() * 4));
      EDGENG_CUDA_ABORT(cudaMemcpy(ref_slots[l].beta_f32[b], h_be.data(),
                                   h_be.size() * 4, cudaMemcpyHostToDevice));

      h_ptrs[b][l].conv_state = d_conv_fused[b][l];
      h_ptrs[b][l].qkv_raw_save = ref_slots[l].qkv_raw_save[b];
      h_ptrs[b][l].state_s = d_s_fused[b][l];
      h_ptrs[b][l].k_f32 = ref_slots[l].k_f32[b];
      h_ptrs[b][l].v_f32 = ref_slots[l].v_f32[b];
      h_ptrs[b][l].alpha_f32 = ref_slots[l].alpha_f32[b];
      h_ptrs[b][l].beta_f32 = ref_slots[l].beta_f32[b];
    }
  }

  GdnMultiLayerCommitDesc desc{};
  desc.batch_size = B;
  desc.num_layers = L;
  for (int b = 0; b < B; ++b) {
    EDGENG_CUDA_ABORT(
        cudaMalloc(&d_ptrs[b], L * sizeof(GdnLayerCommitPointers)));
    EDGENG_CUDA_ABORT(cudaMemcpy(d_ptrs[b], h_ptrs[b].data(),
                                 L * sizeof(GdnLayerCommitPointers),
                                 cudaMemcpyHostToDevice));
    desc.slot_layers[b] = d_ptrs[b];
  }

  // Reference: per-layer commit.
  for (int l = 0; l < L; ++l) {
    check(ops.gdn_commit_conv_state_batch(ref_slots[l], d_acc, cfg, nullptr)
              .is_ok(),
          "ref multi-layer conv commit");
    check(ops.gdn_recurrence_batch(ref_slots[l], W, d_acc, true, false, cfg,
                                   nullptr)
              .is_ok(),
          "ref multi-layer rec commit");
  }
  // Fused: 2-launch multi-layer commit.
  check(ops.gdn_commit_layers_batch(desc, W, d_acc, cfg, nullptr).is_ok(),
        "fused multi-layer commit");
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  float max_s_diff = 0.0f;
  int conv_mismatches = 0;
  std::vector<float> got_s(H_v * D * D), ref_s(H_v * D * D);
  std::vector<uint16_t> got_c(D_qkv * 3), ref_c(D_qkv * 3);
  for (int l = 0; l < L; ++l) {
    for (int b = 0; b < B; ++b) {
      EDGENG_CUDA_ABORT(cudaMemcpy(got_s.data(), d_s_fused[b][l],
                                   got_s.size() * 4, cudaMemcpyDeviceToHost));
      EDGENG_CUDA_ABORT(cudaMemcpy(ref_s.data(), ref_slots[l].state_s[b],
                                   ref_s.size() * 4, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < got_s.size(); ++i)
        max_s_diff = std::max(max_s_diff, std::fabs(got_s[i] - ref_s[i]));

      EDGENG_CUDA_ABORT(cudaMemcpy(got_c.data(), d_conv_fused[b][l],
                                   got_c.size() * 2, cudaMemcpyDeviceToHost));
      EDGENG_CUDA_ABORT(cudaMemcpy(ref_c.data(), ref_slots[l].conv_state[b],
                                   ref_c.size() * 2, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < got_c.size(); ++i)
        if (got_c[i] != ref_c[i])
          ++conv_mismatches;
    }
  }
  std::printf("[GDN Multi-Layer Commit L=%d B=%d W=%d] max_s_diff=%.3e "
              "conv_mismatches=%d\n",
              L, B, W, max_s_diff, conv_mismatches);
  check(max_s_diff == 0.0f && conv_mismatches == 0,
        "Fused multi-layer GDN commit must match per-layer commit bit-exact");

  for (int b = 0; b < B; ++b)
    cudaFree(d_ptrs[b]);
  for (int l = 0; l < L; ++l) {
    for (int b = 0; b < B; ++b) {
      cudaFree(ref_slots[l].conv_state[b]);
      cudaFree(d_conv_fused[b][l]);
      cudaFree(ref_slots[l].state_s[b]);
      cudaFree(d_s_fused[b][l]);
      cudaFree(ref_slots[l].qkv_raw_save[b]);
      cudaFree(ref_slots[l].k_f32[b]);
      cudaFree(ref_slots[l].v_f32[b]);
      cudaFree(ref_slots[l].alpha_f32[b]);
      cudaFree(ref_slots[l].beta_f32[b]);
    }
  }
  cudaFree(d_acc);
}

template <typename BackendT> edgeng::Status run_all(const BackendT &ops) {
  test_gdn_scenario(ops, "Decode T=1 (UpdateAll)", 1, 1, false);
  test_gdn_scenario(ops, "MTP K=5 Verify->Commit(4)", 6, 4, true);
  test_gdn_scenario(ops, "MTP K=7 Verify->Commit(2)", 8, 2, true);
  test_gdn_scenario(ops, "Short chunk T=7 (UpdateAll)", 7, 7, false);
  test_gdn_scenario(ops, "Prefill T=128 (Chunk32 TC)", 128, 128, false);
  test_gdn_scenario(ops, "Prefill T=107 (PartialChk)", 107, 107, false);
  // Qwen3.5 TP2 geometry: H_k=8, H_v=24 (ratio 3:1), SiLU gate
  test_gdn_scenario(ops, "Qwen3.5 8K/24V Decode T=1", 1, 1, false, 8, 24);
  test_gdn_scenario(ops, "Qwen3.5 8K/24V MTP K=3 Verify->Commit(3)", 4, 3, true,
                    8, 24);
  test_gdn_scenario(ops, "Qwen3.5 8K/24V Prefill T=128 (Chunk32 TC)", 128, 128,
                    false, 8, 24);
  test_gdn_batch_slots(ops);
  test_gdn_commit_layers_batch(ops, 1);
  test_gdn_commit_layers_batch(ops, 4);
  std::printf("test_gdn ALL PASSED\n");
  return edgeng::Status::ok();
}

} // namespace

int main() {
  auto st = dispatch_current_device_arch(
      [](const auto &ops) { return run_all(ops); });
  check(st.is_ok(), st.message.c_str());
  return 0;
}
