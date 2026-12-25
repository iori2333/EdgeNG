#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/models/qwen4_moe/arch_dispatch.h"
#include "edgeng/models/qwen4_moe/qwen4_ops.h"

namespace {

using namespace edgeng::models::qwen4_moe;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "FAILED: %s\n", msg);
    std::exit(1);
  }
}

void test_mhc_bf16_standalone() {
  constexpr int32_t kT = 6;
  constexpr int32_t kH = 2048;
  constexpr int32_t kH4 = kH * 4;
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 0.3f);

  std::vector<__nv_bfloat16> h_xhc(kT * kH4), h_mix(kT * kH4), h_norm(kT * kH4),
      h_injw(4 * kH4), h_sub(kT * kH), h_peer(kT * kH), h_sh(kT * kH);
  std::vector<float> h_sg(kT);
  for (auto &v : h_xhc)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_mix)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_norm)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_injw)
    v = __float2bfloat16(dist(rng) * 0.05f);
  for (auto &v : h_sub)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_peer)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_sh)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_sg)
    v = dist(rng);

  std::vector<float> ref_xhc(kT * kH4);
  std::vector<float> ref_sub_in(kT * kH);
  std::vector<float> ref_alpha(kT * 4, 0.0f);
  for (int t = 0; t < kT; ++t) {
    for (int i = 0; i < kH4; ++i) {
      ref_xhc[t * kH4 + i] = __bfloat162float(h_xhc[t * kH4 + i]) +
                             __bfloat162float(h_mix[t * kH4 + i]);
    }
    for (int d = 0; d < kH; ++d)
      ref_sub_in[t * kH + d] = ref_xhc[t * kH4 + d];
    for (int s = 0; s < 4; ++s) {
      double acc = 0.0;
      for (int i = 0; i < kH4; ++i) {
        acc += __bfloat162float(h_norm[t * kH4 + i]) *
               __bfloat162float(h_injw[s * kH4 + i]);
      }
      ref_alpha[t * 4 + s] = static_cast<float>(acc);
    }
    const float sg = 1.0f / (1.0f + std::exp(-h_sg[t]));
    for (int d = 0; d < kH; ++d) {
      float y = __bfloat162float(h_sub[t * kH + d]) +
                __bfloat162float(h_peer[t * kH + d]) +
                sg * __bfloat162float(h_sh[t * kH + d]);
      for (int s = 0; s < 4; ++s) {
        ref_xhc[t * kH4 + s * kH + d] += ref_alpha[t * 4 + s] * y;
      }
    }
  }

  __nv_bfloat16 *d_xhc, *d_mix, *d_norm, *d_injw, *d_sub_in, *d_sub, *d_peer,
      *d_sh;
  float *d_alpha, *d_sg;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_xhc, h_xhc.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_mix, h_mix.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_norm, h_norm.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_injw, h_injw.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_sub_in, kT * kH * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_sub, h_sub.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_peer, h_peer.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_sh, h_sh.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_alpha, kT * 4 * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_sg, kT * 4));

  EDGENG_CUDA_ABORT(cudaMemcpy(d_xhc, h_xhc.data(), h_xhc.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_mix, h_mix.data(), h_mix.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_injw, h_injw.data(), h_injw.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_peer, h_peer.data(), h_peer.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_sh, h_sh.data(), h_sh.size() * 2, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_sg, h_sg.data(), kT * 4, cudaMemcpyHostToDevice));

  check(launch_mhc_pre_mix(d_xhc, d_mix, d_norm, d_injw, d_sub_in, d_alpha, kT,
                           kH, nullptr)
            .is_ok(),
        "mhc pre_mix");
  check(launch_mhc_post_inject(d_xhc, d_sub, d_peer, d_sh, d_sg, d_alpha, kT,
                               kH, nullptr)
            .is_ok(),
        "mhc post_inject");
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> got_xhc(kT * kH4);
  EDGENG_CUDA_ABORT(cudaMemcpy(got_xhc.data(), d_xhc, got_xhc.size() * 2,
                               cudaMemcpyDeviceToHost));
  double dot = 0.0, nr = 0.0, ng = 0.0;
  for (size_t i = 0; i < ref_xhc.size(); ++i) {
    float r = ref_xhc[i];
    float g = __bfloat162float(got_xhc[i]);
    dot += static_cast<double>(r) * g;
    nr += static_cast<double>(r) * r;
    ng += static_cast<double>(g) * g;
  }
  double cos_sim = dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-12);
  std::printf("[PASS] Standalone mHC PreMix+PostInject (T=%d) | cos=%.6f\n", kT,
              cos_sim);
  check(cos_sim >= 0.9999, "mHC standalone accuracy mismatch");

  cudaFree(d_xhc);
  cudaFree(d_mix);
  cudaFree(d_norm);
  cudaFree(d_injw);
  cudaFree(d_sub_in);
  cudaFree(d_sub);
  cudaFree(d_peer);
  cudaFree(d_sh);
  cudaFree(d_alpha);
  cudaFree(d_sg);
}

template <typename KernelsT, typename Qwen4T>
void test_mhc_quant_pre_mix(const KernelsT &kops, const Qwen4T &qops, int m,
                            bool with_bias) {
  constexpr int H = 8192, R = 256;
  constexpr float eps = 1e-6f;
  const float offset = with_bias ? 1.0f : 0.0f;
  std::mt19937 rng(318 + m);
  std::normal_distribution<float> normal(0.0f, 1.0f);

  std::vector<__nv_bfloat16> x(m * H), gamma(H), inject(4 * H), bias(H + R);
  std::vector<__nv_bfloat16> w_down(R * H), w_up(H * R);
  for (auto &v : x)
    v = __float2bfloat16(normal(rng));
  if (m > 1)
    std::fill_n(x.begin(), H, __float2bfloat16(0.0f));
  for (auto &v : gamma)
    v = __float2bfloat16(1.0f - offset + 0.2f * normal(rng));
  for (auto &v : inject)
    v = __float2bfloat16(normal(rng) * 0.01f);
  for (auto &v : bias)
    v = __float2bfloat16(with_bias ? normal(rng) * 0.1f : 0.0f);
  for (auto &v : w_down)
    v = __float2bfloat16(normal(rng) * 0.015f);
  for (auto &v : w_up)
    v = __float2bfloat16(normal(rng) * 0.08f);

  std::vector<void *> buffers;
  auto alloc_raw = [&](size_t bytes) {
    void *p = nullptr;
    EDGENG_CUDA_ABORT(cudaMalloc(&p, bytes));
    buffers.push_back(p);
    return p;
  };
  auto allocate = [&]<typename T>(T *&ptr, size_t n, const T *src = nullptr) {
    ptr = static_cast<T *>(alloc_raw(n * sizeof(T)));
    if (src)
      EDGENG_CUDA_ABORT(
          cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice));
  };

  __nv_bfloat16 *dx, *dg, *di, *db, *sub, *d_wd_bf, *d_wu_bf;
  float *alpha;
  allocate(dx, x.size(), x.data());
  allocate(dg, H, gamma.data());
  allocate(di, 4 * H, inject.data());
  allocate(db, H + R, bias.data());
  allocate(d_wd_bf, w_down.size(), w_down.data());
  allocate(d_wu_bf, w_up.size(), w_up.data());
  allocate(sub, m * H / 4);
  allocate(alpha, m * 4);

  const auto fp_d = kops.weight_footprint(R, H);
  const auto fp_u = kops.weight_footprint(H, R);
  auto down =
      kops.bind_weight(R, H, alloc_raw(fp_d.data_bytes),
                       alloc_raw(fp_d.scale_bytes), with_bias ? db : nullptr);
  auto up = kops.bind_weight(H, R, alloc_raw(fp_u.data_bytes),
                             alloc_raw(fp_u.scale_bytes),
                             with_bias ? (db + R) : nullptr);
  check(kops.quantize_weight_rows(d_wd_bf, down, 0, R, nullptr).is_ok(),
        "quantize down");
  check(kops.quantize_weight_rows(d_wu_bf, up, 0, H, nullptr).is_ok(),
        "quantize up");

  typename Qwen4T::MhcWs ws{};
  ws.norm_quant = kops.bind_act(alloc_raw(kops.act_data_bytes(m, H)),
                                alloc_raw(kops.act_scale_bytes(m, H)));
  allocate(ws.down_bf16, m * R);

  check(qops.launch_mhc_quant_pre_mix(dx, dg, di, down, up, sub, alpha, m, eps,
                                      offset, ws, nullptr)
            .is_ok(),
        "launch mHC quant pre-mix");
  std::vector<__nv_bfloat16> out(x.size()), primary(m * H / 4);
  std::vector<float> coeff(m * 4);
  EDGENG_CUDA_ABORT(
      cudaMemcpy(out.data(), dx, out.size() * 2, cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(primary.data(), sub, primary.size() * 2,
                               cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(coeff.data(), alpha, coeff.size() * 4,
                               cudaMemcpyDeviceToHost));
  for (void *p : buffers)
    EDGENG_CUDA_ABORT(cudaFree(p));

  double sim = 1.0, max_err = 0.0;
  std::vector<double> norm(H), low(R);
  for (int t = 0; t < m; ++t) {
    double sq = 0;
    for (int i = 0; i < H; ++i) {
      const double h = __bfloat162float(x[t * H + i]);
      sq += h * h;
    }
    const double inv = 1.0 / std::sqrt(sq / H + eps);
    for (int i = 0; i < H; ++i)
      norm[i] = __bfloat162float(x[t * H + i]) * inv *
                (__bfloat162float(gamma[i]) + offset);
    for (int j = 0; j < 4; ++j) {
      double dot = 0.0;
      for (int i = 0; i < H; ++i)
        dot += norm[i] * __bfloat162float(inject[j * H + i]);
      const double err = std::abs(dot - coeff[t * 4 + j]);
      check(err < 1e-5, "mHC injection coefficient mismatch");
      max_err = std::max(max_err, err);
    }
    for (int j = 0; j < R; ++j) {
      double dot = 0.0;
      for (int i = 0; i < H; ++i)
        dot += norm[i] * __bfloat162float(w_down[j * H + i]);
      low[j] = dot + __bfloat162float(bias[j]);
    }
    double ref2 = 0, got2 = 0, cross = 0;
    for (int i = 0; i < H; ++i) {
      double dot = 0.0;
      for (int j = 0; j < R; ++j)
        dot += low[j] * __bfloat162float(w_up[i * R + j]);
      const double ref =
          dot + __bfloat162float(bias[R + i]) + __bfloat162float(x[t * H + i]);
      const double got = __bfloat162float(out[t * H + i]);
      if (i < H / 4)
        check(got == __bfloat162float(primary[t * (H / 4) + i]),
              "mHC primary stream mismatch");
      cross += ref * got;
      ref2 += ref * ref;
      got2 += got * got;
    }
    if (ref2 == 0.0)
      check(got2 == 0.0, "nonzero mHC output for zero input");
    else {
      const double cosine = cross / std::sqrt(ref2 * got2);
      check(cosine > 0.9990, "mHC residual mismatch");
      sim = std::min(sim, cosine);
    }
  }
  std::printf(
      "[PASS] mHC Quant M=%-2d bias=%d | min_cos=%.7f max_alpha_err=%.2e\n", m,
      with_bias, sim, max_err);
}

template <typename KernelsT, typename Qwen4T>
void test_mhc_post_inject_and_pre_mix(const KernelsT &kops, const Qwen4T &qops,
                                      int m, bool ping_pong, bool with_peer,
                                      bool with_shared) {
  constexpr int H = 8192, D = 2048, R = 256;
  constexpr float eps = 1e-6f;
  constexpr float offset = 1.0f;
  std::mt19937 rng(777 + m * 17 + (ping_pong ? 1 : 0) + (with_peer ? 2 : 0) +
                   (with_shared ? 4 : 0));
  std::normal_distribution<float> normal(0.0f, 0.8f);

  std::vector<__nv_bfloat16> x(m * H), sub_out(m * D), peer_out(m * D),
      shared_out(m * D), gamma(H), inject(4 * H), bias(H + R), w_down(R * H),
      w_up(H * R);
  std::vector<float> prev_alpha(m * 4), gate_logit(m);
  for (auto &v : x)
    v = __float2bfloat16(normal(rng));
  for (auto &v : sub_out)
    v = __float2bfloat16(normal(rng) * 0.5f);
  for (auto &v : peer_out)
    v = __float2bfloat16(normal(rng) * 0.5f);
  for (auto &v : shared_out)
    v = __float2bfloat16(normal(rng) * 0.5f);
  for (auto &v : prev_alpha)
    v = 0.25f + 0.1f * normal(rng);
  for (auto &v : gate_logit)
    v = normal(rng);
  for (auto &v : gamma)
    v = __float2bfloat16(0.2f * normal(rng));
  for (auto &v : inject)
    v = __float2bfloat16(normal(rng) * 0.01f);
  for (auto &v : bias)
    v = __float2bfloat16(normal(rng) * 0.05f);
  for (auto &v : w_down)
    v = __float2bfloat16(normal(rng) * 0.015f);
  for (auto &v : w_up)
    v = __float2bfloat16(normal(rng) * 0.08f);

  std::vector<void *> buffers;
  auto alloc_raw = [&](size_t bytes) {
    void *p = nullptr;
    EDGENG_CUDA_ABORT(cudaMalloc(&p, bytes));
    buffers.push_back(p);
    return p;
  };
  auto allocate = [&]<typename T>(T *&ptr, size_t n, const T *src = nullptr) {
    ptr = static_cast<T *>(alloc_raw(n * sizeof(T)));
    if (src)
      EDGENG_CUDA_ABORT(
          cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice));
  };

  __nv_bfloat16 *dx_ref, *dx_in, *dx_out, *d_sub, *d_peer, *d_sh, *dg, *di, *db,
      *sub_ref, *sub_fused, *d_wd_bf, *d_wu_bf;
  float *d_pa, *d_gl, *alpha_ref, *alpha_fused;
  allocate(dx_ref, x.size(), x.data());
  allocate(dx_in, x.size(), x.data());
  dx_out = dx_in;
  if (ping_pong)
    allocate(dx_out, x.size());
  allocate(d_sub, sub_out.size(), sub_out.data());
  allocate(d_peer, peer_out.size(), peer_out.data());
  allocate(d_sh, shared_out.size(), shared_out.data());
  allocate(d_pa, prev_alpha.size(), prev_alpha.data());
  allocate(d_gl, gate_logit.size(), gate_logit.data());
  allocate(dg, H, gamma.data());
  allocate(di, 4 * H, inject.data());
  allocate(db, H + R, bias.data());
  allocate(d_wd_bf, w_down.size(), w_down.data());
  allocate(d_wu_bf, w_up.size(), w_up.data());
  allocate(sub_ref, m * D);
  allocate(sub_fused, m * D);
  allocate(alpha_ref, m * 4);
  allocate(alpha_fused, m * 4);

  const auto fp_d = kops.weight_footprint(R, H);
  const auto fp_u = kops.weight_footprint(H, R);
  auto down = kops.bind_weight(R, H, alloc_raw(fp_d.data_bytes),
                               alloc_raw(fp_d.scale_bytes), db);
  auto up = kops.bind_weight(H, R, alloc_raw(fp_u.data_bytes),
                             alloc_raw(fp_u.scale_bytes), db + R);
  check(kops.quantize_weight_rows(d_wd_bf, down, 0, R, nullptr).is_ok(),
        "quantize down");
  check(kops.quantize_weight_rows(d_wu_bf, up, 0, H, nullptr).is_ok(),
        "quantize up");

  typename Qwen4T::MhcWs ws{};
  ws.norm_quant = kops.bind_act(alloc_raw(kops.act_data_bytes(m, H)),
                                alloc_raw(kops.act_scale_bytes(m, H)));
  allocate(ws.down_bf16, m * R);

  check(launch_mhc_post_inject(dx_ref, d_sub, with_peer ? d_peer : nullptr,
                               with_shared ? d_sh : nullptr,
                               with_shared ? d_gl : nullptr, d_pa, m, D,
                               nullptr)
            .is_ok(),
        "ref post_inject");
  check(qops.launch_mhc_quant_pre_mix(dx_ref, dg, di, down, up, sub_ref,
                                      alpha_ref, m, eps, offset, ws, nullptr)
            .is_ok(),
        "ref pre_mix");

  check(qops.launch_mhc_post_inject_and_pre_mix(
                dx_in, dx_out, d_sub, with_peer ? d_peer : nullptr,
                with_shared ? d_sh : nullptr, with_shared ? d_gl : nullptr,
                d_pa, dg, di, down, up, sub_fused, alpha_fused, m, eps, offset,
                ws, nullptr)
            .is_ok(),
        "fused post_inject_and_pre_mix");
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> h_xref(x.size()), h_xfused(x.size()),
      h_sref(m * D), h_sfused(m * D);
  std::vector<float> h_aref(m * 4), h_afused(m * 4);
  EDGENG_CUDA_ABORT(cudaMemcpy(h_xref.data(), dx_ref, h_xref.size() * 2,
                               cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(h_xfused.data(), dx_out, h_xfused.size() * 2,
                               cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(h_sref.data(), sub_ref, h_sref.size() * 2,
                               cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(h_sfused.data(), sub_fused, h_sfused.size() * 2,
                               cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(h_aref.data(), alpha_ref, h_aref.size() * 4,
                               cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(h_afused.data(), alpha_fused,
                               h_afused.size() * 4, cudaMemcpyDeviceToHost));
  for (void *p : buffers)
    EDGENG_CUDA_ABORT(cudaFree(p));

  float max_x_err = 0.0f, max_s_err = 0.0f, max_a_err = 0.0f;
  for (size_t i = 0; i < h_xref.size(); ++i)
    max_x_err = std::max(max_x_err, std::fabs(__bfloat162float(h_xref[i]) -
                                              __bfloat162float(h_xfused[i])));
  for (size_t i = 0; i < h_sref.size(); ++i)
    max_s_err = std::max(max_s_err, std::fabs(__bfloat162float(h_sref[i]) -
                                              __bfloat162float(h_sfused[i])));
  for (size_t i = 0; i < h_aref.size(); ++i)
    max_a_err = std::max(max_a_err, std::fabs(h_aref[i] - h_afused[i]));

  std::printf("[PASS] mHC Fused Post+Pre M=%-2d pp=%d peer=%d sh=%d | "
              "x_err=%.2e sub_err=%.2e alpha_err=%.2e\n",
              m, ping_pong, with_peer, with_shared, max_x_err, max_s_err,
              max_a_err);
  check(max_x_err <= 0.02f, "fused Post+Pre x_hc mismatch");
  check(max_s_err <= 0.02f, "fused Post+Pre sub_in mismatch");
  check(max_a_err <= 1e-4f, "fused Post+Pre alpha_inj mismatch");
}

template <typename KernelsT, typename Qwen4T>
void test_shortk_silu_linear(const KernelsT &kops, const Qwen4T &qops) {
  for (int32_t m : {1, 4, 8}) {
    constexpr int32_t N = 8192, K = 256;
    std::mt19937 rng(700 + m);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<__nv_bfloat16> h_x(m * K), h_w(N * K), h_out(m * N);
    for (auto &v : h_x)
      v = __float2bfloat16(dist(rng));
    for (auto &v : h_w)
      v = __float2bfloat16(dist(rng) * 0.2f);

    __nv_bfloat16 *dx = nullptr, *dw_bf = nullptr, *dout = nullptr;
    void *dw_q = nullptr, *dw_sc = nullptr;
    const auto fp = kops.weight_footprint(N, K);
    EDGENG_CUDA_ABORT(cudaMalloc(&dx, h_x.size() * 2));
    EDGENG_CUDA_ABORT(cudaMalloc(&dw_bf, h_w.size() * 2));
    EDGENG_CUDA_ABORT(cudaMalloc(&dw_q, fp.data_bytes));
    EDGENG_CUDA_ABORT(cudaMalloc(&dw_sc, fp.scale_bytes));
    EDGENG_CUDA_ABORT(cudaMalloc(&dout, h_out.size() * 2));
    EDGENG_CUDA_ABORT(
        cudaMemcpy(dx, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    EDGENG_CUDA_ABORT(
        cudaMemcpy(dw_bf, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));

    auto w = kops.bind_weight(N, K, dw_q, dw_sc);
    check(kops.quantize_weight_rows(dw_bf, w, 0, N, nullptr).is_ok(),
          "quantize shortk silu weights");
    check(
        qops.launch_shortk_silu_linear(dx, 0.25f, dout, m, w, nullptr).is_ok(),
        "launch_shortk_silu_linear");
    EDGENG_CUDA_ABORT(cudaMemcpy(h_out.data(), dout, h_out.size() * 2,
                                 cudaMemcpyDeviceToHost));

    double cross = 0, r2 = 0, g2 = 0;
    for (int t = 0; t < m; ++t) {
      std::vector<double> sx(K);
      for (int k = 0; k < K; ++k) {
        double f = __bfloat162float(h_x[t * K + k]) * 0.25;
        sx[k] = f / (1.0 + std::exp(-f));
      }
      for (int n = 0; n < N; ++n) {
        double ref = 0;
        for (int k = 0; k < K; ++k)
          ref += sx[k] * __bfloat162float(h_w[n * K + k]);
        double got = __bfloat162float(h_out[t * N + n]);
        cross += ref * got;
        r2 += ref * ref;
        g2 += got * got;
      }
    }
    const double cos = cross / std::sqrt(r2 * g2);
    std::printf("[PASS] ShortK Fused SiLU(x/4) M=%d | cos=%.6f\n", m, cos);
    check(cos > 0.9990, "shortk silu cosine mismatch");
    cudaFree(dx);
    cudaFree(dw_bf);
    cudaFree(dw_q);
    cudaFree(dw_sc);
    cudaFree(dout);
  }
}

template <typename KernelsT, typename Qwen4T>
edgeng::Status run_all(const KernelsT &kops, const Qwen4T &qops) {
  std::printf("Dispatched Qwen4 backend: %s (sm_%d)\n", qops.arch_name(),
              qops.sm_arch());
  test_mhc_bf16_standalone();
  test_mhc_quant_pre_mix(kops, qops, 1, false);
  test_mhc_quant_pre_mix(kops, qops, 6, false);
  test_mhc_quant_pre_mix(kops, qops, 8, true);
  test_mhc_quant_pre_mix(kops, qops, 64, true);
  test_mhc_post_inject_and_pre_mix(kops, qops, 1, true, true, true);
  test_mhc_post_inject_and_pre_mix(kops, qops, 6, true, true, true);
  test_mhc_post_inject_and_pre_mix(kops, qops, 6, false, true, true);
  test_mhc_post_inject_and_pre_mix(kops, qops, 8, true, false, false);
  test_mhc_post_inject_and_pre_mix(kops, qops, 64, false, true, true);
  test_shortk_silu_linear(kops, qops);
  std::printf("test_qwen4_mhc ALL PASSED\n");
  return edgeng::Status::ok();
}

} // namespace

int main() {
  auto st = dispatch_current_device_qwen4_arch(
      [](const auto &kops, const auto &qops) { return run_all(kops, qops); });
  check(st.is_ok(), st.message.c_str());
  return 0;
}
