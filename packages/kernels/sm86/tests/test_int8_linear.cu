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
#include "edgeng/kernels/sm86/int8_linear.h"
#include "edgeng/kernels/sm86/mhc_router_sample.h"

namespace {

using namespace edgeng::kernels::sm86;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "FAILED: %s\n", msg);
    std::exit(1);
  }
}

void test_fused_rmsnorm_quant(int32_t M, int32_t H, bool with_residual,
                              float weight_offset) {
  std::mt19937 rng(123 + H + (with_residual ? 1 : 0));
  std::normal_distribution<float> dist(0.0f, 0.7f);
  constexpr float kEps = 1e-6f;

  std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M) * H);
  std::vector<__nv_bfloat16> h_res(static_cast<size_t>(M) * H);
  std::vector<__nv_bfloat16> h_gamma(H);
  for (auto &v : h_x)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_res)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_gamma)
    v = __float2bfloat16(dist(rng) * 0.25f);

  // The zero row must emit zero codes and a unit scale.
  std::fill_n(h_x.begin(), H, __float2bfloat16(0.0f));
  std::fill_n(h_res.begin(), H, __float2bfloat16(0.0f));

  // CPU FP32 reference.
  std::vector<float> ref_norm(static_cast<size_t>(M) * H);
  std::vector<float> ref_res(static_cast<size_t>(M) * H);
  for (int32_t m = 0; m < M; ++m) {
    double sum_sq = 0.0;
    for (int32_t k = 0; k < H; ++k) {
      float h = __bfloat162float(h_x[m * H + k]);
      if (with_residual) {
        h += __bfloat162float(h_res[m * H + k]);
      }
      ref_res[m * H + k] = h;
      sum_sq += static_cast<double>(h) * h;
    }
    const float inv_rms =
        1.0f / std::sqrt(static_cast<float>(sum_sq / H) + kEps);
    for (int32_t k = 0; k < H; ++k) {
      const float g = __bfloat162float(h_gamma[k]) + weight_offset;
      ref_norm[m * H + k] = ref_res[m * H + k] * inv_rms * g;
    }
  }

  __nv_bfloat16 *d_x = nullptr, *d_res = nullptr, *d_gamma = nullptr;
  int8_t *d_q = nullptr;
  float *d_s = nullptr;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&d_gamma, h_gamma.size() * sizeof(__nv_bfloat16)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_q, h_x.size()));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_s, M * sizeof(float)));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_x, h_x.data(),
                               h_x.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_gamma, h_gamma.data(),
                               h_gamma.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice));
  if (with_residual) {
    EDGENG_CUDA_ABORT(cudaMalloc(&d_res, h_res.size() * sizeof(__nv_bfloat16)));
    EDGENG_CUDA_ABORT(cudaMemcpy(d_res, h_res.data(),
                                 h_res.size() * sizeof(__nv_bfloat16),
                                 cudaMemcpyHostToDevice));
  }

  auto st = fused_rmsnorm_quant_int8(d_x, d_res, d_gamma, d_q, d_s, M, H, kEps,
                                     weight_offset, nullptr);
  check(st.is_ok(), st.message.c_str());
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  std::vector<int8_t> h_q(h_x.size());
  std::vector<float> h_s(M);
  EDGENG_CUDA_ABORT(
      cudaMemcpy(h_q.data(), d_q, h_q.size(), cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(h_s.data(), d_s, h_s.size() * sizeof(float),
                               cudaMemcpyDeviceToHost));

  check(h_s[0] == 1.0f && std::all_of(h_q.begin(), h_q.begin() + H,
                                      [](int8_t x) { return x == 0; }),
        "zero RMSNorm row mismatch");
  for (int m = 1; m < M; ++m) {
    float peak = 0.0f;
    for (int k = 0; k < H; ++k)
      peak = std::max(peak, std::fabs(ref_norm[m * H + k]));
    // The generic residual path reloads the rounded BF16 sum.
    const float tol = with_residual && H != 2048 ? 0.005f : 1e-5f;
    check(std::fabs(h_s[m] * 127.0f - peak) <= tol * peak,
          "RMSNorm scale mismatch");
  }

  double dot = 0.0, nr = 0.0, ng = 0.0;
  for (int32_t m = 0; m < M; ++m) {
    for (int32_t k = 0; k < H; ++k) {
      const float r = ref_norm[m * H + k];
      const float g = static_cast<float>(h_q[m * H + k]) * h_s[m];
      dot += static_cast<double>(r) * g;
      nr += static_cast<double>(r) * r;
      ng += static_cast<double>(g) * g;
    }
  }
  const double cos_sim = dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-12);
  std::printf("[PASS] FusedRMSNormQuant (M=%d, H=%d, res=%d) | cosine=%.6f\n",
              M, H, with_residual ? 1 : 0, cos_sim);
  check(cos_sim >= 0.9995, "FusedRMSNormQuant accuracy below threshold");

  if (with_residual) {
    std::vector<__nv_bfloat16> h_res_out(h_res.size());
    EDGENG_CUDA_ABORT(cudaMemcpy(h_res_out.data(), d_res,
                                 h_res_out.size() * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToHost));
    float max_res_err = 0.0f;
    for (size_t i = 0; i < ref_res.size(); ++i) {
      max_res_err = std::max(
          max_res_err, std::fabs(ref_res[i] - __bfloat162float(h_res_out[i])));
    }
    check(max_res_err < 0.05f, "FusedRMSNormQuant residual update mismatch");
    cudaFree(d_res);
  }
  cudaFree(d_x);
  cudaFree(d_gamma);
  cudaFree(d_q);
  cudaFree(d_s);
}

void test_int8_linear_case(const char *name, int32_t M, int32_t N, int32_t K,
                           bool with_bias, bool with_residual) {
  std::mt19937 rng(777 + M * 13 + N);
  std::normal_distribution<float> dist(0.0f, 0.4f);

  std::vector<__nv_bfloat16> h_x_bf16(static_cast<size_t>(M) * K);
  std::vector<__nv_bfloat16> h_w_bf16(static_cast<size_t>(N) * K);
  std::vector<__nv_bfloat16> h_bias(N);
  std::vector<__nv_bfloat16> h_res(static_cast<size_t>(M) * N);
  for (auto &v : h_x_bf16)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_w_bf16)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_bias)
    v = __float2bfloat16(dist(rng) * 0.2f);
  for (auto &v : h_res)
    v = __float2bfloat16(dist(rng) * 0.5f);

  // Quantize activations on host (exact per-token symmetric INT8).
  std::vector<int8_t> h_x_q(static_cast<size_t>(M) * K);
  std::vector<float> h_x_s(M);
  for (int32_t m = 0; m < M; ++m) {
    float mx = 0.0f;
    for (int32_t k = 0; k < K; ++k)
      mx = std::max(mx, std::fabs(__bfloat162float(h_x_bf16[m * K + k])));
    const float sc = (mx > 1e-8f) ? (mx / 127.0f) : 1.0f;
    const float isc = (mx > 1e-8f) ? (127.0f / mx) : 0.0f;
    h_x_s[m] = sc;
    for (int32_t k = 0; k < K; ++k) {
      int qi = static_cast<int>(
          std::nearbyint(__bfloat162float(h_x_bf16[m * K + k]) * isc));
      qi = std::max(-127, std::min(127, qi));
      h_x_q[m * K + k] = static_cast<int8_t>(qi);
    }
  }

  // Upload & quantize weights on GPU via
  // quantize_bf16_weights_per_channel_int8.
  __nv_bfloat16 *d_w_bf16 = nullptr, *d_bias = nullptr, *d_res = nullptr,
                *d_out = nullptr;
  int8_t *d_x_q = nullptr, *d_w_q = nullptr;
  float *d_x_s = nullptr, *d_w_s = nullptr, *d_splitk = nullptr;

  EDGENG_CUDA_ABORT(
      cudaMalloc(&d_w_bf16, h_w_bf16.size() * sizeof(__nv_bfloat16)));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_w_bf16, h_w_bf16.data(),
                               h_w_bf16.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_w_q, h_w_bf16.size()));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_w_s, N * sizeof(float)));
  auto st = quantize_bf16_weights_per_channel_int8(d_w_bf16, d_w_q, d_w_s, N, K,
                                                   nullptr);
  check(st.is_ok(), st.message.c_str());

  EDGENG_CUDA_ABORT(cudaMalloc(&d_x_q, h_x_q.size()));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_x_s, M * sizeof(float)));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_x_q, h_x_q.data(), h_x_q.size(), cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_x_s, h_x_s.data(), M * sizeof(float),
                               cudaMemcpyHostToDevice));

  if (with_bias) {
    EDGENG_CUDA_ABORT(cudaMalloc(&d_bias, N * sizeof(__nv_bfloat16)));
    EDGENG_CUDA_ABORT(cudaMemcpy(d_bias, h_bias.data(),
                                 N * sizeof(__nv_bfloat16),
                                 cudaMemcpyHostToDevice));
  }
  if (with_residual) {
    EDGENG_CUDA_ABORT(cudaMalloc(&d_res, h_res.size() * sizeof(__nv_bfloat16)));
    EDGENG_CUDA_ABORT(cudaMemcpy(d_res, h_res.data(),
                                 h_res.size() * sizeof(__nv_bfloat16),
                                 cudaMemcpyHostToDevice));
  }
  EDGENG_CUDA_ABORT(
      cudaMalloc(&d_out, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
  const size_t sk_elems = static_cast<size_t>(8) * std::max(M, 8) * N;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_splitk, sk_elems * sizeof(float)));

  // Detect unwritten Split-K slices even on a freshly allocated buffer.
  EDGENG_CUDA_ABORT(cudaMemset(d_splitk, 0x42, sk_elems * sizeof(float)));

  Sm86Int8LinearWeights weights{};
  weights.out_features = N;
  weights.in_features = K;
  weights.weight = d_w_q;
  weights.w_scales = d_w_s;
  weights.bias = d_bias;

  Int8LinearWorkspace ws{d_splitk, sk_elems};
  st = launch_int8_linear(d_x_q, d_x_s, d_out, d_res, M, weights, &ws, nullptr);
  check(st.is_ok(), st.message.c_str());
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  // Copy back quantized weights & output to verify BOTH exact INT8 GEMM and
  // end-to-end FP32 BF16 accuracy!
  std::vector<int8_t> h_w_q(h_w_bf16.size());
  std::vector<float> h_w_s(N);
  std::vector<__nv_bfloat16> h_out(static_cast<size_t>(M) * N);
  EDGENG_CUDA_ABORT(
      cudaMemcpy(h_w_q.data(), d_w_q, h_w_q.size(), cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(h_w_s.data(), d_w_s, N * sizeof(float),
                               cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(h_out.data(), d_out,
                               h_out.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToHost));

  double dot_fp32 = 0.0, nr_fp32 = 0.0, ng_fp32 = 0.0;
  float max_int8_exact_err = 0.0f;
  for (int32_t m = 0; m < M; ++m) {
    for (int32_t n = 0; n < N; ++n) {
      int32_t acc_i = 0;
      float acc_f = 0.0f;
      for (int32_t k = 0; k < K; ++k) {
        acc_i += static_cast<int32_t>(h_x_q[m * K + k]) *
                 static_cast<int32_t>(h_w_q[n * K + k]);
        acc_f += __bfloat162float(h_x_bf16[m * K + k]) *
                 __bfloat162float(h_w_bf16[n * K + k]);
      }
      float exact_q = static_cast<float>(acc_i) * (h_x_s[m] * h_w_s[n]);
      if (with_bias) {
        const float b = __bfloat162float(h_bias[n]);
        exact_q += b;
        acc_f += b;
      }
      if (with_residual) {
        const float r = __bfloat162float(h_res[m * N + n]);
        exact_q += r;
        acc_f += r;
      }
      const float got = __bfloat162float(h_out[m * N + n]);
      const float expected_bf16 = __bfloat162float(__float2bfloat16(exact_q));
      max_int8_exact_err =
          std::max(max_int8_exact_err, std::fabs(got - expected_bf16));

      dot_fp32 += static_cast<double>(acc_f) * got;
      nr_fp32 += static_cast<double>(acc_f) * acc_f;
      ng_fp32 += static_cast<double>(got) * got;
    }
  }
  const double cos_fp32 =
      dot_fp32 / (std::sqrt(nr_fp32) * std::sqrt(ng_fp32) + 1e-12);
  std::printf("[PASS] %-28s | cos_vs_fp32=%.6f | max_exact_bf16_err=%.5f\n",
              name, cos_fp32, max_int8_exact_err);
  check(max_int8_exact_err <= 0.25f, "INT8 GEMM/GEMV exactness mismatch!");
  check(cos_fp32 >= 0.9995, "INT8 Linear cosine vs FP32 below threshold!");

  cudaFree(d_w_bf16);
  cudaFree(d_w_q);
  cudaFree(d_w_s);
  cudaFree(d_x_q);
  cudaFree(d_x_s);
  if (d_bias)
    cudaFree(d_bias);
  if (d_res)
    cudaFree(d_res);
  cudaFree(d_out);
  cudaFree(d_splitk);
}

// Compare the whole low-rank residual update to double-precision products
// using the supplied per-channel weights, without activation quantization.
void test_mhc_int8_pre_mix(int m, bool with_bias) {
  constexpr int H = 8192, R = 256;
  constexpr float eps = 1e-6f;
  const float offset = with_bias ? 1.0f : 0.0f;
  std::mt19937 rng(318 + m);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_int_distribution<int> weight(-127, 127);
  std::vector<__nv_bfloat16> x(m * H), gamma(H), inject(4 * H), bias(H + R);
  std::vector<int8_t> w(2 * R * H);
  std::vector<float> scales(H + R);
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
  for (auto &v : w)
    v = static_cast<int8_t>(weight(rng));
  for (int i = 0; i < H + R; ++i)
    scales[i] = (1.0f + float(i % 8) * 0.05f) * (i < R ? 0.00013f : 0.0007f);

  std::vector<void *> buffers;
  auto allocate = [&]<typename T>(T *&ptr, size_t n, const T *src = nullptr) {
    EDGENG_CUDA_ABORT(cudaMalloc(&ptr, n * sizeof(T)));
    buffers.push_back(ptr);
    if (src)
      EDGENG_CUDA_ABORT(
          cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice));
  };
  __nv_bfloat16 *dx, *dg, *di, *db, *sub;
  float *ds, *alpha;
  int8_t *dw;
  allocate(dx, x.size(), x.data());
  allocate(dg, H, gamma.data());
  allocate(di, 4 * H, inject.data());
  allocate(db, H + R, bias.data());
  allocate(dw, w.size(), w.data());
  allocate(ds, H + R, scales.data());
  allocate(sub, m * H / 4);
  allocate(alpha, m * 4);
  Sm86MhcWorkspace ws{};
  allocate(ws.norm_int8, m * H);
  allocate(ws.norm_scales, m);
  allocate(ws.down_bf16, m * R);
  const Sm86Int8LinearWeights down{R, H, dw, ds, with_bias ? db : nullptr};
  const Sm86Int8LinearWeights up{H, R, dw + R * H, ds + R,
                                 with_bias ? db + R : nullptr};
  check(launch_mhc_int8_pre_mix(dx, dg, di, down, up, sub, alpha, m, eps,
                                offset, ws, nullptr)
            .is_ok(),
        "launch mHC pre-mix");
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
        dot += norm[i] * w[j * H + i];
      low[j] = dot * scales[j] + __bfloat162float(bias[j]);
    }
    double ref2 = 0, got2 = 0, cross = 0;
    for (int i = 0; i < H; ++i) {
      double dot = 0.0;
      for (int j = 0; j < R; ++j)
        dot += low[j] * w[R * H + i * R + j];
      const double ref = dot * scales[R + i] + __bfloat162float(bias[R + i]) +
                         __bfloat162float(x[t * H + i]);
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
      check(cosine > 0.9995, "mHC residual mismatch");
      sim = std::min(sim, cosine);
    }
  }
  std::printf(
      "[PASS] mHC INT8 M=%d bias=%d | min_cos=%.7f max_alpha_error=%.2e\n", m,
      with_bias, sim, max_err);
}

void test_mhc_post_inject_and_pre_mix(int m, bool ping_pong, bool with_peer,
                                      bool with_shared) {
  constexpr int H = 8192, D = 2048, R = 256;
  constexpr float eps = 1e-6f;
  constexpr float offset = 1.0f;
  std::mt19937 rng(777 + m * 17 + (ping_pong ? 1 : 0) + (with_peer ? 2 : 0) +
                   (with_shared ? 4 : 0));
  std::normal_distribution<float> normal(0.0f, 0.8f);
  std::uniform_int_distribution<int> weight(-127, 127);

  std::vector<__nv_bfloat16> x(m * H), sub_out(m * D), peer_out(m * D),
      shared_out(m * D), gamma(H), inject(4 * H), bias(H + R);
  std::vector<float> prev_alpha(m * 4), gate_logit(m), scales(H + R);
  std::vector<int8_t> w(2 * R * H);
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
  for (auto &v : w)
    v = static_cast<int8_t>(weight(rng));
  for (int i = 0; i < H + R; ++i)
    scales[i] = (1.0f + float(i % 8) * 0.05f) * (i < R ? 0.00013f : 0.0007f);

  std::vector<void *> buffers;
  auto allocate = [&]<typename T>(T *&ptr, size_t n, const T *src = nullptr) {
    EDGENG_CUDA_ABORT(cudaMalloc(&ptr, n * sizeof(T)));
    buffers.push_back(ptr);
    if (src)
      EDGENG_CUDA_ABORT(
          cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice));
  };

  __nv_bfloat16 *dx_ref, *dx_in, *dx_out, *d_sub, *d_peer, *d_sh, *dg, *di, *db,
      *sub_ref, *sub_fused;
  float *d_pa, *d_gl, *ds, *alpha_ref, *alpha_fused;
  int8_t *dw;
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
  allocate(dw, w.size(), w.data());
  allocate(ds, H + R, scales.data());
  allocate(sub_ref, m * D);
  allocate(sub_fused, m * D);
  allocate(alpha_ref, m * 4);
  allocate(alpha_fused, m * 4);

  Sm86MhcWorkspace ws{};
  allocate(ws.norm_int8, m * H);
  allocate(ws.norm_scales, m);
  allocate(ws.down_bf16, m * R);
  const Sm86Int8LinearWeights down{R, H, dw, ds, db};
  const Sm86Int8LinearWeights up{H, R, dw + R * H, ds + R, db + R};

  // Reference: unfused launch_mhc_post_inject + launch_mhc_int8_pre_mix.
  check(launch_mhc_post_inject(dx_ref, d_sub, with_peer ? d_peer : nullptr,
                               with_shared ? d_sh : nullptr,
                               with_shared ? d_gl : nullptr, d_pa, m, D,
                               nullptr)
            .is_ok(),
        "ref post_inject");
  check(launch_mhc_int8_pre_mix(dx_ref, dg, di, down, up, sub_ref, alpha_ref, m,
                                eps, offset, ws, nullptr)
            .is_ok(),
        "ref pre_mix");

  // Fused cross-sublayer kernel.
  check(launch_mhc_post_inject_and_pre_mix(
            dx_in, dx_out, d_sub, with_peer ? d_peer : nullptr,
            with_shared ? d_sh : nullptr, with_shared ? d_gl : nullptr, d_pa,
            dg, di, down, up, sub_fused, alpha_fused, m, eps, offset, ws,
            nullptr)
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

} // namespace

int main() {
  test_mhc_int8_pre_mix(1, false);
  test_mhc_int8_pre_mix(6, false);
  test_mhc_int8_pre_mix(8, true);
  test_mhc_int8_pre_mix(64, true);

  test_mhc_post_inject_and_pre_mix(1, true, true, true);
  test_mhc_post_inject_and_pre_mix(6, true, true, true);
  test_mhc_post_inject_and_pre_mix(6, false, true, true);
  test_mhc_post_inject_and_pre_mix(8, true, false, false);
  test_mhc_post_inject_and_pre_mix(64, false, true, true);

  // 1. Fused RMSNorm + INT8 Quant (H=2048 register-resident & H=8192 mHC).
  test_fused_rmsnorm_quant(8, 2048, false, 1.0f);
  test_fused_rmsnorm_quant(8, 2048, true, 1.0f);
  test_fused_rmsnorm_quant(4, 8192, false, 0.0f);
  test_fused_rmsnorm_quant(4, 8192, true, 1.0f);

  // 2. Small-M DP4A, mHC projections and generic Split-K.
  test_int8_linear_case("GEMV M=1 N=2048 K=2048", 1, 2048, 2048, false, false);
  test_int8_linear_case("GEMV M=6 N=6176 K=2048+res", 6, 6176, 2048, true,
                        true);
  test_int8_linear_case("mHC Up M=6 N=8192 K=256", 6, 8192, 256, true, true);
  test_int8_linear_case("ShortK M=6 N=1024 K=256", 6, 1024, 256, true, true);
  test_int8_linear_case("mHC Up M=1 N=8192 K=256", 1, 8192, 256, false, false);
  test_int8_linear_case("mHC Up M=5 N=8192 K=256", 5, 8192, 256, true, false);
  test_int8_linear_case("mHC Up M=8 N=8192 K=256", 8, 8192, 256, false, true);
  test_int8_linear_case("mHC Down M=1 N=256 K=8192", 1, 256, 8192, false,
                        false);
  test_int8_linear_case("mHC Down M=6 N=256 K=8192", 6, 256, 8192, true, true);
  test_int8_linear_case("mHC Down M=8 N=256 K=8192", 8, 256, 8192, false, true);
  test_int8_linear_case("SplitK M=6 N=256 K=4160", 6, 256, 4160, true, false);
  test_int8_linear_case("GEMV M=3 N=2048 K=1088", 3, 2048, 1088, true, false);

  // 3. Large-M mma.m16n8k32 INT8 TC GEMM (BM=32x32, BM=64, BM=128 paths).
  test_int8_linear_case("MMA_32x32 M=512 N=256 K=8192", 512, 256, 8192, false,
                        false);
  test_int8_linear_case("MMA_32x32 M=137 N=256 K=4096+b", 137, 256, 4096, true,
                        true);
  test_int8_linear_case("MMA_BM64 M=37 N=512 K=2048", 37, 512, 2048, true,
                        false);
  test_int8_linear_case("MMA_BM128 M=195 N=512 K=1024", 195, 512, 1024, false,
                        true);

  // 4. Fused SiLU(x * 0.25) -> SMEM INT8 quant -> K=256 MMA (M=1, 4, 8).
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
    int8_t *dw_i8 = nullptr;
    float *dw_sc = nullptr;
    EDGENG_CUDA_ABORT(cudaMalloc(&dx, h_x.size() * 2));
    EDGENG_CUDA_ABORT(cudaMalloc(&dw_bf, h_w.size() * 2));
    EDGENG_CUDA_ABORT(cudaMalloc(&dw_i8, h_w.size()));
    EDGENG_CUDA_ABORT(cudaMalloc(&dw_sc, N * 4));
    EDGENG_CUDA_ABORT(cudaMalloc(&dout, h_out.size() * 2));
    EDGENG_CUDA_ABORT(
        cudaMemcpy(dx, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    EDGENG_CUDA_ABORT(
        cudaMemcpy(dw_bf, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));
    check(quantize_bf16_weights_per_channel_int8(dw_bf, dw_i8, dw_sc, N, K,
                                                 nullptr)
              .is_ok(),
          "quantize shortk silu weights");
    Sm86Int8LinearWeights w{N, K, dw_i8, dw_sc, nullptr};
    check(
        launch_int8_shortk_silu_linear(dx, 0.25f, dout, m, w, nullptr).is_ok(),
        "launch_int8_shortk_silu_linear");
    EDGENG_CUDA_ABORT(cudaMemcpy(h_out.data(), dout, h_out.size() * 2,
                                 cudaMemcpyDeviceToHost));
    std::vector<int8_t> h_wi8(h_w.size());
    std::vector<float> h_wsc(N);
    EDGENG_CUDA_ABORT(
        cudaMemcpy(h_wi8.data(), dw_i8, h_wi8.size(), cudaMemcpyDeviceToHost));
    EDGENG_CUDA_ABORT(
        cudaMemcpy(h_wsc.data(), dw_sc, N * 4, cudaMemcpyDeviceToHost));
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
          ref += sx[k] * (static_cast<double>(h_wi8[n * K + k]) * h_wsc[n]);
        double got = __bfloat162float(h_out[t * N + n]);
        cross += ref * got;
        r2 += ref * ref;
        g2 += got * got;
      }
    }
    const double cos = cross / std::sqrt(r2 * g2);
    std::printf("[PASS] ShortK Fused SiLU(x/4) M=%d | cos=%.6f\n", m, cos);
    check(cos > 0.9995, "shortk silu cosine mismatch");
    cudaFree(dx);
    cudaFree(dw_bf);
    cudaFree(dw_i8);
    cudaFree(dw_sc);
    cudaFree(dout);
  }

  std::printf("test_int8_linear ALL PASSED\n");
  return 0;
}
