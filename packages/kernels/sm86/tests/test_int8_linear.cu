#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/sm86/int8_linear.h"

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

} // namespace

int main() {
  // 1. Fused RMSNorm + INT8 Quant (H=2048 register-resident & H=8192 mHC).
  test_fused_rmsnorm_quant(8, 2048, false, 1.0f);
  test_fused_rmsnorm_quant(8, 2048, true, 1.0f);
  test_fused_rmsnorm_quant(4, 8192, false, 0.0f);

  // 2. Small-M dp4a GEMV (M=1, M=6, M=8), short-K mHC Up, & Split-K mHC down.
  test_int8_linear_case("GEMV M=1 N=2048 K=2048", 1, 2048, 2048, false, false);
  test_int8_linear_case("GEMV M=6 N=6176 K=2048+res", 6, 6176, 2048, true,
                        true);
  test_int8_linear_case("ShortK M=6 N=1024 K=256", 6, 1024, 256, true, true);
  test_int8_linear_case("SplitK M=8 N=256 K=8192", 8, 256, 8192, false, true);

  // 3. Large-M mma.m16n8k32 INT8 TC GEMM (BM=64 and BM=128 paths + non-multiple
  // M).
  test_int8_linear_case("MMA_BM64 M=37 N=512 K=2048", 37, 512, 2048, true,
                        false);
  test_int8_linear_case("MMA_BM128 M=195 N=512 K=1024", 195, 512, 1024, false,
                        true);

  std::printf("test_int8_linear ALL PASSED\n");
  return 0;
}
