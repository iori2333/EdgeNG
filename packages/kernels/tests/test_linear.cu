#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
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

template <typename BackendT>
void test_fused_rmsnorm_quant(const BackendT &ops, int32_t M, int32_t H,
                              bool with_residual, float weight_offset) {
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
  void *d_q = nullptr, *d_s = nullptr;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&d_gamma, h_gamma.size() * sizeof(__nv_bfloat16)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_q, ops.act_data_bytes(M, H)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_s, ops.act_scale_bytes(M, H)));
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

  auto out_act = ops.bind_act(d_q, d_s);
  auto st = ops.rmsnorm_quant(d_x, d_res, d_gamma, out_act, M, H, kEps,
                              weight_offset, nullptr);
  check(st.is_ok(), st.message.c_str());
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

#ifdef EDGENG_KERNELS_HAS_SM86
  if constexpr (std::is_same_v<BackendT, Sm86KernelBackend>) {
    std::vector<int8_t> h_q(h_x.size());
    std::vector<float> h_s(M);
    EDGENG_CUDA_ABORT(cudaMemcpy(h_q.data(), out_act.data, h_q.size(),
                                 cudaMemcpyDeviceToHost));
    EDGENG_CUDA_ABORT(cudaMemcpy(h_s.data(), out_act.scales,
                                 h_s.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost));

    check(h_s[0] == 1.0f && std::all_of(h_q.begin(), h_q.begin() + H,
                                        [](int8_t x) { return x == 0; }),
          "zero RMSNorm row mismatch");
    for (int m = 1; m < M; ++m) {
      float peak = 0.0f;
      for (int k = 0; k < H; ++k)
        peak = std::max(peak, std::fabs(ref_norm[m * H + k]));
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
  }
#endif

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

template <typename BackendT>
void test_linear_case(const BackendT &ops, const char *name, int32_t M,
                      int32_t N, int32_t K, bool with_bias,
                      bool with_residual) {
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

  __nv_bfloat16 *d_x_bf16 = nullptr, *d_w_bf16 = nullptr, *d_bias = nullptr,
                *d_res = nullptr, *d_out = nullptr;
  void *d_x_q = nullptr, *d_x_s = nullptr, *d_w_q = nullptr, *d_w_s = nullptr;
  float *d_splitk = nullptr;

  const auto w_fp = ops.weight_footprint(N, K);
  EDGENG_CUDA_ABORT(
      cudaMalloc(&d_x_bf16, h_x_bf16.size() * sizeof(__nv_bfloat16)));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_x_bf16, h_x_bf16.data(),
                               h_x_bf16.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&d_w_bf16, h_w_bf16.size() * sizeof(__nv_bfloat16)));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_w_bf16, h_w_bf16.data(),
                               h_w_bf16.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice));

  EDGENG_CUDA_ABORT(cudaMalloc(&d_w_q, w_fp.data_bytes));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_w_s, w_fp.scale_bytes));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_x_q, ops.act_data_bytes(M, K)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_x_s, ops.act_scale_bytes(M, K)));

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
  EDGENG_CUDA_ABORT(cudaMemset(d_splitk, 0x42, sk_elems * sizeof(float)));

  auto weights = ops.bind_weight(N, K, d_w_q, d_w_s, d_bias);

  if (N >= 256) {
    const int32_t half = (N / 2) & ~15;
    auto st = ops.quantize_weight_rows(d_w_bf16, weights, 0, half, nullptr);
    check(st.is_ok(), st.message.c_str());
    st = ops.quantize_weight_rows(d_w_bf16 + static_cast<size_t>(half) * K,
                                  weights, half, N - half, nullptr);
    check(st.is_ok(), st.message.c_str());
  } else {
    auto st = ops.quantize_weight_rows(d_w_bf16, weights, 0, N, nullptr);
    check(st.is_ok(), st.message.c_str());
  }

  auto x_act = ops.bind_act(d_x_q, d_x_s);
  auto st = ops.quantize_act(d_x_bf16, x_act, M, K, nullptr);
  check(st.is_ok(), st.message.c_str());

  LinearWorkspace ws{d_splitk, sk_elems};
  st = ops.launch_linear(x_act, d_out, d_res, M, weights, &ws, nullptr);
  check(st.is_ok(), st.message.c_str());
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> h_out(static_cast<size_t>(M) * N);
  EDGENG_CUDA_ABORT(cudaMemcpy(h_out.data(), d_out,
                               h_out.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToHost));

  double dot_fp32 = 0.0, nr_fp32 = 0.0, ng_fp32 = 0.0;
  for (int32_t m = 0; m < M; ++m) {
    for (int32_t n = 0; n < N; ++n) {
      float acc_f = 0.0f;
      for (int32_t k = 0; k < K; ++k) {
        acc_f += __bfloat162float(h_x_bf16[m * K + k]) *
                 __bfloat162float(h_w_bf16[n * K + k]);
      }
      if (with_bias)
        acc_f += __bfloat162float(h_bias[n]);
      if (with_residual)
        acc_f += __bfloat162float(h_res[m * N + n]);
      const float got = __bfloat162float(h_out[m * N + n]);
      dot_fp32 += static_cast<double>(acc_f) * got;
      nr_fp32 += static_cast<double>(acc_f) * acc_f;
      ng_fp32 += static_cast<double>(got) * got;
    }
  }
  const double cos_fp32 =
      dot_fp32 / (std::sqrt(nr_fp32) * std::sqrt(ng_fp32) + 1e-12);
  std::printf("[PASS] %-28s | cos_vs_fp32=%.6f\n", name, cos_fp32);
  check(cos_fp32 >= 0.9995, "Linear cosine vs FP32 below threshold!");

  cudaFree(d_x_bf16);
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

template <typename BackendT>
void test_inplace_residual_and_row_slice(const BackendT &ops) {
  constexpr int32_t M = 37;
  constexpr int32_t N = 512;
  constexpr int32_t K = 256;
  constexpr int32_t kSlice = 128;

  std::mt19937 rng(991);
  std::normal_distribution<float> dist(0.0f, 0.3f);
  std::vector<__nv_bfloat16> h_x(M * K), h_w(N * K), h_c0(M * N);
  for (auto &v : h_x)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_w)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_c0)
    v = __float2bfloat16(dist(rng));

  __nv_bfloat16 *d_x = nullptr, *d_w = nullptr, *d_c = nullptr,
                *d_slice_out = nullptr;
  void *d_xq = nullptr, *d_xs = nullptr, *d_wq = nullptr, *d_ws = nullptr;
  const auto w_fp = ops.weight_footprint(N, K);
  EDGENG_CUDA_ABORT(cudaMalloc(&d_x, h_x.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_w, h_w.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_c, h_c0.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_slice_out, M * kSlice * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_xq, ops.act_data_bytes(M, K)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_xs, ops.act_scale_bytes(M, K)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_wq, w_fp.data_bytes));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_ws, w_fp.scale_bytes));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_c, h_c0.data(), h_c0.size() * 2, cudaMemcpyHostToDevice));

  auto w = ops.bind_weight(N, K, d_wq, d_ws);
  auto xq = ops.bind_act(d_xq, d_xs);
  check(ops.quantize_weight_rows(d_w, w, 0, N, nullptr).is_ok(), "quantize w");
  check(ops.quantize_act(d_x, xq, M, K, nullptr).is_ok(), "quantize x");
  // Exercise in-place residual_add == out_bf16.
  check(ops.launch_linear(xq, d_c, d_c, M, w, nullptr, nullptr).is_ok(),
        "in-place residual linear");

  typename BackendT::LinearWeight w_slice{};
  check(ops.slice_weight_rows(w, 128, kSlice, w_slice).is_ok(),
        "slice_weight_rows");
  check(
      ops.launch_linear(xq, d_slice_out, nullptr, M, w_slice, nullptr, nullptr)
          .is_ok(),
      "launch sliced linear");
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> h_c(M * N), h_slice(M * kSlice);
  EDGENG_CUDA_ABORT(
      cudaMemcpy(h_c.data(), d_c, h_c.size() * 2, cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(h_slice.data(), d_slice_out, h_slice.size() * 2,
                               cudaMemcpyDeviceToHost));

  double dot_c = 0, nr_c = 0, ng_c = 0;
  double dot_s = 0, nr_s = 0, ng_s = 0;
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float ref = __bfloat162float(h_c0[m * N + n]);
      float mm = 0.0f;
      for (int k = 0; k < K; ++k)
        mm +=
            __bfloat162float(h_x[m * K + k]) * __bfloat162float(h_w[n * K + k]);
      ref += mm;
      const float got = __bfloat162float(h_c[m * N + n]);
      if (n >= 128 && n < 128 + kSlice) {
        const float gs = __bfloat162float(h_slice[m * kSlice + (n - 128)]);
        dot_s += static_cast<double>(mm) * gs;
        nr_s += static_cast<double>(mm) * mm;
        ng_s += static_cast<double>(gs) * gs;
      }
      dot_c += static_cast<double>(ref) * got;
      nr_c += static_cast<double>(ref) * ref;
      ng_c += static_cast<double>(got) * got;
    }
  }
  const double cos_c = dot_c / (std::sqrt(nr_c) * std::sqrt(ng_c) + 1e-12);
  const double cos_s = dot_s / (std::sqrt(nr_s) * std::sqrt(ng_s) + 1e-12);
  std::printf(
      "[PASS] InPlaceResidual + RowSlice | cos_add=%.6f cos_slice=%.6f\n",
      cos_c, cos_s);
  check(cos_c >= 0.9995 && cos_s >= 0.9995,
        "InPlaceResidual/RowSlice mismatch");

  cudaFree(d_x);
  cudaFree(d_w);
  cudaFree(d_c);
  cudaFree(d_slice_out);
  cudaFree(d_xq);
  cudaFree(d_xs);
  cudaFree(d_wq);
  cudaFree(d_ws);
}

template <typename BackendT> edgeng::Status run_all(const BackendT &ops) {
  std::printf("Dispatched kernel backend: %s (sm_%d)\n", ops.arch_name(),
              ops.sm_arch());

  test_fused_rmsnorm_quant(ops, 8, 2048, false, 1.0f);
  test_fused_rmsnorm_quant(ops, 8, 2048, true, 1.0f);
  test_fused_rmsnorm_quant(ops, 4, 8192, false, 0.0f);
  test_fused_rmsnorm_quant(ops, 4, 8192, true, 1.0f);

  test_linear_case(ops, "GEMV M=1 N=2048 K=2048", 1, 2048, 2048, false, false);
  test_linear_case(ops, "GEMV M=6 N=6176 K=2048+res", 6, 6176, 2048, true,
                   true);
  test_linear_case(ops, "ShortK M=6 N=8192 K=256", 6, 8192, 256, true, true);
  test_linear_case(ops, "ShortK M=6 N=1024 K=256", 6, 1024, 256, true, true);
  test_linear_case(ops, "ShortK M=1 N=8192 K=256", 1, 8192, 256, false, false);
  test_linear_case(ops, "ShortK M=5 N=8192 K=256", 5, 8192, 256, true, false);
  test_linear_case(ops, "ShortK M=8 N=8192 K=256", 8, 8192, 256, false, true);
  test_linear_case(ops, "LongK M=1 N=256 K=8192", 1, 256, 8192, false, false);
  test_linear_case(ops, "LongK M=6 N=256 K=8192", 6, 256, 8192, true, true);
  test_linear_case(ops, "LongK M=8 N=256 K=8192", 8, 256, 8192, false, true);
  test_linear_case(ops, "SplitK M=6 N=256 K=4160", 6, 256, 4160, true, false);
  test_linear_case(ops, "GEMV M=3 N=2048 K=1088", 3, 2048, 1088, true, false);

  test_linear_case(ops, "MMA_32x32 M=512 N=256 K=8192", 512, 256, 8192, false,
                   false);
  test_linear_case(ops, "MMA_32x32 M=137 N=256 K=4096+b", 137, 256, 4096, true,
                   true);
  test_linear_case(ops, "MMA_BM64 M=37 N=512 K=2048", 37, 512, 2048, true,
                   false);
  test_linear_case(ops, "MMA_BM128 M=195 N=512 K=1024", 195, 512, 1024, false,
                   true);

  test_inplace_residual_and_row_slice(ops);
  std::printf("test_linear ALL PASSED\n");
  return edgeng::Status::ok();
}

} // namespace

int main() {
  auto st = dispatch_current_device_arch(
      [](const auto &ops) { return run_all(ops); });
  check(st.is_ok(), st.message.c_str());
  return 0;
}
