#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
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

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return dot / (std::sqrt(na * nb) + 1e-12);
}

// Quantizes FP32 matrix [N, K] to NVFP4 (packed U8 [N, K/2], F8_E4M3 [N, K/16],
// F32 global_scale) and returns exact dequantized FP32 values for reference.
void make_nvfp4_matrix(int32_t N, int32_t K, std::mt19937 &rng,
                       std::vector<uint8_t> &raw_u8,
                       std::vector<uint8_t> &raw_s, float &gscale,
                       std::vector<float> &deq_f32) {
  std::uniform_int_distribution<int> nib_dist(0, 15);
  std::uniform_real_distribution<float> sc_dist(0.25f, 4.0f);
  gscale = 0.0025f;

  raw_u8.resize(static_cast<size_t>(N) * (K / 2));
  raw_s.resize(static_cast<size_t>(N) * (K / 16));
  deq_f32.resize(static_cast<size_t>(N) * K);

  for (int32_t r = 0; r < N; ++r) {
    for (int32_t b = 0; b < K / 16; ++b) {
      const uint8_t sb = float_to_fp8_e4m3(sc_dist(rng));
      raw_s[static_cast<size_t>(r) * (K / 16) + b] = sb;
      const float sf = fp8_e4m3_to_float(sb) * gscale;
      for (int32_t i = 0; i < 16; i += 2) {
        const uint8_t q0 = static_cast<uint8_t>(nib_dist(rng));
        const uint8_t q1 = static_cast<uint8_t>(nib_dist(rng));
        raw_u8[static_cast<size_t>(r) * (K / 2) + b * 8 + (i / 2)] =
            static_cast<uint8_t>(q0 | (q1 << 4));
        deq_f32[static_cast<size_t>(r) * K + b * 16 + i + 0] =
            fp4_e2m1_to_float(q0) * sf;
        deq_f32[static_cast<size_t>(r) * K + b * 16 + i + 1] =
            fp4_e2m1_to_float(q1) * sf;
      }
    }
  }
}

template <typename BackendT>
void test_nvfp4_linear_case(const BackendT &ops, int32_t M, int32_t N,
                            int32_t K, bool with_residual, std::mt19937 &rng) {
  std::vector<uint8_t> h_u8, h_s;
  std::vector<float> w_ref;
  float gscale = 1.0f;
  make_nvfp4_matrix(N, K, rng, h_u8, h_s, gscale, w_ref);

  std::normal_distribution<float> x_dist(0.0f, 1.0f);
  std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M) * K);
  std::vector<__nv_bfloat16> h_res(static_cast<size_t>(M) * N);
  for (auto &v : h_x)
    v = __float2bfloat16(x_dist(rng));
  for (auto &v : h_res)
    v = __float2bfloat16(x_dist(rng) * 0.5f);

  std::vector<float> ref_out(static_cast<size_t>(M) * N, 0.0f);
  for (int32_t m = 0; m < M; ++m) {
    for (int32_t n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int32_t k = 0; k < K; ++k) {
        acc += static_cast<double>(__bfloat162float(h_x[m * K + k])) *
               static_cast<double>(w_ref[static_cast<size_t>(n) * K + k]);
      }
      if (with_residual) {
        acc += static_cast<double>(__bfloat162float(h_res[m * N + n]));
      }
      ref_out[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
    }
  }

  edgeng::DeviceBuffer<__nv_bfloat16> d_x, d_res, d_out;
  edgeng::DeviceBuffer<uint8_t> d_raw_u8, d_raw_s, d_w_u8, d_w_s;
  edgeng::DeviceBuffer<uint8_t> d_xq, d_xs;

  const auto fp = ops.nvfp4_weight_footprint(N, K);
  check(d_x.allocate(0, h_x.size()).is_ok(), "alloc d_x");
  check(d_res.allocate(0, h_res.size()).is_ok(), "alloc d_res");
  check(d_out.allocate(0, static_cast<size_t>(M) * N).is_ok(), "alloc d_out");
  check(d_raw_u8.allocate(0, h_u8.size()).is_ok(), "alloc d_raw_u8");
  check(d_raw_s.allocate(0, h_s.size()).is_ok(), "alloc d_raw_s");
  check(d_w_u8.allocate(0, fp.data_bytes).is_ok(), "alloc d_w_u8");
  check(d_w_s.allocate(0, fp.scale_bytes).is_ok(), "alloc d_w_s");
  check(d_xq.allocate(0, ops.act_data_bytes(M, K)).is_ok(), "alloc d_xq");
  check(d_xs.allocate(0, ops.act_scale_bytes(M, K)).is_ok(), "alloc d_xs");

  EDGENG_CUDA_ABORT(cudaMemcpy(d_x.data(), h_x.data(),
                               h_x.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_res.data(), h_res.data(),
                               h_res.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_raw_u8.data(), h_u8.data(), h_u8.size(),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_raw_s.data(), h_s.data(), h_s.size(),
                               cudaMemcpyHostToDevice));

  auto w = ops.bind_nvfp4_weight(N, K, d_w_u8.data(), d_w_s.data(), gscale);
  // Test two-chunk repacking to verify row_offset handling.
  const int32_t half_n = N / 2;
  check(ops.repack_nvfp4_weight_rows(d_raw_u8.data(), d_raw_s.data(), w, 0,
                                     half_n, nullptr)
            .is_ok(),
        "repack chunk 0");
  check(ops.repack_nvfp4_weight_rows(
               d_raw_u8.data() + static_cast<size_t>(half_n) * (K / 2),
               d_raw_s.data() + static_cast<size_t>(half_n) * (K / 16), w,
               half_n, N - half_n, nullptr)
            .is_ok(),
        "repack chunk 1");

  auto xq = ops.bind_act(d_xq.data(), d_xs.data());
  check(ops.quantize_act(d_x.data(), xq, M, K, nullptr).is_ok(),
        "quantize_act");
  check(ops.launch_nvfp4_linear(xq, d_out.data(),
                                with_residual ? d_res.data() : nullptr, M, w,
                                nullptr, nullptr)
            .is_ok(),
        "launch_nvfp4_linear");
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> h_out(static_cast<size_t>(M) * N);
  EDGENG_CUDA_ABORT(cudaMemcpy(h_out.data(), d_out.data(),
                               h_out.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToHost));
  std::vector<float> got(h_out.size());
  for (size_t i = 0; i < h_out.size(); ++i)
    got[i] = __bfloat162float(h_out[i]);

  const double cos = cosine_sim(got, ref_out);
  std::printf("[PASS] Nvfp4Linear M=%3d N=%4d K=%4d res=%d : cos=%.6f\n", M, N,
              K, with_residual ? 1 : 0, cos);
  check(cos > 0.999, "Nvfp4Linear cosine similarity too low");
}

template <typename BackendT>
void test_nvfp4_gate_up_swiglu_case(const BackendT &ops, int32_t M,
                                    int32_t inter, int32_t K,
                                    std::mt19937 &rng) {
  std::vector<uint8_t> g_u8, g_s, u_u8, u_s;
  std::vector<float> g_ref, u_ref;
  float gs_g = 1.0f, gs_u = 1.0f;
  make_nvfp4_matrix(inter, K, rng, g_u8, g_s, gs_g, g_ref);
  make_nvfp4_matrix(inter, K, rng, u_u8, u_s, gs_u, u_ref);
  gs_u = 0.0031f;
  // Scale u_ref consistently with updated gs_u.
  for (float &v : u_ref)
    v *= (gs_u / 0.0025f);

  std::normal_distribution<float> x_dist(0.0f, 1.0f);
  std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M) * K);
  for (auto &v : h_x)
    v = __float2bfloat16(x_dist(rng));

  std::vector<float> ref_inter(static_cast<size_t>(M) * inter, 0.0f);
  for (int32_t m = 0; m < M; ++m) {
    for (int32_t n = 0; n < inter; ++n) {
      double g = 0.0, u = 0.0;
      for (int32_t k = 0; k < K; ++k) {
        const double xv = static_cast<double>(__bfloat162float(h_x[m * K + k]));
        g += xv * static_cast<double>(g_ref[static_cast<size_t>(n) * K + k]);
        u += xv * static_cast<double>(u_ref[static_cast<size_t>(n) * K + k]);
      }
      ref_inter[static_cast<size_t>(m) * inter + n] =
          silu_host(static_cast<float>(g)) * static_cast<float>(u);
    }
  }

  edgeng::DeviceBuffer<__nv_bfloat16> d_x, d_inter_bf16;
  edgeng::DeviceBuffer<uint8_t> d_gu8, d_gs, d_uu8, d_us, d_w, d_ws;
  edgeng::DeviceBuffer<uint8_t> d_xq, d_xs, d_oq, d_os;

  const auto fp = ops.nvfp4_weight_footprint(2 * inter, K);
  check(d_x.allocate(0, h_x.size()).is_ok(), "alloc d_x");
  check(d_inter_bf16.allocate(0, static_cast<size_t>(M) * inter).is_ok(),
        "alloc d_inter_bf16");
  check(d_gu8.allocate(0, g_u8.size()).is_ok(), "alloc d_gu8");
  check(d_gs.allocate(0, g_s.size()).is_ok(), "alloc d_gs");
  check(d_uu8.allocate(0, u_u8.size()).is_ok(), "alloc d_uu8");
  check(d_us.allocate(0, u_s.size()).is_ok(), "alloc d_us");
  check(d_w.allocate(0, fp.data_bytes).is_ok(), "alloc d_w");
  check(d_ws.allocate(0, fp.scale_bytes).is_ok(), "alloc d_ws");
  check(d_xq.allocate(0, ops.act_data_bytes(M, K)).is_ok(), "alloc d_xq");
  check(d_xs.allocate(0, ops.act_scale_bytes(M, K)).is_ok(), "alloc d_xs");
  check(d_oq.allocate(0, ops.act_data_bytes(M, inter)).is_ok(), "alloc d_oq");
  check(d_os.allocate(0, ops.act_scale_bytes(M, inter)).is_ok(), "alloc d_os");

  EDGENG_CUDA_ABORT(cudaMemcpy(d_x.data(), h_x.data(),
                               h_x.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_gu8.data(), g_u8.data(), g_u8.size(),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_gs.data(), g_s.data(), g_s.size(), cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_uu8.data(), u_u8.data(), u_u8.size(),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_us.data(), u_s.data(), u_s.size(), cudaMemcpyHostToDevice));

  auto gu =
      ops.bind_nvfp4_gate_up(inter, K, d_w.data(), d_ws.data(), gs_g, gs_u);
  check(ops.repack_nvfp4_gate_up_rows(d_gu8.data(), d_gs.data(), d_uu8.data(),
                                      d_us.data(), gu, 0, inter, nullptr)
            .is_ok(),
        "repack gate_up");

  auto xq = ops.bind_act(d_xq.data(), d_xs.data());
  auto oq = ops.bind_act(d_oq.data(), d_os.data());
  Nvfp4LinearWorkspace ws{d_inter_bf16.data(), d_inter_bf16.size(), nullptr, 0};

  check(ops.quantize_act(d_x.data(), xq, M, K, nullptr).is_ok(),
        "quantize_act");
  check(ops.launch_nvfp4_gate_up_swiglu_quant(xq, oq, M, gu, &ws, nullptr)
            .is_ok(),
        "launch_nvfp4_gate_up_swiglu_quant");
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  std::vector<int8_t> h_oq(static_cast<size_t>(M) * inter);
  std::vector<float> h_os(M);
  EDGENG_CUDA_ABORT(cudaMemcpy(h_oq.data(), d_oq.data(), h_oq.size(),
                               cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(h_os.data(), d_os.data(), h_os.size() * 4,
                               cudaMemcpyDeviceToHost));

  std::vector<float> got(static_cast<size_t>(M) * inter);
  for (int32_t m = 0; m < M; ++m) {
    for (int32_t n = 0; n < inter; ++n) {
      got[static_cast<size_t>(m) * inter + n] =
          static_cast<float>(h_oq[static_cast<size_t>(m) * inter + n]) *
          h_os[m];
    }
  }
  const double cos = cosine_sim(got, ref_inter);
  std::printf("[PASS] Nvfp4GateUpSwiGLU M=%3d inter=%4d K=%4d : cos=%.6f\n", M,
              inter, K, cos);
  check(cos > 0.998, "Nvfp4GateUpSwiGLU cosine similarity too low");
}

template <typename BackendT>
void test_fp8_weight_load_and_linear(const BackendT &ops, int32_t M, int32_t N,
                                     int32_t K, std::mt19937 &rng) {
  std::uniform_real_distribution<float> w_dist(-20.0f, 20.0f);
  std::normal_distribution<float> x_dist(0.0f, 1.0f);
  const float w_scale = 0.00097f;

  std::vector<uint8_t> h_fp8(static_cast<size_t>(N) * K);
  std::vector<float> w_ref(static_cast<size_t>(N) * K);
  for (size_t i = 0; i < h_fp8.size(); ++i) {
    const float v = w_dist(rng);
    const uint8_t sign = (v < 0.0f) ? 0x80u : 0x00u;
    const uint8_t mag = float_to_fp8_e4m3(std::fabs(v));
    const uint8_t b = static_cast<uint8_t>(sign | mag);
    h_fp8[i] = b;
    w_ref[i] = fp8_e4m3_to_float(b) * w_scale;
  }

  std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M) * K);
  for (auto &v : h_x)
    v = __float2bfloat16(x_dist(rng));

  std::vector<float> ref(static_cast<size_t>(M) * N, 0.0f);
  for (int32_t m = 0; m < M; ++m) {
    for (int32_t n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int32_t k = 0; k < K; ++k) {
        acc += static_cast<double>(__bfloat162float(h_x[m * K + k])) *
               static_cast<double>(w_ref[static_cast<size_t>(n) * K + k]);
      }
      ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
    }
  }

  edgeng::DeviceBuffer<uint8_t> d_fp8, d_w, d_ws, d_xq, d_xs;
  edgeng::DeviceBuffer<__nv_bfloat16> d_x, d_out;
  const auto fp = ops.weight_footprint(N, K);
  check(d_fp8.allocate(0, h_fp8.size()).is_ok(), "alloc d_fp8");
  check(d_w.allocate(0, fp.data_bytes).is_ok(), "alloc d_w");
  check(d_ws.allocate(0, fp.scale_bytes).is_ok(), "alloc d_ws");
  check(d_x.allocate(0, h_x.size()).is_ok(), "alloc d_x");
  check(d_out.allocate(0, static_cast<size_t>(M) * N).is_ok(), "alloc d_out");
  check(d_xq.allocate(0, ops.act_data_bytes(M, K)).is_ok(), "alloc d_xq");
  check(d_xs.allocate(0, ops.act_scale_bytes(M, K)).is_ok(), "alloc d_xs");

  EDGENG_CUDA_ABORT(cudaMemcpy(d_fp8.data(), h_fp8.data(), h_fp8.size(),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_x.data(), h_x.data(),
                               h_x.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice));

  auto w = ops.bind_weight(N, K, d_w.data(), d_ws.data());
  check(ops.quantize_fp8_weight_rows(d_fp8.data(), w_scale, w, 0, N, nullptr)
            .is_ok(),
        "quantize_fp8_weight_rows");

  auto xq = ops.bind_act(d_xq.data(), d_xs.data());
  check(ops.quantize_act(d_x.data(), xq, M, K, nullptr).is_ok(),
        "quantize_act");
  check(ops.launch_linear(xq, d_out.data(), nullptr, M, w, nullptr, nullptr)
            .is_ok(),
        "launch_linear");
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> h_out(static_cast<size_t>(M) * N);
  EDGENG_CUDA_ABORT(cudaMemcpy(h_out.data(), d_out.data(),
                               h_out.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToHost));
  std::vector<float> got(h_out.size());
  for (size_t i = 0; i < h_out.size(); ++i)
    got[i] = __bfloat162float(h_out[i]);

  const double cos = cosine_sim(got, ref);
  std::printf("[PASS] Fp8WeightLoad+Linear M=%3d N=%4d K=%4d : cos=%.6f\n", M,
              N, K, cos);
  check(cos > 0.999, "Fp8WeightLoad+Linear cosine similarity too low");
}

template <typename BackendT>
void test_nvfp4_swiglu_mlp_case(const BackendT &ops, int32_t M, int32_t inter,
                                int32_t H, std::mt19937 &rng) {
  std::vector<uint8_t> g_u8, g_s, u_u8, u_s, d_u8, d_s;
  std::vector<float> g_ref, u_ref, d_ref;
  float g_gs = 1.0f, u_gs = 1.0f, d_gs = 1.0f;
  make_nvfp4_matrix(inter, H, rng, g_u8, g_s, g_gs, g_ref);
  make_nvfp4_matrix(inter, H, rng, u_u8, u_s, u_gs, u_ref);
  make_nvfp4_matrix(H, inter, rng, d_u8, d_s, d_gs, d_ref);

  std::normal_distribution<float> x_dist(0.0f, 1.0f);
  std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M) * H);
  for (auto &v : h_x)
    v = __float2bfloat16(x_dist(rng));

  std::vector<float> ref_out(static_cast<size_t>(M) * H, 0.0f);
  for (int32_t m = 0; m < M; ++m) {
    std::vector<float> mid(static_cast<size_t>(inter));
    for (int32_t n = 0; n < inter; ++n) {
      double sg = 0.0, su = 0.0;
      for (int32_t k = 0; k < H; ++k) {
        const double xv = __bfloat162float(h_x[static_cast<size_t>(m) * H + k]);
        sg += xv * g_ref[static_cast<size_t>(n) * H + k];
        su += xv * u_ref[static_cast<size_t>(n) * H + k];
      }
      mid[static_cast<size_t>(n)] =
          silu_host(static_cast<float>(sg)) * static_cast<float>(su);
    }
    for (int32_t r = 0; r < H; ++r) {
      double sd = 0.0;
      for (int32_t n = 0; n < inter; ++n) {
        sd += static_cast<double>(mid[static_cast<size_t>(n)]) *
              d_ref[static_cast<size_t>(r) * inter + n];
      }
      ref_out[static_cast<size_t>(m) * H + r] = static_cast<float>(sd);
    }
  }

  edgeng::DeviceBuffer<__nv_bfloat16> d_x, d_inter, d_out, d_out1;
  edgeng::DeviceBuffer<uint8_t> d_rg_u8, d_rg_s, d_ru_u8, d_ru_s, d_rd_u8,
      d_rd_s, d_gu_w, d_gu_s, d_dn_w, d_dn_s, d_xq, d_xs, d_iq, d_is;
  const auto fp_gu = ops.nvfp4_weight_footprint(2 * inter, H);
  const auto fp_dn = ops.nvfp4_weight_footprint(H, inter);
  check(d_x.allocate(0, h_x.size()).is_ok(), "alloc d_x");
  check(d_inter.allocate(0, static_cast<size_t>(M) * inter).is_ok(),
        "alloc d_inter");
  check(d_out.allocate(0, static_cast<size_t>(M) * H).is_ok(), "alloc d_out");
  check(d_out1.allocate(0, static_cast<size_t>(H)).is_ok(), "alloc d_out1");
  check(d_rg_u8.allocate(0, g_u8.size()).is_ok(), "alloc d_rg_u8");
  check(d_rg_s.allocate(0, g_s.size()).is_ok(), "alloc d_rg_s");
  check(d_ru_u8.allocate(0, u_u8.size()).is_ok(), "alloc d_ru_u8");
  check(d_ru_s.allocate(0, u_s.size()).is_ok(), "alloc d_ru_s");
  check(d_rd_u8.allocate(0, d_u8.size()).is_ok(), "alloc d_rd_u8");
  check(d_rd_s.allocate(0, d_s.size()).is_ok(), "alloc d_rd_s");
  check(d_gu_w.allocate(0, fp_gu.data_bytes).is_ok(), "alloc d_gu_w");
  check(d_gu_s.allocate(0, fp_gu.scale_bytes).is_ok(), "alloc d_gu_s");
  check(d_dn_w.allocate(0, fp_dn.data_bytes).is_ok(), "alloc d_dn_w");
  check(d_dn_s.allocate(0, fp_dn.scale_bytes).is_ok(), "alloc d_dn_s");
  check(d_xq.allocate(0, ops.act_data_bytes(M, H)).is_ok(), "alloc d_xq");
  check(d_xs.allocate(0, ops.act_scale_bytes(M, H)).is_ok(), "alloc d_xs");
  check(d_iq.allocate(0, ops.act_data_bytes(M, inter)).is_ok(), "alloc d_iq");
  check(d_is.allocate(0, ops.act_scale_bytes(M, inter)).is_ok(), "alloc d_is");

  EDGENG_CUDA_ABORT(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_rg_u8.data(), g_u8.data(), g_u8.size(),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_rg_s.data(), g_s.data(), g_s.size(),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_ru_u8.data(), u_u8.data(), u_u8.size(),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_ru_s.data(), u_s.data(), u_s.size(),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_rd_u8.data(), d_u8.data(), d_u8.size(),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_rd_s.data(), d_s.data(), d_s.size(),
                               cudaMemcpyHostToDevice));

  auto gu_w = ops.bind_nvfp4_gate_up(inter, H, d_gu_w.data(), d_gu_s.data(),
                                     g_gs, u_gs);
  auto dn_w =
      ops.bind_nvfp4_weight(H, inter, d_dn_w.data(), d_dn_s.data(), d_gs);
  check(ops.repack_nvfp4_gate_up_rows(d_rg_u8.data(), d_rg_s.data(),
                                      d_ru_u8.data(), d_ru_s.data(), gu_w, 0,
                                      inter, nullptr)
            .is_ok(),
        "repack gu");
  check(ops.repack_nvfp4_weight_rows(d_rd_u8.data(), d_rd_s.data(), dn_w, 0, H,
                                     nullptr)
            .is_ok(),
        "repack dn");

  auto xq = ops.bind_act(d_xq.data(), d_xs.data());
  auto iq = ops.bind_act(d_iq.data(), d_is.data());
  Nvfp4LinearWorkspace ws{};
  ws.inter_bf16 = d_inter.data();
  ws.inter_bf16_elems = static_cast<size_t>(M) * inter;

  check(ops.quantize_act(d_x.data(), xq, M, H, nullptr).is_ok(), "quant x");
  check(ops.launch_nvfp4_swiglu_mlp(xq, iq, d_out.data(), M, gu_w, dn_w, &ws,
                                    nullptr)
            .is_ok(),
        "launch_nvfp4_swiglu_mlp");

  // For M in 2..4, also verify row 0 is bit-identical to M=1!
  if (M >= 2 && M <= 4) {
    check(ops.launch_nvfp4_swiglu_mlp(xq, iq, d_out1.data(), 1, gu_w, dn_w, &ws,
                                      nullptr)
              .is_ok(),
          "launch_nvfp4_swiglu_mlp M=1 ref");
  }
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> h_out(static_cast<size_t>(M) * H);
  EDGENG_CUDA_ABORT(cudaMemcpy(h_out.data(), d_out.data(), h_out.size() * 2,
                               cudaMemcpyDeviceToHost));
  if (M >= 2 && M <= 4) {
    std::vector<__nv_bfloat16> h_out1(static_cast<size_t>(H));
    EDGENG_CUDA_ABORT(cudaMemcpy(h_out1.data(), d_out1.data(),
                                 h_out1.size() * 2, cudaMemcpyDeviceToHost));
    for (int32_t i = 0; i < H; ++i) {
      check(__bfloat16_as_ushort(h_out[i]) == __bfloat16_as_ushort(h_out1[i]),
            "Nvfp4SwiGLUMlp M=1 vs M=2..4 row 0 must be bit-identical!");
    }
  }
  std::vector<float> got(h_out.size());
  for (size_t i = 0; i < h_out.size(); ++i)
    got[i] = __bfloat162float(h_out[i]);
  const double cos = cosine_sim(got, ref_out);
  std::printf("[PASS] Nvfp4SwiGLUMlp M=%3d inter=%4d H=%4d : cos=%.6f\n", M,
              inter, H, cos);
  check(cos > 0.999, "Nvfp4SwiGLUMlp cosine similarity too low");
}

} // namespace

int main() {
  std::mt19937 rng(42);
  auto st = dispatch_current_device_arch([&](auto ops) -> edgeng::Status {
    // 1. FP8 weight loader + quantized linear
    test_fp8_weight_load_and_linear(ops, 1, 512, 1024, rng);
    test_fp8_weight_load_and_linear(ops, 4, 512, 1280, rng);
    test_fp8_weight_load_and_linear(ops, 72, 256, 1024, rng);

    // 2. Dense NVFP4 linear (small-M GEMV & large-M MMA GEMM, tail K & res)
    test_nvfp4_linear_case(ops, 1, 256, 1024, false, rng);
    test_nvfp4_linear_case(ops, 4, 512, 1536, true, rng);
    test_nvfp4_linear_case(ops, 8, 256, 1024, false, rng);
    test_nvfp4_linear_case(ops, 17, 320, 1280, true, rng);
    test_nvfp4_linear_case(ops, 96, 512, 1536, false, rng);

    // 3. Fused NVFP4 GateUp + SwiGLU + Quant (small-M & large-M)
    test_nvfp4_gate_up_swiglu_case(ops, 1, 512, 1024, rng);
    test_nvfp4_gate_up_swiglu_case(ops, 4, 512, 1536, rng);
    test_nvfp4_gate_up_swiglu_case(ops, 8, 256, 1024, rng);
    test_nvfp4_gate_up_swiglu_case(ops, 25, 384, 1280, rng);
    test_nvfp4_gate_up_swiglu_case(ops, 80, 512, 1536, rng);

    // 4. End-to-end Fused NVFP4 SwiGLU MLP (direct BF16 Down for M=1..4,
    // bit-exact!)
    test_nvfp4_swiglu_mlp_case(ops, 1, 512, 1024, rng);
    test_nvfp4_swiglu_mlp_case(ops, 4, 512, 1024, rng);
    test_nvfp4_swiglu_mlp_case(ops, 8, 512, 1024, rng);
    test_nvfp4_swiglu_mlp_case(ops, 64, 512, 1024, rng);
    return edgeng::Status::ok();
  });
  check(st.is_ok(), st.message.c_str());
  std::printf("ALL test_nvfp4_linear PASSED!\n");
  return 0;
}
