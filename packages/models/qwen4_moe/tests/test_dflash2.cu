#include "edgeng/models/qwen4_moe/arch_dispatch.h"
#include "edgeng/models/qwen4_moe/qwen4_ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using edgeng::kernels::kTp2TopK;
using edgeng::kernels::LocalTopKPacket;
using namespace edgeng::models::qwen4_moe;

#define CHECK_CUDA(x)                                                          \
  do {                                                                         \
    cudaError_t err__ = (x);                                                   \
    if (err__ != cudaSuccess) {                                                \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,       \
                   cudaGetErrorString(err__));                                 \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

#define CHECK_OK(st)                                                           \
  do {                                                                         \
    auto s__ = (st);                                                           \
    if (!s__.is_ok()) {                                                        \
      std::fprintf(stderr, "Status error %s:%d: %s\n", __FILE__, __LINE__,     \
                   s__.message.c_str());                                       \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

namespace {

__nv_bfloat16 f2bf(float x) { return __float2bfloat16(x); }
float bf2f(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename KernelsT, typename Qwen4T>
void test_grouped_conv(const KernelsT &kops, const Qwen4T &qops) {
  constexpr int32_t B = 2;
  constexpr int32_t kBlock = 8;
  constexpr int32_t T = B * kBlock;
  constexpr int32_t H = 2048;
  constexpr int32_t kTaps = 2;
  constexpr int32_t kGroup = 16;
  constexpr int32_t kGroups = H / kGroup;
  constexpr float kEps = 1e-6f;

  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 0.5f);

  std::vector<__nv_bfloat16> h_x(T * H), h_res(T * H), h_norm_w(H);
  std::vector<__nv_bfloat16> h_base(2 * kTaps * H);
  std::vector<__nv_bfloat16> h_delta(T * 2 * kTaps * kGroups);
  for (auto &v : h_x)
    v = f2bf(dist(rng));
  for (auto &v : h_res)
    v = f2bf(dist(rng));
  for (auto &v : h_norm_w)
    v = f2bf(1.0f + 0.1f * dist(rng));
  for (auto &v : h_base)
    v = f2bf(dist(rng));
  for (auto &v : h_delta)
    v = f2bf(0.2f * dist(rng));

  // Reference: side=0 plain, and side=1 fused residual+RMSNorm.
  std::vector<float> ref0(T * H, 0.0f);
  for (int32_t t = 0; t < T; ++t) {
    const int32_t pos = t % kBlock;
    for (int32_t c = 0; c < H; ++c) {
      const int32_t g = c / kGroup;
      float acc =
          (bf2f(h_base[c]) + bf2f(h_delta[(t * 2 + 0) * kTaps * kGroups + g])) *
          bf2f(h_x[t * H + c]);
      if (pos >= 1) {
        acc += (bf2f(h_base[H + c]) +
                bf2f(h_delta[(t * 2 + 0) * kTaps * kGroups + kGroups + g])) *
               bf2f(h_x[(t - 1) * H + c]);
      }
      ref0[t * H + c] = bf2f(f2bf(acc));
    }
  }

  std::vector<float> ref1_res(T * H, 0.0f), ref1_norm(T * H, 0.0f);
  for (int32_t t = 0; t < T; ++t) {
    const int32_t pos = t % kBlock;
    double sq = 0.0;
    for (int32_t c = 0; c < H; ++c) {
      const int32_t g = c / kGroup;
      const int32_t side = 1;
      float acc = (bf2f(h_base[side * kTaps * H + c]) +
                   bf2f(h_delta[(t * 2 + side) * kTaps * kGroups + g])) *
                  bf2f(h_x[t * H + c]);
      if (pos >= 1) {
        acc += (bf2f(h_base[(side * kTaps + 1) * H + c]) +
                bf2f(h_delta[(t * 2 + side) * kTaps * kGroups + kGroups + g])) *
               bf2f(h_x[(t - 1) * H + c]);
      }
      float conv_bf = bf2f(f2bf(acc));
      float r = bf2f(f2bf(conv_bf + bf2f(h_res[t * H + c])));
      ref1_res[t * H + c] = r;
      sq += static_cast<double>(r) * static_cast<double>(r);
    }
    float inv_rms = static_cast<float>(1.0 / std::sqrt(sq / H + kEps));
    for (int32_t c = 0; c < H; ++c) {
      ref1_norm[t * H + c] =
          bf2f(f2bf(ref1_res[t * H + c] * inv_rms * bf2f(h_norm_w[c])));
    }
  }

  __nv_bfloat16 *d_x, *d_res, *d_nw, *d_base, *d_delta, *d_out;
  void *d_q = nullptr, *d_sc = nullptr;
  CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_res, h_res.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_nw, h_norm_w.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_base, h_base.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_delta, h_delta.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_out, h_x.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_q, kops.act_data_bytes(T, H)));
  CHECK_CUDA(cudaMalloc(&d_sc, kops.act_scale_bytes(T, H)));

  CHECK_CUDA(
      cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_res, h_res.data(), h_res.size() * 2,
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_nw, h_norm_w.data(), h_norm_w.size() * 2,
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_base, h_base.data(), h_base.size() * 2,
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_delta, h_delta.data(), h_delta.size() * 2,
                        cudaMemcpyHostToDevice));

  CHECK_OK(
      qops.launch_dflash2_grouped_conv({.x = d_x,
                                        .delta_all = d_delta,
                                        .base_kernel = d_base,
                                        .side = 0,
                                        .num_tokens = T,
                                        .hidden_size = H,
                                        .block_size = kBlock,
                                        .taps = kTaps,
                                        .group_size = kGroup,
                                        .eps = kEps,
                                        .out_bf16 = d_out,
                                        .out_quant = kops.bind_act(d_q, d_sc)},
                                       0));
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> got0(T * H);
  CHECK_CUDA(
      cudaMemcpy(got0.data(), d_out, got0.size() * 2, cudaMemcpyDeviceToHost));
  float max_err0 = 0.0f;
  for (size_t i = 0; i < got0.size(); ++i) {
    max_err0 = std::max(max_err0, std::fabs(bf2f(got0[i]) - ref0[i]));
  }

  CHECK_OK(qops.launch_dflash2_grouped_conv({.x = d_x,
                                             .delta_all = d_delta,
                                             .base_kernel = d_base,
                                             .side = 1,
                                             .num_tokens = T,
                                             .hidden_size = H,
                                             .block_size = kBlock,
                                             .taps = kTaps,
                                             .group_size = kGroup,
                                             .residual_inout = d_res,
                                             .norm_w = d_nw,
                                             .eps = kEps,
                                             .out_bf16 = d_out},
                                            0));
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> got1_norm(T * H), got1_res(T * H);
  CHECK_CUDA(cudaMemcpy(got1_norm.data(), d_out, got1_norm.size() * 2,
                        cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(got1_res.data(), d_res, got1_res.size() * 2,
                        cudaMemcpyDeviceToHost));
  float max_err1_res = 0.0f, max_err1_norm = 0.0f;
  for (size_t i = 0; i < got1_norm.size(); ++i) {
    max_err1_res =
        std::max(max_err1_res, std::fabs(bf2f(got1_res[i]) - ref1_res[i]));
    max_err1_norm =
        std::max(max_err1_norm, std::fabs(bf2f(got1_norm[i]) - ref1_norm[i]));
  }

  std::printf("[PASS] grouped_conv: side0_max_err=%.6f side1_res_err=%.6f "
              "side1_norm_err=%.6f\n",
              max_err0, max_err1_res, max_err1_norm);
  if (max_err0 > 1e-2f || max_err1_res > 1e-2f || max_err1_norm > 2e-2f) {
    std::fprintf(stderr, "grouped_conv error exceeded tolerance!\n");
    std::exit(1);
  }

  cudaFree(d_x);
  cudaFree(d_res);
  cudaFree(d_nw);
  cudaFree(d_base);
  cudaFree(d_delta);
  cudaFree(d_out);
  cudaFree(d_q);
  cudaFree(d_sc);
}

template <typename Qwen4T>
void test_sliding_attn_with_ring_wrap(const Qwen4T &qops) {
  constexpr int32_t B = 2;
  constexpr int32_t kBlock = 8;
  constexpr int32_t kHq = 8;
  constexpr int32_t kHkv = 1;
  constexpr int32_t kD = 128;
  constexpr int32_t kWin = 2048;
  constexpr int32_t kRing = 2048;
  constexpr float kEps = 1e-6f;
  constexpr float kTheta = 10000000.0f;

  // Test both short prefix (19) and wrapped prefix (2300 > 2048)!
  const int32_t h_prefix[B] = {19, 2300};

  std::mt19937 rng(123);
  std::normal_distribution<float> dist(0.0f, 0.3f);

  std::vector<__nv_bfloat16> h_qnw(kD), h_knw(kD);
  for (int i = 0; i < kD; ++i) {
    h_qnw[i] = f2bf(1.0f + 0.1f * dist(rng));
    h_knw[i] = f2bf(1.0f + 0.1f * dist(rng));
  }

  __nv_bfloat16 *d_qnw, *d_knw;
  CHECK_CUDA(cudaMalloc(&d_qnw, kD * 2));
  CHECK_CUDA(cudaMalloc(&d_knw, kD * 2));
  CHECK_CUDA(cudaMemcpy(d_qnw, h_qnw.data(), kD * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_knw, h_knw.data(), kD * 2, cudaMemcpyHostToDevice));

  __nv_bfloat16 *d_k_rings[B], *d_v_rings[B];
  std::vector<std::vector<float>> ref_k_full(B), ref_v_full(B);

  for (int b = 0; b < B; ++b) {
    CHECK_CUDA(
        cudaMalloc(&d_k_rings[b], static_cast<size_t>(kRing) * kHkv * kD * 2));
    CHECK_CUDA(
        cudaMalloc(&d_v_rings[b], static_cast<size_t>(kRing) * kHkv * kD * 2));
    const int32_t P = h_prefix[b];
    std::vector<__nv_bfloat16> h_kv(static_cast<size_t>(P) * 2 * kHkv * kD);
    for (auto &v : h_kv)
      v = f2bf(dist(rng));

    __nv_bfloat16 *d_kv;
    CHECK_CUDA(cudaMalloc(&d_kv, h_kv.size() * 2));
    CHECK_CUDA(
        cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * 2, cudaMemcpyHostToDevice));
    CHECK_OK(launch_dflash2_context_kv_write({.kv_in = d_kv,
                                              .k_norm_w = d_knw,
                                              .k_ring = d_k_rings[b],
                                              .v_ring = d_v_rings[b],
                                              .num_tokens = P,
                                              .h_kv_l = kHkv,
                                              .head_dim = kD,
                                              .ring_cap = kRing,
                                              .pos_start_host = 0,
                                              .eps = kEps,
                                              .rope_theta = kTheta},
                                             0));
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaFree(d_kv);

    // Reference norm + NeoX RoPE for all P context tokens.
    ref_k_full[b].resize(static_cast<size_t>(P) * kD);
    ref_v_full[b].resize(static_cast<size_t>(P) * kD);
    for (int32_t p = 0; p < P; ++p) {
      double sq = 0.0;
      for (int d = 0; d < kD; ++d) {
        float kv = bf2f(h_kv[static_cast<size_t>(p) * 2 * kD + d]);
        sq += static_cast<double>(kv) * kv;
        ref_v_full[b][static_cast<size_t>(p) * kD + d] =
            bf2f(h_kv[static_cast<size_t>(p) * 2 * kD + kD + d]);
      }
      double inv_rms = 1.0 / std::sqrt(sq / kD + kEps);
      for (int i = 0; i < 64; ++i) {
        double k0 = bf2f(h_kv[static_cast<size_t>(p) * 2 * kD + i]) * inv_rms *
                    bf2f(h_qnw[0] == h_qnw[0] ? h_knw[i] : h_knw[i]);
        double k1 = bf2f(h_kv[static_cast<size_t>(p) * 2 * kD + i + 64]) *
                    inv_rms * bf2f(h_knw[i + 64]);
        double freq = std::pow(static_cast<double>(kTheta),
                               -2.0 * i / static_cast<double>(kD));
        double ang = static_cast<double>(p) * freq;
        double c = std::cos(ang), s = std::sin(ang);
        ref_k_full[b][static_cast<size_t>(p) * kD + i] =
            static_cast<float>(k0 * c - k1 * s);
        ref_k_full[b][static_cast<size_t>(p) * kD + i + 64] =
            static_cast<float>(k1 * c + k0 * s);
      }
    }
  }

  // Build draft block QKV.
  const int32_t T = B * kBlock;
  const int32_t qkv_w = (kHq + 2 * kHkv) * kD;
  std::vector<__nv_bfloat16> h_qkv(T * qkv_w);
  for (auto &v : h_qkv)
    v = f2bf(dist(rng));

  __nv_bfloat16 *d_qkv, *d_q, *d_k, *d_v, *d_out;
  int32_t *d_pref;
  __nv_bfloat16 **d_k_arr, **d_v_arr;
  CHECK_CUDA(cudaMalloc(&d_qkv, h_qkv.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_q, T * kHq * kD * 2));
  CHECK_CUDA(cudaMalloc(&d_k, T * kHkv * kD * 2));
  CHECK_CUDA(cudaMalloc(&d_v, T * kHkv * kD * 2));
  CHECK_CUDA(cudaMalloc(&d_out, T * kHq * kD * 2));
  CHECK_CUDA(cudaMalloc(&d_pref, B * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_k_arr, B * sizeof(__nv_bfloat16 *)));
  CHECK_CUDA(cudaMalloc(&d_v_arr, B * sizeof(__nv_bfloat16 *)));
  CHECK_CUDA(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2,
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_pref, h_prefix, B * sizeof(int32_t),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_k_arr, d_k_rings, B * sizeof(__nv_bfloat16 *),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_v_arr, d_v_rings, B * sizeof(__nv_bfloat16 *),
                        cudaMemcpyHostToDevice));

  DFlash2Workspace ws{};
  const size_t n_parts = static_cast<size_t>(T) * kHq * kDFlash2AttnSplits;
  CHECK_CUDA(cudaMalloc(&ws.attn_part_m, n_parts * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&ws.attn_part_l, n_parts * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&ws.attn_part_o, n_parts * kD * sizeof(float)));

  CHECK_OK(launch_dflash2_qk_norm_rope({.qkv_in = d_qkv,
                                        .q_norm_w = d_qnw,
                                        .k_norm_w = d_knw,
                                        .d_prefix_lens = d_pref,
                                        .batch_size = B,
                                        .block_size = kBlock,
                                        .h_q_l = kHq,
                                        .h_kv_l = kHkv,
                                        .head_dim = kD,
                                        .eps = kEps,
                                        .rope_theta = kTheta,
                                        .q_out = d_q,
                                        .k_out = d_k,
                                        .v_out = d_v},
                                       0));
  CHECK_OK(qops.launch_dflash2_sliding_attn({.q_blk = d_q,
                                             .k_blk = d_k,
                                             .v_blk = d_v,
                                             .d_k_rings = d_k_arr,
                                             .d_v_rings = d_v_arr,
                                             .d_prefix_lens = d_pref,
                                             .batch_size = B,
                                             .block_size = kBlock,
                                             .h_q_l = kHq,
                                             .h_kv_l = kHkv,
                                             .head_dim = kD,
                                             .window_size = kWin,
                                             .ring_cap = kRing,
                                             .ws = &ws,
                                             .attn_out = d_out},
                                            0));
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> got_q(T * kHq * kD), got_k(T * kHkv * kD),
      got_v(T * kHkv * kD), got_out(T * kHq * kD);
  CHECK_CUDA(
      cudaMemcpy(got_q.data(), d_q, got_q.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(
      cudaMemcpy(got_k.data(), d_k, got_k.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(
      cudaMemcpy(got_v.data(), d_v, got_v.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(got_out.data(), d_out, got_out.size() * 2,
                        cudaMemcpyDeviceToHost));

  // FP64 reference sliding-window causal attention.
  float max_err = 0.0f;
  const double scale = 1.0 / std::sqrt(static_cast<double>(kD));
  for (int b = 0; b < B; ++b) {
    const int32_t P = h_prefix[b];
    for (int j = 0; j < kBlock; ++j) {
      const int32_t row = b * kBlock + j;
      const int32_t pos_q = P + j;
      const int32_t p_min = std::max(0, pos_q - (kWin - 1));
      for (int h = 0; h < kHq; ++h) {
        const __nv_bfloat16 *q_ptr = &got_q[(row * kHq + h) * kD];
        std::vector<double> scores;
        std::vector<const float *> ctx_vs;
        std::vector<int32_t> blk_us;
        double m = -1e300;
        for (int32_t p = p_min; p < P; ++p) {
          double dot = 0.0;
          for (int d = 0; d < kD; ++d) {
            dot +=
                bf2f(q_ptr[d]) * ref_k_full[b][static_cast<size_t>(p) * kD + d];
          }
          double s = dot * scale;
          m = std::max(m, s);
          scores.push_back(s);
          ctx_vs.push_back(&ref_v_full[b][static_cast<size_t>(p) * kD]);
        }
        for (int u = 0; u <= j; ++u) {
          const int32_t urow = b * kBlock + u;
          double dot = 0.0;
          for (int d = 0; d < kD; ++d) {
            dot += bf2f(q_ptr[d]) * bf2f(got_k[urow * kD + d]);
          }
          double s = dot * scale;
          m = std::max(m, s);
          scores.push_back(s);
          blk_us.push_back(urow);
        }
        double sum_e = 0.0;
        std::vector<double> acc(kD, 0.0);
        size_t idx = 0;
        for (const float *vp : ctx_vs) {
          double w = std::exp(scores[idx++] - m);
          sum_e += w;
          for (int d = 0; d < kD; ++d)
            acc[d] += w * vp[d];
        }
        for (int32_t urow : blk_us) {
          double w = std::exp(scores[idx++] - m);
          sum_e += w;
          for (int d = 0; d < kD; ++d)
            acc[d] += w * bf2f(got_v[urow * kD + d]);
        }
        for (int d = 0; d < kD; ++d) {
          float ref = static_cast<float>(acc[d] / sum_e);
          float got = bf2f(got_out[(row * kHq + h) * kD + d]);
          max_err = std::max(max_err, std::fabs(got - ref));
        }
      }
    }
  }

  std::printf("[PASS] sliding_attn (P=19 & wrapped P=2300): max_err=%.6f\n",
              max_err);
  if (max_err > 1.5e-2f) {
    std::fprintf(stderr, "sliding_attn error exceeded tolerance!\n");
    std::exit(1);
  }

  for (int b = 0; b < B; ++b) {
    cudaFree(d_k_rings[b]);
    cudaFree(d_v_rings[b]);
  }
  cudaFree(ws.attn_part_m);
  cudaFree(ws.attn_part_l);
  cudaFree(ws.attn_part_o);
  cudaFree(d_qnw);
  cudaFree(d_knw);
  cudaFree(d_qkv);
  cudaFree(d_q);
  cudaFree(d_k);
  cudaFree(d_v);
  cudaFree(d_out);
  cudaFree(d_pref);
  cudaFree(d_k_arr);
  cudaFree(d_v_arr);
}

void test_selector_host_uva() {
  constexpr int32_t B = 2;
  constexpr int32_t kGamma = 7;
  constexpr int32_t kRank = 256;
  constexpr int32_t kTopK = 16;
  constexpr int32_t kV = 4096;

  std::mt19937 rng(777);
  std::normal_distribution<float> dist(0.0f, 0.25f);
  std::uniform_int_distribution<int32_t> id_dist(0, kV - 1);

  // Allocate pinned Host UVA codebooks to verify zero-VRAM PCIe gather path!
  __nv_bfloat16 *h_pred = nullptr, *h_succ = nullptr;
  CHECK_CUDA(cudaHostAlloc(&h_pred, static_cast<size_t>(kV) * kRank * 2,
                           cudaHostAllocMapped));
  CHECK_CUDA(cudaHostAlloc(&h_succ, static_cast<size_t>(kV) * kRank * 2,
                           cudaHostAllocMapped));
  for (int32_t i = 0; i < kV * kRank; ++i) {
    h_pred[i] = f2bf(dist(rng));
    h_succ[i] = f2bf(dist(rng));
  }
  __nv_bfloat16 *d_pred_uva = nullptr, *d_succ_uva = nullptr;
  CHECK_CUDA(cudaHostGetDevicePointer(&d_pred_uva, h_pred, 0));
  CHECK_CUDA(cudaHostGetDevicePointer(&d_succ_uva, h_succ, 0));

  std::vector<LocalTopKPacket> h_p0(B * kGamma), h_p1(B * kGamma);
  std::vector<__nv_bfloat16> h_hsel(B * kGamma * kRank);
  std::vector<int32_t> h_anchor = {42, 1337};
  std::vector<float> h_u(B * kGamma, 0.37f);

  for (auto &v : h_hsel)
    v = f2bf(dist(rng));
  for (int r = 0; r < B * kGamma; ++r) {
    for (int k = 0; k < kTp2TopK; ++k) {
      h_p0[r].topk_logits[k] = 5.0f - 0.17f * k + 0.02f * (r % 3);
      h_p0[r].topk_ids[k] = (r * 37 + k * 7) % (kV / 2);
      h_p1[r].topk_logits[k] = 4.95f - 0.16f * k + 0.03f * (r % 5);
      h_p1[r].topk_ids[k] = kV / 2 + ((r * 29 + k * 11) % (kV / 2));
    }
    h_p0[r].max_logit = h_p0[r].topk_logits[0];
    h_p1[r].max_logit = h_p1[r].topk_logits[0];
    h_p0[r].log_sum_exp = 7.0f;
    h_p1[r].log_sum_exp = 7.0f;
  }

  // CPU Reference merge + edge scoring + greedy walk.
  std::vector<int32_t> ref_toks(B * kGamma);
  for (int b = 0; b < B; ++b) {
    std::vector<std::vector<int32_t>> cids(kGamma, std::vector<int32_t>(kTopK));
    std::vector<std::vector<float>> uvals(kGamma, std::vector<float>(kTopK));
    for (int e = 0; e < kGamma; ++e) {
      int r = b * kGamma + e;
      std::vector<std::pair<float, int32_t>> all;
      for (int k = 0; k < kTp2TopK; ++k) {
        all.push_back({h_p0[r].topk_logits[k], h_p0[r].topk_ids[k]});
        all.push_back({h_p1[r].topk_logits[k], h_p1[r].topk_ids[k]});
      }
      std::sort(all.begin(), all.end(), [](auto a, auto b_) {
        return a.first > b_.first ||
               (a.first == b_.first && a.second < b_.second);
      });
      for (int k = 0; k < kTopK; ++k) {
        uvals[e][k] = all[k].first;
        cids[e][k] = all[k].second;
      }
    }
    int prev = 0;
    for (int e = 0; e < kGamma; ++e) {
      int r = b * kGamma + e;
      int pid = (e == 0) ? h_anchor[b] : cids[e - 1][prev];
      float best_s = -1e30f;
      int best_c = 0;
      for (int c = 0; c < kTopK; ++c) {
        int cid = cids[e][c];
        float dot = 0.0f;
        for (int d = 0; d < kRank; ++d) {
          float av = bf2f(h_pred[pid * kRank + d]);
          float hv = bf2f(h_hsel[r * kRank + d]);
          float bv = bf2f(h_succ[cid * kRank + d]);
          dot += (av * hv) * bv;
        }
        float sc = uvals[e][c] + dot;
        if (sc > best_s) {
          best_s = sc;
          best_c = c;
        }
      }
      ref_toks[r] = cids[e][best_c];
      prev = best_c;
    }
  }

  LocalTopKPacket *d_p0, *d_p1;
  __nv_bfloat16 *d_hsel;
  int32_t *d_anchor, *d_out_toks;
  float *d_u, *d_out_probs;
  DFlash2Workspace ws{};
  CHECK_CUDA(cudaMalloc(&d_p0, h_p0.size() * sizeof(LocalTopKPacket)));
  CHECK_CUDA(cudaMalloc(&d_p1, h_p1.size() * sizeof(LocalTopKPacket)));
  CHECK_CUDA(cudaMalloc(&d_hsel, h_hsel.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_anchor, B * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_u, B * kGamma * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_out_toks, B * kGamma * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_out_probs, B * kGamma * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&ws.cand_ids, B * kGamma * kTopK * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&ws.unary_logits, B * kGamma * kTopK * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&ws.q_rows, B * kGamma * kTopK * sizeof(float)));
  CHECK_CUDA(
      cudaMalloc(&ws.edge_scores, B * kGamma * kTopK * kTopK * sizeof(float)));
  float *d_temps = nullptr;
  CHECK_CUDA(cudaMalloc(&d_temps, B * sizeof(float)));

  CHECK_CUDA(cudaMemcpy(d_p0, h_p0.data(),
                        h_p0.size() * sizeof(LocalTopKPacket),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_p1, h_p1.data(),
                        h_p1.size() * sizeof(LocalTopKPacket),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_hsel, h_hsel.data(), h_hsel.size() * 2,
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_anchor, h_anchor.data(), B * sizeof(int32_t),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_u, h_u.data(), B * kGamma * sizeof(float),
                        cudaMemcpyHostToDevice));

  // 1. Greedy check (exact match!)
  CHECK_OK(launch_dflash2_selector_merge_score_walk(
      {.pkt_rank0 = d_p0,
       .pkt_rank1 = d_p1,
       .h_sel = d_hsel,
       .d_anchor_tokens = d_anchor,
       .predecessor_codebook = d_pred_uva,
       .successor_codebook = d_succ_uva,
       .d_rand_u = d_u,
       .batch_size = B,
       .gamma = kGamma,
       .selector_rank = kRank,
       .top_k = kTopK,
       .output_multiplier = 1.0f,
       .temperature = 0.0f,
       .ws = &ws,
       .draft_tokens_out = d_out_toks,
       .draft_probs_out = d_out_probs},
      0));
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<int32_t> got_toks(B * kGamma);
  std::vector<float> got_probs(B * kGamma);
  CHECK_CUDA(cudaMemcpy(got_toks.data(), d_out_toks,
                        got_toks.size() * sizeof(int32_t),
                        cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(got_probs.data(), d_out_probs,
                        got_probs.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));

  for (int i = 0; i < B * kGamma; ++i) {
    if (got_toks[i] != ref_toks[i] || std::fabs(got_probs[i] - 1.0f) > 1e-6f) {
      std::fprintf(stderr,
                   "selector greedy mismatch at %d: got=%d (p=%.4f) ref=%d\n",
                   i, got_toks[i], got_probs[i], ref_toks[i]);
      std::exit(1);
    }
  }

  // 2. Stochastic check (valid probs in (0, 1] and q_rows sum to 1.0)
  CHECK_OK(launch_dflash2_selector_merge_score_walk(
      {.pkt_rank0 = d_p0,
       .pkt_rank1 = d_p1,
       .h_sel = d_hsel,
       .d_anchor_tokens = d_anchor,
       .predecessor_codebook = d_pred_uva,
       .successor_codebook = d_succ_uva,
       .d_rand_u = d_u,
       .batch_size = B,
       .gamma = kGamma,
       .selector_rank = kRank,
       .top_k = kTopK,
       .output_multiplier = 1.0f,
       .temperature = 1.0f,
       .ws = &ws,
       .draft_tokens_out = d_out_toks,
       .draft_probs_out = d_out_probs},
      0));
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<float> got_q(B * kGamma * kTopK);
  std::vector<int32_t> got_cids(B * kGamma * kTopK);
  CHECK_CUDA(cudaMemcpy(got_toks.data(), d_out_toks,
                        got_toks.size() * sizeof(int32_t),
                        cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(got_probs.data(), d_out_probs,
                        got_probs.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(got_q.data(), ws.q_rows, got_q.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(got_cids.data(), ws.cand_ids,
                        got_cids.size() * sizeof(int32_t),
                        cudaMemcpyDeviceToHost));
  for (int i = 0; i < B * kGamma; ++i) {
    if (!(got_probs[i] > 0.0f && got_probs[i] <= 1.0f)) {
      std::fprintf(stderr, "selector stochastic invalid prob[%d]=%f\n", i,
                   got_probs[i]);
      std::exit(1);
    }
    float q_sum = 0.0f;
    float q_matched = -1.0f;
    for (int c = 0; c < kTopK; ++c) {
      q_sum += got_q[i * kTopK + c];
      if (got_cids[i * kTopK + c] == got_toks[i]) {
        q_matched = got_q[i * kTopK + c];
      }
    }
    if (std::fabs(q_sum - 1.0f) > 1e-4f ||
        std::fabs(q_matched - got_probs[i]) > 1e-5f) {
      std::fprintf(
          stderr, "selector q_rows mismatch at %d: sum=%f matched=%f prob=%f\n",
          i, q_sum, q_matched, got_probs[i]);
      std::exit(1);
    }
  }

  // 3. Per-batch device temperature override: b=0 greedy (0.0), b=1 T=1.0!
  float h_temps[B] = {0.0f, 1.0f};
  CHECK_CUDA(
      cudaMemcpy(d_temps, h_temps, sizeof(h_temps), cudaMemcpyHostToDevice));
  CHECK_OK(launch_dflash2_selector_merge_score_walk(
      {.pkt_rank0 = d_p0,
       .pkt_rank1 = d_p1,
       .h_sel = d_hsel,
       .d_anchor_tokens = d_anchor,
       .predecessor_codebook = d_pred_uva,
       .successor_codebook = d_succ_uva,
       .d_rand_u = d_u,
       .batch_size = B,
       .gamma = kGamma,
       .selector_rank = kRank,
       .top_k = kTopK,
       .output_multiplier = 1.0f,
       .temperature = 0.5f,
       .d_temperatures = d_temps,
       .ws = &ws,
       .draft_tokens_out = d_out_toks,
       .draft_probs_out = d_out_probs},
      0));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(got_toks.data(), d_out_toks,
                        got_toks.size() * sizeof(int32_t),
                        cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(got_probs.data(), d_out_probs,
                        got_probs.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(got_q.data(), ws.q_rows, got_q.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  for (int e = 0; e < kGamma; ++e) {
    if (got_toks[e] != ref_toks[e] || std::fabs(got_probs[e] - 1.0f) > 1e-6f) {
      std::fprintf(stderr, "mixed-temp b=0 greedy mismatch at %d\n", e);
      std::exit(1);
    }
    float q_sum = 0.0f;
    for (int c = 0; c < kTopK; ++c) {
      q_sum += got_q[(kGamma + e) * kTopK + c];
    }
    if (std::fabs(q_sum - 1.0f) > 1e-4f) {
      std::fprintf(stderr, "mixed-temp b=1 q_rows sum mismatch at %d: %f\n", e,
                   q_sum);
      std::exit(1);
    }
  }
  std::printf("[PASS] selector (Host UVA codebooks, greedy=exact, q_rows & "
              "per-batch d_temperatures ok)\n");

  cudaFree(d_temps);
  cudaFree(d_p0);
  cudaFree(d_p1);
  cudaFree(d_hsel);
  cudaFree(d_anchor);
  cudaFree(d_u);
  cudaFree(d_out_toks);
  cudaFree(d_out_probs);
  cudaFree(ws.cand_ids);
  cudaFree(ws.unary_logits);
  cudaFree(ws.q_rows);
  cudaFree(ws.edge_scores);
  cudaFreeHost(h_pred);
  cudaFreeHost(h_succ);
}

} // namespace

int main() {
  CHECK_OK(dispatch_current_device_qwen4_arch(
      [](const auto &kops, const auto &qops) {
        test_grouped_conv(kops, qops);
        test_sliding_attn_with_ring_wrap(qops);
        test_selector_host_uva();
        std::printf("ALL test_dflash2 PASSED!\n");
        return edgeng::Status::ok();
      }));
  return 0;
}
