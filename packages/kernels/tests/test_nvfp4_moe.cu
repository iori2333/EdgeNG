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
#ifdef EDGENG_KERNELS_HAS_SM86
#include "arch/sm86/nvfp4_unpack.cuh"
#endif

namespace {

using namespace edgeng::kernels;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "FAILED: %s\n", msg);
    std::exit(1);
  }
}

#ifdef EDGENG_KERNELS_HAS_SM86
__global__ void test_unpack_kernel(int32_t *error_count) {
  using namespace edgeng::kernels::sm86;
  const uint32_t q16 = blockIdx.x * blockDim.x + threadIdx.x;
  if (q16 >= 65536u)
    return;
  const uint32_t packed = unpack_fp4x4_to_int8x4_x2(q16);
  for (int i = 0; i < 4; ++i) {
    const uint8_t nib = static_cast<uint8_t>((q16 >> (i * 4)) & 0xFu);
    const int8_t expected = fp4_e2m1_to_int8_x2(nib);
    const int8_t got = static_cast<int8_t>((packed >> (i * 8)) & 0xFFu);
    if (got != expected) {
      atomicAdd(error_count, 1);
    }
  }

  // Also exhaustively verify canonicalized 8-nibble unpack (0x8 -> 0x0).
  uint32_t q_lo = 0u, q_hi = 0u;
  for (int i = 0; i < 4; ++i) {
    uint32_t n0 = (q16 >> (i * 4)) & 0xFu;
    uint32_t n1 = ((q16 ^ 0x5A5Au) >> (i * 4)) & 0xFu;
    if (n0 == 0x8u)
      n0 = 0x0u;
    if (n1 == 0x8u)
      n1 = 0x0u;
    q_lo |= (n0 << (i * 4));
    q_hi |= (n1 << (i * 4));
  }
  const uint32_t w32 = q_lo | (q_hi << 16);
  uint32_t b0 = 0u, b1 = 0u;
  unpack_fp4x8_canon_to_int8x8_x2(w32, b0, b1);
  for (int i = 0; i < 4; ++i) {
    const uint8_t n0 = static_cast<uint8_t>((q_lo >> (i * 4)) & 0xFu);
    const uint8_t n1 = static_cast<uint8_t>((q_hi >> (i * 4)) & 0xFu);
    if (static_cast<int8_t>((b0 >> (i * 8)) & 0xFFu) !=
            fp4_e2m1_to_int8_x2(n0) ||
        static_cast<int8_t>((b1 >> (i * 8)) & 0xFFu) !=
            fp4_e2m1_to_int8_x2(n1)) {
      atomicAdd(error_count, 1);
    }
  }
}

void test_bit_exact_unpack() {
  int32_t *d_errs = nullptr;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_errs, sizeof(int32_t)));
  EDGENG_CUDA_ABORT(cudaMemset(d_errs, 0, sizeof(int32_t)));
  test_unpack_kernel<<<256, 256>>>(d_errs);
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());
  int32_t h_errs = 0;
  EDGENG_CUDA_ABORT(
      cudaMemcpy(&h_errs, d_errs, sizeof(int32_t), cudaMemcpyDeviceToHost));
  cudaFree(d_errs);
  check(h_errs == 0, "Bit-exact FP4->INT8 unpack failed!");
  std::printf("[PASS] Exhaustive 65536-case FP4->INT8 PTX unpack: 0 errors\n");
}
#endif

float dequant_raw_nvfp4(const uint8_t *w_u8, const uint8_t *scales,
                        float gscale, int32_t row, int32_t col, int32_t K) {
  const uint8_t byte_val =
      w_u8[static_cast<size_t>(row) * (K >> 1) + (col >> 1)];
  const uint8_t nib = (col & 1) ? ((byte_val >> 4) & 0xFu) : (byte_val & 0xFu);
  const float w = fp4_e2m1_to_float(nib);
  const float s = fp8_e4m3_to_float(
      scales[static_cast<size_t>(row) * (K >> 4) + (col >> 4)]);
  return w * s * gscale;
}

template <typename BackendT>
void run_moe_case(const BackendT &ops, const char *case_name,
                  int32_t num_experts, int32_t num_tokens, int32_t H,
                  int32_t N_inter,
                  const std::vector<std::vector<int32_t>> &expert_toks,
                  const std::vector<std::vector<float>> &expert_w,
                  Nvfp4ComputeMode mode, float min_cosine) {
  std::mt19937 rng(42);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> scale_dist(0.25f, 2.0f);
  std::normal_distribution<float> act_dist(0.0f, 0.5f);

  const size_t gu_w_per_exp = static_cast<size_t>(N_inter) * (H / 2);
  const size_t gu_s_per_exp = static_cast<size_t>(N_inter) * (H / 16);
  const size_t dn_w_per_exp = static_cast<size_t>(H) * (N_inter / 2);
  const size_t dn_s_per_exp = static_cast<size_t>(H) * (N_inter / 16);

  std::vector<uint8_t> h_raw_gate(num_experts * gu_w_per_exp);
  std::vector<uint8_t> h_raw_up(num_experts * gu_w_per_exp);
  std::vector<uint8_t> h_raw_down(num_experts * dn_w_per_exp);
  std::vector<uint8_t> h_s_gate(num_experts * gu_s_per_exp);
  std::vector<uint8_t> h_s_up(num_experts * gu_s_per_exp);
  std::vector<uint8_t> h_s_down(num_experts * dn_s_per_exp);
  std::vector<float> h_gs_gu(num_experts * 2);
  std::vector<float> h_gs_dn(num_experts);

  for (auto &v : h_raw_gate)
    v = static_cast<uint8_t>(byte_dist(rng));
  for (auto &v : h_raw_up)
    v = static_cast<uint8_t>(byte_dist(rng));
  for (auto &v : h_raw_down)
    v = static_cast<uint8_t>(byte_dist(rng));
  for (auto &v : h_s_gate)
    v = float_to_fp8_e4m3(scale_dist(rng));
  for (auto &v : h_s_up)
    v = float_to_fp8_e4m3(scale_dist(rng));
  for (auto &v : h_s_down)
    v = float_to_fp8_e4m3(scale_dist(rng));
  for (int e = 0; e < num_experts; ++e) {
    h_gs_gu[e * 2 + 0] = 0.05f;
    h_gs_gu[e * 2 + 1] = 0.05f;
    h_gs_dn[e] = 0.05f;
  }

  std::vector<__nv_bfloat16> h_x(static_cast<size_t>(num_tokens) * H);
  for (auto &v : h_x)
    v = __float2bfloat16(act_dist(rng));

  // Build expert_offsets & permuted arrays.
  std::vector<int32_t> h_offsets(num_experts + 1, 0);
  std::vector<int32_t> h_perm_toks;
  std::vector<float> h_perm_w;
  for (int e = 0; e < num_experts; ++e) {
    h_offsets[e] = static_cast<int32_t>(h_perm_toks.size());
    for (size_t i = 0; i < expert_toks[e].size(); ++i) {
      h_perm_toks.push_back(expert_toks[e][i]);
      h_perm_w.push_back(expert_w[e][i]);
    }
  }
  h_offsets[num_experts] = static_cast<int32_t>(h_perm_toks.size());
  const int32_t total_assign = static_cast<int32_t>(h_perm_toks.size());

  // CPU FP32 reference.
  std::vector<float> ref_out(static_cast<size_t>(num_tokens) * H, 0.0f);
  for (int e = 0; e < num_experts; ++e) {
    const uint8_t *g_u8 = h_raw_gate.data() + e * gu_w_per_exp;
    const uint8_t *u_u8 = h_raw_up.data() + e * gu_w_per_exp;
    const uint8_t *d_u8 = h_raw_down.data() + e * dn_w_per_exp;
    const uint8_t *g_s = h_s_gate.data() + e * gu_s_per_exp;
    const uint8_t *u_s = h_s_up.data() + e * gu_s_per_exp;
    const uint8_t *d_s = h_s_down.data() + e * dn_s_per_exp;

    for (size_t idx = 0; idx < expert_toks[e].size(); ++idx) {
      const int32_t tok = expert_toks[e][idx];
      const float rw = expert_w[e][idx];
      std::vector<float> inter(N_inter, 0.0f);
      for (int32_t n = 0; n < N_inter; ++n) {
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (int32_t k = 0; k < H; ++k) {
          const float xv = __bfloat162float(h_x[tok * H + k]);
          acc_g += xv * dequant_raw_nvfp4(g_u8, g_s, h_gs_gu[e * 2], n, k, H);
          acc_u +=
              xv * dequant_raw_nvfp4(u_u8, u_s, h_gs_gu[e * 2 + 1], n, k, H);
        }
        inter[n] = (acc_g / (1.0f + std::exp(-acc_g))) * acc_u;
      }
      for (int32_t n = 0; n < H; ++n) {
        float acc_d = 0.0f;
        for (int32_t k = 0; k < N_inter; ++k) {
          acc_d += inter[k] *
                   dequant_raw_nvfp4(d_u8, d_s, h_gs_dn[e], n, k, N_inter);
        }
        ref_out[tok * H + n] += acc_d * rw;
      }
    }
  }

  // GPU upload & repack.
  uint8_t *d_raw_gate = nullptr, *d_raw_up = nullptr, *d_raw_down = nullptr;
  uint8_t *d_s_gate = nullptr, *d_s_up = nullptr, *d_s_down = nullptr;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_raw_gate, h_raw_gate.size()));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_raw_up, h_raw_up.size()));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_raw_down, h_raw_down.size()));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_s_gate, h_s_gate.size()));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_s_up, h_s_up.size()));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_s_down, h_s_down.size()));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_raw_gate, h_raw_gate.data(), h_raw_gate.size(),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_raw_up, h_raw_up.data(), h_raw_up.size(),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_raw_down, h_raw_down.data(), h_raw_down.size(),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_s_gate, h_s_gate.data(), h_s_gate.size(),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_s_up, h_s_up.data(), h_s_up.size(), cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_s_down, h_s_down.data(), h_s_down.size(),
                               cudaMemcpyHostToDevice));

  Nvfp4MoeWeights w{};
  w.num_local_experts = num_experts;
  w.hidden_size = H;
  w.intermediate_size = N_inter;
  EDGENG_CUDA_ABORT(cudaMalloc(&w.w_gate_up, h_raw_gate.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&w.s_gate_up, h_s_gate.size() * 2));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&w.gscale_gate_up, h_gs_gu.size() * sizeof(float)));
  EDGENG_CUDA_ABORT(cudaMalloc(&w.w_down, h_raw_down.size()));
  EDGENG_CUDA_ABORT(cudaMalloc(&w.s_down, h_s_down.size()));
  EDGENG_CUDA_ABORT(cudaMalloc(&w.gscale_down, h_gs_dn.size() * sizeof(float)));
  EDGENG_CUDA_ABORT(cudaMemcpy(w.gscale_gate_up, h_gs_gu.data(),
                               h_gs_gu.size() * sizeof(float),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(w.gscale_down, h_gs_dn.data(),
                               h_gs_dn.size() * sizeof(float),
                               cudaMemcpyHostToDevice));

  auto st = ops.repack_nvfp4_gate_up(d_raw_gate, d_s_gate, d_raw_up, d_s_up,
                                     w.w_gate_up, w.s_gate_up, num_experts,
                                     N_inter, H, mode, nullptr);
  check(st.is_ok(), st.message.c_str());
  st = ops.repack_nvfp4_down(d_raw_down, d_s_down, w.w_down, w.s_down,
                             num_experts, H, N_inter, mode, nullptr);
  check(st.is_ok(), st.message.c_str());

  typename BackendT::MoeWs ws{};
  void *d_xq = nullptr, *d_xs = nullptr, *d_iq = nullptr, *d_is = nullptr;
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.expert_offsets, (num_experts + 1) * sizeof(int32_t)));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.permuted_tok_ids, total_assign * sizeof(int32_t)));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.permuted_weights, total_assign * sizeof(float)));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.schedule, sizeof(MoeScheduleMeta)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_xq, ops.act_data_bytes(num_tokens, H)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_xs, ops.act_scale_bytes(num_tokens, H)));
  ws.x_quant = ops.bind_act(d_xq, d_xs);
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.gate_up_f32_acc, static_cast<size_t>(total_assign) * 2 *
                                          N_inter * sizeof(float)));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.inter_bf16, static_cast<size_t>(total_assign) * N_inter *
                                     sizeof(__nv_bfloat16)));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&d_iq, ops.act_data_bytes(total_assign, N_inter)));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&d_is, ops.act_scale_bytes(total_assign, N_inter)));
  ws.inter_quant = ops.bind_act(d_iq, d_is);
  EDGENG_CUDA_ABORT(cudaMalloc(
      &ws.out_f32_acc, static_cast<size_t>(num_tokens) * H * sizeof(float)));

  EDGENG_CUDA_ABORT(cudaMemcpy(ws.expert_offsets, h_offsets.data(),
                               h_offsets.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(ws.permuted_tok_ids, h_perm_toks.data(),
                               h_perm_toks.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(ws.permuted_weights, h_perm_w.data(),
                               h_perm_w.size() * sizeof(float),
                               cudaMemcpyHostToDevice));

  __nv_bfloat16 *d_x = nullptr, *d_out = nullptr;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_x, static_cast<size_t>(num_tokens) * H *
                                         sizeof(__nv_bfloat16)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_out, static_cast<size_t>(num_tokens) * H *
                                           sizeof(__nv_bfloat16)));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_x, h_x.data(),
                               h_x.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice));

  st = ops.launch_nvfp4_moe_ffn(d_x, d_out, num_tokens, total_assign, w, ws,
                                mode, nullptr);
  check(st.is_ok(), st.message.c_str());
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> h_out(h_x.size());
  EDGENG_CUDA_ABORT(cudaMemcpy(h_out.data(), d_out,
                               h_out.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToHost));

  double dot = 0.0, norm_ref = 0.0, norm_got = 0.0, err_sq = 0.0;
  float max_abs = 0.0f;
  for (size_t i = 0; i < ref_out.size(); ++i) {
    const float r = ref_out[i];
    const float g = __bfloat162float(h_out[i]);
    dot += static_cast<double>(r) * g;
    norm_ref += static_cast<double>(r) * r;
    norm_got += static_cast<double>(g) * g;
    const float d = std::fabs(r - g);
    err_sq += static_cast<double>(d) * d;
    max_abs = std::max(max_abs, d);
  }
  const double cosine =
      dot / (std::sqrt(norm_ref) * std::sqrt(norm_got) + 1e-12);
  const double rel_l2 = std::sqrt(err_sq / (norm_ref + 1e-12));

  std::printf("[%-4s] %-26s | cosine=%.6f | rel_l2=%.5f | max_abs=%.4f\n",
              cosine >= min_cosine ? "PASS" : "FAIL", case_name, cosine, rel_l2,
              max_abs);
  check(cosine >= min_cosine, "MoE numerical accuracy below threshold");

  cudaFree(d_raw_gate);
  cudaFree(d_raw_up);
  cudaFree(d_raw_down);
  cudaFree(d_s_gate);
  cudaFree(d_s_up);
  cudaFree(d_s_down);
  cudaFree(w.w_gate_up);
  cudaFree(w.s_gate_up);
  cudaFree(w.gscale_gate_up);
  cudaFree(w.w_down);
  cudaFree(w.s_down);
  cudaFree(w.gscale_down);
  cudaFree(ws.expert_offsets);
  cudaFree(ws.permuted_tok_ids);
  cudaFree(ws.permuted_weights);
  cudaFree(ws.schedule);
  cudaFree(d_xq);
  cudaFree(d_xs);
  cudaFree(ws.gate_up_f32_acc);
  cudaFree(ws.inter_bf16);
  cudaFree(d_iq);
  cudaFree(d_is);
  cudaFree(ws.out_f32_acc);
  cudaFree(d_x);
  cudaFree(d_out);
}

template <typename BackendT> edgeng::Status run_all(const BackendT &ops) {
#ifdef EDGENG_KERNELS_HAS_SM86
  if constexpr (std::is_same_v<BackendT, Sm86KernelBackend>) {
    test_bit_exact_unpack();
  }
#endif

  {
    const int E = 8;
    std::vector<std::vector<int32_t>> etoks(E);
    std::vector<std::vector<float>> ew(E);
    etoks[0] = {0, 1};
    ew[0] = {0.35f, 0.25f};
    etoks[2] = {0};
    ew[2] = {0.40f};
    etoks[5] = {1};
    ew[5] = {0.45f};
    etoks[7] = {0, 1};
    ew[7] = {0.25f, 0.30f};
    run_moe_case(ops, "SplitK>1 LowBitTC", E, 2, 2048, 512, etoks, ew,
                 Nvfp4ComputeMode::NativeOrLowBitTC, 0.998f);
    run_moe_case(ops, "SplitK>1 W4A16", E, 2, 2048, 512, etoks, ew,
                 Nvfp4ComputeMode::W4A16Bf16TC, 0.9995f);
  }

  {
    const int E = 20;
    const int T = 20;
    std::vector<std::vector<int32_t>> etoks(E);
    std::vector<std::vector<float>> ew(E);
    for (int t = 0; t < 19; ++t) {
      etoks[0].push_back(t);
      ew[0].push_back(0.25f);
    }
    for (int e = 1; e < E; ++e) {
      etoks[e] = {e % T, (e + 3) % T};
      ew[e] = {0.3f, 0.2f};
    }
    run_moe_case(ops, "SplitK=1+MultiM LowBitTC", E, T, 2048, 512, etoks, ew,
                 Nvfp4ComputeMode::NativeOrLowBitTC, 0.998f);
    run_moe_case(ops, "SplitK=1+MultiM W4A16", E, T, 2048, 512, etoks, ew,
                 Nvfp4ComputeMode::W4A16Bf16TC, 0.9995f);
  }

  std::printf("test_nvfp4_moe ALL PASSED\n");
  return edgeng::Status::ok();
}

} // namespace

int main() {
  auto st = dispatch_current_device_arch(
      [](const auto &ops) { return run_all(ops); });
  check(st.is_ok(), st.message.c_str());
  return 0;
}
