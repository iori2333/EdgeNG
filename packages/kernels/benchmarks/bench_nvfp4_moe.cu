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

constexpr double kMeasuredReadOnlyGbs = 721.8;

void die_if_err(const edgeng::Status &st, const char *ctx) {
  if (!st.is_ok()) {
    std::fprintf(stderr, "ERROR [%s]: %s\n", ctx, st.message.c_str());
    std::exit(1);
  }
}

struct BenchScenario {
  const char *name;
  int32_t num_tokens;
  int32_t active_experts;
  int32_t total_assignments;
};

__global__ void fill_pseudo_random_u8(uint8_t *dst, size_t n, uint32_t seed) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t n4 = n >> 2;
  auto *dst4 = reinterpret_cast<uint32_t *>(dst);
  for (size_t i = tid; i < n4; i += stride) {
    uint32_t x = static_cast<uint32_t>(i) ^ seed;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    // Canonicalize -0.0 nibbles (0x8 -> 0x0) as done at load-time repack.
    uint32_t clean = 0u;
#pragma unroll
    for (int sh = 0; sh < 32; sh += 4) {
      uint32_t nib = (x >> sh) & 0xFu;
      if (nib == 0x8u)
        nib = 0x0u;
      clean |= (nib << sh);
    }
    dst4[i] = clean;
  }
}

__global__ void fill_pseudo_random_fp8_scales(uint8_t *dst, size_t n,
                                              uint32_t seed) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = tid; i < n; i += stride) {
    uint32_t x = static_cast<uint32_t>(i) * 2654435761u ^ seed;
    // Realistic positive normal FP8 E4M3 scales in [0x20 .. 0x57] (0.0625..14)
    dst[i] = static_cast<uint8_t>(0x20u + ((x >> 16) % 56u));
  }
}

template <typename BackendT>
void run_benchmark(const BackendT &ops, Nvfp4ComputeMode mode) {
  // Exact Qwen4-35B-A3B-NVFP4 EP2 per-GPU expert geometry.
  constexpr int32_t kNumLocalExperts = 128;
  constexpr int32_t kH = 2048;
  constexpr int32_t kNInter = 512;
  constexpr int32_t kMaxTokens = 512;
  constexpr int32_t kMaxAssign = 4096;

  // 226.5 MB total weights >> 5 MB L2 cache.
  const size_t gu_w_bytes =
      static_cast<size_t>(kNumLocalExperts) * kNInter * (kH / 2) * 2;
  const size_t gu_s_bytes =
      static_cast<size_t>(kNumLocalExperts) * kNInter * (kH / 16) * 2;
  const size_t dn_w_bytes =
      static_cast<size_t>(kNumLocalExperts) * kH * (kNInter / 2);
  const size_t dn_s_bytes =
      static_cast<size_t>(kNumLocalExperts) * kH * (kNInter / 16);

  Nvfp4MoeWeights w{};
  w.num_local_experts = kNumLocalExperts;
  w.hidden_size = kH;
  w.intermediate_size = kNInter;
  EDGENG_CUDA_ABORT(cudaMalloc(&w.w_gate_up, gu_w_bytes));
  EDGENG_CUDA_ABORT(cudaMalloc(&w.s_gate_up, gu_s_bytes));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&w.gscale_gate_up, kNumLocalExperts * 2 * sizeof(float)));
  EDGENG_CUDA_ABORT(cudaMalloc(&w.w_down, dn_w_bytes));
  EDGENG_CUDA_ABORT(cudaMalloc(&w.s_down, dn_s_bytes));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&w.gscale_down, kNumLocalExperts * sizeof(float)));

  // Fill with realistic pseudo-random bytes (honest L2/SMEM bank behavior).
  fill_pseudo_random_u8<<<256, 256>>>(static_cast<uint8_t *>(w.w_gate_up),
                                      gu_w_bytes, 0x12345678u);
  fill_pseudo_random_fp8_scales<<<256, 256>>>(
      static_cast<uint8_t *>(w.s_gate_up), gu_s_bytes, 0x23456789u);
  fill_pseudo_random_u8<<<256, 256>>>(static_cast<uint8_t *>(w.w_down),
                                      dn_w_bytes, 0x3456789au);
  fill_pseudo_random_fp8_scales<<<256, 256>>>(static_cast<uint8_t *>(w.s_down),
                                              dn_s_bytes, 0x456789abu);
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());
  std::vector<float> ones_gu(kNumLocalExperts * 2, 0.05f);
  std::vector<float> ones_dn(kNumLocalExperts, 0.05f);
  EDGENG_CUDA_ABORT(cudaMemcpy(w.gscale_gate_up, ones_gu.data(),
                               ones_gu.size() * sizeof(float),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(w.gscale_down, ones_dn.data(),
                               ones_dn.size() * sizeof(float),
                               cudaMemcpyHostToDevice));

  typename BackendT::MoeWs ws{};
  void *d_xq = nullptr, *d_xs = nullptr, *d_iq = nullptr, *d_is = nullptr;
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.expert_offsets, (kNumLocalExperts + 1) * sizeof(int32_t)));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.permuted_tok_ids, kMaxAssign * sizeof(int32_t)));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.permuted_weights, kMaxAssign * sizeof(float)));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.schedule, sizeof(MoeScheduleMeta)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_xq, ops.act_data_bytes(kMaxTokens, kH)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_xs, ops.act_scale_bytes(kMaxTokens, kH)));
  ws.x_quant = ops.bind_act(d_xq, d_xs);
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.gate_up_f32_acc, static_cast<size_t>(kMaxAssign) * 2 *
                                          kNInter * sizeof(float)));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.inter_bf16, static_cast<size_t>(kMaxAssign) * kNInter *
                                     sizeof(__nv_bfloat16)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_iq, ops.act_data_bytes(kMaxAssign, kNInter)));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&d_is, ops.act_scale_bytes(kMaxAssign, kNInter)));
  ws.inter_quant = ops.bind_act(d_iq, d_is);
  EDGENG_CUDA_ABORT(cudaMalloc(
      &ws.out_f32_acc, static_cast<size_t>(kMaxTokens) * kH * sizeof(float)));

  __nv_bfloat16 *d_x = nullptr, *d_out = nullptr;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_x, static_cast<size_t>(kMaxTokens) * kH *
                                         sizeof(__nv_bfloat16)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_out, static_cast<size_t>(kMaxTokens) * kH *
                                           sizeof(__nv_bfloat16)));
  EDGENG_CUDA_ABORT(
      cudaMemset(d_x, 0x3c, static_cast<size_t>(kMaxTokens) * kH * 2));

  // L2 cache flush buffer (32 MiB >> 5 MiB L2) to avoid L2 residency inflation.
  constexpr size_t kFlushBytes = 32ULL * 1024 * 1024;
  uint8_t *d_flush = nullptr;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_flush, kFlushBytes));

  edgeng::CudaStream stream;
  die_if_err(stream.create(0), "create stream");
  edgeng::CudaEvent start, stop;
  die_if_err(start.create(0), "event start");
  die_if_err(stop.create(0), "event stop");

  const std::vector<BenchScenario> scenarios = {
      {"K=0 Decode  (T=1,  E=4)", 1, 4, 4},
      {"K=5 Verify  (T=6,  E=18)", 6, 18, 24},
      {"K=7 Verify  (T=8,  E=23)", 8, 23, 32},
      {"Prefill     (T=512,E=128)", 512, 128, 2048},
  };

  std::printf("\n=== [%s] NVFP4 MoE Benchmark [mode=%s] ===\n", ops.arch_name(),
              mode == Nvfp4ComputeMode::NativeOrLowBitTC ? "NativeOrLowBitTC"
                                                         : "W4A16_BF16TC");
  std::printf("  %-26s | %9s | %9s | %10s | %9s | %9s\n", "Scenario",
              "Bytes(MB)", "Time(us)", "EffBW(GB/s)", "%Roofline", "EffTFLOPS");
  std::printf("  ---------------------------+-----------+-----------+---------"
              "---+-----------+----------\n");

  for (const auto &sc : scenarios) {
    // Rotate expert offsets across cold-cache sets so weights come from GDDR6X.
    // For single-graph timing we capture a graph with cold-cache stride or
    // flush L2 between timed iterations.
    std::vector<int32_t> h_offsets(kNumLocalExperts + 1, 0);
    std::vector<int32_t> h_perm_toks(sc.total_assignments);
    std::vector<float> h_perm_w(sc.total_assignments, 0.25f);

    const int32_t base_per_exp = sc.total_assignments / sc.active_experts;
    const int32_t rem = sc.total_assignments % sc.active_experts;
    int32_t cursor = 0;
    for (int32_t e = 0; e < kNumLocalExperts; ++e) {
      h_offsets[e] = cursor;
      if (e < sc.active_experts) {
        const int32_t cnt = base_per_exp + (e < rem ? 1 : 0);
        for (int32_t j = 0; j < cnt; ++j) {
          h_perm_toks[cursor++] = (e + j) % sc.num_tokens;
        }
      }
    }
    h_offsets[kNumLocalExperts] = cursor;

    EDGENG_CUDA_ABORT(cudaMemcpy(ws.expert_offsets, h_offsets.data(),
                                 h_offsets.size() * sizeof(int32_t),
                                 cudaMemcpyHostToDevice));
    EDGENG_CUDA_ABORT(cudaMemcpy(ws.permuted_tok_ids, h_perm_toks.data(),
                                 h_perm_toks.size() * sizeof(int32_t),
                                 cudaMemcpyHostToDevice));
    EDGENG_CUDA_ABORT(cudaMemcpy(ws.permuted_weights, h_perm_w.data(),
                                 h_perm_w.size() * sizeof(float),
                                 cudaMemcpyHostToDevice));

    // Capture full Graph (schedule build is now fused inside
    // launch_nvfp4_moe_ffn).
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    EDGENG_CUDA_ABORT(
        cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal));
    die_if_err(ops.launch_nvfp4_moe_ffn(d_x, d_out, sc.num_tokens,
                                        sc.total_assignments, w, ws, mode,
                                        stream.get()),
               "launch moe");
    EDGENG_CUDA_ABORT(cudaStreamEndCapture(stream.get(), &graph));
    EDGENG_CUDA_ABORT(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Warmup
    for (int i = 0; i < 10; ++i) {
      EDGENG_CUDA_ABORT(cudaGraphLaunch(exec, stream.get()));
    }
    EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream.get()));

    // Cold-L2 measurement: flush 32 MiB between each graph launch.
    const int iters = (sc.active_experts >= 64) ? 20 : 50;
    double total_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
      EDGENG_CUDA_ABORT(
          cudaMemsetAsync(d_flush, i & 0xFF, kFlushBytes, stream.get()));
      EDGENG_CUDA_ABORT(cudaEventRecord(start.get(), stream.get()));
      EDGENG_CUDA_ABORT(cudaGraphLaunch(exec, stream.get()));
      EDGENG_CUDA_ABORT(cudaEventRecord(stop.get(), stream.get()));
      EDGENG_CUDA_ABORT(cudaEventSynchronize(stop.get()));
      float ms = 0.0f;
      EDGENG_CUDA_ABORT(cudaEventElapsedTime(&ms, start.get(), stop.get()));
      total_ms += ms;
    }

    const double avg_us = (total_ms / iters) * 1000.0;
    // Exact weight + scale bytes read per active expert = 1.769472 MB.
    const double bytes_per_exp = static_cast<double>(kNInter) * (kH / 2) * 2 +
                                 static_cast<double>(kNInter) * (kH / 16) * 2 +
                                 static_cast<double>(kH) * (kNInter / 2) +
                                 static_cast<double>(kH) * (kNInter / 16);
    const double total_bytes = bytes_per_exp * sc.active_experts;
    const double eff_bw = (total_bytes / (avg_us * 1e-6)) / 1e9;
    const double pct_roof = 100.0 * eff_bw / kMeasuredReadOnlyGbs;
    const double total_flops = static_cast<double>(sc.total_assignments) * 2.0 *
                               (static_cast<double>(2 * kNInter) * kH +
                                static_cast<double>(kH) * kNInter);
    const double eff_tflops = (total_flops / (avg_us * 1e-6)) / 1e12;

    std::printf("  %-26s | %9.2f | %9.2f | %10.1f | %8.1f%% | %9.2f\n", sc.name,
                total_bytes / 1e6, avg_us, eff_bw, pct_roof, eff_tflops);

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
  }

  cudaFree(d_flush);
  cudaFree(d_x);
  cudaFree(d_out);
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
}

} // namespace

int main() {
  die_if_err(dispatch_current_device_arch([](const auto &ops) {
               run_benchmark(ops, Nvfp4ComputeMode::NativeOrLowBitTC);
               run_benchmark(ops, Nvfp4ComputeMode::W4A16Bf16TC);
               return edgeng::Status::ok();
             }),
             "dispatch_current_device_arch");
  return 0;
}
