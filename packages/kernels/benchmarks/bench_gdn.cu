#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

struct GdnScenario {
  const char *name;
  int32_t T;
  bool write_state;
  bool write_output;
};

template <typename BackendT> edgeng::Status run_bench(const BackendT &ops) {
  GdnConfig cfg{}; // Qwen4-35B-A3B Plan-B TP2: H_k=8, H_v=16, D=128
  const int32_t D = cfg.head_dim;
  const int32_t H_k = cfg.num_k_heads;
  const int32_t H_v = cfg.num_v_heads;
  const int32_t D_qkv = (2 * H_k + H_v) * D;
  constexpr int32_t kMaxT = 512;

  __nv_bfloat16 *d_qkv, *d_a, *d_b, *d_z, *d_conv_st, *d_conv_w, *d_dt_bias,
      *d_norm_w;
  float *d_A_log, *d_S;
  void *d_out_q = nullptr, *d_out_scales = nullptr;
  uint8_t *d_flush;
  GdnWorkspace ws{};

  EDGENG_CUDA_ABORT(cudaMalloc(&d_qkv, static_cast<size_t>(kMaxT) * D_qkv * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_a, static_cast<size_t>(kMaxT) * H_v * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_b, static_cast<size_t>(kMaxT) * H_v * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_z, static_cast<size_t>(kMaxT) * H_v * D * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_conv_st, D_qkv * 3 * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_conv_w, D_qkv * 4 * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_dt_bias, H_v * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_norm_w, D * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_A_log, H_v * 4));
  constexpr int32_t kNumGdnLayers = 30;
  const size_t s_layer_elems = static_cast<size_t>(H_v) * D * D;
  EDGENG_CUDA_ABORT(
      cudaMalloc(&d_S, kNumGdnLayers * s_layer_elems * sizeof(float)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_out_q, ops.act_data_bytes(kMaxT, H_v * D)));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&d_out_scales, ops.act_scale_bytes(kMaxT, H_v * D)));
  auto out_q = ops.bind_act(d_out_q, d_out_scales);
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.q_f32, static_cast<size_t>(kMaxT) * H_k * D * 4));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.k_f32, static_cast<size_t>(kMaxT) * H_k * D * 4));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.v_f32, static_cast<size_t>(kMaxT) * H_v * D * 4));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.alpha_f32, static_cast<size_t>(kMaxT) * H_v * 4));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.beta_f32, static_cast<size_t>(kMaxT) * H_v * 4));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.o_f32, static_cast<size_t>(kMaxT) * H_v * D * 4));
  const int32_t max_chunks = (kMaxT + 31) / 32;
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.chunk_w_bf16, static_cast<size_t>(kMaxT) * H_v * D * 2));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.chunk_u_bf16, static_cast<size_t>(kMaxT) * H_v * D * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(
      &ws.chunk_l_bf16, static_cast<size_t>(max_chunks) * H_v * 32 * 32 * 2));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.chunk_g_f32, static_cast<size_t>(kMaxT) * H_v * 4));
  constexpr size_t kFlushBytes = 32ULL * 1024 * 1024;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_flush, kFlushBytes));

  EDGENG_CUDA_ABORT(
      cudaMemset(d_qkv, 0x3c, static_cast<size_t>(kMaxT) * D_qkv * 2));
  EDGENG_CUDA_ABORT(
      cudaMemset(d_a, 0x3c, static_cast<size_t>(kMaxT) * H_v * 2));
  EDGENG_CUDA_ABORT(
      cudaMemset(d_b, 0x3c, static_cast<size_t>(kMaxT) * H_v * 2));
  EDGENG_CUDA_ABORT(
      cudaMemset(d_z, 0x3c, static_cast<size_t>(kMaxT) * H_v * D * 2));
  EDGENG_CUDA_ABORT(cudaMemset(d_conv_st, 0x3c, D_qkv * 3 * 2));
  EDGENG_CUDA_ABORT(cudaMemset(d_conv_w, 0x3c, D_qkv * 4 * 2));
  EDGENG_CUDA_ABORT(cudaMemset(d_dt_bias, 0, H_v * 2));
  EDGENG_CUDA_ABORT(cudaMemset(d_norm_w, 0x3c, D * 2));
  EDGENG_CUDA_ABORT(cudaMemset(d_A_log, 0, H_v * 4));
  EDGENG_CUDA_ABORT(cudaMemset(d_S, 0, kNumGdnLayers * s_layer_elems * 4));

  edgeng::CudaStream stream;
  die_if_err(stream.create(0), "create stream");
  edgeng::CudaEvent start, stop;
  die_if_err(start.create(0), "start");
  die_if_err(stop.create(0), "stop");

  const std::vector<GdnScenario> scenarios = {
      {"Decode K=0 (T=1, R+W) ", 1, true, true},
      {"Verify K=5 (T=6, RO)  ", 6, false, true},
      {"Commit K=5 (T=4, R+W) ", 4, true, false},
      {"Verify K=7 (T=8, RO)  ", 8, false, true},
      {"Prefill    (T=512,R+W)", 512, true, true},
  };

  std::printf(
      "\n=== sm_86 TP2 GDN 30-Layer Benchmark (30 MB State, Cold L2) ===\n");
  std::printf("  %-24s | %10s | %10s | %10s | %9s\n", "Scenario", "30L(us)",
              "1L(us)", "StateBW", "%RO_Roof");
  std::printf("  -------------------------+------------+------------+----------"
              "--+----------\n");

  for (const auto &sc : scenarios) {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    EDGENG_CUDA_ABORT(
        cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal));
    for (int32_t l = 0; l < kNumGdnLayers; ++l) {
      float *s_ptr = d_S + static_cast<size_t>(l) * s_layer_elems;
      if (sc.write_output) {
        die_if_err(ops.gdn_conv_l2norm_gates(d_qkv, d_a, d_b, d_conv_st,
                                             d_conv_w, nullptr, d_A_log,
                                             d_dt_bias, ws, sc.T, nullptr,
                                             sc.write_state, cfg, stream.get()),
                   "conv");
      }
      die_if_err(ops.gdn_recurrence(ws, s_ptr, sc.T, nullptr, sc.write_state,
                                    sc.write_output, cfg, stream.get()),
                 "rec");
      if (sc.write_output) {
        die_if_err(ops.gdn_rmsnorm_gated_quant(ws.o_f32, d_z, d_norm_w, &out_q,
                                               nullptr, sc.T, cfg,
                                               stream.get()),
                   "norm");
      }
    }
    EDGENG_CUDA_ABORT(cudaStreamEndCapture(stream.get(), &graph));
    EDGENG_CUDA_ABORT(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int i = 0; i < 5; ++i)
      EDGENG_CUDA_ABORT(cudaGraphLaunch(exec, stream.get()));
    EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream.get()));

    const int iters = (sc.T >= 128) ? 10 : 30;
    double tot_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
      EDGENG_CUDA_ABORT(
          cudaMemsetAsync(d_flush, i & 0xFF, kFlushBytes, stream.get()));
      EDGENG_CUDA_ABORT(cudaEventRecord(start.get(), stream.get()));
      EDGENG_CUDA_ABORT(cudaGraphLaunch(exec, stream.get()));
      EDGENG_CUDA_ABORT(cudaEventRecord(stop.get(), stream.get()));
      EDGENG_CUDA_ABORT(cudaEventSynchronize(stop.get()));
      float ms = 0.0f;
      EDGENG_CUDA_ABORT(cudaEventElapsedTime(&ms, start.get(), stop.get()));
      tot_ms += ms;
    }

    const double us_30l = (tot_ms / iters) * 1000.0;
    const double us_1l = us_30l / kNumGdnLayers;
    const double state_bytes_30l = static_cast<double>(kNumGdnLayers) *
                                   s_layer_elems * 4.0 *
                                   (sc.write_state ? 2.0 : 1.0);
    const double eff_bw = (state_bytes_30l / (us_30l * 1e-6)) / 1e9;
    std::printf("  %-24s | %10.1f | %10.2f | %7.1f GB/s | %8.1f%%\n", sc.name,
                us_30l, us_1l, eff_bw, 100.0 * eff_bw / kMeasuredReadOnlyGbs);

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
  }

  cudaFree(d_flush);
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
  cudaFree(d_out_q);
  cudaFree(d_out_scales);
  cudaFree(ws.q_f32);
  cudaFree(ws.k_f32);
  cudaFree(ws.v_f32);
  cudaFree(ws.alpha_f32);
  cudaFree(ws.beta_f32);
  cudaFree(ws.o_f32);
  cudaFree(ws.chunk_w_bf16);
  cudaFree(ws.chunk_u_bf16);
  cudaFree(ws.chunk_l_bf16);
  cudaFree(ws.chunk_g_f32);
  return edgeng::Status::ok();
}

} // namespace

int main() {
  die_if_err(dispatch_current_device_arch(
                 [](const auto &ops) { return run_bench(ops); }),
             "dispatch_current_device_arch");
  return 0;
}
