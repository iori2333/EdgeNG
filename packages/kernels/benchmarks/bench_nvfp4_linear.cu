#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/dispatch.h"

namespace {

using namespace edgeng::kernels;

template <typename Fn>
float bench_ms(Fn &&fn, int warmup, int iters, cudaStream_t stream) {
  for (int i = 0; i < warmup; ++i)
    fn();
  EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream));
  cudaEvent_t t0, t1;
  EDGENG_CUDA_ABORT(cudaEventCreate(&t0));
  EDGENG_CUDA_ABORT(cudaEventCreate(&t1));
  EDGENG_CUDA_ABORT(cudaEventRecord(t0, stream));
  for (int i = 0; i < iters; ++i)
    fn();
  EDGENG_CUDA_ABORT(cudaEventRecord(t1, stream));
  EDGENG_CUDA_ABORT(cudaEventSynchronize(t1));
  float ms = 0.0f;
  EDGENG_CUDA_ABORT(cudaEventElapsedTime(&ms, t0, t1));
  EDGENG_CUDA_ABORT(cudaEventDestroy(t0));
  EDGENG_CUDA_ABORT(cudaEventDestroy(t1));
  return ms / static_cast<float>(iters);
}

} // namespace

int main() {
  auto st = dispatch_current_device_arch([&](auto ops) -> edgeng::Status {
    cudaStream_t stream = nullptr;
    constexpr int32_t kH = 5120;
    constexpr int32_t kInter = 8704; // Qwen3.8-27B TP2 inter_local
    constexpr int32_t kVocab = 124160;
    constexpr int32_t kMaxM = 512;

    const auto fp_gu = ops.nvfp4_weight_footprint(2 * kInter, kH);
    const auto fp_dn = ops.nvfp4_weight_footprint(kH, kInter);
    const auto fp_lm = ops.nvfp4_weight_footprint(kVocab, kH);

    edgeng::DeviceBuffer<uint8_t> d_gu_w, d_gu_s, d_dn_w, d_dn_s, d_lm_w,
        d_lm_s;
    edgeng::DeviceBuffer<uint8_t> d_xq, d_xs, d_iq, d_is;
    edgeng::DeviceBuffer<__nv_bfloat16> d_inter, d_out, d_logits;

    EDGENG_TRY(d_gu_w.allocate_zeroed(0, fp_gu.data_bytes));
    EDGENG_TRY(d_gu_s.allocate_zeroed(0, fp_gu.scale_bytes));
    EDGENG_TRY(d_dn_w.allocate_zeroed(0, fp_dn.data_bytes));
    EDGENG_TRY(d_dn_s.allocate_zeroed(0, fp_dn.scale_bytes));
    EDGENG_TRY(d_lm_w.allocate_zeroed(0, fp_lm.data_bytes));
    EDGENG_TRY(d_lm_s.allocate_zeroed(0, fp_lm.scale_bytes));

    EDGENG_TRY(d_xq.allocate_zeroed(0, ops.act_data_bytes(kMaxM, kH)));
    EDGENG_TRY(d_xs.allocate_zeroed(0, ops.act_scale_bytes(kMaxM, kH)));
    EDGENG_TRY(d_iq.allocate_zeroed(0, ops.act_data_bytes(kMaxM, kInter)));
    EDGENG_TRY(d_is.allocate_zeroed(0, ops.act_scale_bytes(kMaxM, kInter)));
    EDGENG_TRY(d_inter.allocate_zeroed(0, static_cast<size_t>(kMaxM) * kInter));
    EDGENG_TRY(d_out.allocate_zeroed(0, static_cast<size_t>(kMaxM) * kH));
    EDGENG_TRY(d_logits.allocate_zeroed(0, static_cast<size_t>(8) * kVocab));

    auto gu = ops.bind_nvfp4_gate_up(kInter, kH, d_gu_w.data(), d_gu_s.data(),
                                     0.001f, 0.001f);
    auto dn =
        ops.bind_nvfp4_weight(kH, kInter, d_dn_w.data(), d_dn_s.data(), 0.001f);
    auto lm =
        ops.bind_nvfp4_weight(kVocab, kH, d_lm_w.data(), d_lm_s.data(), 0.001f);
    auto xq = ops.bind_act(d_xq.data(), d_xs.data());
    auto iq = ops.bind_act(d_iq.data(), d_is.data());
    Nvfp4LinearWorkspace ws{d_inter.data(), d_inter.size(), nullptr, 0};

    std::printf("=== Dense NVFP4 Benchmark (Qwen3.8-27B TP2 shapes) ===\n");
    for (int32_t M : {1, 4, 8, 64, 512}) {
      const float ms_gu = bench_ms(
          [&]() {
            (void)ops.launch_nvfp4_gate_up_swiglu_quant(xq, iq, M, gu, &ws,
                                                        stream);
          },
          5, 30, stream);
      const float ms_dn = bench_ms(
          [&]() {
            (void)ops.launch_nvfp4_linear(iq, d_out.data(), nullptr, M, dn, &ws,
                                          stream);
          },
          5, 30, stream);
      const double gu_bytes =
          static_cast<double>(fp_gu.data_bytes + fp_gu.scale_bytes);
      const double dn_bytes =
          static_cast<double>(fp_dn.data_bytes + fp_dn.scale_bytes);
      const double gu_bw = (gu_bytes / 1e9) / (ms_gu * 1e-3);
      const double dn_bw = (dn_bytes / 1e9) / (ms_dn * 1e-3);
      const double gu_tops = (4.0 * M * kInter * kH / 1e12) / (ms_gu * 1e-3);
      const double dn_tops = (2.0 * M * kInter * kH / 1e12) / (ms_dn * 1e-3);
      std::printf("M=%3d | GateUp+SwiGLU: %6.3f ms (%5.1f GB/s, %5.1f TOPS) | "
                  "Down: %6.3f ms (%5.1f GB/s, %5.1f TOPS)\n",
                  M, ms_gu, gu_bw, gu_tops, ms_dn, dn_bw, dn_tops);
    }

    for (int32_t M : {1, 4}) {
      const float ms_mlp = bench_ms(
          [&]() {
            (void)ops.launch_nvfp4_swiglu_mlp(xq, iq, d_out.data(), M, gu, dn,
                                              &ws, stream);
          },
          5, 30, stream);
      const double mlp_bytes =
          static_cast<double>(fp_gu.data_bytes + fp_gu.scale_bytes +
                              fp_dn.data_bytes + fp_dn.scale_bytes);
      std::printf("M=%3d | FusedSwiGLUMlp (blk16 INT8, 0 quantize): %6.3f ms "
                  "(%5.1f GB/s)\n",
                  M, ms_mlp, (mlp_bytes / 1e9) / (ms_mlp * 1e-3));
    }

    for (int32_t M : {1, 4}) {
      const float ms_lm = bench_ms(
          [&]() {
            (void)ops.launch_nvfp4_linear(xq, d_logits.data(), nullptr, M, lm,
                                          &ws, stream);
          },
          3, 15, stream);
      const double lm_bytes =
          static_cast<double>(fp_lm.data_bytes + fp_lm.scale_bytes);
      std::printf("M=%3d | LMHead(124160x5120): %6.3f ms (%5.1f GB/s)\n", M,
                  ms_lm, (lm_bytes / 1e9) / (ms_lm * 1e-3));
    }
    return edgeng::Status::ok();
  });
  if (!st.is_ok()) {
    std::fprintf(stderr, "Benchmark failed: %s\n", st.message.c_str());
    return 1;
  }
  return 0;
}
