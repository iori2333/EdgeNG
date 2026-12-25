#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/dispatch.h"
#include "edgeng/kernels/sampling.h"

namespace {

using namespace edgeng::kernels;

void die_if_err(const edgeng::Status &st, const char *ctx) {
  if (!st.is_ok()) {
    std::fprintf(stderr, "ERROR [%s]: %s\n", ctx, st.message.c_str());
    std::exit(1);
  }
}

template <typename BackendT> edgeng::Status run_bench(const BackendT &ops) {
  edgeng::CudaStream stream;
  die_if_err(stream.create(0), "stream");
  edgeng::CudaEvent start, stop;
  die_if_err(start.create(0), "start");
  die_if_err(stop.create(0), "stop");

  constexpr int32_t kMaxT = 512;
  constexpr int32_t kH = 2048;

  __nv_bfloat16 *d_sub, *d_rw, *d_logits;
  float *d_pw;
  int32_t *d_off, *d_ptok, *d_tot, *d_draft, *d_acc, *d_nacc;
  uint32_t *d_stop;
  LocalTopKPacket *d_p0, *d_p1;
  LocalTopKWorkspace *d_parts;
  RouterPermuteWorkspace rws{};

  EDGENG_CUDA_ABORT(cudaMalloc(&d_sub, static_cast<size_t>(kMaxT) * kH * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_rw, 256ULL * kH * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_logits, 8ULL * 124160 * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_off, 129 * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_ptok, kMaxT * 8 * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_pw, kMaxT * 8 * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_tot, 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&rws.router_logits, 16 * 256 * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&rws.top8_ids, kMaxT * 8 * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&rws.top8_weights, kMaxT * 8 * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_p0, 8 * sizeof(LocalTopKPacket)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_p1, 8 * sizeof(LocalTopKPacket)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_draft, 8 * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_acc, 8 * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_nacc, 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_stop, 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_parts, 8 * sizeof(LocalTopKWorkspace)));

  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  auto init_random = [&](__nv_bfloat16 *ptr, size_t count) {
    std::vector<__nv_bfloat16> data(count);
    for (auto &v : data)
      v = __float2bfloat16(dist(rng));
    EDGENG_CUDA_ABORT(cudaMemcpy(ptr, data.data(),
                                 count * sizeof(__nv_bfloat16),
                                 cudaMemcpyHostToDevice));
  };
  init_random(d_rw, 256ULL * kH);
  init_random(d_logits, 8ULL * 124160);
  EDGENG_CUDA_ABORT(cudaMemset(d_draft, 0, 8 * 4));

  auto bench = [&](const char *label, auto fn, int iters) {
    for (int i = 0; i < 10; ++i)
      fn();
    EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream.get()));
    EDGENG_CUDA_ABORT(cudaEventRecord(start.get(), stream.get()));
    for (int i = 0; i < iters; ++i)
      fn();
    EDGENG_CUDA_ABORT(cudaEventRecord(stop.get(), stream.get()));
    EDGENG_CUDA_ABORT(cudaEventSynchronize(stop.get()));
    float ms = 0.0f;
    EDGENG_CUDA_ABORT(cudaEventElapsedTime(&ms, start.get(), stop.get()));
    std::printf("  %-38s : %7.2f us\n", label, (ms / iters) * 1000.0);
  };

  std::printf("\n=== [%s] Router EP2, TP2 TopK & MTP Sampling Benchmark ===\n",
              ops.arch_name());
  for (int32_t T : {1, 6, 512}) {
    char buf[64];
    init_random(d_sub, static_cast<size_t>(T) * kH);
    std::snprintf(buf, sizeof(buf), "Router FP32 Top8 + EP2 Perm (T=%d)", T);
    bench(
        buf,
        [&]() {
          ops.router_ep2_permute(d_sub, d_rw, T, kH, 256, 0, 2, true, d_off,
                                 d_ptok, d_pw, d_tot, rws, stream.get());
        },
        100);
  }
  bench(
      "TP2 Local Top32 + LSE (T=1, V=16384)",
      [&]() {
        tp2_local_topk(d_logits, nullptr, 0, 1, 16384, d_p0, nullptr,
                       stream.get());
      },
      100);
  bench(
      "TP2 Local Top32 + LSE (T=6, V=124160)",
      [&]() {
        tp2_local_topk(d_logits, nullptr, 0, 6, 124160, d_p0, nullptr,
                       stream.get());
      },
      100);
  bench(
      "TP2 Tiled Top32 + LSE (T=1, V=16384)",
      [&]() {
        tp2_local_topk(d_logits, nullptr, 0, 1, 16384, d_p0, d_parts,
                       stream.get());
      },
      100);
  bench(
      "TP2 Tiled Top32 + LSE (T=6, V=124160)",
      [&]() {
        tp2_local_topk(d_logits, nullptr, 0, 6, 124160, d_p0, d_parts,
                       stream.get());
      },
      100);
  die_if_err(tp2_local_topk(d_logits, nullptr, 124160, 6, 124160, d_p1, nullptr,
                            stream.get()),
             "rank 1 topk");
  bench(
      "TP2 Merge + MTP RejectSample (K=5)",
      [&]() {
        tp2_merge_and_mtp_sample(d_p0, d_p1, d_draft, nullptr, nullptr, 5, 0.0f,
                                 248046, d_acc, d_nacc, d_stop,
                                 Tp2MtpSampleOptions{}, stream.get());
      },
      100);

  cudaFree(d_sub);
  cudaFree(d_rw);
  cudaFree(d_logits);
  cudaFree(d_off);
  cudaFree(d_ptok);
  cudaFree(d_pw);
  cudaFree(d_tot);
  cudaFree(rws.router_logits);
  cudaFree(rws.top8_ids);
  cudaFree(rws.top8_weights);
  cudaFree(d_parts);
  cudaFree(d_p0);
  cudaFree(d_p1);
  cudaFree(d_draft);
  cudaFree(d_acc);
  cudaFree(d_nacc);
  cudaFree(d_stop);
  return edgeng::Status::ok();
}

} // namespace

int main() {
  die_if_err(dispatch_current_device_arch(
                 [](const auto &ops) { return run_bench(ops); }),
             "dispatch_current_device_arch");
  return 0;
}
