#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/dispatch.h"

namespace {

using namespace edgeng::kernels;

constexpr double kMeasuredReadOnlyGbs = 721.8;
constexpr double kPeakInt8Tops = 238.0; // RTX 3080 sm_86 INT8 Tensor Core peak

void die_if_err(const edgeng::Status &st, const char *ctx) {
  if (!st.is_ok()) {
    std::fprintf(stderr, "ERROR [%s]: %s\n", ctx, st.message.c_str());
    std::exit(1);
  }
}

struct LinearShape {
  const char *name;
  int32_t M;
  int32_t N;
  int32_t K;
};

__global__ void fill_pseudo_random_bytes(uint8_t *dst, size_t n,
                                         uint32_t seed) {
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
    dst4[i] = x & 0x7F7F7F7Fu;
  }
}

template <int kM>
__global__ void __launch_bounds__(128, 8)
    bf16_gemv_baseline_kernel(const __nv_bfloat16 *__restrict__ x,
                              const __nv_bfloat16 *__restrict__ w,
                              __nv_bfloat16 *__restrict__ out, int32_t N,
                              int32_t K) {
  const int32_t warp_id = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row = blockIdx.x * 4 + warp_id;
  if (row >= N)
    return;

  const int32_t k_vec = K >> 3;
  const uint4 *w_row =
      reinterpret_cast<const uint4 *>(w + static_cast<size_t>(row) * K);
  const uint4 *x_base = reinterpret_cast<const uint4 *>(x);

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m)
    acc[m] = 0.0f;

  for (int32_t kv = lane; kv < k_vec; kv += 32) {
    uint4 wv;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(wv.x), "=r"(wv.y), "=r"(wv.z), "=r"(wv.w)
                 : "l"(w_row + kv));
    const auto *wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const uint4 xv = __ldg(x_base + static_cast<size_t>(m) * k_vec + kv);
      const auto *xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 wf = __bfloat1622float2(wb[i]);
        const float2 xf = __bfloat1622float2(xb[i]);
        acc[m] = fmaf(wf.x, xf.x, acc[m]);
        acc[m] = fmaf(wf.y, xf.y, acc[m]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < kM; ++m) {
    float v = acc[m];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    if (lane == 0) {
      out[static_cast<size_t>(m) * N + row] = __float2bfloat16(v);
    }
  }
}

template <typename BackendT> edgeng::Status run_bench(const BackendT &ops) {
  const std::vector<LinearShape> shapes = {
      {"GDN TP2 QKVZAB   M=1 ", 1, 6176, 2048},
      {"GDN TP2 QKVZAB   M=6 ", 6, 6176, 2048},
      {"GDN TP2 QKVZAB   M=8 ", 8, 6176, 2048},
      {"FullAttn TP2 QKV M=6 ", 6, 4608, 2048},
      {"ShortN LongK     M=6 ", 6, 256, 8192},
      {"LongN ShortK     M=6 ", 6, 8192, 256},
      {"LMHead Draft 16K M=1 ", 1, 16384, 2048},
      {"LMHead Full 124K M=6 ", 6, 124160, 2048},
      {"GDN Prefill    M=512 ", 512, 6176, 2048},
      {"Attn Prefill   M=512 ", 512, 4608, 2048},
      {"Large Prefill M=1024 ", 1024, 6176, 2048},
  };

  constexpr int32_t kMaxM = 1024;
  constexpr int32_t kMaxN = 124160;
  constexpr int32_t kMaxK = 8192;
  const auto max_w_fp = ops.weight_footprint(kMaxN, 2048);
  const size_t max_x_bytes = ops.act_data_bytes(kMaxM, kMaxK);
  const size_t max_xs_bytes = ops.act_scale_bytes(kMaxM, kMaxK);

  void *d_w = nullptr, *d_x = nullptr, *d_ws = nullptr, *d_xs = nullptr;
  float *d_sk = nullptr;
  __nv_bfloat16 *d_out = nullptr, *d_x_bf16 = nullptr, *d_w_bf16 = nullptr;
  uint8_t *d_flush = nullptr;

  EDGENG_CUDA_ABORT(cudaMalloc(&d_w, max_w_fp.data_bytes));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_ws, max_w_fp.scale_bytes));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_x, max_x_bytes));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_xs, max_xs_bytes));
  const size_t sk_elems = 8ULL * 8 * kMaxN;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_sk, sk_elems * sizeof(float)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_out, static_cast<size_t>(kMaxM) * kMaxN * 2));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&d_x_bf16, static_cast<size_t>(kMaxM) * kMaxK * 2));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&d_w_bf16, static_cast<size_t>(kMaxN) * 2048 * 2));
  constexpr size_t kFlushBytes = 32ULL * 1024 * 1024;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_flush, kFlushBytes));

  fill_pseudo_random_bytes<<<256, 256>>>(static_cast<uint8_t *>(d_w),
                                         max_w_fp.data_bytes, 0x1111u);
  fill_pseudo_random_bytes<<<256, 256>>>(static_cast<uint8_t *>(d_x),
                                         max_x_bytes, 0x2222u);
  EDGENG_CUDA_ABORT(
      cudaMemset(d_x_bf16, 0x3c, static_cast<size_t>(kMaxM) * kMaxK * 2));
  EDGENG_CUDA_ABORT(
      cudaMemset(d_w_bf16, 0x3c, static_cast<size_t>(kMaxN) * 2048 * 2));
  std::vector<float> h_ones(max_w_fp.scale_bytes / sizeof(float), 0.01f);
  EDGENG_CUDA_ABORT(cudaMemcpy(d_ws, h_ones.data(), max_w_fp.scale_bytes,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_xs, h_ones.data(), max_xs_bytes, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  edgeng::CudaStream stream;
  die_if_err(stream.create(0), "create stream");
  edgeng::CudaEvent start, stop;
  die_if_err(start.create(0), "event start");
  die_if_err(stop.create(0), "event stop");

  LinearWorkspace ws{d_sk, sk_elems};
  auto x_act = ops.bind_act(d_x, d_xs);

  std::printf(
      "\n=== [%s] Quantized Linear Benchmark (Cold 32 MiB L2 Flush) ===\n",
      ops.arch_name());
  std::printf("  %-22s | %9s | %9s | %10s | %9s | %9s | %9s\n", "Shape",
              "W(MB)", "Time(us)", "EffBW(GB/s)", "%RO_Roof", "EffTOPS",
              "BF16(us)");
  std::printf("  -----------------------+-----------+-----------+------------+"
              "-----------+-----------+----------\n");

  for (const auto &sh : shapes) {
    auto w = ops.bind_weight(sh.N, sh.K, d_w, d_ws);

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    EDGENG_CUDA_ABORT(
        cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal));
    die_if_err(
        ops.launch_linear(x_act, d_out, nullptr, sh.M, w, &ws, stream.get()),
        "launch_linear");
    EDGENG_CUDA_ABORT(cudaStreamEndCapture(stream.get(), &graph));
    EDGENG_CUDA_ABORT(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int i = 0; i < 10; ++i)
      EDGENG_CUDA_ABORT(cudaGraphLaunch(exec, stream.get()));
    EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream.get()));

    const int iters = (sh.N >= 100000 || sh.M >= 512) ? 20 : 50;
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

    double bf16_us = 0.0;
    if (sh.M == 1 || sh.M == 6 || sh.M == 8) {
      const int nb = (sh.N + 3) / 4;
      for (int i = 0; i < 5; ++i) {
        if (sh.M == 1)
          bf16_gemv_baseline_kernel<1><<<nb, 128, 0, stream.get()>>>(
              d_x_bf16, d_w_bf16, d_out, sh.N, sh.K);
        else if (sh.M == 6)
          bf16_gemv_baseline_kernel<6><<<nb, 128, 0, stream.get()>>>(
              d_x_bf16, d_w_bf16, d_out, sh.N, sh.K);
        else
          bf16_gemv_baseline_kernel<8><<<nb, 128, 0, stream.get()>>>(
              d_x_bf16, d_w_bf16, d_out, sh.N, sh.K);
      }
      EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream.get()));
      double b_ms = 0.0;
      const int b_iters = 20;
      for (int i = 0; i < b_iters; ++i) {
        EDGENG_CUDA_ABORT(
            cudaMemsetAsync(d_flush, i & 0xFF, kFlushBytes, stream.get()));
        EDGENG_CUDA_ABORT(cudaEventRecord(start.get(), stream.get()));
        if (sh.M == 1)
          bf16_gemv_baseline_kernel<1><<<nb, 128, 0, stream.get()>>>(
              d_x_bf16, d_w_bf16, d_out, sh.N, sh.K);
        else if (sh.M == 6)
          bf16_gemv_baseline_kernel<6><<<nb, 128, 0, stream.get()>>>(
              d_x_bf16, d_w_bf16, d_out, sh.N, sh.K);
        else
          bf16_gemv_baseline_kernel<8><<<nb, 128, 0, stream.get()>>>(
              d_x_bf16, d_w_bf16, d_out, sh.N, sh.K);
        EDGENG_CUDA_ABORT(cudaEventRecord(stop.get(), stream.get()));
        EDGENG_CUDA_ABORT(cudaEventSynchronize(stop.get()));
        float ms = 0.0f;
        EDGENG_CUDA_ABORT(cudaEventElapsedTime(&ms, start.get(), stop.get()));
        b_ms += ms;
      }
      bf16_us = (b_ms / b_iters) * 1000.0;
    }

    const double w_bytes =
        static_cast<double>(ops.weight_footprint(sh.N, sh.K).data_bytes);
    const double eff_bw = (w_bytes / (avg_us * 1e-6)) / 1e9;
    const double pct_ro = 100.0 * eff_bw / kMeasuredReadOnlyGbs;
    const double ops_cnt = 2.0 * static_cast<double>(sh.M) * sh.N * sh.K;
    const double tops = (ops_cnt / (avg_us * 1e-6)) / 1e12;

    if (bf16_us > 0.0) {
      std::printf("  %-22s | %9.2f | %9.2f | %10.1f | %8.1f%% | %9.2f | "
                  "%8.2f (%.2fx)\n",
                  sh.name, w_bytes / 1e6, avg_us, eff_bw, pct_ro, tops, bf16_us,
                  bf16_us / avg_us);
    } else {
      std::printf("  %-22s | %9.2f | %9.2f | %10.1f | %8.1f%% | %9.2f | "
                  "  (%.1f%% peak)\n",
                  sh.name, w_bytes / 1e6, avg_us, eff_bw, pct_ro, tops,
                  100.0 * tops / kPeakInt8Tops);
    }

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
  }

  for (int32_t H : {2048, 8192}) {
    __nv_bfloat16 *d_gamma = nullptr, *d_res = nullptr;
    EDGENG_CUDA_ABORT(cudaMalloc(&d_gamma, H * 2));
    EDGENG_CUDA_ABORT(cudaMalloc(&d_res, 512ULL * H * 2));
    EDGENG_CUDA_ABORT(cudaMemset(d_gamma, 0x3c, H * 2));
    EDGENG_CUDA_ABORT(cudaMemset(d_res, 0x3c, 512ULL * H * 2));

    for (int32_t M : {1, 6, 512}) {
      for (int i = 0; i < 10; ++i) {
        die_if_err(ops.rmsnorm_quant(d_x_bf16, d_res, d_gamma, x_act, M, H,
                                     1e-6f, 1.0f, stream.get()),
                   "warmup rmsnorm");
      }
      EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream.get()));
      double tot_ms = 0.0;
      for (int i = 0; i < 50; ++i) {
        EDGENG_CUDA_ABORT(cudaEventRecord(start.get(), stream.get()));
        die_if_err(ops.rmsnorm_quant(d_x_bf16, d_res, d_gamma, x_act, M, H,
                                     1e-6f, 1.0f, stream.get()),
                   "bench rmsnorm");
        EDGENG_CUDA_ABORT(cudaEventRecord(stop.get(), stream.get()));
        EDGENG_CUDA_ABORT(cudaEventSynchronize(stop.get()));
        float ms = 0.0f;
        EDGENG_CUDA_ABORT(cudaEventElapsedTime(&ms, start.get(), stop.get()));
        tot_ms += ms;
      }
      std::printf("  FusedRMSNorm+Res+Quant M=%-4d H=%d : %6.2f us\n", M, H,
                  (tot_ms / 50.0) * 1000.0);
    }
    cudaFree(d_gamma);
    cudaFree(d_res);
  }

  cudaFree(d_flush);
  cudaFree(d_w_bf16);
  cudaFree(d_x_bf16);
  cudaFree(d_out);
  cudaFree(d_sk);
  cudaFree(d_xs);
  cudaFree(d_ws);
  cudaFree(d_x);
  cudaFree(d_w);
  return edgeng::Status::ok();
}

} // namespace

int main() {
  die_if_err(dispatch_current_device_arch(
                 [](const auto &ops) { return run_bench(ops); }),
             "dispatch_current_device_arch");
  return 0;
}
