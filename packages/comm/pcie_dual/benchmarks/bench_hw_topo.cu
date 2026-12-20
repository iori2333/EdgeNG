#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "edgeng/comm/pcie_dual.h"
#include "edgeng/common/cuda_utils.h"
#include "edgeng/runtime/worker_group.h"

namespace {

void die_if_err(const edgeng::Status &st, const char *ctx) {
  if (!st.is_ok()) {
    std::fprintf(stderr, "ERROR [%s]: %s\n", ctx, st.message.c_str());
    std::exit(1);
  }
}

__global__ void stream_copy_vec16(uint4 *__restrict__ dst,
                                  const uint4 *__restrict__ src, size_t n_vec) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = tid; i < n_vec; i += stride) {
    dst[i] = src[i];
  }
}

__global__ void stream_readonly_vec16(const uint4 *__restrict__ src,
                                      uint64_t *__restrict__ sink,
                                      size_t n_vec) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint64_t acc = 0;
  for (size_t i = tid; i < n_vec; i += stride) {
    uint4 v = __ldg(src + i);
    acc += v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0xdeadbeefcafebabeULL) {
    *sink = acc;
  }
}

__global__ void fill_bf16_pattern(__nv_bfloat16 *dst, size_t n, float base) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = tid; i < n; i += stride) {
    float val = base + static_cast<float>(i % 17) * 0.125f;
    dst[i] = __float2bfloat16(val);
  }
}

void bench_memory_bandwidth(const edgeng::DeviceInfo &dev) {
  edgeng::CudaDeviceGuard guard(dev.device_id);
  const size_t bytes = 512ULL * 1024 * 1024; // 512 MiB >> L2 cache
  const size_t n_vec = bytes / sizeof(uint4);

  uint4 *d_src = nullptr;
  uint4 *d_dst = nullptr;
  uint64_t *d_sink = nullptr;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_src, bytes));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_dst, bytes));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_sink, sizeof(uint64_t)));
  EDGENG_CUDA_ABORT(cudaMemset(d_src, 0x3c, bytes));

  const int threads = 256;
  const int blocks = dev.sm_count * 16;

  edgeng::CudaEvent start, stop;
  die_if_err(start.create(dev.device_id), "event start");
  die_if_err(stop.create(dev.device_id), "event stop");

  // Warmup
  for (int i = 0; i < 5; ++i) {
    stream_readonly_vec16<<<blocks, threads>>>(d_src, d_sink, n_vec);
    stream_copy_vec16<<<blocks, threads>>>(d_dst, d_src, n_vec);
  }
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  const int iters = 30;
  EDGENG_CUDA_ABORT(cudaEventRecord(start.get()));
  for (int i = 0; i < iters; ++i) {
    stream_readonly_vec16<<<blocks, threads>>>(d_src, d_sink, n_vec);
  }
  EDGENG_CUDA_ABORT(cudaEventRecord(stop.get()));
  EDGENG_CUDA_ABORT(cudaEventSynchronize(stop.get()));
  float ro_ms = 0.0f;
  EDGENG_CUDA_ABORT(cudaEventElapsedTime(&ro_ms, start.get(), stop.get()));
  const double ro_gbs =
      (static_cast<double>(bytes) * iters) / (ro_ms * 1e-3) / 1e9;

  EDGENG_CUDA_ABORT(cudaEventRecord(start.get()));
  for (int i = 0; i < iters; ++i) {
    stream_copy_vec16<<<blocks, threads>>>(d_dst, d_src, n_vec);
  }
  EDGENG_CUDA_ABORT(cudaEventRecord(stop.get()));
  EDGENG_CUDA_ABORT(cudaEventSynchronize(stop.get()));
  float cp_ms = 0.0f;
  EDGENG_CUDA_ABORT(cudaEventElapsedTime(&cp_ms, start.get(), stop.get()));
  const double cp_gbs =
      (2.0 * static_cast<double>(bytes) * iters) / (cp_ms * 1e-3) / 1e9;

  std::printf("  GPU %d (%s, sm_%d, %d SMs, L2 %.1f MiB): "
              "Read-Only = %.1f GB/s | Copy = %.1f GB/s\n",
              dev.device_id, dev.name.c_str(), dev.sm_arch(), dev.sm_count,
              static_cast<double>(dev.l2_cache_bytes) / (1024.0 * 1024.0),
              ro_gbs, cp_gbs);

  cudaFree(d_src);
  cudaFree(d_dst);
  cudaFree(d_sink);
}

void bench_dual_allreduce(edgeng::WorkerGroup &wg, bool force_host_shm) {
  edgeng::CommConfig cfg;
  cfg.device_ids = {0, 1};
  cfg.buffer_bytes = 8 * 1024 * 1024;
  cfg.force_host_shm = force_host_shm;

  std::unique_ptr<edgeng::ICommunicator> comm;
  die_if_err(edgeng::comm::create_pcie_dual_communicator(cfg, comm),
             "create comm");

  std::printf("\n=== Dual-GPU AllReduce Benchmark [backend=%s, p2p=%s] ===\n",
              edgeng::comm_backend_kind_name(comm->active_kind()),
              comm->p2p_enabled() ? "YES" : "NO");

  const size_t max_bytes = 1024 * 1024;
  const size_t max_elems = max_bytes / sizeof(__nv_bfloat16);

  std::vector<edgeng::CudaStream> streams(2);
  std::vector<__nv_bfloat16 *> d_in(2, nullptr);
  std::vector<__nv_bfloat16 *> d_out(2, nullptr);
  std::vector<__nv_bfloat16 *> d_extra(2, nullptr);

  die_if_err(wg.run_all([&](int rank, int dev_id) -> edgeng::Status {
    die_if_err(streams[rank].create(dev_id), "create stream");
    EDGENG_CUDA_CHECK(cudaMalloc(&d_in[rank], max_bytes));
    EDGENG_CUDA_CHECK(cudaMalloc(&d_out[rank], max_bytes));
    EDGENG_CUDA_CHECK(cudaMalloc(&d_extra[rank], max_bytes));
    fill_bf16_pattern<<<64, 256, 0, streams[rank].get()>>>(
        d_in[rank], max_elems, rank == 0 ? 1.0f : 2.5f);
    fill_bf16_pattern<<<64, 256, 0, streams[rank].get()>>>(d_extra[rank],
                                                           max_elems, 0.5f);
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(streams[rank].get()));
    return edgeng::Status::ok();
  }),
             "alloc comm buffers");

  const std::vector<size_t> test_bytes = {
      4 * 1024,  8 * 1024,  16 * 1024,  24 * 1024,
      48 * 1024, 64 * 1024, 256 * 1024, 1024 * 1024,
  };

  std::printf("  %-10s | %-13s | %-15s | %-15s | %-10s\n", "Size", "Eager (us)",
              "Graph-40 (us)", "Split-40 (us)", "Verify");
  std::printf("  -----------+---------------+-----------------+---------------"
              "--+-----------\n");

  for (size_t bytes : test_bytes) {
    const size_t elems = bytes / sizeof(__nv_bfloat16);

    // 1. Correctness check (fused all_reduce_sum).
    die_if_err(wg.run_all([&](int rank, int) -> edgeng::Status {
      auto st =
          comm->all_reduce_sum(d_in[rank], d_out[rank], elems,
                               edgeng::DType::BF16, rank, streams[rank].get());
      if (!st.is_ok())
        return st;
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(streams[rank].get()));
      return edgeng::Status::ok();
    }),
               "verify all_reduce_sum");

    std::vector<__nv_bfloat16> h_out(elems);
    EDGENG_CUDA_ABORT(cudaSetDevice(0));
    EDGENG_CUDA_ABORT(
        cudaMemcpy(h_out.data(), d_out[0], bytes, cudaMemcpyDeviceToHost));
    bool ok = true;
    for (size_t i = 0; i < elems; ++i) {
      float expected = (1.0f + static_cast<float>(i % 17) * 0.125f) +
                       (2.5f + static_cast<float>(i % 17) * 0.125f);
      float got = __bfloat162float(h_out[i]);
      if (std::fabs(got - expected) > 1e-2f) {
        ok = false;
        break;
      }
    }

    // 2. Eager timing (200 iterations).
    const int eager_iters = 200;
    for (int w = 0; w < 20; ++w) {
      die_if_err(wg.run_all([&](int rank, int) -> edgeng::Status {
        auto st = comm->all_reduce_sum(d_in[rank], d_out[rank], elems,
                                       edgeng::DType::BF16, rank,
                                       streams[rank].get());
        if (!st.is_ok())
          return st;
        EDGENG_CUDA_CHECK(cudaStreamSynchronize(streams[rank].get()));
        return edgeng::Status::ok();
      }),
                 "eager warmup");
    }

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < eager_iters; ++it) {
      die_if_err(wg.run_all([&](int rank, int) -> edgeng::Status {
        auto st = comm->all_reduce_sum(d_in[rank], d_out[rank], elems,
                                       edgeng::DType::BF16, rank,
                                       streams[rank].get());
        if (!st.is_ok())
          return st;
        EDGENG_CUDA_CHECK(cudaStreamSynchronize(streams[rank].get()));
        return edgeng::Status::ok();
      }),
                 "eager bench");
    }
    auto t1 = std::chrono::steady_clock::now();
    const double eager_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() /
        eager_iters;

    // 3. CUDA Graph capture of 40 consecutive AllReduce ops (mirrors 40-layer
    // decode graph) replayed 50 times (= 2,000 AllReduces) to measure pure
    // device-side latency without per-op host launch overhead.
    constexpr int kLayersInGraph = 40;
    constexpr int kGraphReplays = 50;
    std::vector<cudaGraph_t> graphs(2, nullptr);
    std::vector<cudaGraphExec_t> execs(2, nullptr);

    die_if_err(wg.run_all([&](int rank, int) -> edgeng::Status {
      EDGENG_CUDA_CHECK(cudaStreamBeginCapture(
          streams[rank].get(), cudaStreamCaptureModeThreadLocal));
      for (int l = 0; l < kLayersInGraph; ++l) {
        auto st = comm->all_reduce_sum(d_in[rank], d_out[rank], elems,
                                       edgeng::DType::BF16, rank,
                                       streams[rank].get());
        if (!st.is_ok())
          return st;
      }
      EDGENG_CUDA_CHECK(
          cudaStreamEndCapture(streams[rank].get(), &graphs[rank]));
      EDGENG_CUDA_CHECK(cudaGraphInstantiate(&execs[rank], graphs[rank],
                                             nullptr, nullptr, 0));
      return edgeng::Status::ok();
    }),
               "capture fused graph");

    // Warmup replay
    for (int w = 0; w < 5; ++w) {
      die_if_err(wg.run_all([&](int rank, int) -> edgeng::Status {
        EDGENG_CUDA_CHECK(cudaGraphLaunch(execs[rank], streams[rank].get()));
        EDGENG_CUDA_CHECK(cudaStreamSynchronize(streams[rank].get()));
        return edgeng::Status::ok();
      }),
                 "graph warmup");
    }

    auto g0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kGraphReplays; ++r) {
      die_if_err(wg.run_all([&](int rank, int) -> edgeng::Status {
        EDGENG_CUDA_CHECK(cudaGraphLaunch(execs[rank], streams[rank].get()));
        EDGENG_CUDA_CHECK(cudaStreamSynchronize(streams[rank].get()));
        return edgeng::Status::ok();
      }),
                 "graph replay");
    }
    auto g1 = std::chrono::steady_clock::now();
    const double graph_us =
        std::chrono::duration<double, std::micro>(g1 - g0).count() /
        (kGraphReplays * kLayersInGraph);

    // 4. Split-phase (Push + WaitReduce with extra_add_buf) Graph capture.
    std::vector<cudaGraph_t> sgraphs(2, nullptr);
    std::vector<cudaGraphExec_t> sexecs(2, nullptr);
    die_if_err(wg.run_all([&](int rank, int) -> edgeng::Status {
      EDGENG_CUDA_CHECK(cudaStreamBeginCapture(
          streams[rank].get(), cudaStreamCaptureModeThreadLocal));
      for (int l = 0; l < kLayersInGraph; ++l) {
        auto st = comm->all_reduce_push(d_in[rank], elems, edgeng::DType::BF16,
                                        rank, streams[rank].get());
        if (!st.is_ok())
          return st;
        st = comm->all_reduce_wait_reduce(
            d_in[rank], d_extra[rank], d_out[rank], elems, edgeng::DType::BF16,
            rank, streams[rank].get());
        if (!st.is_ok())
          return st;
      }
      EDGENG_CUDA_CHECK(
          cudaStreamEndCapture(streams[rank].get(), &sgraphs[rank]));
      EDGENG_CUDA_CHECK(cudaGraphInstantiate(&sexecs[rank], sgraphs[rank],
                                             nullptr, nullptr, 0));
      return edgeng::Status::ok();
    }),
               "capture split graph");

    auto s0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kGraphReplays; ++r) {
      die_if_err(wg.run_all([&](int rank, int) -> edgeng::Status {
        EDGENG_CUDA_CHECK(cudaGraphLaunch(sexecs[rank], streams[rank].get()));
        EDGENG_CUDA_CHECK(cudaStreamSynchronize(streams[rank].get()));
        return edgeng::Status::ok();
      }),
                 "split graph replay");
    }
    auto s1 = std::chrono::steady_clock::now();
    const double split_us =
        std::chrono::duration<double, std::micro>(s1 - s0).count() /
        (kGraphReplays * kLayersInGraph);

    die_if_err(wg.run_all([&](int rank, int) -> edgeng::Status {
      cudaGraphExecDestroy(execs[rank]);
      cudaGraphDestroy(graphs[rank]);
      cudaGraphExecDestroy(sexecs[rank]);
      cudaGraphDestroy(sgraphs[rank]);
      return edgeng::Status::ok();
    }),
               "destroy graphs");

    char size_str[32];
    if (bytes >= 1024 * 1024) {
      std::snprintf(size_str, sizeof(size_str), "%zu MB",
                    bytes / (1024 * 1024));
    } else {
      std::snprintf(size_str, sizeof(size_str), "%zu KB", bytes / 1024);
    }
    std::printf("  %-10s | %11.2f us | %13.2f us | %13.2f us | %-10s\n",
                size_str, eager_us, graph_us, split_us, ok ? "PASS" : "FAIL");
    std::fflush(stdout);
  }

  die_if_err(wg.run_all([&](int rank, int) -> edgeng::Status {
    cudaFree(d_in[rank]);
    cudaFree(d_out[rank]);
    cudaFree(d_extra[rank]);
    streams[rank].reset();
    return edgeng::Status::ok();
  }),
             "free comm buffers");
}

void bench_host_ple_lookup() {
  std::printf(
      "\n=== Host RAM Random Lookup + H2D (PLE N-gram Simulation) ===\n");
  // Allocate 2 GiB table (exceeds CPU LLC by >50x to measure real DRAM random
  // latency) and gather 16 heads x 128 bytes = 2 KB per token.
  const size_t table_bytes = 2ULL * 1024 * 1024 * 1024;
  const size_t entry_bytes = 128;
  const size_t num_entries = table_bytes / entry_bytes;
  std::vector<uint8_t> table(table_bytes, 0x2a);

  const int max_tokens = 16;
  const int heads = 16;
  const size_t max_gather_bytes = max_tokens * heads * entry_bytes;

  uint8_t *h_pinned = nullptr;
  uint8_t *d_dst = nullptr;
  EDGENG_CUDA_ABORT(cudaSetDevice(0));
  EDGENG_CUDA_ABORT(
      cudaHostAlloc(&h_pinned, max_gather_bytes, cudaHostAllocDefault));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_dst, max_gather_bytes));
  edgeng::CudaStream stream;
  die_if_err(stream.create(0), "ple h2d stream");

  for (int tokens : {1, 4, 6, 8}) {
    const size_t bytes = static_cast<size_t>(tokens) * heads * entry_bytes;
    const int iters = 1000;
    uint64_t seed = 0x9e3779b97f4a7c15ULL;

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
      for (int t = 0; t < tokens * heads; ++t) {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        const size_t idx = (seed * 0x2545F4914F6CDD1DULL) % num_entries;
        std::memcpy(h_pinned + t * entry_bytes,
                    table.data() + idx * entry_bytes, entry_bytes);
      }
      EDGENG_CUDA_ABORT(cudaMemcpyAsync(d_dst, h_pinned, bytes,
                                        cudaMemcpyHostToDevice, stream.get()));
      EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream.get()));
    }
    auto t1 = std::chrono::steady_clock::now();
    const double us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    std::printf("  tokens=%2d (%2zu KB): gather + H2D = %6.2f us\n", tokens,
                bytes / 1024, us);
  }

  cudaFree(d_dst);
  cudaFreeHost(h_pinned);
}

} // namespace

int main() {
  std::vector<edgeng::DeviceInfo> devs;
  die_if_err(edgeng::probe_devices(devs), "probe_devices");

  std::printf("=== EdgeNG Phase 0 Hardware & Topology Benchmark ===\n");
  std::printf("Detected %zu CUDA device(s):\n", devs.size());
  for (const auto &d : devs) {
    bench_memory_bandwidth(d);
  }

  if (devs.size() >= 2) {
    const bool p2p_01 = edgeng::can_access_peer(0, 1);
    const bool p2p_10 = edgeng::can_access_peer(1, 0);
    int host_atomic_0 = 0, host_atomic_1 = 0;
    cudaDeviceGetAttribute(&host_atomic_0, cudaDevAttrHostNativeAtomicSupported,
                           0);
    cudaDeviceGetAttribute(&host_atomic_1, cudaDevAttrHostNativeAtomicSupported,
                           1);
    std::printf("\nP2P Capability: GPU0->GPU1 = %s, GPU1->GPU0 = %s | "
                "HostNativeAtomic = (%d, %d)\n",
                p2p_01 ? "YES" : "NO", p2p_10 ? "YES" : "NO", host_atomic_0,
                host_atomic_1);
    std::fflush(stdout);

    edgeng::WorkerGroup wg;
    die_if_err(wg.start({0, 1}), "start WorkerGroup");

    if (p2p_01 && p2p_10) {
      bench_dual_allreduce(wg, /*force_host_shm=*/false);
    }
    bench_dual_allreduce(wg, /*force_host_shm=*/true);
    wg.stop();
  } else {
    std::printf("\nSkipping dual-GPU comm benchmark (fewer than 2 GPUs).\n");
  }

  bench_host_ple_lookup();
  return 0;
}
