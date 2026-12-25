#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/models/qwen4_moe/arch_dispatch.h"

namespace {

using namespace edgeng::models::qwen4_moe;

constexpr double kMeasuredReadOnlyGbs = 721.8;

void die_if_err(const edgeng::Status &st, const char *ctx) {
  if (!st.is_ok()) {
    std::fprintf(stderr, "ERROR [%s]: %s\n", ctx, st.message.c_str());
    std::exit(1);
  }
}

template <typename KernelsT, typename Qwen4T>
edgeng::Status run_bench(const KernelsT &kops, const Qwen4T &qops) {
  using KvElem = typename Qwen4T::KvElem;
  using KvScale = typename Qwen4T::KvScale;
  using IdxElem = typename Qwen4T::IdxElem;
  using IdxScale = typename Qwen4T::IdxScale;
  using PagedKvCache = typename Qwen4T::PagedKvCache;
  using SparseAttnWs = typename Qwen4T::SparseAttnWs;

  SparseAttnConfig cfg{}; // Qwen4-35B-A3B Plan-B TP2: H_q=8, H_kv=1, D=256
  constexpr int32_t kNumLayers = 10;
  constexpr int32_t kMaxKvLen = 131072; // 128K context!
  constexpr int32_t kMaxPages = kMaxKvLen / kKvPageSize;
  constexpr int32_t kMaxCompBlocks = kMaxKvLen / 4; // 32768 blocks
  constexpr int32_t kMaxPrefillT = 4096;

  constexpr int32_t kPhysPagesPerLayer = 2048 / kKvPageSize; // 128 pages/layer
  std::vector<PagedKvCache> kvs(kNumLayers);
  for (int l = 0; l < kNumLayers; ++l) {
    kvs[l].num_pages = kPhysPagesPerLayer;
    const size_t kv_bytes = static_cast<size_t>(kPhysPagesPerLayer) *
                            cfg.num_kv_heads * kKvPageSize * cfg.head_dim;
    const size_t sc_elems = static_cast<size_t>(kPhysPagesPerLayer) *
                            cfg.num_kv_heads * kKvPageSize;
    EDGENG_CUDA_ABORT(cudaMalloc(&kvs[l].k_cache, kv_bytes));
    EDGENG_CUDA_ABORT(cudaMalloc(&kvs[l].v_cache, kv_bytes));
    EDGENG_CUDA_ABORT(cudaMalloc(&kvs[l].k_scales, sc_elems * 4));
    EDGENG_CUDA_ABORT(cudaMalloc(&kvs[l].v_scales, sc_elems * 4));
    EDGENG_CUDA_ABORT(cudaMemset(kvs[l].k_cache, 17, kv_bytes));
    EDGENG_CUDA_ABORT(cudaMemset(kvs[l].v_cache, 19, kv_bytes));
    std::vector<float> ones(sc_elems, 0.02f);
    EDGENG_CUDA_ABORT(cudaMemcpy(kvs[l].k_scales, ones.data(), sc_elems * 4,
                                 cudaMemcpyHostToDevice));
    EDGENG_CUDA_ABORT(cudaMemcpy(kvs[l].v_scales, ones.data(), sc_elems * 4,
                                 cudaMemcpyHostToDevice));
  }

  // Page table wraps modulo kPhysPagesPerLayer for 128K sparse test.
  std::vector<int32_t> h_pt(kMaxPages);
  for (int i = 0; i < kMaxPages; ++i)
    h_pt[i] = i % kPhysPagesPerLayer;
  int32_t *d_pt = nullptr;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_pt, h_pt.size() * 4));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice));

  KvElem *d_q_i8;
  IdxElem *d_q_idx, *d_k_comp;
  KvScale *d_q_sc;
  IdxScale *d_q_idx_sc, *d_k_comp_sc;
  void *d_out_q = nullptr, *d_out_sc = nullptr;
  __nv_bfloat16 *d_gate, *d_out_bf16;
  uint8_t *d_flush;

  EDGENG_CUDA_ABORT(cudaMalloc(&d_q_i8, static_cast<size_t>(kMaxPrefillT) *
                                            cfg.num_q_heads * cfg.head_dim *
                                            sizeof(KvElem)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_q_sc, static_cast<size_t>(kMaxPrefillT) *
                                            cfg.num_q_heads * sizeof(KvScale)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_gate, static_cast<size_t>(kMaxPrefillT) *
                                            cfg.num_q_heads * cfg.head_dim *
                                            2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_out_bf16, static_cast<size_t>(kMaxPrefillT) *
                                                cfg.num_q_heads * cfg.head_dim *
                                                2));
  EDGENG_CUDA_ABORT(cudaMalloc(
      &d_out_q,
      kops.act_data_bytes(kMaxPrefillT, cfg.num_q_heads * cfg.head_dim)));
  EDGENG_CUDA_ABORT(cudaMalloc(
      &d_out_sc,
      kops.act_scale_bytes(kMaxPrefillT, cfg.num_q_heads * cfg.head_dim)));
  const auto out_quant = kops.bind_act(d_out_q, d_out_sc);
  EDGENG_CUDA_ABORT(cudaMalloc(&d_q_idx, 8 * 4 * 128));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_q_idx_sc, 8 * 4 * 4));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&d_k_comp, static_cast<size_t>(kMaxCompBlocks) * 128));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_k_comp_sc, kMaxCompBlocks * 4));
  constexpr size_t kFlushBytes = 32ULL * 1024 * 1024;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_flush, kFlushBytes));

  EDGENG_CUDA_ABORT(
      cudaMemset(d_q_i8, 11, static_cast<size_t>(kMaxPrefillT) * 2048));
  EDGENG_CUDA_ABORT(
      cudaMemset(d_gate, 0x3c, static_cast<size_t>(kMaxPrefillT) * 4096));
  EDGENG_CUDA_ABORT(cudaMemset(d_q_idx, 13, 8 * 512));
  {
    // Pseudo-random compressed keys for realistic histogram Top-K distribution.
    std::vector<int8_t> h_kc(static_cast<size_t>(kMaxCompBlocks) * 128);
    uint32_t rng = 0x12345678u;
    for (size_t i = 0; i < h_kc.size(); ++i) {
      rng = rng * 1664525u + 1013904223u;
      h_kc[i] = static_cast<int8_t>((rng >> 24) - 128);
    }
    EDGENG_CUDA_ABORT(
        cudaMemcpy(d_k_comp, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice));
  }
  {
    std::vector<float> sc(kMaxCompBlocks, 0.02f);
    EDGENG_CUDA_ABORT(cudaMemcpy(d_q_sc, sc.data(),
                                 static_cast<size_t>(kMaxPrefillT) * 8 * 4,
                                 cudaMemcpyHostToDevice));
    EDGENG_CUDA_ABORT(
        cudaMemcpy(d_q_idx_sc, sc.data(), 8 * 4 * 4, cudaMemcpyHostToDevice));
    EDGENG_CUDA_ABORT(cudaMemcpy(d_k_comp_sc, sc.data(), kMaxCompBlocks * 4,
                                 cudaMemcpyHostToDevice));
  }

  SparseAttnWs ws{};
  ws.max_splits = 64;
  ws.max_comp_blocks = kMaxCompBlocks;
  ws.combine_bf16 = d_out_bf16;
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.split_o, 8ULL * 8 * 64 * 256 * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.split_m, 8ULL * 8 * 64 * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.split_l, 8ULL * 8 * 64 * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.idx_scores, 8ULL * kMaxCompBlocks * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.selected_blocks, 8ULL * 512 * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.combine_sync, 8ULL * 2 * 4));
  EDGENG_CUDA_ABORT(cudaMemset(ws.combine_sync, 0, 8ULL * 2 * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.idx_scratch, 8ULL * 272 * 4));
  EDGENG_CUDA_ABORT(cudaMemset(ws.idx_scratch, 0, 8ULL * 272 * 4));

  edgeng::CudaStream stream;
  die_if_err(stream.create(0), "stream");
  edgeng::CudaEvent start, stop;
  die_if_err(start.create(0), "start");
  die_if_err(stop.create(0), "stop");

  std::printf("\n=== sm_86 TP2 INT8 KV Sparse Attention Benchmark (10 Layers, "
              "Cold L2) ===\n");
  std::printf("  %-30s | %9s | %9s | %10s | %9s\n", "Scenario", "10L(us)",
              "1L(us)", "KV_EffBW", "%RO_Roof");
  std::printf("  -------------------------------+-----------+-----------+-----"
              "-------+----------\n");

  struct DecodeCase {
    const char *name;
    int32_t kv_len;
    int32_t T;
    bool sparse;
    bool shared_sparse;
  };
  const std::vector<DecodeCase> cases = {
      {"Dense  Decode  2K  (T=1)", 2048, 1, false, false},
      {"Dense  Verify  2K  (T=6)", 2048, 6, false, false},
      {"Sparse Decode 32K  (T=1)", 32768, 1, true, false},
      {"Sparse Verify 32K  (T=6)", 32768, 6, true, false},
      {"Sparse Shared 32K  (T=6)", 32768, 6, true, true},
      {"Sparse Decode 128K (T=1)", 131072, 1, true, false},
      {"Sparse Verify 128K (T=6)", 131072, 6, true, false},
      {"Sparse Shared 128K (T=6)", 131072, 6, true, true},
  };

  for (const auto &c : cases) {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    EDGENG_CUDA_ABORT(
        cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal));
    for (int l = 0; l < kNumLayers; ++l) {
      if (c.sparse) {
        die_if_err(qops.launch_indexer_topk_blocks(
                       {.q_idx_quant = d_q_idx,
                        .q_idx_scales = d_q_idx_sc,
                        .k_comp_quant = d_k_comp,
                        .k_comp_scale = d_k_comp_sc,
                        .num_tokens = c.T,
                        .num_comp_blocks = c.kv_len / 4,
                        .top_k_blocks = 512,
                        .local_keep_blocks = 32,
                        .ws = &ws,
                        .cfg = &cfg,
                        .shared_across_tokens = c.shared_sparse},
                       stream.get()),
                   "indexer");
      }
      die_if_err(
          qops.launch_kv_flash_decode(
              {.q_quant = d_q_i8,
               .q_scales = d_q_sc,
               .q_gate = d_gate,
               .kv = &kvs[l],
               .page_table = d_pt,
               .kv_len = c.kv_len,
               .selected_blocks = c.sparse ? ws.selected_blocks : nullptr,
               .num_selected_blocks = c.sparse ? 512 : 0,
               .num_tokens = c.T,
               .out_quant = out_quant,
               .ws = &ws,
               .cfg = &cfg,
               .shared_selected_blocks = c.shared_sparse},
              stream.get()),
          "decode");
    }
    EDGENG_CUDA_ABORT(cudaStreamEndCapture(stream.get(), &graph));
    EDGENG_CUDA_ABORT(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int i = 0; i < 5; ++i)
      EDGENG_CUDA_ABORT(cudaGraphLaunch(exec, stream.get()));
    EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream.get()));

    double tot_ms = 0.0;
    constexpr int kIters = 25;
    for (int i = 0; i < kIters; ++i) {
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
    const double us_10l = (tot_ms / kIters) * 1000.0;
    const double kv_bytes_10l =
        static_cast<double>(kNumLayers) * 2048.0 * 520.0 +
        (c.sparse ? static_cast<double>(kNumLayers) * (c.kv_len / 4.0) * 132.0
                  : 0.0);
    const double eff_bw = (kv_bytes_10l / (us_10l * 1e-6)) / 1e9;
    std::printf("  %-30s | %9.1f | %9.2f | %7.1f GB/s | %8.1f%%\n", c.name,
                us_10l, us_10l / kNumLayers, eff_bw,
                100.0 * eff_bw / kMeasuredReadOnlyGbs);

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
  }

  // Prefill Dual-INT8 TC FlashAttention-2 benchmark (1 layer, T=512, 2048,
  // 4096).
  constexpr double kInt8TcPeakTops = 238.0;
  std::printf("\n=== sm_86 Causal Dual-INT8-TC Prefill Attention (1 Layer, "
              "H_q=8, D=256) ===\n");
  for (int32_t T : {512, 2048, 4096}) {
    for (int i = 0; i < 5; ++i) {
      die_if_err(qops.launch_kv_prefill_attn(d_q_i8, d_q_sc, d_gate, kvs[0],
                                             d_pt, T, T, d_out_bf16, nullptr,
                                             cfg, stream.get()),
                 "prefill warmup");
    }
    EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream.get()));
    double tot_ms = 0.0;
    constexpr int kIters = 20;
    for (int i = 0; i < kIters; ++i) {
      EDGENG_CUDA_ABORT(cudaEventRecord(start.get(), stream.get()));
      die_if_err(qops.launch_kv_prefill_attn(d_q_i8, d_q_sc, d_gate, kvs[0],
                                             d_pt, T, T, d_out_bf16, nullptr,
                                             cfg, stream.get()),
                 "prefill bench");
      EDGENG_CUDA_ABORT(cudaEventRecord(stop.get(), stream.get()));
      EDGENG_CUDA_ABORT(cudaEventSynchronize(stop.get()));
      float ms = 0.0f;
      EDGENG_CUDA_ABORT(cudaEventElapsedTime(&ms, start.get(), stop.get()));
      tot_ms += ms;
    }
    const double us = (tot_ms / kIters) * 1000.0;
    // Causal attention FLOPs = 2 * H_q * (T^2 / 2) * D * 2 = 2 * H_q * T^2 * D
    const double flops =
        2.0 * cfg.num_q_heads * static_cast<double>(T) * T * cfg.head_dim;
    const double tflops = (flops / (us * 1e-6)) / 1e12;
    const double sol_us = (flops / (kInt8TcPeakTops * 1e12)) * 1e6;
    std::printf("  Causal Prefill T=%-4d : %8.2f us (SoL %6.2f us) | %6.2f "
                "TFLOPS (%5.1f%% of 238 TOPS)\n",
                T, us, sol_us, tflops, 100.0 * tflops / kInt8TcPeakTops);
  }

  // Fused GPU-Hot + Host-UVA-Cold Sparse Attention benchmark (10 Layers,
  // Top-2048 blocks, sweeping Cold Host Page ratio 0% / 25% / 50% / 100%!).
  {
    constexpr int32_t kCtx = 32768;
    constexpr int32_t kPages = kCtx / kKvPageSize;
    const size_t kv_pg_bytes =
        static_cast<size_t>(cfg.num_kv_heads) * kKvPageSize * cfg.head_dim;
    const size_t sc_pg_bytes =
        static_cast<size_t>(cfg.num_kv_heads) * kKvPageSize * sizeof(float);
    const size_t host_stride =
        (2 * kv_pg_bytes + 2 * sc_pg_bytes + 512 + 16 + 63) & ~63ULL;
    uint8_t *h_uva_cpu = nullptr;
    void *h_uva_dev = nullptr;
    EDGENG_CUDA_ABORT(cudaHostAlloc(&h_uva_cpu,
                                    static_cast<size_t>(kPages) * host_stride,
                                    cudaHostAllocMapped));
    EDGENG_CUDA_ABORT(cudaHostGetDevicePointer(&h_uva_dev, h_uva_cpu, 0));

    int32_t *d_sel_fixed = nullptr;
    int32_t *d_pt_mix = nullptr;
    EDGENG_CUDA_ABORT(cudaMalloc(&d_sel_fixed, 512 * sizeof(int32_t)));
    EDGENG_CUDA_ABORT(cudaMalloc(&d_pt_mix, kPages * sizeof(int32_t)));
    std::vector<int32_t> h_sel_f(512);
    for (int i = 0; i < 512; ++i)
      h_sel_f[i] = i * 16; // 1 block per 4 pages across 32K
    EDGENG_CUDA_ABORT(cudaMemcpy(d_sel_fixed, h_sel_f.data(),
                                 512 * sizeof(int32_t),
                                 cudaMemcpyHostToDevice));

    std::printf(
        "\n=== sm_86 Fused GPU+Host-UVA Sparse FlashDecode (10L, Top-2048, "
        "0 VRAM staging) ===\n");
    for (int32_t T : {1, 4}) {
      for (int cold_pct : {0, 25, 50, 100}) {
        std::vector<int32_t> h_pt_m(kPages);
        for (int p = 0; p < kPages; ++p) {
          const bool is_cold = ((p % 100) < cold_pct);
          h_pt_m[p] = is_cold ? -(p + 1) : p;
        }
        EDGENG_CUDA_ABORT(cudaMemcpy(d_pt_mix, h_pt_m.data(),
                                     kPages * sizeof(int32_t),
                                     cudaMemcpyHostToDevice));
        auto kv_u = kvs[0];
        if (cold_pct > 0) {
          kv_u.host_kv_uva = static_cast<const uint8_t *>(h_uva_dev);
          kv_u.host_page_stride = host_stride;
        }
        for (int w = 0; w < 3; ++w) {
          die_if_err(
              qops.launch_kv_flash_decode({.q_quant = d_q_i8,
                                           .q_scales = d_q_sc,
                                           .q_gate = d_gate,
                                           .kv = &kv_u,
                                           .page_table = d_pt_mix,
                                           .kv_len = kCtx,
                                           .selected_blocks = d_sel_fixed,
                                           .num_selected_blocks = 512,
                                           .num_tokens = T,
                                           .out_quant = out_quant,
                                           .ws = &ws,
                                           .cfg = &cfg,
                                           .shared_selected_blocks = (T > 1)},
                                          stream.get()),
              "uva warmup");
        }
        EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream.get()));
        double tot_ms = 0.0;
        constexpr int kIters = 20;
        for (int it = 0; it < kIters; ++it) {
          EDGENG_CUDA_ABORT(
              cudaMemsetAsync(d_flush, it & 0xFF, kFlushBytes, stream.get()));
          EDGENG_CUDA_ABORT(cudaEventRecord(start.get(), stream.get()));
          for (int l = 0; l < kNumLayers; ++l) {
            auto kv_l = kvs[l];
            if (cold_pct > 0) {
              kv_l.host_kv_uva = static_cast<const uint8_t *>(h_uva_dev);
              kv_l.host_page_stride = host_stride;
            }
            die_if_err(
                qops.launch_kv_flash_decode({.q_quant = d_q_i8,
                                             .q_scales = d_q_sc,
                                             .q_gate = d_gate,
                                             .kv = &kv_l,
                                             .page_table = d_pt_mix,
                                             .kv_len = kCtx,
                                             .selected_blocks = d_sel_fixed,
                                             .num_selected_blocks = 512,
                                             .num_tokens = T,
                                             .out_quant = out_quant,
                                             .ws = &ws,
                                             .cfg = &cfg,
                                             .shared_selected_blocks = (T > 1)},
                                            stream.get()),
                "uva bench");
          }
          EDGENG_CUDA_ABORT(cudaEventRecord(stop.get(), stream.get()));
          EDGENG_CUDA_ABORT(cudaEventSynchronize(stop.get()));
          float ms = 0.0f;
          EDGENG_CUDA_ABORT(cudaEventElapsedTime(&ms, start.get(), stop.get()));
          tot_ms += ms;
        }
        const double us_10l = (tot_ms / kIters) * 1000.0;
        std::printf("  T=%d | ColdHost=%3d%% : 10L=%7.1f us (%6.1f us/layer) | "
                    "cold_read=%5.1f KiB/layer\n",
                    T, cold_pct, us_10l, us_10l / kNumLayers,
                    2048.0 * 520.0 * (cold_pct / 100.0) / 1024.0);
      }
    }
    cudaFree(d_sel_fixed);
    cudaFree(d_pt_mix);
    cudaFreeHost(h_uva_cpu);
  }

  for (auto &kv : kvs) {
    cudaFree(kv.k_cache);
    cudaFree(kv.v_cache);
    cudaFree(kv.k_scales);
    cudaFree(kv.v_scales);
  }
  cudaFree(d_pt);
  cudaFree(d_q_i8);
  cudaFree(d_q_sc);
  cudaFree(d_gate);
  cudaFree(d_out_bf16);
  cudaFree(d_out_q);
  cudaFree(d_out_sc);
  cudaFree(d_q_idx);
  cudaFree(d_q_idx_sc);
  cudaFree(d_k_comp);
  cudaFree(d_k_comp_sc);
  cudaFree(d_flush);
  cudaFree(ws.split_o);
  cudaFree(ws.split_m);
  cudaFree(ws.split_l);
  cudaFree(ws.idx_scores);
  cudaFree(ws.selected_blocks);
  cudaFree(ws.combine_sync);
  cudaFree(ws.idx_scratch);
  return edgeng::Status::ok();
}

} // namespace

int main() {
  die_if_err(dispatch_current_device_qwen4_arch(
                 [](const auto &kops, const auto &qops) {
                   return run_bench(kops, qops);
                 }),
             "dispatch_current_device_qwen4_arch");
  return 0;
}
