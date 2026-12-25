#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/models/qwen4_moe/arch_dispatch.h"
#include "edgeng/models/qwen4_moe/qwen4_ops.h"

using edgeng::kernels::kTp2TopK;
using edgeng::kernels::LocalTopKPacket;
using namespace edgeng::models::qwen4_moe;

namespace {

template <typename Fn>
float bench_us(Fn &&fn, int warmup, int iters, cudaStream_t stream) {
  for (int i = 0; i < warmup; ++i) {
    fn();
  }
  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  cudaEventRecord(ev0, stream);
  for (int i = 0; i < iters; ++i) {
    fn();
  }
  cudaEventRecord(ev1, stream);
  cudaEventSynchronize(ev1);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, ev0, ev1);
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  return (ms * 1000.0f) / static_cast<float>(iters);
}

} // namespace

template <typename Qwen4T> edgeng::Status run_bench(const Qwen4T &qops) {
  constexpr int32_t kHqL = 8;
  constexpr int32_t kHkvL = 1;
  constexpr int32_t kD = 128;
  constexpr int32_t kWin = 2048;
  constexpr int32_t kRingCap = 2048;
  constexpr int32_t kV = 248320;
  constexpr int32_t kRank = 256;
  constexpr int32_t kTopK = 16;
  constexpr double kPeakBwGBs = 760.0;

  cudaStream_t stream = nullptr;
  cudaStreamCreate(&stream);

  // Allocate ring buffers for B=2 slots + draft Q/K/V + workspace.
  constexpr int32_t kMaxB = 2;
  constexpr int32_t kMaxW = 8;
  const size_t ring_elems = static_cast<size_t>(kRingCap) * kHkvL * kD;
  __nv_bfloat16 *d_k_rings_h[kMaxB], *d_v_rings_h[kMaxB];
  for (int b = 0; b < kMaxB; ++b) {
    cudaMalloc(&d_k_rings_h[b], ring_elems * sizeof(__nv_bfloat16));
    cudaMalloc(&d_v_rings_h[b], ring_elems * sizeof(__nv_bfloat16));
    cudaMemset(d_k_rings_h[b], 0, ring_elems * sizeof(__nv_bfloat16));
    cudaMemset(d_v_rings_h[b], 0, ring_elems * sizeof(__nv_bfloat16));
  }
  __nv_bfloat16 **d_k_rings = nullptr, **d_v_rings = nullptr;
  cudaMalloc(&d_k_rings, kMaxB * sizeof(void *));
  cudaMalloc(&d_v_rings, kMaxB * sizeof(void *));
  cudaMemcpy(d_k_rings, d_k_rings_h, kMaxB * sizeof(void *),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_v_rings, d_v_rings_h, kMaxB * sizeof(void *),
             cudaMemcpyHostToDevice);

  __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
  cudaMalloc(&d_q, kMaxB * kMaxW * kHqL * kD * sizeof(__nv_bfloat16));
  cudaMalloc(&d_k, kMaxB * kMaxW * kHkvL * kD * sizeof(__nv_bfloat16));
  cudaMalloc(&d_v, kMaxB * kMaxW * kHkvL * kD * sizeof(__nv_bfloat16));
  cudaMalloc(&d_o, kMaxB * kMaxW * kHqL * kD * sizeof(__nv_bfloat16));
  cudaMemset(d_q, 0, kMaxB * kMaxW * kHqL * kD * sizeof(__nv_bfloat16));
  cudaMemset(d_k, 0, kMaxB * kMaxW * kHkvL * kD * sizeof(__nv_bfloat16));
  cudaMemset(d_v, 0, kMaxB * kMaxW * kHkvL * kD * sizeof(__nv_bfloat16));

  int32_t *d_pref = nullptr;
  cudaMalloc(&d_pref, kMaxB * sizeof(int32_t));
  const int32_t h_pref[kMaxB] = {4096, 4096};
  cudaMemcpy(d_pref, h_pref, sizeof(h_pref), cudaMemcpyHostToDevice);

  DFlash2Workspace ws{};
  const size_t part_cnt =
      static_cast<size_t>(kMaxB) * kMaxW * kHqL * kDFlash2AttnSplits;
  cudaMalloc(&ws.attn_part_m, part_cnt * sizeof(float));
  cudaMalloc(&ws.attn_part_l, part_cnt * sizeof(float));
  cudaMalloc(&ws.attn_part_o, part_cnt * kD * sizeof(float));
  cudaMalloc(&ws.cand_ids, kMaxB * 7 * kTopK * sizeof(int32_t));
  cudaMalloc(&ws.unary_logits, kMaxB * 7 * kTopK * sizeof(float));
  cudaMalloc(&ws.edge_scores, kMaxB * 7 * kTopK * kTopK * sizeof(float));

  // Selector Host UVA codebooks (exact 242.5 MiB production geometry).
  const size_t cb_bytes =
      static_cast<size_t>(kV) * kRank * sizeof(__nv_bfloat16);
  __nv_bfloat16 *h_pred = nullptr, *h_succ = nullptr;
  __nv_bfloat16 *d_pred_uva = nullptr, *d_succ_uva = nullptr;
  cudaHostAlloc(&h_pred, cb_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
  cudaHostAlloc(&h_succ, cb_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
  std::memset(h_pred, 0, cb_bytes);
  std::memset(h_succ, 0, cb_bytes);
  cudaHostGetDevicePointer(&d_pred_uva, h_pred, 0);
  cudaHostGetDevicePointer(&d_succ_uva, h_succ, 0);

  std::vector<LocalTopKPacket> h_p0(kMaxB * 7), h_p1(kMaxB * 7);
  for (int r = 0; r < kMaxB * 7; ++r) {
    for (int k = 0; k < kTp2TopK; ++k) {
      h_p0[r].topk_ids[k] = (r * 997 + k * 7919) % kV;
      h_p0[r].topk_logits[k] = 10.0f - 0.1f * k;
      h_p1[r].topk_ids[k] = (r * 1301 + k * 6131 + 12345) % kV;
      h_p1[r].topk_logits[k] = 9.9f - 0.1f * k;
    }
  }
  LocalTopKPacket *d_p0 = nullptr, *d_p1 = nullptr;
  cudaMalloc(&d_p0, h_p0.size() * sizeof(LocalTopKPacket));
  cudaMalloc(&d_p1, h_p1.size() * sizeof(LocalTopKPacket));
  cudaMemcpy(d_p0, h_p0.data(), h_p0.size() * sizeof(LocalTopKPacket),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_p1, h_p1.data(), h_p1.size() * sizeof(LocalTopKPacket),
             cudaMemcpyHostToDevice);

  __nv_bfloat16 *d_hsel = nullptr;
  int32_t *d_anchor = nullptr, *d_dtok = nullptr;
  float *d_dprob = nullptr;
  cudaMalloc(&d_hsel, kMaxB * 7 * kRank * sizeof(__nv_bfloat16));
  cudaMalloc(&d_anchor, kMaxB * sizeof(int32_t));
  cudaMalloc(&d_dtok, kMaxB * 7 * sizeof(int32_t));
  cudaMalloc(&d_dprob, kMaxB * 7 * sizeof(float));
  const int32_t h_anc[kMaxB] = {1000, 2000};
  cudaMemcpy(d_anchor, h_anc, sizeof(h_anc), cudaMemcpyHostToDevice);
  cudaMemset(d_hsel, 0, kMaxB * 7 * kRank * sizeof(__nv_bfloat16));

  std::printf("=== DFlash2 [%s] Kernel Roofline Benchmark ===\n",
              qops.arch_name());

  for (int cfg = 0; cfg < 2; ++cfg) {
    const int32_t B = (cfg == 0) ? 1 : 2;
    const int32_t W = (cfg == 0) ? 8 : 4;
    const float us = bench_us(
        [&]() {
          qops.launch_dflash2_sliding_attn({.q_blk = d_q,
                                            .k_blk = d_k,
                                            .v_blk = d_v,
                                            .d_k_rings = d_k_rings,
                                            .d_v_rings = d_v_rings,
                                            .d_prefix_lens = d_pref,
                                            .batch_size = B,
                                            .block_size = W,
                                            .h_q_l = kHqL,
                                            .h_kv_l = kHkvL,
                                            .head_dim = kD,
                                            .window_size = kWin,
                                            .ring_cap = kRingCap,
                                            .ws = &ws,
                                            .attn_out = d_o},
                                           stream);
        },
        20, 100, stream);
    const double kv_bytes =
        static_cast<double>(B) * 2.0 * kWin * kHkvL * kD * 2.0;
    const double eff_bw = kv_bytes / (us * 1e-6) / 1e9;
    const double roof_us = kv_bytes / (kPeakBwGBs * 1e9) * 1e6;
    std::printf("sliding_attn (B=%d W=%d P=4096 win=2048): %6.2f us/layer "
                "(%6.1f us/5L) "
                "| eff_BW=%5.1f GB/s (roofline %.2f us @ 760 GB/s)\n",
                B, W, us, us * 5.0f, eff_bw, roof_us);
  }

  for (int cfg = 0; cfg < 2; ++cfg) {
    const int32_t B = (cfg == 0) ? 1 : 2;
    const int32_t gamma = (cfg == 0) ? 7 : 3;
    const float us = bench_us(
        [&]() {
          launch_dflash2_selector_merge_score_walk(
              {.pkt_rank0 = d_p0,
               .pkt_rank1 = d_p1,
               .h_sel = d_hsel,
               .d_anchor_tokens = d_anchor,
               .predecessor_codebook = d_pred_uva,
               .successor_codebook = d_succ_uva,
               .batch_size = B,
               .gamma = gamma,
               .selector_rank = kRank,
               .top_k = kTopK,
               .output_multiplier = 1.0f,
               .temperature = 0.0f,
               .ws = &ws,
               .draft_tokens_out = d_dtok,
               .draft_probs_out = d_dprob},
              stream);
        },
        20, 100, stream);
    std::printf("selector HostUVA (B=%d gamma=%d K=%d):   %6.2f us\n", B, gamma,
                kTopK, us);
  }

  cudaFreeHost(h_pred);
  cudaFreeHost(h_succ);
  for (int b = 0; b < kMaxB; ++b) {
    cudaFree(d_k_rings_h[b]);
    cudaFree(d_v_rings_h[b]);
  }
  cudaFree(d_k_rings);
  cudaFree(d_v_rings);
  cudaFree(d_q);
  cudaFree(d_k);
  cudaFree(d_v);
  cudaFree(d_o);
  cudaFree(d_pref);
  cudaFree(ws.attn_part_m);
  cudaFree(ws.attn_part_l);
  cudaFree(ws.attn_part_o);
  cudaFree(ws.cand_ids);
  cudaFree(ws.unary_logits);
  cudaFree(ws.edge_scores);
  cudaFree(d_p0);
  cudaFree(d_p1);
  cudaFree(d_hsel);
  cudaFree(d_anchor);
  cudaFree(d_dtok);
  cudaFree(d_dprob);
  cudaStreamDestroy(stream);
  return edgeng::Status::ok();
}

int main() {
  auto st = dispatch_current_device_qwen4_arch(
      [](const auto & /*kops*/, const auto &qops) { return run_bench(qops); });
  if (!st.is_ok()) {
    std::fprintf(stderr, "ERROR: %s\n", st.message.c_str());
    return 1;
  }
  return 0;
}
