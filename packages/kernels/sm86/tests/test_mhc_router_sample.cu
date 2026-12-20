#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/sm86/mhc_router_sample.h"

namespace {

using namespace edgeng::kernels::sm86;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "FAILED: %s\n", msg);
    std::exit(1);
  }
}

void test_mhc() {
  constexpr int32_t kT = 6;
  constexpr int32_t kH = 2048;
  constexpr int32_t kH4 = kH * 4;
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 0.3f);

  std::vector<__nv_bfloat16> h_xhc(kT * kH4), h_mix(kT * kH4), h_norm(kT * kH4),
      h_injw(4 * kH4), h_sub(kT * kH), h_peer(kT * kH), h_sh(kT * kH);
  std::vector<float> h_sg(kT);
  for (auto &v : h_xhc)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_mix)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_norm)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_injw)
    v = __float2bfloat16(dist(rng) * 0.05f);
  for (auto &v : h_sub)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_peer)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_sh)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_sg)
    v = dist(rng);

  // CPU reference.
  std::vector<float> ref_xhc(kT * kH4);
  std::vector<float> ref_sub_in(kT * kH);
  std::vector<float> ref_alpha(kT * 4, 0.0f);
  for (int t = 0; t < kT; ++t) {
    for (int i = 0; i < kH4; ++i) {
      ref_xhc[t * kH4 + i] = __bfloat162float(h_xhc[t * kH4 + i]) +
                             __bfloat162float(h_mix[t * kH4 + i]);
    }
    for (int d = 0; d < kH; ++d)
      ref_sub_in[t * kH + d] = ref_xhc[t * kH4 + d];
    for (int s = 0; s < 4; ++s) {
      double acc = 0.0;
      for (int i = 0; i < kH4; ++i) {
        acc += __bfloat162float(h_norm[t * kH4 + i]) *
               __bfloat162float(h_injw[s * kH4 + i]);
      }
      ref_alpha[t * 4 + s] = static_cast<float>(acc);
    }
    const float sg = 1.0f / (1.0f + std::exp(-h_sg[t]));
    for (int d = 0; d < kH; ++d) {
      float y = __bfloat162float(h_sub[t * kH + d]) +
                __bfloat162float(h_peer[t * kH + d]) +
                sg * __bfloat162float(h_sh[t * kH + d]);
      for (int s = 0; s < 4; ++s) {
        ref_xhc[t * kH4 + s * kH + d] += ref_alpha[t * 4 + s] * y;
      }
    }
  }

  __nv_bfloat16 *d_xhc, *d_mix, *d_norm, *d_injw, *d_sub_in, *d_sub, *d_peer,
      *d_sh;
  float *d_alpha, *d_sg;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_xhc, h_xhc.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_mix, h_mix.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_norm, h_norm.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_injw, h_injw.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_sub_in, kT * kH * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_sub, h_sub.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_peer, h_peer.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_sh, h_sh.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_alpha, kT * 4 * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_sg, kT * 4));

  EDGENG_CUDA_ABORT(cudaMemcpy(d_xhc, h_xhc.data(), h_xhc.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_mix, h_mix.data(), h_mix.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_injw, h_injw.data(), h_injw.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_peer, h_peer.data(), h_peer.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_sh, h_sh.data(), h_sh.size() * 2, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_sg, h_sg.data(), kT * 4, cudaMemcpyHostToDevice));

  check(launch_mhc_pre_mix(d_xhc, d_mix, d_norm, d_injw, d_sub_in, d_alpha, kT,
                           kH, nullptr)
            .is_ok(),
        "mhc pre_mix");
  check(launch_mhc_post_inject(d_xhc, d_sub, d_peer, d_sh, d_sg, d_alpha, kT,
                               kH, nullptr)
            .is_ok(),
        "mhc post_inject");
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> got_xhc(kT * kH4);
  EDGENG_CUDA_ABORT(cudaMemcpy(got_xhc.data(), d_xhc, got_xhc.size() * 2,
                               cudaMemcpyDeviceToHost));
  double dot = 0.0, nr = 0.0, ng = 0.0;
  for (size_t i = 0; i < ref_xhc.size(); ++i) {
    float r = ref_xhc[i];
    float g = __bfloat162float(got_xhc[i]);
    dot += static_cast<double>(r) * g;
    nr += static_cast<double>(r) * r;
    ng += static_cast<double>(g) * g;
  }
  double cos_sim = dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-12);
  std::printf("[PASS] Fused mHC PreMix+PostInject (T=%d, 4x2048) | cos=%.6f\n",
              kT, cos_sim);
  check(cos_sim >= 0.9999, "mHC accuracy mismatch");

  cudaFree(d_xhc);
  cudaFree(d_mix);
  cudaFree(d_norm);
  cudaFree(d_injw);
  cudaFree(d_sub_in);
  cudaFree(d_sub);
  cudaFree(d_peer);
  cudaFree(d_sh);
  cudaFree(d_alpha);
  cudaFree(d_sg);
}

void test_router_ep2_permute(int kT, bool renormalize, int kH = 2048,
                             int kE = 256) {
  const int local = kE / 2;
  std::mt19937 rng(777);
  std::normal_distribution<float> dist(0.0f, 0.2f);

  std::vector<__nv_bfloat16> h_x(kT * kH), h_rw(kE * kH);
  for (auto &v : h_x)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_rw)
    v = __float2bfloat16(dist(rng));

  // Include a tied row in each multi-token scenario.
  if (kT > 1)
    std::fill_n(h_x.begin(), kH, __float2bfloat16(0.0f));

  // CPU reference router + softmax + top-8 + EP2 split verification.
  std::vector<std::vector<std::pair<int32_t, float>>> ref_top8(kT);
  int32_t ref_rank0_cnt = 0, ref_rank1_cnt = 0;
  for (int t = 0; t < kT; ++t) {
    std::vector<double> logits(kE);
    double mx = -1e30f;
    for (int e = 0; e < kE; ++e) {
      double acc = 0.0f;
      for (int k = 0; k < kH; ++k) {
        acc += __bfloat162float(h_x[t * kH + k]) *
               __bfloat162float(h_rw[e * kH + k]);
      }
      logits[e] = acc;
      mx = std::max(mx, acc);
    }
    double sum = 0.0f;
    for (auto &v : logits) {
      v = std::exp(v - mx);
      sum += v;
    }
    std::vector<int32_t> ord(kE);
    std::iota(ord.begin(), ord.end(), 0);
    std::partial_sort(
        ord.begin(), ord.begin() + 8, ord.end(), [&](int a, int b) {
          return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
        });
    double wsum = 0.0f;
    for (int i = 0; i < 8; ++i)
      wsum += logits[ord[i]] / sum;
    for (int i = 0; i < 8; ++i) {
      int32_t eid = ord[i];
      ref_top8[t].push_back(
          {eid, static_cast<float>((logits[eid] / sum) /
                                   (renormalize ? wsum : 1.0))});
      if (eid < local)
        ++ref_rank0_cnt;
      else
        ++ref_rank1_cnt;
    }
  }

  __nv_bfloat16 *d_x, *d_rw;
  int32_t *d_off, *d_ptok, *d_tot;
  float *d_pw;
  RouterPermuteWorkspace ws{};
  EDGENG_CUDA_ABORT(cudaMalloc(&d_x, h_x.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_rw, h_rw.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_off, (local + 1) * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_ptok, kT * 8 * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_pw, kT * 8 * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_tot, 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.router_logits, 16 * 256 * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.top8_ids, kT * 8 * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.top8_weights, kT * 8 * 4));

  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * 2, cudaMemcpyHostToDevice));

  int32_t total_both = 0;
  for (int rank = 0; rank < 2; ++rank) {
    check(launch_moe_router_ep2_permute(d_x, d_rw, kT, kH, kE, rank, 2,
                                        renormalize, d_off, d_ptok, d_pw, d_tot,
                                        ws, nullptr)
              .is_ok(),
          "router ep2 permute");
    EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

    std::vector<int32_t> h_off(local + 1);
    int32_t h_tot = 0;
    EDGENG_CUDA_ABORT(cudaMemcpy(h_off.data(), d_off, (local + 1) * 4,
                                 cudaMemcpyDeviceToHost));
    EDGENG_CUDA_ABORT(cudaMemcpy(&h_tot, d_tot, 4, cudaMemcpyDeviceToHost));
    check(h_tot == h_off[local], "total_local_assignments mismatch");
    check(h_tot == (rank == 0 ? ref_rank0_cnt : ref_rank1_cnt),
          "EP2 rank assignment count mismatch");
    std::vector<int32_t> tok(h_tot);
    std::vector<float> weights(h_tot);
    if (h_tot > 0) {
      EDGENG_CUDA_ABORT(
          cudaMemcpy(tok.data(), d_ptok, h_tot * 4, cudaMemcpyDeviceToHost));
      EDGENG_CUDA_ABORT(
          cudaMemcpy(weights.data(), d_pw, h_tot * 4, cudaMemcpyDeviceToHost));
    }
    check(h_off.front() == 0 && std::is_sorted(h_off.begin(), h_off.end()),
          "invalid expert offsets");
    for (int e = 0; e < local; ++e) {
      std::vector<bool> seen(kT);
      for (int i = h_off[e]; i < h_off[e + 1]; ++i) {
        const int t = tok[i];
        check(t >= 0 && t < kT && !seen[t],
              "invalid or duplicate routed token");
        seen[t] = true;
        const auto &ref = ref_top8[t];
        auto it = std::find_if(ref.begin(), ref.end(), [&](const auto &entry) {
          return entry.first == rank * local + e;
        });
        check(it != ref.end(), "routed expert mismatch");
        check(std::fabs(it->second - weights[i]) < 2e-5f,
              "router weight mismatch");
      }
    }
    total_both += h_tot;
  }
  check(total_both == kT * 8, "EP2 rank0 + rank1 != T * 8");
  std::printf("[PASS] Fused Router Top-8 + EP2 Permute (T=%d, E=%d) | "
              "rank0=%d rank1=%d sum=%d\n",
              kT, kE, ref_rank0_cnt, ref_rank1_cnt, total_both);

  cudaFree(d_x);
  cudaFree(d_rw);
  cudaFree(d_off);
  cudaFree(d_ptok);
  cudaFree(d_pw);
  cudaFree(d_tot);
  cudaFree(ws.router_logits);
  cudaFree(ws.top8_ids);
  cudaFree(ws.top8_weights);
}

void test_tp2_packet(int vocab, bool permute, bool tiled = false) {
  constexpr int kT = 3;
  constexpr int kOffset = 250000;
  std::mt19937 rng(4242);
  std::normal_distribution<float> dist(0.0f, 2.0f);
  std::vector<__nv_bfloat16> logits(kT * vocab);
  std::vector<int32_t> perm(vocab);
  for (int i = 0; i < vocab; ++i) {
    logits[i] = __float2bfloat16(dist(rng));
    logits[vocab + i] = __float2bfloat16(-1.0f);
    logits[2 * vocab + i] = __float2bfloat16(-20.0f);
    perm[i] = vocab - 1 - i;
  }
  // Concentrate the winners in a single thread of the old vector scan.
  for (int k = 0; k < kTp2TopK; ++k) {
    const int i = (k / 8) * 2048 + k % 8;
    if (i < vocab)
      logits[2 * vocab + i] = __float2bfloat16(32.0f - k);
  }
  // Exercise an entirely masked tile and a winner in the last partial tile.
  if (tiled && vocab > 16384) {
    for (int i = 4096; i < 8192; ++i)
      logits[i] = __float2bfloat16(-INFINITY);
    logits[vocab - 1] = __float2bfloat16(12.0f);
  }
  __nv_bfloat16 *d_logits;
  int32_t *d_perm = nullptr;
  LocalTopKPacket *d_packets;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_logits, logits.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_packets, kT * sizeof(LocalTopKPacket)));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_logits, logits.data(), logits.size() * 2,
                               cudaMemcpyHostToDevice));
  if (permute) {
    EDGENG_CUDA_ABORT(cudaMalloc(&d_perm, vocab * 4));
    EDGENG_CUDA_ABORT(
        cudaMemcpy(d_perm, perm.data(), vocab * 4, cudaMemcpyHostToDevice));
  }
  LocalTopKWorkspace *parts = nullptr;
  if (tiled)
    EDGENG_CUDA_ABORT(cudaMalloc(&parts, kT * sizeof(LocalTopKWorkspace)));
  check(launch_tp2_local_topk(d_logits, d_perm, kOffset, kT, vocab, d_packets,
                              parts, nullptr)
            .is_ok(),
        "local topk");
  LocalTopKPacket packets[kT];
  EDGENG_CUDA_ABORT(
      cudaMemcpy(packets, d_packets, sizeof(packets), cudaMemcpyDeviceToHost));
  for (int t = 0; t < kT; ++t) {
    const auto &pkt = packets[t];
    auto value = [&](int i) { return __bfloat162float(logits[t * vocab + i]); };
    std::vector<int> order(vocab);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + std::min(vocab, kTp2TopK),
                      order.end(), [&](int i, int j) {
                        return value(i) == value(j) ? i < j
                                                    : value(i) > value(j);
                      });
    const double mx = value(order[0]);
    double sum = 0.0;
    for (int i = 0; i < vocab; ++i)
      sum += std::exp(value(i) - mx);
    check(pkt.max_logit == mx, "local max mismatch");
    check(std::abs(pkt.log_sum_exp - (mx + std::log(sum))) < 5e-6,
          "local LSE mismatch");
    for (int k = 0; k < kTp2TopK; ++k) {
      if (k >= vocab) {
        check(pkt.topk_ids[k] == -1, "missing topk padding");
        continue;
      }
      const int i = order[k];
      check(pkt.topk_ids[k] == (permute ? perm[i] : kOffset + i),
            "local topk ID mismatch");
      check(pkt.topk_logits[k] == value(i), "local topk score mismatch");
    }
  }
  cudaFree(d_logits);
  cudaFree(parts);
  cudaFree(d_packets);
  cudaFree(d_perm);
  std::printf("[PASS] TP2 Top-32 packet V=%d permute=%d scratch=%d\n", vocab,
              permute, tiled);
}

void test_tp2_topk_and_mtp_sample() {
  constexpr int32_t kK = 5;
  constexpr int32_t kW = kK + 1;
  constexpr int32_t kVLocal = 16384; // Top-32K split across 2 GPUs
  std::mt19937 rng(1234);
  std::normal_distribution<float> dist(0.0f, 1.5f);

  std::vector<__nv_bfloat16> h_l0(kW * kVLocal), h_l1(kW * kVLocal);
  for (auto &v : h_l0)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_l1)
    v = __float2bfloat16(dist(rng));

  // Inject clear argmax winners across BOTH rank 0 and rank 1!
  const int32_t winners[kW] = {42, kVLocal + 100, 777, kVLocal + 5555,
                               13, kVLocal + 999};
  for (int w = 0; w < kW; ++w) {
    if (winners[w] < kVLocal) {
      h_l0[w * kVLocal + winners[w]] = __float2bfloat16(18.0f);
    } else {
      h_l1[w * kVLocal + (winners[w] - kVLocal)] = __float2bfloat16(18.0f);
    }
  }

  __nv_bfloat16 *d_l0, *d_l1;
  LocalTopKPacket *d_p0, *d_p1;
  int32_t *d_draft, *d_acc, *d_nacc;
  uint32_t *d_stop;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_l0, h_l0.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_l1, h_l1.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_p0, kW * sizeof(LocalTopKPacket)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_p1, kW * sizeof(LocalTopKPacket)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_draft, kK * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_acc, kW * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_nacc, 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_stop, 4));

  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_l0, h_l0.data(), h_l0.size() * 2, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_l1, h_l1.data(), h_l1.size() * 2, cudaMemcpyHostToDevice));

  // Both ranks reuse one workspace in stream order. Capture the tiled
  // selection and merge stages to verify the inference replay path.
  LocalTopKWorkspace *parts;
  EDGENG_CUDA_ABORT(cudaMalloc(&parts, kW * sizeof(LocalTopKWorkspace)));
  cudaStream_t stream;
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  EDGENG_CUDA_ABORT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  EDGENG_CUDA_ABORT(
      cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  check(
      launch_tp2_local_topk(d_l0, nullptr, 0, kW, kVLocal, d_p0, parts, stream)
          .is_ok(),
      "topk rank0");
  check(launch_tp2_local_topk(d_l1, nullptr, kVLocal, kW, kVLocal, d_p1, parts,
                              stream)
            .is_ok(),
        "topk rank1");
  EDGENG_CUDA_ABORT(cudaStreamEndCapture(stream, &graph));
  EDGENG_CUDA_ABORT(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  EDGENG_CUDA_ABORT(cudaGraphLaunch(exec, stream));
  EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream));
  EDGENG_CUDA_ABORT(cudaGraphExecDestroy(exec));
  EDGENG_CUDA_ABORT(cudaGraphDestroy(graph));
  EDGENG_CUDA_ABORT(cudaStreamDestroy(stream));
  EDGENG_CUDA_ABORT(cudaFree(parts));

  // Case A: 3 drafts match, 4th disagrees -> expect 4 accepted (3 + 1
  // correction).
  int32_t h_draft[kK] = {winners[0], winners[1], winners[2], 99999, winners[4]};
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_draft, h_draft, kK * 4, cudaMemcpyHostToDevice));
  check(launch_tp2_merge_and_mtp_sample(d_p0, d_p1, d_draft, nullptr, nullptr,
                                        kK, 0.0f, 248046, d_acc, d_nacc, d_stop,
                                        nullptr)
            .is_ok(),
        "mtp sample partial");
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  int32_t got_nacc = 0;
  uint32_t got_stop = 99;
  int32_t got_acc[kW] = {};
  EDGENG_CUDA_ABORT(cudaMemcpy(&got_nacc, d_nacc, 4, cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(&got_stop, d_stop, 4, cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(got_acc, d_acc, kW * 4, cudaMemcpyDeviceToHost));
  check(got_nacc == 4, "Expected 4 accepted tokens (3 drafts + 1 corrected)");
  check(got_stop == 0, "Unexpected EOS stop");
  for (int i = 0; i < 4; ++i)
    check(got_acc[i] == winners[i], "Accepted token mismatch!");

  // Case B: All 5 drafts match + bonus token triggers EOS!
  for (int i = 0; i < kK; ++i)
    h_draft[i] = winners[i];
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_draft, h_draft, kK * 4, cudaMemcpyHostToDevice));
  check(launch_tp2_merge_and_mtp_sample(d_p0, d_p1, d_draft, nullptr, nullptr,
                                        kK, 0.0f, winners[kK], d_acc, d_nacc,
                                        d_stop, nullptr)
            .is_ok(),
        "mtp sample all+eos");
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());
  EDGENG_CUDA_ABORT(cudaMemcpy(&got_nacc, d_nacc, 4, cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(&got_stop, d_stop, 4, cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(got_acc, d_acc, kW * 4, cudaMemcpyDeviceToHost));
  check(got_nacc == kW, "Expected K+1=6 accepted tokens including bonus!");
  check(got_stop == 1, "Expected EOS stop flag == 1 on bonus token!");
  for (int i = 0; i < kW; ++i)
    check(got_acc[i] == winners[i], "All-accept token mismatch!");

  std::printf("[PASS] TP2 Top-32 + Device MTP Rejection Sampling | "
              "partial=4/6 all+EOS=6/6 stop=1\n");

  cudaFree(d_l0);
  cudaFree(d_l1);
  cudaFree(d_p0);
  cudaFree(d_p1);
  cudaFree(d_draft);
  cudaFree(d_acc);
  cudaFree(d_nacc);
  cudaFree(d_stop);
}

void test_tp2_unbiased_sampling_topk_topp_and_graph() {
  // Construct exact 4-token distribution:
  //   rank 0 holds ids {10, 12} with probs {0.40, 0.20}
  //   rank 1 holds ids {11, 13} with probs {0.30, 0.10}
  // Logits = log(prob), sum(exp(logits)) = 1.0 -> global_lse = 0.0.
  LocalTopKPacket h_p0[2]{}, h_p1[2]{};
  for (int w = 0; w < 2; ++w) {
    for (int i = 0; i < kTp2TopK; ++i) {
      h_p0[w].topk_ids[i] = -1;
      h_p0[w].topk_logits[i] = -1e30f;
      h_p1[w].topk_ids[i] = -1;
      h_p1[w].topk_logits[i] = -1e30f;
    }
    h_p0[w].topk_ids[0] = 10;
    h_p0[w].topk_logits[0] = std::log(0.40f);
    h_p0[w].topk_ids[1] = 12;
    h_p0[w].topk_logits[1] = std::log(0.20f);
    h_p0[w].max_logit = h_p0[w].topk_logits[0];
    h_p0[w].log_sum_exp = std::log(0.60f);

    h_p1[w].topk_ids[0] = 11;
    h_p1[w].topk_logits[0] = std::log(0.30f);
    h_p1[w].topk_ids[1] = 13;
    h_p1[w].topk_logits[1] = std::log(0.10f);
    h_p1[w].max_logit = h_p1[w].topk_logits[0];
    h_p1[w].log_sum_exp = std::log(0.40f);
  }

  LocalTopKPacket *d_p0 = nullptr, *d_p1 = nullptr;
  int32_t *d_draft = nullptr, *d_cand = nullptr, *d_acc = nullptr,
          *d_nacc = nullptr, *d_topk = nullptr;
  float *d_qrows = nullptr, *d_u = nullptr, *d_ures = nullptr,
        *d_temp = nullptr, *d_topp = nullptr;
  uint32_t *d_stop = nullptr;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_p0, 2 * sizeof(LocalTopKPacket)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_p1, 2 * sizeof(LocalTopKPacket)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_draft, sizeof(int32_t)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_cand, 4 * sizeof(int32_t)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_qrows, 4 * sizeof(float)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_u, 2 * sizeof(float)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_ures, 2 * sizeof(float)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_temp, sizeof(float)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_topp, sizeof(float)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_topk, sizeof(int32_t)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_acc, 2 * sizeof(int32_t)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_nacc, sizeof(int32_t)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_stop, sizeof(uint32_t)));

  EDGENG_CUDA_ABORT(cudaMemcpy(d_p0, h_p0, 2 * sizeof(LocalTopKPacket),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_p1, h_p1, 2 * sizeof(LocalTopKPacket),
                               cudaMemcpyHostToDevice));

  // 1. Device-side (d_temp, d_top_p, d_top_k) inside ONE captured CUDA Graph:
  //    replay #1 greedy (T=0) -> must reject draft 11 and emit argmax 10.
  //    replay #2 T=1.0, top_k=2 -> must reject draft 12 (rank 3 pruned) even
  //    at u_accept=0.0, and emit in {10, 11}.
  //    replay #3 T=1.0, top_p=0.65 (top_k=0) -> keeps {10, 11} (0.4+0.3>=0.65),
  //    rejects draft 12.
  cudaStream_t stream;
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  EDGENG_CUDA_ABORT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  Tp2MtpSampleOptions gopts;
  gopts.d_temperature = d_temp;
  gopts.d_top_p = d_topp;
  gopts.d_top_k = d_topk;
  gopts.rand_u_resample = d_ures;
  gopts.draft_cand_ids = d_cand;
  gopts.draft_q_rows = d_qrows;
  gopts.draft_top_k = 4;

  EDGENG_CUDA_ABORT(
      cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  check(launch_tp2_merge_and_mtp_sample(d_p0, d_p1, d_draft, nullptr, d_u, 1,
                                        0.0f, 999, d_acc, d_nacc, d_stop, gopts,
                                        stream)
            .is_ok(),
        "capture temp-agnostic sample graph");
  EDGENG_CUDA_ABORT(cudaStreamEndCapture(stream, &graph));
  EDGENG_CUDA_ABORT(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

  const int32_t h_cand[4] = {10, 11, 12, 13};
  const float h_q[4] = {0.10f, 0.60f, 0.25f, 0.05f};
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_cand, h_cand, sizeof(h_cand), cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_qrows, h_q, sizeof(h_q), cudaMemcpyHostToDevice));

  auto run_graph_once = [&](int32_t draft_tok, float temp, float top_p,
                            int32_t top_k, float u_acc, float u_res,
                            int32_t &out_tok, int32_t &out_nacc) {
    float hu[2] = {u_acc, 0.01f};
    float hur[2] = {u_res, 0.01f};
    EDGENG_CUDA_ABORT(cudaMemcpyAsync(d_draft, &draft_tok, 4,
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_ABORT(
        cudaMemcpyAsync(d_temp, &temp, 4, cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_ABORT(
        cudaMemcpyAsync(d_topp, &top_p, 4, cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_ABORT(
        cudaMemcpyAsync(d_topk, &top_k, 4, cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_ABORT(
        cudaMemcpyAsync(d_u, hu, 8, cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_ABORT(
        cudaMemcpyAsync(d_ures, hur, 8, cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_ABORT(cudaGraphLaunch(exec, stream));
    EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream));
    EDGENG_CUDA_ABORT(cudaMemcpy(&out_tok, d_acc, 4, cudaMemcpyDeviceToHost));
    EDGENG_CUDA_ABORT(cudaMemcpy(&out_nacc, d_nacc, 4, cudaMemcpyDeviceToHost));
  };

  int32_t tok = -1, nacc = 0;
  // Replay 1: greedy via device temp = 0.0f.
  run_graph_once(11, 0.0f, 1.0f, 0, 0.0f, 0.5f, tok, nacc);
  check(nacc == 1 && tok == 10, "graph greedy replay failed");

  // Replay 2: T=1.0, top_k=2 prunes token 12 (rank 3).
  run_graph_once(12, 1.0f, 1.0f, 2, 0.0f, 0.5f, tok, nacc);
  check(nacc == 1 && (tok == 10 || tok == 11), "graph top_k=2 replay failed");

  // Replay 3: T=1.0, top_p=0.65 keeps {10, 11}, prunes 12.
  run_graph_once(12, 1.0f, 0.65f, 0, 0.0f, 0.5f, tok, nacc);
  check(nacc == 1 && (tok == 10 || tok == 11),
        "graph top_p=0.65 replay failed");

  // 2. Exact unbiased marginal distribution check with full q_rows!
  //    p = {0.40, 0.30, 0.20, 0.10}, q = {0.10, 0.60, 0.25, 0.05}.
  //    Integrate over draft_c in 0..3 weighted by q[c] and 20x20 grid of
  //    (u_acc, u_res) midpoints -> marginal emitted probs MUST equal p!
  double marg[4] = {0.0, 0.0, 0.0, 0.0};
  constexpr int kGrid = 20;
  const double cell_w = 1.0 / (kGrid * kGrid);
  for (int c = 0; c < 4; ++c) {
    for (int ia = 0; ia < kGrid; ++ia) {
      const float ua = (ia + 0.5f) / kGrid;
      for (int ir = 0; ir < kGrid; ++ir) {
        const float ur = (ir + 0.5f) / kGrid;
        run_graph_once(h_cand[c], 1.0f, 1.0f, 0, ua, ur, tok, nacc);
        check(tok >= 10 && tok <= 13, "unbiased sample out of range");
        marg[tok - 10] += static_cast<double>(h_q[c]) * cell_w;
      }
    }
  }
  const double ref_p[4] = {0.40, 0.30, 0.20, 0.10};
  for (int i = 0; i < 4; ++i) {
    if (std::fabs(marg[i] - ref_p[i]) > 0.015) {
      std::fprintf(stderr,
                   "Unbiased q_rows marginal mismatch[%d]: got=%.4f ref=%.4f\n",
                   i, marg[i], ref_p[i]);
      std::exit(1);
    }
  }
  std::printf("[PASS] TP2 Temp-Agnostic Graph + top_k/top_p + Unbiased q_rows "
              "marginal=[%.3f,%.3f,%.3f,%.3f]\n",
              marg[0], marg[1], marg[2], marg[3]);

  EDGENG_CUDA_ABORT(cudaGraphExecDestroy(exec));
  EDGENG_CUDA_ABORT(cudaGraphDestroy(graph));
  EDGENG_CUDA_ABORT(cudaStreamDestroy(stream));
  cudaFree(d_p0);
  cudaFree(d_p1);
  cudaFree(d_draft);
  cudaFree(d_cand);
  cudaFree(d_qrows);
  cudaFree(d_u);
  cudaFree(d_ures);
  cudaFree(d_temp);
  cudaFree(d_topp);
  cudaFree(d_topk);
  cudaFree(d_acc);
  cudaFree(d_nacc);
  cudaFree(d_stop);
}

} // namespace

int main() {
  test_mhc();
  test_router_ep2_permute(1, true);
  test_router_ep2_permute(6, true);
  test_router_ep2_permute(8, true);
  test_router_ep2_permute(13, false);
  test_router_ep2_permute(17, false);
  test_router_ep2_permute(32, true);
  test_router_ep2_permute(512, true);
  test_router_ep2_permute(513, false);
  test_router_ep2_permute(19, true, 512, 70);
  test_tp2_packet(16384, false);
  test_tp2_packet(13, false);
  test_tp2_packet(1001, true);
  test_tp2_packet(8193, false);
  test_tp2_packet(124160, true);
  test_tp2_packet(16384, false, true);
  test_tp2_packet(124160, true, true);
  test_tp2_packet(131073, true, true);
  test_tp2_packet(16385, false, true);
  test_tp2_packet(131072, false, true);
  test_tp2_topk_and_mtp_sample();
  test_tp2_unbiased_sampling_topk_topp_and_graph();
  std::printf("test_mhc_router_sample ALL PASSED\n");
  return 0;
}
