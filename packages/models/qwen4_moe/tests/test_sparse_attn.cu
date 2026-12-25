#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/models/qwen4_moe/arch_dispatch.h"

namespace {

using namespace edgeng::models::qwen4_moe;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "FAILED: %s\n", msg);
    std::exit(1);
  }
}

float sigmoid_host(float x) { return 1.0f / (1.0f + std::exp(-x)); }

template <typename KernelsT, typename Qwen4T>
void test_qknorm_mrope_and_attn(const KernelsT &kops, const Qwen4T &qops,
                                const char *name, int32_t kv_len,
                                int32_t num_q_tokens, bool use_prefill_tc,
                                bool use_sparse_blocks,
                                bool shared_sparse_blocks = false) {
  using KvElem = typename Qwen4T::KvElem;
  using KvScale = typename Qwen4T::KvScale;
  using PagedKvCache = typename Qwen4T::PagedKvCache;
  using SparseAttnWs = typename Qwen4T::SparseAttnWs;
  SparseAttnConfig cfg{}; // TP2: H_q=8, H_kv=1, D=256, rotary=64
  const int32_t H_q = cfg.num_q_heads;
  const int32_t H_kv = cfg.num_kv_heads;
  const int32_t D = cfg.head_dim;
  const int32_t num_pages = (kv_len + kKvPageSize - 1) / kKvPageSize + 4;

  std::mt19937 rng(99 + kv_len + num_q_tokens);
  std::normal_distribution<float> dist(0.0f, 0.5f);

  // Full sequence K/V input + Q input for the last `num_q_tokens`.
  std::vector<__nv_bfloat16> h_q_all(kv_len * H_q * D);
  std::vector<__nv_bfloat16> h_k_all(kv_len * H_kv * D);
  std::vector<__nv_bfloat16> h_v_all(kv_len * H_kv * D);
  std::vector<__nv_bfloat16> h_gate(num_q_tokens * H_q * D);
  std::vector<__nv_bfloat16> h_qn_w(D), h_kn_w(D);

  for (auto &v : h_q_all)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_k_all)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_v_all)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_gate)
    v = __float2bfloat16(dist(rng));
  for (auto &v : h_qn_w)
    v = __float2bfloat16(dist(rng) * 0.2f);
  for (auto &v : h_kn_w)
    v = __float2bfloat16(dist(rng) * 0.2f);

  // Non-trivial 3D MRoPE positions [3, kv_len] (mix text & image coords!).
  std::vector<int32_t> h_pos(3 * kv_len);
  for (int32_t t = 0; t < kv_len; ++t) {
    h_pos[0 * kv_len + t] = t;
    h_pos[1 * kv_len + t] = (t < 32) ? (t / 4) : t;
    h_pos[2 * kv_len + t] = (t < 32) ? (t % 4) : t;
  }

  // Permuted physical page table to thoroughly test paged indirection.
  std::vector<int32_t> h_page_table(num_pages);
  std::iota(h_page_table.begin(), h_page_table.end(), 0);
  std::shuffle(h_page_table.begin(), h_page_table.end(), rng);

  std::vector<int32_t> h_slots(kv_len);
  for (int32_t t = 0; t < kv_len; ++t) {
    h_slots[t] =
        h_page_table[t / kKvPageSize] * kKvPageSize + (t % kKvPageSize);
  }

  // CPU FP32 reference for QK RMSNorm + 25% Interleaved MRoPE.
  auto apply_norm_mrope = [&](const std::vector<__nv_bfloat16> &in,
                              const std::vector<__nv_bfloat16> &w,
                              int32_t n_heads) {
    std::vector<float> out(kv_len * n_heads * D);
    for (int32_t t = 0; t < kv_len; ++t) {
      for (int32_t h = 0; h < n_heads; ++h) {
        double sq = 0.0;
        std::vector<float> tmp(D);
        for (int32_t d = 0; d < D; ++d) {
          float v = __bfloat162float(in[(t * n_heads + h) * D + d]);
          tmp[d] = v;
          sq += static_cast<double>(v) * v;
        }
        float irms =
            1.0f / std::sqrt(static_cast<float>(sq / D) + cfg.rms_norm_eps);
        for (int32_t d = 0; d < D; ++d) {
          tmp[d] *= irms * (__bfloat162float(w[d]) + cfg.rms_weight_offset);
        }
        const int32_t half_r = cfg.rotary_dim / 2;
        for (int32_t pair = 0; pair < half_r; ++pair) {
          int32_t axis = (pair < 30) ? (pair % 3) : (pair - 30);
          float pos = static_cast<float>(h_pos[axis * kv_len + t]);
          float inv_freq =
              std::pow(cfg.rope_theta, -2.0f * pair / cfg.rotary_dim);
          float c = std::cos(pos * inv_freq);
          float s = std::sin(pos * inv_freq);
          float x0 = tmp[pair], x1 = tmp[pair + half_r];
          tmp[pair] = x0 * c - x1 * s;
          tmp[pair + half_r] = x1 * c + x0 * s;
        }
        for (int32_t d = 0; d < D; ++d) {
          out[(t * n_heads + h) * D + d] = tmp[d];
        }
      }
    }
    return out;
  };

  auto ref_q = apply_norm_mrope(h_q_all, h_qn_w, H_q);
  auto ref_k = apply_norm_mrope(h_k_all, h_kn_w, H_kv);
  std::vector<float> ref_v(kv_len * H_kv * D);
  for (size_t i = 0; i < ref_v.size(); ++i)
    ref_v[i] = __bfloat162float(h_v_all[i]);

  // Optional sparse block subset (every other 4-token block + last 4 blocks).
  std::vector<int32_t> h_sel_blocks;
  int32_t num_sel_blocks = 0;
  if (use_sparse_blocks) {
    const int32_t total_cb = (kv_len + 3) / 4;
    std::vector<int32_t> base_blks;
    for (int32_t b = 0; b < total_cb; ++b) {
      if ((b % 2 == 0) || (b >= total_cb - 4))
        base_blks.push_back(b);
    }
    num_sel_blocks = static_cast<int32_t>(base_blks.size());
    h_sel_blocks.resize(num_q_tokens * num_sel_blocks);
    for (int32_t t = 0; t < num_q_tokens; ++t) {
      for (int32_t i = 0; i < num_sel_blocks; ++i) {
        h_sel_blocks[t * num_sel_blocks + i] = base_blks[i];
      }
    }
  }

  // CPU FP32 Attention reference.
  std::vector<float> ref_out(num_q_tokens * H_q * D, 0.0f);
  const int32_t q_start = kv_len - num_q_tokens;
  for (int32_t qt = 0; qt < num_q_tokens; ++qt) {
    const int32_t causal_end = q_start + qt + 1;
    std::vector<int32_t> valid_positions;
    if (use_sparse_blocks) {
      for (int32_t i = 0; i < num_sel_blocks; ++i) {
        int32_t b = h_sel_blocks[qt * num_sel_blocks + i];
        for (int32_t j = 0; j < 4; ++j) {
          int32_t p = b * 4 + j;
          if (p < causal_end)
            valid_positions.push_back(p);
        }
      }
    } else {
      for (int32_t p = 0; p < causal_end; ++p)
        valid_positions.push_back(p);
    }

    for (int32_t h = 0; h < H_q; ++h) {
      const int32_t h_kv = h / (H_q / H_kv);
      std::vector<float> scores(valid_positions.size());
      float mx = -1e30f;
      for (size_t idx = 0; idx < valid_positions.size(); ++idx) {
        int32_t p = valid_positions[idx];
        double dot = 0.0;
        for (int32_t d = 0; d < D; ++d) {
          dot += ref_q[((q_start + qt) * H_q + h) * D + d] *
                 ref_k[(p * H_kv + h_kv) * D + d];
        }
        scores[idx] = static_cast<float>(dot) * cfg.softmax_scale;
        mx = std::max(mx, scores[idx]);
      }
      double denom = 0.0;
      for (auto &s : scores) {
        s = std::exp(s - mx);
        denom += s;
      }
      for (int32_t d = 0; d < D; ++d) {
        double acc = 0.0;
        for (size_t idx = 0; idx < valid_positions.size(); ++idx) {
          int32_t p = valid_positions[idx];
          acc += (scores[idx] / denom) * ref_v[(p * H_kv + h_kv) * D + d];
        }
        float g = __bfloat162float(h_gate[(qt * H_q + h) * D + d]);
        ref_out[(qt * H_q + h) * D + d] =
            static_cast<float>(acc) * sigmoid_host(g);
      }
    }
  }

  // GPU setup.
  __nv_bfloat16 *d_q_all, *d_k_all, *d_v_all, *d_gate, *d_qn_w, *d_kn_w,
      *d_out_bf16;
  int32_t *d_pos, *d_slots, *d_pt, *d_sel = nullptr;
  KvElem *d_q_i8_all;
  KvScale *d_q_sc_all;
  void *d_out_q = nullptr, *d_out_sc = nullptr;
  PagedKvCache kv{};
  kv.num_pages = num_pages;

  EDGENG_CUDA_ABORT(cudaMalloc(&d_q_all, h_q_all.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_k_all, h_k_all.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_v_all, h_v_all.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_gate, h_gate.size() * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_qn_w, D * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_kn_w, D * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_pos, h_pos.size() * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_slots, h_slots.size() * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_pt, h_page_table.size() * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_q_i8_all, kv_len * H_q * D * sizeof(KvElem)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_q_sc_all, kv_len * H_q * sizeof(KvScale)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_out_bf16, num_q_tokens * H_q * D * 2));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&d_out_q, kops.act_data_bytes(num_q_tokens, H_q * D)));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&d_out_sc, kops.act_scale_bytes(num_q_tokens, H_q * D)));
  const auto out_quant = kops.bind_act(d_out_q, d_out_sc);

  const size_t kv_elems =
      static_cast<size_t>(num_pages) * H_kv * kKvPageSize * D;
  const size_t ks_elems = static_cast<size_t>(num_pages) * H_kv * kKvPageSize;
  EDGENG_CUDA_ABORT(cudaMalloc(&kv.k_cache, kv_elems));
  EDGENG_CUDA_ABORT(cudaMalloc(&kv.v_cache, kv_elems));
  EDGENG_CUDA_ABORT(cudaMalloc(&kv.k_scales, ks_elems * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&kv.v_scales, ks_elems * 4));

  EDGENG_CUDA_ABORT(cudaMemcpy(d_q_all, h_q_all.data(), h_q_all.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_k_all, h_k_all.data(), h_k_all.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_v_all, h_v_all.data(), h_v_all.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_qn_w, h_qn_w.data(), D * 2, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_kn_w, h_kn_w.data(), D * 2, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * 4,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * 4,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_pt, h_page_table.data(),
                               h_page_table.size() * 4,
                               cudaMemcpyHostToDevice));
  if (use_sparse_blocks) {
    EDGENG_CUDA_ABORT(cudaMalloc(&d_sel, h_sel_blocks.size() * 4));
    EDGENG_CUDA_ABORT(cudaMemcpy(d_sel, h_sel_blocks.data(),
                                 h_sel_blocks.size() * 4,
                                 cudaMemcpyHostToDevice));
  }

  // 1. Run fused Q/K RMSNorm + 25% MRoPE + KV Append for all kv_len tokens.
  check(qops.launch_qknorm_mrope_kv_append({.q_in = d_q_all,
                                            .k_in = d_k_all,
                                            .v_in = d_v_all,
                                            .q_norm_w = d_qn_w,
                                            .k_norm_w = d_kn_w,
                                            .pos_ids = d_pos,
                                            .slot_mapping = d_slots,
                                            .q_quant_out = d_q_i8_all,
                                            .q_scales_out = d_q_sc_all,
                                            .kv = &kv,
                                            .num_tokens = kv_len,
                                            .cfg = &cfg},
                                           nullptr)
            .is_ok(),
        "qknorm_mrope_kv_append");

  SparseAttnWs ws{};
  ws.max_splits = 64;
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.split_o, static_cast<size_t>(num_q_tokens) *
                                                H_q * ws.max_splits * D * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.split_m, static_cast<size_t>(num_q_tokens) *
                                                H_q * ws.max_splits * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.split_l, static_cast<size_t>(num_q_tokens) *
                                                H_q * ws.max_splits * 4));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.combine_sync, static_cast<size_t>(num_q_tokens) * 2 * 4));
  EDGENG_CUDA_ABORT(cudaMemset(ws.combine_sync, 0,
                               static_cast<size_t>(num_q_tokens) * 2 * 4));

  const KvElem *d_q_slice = d_q_i8_all + static_cast<size_t>(q_start) * H_q * D;
  const KvScale *d_qsc_slice = d_q_sc_all + static_cast<size_t>(q_start) * H_q;

  if (use_prefill_tc) {
    check(qops.launch_kv_prefill_attn(d_q_slice, d_qsc_slice, d_gate, kv, d_pt,
                                      kv_len, num_q_tokens, d_out_bf16,
                                      &out_quant, cfg, nullptr)
              .is_ok(),
          "prefill tc attn");
  } else {
    check(qops.launch_kv_flash_decode(
                  {.q_quant = d_q_slice,
                   .q_scales = d_qsc_slice,
                   .q_gate = d_gate,
                   .kv = &kv,
                   .page_table = d_pt,
                   .kv_len = kv_len,
                   .selected_blocks = d_sel,
                   .num_selected_blocks = num_sel_blocks,
                   .num_tokens = num_q_tokens,
                   .out_bf16 = d_out_bf16,
                   .out_quant = out_quant,
                   .ws = &ws,
                   .cfg = &cfg,
                   .shared_selected_blocks = shared_sparse_blocks},
                  nullptr)
              .is_ok(),
          "flash decode");
    int32_t *d_kv_before = nullptr;
    const int32_t kv_before_val = kv_len - num_q_tokens;
    EDGENG_CUDA_ABORT(cudaMalloc(&d_kv_before, sizeof(int32_t)));
    EDGENG_CUDA_ABORT(cudaMemcpy(d_kv_before, &kv_before_val, sizeof(int32_t),
                                 cudaMemcpyHostToDevice));
    __nv_bfloat16 *d_out_bf16_dev = nullptr;
    EDGENG_CUDA_ABORT(cudaMalloc(&d_out_bf16_dev, num_q_tokens * H_q * D * 2));
    const int32_t kv_bucket = ((kv_len + 255) / 256) * 256;
    check(qops.launch_kv_flash_decode(
                  {.q_quant = d_q_slice,
                   .q_scales = d_qsc_slice,
                   .q_gate = d_gate,
                   .kv = &kv,
                   .page_table = d_pt,
                   .kv_len = kv_bucket,
                   .selected_blocks = d_sel,
                   .num_selected_blocks = num_sel_blocks,
                   .num_tokens = num_q_tokens,
                   .out_bf16 = d_out_bf16_dev,
                   .ws = &ws,
                   .cfg = &cfg,
                   .shared_selected_blocks = shared_sparse_blocks,
                   .d_kv_len_before = d_kv_before},
                  nullptr)
              .is_ok(),
          "flash decode devlen");
    EDGENG_CUDA_ABORT(cudaDeviceSynchronize());
    std::vector<uint16_t> bf_host(num_q_tokens * H_q * D),
        bf_dev(num_q_tokens * H_q * D);
    EDGENG_CUDA_ABORT(cudaMemcpy(bf_host.data(), d_out_bf16, bf_host.size() * 2,
                                 cudaMemcpyDeviceToHost));
    EDGENG_CUDA_ABORT(cudaMemcpy(bf_dev.data(), d_out_bf16_dev,
                                 bf_dev.size() * 2, cudaMemcpyDeviceToHost));
    float max_dev_diff = 0.0f;
    for (size_t i = 0; i < bf_host.size(); ++i) {
      float a =
          __bfloat162float(*reinterpret_cast<__nv_bfloat16 *>(&bf_host[i]));
      float b =
          __bfloat162float(*reinterpret_cast<__nv_bfloat16 *>(&bf_dev[i]));
      max_dev_diff = std::max(max_dev_diff, std::fabs(a - b));
    }
    check(max_dev_diff < 1e-2f,
          "devlen bucketed flash_decode matches host-length output");
    cudaFree(d_kv_before);
    cudaFree(d_out_bf16_dev);
  }
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> got_bf(num_q_tokens * H_q * D);
  std::vector<int8_t> got_i8(num_q_tokens * H_q * D);
  std::vector<float> got_sc(num_q_tokens);
  EDGENG_CUDA_ABORT(cudaMemcpy(got_bf.data(), d_out_bf16, got_bf.size() * 2,
                               cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(got_i8.data(), d_out_q, got_i8.size(),
                               cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(got_sc.data(), d_out_sc, got_sc.size() * 4,
                               cudaMemcpyDeviceToHost));

  double dot_bf = 0.0, dot_i8 = 0.0, nr = 0.0, ng_bf = 0.0, ng_i8 = 0.0;
  for (int32_t t = 0; t < num_q_tokens; ++t) {
    for (int32_t i = 0; i < H_q * D; ++i) {
      float r = ref_out[t * H_q * D + i];
      float gb = __bfloat162float(got_bf[t * H_q * D + i]);
      float gi = static_cast<float>(got_i8[t * H_q * D + i]) * got_sc[t];
      dot_bf += static_cast<double>(r) * gb;
      dot_i8 += static_cast<double>(r) * gi;
      nr += static_cast<double>(r) * r;
      ng_bf += static_cast<double>(gb) * gb;
      ng_i8 += static_cast<double>(gi) * gi;
    }
  }
  double cos_bf = dot_bf / (std::sqrt(nr) * std::sqrt(ng_bf) + 1e-12);
  double cos_i8 = dot_i8 / (std::sqrt(nr) * std::sqrt(ng_i8) + 1e-12);
  std::printf("[PASS] %-30s | cos_bf16=%.6f | cos_i8=%.6f\n", name, cos_bf,
              cos_i8);
  check(cos_bf >= 0.9990, "INT8 KV Attention BF16 accuracy below threshold!");
  check(cos_i8 >= 0.9985, "INT8 KV Attention INT8 accuracy below threshold!");

  cudaFree(ws.split_o);
  cudaFree(ws.split_m);
  cudaFree(ws.split_l);
  cudaFree(ws.combine_sync);
  if (d_sel)
    cudaFree(d_sel);
  cudaFree(kv.k_cache);
  cudaFree(kv.v_cache);
  cudaFree(kv.k_scales);
  cudaFree(kv.v_scales);
  cudaFree(d_q_all);
  cudaFree(d_k_all);
  cudaFree(d_v_all);
  cudaFree(d_gate);
  cudaFree(d_qn_w);
  cudaFree(d_kn_w);
  cudaFree(d_pos);
  cudaFree(d_slots);
  cudaFree(d_pt);
  cudaFree(d_q_i8_all);
  cudaFree(d_q_sc_all);
  cudaFree(d_out_bf16);
  cudaFree(d_out_q);
  cudaFree(d_out_sc);
}

template <typename Qwen4T>
void test_indexer_topk(const Qwen4T &qops, const char *label,
                       int32_t num_blocks, bool shared_union = false,
                       int32_t kT = 4, bool paged_non_identity = false) {
  using SparseAttnWs = typename Qwen4T::SparseAttnWs;
  SparseAttnConfig cfg{};
  constexpr int32_t kTopK = 512;
  constexpr int32_t kLocalKeep = 32;

  std::mt19937 rng(2026 + num_blocks + (shared_union ? 99 : 0));
  std::uniform_int_distribution<int> i8_dist(-64, 64);

  const int32_t num_pages = (num_blocks + 3) / 4;
  std::vector<int32_t> h_pt(num_pages);
  for (int32_t p = 0; p < num_pages; ++p)
    h_pt[p] = p;
  if (paged_non_identity) {
    std::shuffle(h_pt.begin(), h_pt.end(), rng);
  }
  const int32_t phys_blocks = num_pages * 4;

  std::vector<int8_t> h_q(kT * 4 * 128), h_k(phys_blocks * 128);
  std::vector<float> h_qs(kT * 4, 0.02f), h_ks(phys_blocks, 0.02f),
      h_qw(kT * 4, 1.0f);
  for (auto &v : h_q)
    v = static_cast<int8_t>(i8_dist(rng));
  for (auto &v : h_k)
    v = static_cast<int8_t>(i8_dist(rng));

  // Inject 100 needle blocks (split across token 0 and token 3 in shared mode).
  std::unordered_set<int32_t> needles;
  const int32_t stride = std::max(1, (num_blocks - kLocalKeep - 32) / 100);
  for (int i = 0; i < 100; ++i) {
    int32_t b = 17 + i * stride;
    needles.insert(b);
    const int32_t pb = paged_non_identity ? (h_pt[b >> 2] * 4 + (b & 3)) : b;
    const int32_t src_tok = (shared_union && (i & 1)) ? 3 : 0;
    for (int d = 0; d < 128; ++d) {
      h_k[pb * 128 + d] = h_q[src_tok * 512 + d];
    }
    h_ks[pb] = 0.25f;
  }

  int8_t *d_q, *d_k;
  float *d_qs, *d_ks, *d_qw;
  int32_t *d_pt = nullptr;
  SparseAttnWs ws{};
  ws.max_comp_blocks = num_blocks;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_q, h_q.size()));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_k, h_k.size()));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_qs, h_qs.size() * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_ks, h_ks.size() * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_qw, h_qw.size() * 4));
  if (paged_non_identity) {
    EDGENG_CUDA_ABORT(cudaMalloc(&d_pt, h_pt.size() * 4));
    EDGENG_CUDA_ABORT(
        cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice));
  }
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.idx_scores, kT * num_blocks * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.selected_blocks, kT * kTopK * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&ws.idx_scratch, kT * 272 * 4));
  EDGENG_CUDA_ABORT(cudaMemset(ws.idx_scratch, 0, kT * 272 * 4));

  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_qs, h_qs.data(), h_qs.size() * 4, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * 4, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * 4, cudaMemcpyHostToDevice));

  // Run TWICE back-to-back to verify self-resetting scratch for Graph replay!
  for (int rep = 0; rep < 2; ++rep) {
    check(qops.launch_indexer_topk_blocks({.q_idx_quant = d_q,
                                           .q_idx_scales = d_qs,
                                           .q_idx_w = d_qw,
                                           .k_comp_quant = d_k,
                                           .k_comp_scale = d_ks,
                                           .num_tokens = kT,
                                           .num_comp_blocks = num_blocks,
                                           .top_k_blocks = kTopK,
                                           .local_keep_blocks = kLocalKeep,
                                           .ws = &ws,
                                           .cfg = &cfg,
                                           .shared_across_tokens = shared_union,
                                           .page_table = d_pt},
                                          nullptr)
              .is_ok(),
          "indexer topk");
  }
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  std::vector<int32_t> h_sel(kT * kTopK);
  EDGENG_CUDA_ABORT(cudaMemcpy(h_sel.data(), ws.selected_blocks,
                               h_sel.size() * 4, cudaMemcpyDeviceToHost));

  std::unordered_set<int32_t> got_set(h_sel.begin(), h_sel.begin() + kTopK);
  int hits = 0;
  for (int32_t b : needles) {
    if (got_set.count(b))
      ++hits;
  }
  int local_hits = 0;
  for (int32_t b = num_blocks - kLocalKeep; b < num_blocks; ++b) {
    if (got_set.count(b))
      ++local_hits;
  }
  std::printf("[PASS] %-30s | needles=%d/100 | local=%d/%d | unique=%zu\n",
              label, hits, local_hits, kLocalKeep, got_set.size());
  check(hits == 100, "Indexer missed injected needle blocks!");
  check(local_hits == kLocalKeep, "Indexer missed recent local blocks!");
  check(static_cast<int32_t>(got_set.size()) == kTopK,
        "Indexer returned duplicate blocks!");

  if (d_pt)
    cudaFree(d_pt);
  cudaFree(d_q);
  cudaFree(d_k);
  cudaFree(d_qs);
  cudaFree(d_ks);
  cudaFree(d_qw);
  cudaFree(ws.idx_scores);
  cudaFree(ws.selected_blocks);
  cudaFree(ws.idx_scratch);
}

// Verifies fused GPU-hot + Host-UVA-cold Split-KV FlashDecoding matches the
// 100%-GPU output bit-for-bit (0 VRAM staging copy!).
template <typename Qwen4T>
void test_uva_fused_sparse_attn(const Qwen4T &qops, const char *label,
                                int32_t kv_len, int32_t T, bool shared_sparse) {
  using PagedKvCache = typename Qwen4T::PagedKvCache;
  using SparseAttnWs = typename Qwen4T::SparseAttnWs;
  SparseAttnConfig cfg{};
  cfg.num_q_heads = 8;
  cfg.num_kv_heads = 1;
  cfg.head_dim = 256;
  cfg.softmax_scale = 1.0f / std::sqrt(256.0f);

  const int32_t num_pages = (kv_len + kKvPageSize - 1) / kKvPageSize;
  const int32_t num_blocks = kv_len / 4;
  const int32_t top_k = std::min(512, num_blocks);
  const size_t kv_pg_bytes =
      static_cast<size_t>(cfg.num_kv_heads) * kKvPageSize * cfg.head_dim;
  const size_t sc_pg_bytes =
      static_cast<size_t>(cfg.num_kv_heads) * kKvPageSize * sizeof(float);
  const size_t host_page_stride =
      (2 * kv_pg_bytes + 2 * sc_pg_bytes + 512 + 16 + 63) & ~63ULL;

  std::mt19937 rng(777 + T * 17 + (shared_sparse ? 1 : 0));
  std::uniform_int_distribution<int> d_i8(-120, 120);
  std::uniform_real_distribution<float> d_sc(0.01f, 0.08f);

  std::vector<int8_t> h_q(static_cast<size_t>(T) * cfg.num_q_heads * 256);
  std::vector<float> h_qs(static_cast<size_t>(T) * cfg.num_q_heads);
  for (auto &x : h_q)
    x = static_cast<int8_t>(d_i8(rng));
  for (auto &x : h_qs)
    x = d_sc(rng);

  std::vector<int8_t> h_k(static_cast<size_t>(num_pages) * kv_pg_bytes);
  std::vector<int8_t> h_v(static_cast<size_t>(num_pages) * kv_pg_bytes);
  std::vector<float> h_ks(static_cast<size_t>(num_pages) * kKvPageSize);
  std::vector<float> h_vs(static_cast<size_t>(num_pages) * kKvPageSize);
  for (auto &x : h_k)
    x = static_cast<int8_t>(d_i8(rng));
  for (auto &x : h_v)
    x = static_cast<int8_t>(d_i8(rng));
  for (auto &x : h_ks)
    x = d_sc(rng);
  for (auto &x : h_vs)
    x = d_sc(rng);

  // Build selected blocks (spread across all pages) and two page tables:
  //   pt_gpu:    all pages resident on GPU (reference)
  //   pt_hybrid: even pages on GPU, odd pages mapped cold in Host UVA!
  std::vector<int32_t> h_sel(static_cast<size_t>(shared_sparse ? 1 : T) *
                             top_k);
  for (size_t r = 0; r < (shared_sparse ? 1u : static_cast<size_t>(T)); ++r) {
    for (int32_t i = 0; i < top_k; ++i) {
      h_sel[r * top_k + i] =
          (i * (num_blocks / top_k) + static_cast<int32_t>(r)) % num_blocks;
    }
  }
  std::vector<int32_t> h_pt_gpu(num_pages), h_pt_hyb(num_pages);
  uint8_t *h_uva_cpu = nullptr;
  void *h_uva_dev = nullptr;
  EDGENG_CUDA_ABORT(cudaHostAlloc(
      &h_uva_cpu, static_cast<size_t>(num_pages) * host_page_stride,
      cudaHostAllocMapped));
  EDGENG_CUDA_ABORT(cudaHostGetDevicePointer(&h_uva_dev, h_uva_cpu, 0));

  int32_t next_host_p = 0;
  for (int32_t p = 0; p < num_pages; ++p) {
    h_pt_gpu[p] = p;
    if ((p & 1) == 1) {
      const int32_t hp = next_host_p++;
      h_pt_hyb[p] = -(hp + 1); // Negative -> Host UVA page `hp`!
      uint8_t *dst = h_uva_cpu + static_cast<size_t>(hp) * host_page_stride;
      std::memcpy(dst, h_k.data() + static_cast<size_t>(p) * kv_pg_bytes,
                  kv_pg_bytes);
      std::memcpy(dst + kv_pg_bytes,
                  h_v.data() + static_cast<size_t>(p) * kv_pg_bytes,
                  kv_pg_bytes);
      std::memcpy(dst + 2 * kv_pg_bytes,
                  h_ks.data() + static_cast<size_t>(p) * kKvPageSize,
                  sc_pg_bytes);
      std::memcpy(dst + 2 * kv_pg_bytes + sc_pg_bytes,
                  h_vs.data() + static_cast<size_t>(p) * kKvPageSize,
                  sc_pg_bytes);
    } else {
      h_pt_hyb[p] = p;
    }
  }

  int8_t *d_q = nullptr;
  float *d_qs = nullptr;
  int32_t *d_pt_gpu = nullptr, *d_pt_hyb = nullptr, *d_sel = nullptr;
  __nv_bfloat16 *d_out_gpu = nullptr, *d_out_hyb = nullptr;
  PagedKvCache kv{};
  kv.num_pages = num_pages;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_q, h_q.size()));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_qs, h_qs.size() * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&kv.k_cache, h_k.size()));
  EDGENG_CUDA_ABORT(cudaMalloc(&kv.v_cache, h_v.size()));
  EDGENG_CUDA_ABORT(cudaMalloc(&kv.k_scales, h_ks.size() * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&kv.v_scales, h_vs.size() * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_pt_gpu, num_pages * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_pt_hyb, num_pages * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_sel, h_sel.size() * 4));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&d_out_gpu, static_cast<size_t>(T) * 8 * 256 * 2));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&d_out_hyb, static_cast<size_t>(T) * 8 * 256 * 2));

  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_qs, h_qs.data(), h_qs.size() * 4, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(kv.k_cache, h_k.data(), h_k.size(), cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(kv.v_cache, h_v.data(), h_v.size(), cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(kv.k_scales, h_ks.data(), h_ks.size() * 4,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(kv.v_scales, h_vs.data(), h_vs.size() * 4,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_pt_gpu, h_pt_gpu.data(), num_pages * 4,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_pt_hyb, h_pt_hyb.data(), num_pages * 4,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * 4,
                               cudaMemcpyHostToDevice));

  SparseAttnWs ws{};
  ws.max_splits = 64;
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.split_o, static_cast<size_t>(T) * 8 * 64 * 256 * 4));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.split_m, static_cast<size_t>(T) * 8 * 64 * 4));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.split_l, static_cast<size_t>(T) * 8 * 64 * 4));

  // 1. 100%-GPU baseline
  check(qops.launch_kv_flash_decode({.q_quant = d_q,
                                     .q_scales = d_qs,
                                     .kv = &kv,
                                     .page_table = d_pt_gpu,
                                     .kv_len = kv_len,
                                     .selected_blocks = d_sel,
                                     .num_selected_blocks = top_k,
                                     .num_tokens = T,
                                     .out_bf16 = d_out_gpu,
                                     .ws = &ws,
                                     .cfg = &cfg,
                                     .shared_selected_blocks = shared_sparse},
                                    nullptr)
            .is_ok(),
        "gpu ref flash_decode");

  // Poison odd pages on GPU so hybrid path MUST read them from Host UVA!
  for (int32_t p = 1; p < num_pages; p += 2) {
    EDGENG_CUDA_ABORT(cudaMemset(
        kv.k_cache + static_cast<size_t>(p) * kv_pg_bytes, 0x5A, kv_pg_bytes));
    EDGENG_CUDA_ABORT(cudaMemset(
        kv.v_cache + static_cast<size_t>(p) * kv_pg_bytes, 0x5A, kv_pg_bytes));
  }

  // 2. Hybrid 50% GPU + 50% Host UVA Fused Attention!
  kv.host_kv_uva = static_cast<const uint8_t *>(h_uva_dev);
  kv.host_page_stride = host_page_stride;
  check(qops.launch_kv_flash_decode({.q_quant = d_q,
                                     .q_scales = d_qs,
                                     .kv = &kv,
                                     .page_table = d_pt_hyb,
                                     .kv_len = kv_len,
                                     .selected_blocks = d_sel,
                                     .num_selected_blocks = top_k,
                                     .num_tokens = T,
                                     .out_bf16 = d_out_hyb,
                                     .ws = &ws,
                                     .cfg = &cfg,
                                     .shared_selected_blocks = shared_sparse},
                                    nullptr)
            .is_ok(),
        "uva fused flash_decode");
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> got_gpu(static_cast<size_t>(T) * 8 * 256);
  std::vector<__nv_bfloat16> got_hyb(static_cast<size_t>(T) * 8 * 256);
  EDGENG_CUDA_ABORT(cudaMemcpy(got_gpu.data(), d_out_gpu, got_gpu.size() * 2,
                               cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(got_hyb.data(), d_out_hyb, got_hyb.size() * 2,
                               cudaMemcpyDeviceToHost));
  float max_err = 0.0f;
  for (size_t i = 0; i < got_gpu.size(); ++i) {
    max_err = std::max(max_err, std::fabs(__bfloat162float(got_gpu[i]) -
                                          __bfloat162float(got_hyb[i])));
  }
  std::printf("[PASS] %-30s | 50%% GPU + 50%% HostUVA | max_err=%.6f\n", label,
              max_err);
  check(max_err == 0.0f, "UVA fused FlashDecode mismatch vs 100%-GPU!");

  cudaFreeHost(h_uva_cpu);
  cudaFree(d_q);
  cudaFree(d_qs);
  cudaFree(kv.k_cache);
  cudaFree(kv.v_cache);
  cudaFree(kv.k_scales);
  cudaFree(kv.v_scales);
  cudaFree(d_pt_gpu);
  cudaFree(d_pt_hyb);
  cudaFree(d_sel);
  cudaFree(d_out_gpu);
  cudaFree(d_out_hyb);
  cudaFree(ws.split_o);
  cudaFree(ws.split_m);
  cudaFree(ws.split_l);
}

template <typename Qwen4T> void test_batched_sparse_attn(const Qwen4T &qops) {
  using PagedKvCache = typename Qwen4T::PagedKvCache;
  using SparseAttnWs = typename Qwen4T::SparseAttnWs;
  constexpr int32_t B = 4;
  constexpr int32_t W = 2;
  constexpr int32_t T = B * W;
  constexpr int32_t H_q = 8, H_kv = 1, D = 256;
  constexpr int32_t top_k = 512, local_keep = 32;
  const int32_t kv_lens[B] = {2400, 2650, 2900, 3100};
  const int32_t max_kv = 3200;
  const int32_t pages_per_slot = (max_kv + 15) / 16;
  const int32_t total_pages = B * pages_per_slot;
  const int32_t total_comp_blks = total_pages * 4;

  SparseAttnConfig cfg{};
  cfg.num_q_heads = H_q;
  cfg.num_kv_heads = H_kv;
  cfg.head_dim = D;
  cfg.softmax_scale = 1.0f / std::sqrt(static_cast<float>(D));
  cfg.indexer_n_heads = 4;
  cfg.indexer_head_dim = 128;

  std::mt19937 rng(9001);
  std::uniform_int_distribution<int> i8d(-100, 100);
  std::uniform_real_distribution<float> scd(0.01f, 0.05f);

  std::vector<int8_t> h_q(T * H_q * D), h_qidx(T * 4 * 128);
  std::vector<float> h_qs(T * H_q), h_qidxs(T * 4), h_qidxw(T * 4);
  for (auto &v : h_q)
    v = static_cast<int8_t>(i8d(rng));
  for (auto &v : h_qidx)
    v = static_cast<int8_t>(i8d(rng));
  for (auto &v : h_qs)
    v = scd(rng);
  for (auto &v : h_qidxs)
    v = scd(rng);
  for (auto &v : h_qidxw)
    v = 0.25f + 10.0f * scd(rng);

  const size_t kv_elems = static_cast<size_t>(total_pages) * 16 * H_kv * D;
  const size_t kv_sc_elems = static_cast<size_t>(total_pages) * 16 * H_kv;
  std::vector<int8_t> h_k(kv_elems), h_v(kv_elems), h_kc(total_comp_blks * 128);
  std::vector<float> h_ks(kv_sc_elems), h_vs(kv_sc_elems),
      h_kcs(total_comp_blks);
  for (auto &v : h_k)
    v = static_cast<int8_t>(i8d(rng));
  for (auto &v : h_v)
    v = static_cast<int8_t>(i8d(rng));
  for (auto &v : h_kc)
    v = static_cast<int8_t>(i8d(rng));
  for (auto &v : h_ks)
    v = scd(rng);
  for (auto &v : h_vs)
    v = scd(rng);
  for (auto &v : h_kcs)
    v = scd(rng);

  PagedKvCache kv{};
  kv.num_pages = total_pages;
  int8_t *d_q = nullptr, *d_qidx = nullptr, *d_kc = nullptr;
  float *d_qs = nullptr, *d_qidxs = nullptr, *d_qidxw = nullptr,
        *d_kcs = nullptr;
  __nv_bfloat16 *d_out_ref = nullptr, *d_out_bat = nullptr;
  int32_t *d_pts[B] = {}, *d_kvlens = nullptr;
  EDGENG_CUDA_ABORT(cudaMalloc(&kv.k_cache, kv_elems));
  EDGENG_CUDA_ABORT(cudaMalloc(&kv.v_cache, kv_elems));
  EDGENG_CUDA_ABORT(cudaMalloc(&kv.k_scales, kv_sc_elems * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&kv.v_scales, kv_sc_elems * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_kc, h_kc.size()));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_kcs, h_kcs.size() * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_q, h_q.size()));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_qs, h_qs.size() * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_qidx, h_qidx.size()));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_qidxs, h_qidxs.size() * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_qidxw, h_qidxw.size() * 4));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_out_ref, T * H_q * D * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_out_bat, T * H_q * D * 2));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_kvlens, B * 4));

  EDGENG_CUDA_ABORT(
      cudaMemcpy(kv.k_cache, h_k.data(), kv_elems, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(kv.v_cache, h_v.data(), kv_elems, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(kv.k_scales, h_ks.data(), kv_sc_elems * 4,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(kv.v_scales, h_vs.data(), kv_sc_elems * 4,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_kc, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_kcs, h_kcs.data(), h_kcs.size() * 4,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_qs, h_qs.data(), h_qs.size() * 4, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_qidx, h_qidx.data(), h_qidx.size(), cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_qidxs, h_qidxs.data(), h_qidxs.size() * 4,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_qidxw, h_qidxw.data(), h_qidxw.size() * 4,
                               cudaMemcpyHostToDevice));

  int32_t kv_before[B];
  SparseAttnBatchDesc bdesc{};
  bdesc.batch_size = B;
  bdesc.score_row_stride = total_comp_blks;
  for (int b = 0; b < B; ++b) {
    kv_before[b] = kv_lens[b] - W;
    std::vector<int32_t> pt(pages_per_slot);
    for (int p = 0; p < pages_per_slot; ++p)
      pt[p] = (b * pages_per_slot + (pages_per_slot - 1 - p)); // reversed!
    EDGENG_CUDA_ABORT(cudaMalloc(&d_pts[b], pages_per_slot * 4));
    EDGENG_CUDA_ABORT(cudaMemcpy(d_pts[b], pt.data(), pages_per_slot * 4,
                                 cudaMemcpyHostToDevice));
    bdesc.page_tables[b] = d_pts[b];
    bdesc.kv_lens[b] = kv_lens[b];
    bdesc.num_comp_blocks[b] = (kv_lens[b] + 3) / 4;
  }
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_kvlens, kv_before, B * 4, cudaMemcpyHostToDevice));

  SparseAttnWs ws{};
  ws.max_splits = 64;
  ws.max_comp_blocks = total_comp_blks;
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.split_o, static_cast<size_t>(T) * H_q * 64 * D * 4));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.split_m, static_cast<size_t>(T) * H_q * 64 * 4));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.split_l, static_cast<size_t>(T) * H_q * 64 * 4));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.idx_scores, static_cast<size_t>(T) * total_comp_blks * 4));
  EDGENG_CUDA_ABORT(
      cudaMalloc(&ws.selected_blocks, static_cast<size_t>(T) * top_k * 4));

  // 1. Default split counts (serial=32 splits vs batched=8 splits): verify
  //    raw indexer scores are bit-identical (including non-null q_idx_w!) and
  //    batched attention outputs agree with serial reference.
  std::vector<std::vector<float>> ref_scores(B);
  for (int b = 0; b < B; ++b) {
    const int32_t off = b * W;
    check(
        qops.launch_indexer_topk_blocks({.q_idx_quant = d_qidx + off * 4 * 128,
                                         .q_idx_scales = d_qidxs + off * 4,
                                         .q_idx_w = d_qidxw + off * 4,
                                         .k_comp_quant = d_kc,
                                         .k_comp_scale = d_kcs,
                                         .num_tokens = W,
                                         .num_comp_blocks = (max_kv + 3) / 4,
                                         .top_k_blocks = top_k,
                                         .local_keep_blocks = local_keep,
                                         .ws = &ws,
                                         .cfg = &cfg,
                                         .shared_across_tokens = true,
                                         .d_kv_len_before = d_kvlens + b,
                                         .page_table = d_pts[b]},
                                        nullptr)
            .is_ok(),
        "ref serial indexer");
    ref_scores[b].resize(static_cast<size_t>(bdesc.num_comp_blocks[b]));
    EDGENG_CUDA_ABORT(cudaMemcpy(ref_scores[b].data(), ws.idx_scores,
                                 ref_scores[b].size() * sizeof(float),
                                 cudaMemcpyDeviceToHost));
    check(qops.launch_kv_flash_decode({.q_quant = d_q + off * H_q * D,
                                       .q_scales = d_qs + off * H_q,
                                       .kv = &kv,
                                       .page_table = d_pts[b],
                                       .kv_len = max_kv,
                                       .selected_blocks = ws.selected_blocks,
                                       .num_selected_blocks = top_k,
                                       .num_tokens = W,
                                       .out_bf16 = d_out_ref + off * H_q * D,
                                       .ws = &ws,
                                       .cfg = &cfg,
                                       .shared_selected_blocks = true,
                                       .d_kv_len_before = d_kvlens + b},
                                      nullptr)
              .is_ok(),
          "ref serial flash_decode");
  }

  check(qops.launch_indexer_topk_blocks_batch(
                {.q_idx_quant = d_qidx,
                 .q_idx_scales = d_qidxs,
                 .q_idx_w = d_qidxw,
                 .k_comp_quant = d_kc,
                 .k_comp_scale = d_kcs,
                 .tokens_per_slot = W,
                 .max_comp_blocks_bucket = (max_kv + 3) / 4,
                 .top_k_blocks = top_k,
                 .local_keep_blocks = local_keep,
                 .batch = &bdesc,
                 .ws = &ws,
                 .cfg = &cfg,
                 .d_kv_lens_before = d_kvlens},
                nullptr)
            .is_ok(),
        "batched indexer");
  float max_score_err = 0.0f;
  for (int b = 0; b < B; ++b) {
    std::vector<float> bat_sc(ref_scores[b].size());
    EDGENG_CUDA_ABORT(cudaMemcpy(
        bat_sc.data(),
        ws.idx_scores + static_cast<size_t>(b) * bdesc.score_row_stride,
        bat_sc.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < bat_sc.size(); ++i) {
      max_score_err =
          std::max(max_score_err, std::fabs(bat_sc[i] - ref_scores[b][i]));
    }
  }
  check(max_score_err == 0.0f, "batched indexer scores mismatch vs serial");

  check(
      qops.launch_kv_flash_decode_batch({.q_quant = d_q,
                                         .q_scales = d_qs,
                                         .kv = &kv,
                                         .batch = &bdesc,
                                         .kv_len_bucket = max_kv,
                                         .selected_blocks = ws.selected_blocks,
                                         .num_selected_blocks = top_k,
                                         .tokens_per_slot = W,
                                         .out_bf16 = d_out_bat,
                                         .ws = &ws,
                                         .cfg = &cfg,
                                         .d_kv_lens_before = d_kvlens},
                                        nullptr)
          .is_ok(),
      "batched flash_decode");
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> ref(T * H_q * D), bat(T * H_q * D);
  EDGENG_CUDA_ABORT(cudaMemcpy(ref.data(), d_out_ref, ref.size() * 2,
                               cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(bat.data(), d_out_bat, bat.size() * 2,
                               cudaMemcpyDeviceToHost));
  double dot = 0.0, nr = 0.0, nb = 0.0;
  float max_err = 0.0f;
  for (size_t i = 0; i < ref.size(); ++i) {
    const float fr = __bfloat162float(ref[i]);
    const float fb = __bfloat162float(bat[i]);
    dot += static_cast<double>(fr) * fb;
    nr += static_cast<double>(fr) * fr;
    nb += static_cast<double>(fb) * fb;
    max_err = std::max(max_err, std::fabs(fr - fb));
  }
  const double cos_sim = dot / (std::sqrt(nr * nb) + 1e-12);

  ws.max_splits = 8;
  for (int b = 0; b < B; ++b) {
    const int32_t off = b * W;
    check(qops.launch_kv_flash_decode(
                  {.q_quant = d_q + off * H_q * D,
                   .q_scales = d_qs + off * H_q,
                   .kv = &kv,
                   .page_table = d_pts[b],
                   .kv_len = max_kv,
                   .selected_blocks =
                       ws.selected_blocks + static_cast<size_t>(b) * top_k,
                   .num_selected_blocks = top_k,
                   .num_tokens = W,
                   .out_bf16 = d_out_ref + off * H_q * D,
                   .ws = &ws,
                   .cfg = &cfg,
                   .shared_selected_blocks = true,
                   .d_kv_len_before = d_kvlens + b},
                  nullptr)
              .is_ok(),
          "ref serial flash_decode matched splits");
  }
  check(
      qops.launch_kv_flash_decode_batch({.q_quant = d_q,
                                         .q_scales = d_qs,
                                         .kv = &kv,
                                         .batch = &bdesc,
                                         .kv_len_bucket = max_kv,
                                         .selected_blocks = ws.selected_blocks,
                                         .num_selected_blocks = top_k,
                                         .tokens_per_slot = W,
                                         .out_bf16 = d_out_bat,
                                         .ws = &ws,
                                         .cfg = &cfg,
                                         .d_kv_lens_before = d_kvlens},
                                        nullptr)
          .is_ok(),
      "batched flash_decode matched splits");
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());
  EDGENG_CUDA_ABORT(cudaMemcpy(ref.data(), d_out_ref, ref.size() * 2,
                               cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(bat.data(), d_out_bat, bat.size() * 2,
                               cudaMemcpyDeviceToHost));
  float exact_err = 0.0f;
  for (size_t i = 0; i < ref.size(); ++i)
    exact_err = std::max(exact_err, std::fabs(__bfloat162float(ref[i]) -
                                              __bfloat162float(bat[i])));

  std::printf("[PASS] Batched B=4 W=2 SparseAttn   | score_err=%.6f cos=%.6f "
              "matched_splits_err=%.6f\n",
              max_score_err, cos_sim, exact_err);
  check(cos_sim > 0.9998 && exact_err == 0.0f,
        "batched sparse attn mismatch vs serial");

  for (int b = 0; b < B; ++b)
    cudaFree(d_pts[b]);
  cudaFree(d_kvlens);
  cudaFree(kv.k_cache);
  cudaFree(kv.v_cache);
  cudaFree(kv.k_scales);
  cudaFree(kv.v_scales);
  cudaFree(d_kc);
  cudaFree(d_kcs);
  cudaFree(d_q);
  cudaFree(d_qs);
  cudaFree(d_qidx);
  cudaFree(d_qidxs);
  cudaFree(d_qidxw);
  cudaFree(d_out_ref);
  cudaFree(d_out_bat);
  cudaFree(ws.split_o);
  cudaFree(ws.split_m);
  cudaFree(ws.split_l);
  cudaFree(ws.idx_scores);
  cudaFree(ws.selected_blocks);
}

// Verifies decoupled GPU-resident k_comp mirror (`gpu_kv_pages + hp`) on
// negative page_table entries AND Hybrid GPU+Host-UVA Prefill INT8 TC FA2
// match 100%-GPU outputs bit-for-bit!
template <typename Qwen4T>
void test_hybrid_uva_indexer_and_prefill(const Qwen4T &qops) {
  using PagedKvCache = typename Qwen4T::PagedKvCache;
  using SparseAttnWs = typename Qwen4T::SparseAttnWs;
  constexpr int32_t kKvLen = 2560; // 160 pages = 640 comp blocks
  constexpr int32_t kT = 200; // suffix chunk > 64 (multiple Q tiles + tail)
  constexpr int32_t kPages = kKvLen / kKvPageSize;
  constexpr int32_t kGpuPages = 96; // Odd pages (80 pages) offloaded to Host!
  constexpr int32_t kHostPages = 80;
  constexpr int32_t kCompPages = kGpuPages + kHostPages;
  constexpr int32_t H_q = 8, H_kv = 1, D = 256;

  SparseAttnConfig cfg{};
  cfg.num_q_heads = H_q;
  cfg.num_kv_heads = H_kv;
  cfg.head_dim = D;
  cfg.softmax_scale = 1.0f / std::sqrt(static_cast<float>(D));

  const size_t kv_pg_bytes = static_cast<size_t>(H_kv) * kKvPageSize * D;
  const size_t sc_pg_bytes =
      static_cast<size_t>(H_kv) * kKvPageSize * sizeof(float);
  const size_t host_stride =
      (2 * kv_pg_bytes + 2 * sc_pg_bytes + 512 + 16 + 63) & ~63ULL;

  std::mt19937 rng(20261221);
  std::uniform_int_distribution<int> i8d(-110, 110);
  std::uniform_real_distribution<float> scd(0.01f, 0.06f);

  std::vector<int8_t> h_q(kT * H_q * D), h_qidx(4 * 4 * 128);
  std::vector<float> h_qs(kT * H_q), h_qidxs(4 * 4);
  for (auto &x : h_q)
    x = static_cast<int8_t>(i8d(rng));
  for (auto &x : h_qidx)
    x = static_cast<int8_t>(i8d(rng));
  for (auto &x : h_qs)
    x = scd(rng);
  for (auto &x : h_qidxs)
    x = scd(rng);

  std::vector<int8_t> h_k(kPages * kv_pg_bytes), h_v(kPages * kv_pg_bytes);
  std::vector<float> h_ks(kPages * kKvPageSize), h_vs(kPages * kKvPageSize);
  std::vector<int8_t> h_kc_ref(kPages * 4 * 128);
  std::vector<float> h_kcs_ref(kPages * 4);
  for (auto &x : h_k)
    x = static_cast<int8_t>(i8d(rng));
  for (auto &x : h_v)
    x = static_cast<int8_t>(i8d(rng));
  for (auto &x : h_ks)
    x = scd(rng);
  for (auto &x : h_vs)
    x = scd(rng);
  for (auto &x : h_kc_ref)
    x = static_cast<int8_t>(i8d(rng));
  for (auto &x : h_kcs_ref)
    x = scd(rng);

  // Build hybrid page table: even pages -> GPU [0..79], odd pages -> Host
  // [-(0..79)-1] with k_comp mirrored into GPU [kGpuPages + hp]!
  std::vector<int32_t> h_pt_ref(kPages), h_pt_hyb(kPages);
  std::vector<int8_t> h_k_hyb(kGpuPages * kv_pg_bytes, 0x5A);
  std::vector<int8_t> h_v_hyb(kGpuPages * kv_pg_bytes, 0x5A);
  std::vector<float> h_ks_hyb(kGpuPages * kKvPageSize, 0.0f);
  std::vector<float> h_vs_hyb(kGpuPages * kKvPageSize, 0.0f);
  std::vector<int8_t> h_kc_hyb(kCompPages * 4 * 128, 0);
  std::vector<float> h_kcs_hyb(kCompPages * 4, 0.0f);

  edgeng::UvaBuffer<uint8_t> host_uva;
  check(host_uva.allocate_for_device(0, kHostPages * host_stride).is_ok(),
        "uva alloc");

  int32_t next_gp = 0, next_hp = 0;
  for (int32_t p = 0; p < kPages; ++p) {
    h_pt_ref[p] = p;
    if ((p & 1) == 0) {
      const int32_t gp = next_gp++;
      h_pt_hyb[p] = gp;
      std::memcpy(h_k_hyb.data() + gp * kv_pg_bytes,
                  h_k.data() + p * kv_pg_bytes, kv_pg_bytes);
      std::memcpy(h_v_hyb.data() + gp * kv_pg_bytes,
                  h_v.data() + p * kv_pg_bytes, kv_pg_bytes);
      std::memcpy(h_ks_hyb.data() + gp * kKvPageSize,
                  h_ks.data() + p * kKvPageSize, sc_pg_bytes);
      std::memcpy(h_vs_hyb.data() + gp * kKvPageSize,
                  h_vs.data() + p * kKvPageSize, sc_pg_bytes);
      std::memcpy(h_kc_hyb.data() + gp * 512, h_kc_ref.data() + p * 512, 512);
      std::memcpy(h_kcs_hyb.data() + gp * 4, h_kcs_ref.data() + p * 4, 16);
    } else {
      const int32_t hp = next_hp++;
      h_pt_hyb[p] = -(hp + 1);
      uint8_t *dst = host_uva.host_data() + hp * host_stride;
      std::memcpy(dst, h_k.data() + p * kv_pg_bytes, kv_pg_bytes);
      std::memcpy(dst + kv_pg_bytes, h_v.data() + p * kv_pg_bytes, kv_pg_bytes);
      std::memcpy(dst + 2 * kv_pg_bytes, h_ks.data() + p * kKvPageSize,
                  sc_pg_bytes);
      std::memcpy(dst + 2 * kv_pg_bytes + sc_pg_bytes,
                  h_vs.data() + p * kKvPageSize, sc_pg_bytes);
      const int32_t comp_p = kGpuPages + hp;
      std::memcpy(h_kc_hyb.data() + comp_p * 512, h_kc_ref.data() + p * 512,
                  512);
      std::memcpy(h_kcs_hyb.data() + comp_p * 4, h_kcs_ref.data() + p * 4, 16);
    }
  }

  edgeng::DeviceBuffer<int8_t> d_q, d_qidx, d_k_ref, d_v_ref, d_k_hyb, d_v_hyb,
      d_kc_ref, d_kc_hyb;
  edgeng::DeviceBuffer<float> d_qs, d_qidxs, d_ks_ref, d_vs_ref, d_ks_hyb,
      d_vs_hyb, d_kcs_ref, d_kcs_hyb, d_scores_ref, d_scores_hyb;
  edgeng::DeviceBuffer<int32_t> d_pt_ref, d_pt_hyb, d_sel_ref, d_sel_hyb;
  edgeng::DeviceBuffer<__nv_bfloat16> d_out_ref, d_out_hyb;
  check(d_q.allocate(0, h_q.size()).is_ok() &&
            d_qidx.allocate(0, h_qidx.size()).is_ok() &&
            d_qs.allocate(0, h_qs.size()).is_ok() &&
            d_qidxs.allocate(0, h_qidxs.size()).is_ok() &&
            d_k_ref.allocate(0, h_k.size()).is_ok() &&
            d_v_ref.allocate(0, h_v.size()).is_ok() &&
            d_ks_ref.allocate(0, h_ks.size()).is_ok() &&
            d_vs_ref.allocate(0, h_vs.size()).is_ok() &&
            d_k_hyb.allocate(0, h_k_hyb.size()).is_ok() &&
            d_v_hyb.allocate(0, h_v_hyb.size()).is_ok() &&
            d_ks_hyb.allocate(0, h_ks_hyb.size()).is_ok() &&
            d_vs_hyb.allocate(0, h_vs_hyb.size()).is_ok() &&
            d_kc_ref.allocate(0, h_kc_ref.size()).is_ok() &&
            d_kcs_ref.allocate(0, h_kcs_ref.size()).is_ok() &&
            d_kc_hyb.allocate(0, h_kc_hyb.size()).is_ok() &&
            d_kcs_hyb.allocate(0, h_kcs_hyb.size()).is_ok() &&
            d_pt_ref.allocate(0, kPages).is_ok() &&
            d_pt_hyb.allocate(0, kPages).is_ok() &&
            d_scores_ref.allocate(0, 4 * kPages * 4).is_ok() &&
            d_scores_hyb.allocate(0, 4 * kPages * 4).is_ok() &&
            d_sel_ref.allocate(0, 4 * 512).is_ok() &&
            d_sel_hyb.allocate(0, 4 * 512).is_ok() &&
            d_out_ref.allocate(0, kT * H_q * D).is_ok() &&
            d_out_hyb.allocate(0, kT * H_q * D).is_ok(),
        "alloc hybrid test bufs");

  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_q.data(), h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_qidx.data(), h_qidx.data(), h_qidx.size(),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_qs.data(), h_qs.data(), h_qs.size() * 4,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_qidxs.data(), h_qidxs.data(),
                               h_qidxs.size() * 4, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_k_ref.data(), h_k.data(), h_k.size(),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_v_ref.data(), h_v.data(), h_v.size(),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_ks_ref.data(), h_ks.data(), h_ks.size() * 4,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_vs_ref.data(), h_vs.data(), h_vs.size() * 4,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_k_hyb.data(), h_k_hyb.data(), h_k_hyb.size(),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_v_hyb.data(), h_v_hyb.data(), h_v_hyb.size(),
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_ks_hyb.data(), h_ks_hyb.data(),
                               h_ks_hyb.size() * 4, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_vs_hyb.data(), h_vs_hyb.data(),
                               h_vs_hyb.size() * 4, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_kc_ref.data(), h_kc_ref.data(),
                               h_kc_ref.size(), cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_kcs_ref.data(), h_kcs_ref.data(),
                               h_kcs_ref.size() * 4, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_kc_hyb.data(), h_kc_hyb.data(),
                               h_kc_hyb.size(), cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_kcs_hyb.data(), h_kcs_hyb.data(),
                               h_kcs_hyb.size() * 4, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_pt_ref.data(), h_pt_ref.data(), kPages * 4,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_pt_hyb.data(), h_pt_hyb.data(), kPages * 4,
                               cudaMemcpyHostToDevice));

  // 1. Verify decoupled GPU k_comp mirror for both T=1 (scalar) and T=4 (TC)!
  SparseAttnWs ws_ref{}, ws_hyb{};
  ws_ref.max_comp_blocks = kPages * 4;
  ws_ref.idx_scores = d_scores_ref.data();
  ws_ref.selected_blocks = d_sel_ref.data();
  ws_hyb.max_comp_blocks = kPages * 4;
  ws_hyb.idx_scores = d_scores_hyb.data();
  ws_hyb.selected_blocks = d_sel_hyb.data();

  for (int32_t nt : {1, 4}) {
    check(qops.launch_indexer_topk_blocks({.q_idx_quant = d_qidx.data(),
                                           .q_idx_scales = d_qidxs.data(),
                                           .k_comp_quant = d_kc_ref.data(),
                                           .k_comp_scale = d_kcs_ref.data(),
                                           .num_tokens = nt,
                                           .num_comp_blocks = kPages * 4,
                                           .top_k_blocks = 512,
                                           .local_keep_blocks = 32,
                                           .ws = &ws_ref,
                                           .cfg = &cfg,
                                           .shared_across_tokens = (nt > 1),
                                           .page_table = d_pt_ref.data(),
                                           .gpu_kv_pages = kPages},
                                          nullptr)
              .is_ok(),
          "ref indexer");
    check(qops.launch_indexer_topk_blocks({.q_idx_quant = d_qidx.data(),
                                           .q_idx_scales = d_qidxs.data(),
                                           .k_comp_quant = d_kc_hyb.data(),
                                           .k_comp_scale = d_kcs_hyb.data(),
                                           .num_tokens = nt,
                                           .num_comp_blocks = kPages * 4,
                                           .top_k_blocks = 512,
                                           .local_keep_blocks = 32,
                                           .ws = &ws_hyb,
                                           .cfg = &cfg,
                                           .shared_across_tokens = (nt > 1),
                                           .page_table = d_pt_hyb.data(),
                                           .gpu_kv_pages = kGpuPages},
                                          nullptr)
              .is_ok(),
          "hyb indexer");
    EDGENG_CUDA_ABORT(cudaDeviceSynchronize());
    std::vector<float> sr(kPages * 4), sh(kPages * 4);
    EDGENG_CUDA_ABORT(cudaMemcpy(sr.data(), d_scores_ref.data(), sr.size() * 4,
                                 cudaMemcpyDeviceToHost));
    EDGENG_CUDA_ABORT(cudaMemcpy(sh.data(), d_scores_hyb.data(), sh.size() * 4,
                                 cudaMemcpyDeviceToHost));
    float max_sc_err = 0.0f;
    for (size_t i = 0; i < sr.size(); ++i)
      max_sc_err = std::max(max_sc_err, std::fabs(sr[i] - sh[i]));
    check(max_sc_err == 0.0f, "hybrid mirrored k_comp indexer score mismatch!");
  }

  // 2. Verify Hybrid GPU+Host-UVA Prefill INT8 TC FA2!
  PagedKvCache kv_ref{}, kv_hyb{};
  kv_ref.num_pages = kPages;
  kv_ref.k_cache = d_k_ref.data();
  kv_ref.v_cache = d_v_ref.data();
  kv_ref.k_scales = d_ks_ref.data();
  kv_ref.v_scales = d_vs_ref.data();

  kv_hyb.num_pages = kGpuPages;
  kv_hyb.k_cache = d_k_hyb.data();
  kv_hyb.v_cache = d_v_hyb.data();
  kv_hyb.k_scales = d_ks_hyb.data();
  kv_hyb.v_scales = d_vs_hyb.data();
  kv_hyb.host_kv_uva = host_uva.device_data(0);
  kv_hyb.host_page_stride = host_stride;

  check(qops.launch_kv_prefill_attn(d_q.data(), d_qs.data(), nullptr, kv_ref,
                                    d_pt_ref.data(), kKvLen, kT,
                                    d_out_ref.data(), nullptr, cfg, nullptr)
            .is_ok(),
        "ref prefill");
  check(qops.launch_kv_prefill_attn(d_q.data(), d_qs.data(), nullptr, kv_hyb,
                                    d_pt_hyb.data(), kKvLen, kT,
                                    d_out_hyb.data(), nullptr, cfg, nullptr)
            .is_ok(),
        "hyb prefill");
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

  // 2b. Verify Double-Buffered Async Strip-Staged Hybrid GPU+Host-UVA Prefill
  //     (5 strips x 32 pages across 2 streams) + Sparse Page Hit Recording!
  constexpr int32_t kStagePages = 32;
  edgeng::DeviceBuffer<int8_t> d_stk0, d_stv0, d_stk1, d_stv1;
  edgeng::DeviceBuffer<float> d_stks0, d_stvs0, d_stks1, d_stvs1, d_acco,
      d_accm, d_accl;
  edgeng::DeviceBuffer<__nv_bfloat16> d_out_staged;
  edgeng::DeviceBuffer<uint32_t> d_page_hits;
  check(
      d_stk0.allocate(0,
                      static_cast<size_t>(kStagePages) * H_kv * kKvPageSize * D)
              .is_ok() &&
          d_stv0
              .allocate(0, static_cast<size_t>(kStagePages) * H_kv *
                               kKvPageSize * D)
              .is_ok() &&
          d_stk1
              .allocate(0, static_cast<size_t>(kStagePages) * H_kv *
                               kKvPageSize * D)
              .is_ok() &&
          d_stv1
              .allocate(0, static_cast<size_t>(kStagePages) * H_kv *
                               kKvPageSize * D)
              .is_ok() &&
          d_stks0
              .allocate(0,
                        static_cast<size_t>(kStagePages) * H_kv * kKvPageSize)
              .is_ok() &&
          d_stvs0
              .allocate(0,
                        static_cast<size_t>(kStagePages) * H_kv * kKvPageSize)
              .is_ok() &&
          d_stks1
              .allocate(0,
                        static_cast<size_t>(kStagePages) * H_kv * kKvPageSize)
              .is_ok() &&
          d_stvs1
              .allocate(0,
                        static_cast<size_t>(kStagePages) * H_kv * kKvPageSize)
              .is_ok() &&
          d_acco.allocate(0, static_cast<size_t>(kT) * H_q * D).is_ok() &&
          d_accm.allocate(0, static_cast<size_t>(kT) * H_q).is_ok() &&
          d_accl.allocate(0, static_cast<size_t>(kT) * H_q).is_ok() &&
          d_out_staged.allocate(0, static_cast<size_t>(kT) * H_q * D).is_ok() &&
          d_page_hits.allocate_zeroed(0, kPages).is_ok(),
      "alloc staged prefill bufs");
  edgeng::CudaStream pstream;
  edgeng::CudaEvent g_ev[2], m_ev[2];
  check(pstream.create(0).is_ok() && g_ev[0].create(0).is_ok() &&
            g_ev[1].create(0).is_ok() && m_ev[0].create(0).is_ok() &&
            m_ev[1].create(0).is_ok(),
        "create double-buf stream/events");
  SparseAttnWs stg_ws{};
  stg_ws.prefill_stage_k[0] = d_stk0.data();
  stg_ws.prefill_stage_v[0] = d_stv0.data();
  stg_ws.prefill_stage_ks[0] = d_stks0.data();
  stg_ws.prefill_stage_vs[0] = d_stvs0.data();
  stg_ws.prefill_stage_k[1] = d_stk1.data();
  stg_ws.prefill_stage_v[1] = d_stv1.data();
  stg_ws.prefill_stage_ks[1] = d_stks1.data();
  stg_ws.prefill_stage_vs[1] = d_stvs1.data();
  stg_ws.prefill_acc_o = d_acco.data();
  stg_ws.prefill_acc_m = d_accm.data();
  stg_ws.prefill_acc_l = d_accl.data();
  stg_ws.prefill_stage_pages = kStagePages;
  stg_ws.prefill_max_tokens = kT;
  stg_ws.prefill_prefetch_stream = pstream.get();
  stg_ws.prefill_gather_done[0] = g_ev[0].get();
  stg_ws.prefill_gather_done[1] = g_ev[1].get();
  stg_ws.prefill_mma_done[0] = m_ev[0].get();
  stg_ws.prefill_mma_done[1] = m_ev[1].get();
  check(qops.launch_kv_prefill_attn(
                d_q.data(), d_qs.data(), nullptr, kv_hyb, d_pt_hyb.data(),
                kKvLen, kT, d_out_staged.data(), nullptr, cfg, nullptr, &stg_ws)
            .is_ok(),
        "staged hyb prefill");
  check(qops.launch_indexer_topk_blocks({.q_idx_quant = d_qidx.data(),
                                         .q_idx_scales = d_qidxs.data(),
                                         .k_comp_quant = d_kc_hyb.data(),
                                         .k_comp_scale = d_kcs_hyb.data(),
                                         .num_tokens = 1,
                                         .num_comp_blocks = kPages * 4,
                                         .top_k_blocks = 512,
                                         .local_keep_blocks = 32,
                                         .ws = &ws_hyb,
                                         .cfg = &cfg,
                                         .page_table = d_pt_hyb.data(),
                                         .gpu_kv_pages = kGpuPages,
                                         .page_hit_counts = d_page_hits.data(),
                                         .page_hit_capacity = kPages},
                                        nullptr)
            .is_ok(),
        "indexer page hits");
  EDGENG_CUDA_ABORT(cudaDeviceSynchronize());
  std::vector<uint32_t> h_hits(kPages, 0);
  EDGENG_CUDA_ABORT(cudaMemcpy(h_hits.data(), d_page_hits.data(),
                               kPages * sizeof(uint32_t),
                               cudaMemcpyDeviceToHost));
  uint32_t sum_hits = 0;
  for (uint32_t c : h_hits)
    sum_hits += c;
  check(sum_hits == 512u, "sparse page hit count sum != 512");

  std::vector<__nv_bfloat16> oref(kT * H_q * D), ohyb(kT * H_q * D),
      ostg(kT * H_q * D);
  EDGENG_CUDA_ABORT(cudaMemcpy(oref.data(), d_out_ref.data(), oref.size() * 2,
                               cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(ohyb.data(), d_out_hyb.data(), ohyb.size() * 2,
                               cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(ostg.data(), d_out_staged.data(),
                               ostg.size() * 2, cudaMemcpyDeviceToHost));
  float max_pre_err = 0.0f;
  float max_stg_err = 0.0f;
  for (size_t i = 0; i < oref.size(); ++i) {
    max_pre_err = std::max(max_pre_err, std::fabs(__bfloat162float(oref[i]) -
                                                  __bfloat162float(ohyb[i])));
    max_stg_err = std::max(max_stg_err, std::fabs(__bfloat162float(oref[i]) -
                                                  __bfloat162float(ostg[i])));
  }
  std::printf("[PASS] Hybrid UVA Prefill+Idx (2.5K,50%%) | idx_err=0.000000 "
              "prefill_err=%.6f staged_err=%.6f\n",
              max_pre_err, max_stg_err);
  check(max_pre_err == 0.0f, "Hybrid UVA Prefill mismatch vs 100%-GPU!");
  check(max_stg_err == 0.0f,
        "Strip-Staged Hybrid UVA Prefill mismatch vs 100%-GPU!");
}

template <typename KernelsT, typename Qwen4T>
edgeng::Status run_all(const KernelsT &kops, const Qwen4T &qops) {
  test_indexer_topk(qops, "Indexer Top-512 (2049 T=1)", 513, false, 1);
  test_indexer_topk(qops, "Indexer Top-512 (2049 T=4)", 513, false, 4);
  test_indexer_topk(qops, "Indexer Paged   (4096 T=1)", 4096, false, 1, true);
  test_indexer_topk(qops, "Indexer PagedTC (4096 T=4)", 4096, true, 4, true);
  test_indexer_topk(qops, "Indexer Top-512 (16K ctx)", 4096, false);
  test_indexer_topk(qops, "Indexer Top-512 (128K MultiSM)", 32768, false);
  test_indexer_topk(qops, "Indexer Top-512 (128K Shared)", 32768, true);
  test_qknorm_mrope_and_attn(kops, qops, "Dense Decode  (KV=517, T=1)", 517, 1,
                             false, false);
  test_qknorm_mrope_and_attn(kops, qops, "Dense Verify  (KV=517, T=6)", 517, 6,
                             false, false);
  test_qknorm_mrope_and_attn(kops, qops, "Sparse Verify (KV=517, T=6)", 517, 6,
                             false, true, false);
  test_qknorm_mrope_and_attn(kops, qops, "Sparse Shared (KV=517, T=6)", 517, 6,
                             false, true, true);
  test_uva_fused_sparse_attn(qops, "UVA Fused     (32K, T=1)", 32768, 1, false);
  test_uva_fused_sparse_attn(qops, "UVA FusedShrd (32K, T=4)", 32768, 4, true);
  test_batched_sparse_attn(qops);
  test_qknorm_mrope_and_attn(kops, qops, "Prefill INT8TC (KV=100,T=100)", 100,
                             100, true, false);
  test_qknorm_mrope_and_attn(kops, qops, "Prefix Prefill (KV=200,T=75)", 200,
                             75, true, false);
  test_hybrid_uva_indexer_and_prefill(qops);
  std::printf("test_sparse_attn ALL PASSED\n");
  return edgeng::Status::ok();
}

} // namespace

int main() {
  auto st = dispatch_current_device_qwen4_arch(
      [](const auto &kops, const auto &qops) { return run_all(kops, qops); });
  check(st.is_ok(), st.message.c_str());
  return 0;
}
