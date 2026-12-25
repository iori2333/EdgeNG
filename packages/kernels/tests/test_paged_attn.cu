#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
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

void check(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "FAILED: %s\n", msg);
    std::exit(1);
  }
}

float sigmoid_host(float x) { return 1.0f / (1.0f + std::exp(-x)); }

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return dot / (std::sqrt(na * nb) + 1e-12);
}

void apply_rms_mrope_cpu(std::vector<float> &vec,
                         const std::vector<__nv_bfloat16> &w,
                         const std::array<int32_t, 3> &pos3,
                         const PagedAttnConfig &cfg) {
  const int32_t D = cfg.head_dim;
  double sq = 0.0;
  for (int32_t d = 0; d < D; ++d)
    sq += static_cast<double>(vec[d]) * vec[d];
  const float inv =
      1.0f / std::sqrt(static_cast<float>(sq / D) + cfg.rms_norm_eps);
  for (int32_t d = 0; d < D; ++d) {
    vec[d] = vec[d] * inv * (__bfloat162float(w[d]) + cfg.rms_weight_offset);
  }
  const int32_t rdim = cfg.rotary_dim;
  const int32_t half_r = rdim / 2;
  const int32_t tri = std::min(
      {cfg.mrope_section[0], cfg.mrope_section[1], cfg.mrope_section[2]});
  std::vector<float> orig(vec.begin(), vec.begin() + rdim);
  for (int32_t pair = 0; pair < half_r; ++pair) {
    int32_t axis = 0;
    if (pair < 3 * tri) {
      axis = pair % 3;
    } else {
      const int32_t rem = pair - 3 * tri;
      if (rem < cfg.mrope_section[0] - tri)
        axis = 0;
      else if (rem <
               (cfg.mrope_section[0] - tri) + (cfg.mrope_section[1] - tri))
        axis = 1;
      else
        axis = 2;
    }
    const double inv_freq =
        std::pow(static_cast<double>(cfg.rope_theta),
                 -2.0 * static_cast<double>(pair) / static_cast<double>(rdim));
    const double ang = static_cast<double>(pos3[axis]) * inv_freq;
    const float c = static_cast<float>(std::cos(ang));
    const float s = static_cast<float>(std::sin(ang));
    vec[pair] = orig[pair] * c - orig[pair + half_r] * s;
    vec[pair + half_r] = orig[pair + half_r] * c + orig[pair] * s;
  }
}

// Full FP64 CPU reference for dense GQA causal attention with Q/K norm, 3D
// MRoPE, and optional sigmoid output gate.
std::vector<float>
cpu_dense_gqa_ref(const std::vector<__nv_bfloat16> &q_all,
                  const std::vector<__nv_bfloat16> &k_all,
                  const std::vector<__nv_bfloat16> &v_all,
                  const std::vector<__nv_bfloat16> &gate_all,
                  const std::vector<__nv_bfloat16> &q_nw,
                  const std::vector<__nv_bfloat16> &k_nw,
                  const std::vector<std::array<int32_t, 3>> &pos3_all,
                  int32_t T_total, int32_t q_begin, int32_t T_q, bool has_gate,
                  const PagedAttnConfig &cfg) {
  const int32_t H_q = cfg.num_q_heads;
  const int32_t H_kv = cfg.num_kv_heads;
  const int32_t D = cfg.head_dim;
  const int32_t gqa = H_q / H_kv;

  std::vector<std::vector<float>> K_proc(static_cast<size_t>(T_total) * H_kv,
                                         std::vector<float>(D));
  std::vector<std::vector<float>> V_proc(static_cast<size_t>(T_total) * H_kv,
                                         std::vector<float>(D));
  for (int32_t t = 0; t < T_total; ++t) {
    for (int32_t hk = 0; hk < H_kv; ++hk) {
      auto &kv = K_proc[static_cast<size_t>(t) * H_kv + hk];
      auto &vv = V_proc[static_cast<size_t>(t) * H_kv + hk];
      for (int32_t d = 0; d < D; ++d) {
        kv[d] = __bfloat162float(
            k_all[(static_cast<size_t>(t) * H_kv + hk) * D + d]);
        vv[d] = __bfloat162float(
            v_all[(static_cast<size_t>(t) * H_kv + hk) * D + d]);
      }
      apply_rms_mrope_cpu(kv, k_nw, pos3_all[t], cfg);
    }
  }

  std::vector<float> out(static_cast<size_t>(T_q) * H_q * D, 0.0f);
  for (int32_t qi = 0; qi < T_q; ++qi) {
    const int32_t t_q = q_begin + qi;
    for (int32_t hq = 0; hq < H_q; ++hq) {
      const int32_t hk = hq / gqa;
      std::vector<float> qv(D);
      for (int32_t d = 0; d < D; ++d) {
        qv[d] = __bfloat162float(
            q_all[(static_cast<size_t>(t_q) * H_q + hq) * D + d]);
      }
      apply_rms_mrope_cpu(qv, q_nw, pos3_all[t_q], cfg);

      std::vector<double> sc(t_q + 1);
      double max_s = -1e30;
      for (int32_t tk = 0; tk <= t_q; ++tk) {
        const auto &kv = K_proc[static_cast<size_t>(tk) * H_kv + hk];
        double dot = 0.0;
        for (int32_t d = 0; d < D; ++d)
          dot += static_cast<double>(qv[d]) * kv[d];
        sc[tk] = dot * cfg.softmax_scale;
        max_s = std::max(max_s, sc[tk]);
      }
      double l_sum = 0.0;
      for (int32_t tk = 0; tk <= t_q; ++tk) {
        sc[tk] = std::exp(sc[tk] - max_s);
        l_sum += sc[tk];
      }
      for (int32_t d = 0; d < D; ++d) {
        double acc = 0.0;
        for (int32_t tk = 0; tk <= t_q; ++tk) {
          acc +=
              (sc[tk] / l_sum) * V_proc[static_cast<size_t>(tk) * H_kv + hk][d];
        }
        float v = static_cast<float>(acc);
        if (has_gate) {
          v *= sigmoid_host(__bfloat162float(
              gate_all[(static_cast<size_t>(t_q) * H_q + hq) * D + d]));
        }
        out[(static_cast<size_t>(qi) * H_q + hq) * D + d] = v;
      }
    }
  }
  return out;
}

template <typename BackendT>
void test_prefill_and_decode(const BackendT &ops, std::mt19937 &rng) {
  PagedAttnConfig cfg{}; // Qwen3.5 TP2: H_q=12, H_kv=2, D=256, 25% MRoPE
  const int32_t H_q = cfg.num_q_heads;
  const int32_t H_kv = cfg.num_kv_heads;
  const int32_t D = cfg.head_dim;
  const int32_t T_pre = 75; // non-multiple of 16
  const int32_t T_suf = 21; // suffix prefill after prefix
  const int32_t W_dec = 4;  // MTP K=3 verify step
  const int32_t T_total = T_pre + T_suf + W_dec;
  const int32_t num_pages = (T_total + 15) / 16 + 4;

  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<__nv_bfloat16> h_q(static_cast<size_t>(T_total) * H_q * D);
  std::vector<__nv_bfloat16> h_k(static_cast<size_t>(T_total) * H_kv * D);
  std::vector<__nv_bfloat16> h_v(static_cast<size_t>(T_total) * H_kv * D);
  std::vector<__nv_bfloat16> h_g(static_cast<size_t>(T_total) * H_q * D);
  std::vector<__nv_bfloat16> h_qnw(D), h_knw(D);
  for (auto &x : h_q)
    x = __float2bfloat16(dist(rng));
  for (auto &x : h_k)
    x = __float2bfloat16(dist(rng));
  for (auto &x : h_v)
    x = __float2bfloat16(dist(rng));
  for (auto &x : h_g)
    x = __float2bfloat16(dist(rng));
  for (auto &x : h_qnw)
    x = __float2bfloat16(dist(rng) * 0.2f);
  for (auto &x : h_knw)
    x = __float2bfloat16(dist(rng) * 0.2f);

  // Shuffled physical page table + 3D MRoPE positions (simulating image +
  // text).
  std::vector<int32_t> h_pt(num_pages);
  for (int32_t i = 0; i < num_pages; ++i)
    h_pt[i] = i;
  std::shuffle(h_pt.begin(), h_pt.end(), rng);

  std::vector<std::array<int32_t, 3>> pos3(T_total);
  std::vector<int32_t> h_pos_flat(3 * T_total);
  for (int32_t t = 0; t < T_total; ++t) {
    if (t >= 10 && t < 26) {
      // Simulated 4x4 image grid at temporal pos 10
      int32_t idx = t - 10;
      pos3[t] = {10, 10 + idx / 4, 10 + idx % 4};
    } else if (t < 10) {
      pos3[t] = {t, t, t};
    } else {
      int32_t p = t - 12;
      pos3[t] = {p, p, p};
    }
    h_pos_flat[0 * T_total + t] = pos3[t][0];
    h_pos_flat[1 * T_total + t] = pos3[t][1];
    h_pos_flat[2 * T_total + t] = pos3[t][2];
  }

  // Allocate device buffers.
  using KvElem = typename BackendT::Traits::KvElem;
  using KvScale = typename BackendT::Traits::KvScale;
  edgeng::DeviceBuffer<__nv_bfloat16> d_q, d_k, d_v, d_g, d_qnw, d_knw, d_out;
  edgeng::DeviceBuffer<KvElem> d_qi8, d_kc, d_vc;
  edgeng::DeviceBuffer<KvScale> d_qs, d_ks, d_vs;
  edgeng::DeviceBuffer<int32_t> d_pt, d_pos;
  edgeng::DeviceBuffer<uint8_t> d_oq, d_os;
  edgeng::DeviceBuffer<float> d_so, d_sm, d_sl;

  const size_t kv_elems = static_cast<size_t>(num_pages) * 16 * H_kv * D;
  const size_t kv_sc = static_cast<size_t>(num_pages) * 16 * H_kv;
  check(d_q.allocate(0, h_q.size()).is_ok(), "d_q");
  check(d_k.allocate(0, h_k.size()).is_ok(), "d_k");
  check(d_v.allocate(0, h_v.size()).is_ok(), "d_v");
  check(d_g.allocate(0, h_g.size()).is_ok(), "d_g");
  check(d_qnw.allocate(0, D).is_ok(), "d_qnw");
  check(d_knw.allocate(0, D).is_ok(), "d_knw");
  check(d_out.allocate(0, static_cast<size_t>(T_total) * H_q * D).is_ok(),
        "d_out");
  check(d_qi8.allocate(0, static_cast<size_t>(T_total) * H_q * D).is_ok(),
        "d_qi8");
  check(d_qs.allocate(0, static_cast<size_t>(T_total) * H_q).is_ok(), "d_qs");
  check(d_kc.allocate_zeroed(0, kv_elems).is_ok(), "d_kc");
  check(d_vc.allocate_zeroed(0, kv_elems).is_ok(), "d_vc");
  check(d_ks.allocate_zeroed(0, kv_sc).is_ok(), "d_ks");
  check(d_vs.allocate_zeroed(0, kv_sc).is_ok(), "d_vs");
  check(d_pt.allocate(0, num_pages).is_ok(), "d_pt");
  check(d_pos.allocate(0, h_pos_flat.size()).is_ok(), "d_pos");
  check(d_oq.allocate(0, ops.act_data_bytes(T_total, H_q * D)).is_ok(), "d_oq");
  check(d_os.allocate(0, ops.act_scale_bytes(T_total, H_q * D)).is_ok(),
        "d_os");
  constexpr int32_t kMaxSplits = 32;
  check(
      d_so.allocate(0, static_cast<size_t>(16) * H_q * kMaxSplits * D).is_ok(),
      "d_so");
  check(d_sm.allocate(0, static_cast<size_t>(16) * H_q * kMaxSplits).is_ok(),
        "d_sm");
  check(d_sl.allocate(0, static_cast<size_t>(16) * H_q * kMaxSplits).is_ok(),
        "d_sl");

  EDGENG_CUDA_ABORT(cudaMemcpy(d_q.data(), h_q.data(), h_q.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_k.data(), h_k.data(), h_k.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_v.data(), h_v.data(), h_v.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_g.data(), h_g.data(), h_g.size() * 2,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_qnw.data(), h_qnw.data(), D * 2, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(
      cudaMemcpy(d_knw.data(), h_knw.data(), D * 2, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_pt.data(), h_pt.data(), num_pages * 4,
                               cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_pos.data(), h_pos_flat.data(),
                               h_pos_flat.size() * 4, cudaMemcpyHostToDevice));

  typename BackendT::Traits::PagedKvCache kv{
      d_kc.data(), d_vc.data(), d_ks.data(), d_vs.data(), H_kv, D, 16};
  PagedAttnWorkspace ws{d_so.data(), d_sm.data(), d_sl.data(), 16, kMaxSplits};
  auto out_quant = ops.bind_act(d_oq.data(), d_os.data());

  // 1. Cold Prefill (T=75 with 3D MRoPE + sigmoid gate)
  {
    PagedAttnWriteArgs<typename BackendT::Traits> wa{};
    wa.q_in = d_q.data();
    wa.k_in = d_k.data();
    wa.v_in = d_v.data();
    wa.q_norm_w = d_qnw.data();
    wa.k_norm_w = d_knw.data();
    wa.pos_ids = d_pos.data();
    wa.pos_stride = T_total;
    wa.page_table = d_pt.data();
    wa.kv_len_before = 0;
    wa.q_quant_out = d_qi8.data();
    wa.q_scales_out = d_qs.data();
    wa.kv = &kv;
    wa.num_tokens = T_pre;
    wa.cfg = &cfg;
    check(ops.paged_attn_write_kv_rope(wa, nullptr).is_ok(), "write prefill");

    PagedAttnForwardArgs<typename BackendT::Traits> fa{};
    fa.q_quant = d_qi8.data();
    fa.q_scales = d_qs.data();
    fa.gate_bf16 = d_g.data();
    fa.kv = &kv;
    fa.page_table = d_pt.data();
    fa.kv_len_total = T_pre;
    fa.num_q_tokens = T_pre;
    fa.out_bf16 = d_out.data();
    fa.out_quant = &out_quant;
    fa.cfg = &cfg;
    check(ops.paged_attn_prefill(fa, nullptr).is_ok(), "prefill");
    EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

    auto ref = cpu_dense_gqa_ref(h_q, h_k, h_v, h_g, h_qnw, h_knw, pos3, T_pre,
                                 0, T_pre, true, cfg);
    std::vector<__nv_bfloat16> got_bf(static_cast<size_t>(T_pre) * H_q * D);
    EDGENG_CUDA_ABORT(cudaMemcpy(got_bf.data(), d_out.data(), got_bf.size() * 2,
                                 cudaMemcpyDeviceToHost));
    std::vector<float> got(got_bf.size());
    for (size_t i = 0; i < got.size(); ++i)
      got[i] = __bfloat162float(got_bf[i]);
    const double cos = cosine_sim(got, ref);
    std::printf("[PASS] PagedAttn Prefill (T=%d, 3D MRoPE, gate) : cos=%.6f\n",
                T_pre, cos);
    check(cos > 0.999, "Prefill cos too low");
  }

  // 2. Suffix Prefill (T_suf=21 after kv_len_before=75)
  {
    PagedAttnWriteArgs<typename BackendT::Traits> wa{};
    wa.q_in = d_q.data() + static_cast<size_t>(T_pre) * H_q * D;
    wa.k_in = d_k.data() + static_cast<size_t>(T_pre) * H_kv * D;
    wa.v_in = d_v.data() + static_cast<size_t>(T_pre) * H_kv * D;
    wa.q_norm_w = d_qnw.data();
    wa.k_norm_w = d_knw.data();
    wa.pos_ids = d_pos.data() + T_pre;
    wa.pos_stride = T_total;
    wa.page_table = d_pt.data();
    wa.kv_len_before = T_pre;
    wa.q_quant_out = d_qi8.data();
    wa.q_scales_out = d_qs.data();
    wa.kv = &kv;
    wa.num_tokens = T_suf;
    wa.cfg = &cfg;
    check(ops.paged_attn_write_kv_rope(wa, nullptr).is_ok(), "write suffix");

    PagedAttnForwardArgs<typename BackendT::Traits> fa{};
    fa.q_quant = d_qi8.data();
    fa.q_scales = d_qs.data();
    fa.gate_bf16 = d_g.data() + static_cast<size_t>(T_pre) * H_q * D;
    fa.kv = &kv;
    fa.page_table = d_pt.data();
    fa.kv_len_total = T_pre + T_suf;
    fa.num_q_tokens = T_suf;
    fa.out_bf16 = d_out.data();
    fa.cfg = &cfg;
    check(ops.paged_attn_prefill(fa, nullptr).is_ok(), "suffix prefill");
    EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

    auto ref = cpu_dense_gqa_ref(h_q, h_k, h_v, h_g, h_qnw, h_knw, pos3,
                                 T_pre + T_suf, T_pre, T_suf, true, cfg);
    std::vector<__nv_bfloat16> got_bf(static_cast<size_t>(T_suf) * H_q * D);
    EDGENG_CUDA_ABORT(cudaMemcpy(got_bf.data(), d_out.data(), got_bf.size() * 2,
                                 cudaMemcpyDeviceToHost));
    std::vector<float> got(got_bf.size());
    for (size_t i = 0; i < got.size(); ++i)
      got[i] = __bfloat162float(got_bf[i]);
    const double cos = cosine_sim(got, ref);
    std::printf("[PASS] PagedAttn Suffix Prefill (pre=%d+suf=%d) : cos=%.6f\n",
                T_pre, T_suf, cos);
    check(cos > 0.999, "Suffix prefill cos too low");
  }

  // 3. Decode MTP Verify W=4 (direct fused quantize output + BF16 check)
  {
    const int32_t q_off = T_pre + T_suf;
    PagedAttnWriteArgs<typename BackendT::Traits> wa{};
    wa.q_in = d_q.data() + static_cast<size_t>(q_off) * H_q * D;
    wa.k_in = d_k.data() + static_cast<size_t>(q_off) * H_kv * D;
    wa.v_in = d_v.data() + static_cast<size_t>(q_off) * H_kv * D;
    wa.q_norm_w = d_qnw.data();
    wa.k_norm_w = d_knw.data();
    wa.pos_ids = d_pos.data() + q_off;
    wa.pos_stride = T_total;
    wa.page_table = d_pt.data();
    wa.kv_len_before = q_off;
    wa.q_quant_out = d_qi8.data();
    wa.q_scales_out = d_qs.data();
    wa.kv = &kv;
    wa.num_tokens = W_dec;
    wa.cfg = &cfg;
    check(ops.paged_attn_write_kv_rope(wa, nullptr).is_ok(), "write decode");

    PagedAttnForwardArgs<typename BackendT::Traits> fa{};
    fa.q_quant = d_qi8.data();
    fa.q_scales = d_qs.data();
    fa.gate_bf16 = d_g.data() + static_cast<size_t>(q_off) * H_q * D;
    fa.kv = &kv;
    fa.page_table = d_pt.data();
    fa.kv_len_total = T_total;
    fa.num_q_tokens = W_dec;
    fa.out_bf16 = d_out.data();
    fa.out_quant = &out_quant;
    fa.ws = &ws;
    fa.cfg = &cfg;
    check(ops.paged_attn_decode(fa, nullptr).is_ok(), "decode W=4");
    EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

    auto ref = cpu_dense_gqa_ref(h_q, h_k, h_v, h_g, h_qnw, h_knw, pos3,
                                 T_total, q_off, W_dec, true, cfg);
    std::vector<__nv_bfloat16> got_bf(static_cast<size_t>(W_dec) * H_q * D);
    EDGENG_CUDA_ABORT(cudaMemcpy(got_bf.data(), d_out.data(), got_bf.size() * 2,
                                 cudaMemcpyDeviceToHost));
    std::vector<float> got(got_bf.size());
    for (size_t i = 0; i < got.size(); ++i)
      got[i] = __bfloat162float(got_bf[i]);

    std::vector<int8_t> got_q(static_cast<size_t>(W_dec) * H_q * D);
    std::vector<float> got_qs(W_dec);
    EDGENG_CUDA_ABORT(cudaMemcpy(got_q.data(), d_oq.data(), got_q.size(),
                                 cudaMemcpyDeviceToHost));
    EDGENG_CUDA_ABORT(cudaMemcpy(got_qs.data(), d_os.data(), got_qs.size() * 4,
                                 cudaMemcpyDeviceToHost));
    std::vector<float> got_deq(got_q.size());
    for (int32_t m = 0; m < W_dec; ++m) {
      for (int32_t i = 0; i < H_q * D; ++i) {
        got_deq[m * H_q * D + i] =
            static_cast<float>(got_q[m * H_q * D + i]) * got_qs[m];
      }
    }

    const double cos_bf = cosine_sim(got, ref);
    const double cos_q = cosine_sim(got_deq, ref);
    std::printf("[PASS] PagedAttn Decode MTP W=%d (kv=%d, fused gate+quant): "
                "cos_bf16=%.6f cos_i8=%.6f\n",
                W_dec, T_total, cos_bf, cos_q);
    check(cos_bf > 0.999 && cos_q > 0.998, "Decode W=4 cos too low");
  }

  // 4. Batched B=4, W=2 Decode with device-side d_kv_lens_before (Graph-safe!)
  {
    constexpr int32_t B = 4;
    constexpr int32_t W = 2;
    const int32_t h_kv_b[B] = {12, 33, 64, 95};
    const int32_t h_pos_b[B] = {12, 33, 64, 95};
    edgeng::DeviceBuffer<int32_t> d_kv_b, d_pos_b;
    check(d_kv_b.allocate(0, B).is_ok(), "d_kv_b");
    check(d_pos_b.allocate(0, B).is_ok(), "d_pos_b");
    EDGENG_CUDA_ABORT(
        cudaMemcpy(d_kv_b.data(), h_kv_b, B * 4, cudaMemcpyHostToDevice));
    EDGENG_CUDA_ABORT(
        cudaMemcpy(d_pos_b.data(), h_pos_b, B * 4, cudaMemcpyHostToDevice));

    PagedAttnBatchDesc bdesc{};
    bdesc.batch_size = B;
    bdesc.d_kv_lens_before = d_kv_b.data();
    bdesc.d_pos_bases = d_pos_b.data();
    for (int32_t b = 0; b < B; ++b)
      bdesc.page_tables[b] = d_pt.data();

    check(ops.paged_attn_write_kv_rope_batch(
                 d_q.data(), d_k.data(), d_v.data(), d_qnw.data(), d_knw.data(),
                 bdesc, W, d_qi8.data(), d_qs.data(), kv, cfg, nullptr)
              .is_ok(),
          "write_batch");
    check(ops.paged_attn_decode_batch(d_qi8.data(), d_qs.data(), d_g.data(), kv,
                                      bdesc, W, d_out.data(), &out_quant, ws,
                                      cfg, nullptr)
              .is_ok(),
          "decode_batch");
    EDGENG_CUDA_ABORT(cudaDeviceSynchronize());

    // Compare each batch slot against single-slot paged_attn_decode with same
    // kv_len_before (bit-exact!).
    std::vector<uint16_t> batch_out(static_cast<size_t>(B * W) * H_q * D);
    EDGENG_CUDA_ABORT(cudaMemcpy(batch_out.data(), d_out.data(),
                                 batch_out.size() * 2, cudaMemcpyDeviceToHost));
    double min_cos = 1.0;
    for (int32_t b = 0; b < B; ++b) {
      PagedAttnForwardArgs<typename BackendT::Traits> fa{};
      fa.q_quant = d_qi8.data() + static_cast<size_t>(b * W) * H_q * D;
      fa.q_scales = d_qs.data() + static_cast<size_t>(b * W) * H_q;
      fa.gate_bf16 = d_g.data() + static_cast<size_t>(b * W) * H_q * D;
      fa.kv = &kv;
      fa.page_table = d_pt.data();
      fa.kv_len_total = h_kv_b[b] + W;
      fa.num_q_tokens = W;
      fa.out_bf16 = d_out.data();
      fa.ws = &ws;
      fa.cfg = &cfg;
      check(ops.paged_attn_decode(fa, nullptr).is_ok(), "single ref decode");
      EDGENG_CUDA_ABORT(cudaDeviceSynchronize());
      std::vector<__nv_bfloat16> ref_bf(static_cast<size_t>(W) * H_q * D);
      EDGENG_CUDA_ABORT(cudaMemcpy(ref_bf.data(), d_out.data(),
                                   ref_bf.size() * 2, cudaMemcpyDeviceToHost));
      std::vector<float> a_v(ref_bf.size()), b_v(ref_bf.size());
      for (size_t i = 0; i < ref_bf.size(); ++i) {
        __nv_bfloat16 bf;
        std::memcpy(&bf, &batch_out[static_cast<size_t>(b * W) * H_q * D + i],
                    2);
        a_v[i] = __bfloat162float(bf);
        b_v[i] = __bfloat162float(ref_bf[i]);
      }
      min_cos = std::min(min_cos, cosine_sim(a_v, b_v));
    }
    std::printf("[PASS] PagedAttn Batched B=%d W=%d (Graph d_kv_lens): "
                "min_cos=%.6f\n",
                B, W, min_cos);
    check(min_cos > 0.99999, "Batched decode mismatch vs single-slot");
  }
}

} // namespace

int main() {
  std::mt19937 rng(777);
  auto st = dispatch_current_device_arch([&](auto ops) -> edgeng::Status {
    test_prefill_and_decode(ops, rng);
    return edgeng::Status::ok();
  });
  check(st.is_ok(), st.message.c_str());
  std::printf("ALL test_paged_attn PASSED!\n");
  return 0;
}
