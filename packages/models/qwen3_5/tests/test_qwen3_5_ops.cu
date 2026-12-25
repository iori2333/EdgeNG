#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/common/host_utils.h"
#include "edgeng/models/qwen3_5/config.h"
#include "edgeng/models/qwen3_5/parallel_plan.h"
#include "edgeng/models/qwen3_5/prefix_cache.h"
#include "edgeng/models/qwen3_5/qwen3_5_ops.h"
#include "edgeng/models/qwen3_5/vision_encoder.h"
#include "edgeng/spi/serving_engine.h"

namespace {

using namespace edgeng;
using namespace edgeng::models::qwen3_5;

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

bool test_config_and_planner() {
  // 1. Default synthetic config + planner test (always runs even offline).
  Qwen35Config cfg;
  cfg.layer_types.resize(static_cast<size_t>(cfg.num_hidden_layers),
                         LayerType::LinearAttention);
  for (int32_t i = 0; i < cfg.num_hidden_layers; ++i) {
    if ((i + 1) % cfg.full_attention_interval == 0) {
      cfg.layer_types[static_cast<size_t>(i)] = LayerType::FullAttention;
    }
  }
  if (cfg.num_gdn_layers() != 48 || cfg.num_full_attn_layers() != 16 ||
      cfg.rotary_dim() != 64) {
    std::fprintf(stderr, "FAIL: synthetic Qwen35Config invariants mismatch\n");
    return false;
  }

  std::vector<GpuDeviceInfo> gpus2;
  for (int i = 0; i < 2; ++i) {
    GpuDeviceInfo di{};
    di.device_id = i;
    di.total_vram_bytes = 20ULL * 1024 * 1024 * 1024;
    di.free_vram_bytes = 19ULL * 1024 * 1024 * 1024;
    di.sm_major = 8;
    di.sm_minor = 6;
    gpus2.push_back(di);
  }
  const DeviceMesh mesh2 = DeviceMesh::from_specs(gpus2);
  Qwen35ResolvedParallelPlan plan2;
  auto st =
      Qwen35ParallelPlanner::resolve(cfg, mesh2, ParallelPlan{}, true, plan2);
  if (!st.is_ok() || plan2.ranks.size() != 2) {
    std::fprintf(stderr, "FAIL: TP2 planner failed: %s\n", st.message.c_str());
    return false;
  }
  if (plan2.ranks[0].gdn_k_head_count != 8 ||
      plan2.ranks[0].gdn_v_head_count != 24 ||
      plan2.ranks[0].attn_q_head_count != 12 ||
      plan2.ranks[0].attn_kv_head_count != 2 ||
      plan2.ranks[0].mlp_inter_count != 8704 ||
      plan2.ranks[0].vocab_count + plan2.ranks[1].vocab_count != 248320) {
    std::fprintf(stderr, "FAIL: TP2 shard geometry wrong\n");
    return false;
  }
  const size_t est_w = Qwen35ParallelPlanner::estimate_rank_weight_bytes(
      cfg, plan2.ranks[0], true);
  std::printf("[PASS] Planner TP2: %s | est_weight=%.2f GiB/GPU\n",
              plan2.summary.c_str(),
              static_cast<double>(est_w) / (1024.0 * 1024.0 * 1024.0));

  // 2. Real cached checkpoint config test (dynamic HF resolution, no hardcode).
  const std::string model_dir = resolve_cached_hf_snapshot(
      "RadixArk/Qwen3.8-27B-NVFP4", "EDGENG_QWEN3_5_MODEL_DIR");
  if (!model_dir.empty()) {
    Qwen35Config rcfg;
    auto rst = load_qwen3_5_config(model_dir, rcfg);
    if (!rst.is_ok()) {
      std::fprintf(stderr, "FAIL: load_qwen3_5_config(%s): %s\n",
                   model_dir.c_str(), rst.message.c_str());
      return false;
    }
    if (rcfg.hidden_size != 5120 || rcfg.num_hidden_layers != 64 ||
        rcfg.num_gdn_layers() != 48 || rcfg.num_full_attn_layers() != 16 ||
        rcfg.intermediate_size != 17408 || rcfg.vocab_size != 248320 ||
        rcfg.num_attention_heads != 24 || rcfg.num_key_value_heads != 4 ||
        rcfg.linear_num_key_heads != 16 || rcfg.linear_num_value_heads != 48 ||
        rcfg.output_gate_sigmoid != false || !rcfg.attn_output_gate) {
      std::fprintf(stderr, "FAIL: parsed Qwen3.8-27B-NVFP4 config mismatch\n");
      return false;
    }
    QwenVisionConfig vcfg;
    if (!load_qwen_vision_config(model_dir, vcfg).is_ok() || vcfg.depth != 27 ||
        vcfg.hidden_size != 1152 || vcfg.out_hidden_size != 5120) {
      std::fprintf(stderr, "FAIL: parsed Qwen3.8-27B vision_config mismatch\n");
      return false;
    }
    std::printf("[PASS] Real checkpoint config + vision_config (out=5120) "
                "loaded from %s\n",
                model_dir.c_str());
  } else {
    std::printf("[SKIP] Real checkpoint not cached locally\n");
  }
  return true;
}

bool test_helper_kernels() {
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  const int32_t T = 5;
  const int32_t H = 5120;
  const int32_t inter = 8704;
  const int32_t V = 64;

  // 1. UVA embedding lookup
  UvaBuffer<__nv_bfloat16> emb_uva;
  if (!emb_uva.allocate(static_cast<size_t>(V) * H).is_ok())
    return false;
  for (size_t i = 0; i < emb_uva.size(); ++i) {
    emb_uva[i] = __float2bfloat16(nd(rng));
  }
  std::vector<int32_t> h_ids = {3, 0, 63, 17, 42};
  DeviceBuffer<int32_t> d_ids;
  DeviceBuffer<__nv_bfloat16> d_emb_out;
  if (!d_ids.allocate(0, T).is_ok() ||
      !d_emb_out.allocate(0, static_cast<size_t>(T) * H).is_ok())
    return false;
  cudaMemcpy(d_ids.data(), h_ids.data(), T * sizeof(int32_t),
             cudaMemcpyHostToDevice);
  if (!launch_embed_lookup_uva(emb_uva.device_data(), d_ids.data(),
                               d_emb_out.data(), T, H, V, nullptr)
           .is_ok())
    return false;
  std::vector<__nv_bfloat16> h_emb_out(static_cast<size_t>(T) * H);
  cudaMemcpy(h_emb_out.data(), d_emb_out.data(),
             h_emb_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
  for (int32_t t = 0; t < T; ++t) {
    for (int32_t c = 0; c < H; ++c) {
      const float got =
          __bfloat162float(h_emb_out[static_cast<size_t>(t) * H + c]);
      const float ref =
          __bfloat162float(emb_uva[static_cast<size_t>(h_ids[t]) * H + c]);
      if (got != ref) {
        std::fprintf(stderr, "FAIL: UVA embed lookup mismatch\n");
        return false;
      }
    }
  }
  std::printf("[PASS] launch_embed_lookup_uva (exact bit match)\n");

  // 2. SwiGLU BF16
  std::vector<__nv_bfloat16> h_gu(static_cast<size_t>(T) * 2 * inter);
  std::vector<float> ref_sw(static_cast<size_t>(T) * inter);
  for (int32_t t = 0; t < T; ++t) {
    for (int32_t c = 0; c < inter; ++c) {
      const float g = nd(rng);
      const float u = nd(rng);
      h_gu[static_cast<size_t>(t) * 2 * inter + c] = __float2bfloat16(g);
      h_gu[static_cast<size_t>(t) * 2 * inter + inter + c] =
          __float2bfloat16(u);
      const float gf =
          __bfloat162float(h_gu[static_cast<size_t>(t) * 2 * inter + c]);
      const float uf = __bfloat162float(
          h_gu[static_cast<size_t>(t) * 2 * inter + inter + c]);
      ref_sw[static_cast<size_t>(t) * inter + c] =
          (gf / (1.0f + std::exp(-gf))) * uf;
    }
  }
  DeviceBuffer<__nv_bfloat16> d_gu, d_sw;
  if (!d_gu.allocate(0, h_gu.size()).is_ok() ||
      !d_sw.allocate(0, ref_sw.size()).is_ok())
    return false;
  cudaMemcpy(d_gu.data(), h_gu.data(), h_gu.size() * sizeof(__nv_bfloat16),
             cudaMemcpyHostToDevice);
  if (!launch_swiglu_bf16(d_gu.data(), d_sw.data(), T, inter, nullptr).is_ok())
    return false;
  std::vector<__nv_bfloat16> h_sw(ref_sw.size());
  cudaMemcpy(h_sw.data(), d_sw.data(), h_sw.size() * sizeof(__nv_bfloat16),
             cudaMemcpyDeviceToHost);
  std::vector<float> got_sw(ref_sw.size());
  for (size_t i = 0; i < got_sw.size(); ++i)
    got_sw[i] = __bfloat162float(h_sw[i]);
  const double cos_sw = cosine_sim(got_sw, ref_sw);
  std::printf("[PASS] launch_swiglu_bf16 cos=%.6f\n", cos_sw);
  if (cos_sw < 0.9999)
    return false;

  // 3. MTP concat RMSNorm (0-centered 1+w)
  std::vector<__nv_bfloat16> h_emb(static_cast<size_t>(T) * H);
  std::vector<__nv_bfloat16> h_hid(static_cast<size_t>(T) * H);
  std::vector<__nv_bfloat16> h_ew(H), h_hw(H);
  for (size_t i = 0; i < h_emb.size(); ++i) {
    h_emb[i] = __float2bfloat16(nd(rng));
    h_hid[i] = __float2bfloat16(nd(rng));
  }
  for (int32_t c = 0; c < H; ++c) {
    h_ew[c] = __float2bfloat16(nd(rng) * 0.2f);
    h_hw[c] = __float2bfloat16(nd(rng) * 0.2f);
  }
  DeviceBuffer<__nv_bfloat16> d_emb, d_hid, d_ew, d_hw, d_out2h;
  if (!d_emb.allocate(0, h_emb.size()).is_ok() ||
      !d_hid.allocate(0, h_hid.size()).is_ok() ||
      !d_ew.allocate(0, H).is_ok() || !d_hw.allocate(0, H).is_ok() ||
      !d_out2h.allocate(0, static_cast<size_t>(T) * 2 * H).is_ok())
    return false;
  cudaMemcpy(d_emb.data(), h_emb.data(), h_emb.size() * sizeof(__nv_bfloat16),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_hid.data(), h_hid.data(), h_hid.size() * sizeof(__nv_bfloat16),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_ew.data(), h_ew.data(), H * sizeof(__nv_bfloat16),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_hw.data(), h_hw.data(), H * sizeof(__nv_bfloat16),
             cudaMemcpyHostToDevice);
  const float eps = 1e-6f;
  if (!launch_mtp_concat_rmsnorm(d_emb.data(), d_hid.data(), d_ew.data(),
                                 d_hw.data(), d_out2h.data(), T, H, eps, 1.0f,
                                 nullptr)
           .is_ok())
    return false;
  std::vector<__nv_bfloat16> h_out2h(static_cast<size_t>(T) * 2 * H);
  cudaMemcpy(h_out2h.data(), d_out2h.data(),
             h_out2h.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
  std::vector<float> got_2h(h_out2h.size()), ref_2h(h_out2h.size());
  for (int32_t t = 0; t < T; ++t) {
    double sq_e = 0.0, sq_h = 0.0;
    for (int32_t c = 0; c < H; ++c) {
      const double e = __bfloat162float(h_emb[static_cast<size_t>(t) * H + c]);
      const double h = __bfloat162float(h_hid[static_cast<size_t>(t) * H + c]);
      sq_e += e * e;
      sq_h += h * h;
    }
    const double inv_e = 1.0 / std::sqrt(sq_e / H + eps);
    const double inv_h = 1.0 / std::sqrt(sq_h / H + eps);
    for (int32_t c = 0; c < H; ++c) {
      const size_t o_e = static_cast<size_t>(t) * 2 * H + c;
      const size_t o_h = o_e + H;
      got_2h[o_e] = __bfloat162float(h_out2h[o_e]);
      got_2h[o_h] = __bfloat162float(h_out2h[o_h]);
      ref_2h[o_e] = static_cast<float>(
          __bfloat162float(h_emb[static_cast<size_t>(t) * H + c]) * inv_e *
          (__bfloat162float(h_ew[c]) + 1.0));
      ref_2h[o_h] = static_cast<float>(
          __bfloat162float(h_hid[static_cast<size_t>(t) * H + c]) * inv_h *
          (__bfloat162float(h_hw[c]) + 1.0));
    }
  }
  const double cos_2h = cosine_sim(got_2h, ref_2h);
  std::printf("[PASS] launch_mtp_concat_rmsnorm cos=%.6f\n", cos_2h);
  if (cos_2h < 0.9999)
    return false;

  // 4. Batched MTP gather helper kernels
  {
    const int32_t B = 4, W = 3, K = 2;
    std::vector<int32_t> h_src(B * W);
    for (int32_t i = 0; i < B * W; ++i)
      h_src[i] = 1000 + i;
    DeviceBuffer<int32_t> d_src, d_dst;
    if (!d_src.allocate(0, B * W).is_ok() || !d_dst.allocate(0, B * K).is_ok())
      return false;
    cudaMemcpy(d_src.data(), h_src.data(), h_src.size() * sizeof(int32_t),
               cudaMemcpyHostToDevice);
    if (!launch_gather_strided_i32(d_src.data(), d_dst.data(), B, W, 1, K,
                                   nullptr)
             .is_ok())
      return false;
    std::vector<int32_t> h_got(B * K);
    cudaMemcpy(h_got.data(), d_dst.data(), h_got.size() * sizeof(int32_t),
               cudaMemcpyDeviceToHost);
    for (int32_t b = 0; b < B; ++b) {
      for (int32_t j = 0; j < K; ++j) {
        if (h_got[b * K + j] != h_src[b * W + 1 + j]) {
          std::fprintf(stderr, "FAIL: launch_gather_strided_i32 mismatch\n");
          return false;
        }
      }
    }

    DeviceBuffer<__nv_bfloat16> d_r0, d_r1, d_r_out, d_sr_in, d_sr_out;
    if (!d_r0.allocate(0, H).is_ok() || !d_r1.allocate(0, H).is_ok() ||
        !d_r_out.allocate(0, 2 * H).is_ok() ||
        !d_sr_in.allocate(0, static_cast<size_t>(B * W) * H).is_ok() ||
        !d_sr_out.allocate(0, static_cast<size_t>(B * K) * H).is_ok())
      return false;
    std::vector<__nv_bfloat16> hr0(H, __float2bfloat16(1.5f));
    std::vector<__nv_bfloat16> hr1(H, __float2bfloat16(-2.5f));
    cudaMemcpy(d_r0.data(), hr0.data(), H * sizeof(__nv_bfloat16),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_r1.data(), hr1.data(), H * sizeof(__nv_bfloat16),
               cudaMemcpyHostToDevice);
    Qwen35RowPtrPack ppack{};
    ppack.ptrs[0] = d_r0.data();
    ppack.ptrs[1] = d_r1.data();
    if (!launch_gather_slot_rows_bf16(ppack, 2, d_r_out.data(), H, nullptr)
             .is_ok())
      return false;
    std::vector<__nv_bfloat16> hrout(2 * H);
    cudaMemcpy(hrout.data(), d_r_out.data(),
               hrout.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
    if (__bfloat162float(hrout[0]) != 1.5f ||
        __bfloat162float(hrout[H + H - 1]) != -2.5f) {
      std::fprintf(stderr, "FAIL: launch_gather_slot_rows_bf16 mismatch\n");
      return false;
    }

    std::vector<__nv_bfloat16> h_sr(static_cast<size_t>(B * W) * H);
    for (int32_t r = 0; r < B * W; ++r) {
      std::fill(h_sr.begin() + static_cast<size_t>(r) * H,
                h_sr.begin() + static_cast<size_t>(r + 1) * H,
                __float2bfloat16(static_cast<float>(r + 1)));
    }
    cudaMemcpy(d_sr_in.data(), h_sr.data(), h_sr.size() * sizeof(__nv_bfloat16),
               cudaMemcpyHostToDevice);
    if (!launch_gather_strided_rows_bf16(d_sr_in.data(), d_sr_out.data(), B, W,
                                         K, H, nullptr)
             .is_ok())
      return false;
    std::vector<__nv_bfloat16> h_sro(static_cast<size_t>(B * K) * H);
    cudaMemcpy(h_sro.data(), d_sr_out.data(),
               h_sro.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
    for (int32_t b = 0; b < B; ++b) {
      for (int32_t j = 0; j < K; ++j) {
        const float got =
            __bfloat162float(h_sro[static_cast<size_t>(b * K + j) * H]);
        const float ref = static_cast<float>(b * W + j + 1);
        if (got != ref) {
          std::fprintf(stderr,
                       "FAIL: launch_gather_strided_rows_bf16 mismatch\n");
          return false;
        }
      }
    }
    std::printf("[PASS] Batched MTP gather helpers (strided_i32 + slot_rows + "
                "strided_rows)\n");
  }

  // 5. ServingBackendRegistry registration
  const auto backends = ServingBackendRegistry::instance().list_backends();
  const bool reg =
      std::find(backends.begin(), backends.end(), "qwen3_5") != backends.end();
  std::printf("[%s] ServingBackendRegistry contains 'qwen3_5'\n",
              reg ? "PASS" : "FAIL");
  return reg;
}

bool test_prefix_cache() {
  // Small synthetic 1-GPU two-tier prefix cache verifying:
  // 1) Tier-1 GPU zero-copy interior page sharing + COW tail + recurrent copy
  // 2) Image hash collision protection
  // 3) LRU eviction spilling GPU -> Tier-2 Host -> exact Host Hit restore
  constexpr int32_t kNumPages = 12;
  constexpr int32_t kPageSize = 16;
  constexpr int32_t kNumGdn = 2;
  constexpr int32_t kHv = 2;
  constexpr int32_t kDqkv = 64;
  constexpr int32_t kHidden = 128;
  constexpr int32_t kNumKv = 2;
  constexpr int32_t kHkv = 2;
  constexpr int32_t kHeadDim = 32;

  const size_t kv_page_b =
      static_cast<size_t>(kHkv) * kPageSize * kHeadDim * sizeof(int8_t);
  const size_t sc_page_b =
      static_cast<size_t>(kHkv) * kPageSize * sizeof(float);
  const size_t gdn_s_elems = static_cast<size_t>(kHv) * 128 * 128;
  const size_t gdn_c_elems = static_cast<size_t>(kDqkv) * 3;

  DeviceBuffer<uint8_t> d_k0, d_v0, d_ks0, d_vs0, d_k1, d_v1, d_ks1, d_vs1;
  DeviceBuffer<float> d_s0_0, d_s0_1, d_s1_0, d_s1_1;
  DeviceBuffer<__nv_bfloat16> d_c0_0, d_c0_1, d_c1_0, d_c1_1, d_lh0, d_lh1;
  if (!d_k0.allocate_zeroed(0, kNumPages * kv_page_b).is_ok() ||
      !d_v0.allocate_zeroed(0, kNumPages * kv_page_b).is_ok() ||
      !d_ks0.allocate_zeroed(0, kNumPages * sc_page_b).is_ok() ||
      !d_vs0.allocate_zeroed(0, kNumPages * sc_page_b).is_ok() ||
      !d_k1.allocate_zeroed(0, kNumPages * kv_page_b).is_ok() ||
      !d_v1.allocate_zeroed(0, kNumPages * kv_page_b).is_ok() ||
      !d_ks1.allocate_zeroed(0, kNumPages * sc_page_b).is_ok() ||
      !d_vs1.allocate_zeroed(0, kNumPages * sc_page_b).is_ok() ||
      !d_s0_0.allocate_zeroed(0, gdn_s_elems).is_ok() ||
      !d_s0_1.allocate_zeroed(0, gdn_s_elems).is_ok() ||
      !d_s1_0.allocate_zeroed(0, gdn_s_elems).is_ok() ||
      !d_s1_1.allocate_zeroed(0, gdn_s_elems).is_ok() ||
      !d_c0_0.allocate_zeroed(0, gdn_c_elems).is_ok() ||
      !d_c0_1.allocate_zeroed(0, gdn_c_elems).is_ok() ||
      !d_c1_0.allocate_zeroed(0, gdn_c_elems).is_ok() ||
      !d_c1_1.allocate_zeroed(0, gdn_c_elems).is_ok() ||
      !d_lh0.allocate_zeroed(0, kHidden).is_ok() ||
      !d_lh1.allocate_zeroed(0, kHidden).is_ok()) {
    return false;
  }

  Qwen35PrefixRankDesc rd{};
  rd.rank = 0;
  rd.device_id = 0;
  rd.num_gdn_layers = kNumGdn;
  rd.gdn_hv_local = kHv;
  rd.gdn_dqkv_local = kDqkv;
  rd.hidden_size = kHidden;
  rd.num_kv_layers = kNumKv;
  rd.attn_hkv_local = kHkv;
  rd.attn_head_dim = kHeadDim;
  rd.kv_elem_bytes = 1;
  rd.kv_scale_bytes = 4;
  rd.k_cache = {d_k0.data(), d_k1.data()};
  rd.v_cache = {d_v0.data(), d_v1.data()};
  rd.k_scales = {d_ks0.data(), d_ks1.data()};
  rd.v_scales = {d_vs0.data(), d_vs1.data()};
  rd.slot_gdn_s = {{d_s0_0.data(), d_s0_1.data()},
                   {d_s1_0.data(), d_s1_1.data()}};
  rd.slot_gdn_conv = {{d_c0_0.data(), d_c0_1.data()},
                      {d_c1_0.data(), d_c1_1.data()}};
  rd.slot_last_hidden = {d_lh0.data(), d_lh1.data()};

  Qwen35PrefixCacheConfig pcfg{};
  pcfg.enabled = true;
  pcfg.total_gpu_kv_pages = kNumPages;
  pcfg.max_gpu_entries = 1; // Force immediate spill on 2nd entry!
  pcfg.max_host_entries = 2;
  pcfg.max_host_kv_pages = 8;
  pcfg.min_prefix_tokens = 32;
  pcfg.page_size = kPageSize;

  Qwen35PrefixCache cache;
  if (!cache.init(pcfg, {rd}).is_ok()) {
    std::fprintf(stderr, "FAIL: Qwen35PrefixCache::init failed\n");
    return false;
  }

  CudaStream st;
  if (!st.create(0).is_ok())
    return false;
  std::vector<cudaStream_t> streams = {st.get()};

  // Allocate 3 pages for 40-token prefix A in slot 0 and write unique patterns.
  std::vector<int32_t> pages_a;
  if (!cache.allocate_pages(3, pages_a).is_ok())
    return false;
  std::vector<uint8_t> pat_p0(kv_page_b, 0x3A);
  std::vector<uint8_t> pat_p2(kv_page_b, 0x7C);
  std::vector<float> pat_s(gdn_s_elems, 1.25f);
  std::vector<__nv_bfloat16> pat_lh(kHidden, __float2bfloat16(3.5f));
  cudaMemcpy(d_k0.data() + pages_a[0] * kv_page_b, pat_p0.data(), kv_page_b,
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_k0.data() + pages_a[2] * kv_page_b, pat_p2.data(), kv_page_b,
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_s0_0.data(), pat_s.data(), gdn_s_elems * sizeof(float),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_lh0.data(), pat_lh.data(), kHidden * sizeof(__nv_bfloat16),
             cudaMemcpyHostToDevice);

  std::vector<int32_t> tok_a(40);
  for (int i = 0; i < 40; ++i)
    tok_a[i] = 100 + i;
  std::vector<PrefixImageSig> img_a = {{0xDEADBEEFULL, 5, 4}};
  if (!cache.save_snapshot(0, tok_a.data(), 40, 39, -2, img_a, pages_a, streams)
           .is_ok()) {
    return false;
  }
  st.synchronize();

  // Keep slot 0's pages_a active to verify concurrent zero-copy interior
  // sharing + private COW tail page isolation on slot 1!
  // Query with wrong image_hash -> must MISS!
  std::vector<int32_t> tok_a_ext = tok_a;
  tok_a_ext.push_back(999);
  std::vector<int32_t> pt_out;
  Qwen35PrefixMatch m{};
  if (!cache
           .lookup_and_restore(1, tok_a_ext.data(), 41, {{0x1111ULL, 5, 4}},
                               pt_out, streams, m)
           .is_ok() ||
      m.hit) {
    std::fprintf(stderr, "FAIL: image hash mismatch should not hit\n");
    return false;
  }

  // Query with matching image_hash -> Tier-1 GPU Hit!
  if (!cache
           .lookup_and_restore(1, tok_a_ext.data(), 41, img_a, pt_out, streams,
                               m)
           .is_ok() ||
      !m.hit || m.from_host || m.matched_tokens != 40 || m.mtp_kv_len != 39 ||
      m.mrope_pos_delta != -2 || pt_out.size() != 3 ||
      pt_out[0] != pages_a[0] || pt_out[1] != pages_a[1] ||
      pt_out[2] == pages_a[2]) {
    std::fprintf(stderr, "FAIL: Tier-1 GPU hit mismatch\n");
    return false;
  }
  st.synchronize();
  std::vector<uint8_t> got_p2(kv_page_b);
  std::vector<float> got_s(gdn_s_elems);
  cudaMemcpy(got_p2.data(), d_k0.data() + pt_out[2] * kv_page_b, kv_page_b,
             cudaMemcpyDeviceToHost);
  cudaMemcpy(got_s.data(), d_s1_0.data(), gdn_s_elems * sizeof(float),
             cudaMemcpyDeviceToHost);
  if (got_p2 != pat_p2 || got_s[0] != 1.25f) {
    std::fprintf(stderr, "FAIL: Tier-1 GPU restored data mismatch\n");
    return false;
  }
  cache.release_pages(pt_out);
  cache.release_pages(pages_a);

  // Save prefix B (evicting prefix A from GPU -> Tier-2 Host!).
  std::vector<int32_t> pages_b;
  if (!cache.allocate_pages(3, pages_b).is_ok())
    return false;
  std::vector<int32_t> tok_b(40);
  for (int i = 0; i < 40; ++i)
    tok_b[i] = 500 + i;
  if (!cache.save_snapshot(0, tok_b.data(), 40, 39, 0, {}, pages_b, streams)
           .is_ok()) {
    return false;
  }
  st.synchronize();
  cache.release_pages(pages_b);

  // Zero slot 1, then lookup prefix A -> must hit Tier-2 Host via async
  // layer-pipelined h2d_stream events and restore bit-for-bit!
  cudaMemset(d_s1_0.data(), 0, gdn_s_elems * sizeof(float));
  cudaMemset(d_lh1.data(), 0, kHidden * sizeof(__nv_bfloat16));
  std::vector<Qwen35LayerRestoreEvents> layer_evts;
  if (!cache
           .lookup_and_restore(1, tok_a_ext.data(), 41, img_a, pt_out, streams,
                               m, &layer_evts)
           .is_ok() ||
      !m.hit || !m.from_host || m.matched_tokens != 40 || pt_out.size() != 3 ||
      layer_evts.size() != 1 || !layer_evts[0].active ||
      layer_evts[0].all_done == nullptr) {
    std::fprintf(stderr, "FAIL: Tier-2 Async Host hit failed\n");
    return false;
  }
  cudaStreamWaitEvent(st.get(), layer_evts[0].all_done, 0);
  st.synchronize();
  std::vector<uint8_t> got_p0_h(kv_page_b);
  std::vector<__nv_bfloat16> got_lh_h(kHidden);
  cudaMemcpy(got_p0_h.data(), d_k0.data() + pt_out[0] * kv_page_b, kv_page_b,
             cudaMemcpyDeviceToHost);
  cudaMemcpy(got_s.data(), d_s1_0.data(), gdn_s_elems * sizeof(float),
             cudaMemcpyDeviceToHost);
  cudaMemcpy(got_lh_h.data(), d_lh1.data(), kHidden * sizeof(__nv_bfloat16),
             cudaMemcpyDeviceToHost);
  if (got_p0_h != pat_p0 || got_s[0] != 1.25f ||
      __bfloat162float(got_lh_h[0]) != 3.5f) {
    std::fprintf(stderr, "FAIL: Tier-2 Host restored data mismatch\n");
    return false;
  }
  cache.release_pages(pt_out);
  cache.clear();
  std::printf("[PASS] Qwen35PrefixCache Tier-1 GPU + Tier-2 Async Dual-Stream "
              "Host spill/restore + layer events + image sig isolation\n");
  return true;
}

} // namespace

int main() {
  if (!test_config_and_planner())
    return 1;
  if (!test_helper_kernels())
    return 1;
  if (!test_prefix_cache())
    return 1;
  std::printf("=== ALL Qwen3.5 ops tests PASSED ===\n");
  return 0;
}
