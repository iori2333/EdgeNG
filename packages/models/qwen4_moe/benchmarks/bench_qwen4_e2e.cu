#include <cuda_profiler_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include "edgeng/common/host_utils.h"
#include "edgeng/models/qwen4_moe/arch_dispatch.h"
#include "edgeng/models/qwen4_moe/runner.h"

using namespace edgeng;
using namespace edgeng::models::qwen4_moe;

namespace {

std::vector<int32_t> parse_csv_ids(const std::string &s) {
  std::vector<int32_t> ids;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) {
      ids.push_back(std::stoi(item));
    }
  }
  return ids;
}

void print_usage(const char *prog) {
  std::printf(
      "Usage: %s [options]\n"
      "  --model-dir <path>      Model snapshot directory\n"
      "  --draft-model-dir <p>   Optional DFlash2 draft model directory\n"
      "  --dflash-bf16           Use BF16 cuBLAS for DFlash2 backbone (vs "
      "W8A8)\n"
      "  --dflash-w8a8-head      Use W8A8 LMHead for DFlash2 (vs INT4-G64)\n"
      "  --prompt-ids <csv>      Comma-separated input token IDs\n"
      "  --prefill-len <N>       Synthetic prefill length if no --prompt-ids\n"
      "  --max-tokens <N>        Tokens to generate (default: 64)\n"
      "  --mtp-k <K>             MTP draft steps (0=off, 1..7, default: 5)\n"
      "  --temperature <T>       Sampling temp (0=greedy, default: 0.0)\n"
      "  --top-p <P>             Nucleus sampling threshold (default: 1.0)\n"
      "  --top-k <K>             Top-K sampling cutoff (0=off, default: 0)\n"
      "  --fp32-gdn-verify       Force FP32 GDN recurrence in Verify (A/B)\n"
      "  --cuda-graph            Enable piecewise CUDA Graph capture\n"
      "  --mtp-pos-offset <off>  MTP RoPE position offset (default: 0)\n"
      "  --max-seq-len <N>       Max KV cache capacity (default: 32768)\n"
      "  --max-gpu-kv-pages <N>  Cap GPU KV pool pages to force Host UVA "
      "offload\n"
      "  --host-kv-gb <G>        Host KV cache pool size in GiB (default: "
      "auto)\n"
      "  --hot-gpu-pages <N>     Min local hot GPU KV pages/slot (default: "
      "32)\n"
      "  --sink-gpu-pages <N>    Leading attention sink pages in GPU HBM "
      "(default: 8)\n"
      "  --offload-watermark <N> Low-watermark free GPU pages for async D2H "
      "(0=reactive, default: 32)\n"
      "  --direct-uva-prefix     Keep all Tier-2 Host prefix hits in Host UVA\n"
      "  --no-adaptive-prefix    Disable adaptive partial Direct-UVA on Host "
      "hits\n"
      "  --no-sparse-suffix      Disable sparse suffix prefill for long "
      "prefix hits\n"
      "  --no-sparse-promote     Disable background sparse hot-page H2D "
      "promotion\n"
      "  --sparse-promote-int N  Steps between sparse hotness sync (default: "
      "8)\n"
      "  --sparse-promote-max N  Max pages per sparse promote batch (default: "
      "32)\n"
      "  --no-prefix-cache       Disable prefix cache snapshots\n"
      "  --profile-steps <N>     Steps to measure in --decode-profile "
      "(default: 20)\n"
      "  --parallel-plan <json>  Optional component ParallelPlan JSON file\n"
      "  --parallel <comp=spec>  Override one component spec (repeatable)\n"
      "  --no-prefault           Skip PLE/embed host page-cache prefault\n"
      "  --emit-ids              Print generated token IDs as CSV\n"
      "  --ab-verify             Run BF16 vs FP32 GDN Verify A/B comparison\n"
      "  --sweep                 Sweep K=0,3,4,5,7 (eager & CUDA graph) in 1 "
      "load\n"
      "  --batch-size <B>        Run batched decode (B=1..4) via step_batch\n"
      "  --batch-sweep           Sweep B=1..4 x K=0..3 (eager vs CUDA graph)\n"
      "  --offload-bench         Profile Tier-2 Host KV D2H/H2D pipeline "
      "(nsys)\n"
      "  --offload-prefix <N>    Prefix tokens for --offload-bench (default: "
      "8192)\n"
      "  --offload-suffix <N>    Suffix tokens for --offload-bench (default: "
      "256)\n"
      "  --decode-profile <cfg>  nsys steady-state decode profile "
      "(b1k0|b1k3|b1k5|b2k2|b4k1)\n",
      prog);
}

} // namespace

int main(int argc, char **argv) {
  Qwen4EngineConfig cfg;
  cfg.model_dir = resolve_cached_hf_snapshot("RadixArk/Qwen4-35B-A3B-NVFP4",
                                             "EDGENG_QWEN4_MODEL_DIR");
  cfg.device_ids = {0, 1};
  cfg.max_seq_len = 32768;
  cfg.max_chunk_tokens = 512;
  cfg.max_mtp_k = 7;

  std::vector<int32_t> prompt_ids;
  int32_t synth_prefill_len = 64;
  int32_t max_new_tokens = 64;
  int32_t mtp_k = 5;
  int32_t batch_size = 1;
  float temperature = 0.0f;
  float top_p = 1.0f;
  int32_t top_k = 0;
  bool emit_ids = false;
  bool ab_verify = false;
  bool sweep = false;
  bool batch_sweep = false;
  bool offload_bench = false;
  int32_t offload_prefix_len = 8192;
  int32_t offload_suffix_len = 256;
  int32_t profile_steps = 20;
  std::string decode_profile;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model-dir" && i + 1 < argc) {
      cfg.model_dir = argv[++i];
    } else if (arg == "--draft-model-dir" && i + 1 < argc) {
      cfg.draft_model_dir = argv[++i];
    } else if (arg == "--dflash-bf16") {
      cfg.dflash2_bf16_backbone = true;
    } else if (arg == "--dflash-w8a8-head") {
      cfg.dflash2_int4_lm_head = false;
    } else if (arg == "--prompt-ids" && i + 1 < argc) {
      prompt_ids = parse_csv_ids(argv[++i]);
    } else if (arg == "--prefill-len" && i + 1 < argc) {
      synth_prefill_len = std::stoi(argv[++i]);
    } else if (arg == "--max-tokens" && i + 1 < argc) {
      max_new_tokens = std::stoi(argv[++i]);
    } else if (arg == "--mtp-k" && i + 1 < argc) {
      mtp_k = std::stoi(argv[++i]);
    } else if (arg == "--temperature" && i + 1 < argc) {
      temperature = std::stof(argv[++i]);
    } else if (arg == "--top-p" && i + 1 < argc) {
      top_p = std::stof(argv[++i]);
    } else if (arg == "--top-k" && i + 1 < argc) {
      top_k = std::stoi(argv[++i]);
    } else if (arg == "--fp32-gdn-verify") {
      cfg.force_fp32_gdn_verify = true;
    } else if (arg == "--cuda-graph") {
      cfg.use_cuda_graph = true;
    } else if (arg == "--mtp-pos-offset" && i + 1 < argc) {
      cfg.mtp_pos_offset = std::stoi(argv[++i]);
    } else if (arg == "--max-seq-len" && i + 1 < argc) {
      cfg.max_seq_len = std::stoi(argv[++i]);
    } else if (arg == "--max-gpu-kv-pages" && i + 1 < argc) {
      cfg.max_gpu_kv_pages_override = std::stoi(argv[++i]);
    } else if (arg == "--host-kv-gb" && i + 1 < argc) {
      const double gb = std::stod(argv[++i]);
      cfg.host_kv_cache_bytes =
          static_cast<int64_t>(gb * 1024.0 * 1024.0 * 1024.0);
    } else if (arg == "--hot-gpu-pages" && i + 1 < argc) {
      cfg.hot_gpu_kv_window_pages = std::stoi(argv[++i]);
    } else if (arg == "--sink-gpu-pages" && i + 1 < argc) {
      cfg.sink_gpu_kv_pages = std::stoi(argv[++i]);
    } else if (arg == "--offload-watermark" && i + 1 < argc) {
      cfg.offload_low_watermark_pages = std::stoi(argv[++i]);
    } else if (arg == "--direct-uva-prefix") {
      cfg.prefer_direct_uva_prefix_hit = true;
    } else if (arg == "--no-adaptive-prefix") {
      cfg.enable_adaptive_direct_uva_prefix = false;
    } else if (arg == "--no-sparse-suffix") {
      cfg.enable_sparse_suffix_prefill = false;
    } else if (arg == "--no-sparse-promote") {
      cfg.enable_sparse_hot_promotion = false;
    } else if (arg == "--sparse-promote-int" && i + 1 < argc) {
      cfg.sparse_promote_interval_steps = std::max(1, std::stoi(argv[++i]));
    } else if (arg == "--sparse-promote-max" && i + 1 < argc) {
      cfg.sparse_promote_max_pages = std::clamp(std::stoi(argv[++i]), 1, 64);
    } else if (arg == "--no-prefix-cache") {
      cfg.enable_prefix_cache = false;
    } else if (arg == "--profile-steps" && i + 1 < argc) {
      profile_steps = std::max(1, std::stoi(argv[++i]));
    } else if (arg == "--parallel-plan" && i + 1 < argc) {
      auto pst = load_parallel_plan_json_file(argv[++i], cfg.parallel_plan);
      if (!pst.is_ok()) {
        std::fprintf(stderr, "Invalid --parallel-plan: %s\n",
                     pst.message.c_str());
        return 1;
      }
      if (!cfg.parallel_plan.devices.empty()) {
        cfg.device_ids = cfg.parallel_plan.devices;
      }
    } else if (arg == "--parallel" && i + 1 < argc) {
      auto pst = apply_parallel_override(cfg.parallel_plan, argv[++i]);
      if (!pst.is_ok()) {
        std::fprintf(stderr, "Invalid --parallel: %s\n", pst.message.c_str());
        return 1;
      }
    } else if (arg == "--no-prefault") {
      cfg.prefault_host_tables = false;
    } else if (arg == "--emit-ids") {
      emit_ids = true;
    } else if (arg == "--ab-verify") {
      ab_verify = true;
    } else if (arg == "--sweep") {
      sweep = true;
    } else if (arg == "--batch-size" && i + 1 < argc) {
      batch_size = std::stoi(argv[++i]);
    } else if (arg == "--batch-sweep") {
      batch_sweep = true;
    } else if (arg == "--offload-bench") {
      offload_bench = true;
    } else if (arg == "--offload-prefix" && i + 1 < argc) {
      offload_prefix_len = std::stoi(argv[++i]);
    } else if (arg == "--offload-suffix" && i + 1 < argc) {
      offload_suffix_len = std::stoi(argv[++i]);
    } else if (arg == "--decode-profile" && i + 1 < argc) {
      decode_profile = argv[++i];
    } else if (arg == "--bench-int4-head") {
      constexpr int32_t kN = 124160, kK = 2048;
      auto bst = dispatch_current_device_qwen4_arch([&](auto kops, auto qops) {
        void *d_xdata = nullptr;
        void *d_xsc = nullptr;
        void *d_wdata = nullptr;
        void *d_wsc = nullptr;
        __nv_bfloat16 *d_out = nullptr;
        const size_t x_data_b = kops.act_data_bytes(8, kK);
        const size_t x_sc_b = kops.act_scale_bytes(8, kK);
        const auto wfp = qops.draft_lm_head_footprint(kN, kK);
        cudaMalloc(&d_xdata, x_data_b);
        cudaMalloc(&d_xsc, x_sc_b);
        cudaMalloc(&d_wdata, wfp.data_bytes);
        cudaMalloc(&d_wsc, wfp.scale_bytes);
        cudaMalloc(&d_out, static_cast<size_t>(8) * kN * sizeof(__nv_bfloat16));
        cudaMemset(d_xdata, 1, x_data_b);
        cudaMemset(d_xsc, 0, x_sc_b);
        cudaMemset(d_wdata, 0x55, wfp.data_bytes);
        cudaMemset(d_wsc, 0, wfp.scale_bytes);
        auto x_q = kops.bind_act(d_xdata, d_xsc);
        auto w = qops.bind_draft_lm_head(kN, kK, d_wdata, d_wsc);
        const double bytes =
            static_cast<double>(wfp.data_bytes + wfp.scale_bytes);
        for (int m : {1, 6, 7}) {
          for (int i = 0; i < 10; ++i)
            qops.launch_draft_lm_head_gemv(x_q, d_out, w, nullptr, m);
          cudaEvent_t e0, e1;
          cudaEventCreate(&e0);
          cudaEventCreate(&e1);
          cudaEventRecord(e0);
          for (int i = 0; i < 40; ++i)
            qops.launch_draft_lm_head_gemv(x_q, d_out, w, nullptr, m);
          cudaEventRecord(e1);
          cudaEventSynchronize(e1);
          float ms = 0.0f;
          cudaEventElapsedTime(&ms, e0, e1);
          const double us = ms * 1000.0 / 40.0;
          const double gbs = bytes / (us * 1e-6) / 1e9;
          std::printf(
              "draft_lm_head_gemv (%s N=%d K=%d M=%d): %6.2f us | "
              "%5.1f GB/s (%.1f%% of 760 GB/s peak, roofline %.1f us)\n",
              decltype(qops)::arch_name(), kN, kK, m, us, gbs,
              100.0 * gbs / 760.0, bytes / 760e9 * 1e6);
          cudaEventDestroy(e0);
          cudaEventDestroy(e1);
        }
        cudaFree(d_xdata);
        cudaFree(d_xsc);
        cudaFree(d_wdata);
        cudaFree(d_wsc);
        cudaFree(d_out);
        return Status::ok();
      });
      return bst.is_ok() ? 0 : 1;
    } else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    }
  }

  if (cfg.model_dir.empty()) {
    std::fprintf(stderr,
                 "Failed to locate cached RadixArk/Qwen4-35B-A3B-NVFP4 "
                 "snapshot; pass --model-dir or set EDGENG_QWEN4_MODEL_DIR / "
                 "HF_HUB_CACHE.\n");
    return 1;
  }

  if (prompt_ids.empty()) {
    prompt_ids.resize(static_cast<size_t>(synth_prefill_len));
    for (int32_t i = 0; i < synth_prefill_len; ++i) {
      prompt_ids[static_cast<size_t>(i)] = 1000 + (i % 5000);
    }
  }

  cfg.max_batch_slots = batch_sweep ? 4 : std::clamp(batch_size, 1, 4);
  if (!decode_profile.empty()) {
    cfg.enable_vision = false;
    cfg.use_cuda_graph = true;
    if (decode_profile.rfind("b1", 0) == 0) {
      cfg.max_batch_slots = 1;
    } else if (decode_profile.rfind("b2", 0) == 0) {
      cfg.max_batch_slots = 2;
    } else {
      cfg.max_batch_slots = 4;
    }
    cfg.max_seq_len = std::max(cfg.max_seq_len,
                               static_cast<int32_t>(prompt_ids.size()) + 1024);
  } else if (offload_bench) {
    cfg.enable_vision = false;
    cfg.enable_prefix_cache = true;
    cfg.max_batch_slots = 1;
    cfg.use_cuda_graph = true;
    cfg.prefix_cache_gpu_entries = 2;
    cfg.prefix_cache_host_entries = 64;
    if (cfg.host_kv_cache_bytes < 0) {
      cfg.host_kv_cache_bytes = 8LL * 1024 * 1024 * 1024;
    }
    // Cap GPU KV pool to ~1.5x prefix so Prefill B+C forces 100% of Prefix A
    // pages & GDN snapshot D2H to Tier-2 Host RAM!
    if (cfg.max_gpu_kv_pages_override <= 0) {
      const int32_t prefix_pages = (offload_prefix_len + 15) / 16;
      cfg.max_gpu_kv_pages_override = prefix_pages + (prefix_pages / 2) + 64;
    }
    cfg.max_seq_len = 0; // auto from capped pool
  }

  const auto t_load0 = std::chrono::steady_clock::now();
  Qwen4DualGpuEngine engine;
  auto st = engine.init(cfg);
  if (!st.is_ok()) {
    std::fprintf(stderr, "Engine init failed: %s\n", st.message.c_str());
    return 1;
  }
  const auto t_load1 = std::chrono::steady_clock::now();
  const double load_s =
      std::chrono::duration<double>(t_load1 - t_load0).count();

  std::printf("=== EdgeNG Qwen4-35B-A3B-NVFP4 Dual-GPU Engine ===\n"
              "Loaded in %.2f s | Comm: %s | MTP: %s\n"
              "GPU0 VRAM: weights=%.2f GiB, scratch=%.2f GiB\n"
              "GPU1 VRAM: weights=%.2f GiB, scratch=%.2f GiB\n",
              load_s, comm_backend_kind_name(engine.comm_backend()),
              engine.has_mtp() ? "enabled" : "disabled",
              engine.weight_bytes_used(0) / (1024.0 * 1024.0 * 1024.0),
              engine.scratch_bytes_used(0) / (1024.0 * 1024.0 * 1024.0),
              engine.weight_bytes_used(1) / (1024.0 * 1024.0 * 1024.0),
              engine.scratch_bytes_used(1) / (1024.0 * 1024.0 * 1024.0));

  auto run_once = [&](const char *label, int32_t k_steps, bool fp32_verify,
                      bool use_graph) -> std::vector<int32_t> {
    engine.set_force_fp32_gdn_verify(fp32_verify);
    engine.set_use_cuda_graph(use_graph);
    engine.set_rng_seed(12345);
    auto rst = engine.reset_sequence();
    if (!rst.is_ok()) {
      std::fprintf(stderr, "reset_sequence failed: %s\n", rst.message.c_str());
      std::exit(1);
    }

    int32_t first_tok = -1;
    Qwen4StepStats pstats;
    rst = engine.prefill(prompt_ids.data(),
                         static_cast<int32_t>(prompt_ids.size()), temperature,
                         first_tok, &pstats, top_p, top_k);
    if (!rst.is_ok()) {
      std::fprintf(stderr, "prefill failed: %s\n", rst.message.c_str());
      std::exit(1);
    }

    std::vector<int32_t> gen;
    gen.reserve(static_cast<size_t>(max_new_tokens + 8));
    gen.push_back(first_tok);

    double decode_ms = 0.0;
    double sum_ple_ms = 0.0, sum_draft_ms = 0.0, sum_verify_ms = 0.0,
           sum_catch_ms = 0.0;
    int32_t steps = 0;
    int32_t total_draft = 0;
    int32_t total_draft_acc = 0;
    std::vector<int32_t> pos_acc(static_cast<size_t>(std::max(1, k_steps)), 0);

    while (static_cast<int32_t>(gen.size()) < max_new_tokens &&
           !pstats.hit_eos) {
      Qwen4StepStats sstats;
      if (k_steps <= 0) {
        int32_t nt = -1;
        rst = engine.decode_step(temperature, nt, &sstats, 0, top_p, top_k);
        if (!rst.is_ok()) {
          std::fprintf(stderr, "decode_step failed: %s\n", rst.message.c_str());
          std::exit(1);
        }
        gen.push_back(nt);
      } else {
        rst = engine.mtp_step(k_steps, temperature, gen, &sstats, 0, top_p,
                              top_k);
        if (!rst.is_ok()) {
          std::fprintf(stderr, "mtp_step failed: %s\n", rst.message.c_str());
          std::exit(1);
        }
        for (int32_t p = 0; p < sstats.draft_tokens_accepted && p < k_steps;
             ++p) {
          pos_acc[static_cast<size_t>(p)] += 1;
        }
      }
      decode_ms += sstats.elapsed_ms;
      sum_ple_ms += sstats.ple_host_ms;
      sum_draft_ms += sstats.draft_ms;
      sum_verify_ms += sstats.verify_ms;
      sum_catch_ms += sstats.catchup_ms;
      steps += 1;
      total_draft += sstats.draft_tokens_proposed;
      total_draft_acc += sstats.draft_tokens_accepted;
      if (sstats.hit_eos)
        break;
    }

    const int32_t dec_toks = static_cast<int32_t>(gen.size()) - 1;
    const double prefill_tps =
        (pstats.elapsed_ms > 0.0)
            ? (prompt_ids.size() * 1000.0 / pstats.elapsed_ms)
            : 0.0;
    const double decode_tps =
        (decode_ms > 0.0) ? (dec_toks * 1000.0 / decode_ms) : 0.0;
    const double ms_per_step = (steps > 0) ? (decode_ms / steps) : 0.0;
    const double mean_accept_len =
        (steps > 0) ? (static_cast<double>(dec_toks) / steps) : 0.0;
    const double draft_acc_rate =
        (total_draft > 0)
            ? (100.0 * static_cast<double>(total_draft_acc) / total_draft)
            : 0.0;

    const int32_t gpu_pg = engine.slot_gpu_kv_pages(0);
    const int32_t host_pg = engine.slot_host_kv_pages(0);
    const double cold_pct =
        (gpu_pg + host_pg > 0)
            ? (100.0 * static_cast<double>(host_pg) / (gpu_pg + host_pg))
            : 0.0;
    std::printf(
        "[%s] Prefill(%zu toks): %.2f ms (%.1f tok/s) | KV: %d GPU + %d Host "
        "(%.1f%% ColdHost) | "
        "Decode(%d toks in %d steps, K=%d, fp32_gdn=%d, graph=%d): "
        "%.2f ms/step -> %.1f tok/s | mean_tok/step=%.2f (draft_acc=%.1f%%)\n"
        "  breakdown/step: draft=%.2f ms, ple_host=%.2f ms, verify=%.2f ms, "
        "catchup=%.2f ms",
        label, prompt_ids.size(), pstats.elapsed_ms, prefill_tps, gpu_pg,
        host_pg, cold_pct, dec_toks, steps, k_steps, fp32_verify ? 1 : 0,
        use_graph ? 1 : 0, ms_per_step, decode_tps, mean_accept_len,
        draft_acc_rate, steps ? sum_draft_ms / steps : 0.0,
        steps ? sum_ple_ms / steps : 0.0, steps ? sum_verify_ms / steps : 0.0,
        steps ? sum_catch_ms / steps : 0.0);
    if (k_steps > 0 && steps > 0) {
      std::printf(" | pos_acc%%=[");
      for (int32_t p = 0; p < k_steps; ++p) {
        std::printf("%s%.0f", p ? "," : "",
                    100.0 * pos_acc[static_cast<size_t>(p)] / steps);
      }
      std::printf("]");
    }
    std::printf("\n");

    if (emit_ids) {
      std::printf("GENERATED_IDS:");
      for (size_t i = 0; i < gen.size(); ++i) {
        std::printf("%s%d", (i == 0) ? "" : ",", gen[i]);
      }
      std::printf("\n");
    }
    return gen;
  };

  auto run_batch = [&](const char *label, int32_t B, int32_t k_steps,
                       bool use_graph) {
    engine.set_use_cuda_graph(use_graph);
    engine.set_rng_seed(12345);
    std::vector<int32_t> sids(static_cast<size_t>(B), 0);
    for (int32_t b = 0; b < B; ++b) {
      auto rst = engine.reset_sequence(b);
      if (!rst.is_ok()) {
        std::fprintf(stderr, "reset_sequence(%d) failed: %s\n", b,
                     rst.message.c_str());
        std::exit(1);
      }
      // Slightly vary final 8 tokens per slot so sequences diverge naturally.
      std::vector<int32_t> p = prompt_ids;
      for (int32_t j = 0; j < 8 && j < static_cast<int32_t>(p.size()); ++j) {
        p[p.size() - 1 - static_cast<size_t>(j)] += (b * 17 + j);
      }
      int32_t first_tok = -1;
      Qwen4StepStats ps;
      rst = engine.prefill_multimodal(p.data(), static_cast<int32_t>(p.size()),
                                      {}, temperature, first_tok, &ps, b, top_p,
                                      top_k);
      if (!rst.is_ok()) {
        std::fprintf(stderr, "prefill slot %d failed: %s\n", b,
                     rst.message.c_str());
        std::exit(1);
      }
      sids[static_cast<size_t>(b)] = b;
    }

    // 2 warmup steps so CUDA Graph capture is excluded from steady-state
    // timing.
    std::vector<BatchedStepItem> items;
    items.reserve(static_cast<size_t>(B));
    for (int32_t b = 0; b < B; ++b) {
      items.push_back(BatchedStepItem{b, temperature, k_steps, top_p, top_k});
    }
    std::vector<BackendStepOutput> outs;
    for (int w = 0; w < 2; ++w) {
      auto rst = engine.step_batch(items, outs);
      if (!rst.is_ok()) {
        std::fprintf(stderr, "step_batch warmup failed: %s\n",
                     rst.message.c_str());
        std::exit(1);
      }
    }

    double decode_ms = 0.0;
    int32_t steps = 0;
    int32_t total_toks = 0;
    int32_t total_prop = 0;
    int32_t total_acc = 0;
    int32_t per_slot_toks = 0;
    while (per_slot_toks < max_new_tokens) {
      auto rst = engine.step_batch(items, outs);
      if (!rst.is_ok()) {
        std::fprintf(stderr, "step_batch failed: %s\n", rst.message.c_str());
        std::exit(1);
      }
      decode_ms += outs[0].elapsed_ms;
      steps += 1;
      for (int32_t b = 0; b < B; ++b) {
        total_toks +=
            static_cast<int32_t>(outs[static_cast<size_t>(b)].token_ids.size());
        total_prop += outs[static_cast<size_t>(b)].draft_proposed;
        total_acc += outs[static_cast<size_t>(b)].draft_accepted;
      }
      per_slot_toks = total_toks / B;
    }

    const double ms_step = steps ? (decode_ms / steps) : 0.0;
    const double agg_tps =
        (decode_ms > 0.0) ? (total_toks * 1000.0 / decode_ms) : 0.0;
    const double per_req_tps = agg_tps / B;
    const double acc_pct = total_prop ? (100.0 * total_acc / total_prop) : 0.0;
    int32_t sum_gpu_pg = 0, sum_host_pg = 0;
    for (int32_t b = 0; b < B; ++b) {
      sum_gpu_pg += engine.slot_gpu_kv_pages(b);
      sum_host_pg += engine.slot_host_kv_pages(b);
    }
    const double cold_pct = (sum_gpu_pg + sum_host_pg > 0)
                                ? (100.0 * static_cast<double>(sum_host_pg) /
                                   (sum_gpu_pg + sum_host_pg))
                                : 0.0;
    std::printf(
        "[%s] B=%d K=%d T=%d graph=%d (ctx=%zu, KV=%d GPU+%d Host "
        "[%.1f%% Cold]): %.2f ms/step | "
        "agg=%.1f tok/s | per_req=%.1f tok/s (TPOT=%.2f ms) | "
        "tok/step=%.2f (acc=%.1f%%)\n",
        label, B, k_steps, B * (k_steps + 1), use_graph ? 1 : 0,
        prompt_ids.size(), sum_gpu_pg, sum_host_pg, cold_pct, ms_step, agg_tps,
        per_req_tps, per_req_tps > 0.0 ? (1000.0 / per_req_tps) : 0.0,
        steps ? (static_cast<double>(total_toks) / steps) : 0.0, acc_pct);
  };

  if (!decode_profile.empty()) {
    int32_t prof_B = 1, prof_K = 3;
    if (decode_profile == "b1k0") {
      prof_B = 1;
      prof_K = 0;
    } else if (decode_profile == "b1k3") {
      prof_B = 1;
      prof_K = 3;
    } else if (decode_profile == "b1k5") {
      prof_B = 1;
      prof_K = 5;
    } else if (decode_profile == "b1k7") {
      prof_B = 1;
      prof_K = 7;
    } else if (decode_profile == "b2k2") {
      prof_B = 2;
      prof_K = 2;
    } else if (decode_profile == "b2k3") {
      prof_B = 2;
      prof_K = 3;
    } else if (decode_profile == "b4k1") {
      prof_B = 4;
      prof_K = 1;
    }
    engine.set_use_cuda_graph(true);
    engine.set_rng_seed(12345);
    std::vector<BatchedStepItem> items;
    double prefill_ms_sum = 0.0;
    for (int32_t b = 0; b < prof_B; ++b) {
      engine.reset_sequence(b);
      std::vector<int32_t> p = prompt_ids;
      for (int32_t j = 0; j < 8 && j + 32 < static_cast<int32_t>(p.size()); ++j)
        p[p.size() - 32 - static_cast<size_t>(j)] =
            1000 +
            ((p[p.size() - 32 - static_cast<size_t>(j)] + b * 17 + j) % 50000);
      int32_t ft = -1;
      Qwen4StepStats ps;
      auto r = engine.prefill_multimodal(
          p.data(), static_cast<int32_t>(p.size()), {}, 0.0f, ft, &ps, b);
      if (!r.is_ok()) {
        std::fprintf(stderr, "prefill failed: %s\n", r.message.c_str());
        return 1;
      }
      prefill_ms_sum += ps.elapsed_ms;
      items.push_back(BatchedStepItem{b, 0.0f, prof_K});
    }
    // Warm up 4 steps so ALL Whole-Step CUDA Graphs are captured!
    std::vector<BackendStepOutput> outs;
    for (int w = 0; w < 4; ++w) {
      auto r = engine.step_batch(items, outs);
      if (!r.is_ok()) {
        std::fprintf(stderr, "warmup step_batch failed: %s\n",
                     r.message.c_str());
        return 1;
      }
    }

    const int32_t kSteps = profile_steps;
    int32_t tot_toks = 0, tot_prop = 0, tot_acc = 0;
    std::vector<int32_t> slot0_gen;
    std::vector<double> step_lat_ms;
    step_lat_ms.reserve(static_cast<size_t>(kSteps));
    const auto t0 = std::chrono::steady_clock::now();
    cudaProfilerStart();
    for (int s = 0; s < kSteps; ++s) {
      const auto ts0 = std::chrono::steady_clock::now();
      auto r = engine.step_batch(items, outs);
      if (!r.is_ok()) {
        std::fprintf(stderr, "step_batch failed: %s\n", r.message.c_str());
        return 1;
      }
      step_lat_ms.push_back(std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - ts0)
                                .count());
      for (int32_t t : outs[0].token_ids)
        slot0_gen.push_back(t);
      for (int32_t b = 0; b < prof_B; ++b) {
        tot_toks +=
            static_cast<int32_t>(outs[static_cast<size_t>(b)].token_ids.size());
        tot_prop += outs[static_cast<size_t>(b)].draft_proposed;
        tot_acc += outs[static_cast<size_t>(b)].draft_accepted;
      }
    }
    cudaProfilerStop();
    const double wall_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
    const double ms_step = wall_ms / kSteps;
    std::sort(step_lat_ms.begin(), step_lat_ms.end());
    const double p50_ms = step_lat_ms[step_lat_ms.size() / 2];
    const double p95_ms = step_lat_ms[std::min(
        step_lat_ms.size() - 1, (step_lat_ms.size() * 95) / 100)];
    const double max_ms = step_lat_ms.back();
    const double agg_tps = tot_toks * 1000.0 / wall_ms;
    int32_t sum_gpu_pg = 0, sum_host_pg = 0;
    for (int32_t b = 0; b < prof_B; ++b) {
      sum_gpu_pg += engine.slot_gpu_kv_pages(b);
      sum_host_pg += engine.slot_host_kv_pages(b);
    }
    const double cold_pct = (sum_gpu_pg + sum_host_pg > 0)
                                ? (100.0 * static_cast<double>(sum_host_pg) /
                                   (sum_gpu_pg + sum_host_pg))
                                : 0.0;
    const double prefill_tps =
        (prefill_ms_sum > 0.0)
            ? (static_cast<double>(prof_B * prompt_ids.size()) * 1000.0 /
               prefill_ms_sum)
            : 0.0;
    const auto pc_prof = engine.prefix_cache_stats();
    std::printf("[DecodeProfile %s] ctx=%zu B=%d K=%d (T=%d) | Prefill=%.0f ms "
                "(%.0f tok/s) | KV=%d GPU+%d Host "
                "(%.1f%% Cold, prom=%llu) | %d steps in %.2f ms "
                "(avg=%.2f p50=%.2f p95=%.2f max=%.2f ms) | agg=%.1f tok/s | "
                "per_req=%.1f tok/s (TPOT=%.2f ms) | "
                "tok/step=%.2f (acc=%.1f%%)\n",
                decode_profile.c_str(), prompt_ids.size(), prof_B, prof_K,
                prof_B * (prof_K + 1), prefill_ms_sum, prefill_tps, sum_gpu_pg,
                sum_host_pg, cold_pct,
                static_cast<unsigned long long>(pc_prof.sparse_promote_pages),
                kSteps, wall_ms, ms_step, p50_ms, p95_ms, max_ms, agg_tps,
                agg_tps / prof_B, 1000.0 / (agg_tps / prof_B),
                static_cast<double>(tot_toks) / kSteps,
                tot_prop ? (100.0 * tot_acc / tot_prop) : 0.0);
    if (emit_ids) {
      std::printf("GENERATED_IDS:");
      for (size_t i = 0; i < slot0_gen.size(); ++i) {
        std::printf("%s%d", (i == 0) ? "" : ",", slot0_gen[i]);
      }
      std::printf("\n");
    }
  } else if (offload_bench) {
    // Deterministic real-token-range prompts A, B, C (each `offload_prefix_len`
    // tokens ending with `<|im_end|>\n` so a breakpoint saves right at
    // `offload_prefix_len`), plus `offload_suffix_len` suffix tokens on A!
    auto make_seq = [](int32_t base, int32_t len, int32_t suffix_len) {
      std::vector<int32_t> v(static_cast<size_t>(len + suffix_len));
      for (int32_t i = 0; i < len; ++i) {
        v[static_cast<size_t>(i)] = base + ((i * 7 + 13) % 8000);
      }
      if (len >= 2) {
        v[static_cast<size_t>(len - 2)] = 248046; // <|im_end|>
        v[static_cast<size_t>(len - 1)] = 198;    // '\n'
      }
      for (int32_t i = 0; i < suffix_len; ++i) {
        v[static_cast<size_t>(len + i)] = 20000 + ((i * 11 + 3) % 5000);
      }
      return v;
    };

    const auto seq_a = make_seq(1000, offload_prefix_len, offload_suffix_len);
    const auto seq_b = make_seq(30000, offload_prefix_len, 16);
    const auto seq_c = make_seq(60000, offload_prefix_len, 16);
    const auto &mp = engine.memory_plan();
    std::printf("\n=== Tier-2 Host KV Offload/Load Pipeline Benchmark ===\n"
                "Prefix=%d tok (%d pages, %.1f MiB/GPU) | Suffix=%d tok | "
                "DirectUVA=%d | Capped GPU Pool=%d pages | Host Pool=%d pages "
                "(%d snaps)\n",
                offload_prefix_len, (offload_prefix_len + 15) / 16,
                ((offload_prefix_len + 15) / 16) * 97328.0 / (1024.0 * 1024.0),
                offload_suffix_len, cfg.prefer_direct_uva_prefix_hit ? 1 : 0,
                mp.gpu_total_kv_pages, mp.host_prefix_kv_pages,
                mp.host_prefix_snapshots);

    auto run_prefill_and_release = [&](const std::vector<int32_t> &toks,
                                       int32_t &first_tok, Qwen4StepStats &ps,
                                       std::vector<int32_t> *dec_out = nullptr,
                                       double *al_out = nullptr) {
      int32_t sid = 0;
      auto r = engine.acquire_slot(sid);
      if (!r.is_ok()) {
        std::fprintf(stderr, "acquire_slot failed: %s\n", r.message.c_str());
        std::exit(1);
      }
      r = engine.prefill_multimodal(toks.data(),
                                    static_cast<int32_t>(toks.size()), {}, 0.0f,
                                    first_tok, &ps, sid);
      if (!r.is_ok()) {
        std::fprintf(stderr, "prefill failed: %s\n", r.message.c_str());
        std::exit(1);
      }
      if (dec_out != nullptr && engine.has_mtp()) {
        dec_out->clear();
        dec_out->push_back(first_tok);
        const int32_t k_test = engine.has_dflash2() ? 7 : 3;
        int32_t steps = 0;
        int32_t emitted = 0;
        while (static_cast<int32_t>(dec_out->size()) < 32 && steps < 16) {
          std::vector<int32_t> acc;
          Qwen4StepStats ds{};
          auto dr = engine.mtp_step(k_test, 0.0f, acc, &ds, sid);
          if (!dr.is_ok()) {
            std::fprintf(stderr, "offload mtp_step failed: %s\n",
                         dr.message.c_str());
            std::exit(1);
          }
          for (int32_t t : acc)
            dec_out->push_back(t);
          emitted += ds.tokens_emitted;
          ++steps;
          if (ds.hit_eos)
            break;
        }
        if (al_out != nullptr) {
          *al_out = steps > 0 ? static_cast<double>(emitted) / steps : 0.0;
        }
      }
      engine.release_slot(sid);
    };

    // Warmup 1 tiny request so CUDA context & allocator are warm before nsys!
    {
      std::vector<int32_t> warm(64, 1000);
      int32_t ft = -1;
      Qwen4StepStats ws;
      run_prefill_and_release(warm, ft, ws);
      engine.clear_prefix_cache();
    }

    // Start CUDA Profiler API capture region for clean nsys pipeline analysis!
    cudaProfilerStart();

    // 1. Cold Prefill A -> saves Prefix A checkpoint + triggers proactive D2H
    //    if enabled.
    int32_t tok_cold = -1;
    Qwen4StepStats ps_a_cold{};
    std::vector<int32_t> dec_cold, dec_gpu_hit, dec_host_hit;
    double al_cold = 0.0, al_gpu_hit = 0.0, al_host_hit = 0.0;
    const auto t_a0 = std::chrono::steady_clock::now();
    run_prefill_and_release(seq_a, tok_cold, ps_a_cold,
                            engine.has_dflash2() ? &dec_cold : nullptr,
                            engine.has_dflash2() ? &al_cold : nullptr);
    const double wall_a_cold = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - t_a0)
                                   .count();

    if (engine.has_dflash2()) {
      // 1b. Immediate Tier-1 GPU Hit on A to verify GPU-tier ring restore.
      int32_t tok_gpu = -1;
      Qwen4StepStats ps_gpu{};
      run_prefill_and_release(seq_a, tok_gpu, ps_gpu, &dec_gpu_hit,
                              &al_gpu_hit);
      size_t n_eq = 0;
      const size_t n_cmp = std::min(dec_cold.size(), dec_gpu_hit.size());
      for (size_t i = 0; i < n_cmp; ++i) {
        if (dec_cold[i] == dec_gpu_hit[i])
          ++n_eq;
      }
      std::printf("[1b] GPUHit A (DFlash2):   cached=%d | tok0=%d (match=%d) | "
                  "decode_eq=%zu/%zu | AL=%.2f (cold=%.2f)\n",
                  ps_gpu.cached_tokens, tok_gpu, (tok_gpu == tok_cold) ? 1 : 0,
                  n_eq, n_cmp, al_gpu_hit, al_cold);
    }

    // 2. Eviction Pressure: Prefill B then C -> evicts A's GPU snapshot & all
    //    pages D2H to Tier-2 Host RAM!
    int32_t tok_b = -1, tok_c = -1;
    Qwen4StepStats ps_b{}, ps_c{};
    const auto t_bc0 = std::chrono::steady_clock::now();
    run_prefill_and_release(seq_b, tok_b, ps_b);
    run_prefill_and_release(seq_c, tok_c, ps_c);
    const double wall_bc = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t_bc0)
                               .count();
    const auto st_after_evict = engine.prefix_cache_stats();

    // 3. Tier-2 Host Hit on A (Prefix A + Suffix): restores A from Host RAM +
    //    runs suffix prefill!
    int32_t tok_host_hit = -1;
    Qwen4StepStats ps_a_hit{};
    const auto t_hit0 = std::chrono::steady_clock::now();
    run_prefill_and_release(seq_a, tok_host_hit, ps_a_hit,
                            engine.has_dflash2() ? &dec_host_hit : nullptr,
                            engine.has_dflash2() ? &al_host_hit : nullptr);
    const double wall_a_hit = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_hit0)
                                  .count();
    const auto st_after_hit = engine.prefix_cache_stats();
    if (engine.has_dflash2()) {
      size_t n_eq = 0;
      const size_t n_cmp = std::min(dec_cold.size(), dec_host_hit.size());
      for (size_t i = 0; i < n_cmp; ++i) {
        if (dec_cold[i] == dec_host_hit[i])
          ++n_eq;
      }
      std::printf("[3b] HostHit A (DFlash2):  decode_eq=%zu/%zu | AL=%.2f "
                  "(cold=%.2f)\n",
                  n_eq, n_cmp, al_host_hit, al_cold);
    }

    // 4. Repeat Host Hit (evict with B again, then hit A a 2nd time for steady
    //    state comparison!)
    run_prefill_and_release(seq_b, tok_b, ps_b);
    run_prefill_and_release(seq_c, tok_c, ps_c);
    int32_t tok_host_hit2 = -1;
    Qwen4StepStats ps_a_hit2{};
    const auto t_hit2_0 = std::chrono::steady_clock::now();
    run_prefill_and_release(seq_a, tok_host_hit2, ps_a_hit2);
    const double wall_a_hit2 = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - t_hit2_0)
                                   .count();
    const auto st_final = engine.prefix_cache_stats();

    cudaProfilerStop();

    std::printf(
        "[1] Cold A (%zu tok):       wall=%.2f ms (prefill=%.2f ms, tok0=%d)\n"
        "[2] Evict B+C (D2H spill): wall=%.2f ms (B=%.2f ms, C=%.2f ms) | "
        "host_kv_pages=%d\n"
        "[3] HostHit A #1:          wall=%.2f ms (total=%.2f ms, restore=%.2f "
        "ms, suffix=%.2f ms) | cached=%d | host_hits=%llu | tok0=%d "
        "(match=%d)\n"
        "[4] HostHit A #2:          wall=%.2f ms (total=%.2f ms, restore=%.2f "
        "ms, suffix=%.2f ms) | cached=%d | host_hits=%llu | tok0=%d "
        "(match=%d)\n",
        seq_a.size(), wall_a_cold, ps_a_cold.elapsed_ms, tok_cold, wall_bc,
        ps_b.elapsed_ms, ps_c.elapsed_ms, st_after_evict.used_host_kv_pages,
        wall_a_hit, ps_a_hit.elapsed_ms, ps_a_hit.prefix_restore_ms,
        ps_a_hit.elapsed_ms - ps_a_hit.prefix_restore_ms,
        ps_a_hit.cached_tokens,
        static_cast<unsigned long long>(st_after_hit.host_hits), tok_host_hit,
        (tok_host_hit == tok_cold) ? 1 : 0, wall_a_hit2, ps_a_hit2.elapsed_ms,
        ps_a_hit2.prefix_restore_ms,
        ps_a_hit2.elapsed_ms - ps_a_hit2.prefix_restore_ms,
        ps_a_hit2.cached_tokens,
        static_cast<unsigned long long>(st_final.host_hits), tok_host_hit2,
        (tok_host_hit2 == tok_cold) ? 1 : 0);
  } else if (batch_sweep) {
    run_batch("B1-K0-Graph", 1, 0, true);
    run_batch("B1-K3-Graph", 1, 3, true);
    run_batch("B2-K0-Graph", 2, 0, true);
    run_batch("B2-K1-Graph", 2, 1, true);
    run_batch("B2-K2-Graph", 2, 2, true);
    run_batch("B2-K3-Eager", 2, 3, false);
    run_batch("B2-K3-Graph", 2, 3, true);
    run_batch("B3-K0-Graph", 3, 0, true);
    run_batch("B3-K1-Graph", 3, 1, true);
    run_batch("B4-K0-Eager", 4, 0, false);
    run_batch("B4-K0-Graph", 4, 0, true);
    run_batch("B4-K1-Eager", 4, 1, false);
    run_batch("B4-K1-Graph", 4, 1, true);
  } else if (batch_size > 1) {
    run_batch("BatchRun", batch_size, mtp_k, cfg.use_cuda_graph);
  } else if (sweep) {
    run_once("K=0 Eager", 0, false, false);
    run_once("K=0 Graph", 0, false, true);
    run_once("K=3 Eager", 3, false, false);
    run_once("K=3 Graph", 3, false, true);
    run_once("K=4 Graph", 4, false, true);
    run_once("K=5 Graph", 5, false, true);
    run_once("K=5 FP32-GDN", 5, true, true);
    run_once("K=7 Graph", 7, false, true);
  } else if (ab_verify) {
    auto g0 = run_once("Decode K=0", 0, false, cfg.use_cuda_graph);
    auto g_bf16 = run_once("MTP BF16-GDN", mtp_k, false, cfg.use_cuda_graph);
    auto g_fp32 = run_once("MTP FP32-GDN", mtp_k, true, cfg.use_cuda_graph);
    size_t n_cmp = std::min({g0.size(), g_bf16.size(), g_fp32.size()});
    size_t match_bf16 = 0, match_fp32 = 0;
    for (size_t i = 0; i < n_cmp; ++i) {
      if (g0[i] == g_bf16[i])
        ++match_bf16;
      if (g0[i] == g_fp32[i])
        ++match_fp32;
    }
    std::printf("Token-level exact match vs K=0 (%zu toks): BF16-GDN=%zu/%zu, "
                "FP32-GDN=%zu/%zu\n",
                n_cmp, match_bf16, n_cmp, match_fp32, n_cmp);
  } else {
    run_once("Run", mtp_k, cfg.force_fp32_gdn_verify, cfg.use_cuda_graph);
  }

  return 0;
}
