#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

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
      "  --prompt-ids <csv>      Comma-separated input token IDs\n"
      "  --prefill-len <N>       Synthetic prefill length if no --prompt-ids\n"
      "  --max-tokens <N>        Tokens to generate (default: 64)\n"
      "  --mtp-k <K>             MTP draft steps (0=off, 1..7, default: 5)\n"
      "  --temperature <T>       Sampling temp (0=greedy, default: 0.0)\n"
      "  --fp32-gdn-verify       Force FP32 GDN recurrence in Verify (A/B)\n"
      "  --cuda-graph            Enable piecewise CUDA Graph capture\n"
      "  --mtp-pos-offset <off>  MTP RoPE position offset (default: 0)\n"
      "  --max-seq-len <N>       Max KV cache capacity (default: 32768)\n"
      "  --no-prefault           Skip PLE/embed host page-cache prefault\n"
      "  --emit-ids              Print generated token IDs as CSV\n"
      "  --ab-verify             Run BF16 vs FP32 GDN Verify A/B comparison\n"
      "  --sweep                 Sweep K=0,3,4,5,7 (eager & CUDA graph) in 1 "
      "load\n"
      "  --batch-size <B>        Run batched decode (B=1..4) via step_batch\n"
      "  --batch-sweep           Sweep B=1..4 x K=0..3 (eager vs CUDA graph)\n",
      prog);
}

} // namespace

int main(int argc, char **argv) {
  Qwen4EngineConfig cfg;
  cfg.model_dir =
      "/data/models/huggingface/hub/models--nvidia--Qwen4-35B-A3B-NVFP4/"
      "snapshots/3f0746aa3aadf3faeb526d415e8c502c485ea3b7";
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
  bool emit_ids = false;
  bool ab_verify = false;
  bool sweep = false;
  bool batch_sweep = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model-dir" && i + 1 < argc) {
      cfg.model_dir = argv[++i];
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
    } else if (arg == "--fp32-gdn-verify") {
      cfg.force_fp32_gdn_verify = true;
    } else if (arg == "--cuda-graph") {
      cfg.use_cuda_graph = true;
    } else if (arg == "--mtp-pos-offset" && i + 1 < argc) {
      cfg.mtp_pos_offset = std::stoi(argv[++i]);
    } else if (arg == "--max-seq-len" && i + 1 < argc) {
      cfg.max_seq_len = std::stoi(argv[++i]);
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
    } else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    }
  }

  if (prompt_ids.empty()) {
    prompt_ids.resize(static_cast<size_t>(synth_prefill_len));
    for (int32_t i = 0; i < synth_prefill_len; ++i) {
      prompt_ids[static_cast<size_t>(i)] = 1000 + (i % 5000);
    }
  }

  cfg.max_batch_slots = batch_sweep ? 4 : std::clamp(batch_size, 1, 4);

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
                         first_tok, &pstats);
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
        rst = engine.decode_step(temperature, nt, &sstats);
        if (!rst.is_ok()) {
          std::fprintf(stderr, "decode_step failed: %s\n", rst.message.c_str());
          std::exit(1);
        }
        gen.push_back(nt);
      } else {
        rst = engine.mtp_step(k_steps, temperature, gen, &sstats);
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

    std::printf(
        "[%s] Prefill(%zu toks): %.2f ms (%.1f tok/s) | "
        "Decode(%d toks in %d steps, K=%d, fp32_gdn=%d, graph=%d): "
        "%.2f ms/step -> %.1f tok/s | mean_tok/step=%.2f (draft_acc=%.1f%%)\n"
        "  breakdown/step: draft=%.2f ms, ple_host=%.2f ms, verify=%.2f ms, "
        "catchup=%.2f ms",
        label, prompt_ids.size(), pstats.elapsed_ms, prefill_tps, dec_toks,
        steps, k_steps, fp32_verify ? 1 : 0, use_graph ? 1 : 0, ms_per_step,
        decode_tps, mean_accept_len, draft_acc_rate,
        steps ? sum_draft_ms / steps : 0.0, steps ? sum_ple_ms / steps : 0.0,
        steps ? sum_verify_ms / steps : 0.0,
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
                                      {}, temperature, first_tok, &ps, b);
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
      items.push_back(BatchedStepItem{b, temperature, k_steps});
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
    std::printf("[%s] B=%d K=%d T=%d graph=%d (ctx=%zu): %.2f ms/step | "
                "agg=%.1f tok/s | per_req=%.1f tok/s (TPOT=%.2f ms) | "
                "tok/step=%.2f (acc=%.1f%%)\n",
                label, B, k_steps, B * (k_steps + 1), use_graph ? 1 : 0,
                prompt_ids.size(), ms_step, agg_tps, per_req_tps,
                per_req_tps > 0.0 ? (1000.0 / per_req_tps) : 0.0,
                steps ? (static_cast<double>(total_toks) / steps) : 0.0,
                acc_pct);
  };

  if (batch_sweep) {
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
