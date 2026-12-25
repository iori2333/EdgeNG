#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#include "edgeng/common/host_utils.h"
#include "edgeng/models/qwen3_5/runner.h"

namespace {

std::vector<int32_t> parse_csv_ids(const std::string &s) {
  std::vector<int32_t> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) {
      out.push_back(std::stoi(item));
    }
  }
  return out;
}

} // namespace

int main(int argc, char **argv) {
  using namespace edgeng;
  using namespace edgeng::models::qwen3_5;

  std::string model_dir = resolve_cached_hf_snapshot(
      "RadixArk/Qwen3.8-27B-NVFP4", "EDGENG_QWEN3_5_MODEL_DIR");
  std::vector<int32_t> devices = {0, 1};
  std::vector<int32_t> prompt_ids;
  int32_t prefill_len = 64;
  int32_t max_tokens = 64;
  int32_t mtp_k = 0;
  int32_t batch_size = 1;
  float temperature = 0.0f;
  bool use_cuda_graph = true;
  bool emit_ids = false;
  bool ab_verify = false;
  bool force_host_shm = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model-dir" && i + 1 < argc) {
      model_dir = argv[++i];
    } else if (arg == "--devices" && i + 1 < argc) {
      devices = parse_csv_ids(argv[++i]);
    } else if (arg == "--prompt-ids" && i + 1 < argc) {
      prompt_ids = parse_csv_ids(argv[++i]);
    } else if (arg == "--prefill-len" && i + 1 < argc) {
      prefill_len = std::stoi(argv[++i]);
    } else if (arg == "--max-tokens" && i + 1 < argc) {
      max_tokens = std::stoi(argv[++i]);
    } else if (arg == "--mtp-k" && i + 1 < argc) {
      mtp_k = std::stoi(argv[++i]);
    } else if (arg == "--batch-size" && i + 1 < argc) {
      batch_size = std::stoi(argv[++i]);
    } else if (arg == "--temperature" && i + 1 < argc) {
      temperature = std::stof(argv[++i]);
    } else if (arg == "--no-cuda-graph") {
      use_cuda_graph = false;
    } else if (arg == "--cuda-graph") {
      use_cuda_graph = true;
    } else if (arg == "--emit-ids") {
      emit_ids = true;
    } else if (arg == "--ab-verify") {
      ab_verify = true;
    } else if (arg == "--force-host-shm") {
      force_host_shm = true;
    }
  }

  if (model_dir.empty()) {
    std::fprintf(stderr, "Model dir not found. Pass --model-dir or set "
                         "EDGENG_QWEN3_5_MODEL_DIR / HF_HOME.\n");
    return 1;
  }
  if (prompt_ids.empty()) {
    prompt_ids.resize(static_cast<size_t>(prefill_len));
    for (int32_t i = 0; i < prefill_len; ++i) {
      prompt_ids[static_cast<size_t>(i)] = 100 + (i % 1000);
    }
  }

  Qwen35EngineConfig ecfg{};
  ecfg.model_dir = model_dir;
  ecfg.device_ids = devices;
  ecfg.max_batch_slots = std::max(batch_size, 1);
  ecfg.max_mtp_k = std::max(mtp_k, ab_verify ? 3 : 0);
  ecfg.enable_mtp = (ecfg.max_mtp_k > 0);
  ecfg.use_cuda_graph = use_cuda_graph;
  ecfg.force_host_shm = force_host_shm;

  const auto t_load0 = std::chrono::steady_clock::now();
  Qwen35Engine engine;
  auto st = engine.init(ecfg);
  if (!st.is_ok()) {
    std::fprintf(stderr, "Engine init failed: %s\n", st.message.c_str());
    return 1;
  }
  const auto t_load1 = std::chrono::steady_clock::now();
  const double load_s =
      std::chrono::duration<double>(t_load1 - t_load0).count();

  std::printf("=== Qwen3.5 E2E Benchmark ===\n");
  std::printf("Model:    %s\n", model_dir.c_str());
  std::printf("Plan:     %s | comm=%s | load=%.2fs | has_mtp=%d | graph=%d\n",
              engine.parallel_plan_summary().c_str(),
              engine.comm_backend_name().c_str(), load_s,
              engine.has_mtp() ? 1 : 0, use_cuda_graph ? 1 : 0);
  for (size_t r = 0; r < devices.size(); ++r) {
    std::printf(
        "  GPU%d: weights=%.2f GiB, scratch=%.2f MiB\n", devices[r],
        static_cast<double>(engine.rank_weight_bytes(static_cast<int32_t>(r))) /
            (1024.0 * 1024.0 * 1024.0),
        static_cast<double>(
            engine.rank_scratch_bytes(static_cast<int32_t>(r))) /
            (1024.0 * 1024.0));
  }
  const auto &mp = engine.memory_plan();
  std::printf("  KV Pool: %.2f GiB/GPU (%d pages, max_seq=%d)\n",
              static_cast<double>(mp.per_gpu_kv_pool_bytes) /
                  (1024.0 * 1024.0 * 1024.0),
              mp.gpu_total_kv_pages, mp.effective_max_seq_len);

  st = engine.warmup();
  if (!st.is_ok()) {
    std::fprintf(stderr, "Warmup failed: %s\n", st.message.c_str());
    return 1;
  }

  auto run_single = [&](int32_t k_run, std::vector<int32_t> &gen_out) -> bool {
    int32_t slot = -1;
    if (!engine.acquire_slot(slot).is_ok())
      return false;

    int32_t first_tok = -1;
    Qwen35PrefillMetrics pm{};
    auto pst = engine.prefill(slot, prompt_ids.data(),
                              static_cast<int32_t>(prompt_ids.size()),
                              first_tok, &pm, temperature, 1.0f, 0);
    if (!pst.is_ok()) {
      std::fprintf(stderr, "Prefill failed: %s\n", pst.message.c_str());
      return false;
    }
    gen_out.clear();
    gen_out.push_back(first_tok);

    int32_t total_steps = 0;
    int32_t total_draft_prop = 0;
    int32_t total_draft_acc = 0;
    double total_dec_ms = 0.0;

    while (static_cast<int32_t>(gen_out.size()) < max_tokens) {
      std::vector<int32_t> step_toks;
      Qwen35StepMetrics sm{};
      auto dst =
          engine.step_decode(slot, k_run, step_toks, &sm, temperature, 1.0f, 0);
      if (!dst.is_ok()) {
        std::fprintf(stderr, "step_decode failed: %s\n", dst.message.c_str());
        return false;
      }
      total_steps++;
      total_draft_prop += sm.num_draft_proposed;
      total_draft_acc += std::max<int32_t>(0, sm.num_tokens_accepted - 1);
      total_dec_ms += sm.step_ms;
      for (int32_t tok : step_toks) {
        gen_out.push_back(tok);
        if (static_cast<int32_t>(gen_out.size()) >= max_tokens)
          break;
      }
    }

    const int32_t dec_tokens = static_cast<int32_t>(gen_out.size()) - 1;
    const double tps =
        (total_dec_ms > 0.0) ? (dec_tokens * 1000.0 / total_dec_ms) : 0.0;
    const double ms_per_step =
        (total_steps > 0) ? (total_dec_ms / total_steps) : 0.0;
    const double acc_rate =
        (total_draft_prop > 0)
            ? (100.0 * static_cast<double>(total_draft_acc) / total_draft_prop)
            : 0.0;
    const double mean_tok_per_step =
        (total_steps > 0) ? (static_cast<double>(dec_tokens) / total_steps)
                          : 0.0;
    std::printf(
        "[K=%d] Prefill %zu tok in %.2f ms (%.1f tok/s) | Decode %d tok in %d "
        "steps (%.2f ms/step, %.2f tok/step, acc=%.1f%%) -> %.1f tok/s\n",
        k_run, prompt_ids.size(), pm.prefill_ms,
        prompt_ids.size() * 1000.0 / std::max(pm.prefill_ms, 1e-6), dec_tokens,
        total_steps, ms_per_step, mean_tok_per_step, acc_rate, tps);

    if (emit_ids) {
      std::printf("GENERATED_IDS(K=%d):", k_run);
      for (size_t i = 0; i < gen_out.size(); ++i) {
        std::printf("%s%d", (i == 0 ? " " : ","), gen_out[i]);
      }
      std::printf("\n");
    }

    engine.release_slot(slot);
    return true;
  };

  if (ab_verify) {
    std::vector<int32_t> ids_k0, ids_km;
    const int32_t k_test = (mtp_k > 0) ? mtp_k : 3;
    if (!run_single(0, ids_k0))
      return 1;
    if (!run_single(k_test, ids_km))
      return 1;
    int32_t mismatches = 0;
    const size_t n = std::min(ids_k0.size(), ids_km.size());
    for (size_t i = 0; i < n; ++i) {
      if (ids_k0[i] != ids_km[i]) {
        if (mismatches < 5) {
          std::fprintf(stderr, "AB mismatch at tok %zu: K=0=%d vs K=%d=%d\n", i,
                       ids_k0[i], k_test, ids_km[i]);
        }
        mismatches++;
      }
    }
    if (mismatches > 0) {
      std::fprintf(stderr, "FAIL: AB verification found %d/%zu mismatches!\n",
                   mismatches, n);
      return 1;
    }
    std::printf(
        "[PASS] AB verify: K=0 vs K=%d bit-exact match (%zu/%zu tokens)\n",
        k_test, n, n);
    return 0;
  }

  if (batch_size == 1) {
    std::vector<int32_t> gen;
    return run_single(mtp_k, gen) ? 0 : 1;
  }

  // Batched B > 1 benchmark.
  std::vector<int32_t> sids(static_cast<size_t>(batch_size));
  for (int32_t b = 0; b < batch_size; ++b) {
    if (!engine.acquire_slot(sids[static_cast<size_t>(b)]).is_ok())
      return 1;
    int32_t first_tok = -1;
    auto pst = engine.prefill(sids[static_cast<size_t>(b)], prompt_ids.data(),
                              static_cast<int32_t>(prompt_ids.size()),
                              first_tok, nullptr, temperature, 1.0f, 0);
    if (!pst.is_ok())
      return 1;
  }
  std::vector<float> temps(static_cast<size_t>(batch_size), temperature);
  std::vector<float> top_ps(static_cast<size_t>(batch_size), 1.0f);
  std::vector<int32_t> top_ks(static_cast<size_t>(batch_size), 0);
  std::vector<std::vector<int32_t>> acc(static_cast<size_t>(batch_size));
  std::vector<int32_t> props(static_cast<size_t>(batch_size), 0);
  int32_t total_gen = 0;
  double total_ms = 0.0;
  const int32_t steps = max_tokens;
  for (int32_t s = 0; s < steps; ++s) {
    double ms = 0.0;
    auto bst = engine.step_batch(sids.data(), batch_size, mtp_k, temps.data(),
                                 top_ps.data(), top_ks.data(), acc.data(),
                                 props.data(), &ms);
    if (!bst.is_ok()) {
      std::fprintf(stderr, "step_batch failed: %s\n", bst.message.c_str());
      return 1;
    }
    total_ms += ms;
    for (int32_t b = 0; b < batch_size; ++b) {
      total_gen += static_cast<int32_t>(acc[static_cast<size_t>(b)].size());
    }
  }
  std::printf("[Batch B=%d K=%d] %d steps -> %d total tokens in %.2f ms "
              "(%.2f ms/step, agg %.1f tok/s, per-user %.1f tok/s)\n",
              batch_size, mtp_k, steps, total_gen, total_ms, total_ms / steps,
              total_gen * 1000.0 / total_ms,
              (total_gen * 1000.0 / total_ms) / batch_size);
  for (int32_t sid : sids) {
    engine.release_slot(sid);
  }
  return 0;
}
