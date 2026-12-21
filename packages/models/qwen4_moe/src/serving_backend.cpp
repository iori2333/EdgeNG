#include "edgeng/models/qwen4_moe/runner.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "edgeng/common/host_utils.h"
#include "edgeng/spi/model_runner.h"

namespace edgeng::models::qwen4_moe {

namespace {

constexpr int32_t kMaxBatchSlots = 4;

class Qwen4ServingBackend final : public IServingBackend {
public:
  Status init(const ServingEngineConfig &cfg) override {
    Qwen4EngineConfig qcfg;
    qcfg.model_dir = cfg.model_dir;
    qcfg.device_ids = cfg.device_ids;
    qcfg.max_seq_len = cfg.max_seq_len;
    qcfg.max_batch_slots = std::clamp(cfg.max_batch_size, 1, kMaxBatchSlots);
    qcfg.max_mtp_k = cfg.max_mtp_k;
    qcfg.max_vram_bytes = cfg.max_vram_bytes;
    qcfg.max_vram_bytes_per_gpu = cfg.max_vram_bytes_per_gpu;
    qcfg.gpu_memory_utilization = cfg.gpu_memory_utilization;
    qcfg.host_kv_cache_bytes = cfg.host_kv_cache_bytes;
    qcfg.use_cuda_graph = cfg.use_cuda_graph;
    qcfg.enable_mtp = cfg.enable_mtp;
    qcfg.enable_vision = cfg.enable_vision;
    qcfg.enable_prefix_cache = cfg.enable_prefix_cache;
    qcfg.parallel_plan = cfg.parallel_plan;

    // Strictly parse & validate Qwen4-specific plugin options.
    for (const auto &[k, v] : cfg.model_options) {
      if (k == "prefault_host_tables") {
        bool b = true;
        if (!parse_bool_string(v, b)) {
          return Status::error(-1, "Invalid boolean for qwen4 option "
                                   "'prefault_host_tables': " +
                                       v);
        }
        qcfg.prefault_host_tables = b;
      } else if (k == "force_fp32_gdn_verify") {
        bool b = false;
        if (!parse_bool_string(v, b)) {
          return Status::error(-1, "Invalid boolean for qwen4 option "
                                   "'force_fp32_gdn_verify': " +
                                       v);
        }
        qcfg.force_fp32_gdn_verify = b;
      } else if (k == "force_host_shm") {
        bool b = false;
        if (!parse_bool_string(v, b)) {
          return Status::error(-1, "Invalid boolean for qwen4 option "
                                   "'force_host_shm': " +
                                       v);
        }
        qcfg.force_host_shm = b;
      } else if (k == "mtp_pos_offset") {
        try {
          qcfg.mtp_pos_offset = std::stoi(v);
        } catch (...) {
          return Status::error(-1, "Invalid integer for qwen4 option "
                                   "'mtp_pos_offset': " +
                                       v);
        }
      } else if (k == "gpu_snapshots") {
        try {
          const int32_t n = std::stoi(v);
          if (n < 0)
            throw std::invalid_argument("negative");
          qcfg.prefix_cache_gpu_entries = n;
        } catch (...) {
          return Status::error(-1,
                               "Invalid non-negative integer for qwen4 option "
                               "'gpu_snapshots': " +
                                   v);
        }
      } else if (k == "draft_model_dir") {
        qcfg.draft_model_dir = v;
      } else if (k == "dflash_bf16") {
        bool b = false;
        if (!parse_bool_string(v, b)) {
          return Status::error(-1, "Invalid boolean for qwen4 option "
                                   "'dflash_bf16': " +
                                       v);
        }
        qcfg.dflash2_bf16_backbone = b;
      } else if (k == "dflash_w8a8_head") {
        bool b = false;
        if (!parse_bool_string(v, b)) {
          return Status::error(-1, "Invalid boolean for qwen4 option "
                                   "'dflash_w8a8_head': " +
                                       v);
        }
        qcfg.dflash2_int4_lm_head = !b;
      } else {
        return Status::error(-1, "Unknown qwen4_moe model_option: '" + k + "'");
      }
    }

    default_mtp_k_ = cfg.enable_mtp ? cfg.max_mtp_k : 0;
    return engine_.init(qcfg);
  }

  Status warmup() override { return engine_.warmup(default_mtp_k_); }

  int32_t max_batch_size() const override { return engine_.max_batch_slots(); }

  Status acquire_slot(int32_t &slot_id_out) override {
    return engine_.acquire_slot(slot_id_out);
  }

  void release_slot(int32_t slot_id) override {
    (void)engine_.release_slot(slot_id);
  }

  Status reset_sequence() override {
    return engine_.has_prefix_cache() ? engine_.prepare_next_request_lazy(0)
                                      : engine_.reset_sequence(0);
  }

  Status prefill(const std::vector<int32_t> &prompt_ids,
                 const std::vector<OwnedImageInput> &images, float temperature,
                 uint64_t seed, BackendStepOutput &out) override {
    return prefill_slot(0, prompt_ids, images, temperature, seed, out);
  }

  Status prefill_slot(int32_t slot_id, const std::vector<int32_t> &prompt_ids,
                      const std::vector<OwnedImageInput> &images,
                      float temperature, uint64_t seed, BackendStepOutput &out,
                      float top_p = 1.0f, int32_t top_k = 0) override {
    if (seed != 0)
      engine_.set_rng_seed(seed);
    int32_t first_tok = -1;
    Qwen4StepStats stats;
    auto st = engine_.prefill_multimodal(
        prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), images,
        temperature, first_tok, &stats, slot_id, top_p, top_k);
    if (!st.is_ok())
      return st;
    out.token_ids = {first_tok};
    out.cached_tokens = stats.cached_tokens;
    out.draft_proposed = 0;
    out.draft_accepted = 0;
    out.hit_eos = stats.hit_eos;
    out.elapsed_ms = stats.elapsed_ms;
    return Status::ok();
  }

  bool supports_chunked_prefill() const override { return true; }

  Status begin_prefill_slot(int32_t slot_id,
                            const std::vector<int32_t> &prompt_ids,
                            const std::vector<OwnedImageInput> &images,
                            float temperature, uint64_t seed,
                            float top_p = 1.0f, int32_t top_k = 0) override {
    if (seed != 0)
      engine_.set_rng_seed(seed);
    return engine_.begin_prefill_multimodal(
        prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), images,
        temperature, slot_id, top_p, top_k);
  }

  Status step_prefill_slot(int32_t slot_id, int32_t max_chunks, bool &done_out,
                           BackendStepOutput &out) override {
    int32_t first_tok = -1;
    Qwen4StepStats stats;
    auto st = engine_.step_prefill_chunk(slot_id, max_chunks, done_out,
                                         first_tok, &stats);
    if (!st.is_ok())
      return st;
    out = BackendStepOutput{};
    out.cached_tokens = stats.cached_tokens;
    out.elapsed_ms = stats.elapsed_ms;
    if (done_out) {
      out.token_ids = {first_tok};
      out.hit_eos = stats.hit_eos;
    }
    return Status::ok();
  }

  Status step(int32_t mtp_k, float temperature,
              BackendStepOutput &out) override {
    std::vector<BackendStepOutput> outs;
    auto st =
        engine_.step_batch({BatchedStepItem{0, temperature, mtp_k}}, outs);
    if (st.is_ok() && !outs.empty())
      out = std::move(outs[0]);
    return st;
  }

  Status step_batch(const std::vector<BatchedStepItem> &items,
                    std::vector<BackendStepOutput> &outs) override {
    return engine_.step_batch(items, outs);
  }

  Status force_tokens(const std::vector<int32_t> &tokens, float temperature,
                      BackendStepOutput &out) override {
    return force_tokens_slot(0, tokens, temperature, out);
  }

  Status force_tokens_slot(int32_t slot_id, const std::vector<int32_t> &tokens,
                           float temperature, BackendStepOutput &out,
                           float top_p = 1.0f, int32_t top_k = 0) override {
    int32_t next_tok = -1;
    auto st = engine_.force_tokens(tokens, temperature, next_tok, slot_id,
                                   top_p, top_k);
    if (!st.is_ok())
      return st;
    out.token_ids = {next_tok};
    out.hit_eos = (next_tok == eos_token_id());
    return Status::ok();
  }

  int32_t eos_token_id() const override {
    return engine_.model_config().eos_token_id;
  }
  int32_t think_open_token_id() const override { return 248068; }
  int32_t think_close_token_id() const override { return 248069; }
  int32_t default_mtp_k() const override {
    return engine_.has_mtp() ? default_mtp_k_ : 0;
  }
  int32_t max_mtp_k_for_batch(int32_t batch_size) const override {
    if (engine_.has_dflash2()) {
      return (batch_size <= 1) ? 7 : ((batch_size == 2) ? 3 : 1);
    }
    return (batch_size <= 1) ? 7 : ((batch_size == 2) ? 2 : 1);
  }
  bool has_mtp() const override { return engine_.has_mtp(); }
  bool has_vision() const override { return engine_.has_vision(); }
  bool has_prefix_cache() const override { return engine_.has_prefix_cache(); }
  size_t weight_bytes(int rank) const override {
    return engine_.weight_bytes_used(rank) +
           engine_.vision_weight_bytes_used(rank);
  }
  int32_t effective_max_seq_len() const override {
    return engine_.memory_plan().effective_max_seq_len;
  }
  size_t kv_pool_gpu_bytes() const override {
    return engine_.memory_plan().gpu_kv_pool_bytes_per_rank;
  }
  int32_t kv_pool_gpu_pages() const override {
    return engine_.memory_plan().gpu_total_kv_pages;
  }
  int32_t kv_pool_gpu_tokens() const override {
    return kv_pool_gpu_pages() * kernels::sm86::kKvPageSize;
  }
  size_t kv_pool_host_bytes() const override {
    return engine_.memory_plan().host_kv_pool_bytes_total;
  }
  int32_t kv_pool_host_entries() const override {
    return engine_.memory_plan().host_prefix_snapshots;
  }
  int32_t kv_pool_host_pages() const override {
    return engine_.memory_plan().host_prefix_kv_pages;
  }
  int32_t available_kv_pages() const override {
    return engine_.available_kv_pages();
  }
  std::string parallel_plan_summary() const override {
    return engine_.parallel_plan_summary();
  }

private:
  Qwen4DualGpuEngine engine_;
  int32_t default_mtp_k_ = 3;
};

class Qwen4ModelRunnerSpi final : public IModelRunner {
public:
  std::string model_type() const override { return "qwen4_moe"; }

  MemoryFootprint estimate_memory(int /*rank*/,
                                  const ModelLoadConfig &cfg) const override {
    MemoryFootprint fp;
    // Plan B per-GPU footprint on TP2+EP2: ~10.96 GB weights, ~0.65 GB scratch.
    fp.weight_bytes = (cfg.world_size >= 2) ? (11ULL * 1024 * 1024 * 1024)
                                            : (21ULL * 1024 * 1024 * 1024);
    fp.scratch_bytes = 768ULL * 1024 * 1024;
    // 10 main + 1 MTP full-attn layers, H_kv_l=1, D=256, K+V INT8 + scales.
    fp.kv_bytes_per_token = 11ULL * (2 * 256 + 8);
    // 30 GDN layers x 16 heads x 128x128 FP32 + conv states.
    fp.recurrent_bytes_per_seq = 32ULL * 1024 * 1024;
    return fp;
  }

  Status load_weights(int /*rank*/, const ModelLoadConfig &cfg,
                      StaticArena & /*weight_arena*/) override {
    cfg_ = cfg;
    return Status::ok();
  }

  Status bind_runtime(int /*rank*/, StaticArena & /*scratch_arena*/,
                      ICommunicator & /*comm*/) override {
    return Status::ok();
  }

  Status forward_step(int /*rank*/, const StepPlan & /*plan*/,
                      cudaStream_t /*stream*/) override {
    return Status::ok();
  }

private:
  ModelLoadConfig cfg_;
};

struct Qwen4ModelRegistrar {
  Qwen4ModelRegistrar() { register_qwen4_moe_model(); }
};

static Qwen4ModelRegistrar g_qwen4_model_registrar;

} // namespace

void register_qwen4_moe_model() {
  ModelFactoryRegistry::instance().register_model(
      "qwen4_moe",
      [](const ModelLoadConfig & /*cfg*/, std::unique_ptr<IModelRunner> &out) {
        out = std::make_unique<Qwen4ModelRunnerSpi>();
        return Status::ok();
      });
  ServingBackendRegistry::instance().register_backend(
      "qwen4_moe", [](std::unique_ptr<IServingBackend> &out) {
        out = std::make_unique<Qwen4ServingBackend>();
        return Status::ok();
      });
}

} // namespace edgeng::models::qwen4_moe
