#include "edgeng/models/qwen3_5/runner.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "edgeng/common/host_utils.h"
#include "edgeng/spi/model_runner.h"

namespace edgeng::models::qwen3_5 {

namespace {

constexpr int32_t kMaxBatchSlots = 4;
constexpr int32_t kPageSize = 16;

class Qwen35ServingBackend final : public IServingBackend {
public:
  Status init(const ServingEngineConfig &cfg) override {
    Qwen35EngineConfig qcfg;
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

    for (const auto &[k, v] : cfg.model_options) {
      if (k == "force_fp32_gdn_verify") {
        bool b = false;
        if (!parse_bool_string(v, b)) {
          return Status::error(-1, "Invalid boolean for qwen3_5 option "
                                   "'force_fp32_gdn_verify': " +
                                       v);
        }
        qcfg.force_fp32_gdn_verify = b;
      } else if (k == "force_host_shm") {
        bool b = false;
        if (!parse_bool_string(v, b)) {
          return Status::error(-1, "Invalid boolean for qwen3_5 option "
                                   "'force_host_shm': " +
                                       v);
        }
        qcfg.force_host_shm = b;
      } else if (k == "gpu_snapshots") {
        try {
          const int32_t n = std::stoi(v);
          if (n < 0)
            throw std::invalid_argument("negative");
          qcfg.prefix_cache_gpu_entries = n;
        } catch (...) {
          return Status::error(
              -1, "Invalid non-negative integer for qwen3_5 option "
                  "'gpu_snapshots': " +
                      v);
        }
      } else {
        return Status::error(-1, "Unknown qwen3_5 model_option: '" + k + "'");
      }
    }

    default_mtp_k_ = cfg.enable_mtp ? cfg.max_mtp_k : 0;
    return engine_.init(qcfg);
  }

  Status warmup() override { return engine_.warmup(); }

  int32_t max_batch_size() const override { return engine_.max_batch_slots(); }

  Status acquire_slot(int32_t &slot_id_out) override {
    return engine_.acquire_slot(slot_id_out);
  }

  void release_slot(int32_t slot_id) override { engine_.release_slot(slot_id); }

  Status reset_sequence() override {
    engine_.reset_slot(0);
    return Status::ok();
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
    Qwen35PrefillMetrics metrics{};
    EDGENG_TRY(engine_.prefill_multimodal(
        slot_id, prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()),
        images, first_tok, &metrics, temperature, top_p, top_k));
    out = BackendStepOutput{};
    out.token_ids = {first_tok};
    out.cached_tokens = metrics.cached_tokens;
    out.hit_eos = (first_tok == eos_token_id());
    out.elapsed_ms = metrics.prefill_ms;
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
        slot_id, prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()),
        images, temperature, top_p, top_k);
  }

  Status step_prefill_slot(int32_t slot_id, int32_t max_chunks, bool &done_out,
                           BackendStepOutput &out) override {
    int32_t first_tok = -1;
    Qwen35PrefillMetrics metrics{};
    EDGENG_TRY(engine_.step_prefill_chunk(slot_id, max_chunks, done_out,
                                          first_tok, &metrics));
    out = BackendStepOutput{};
    out.cached_tokens = metrics.cached_tokens;
    out.elapsed_ms = metrics.prefill_ms;
    if (done_out) {
      out.token_ids = {first_tok};
      out.hit_eos = (first_tok == eos_token_id());
    }
    return Status::ok();
  }

  Status step(int32_t mtp_k, float temperature,
              BackendStepOutput &out) override {
    std::vector<int32_t> acc;
    Qwen35StepMetrics m{};
    EDGENG_TRY(engine_.step_decode(0, mtp_k, acc, &m, temperature, 1.0f, 0));
    out = BackendStepOutput{};
    out.token_ids = std::move(acc);
    out.draft_proposed = m.num_draft_proposed;
    out.draft_accepted = std::max<int32_t>(0, m.num_tokens_accepted - 1);
    out.hit_eos =
        !out.token_ids.empty() && (out.token_ids.back() == eos_token_id());
    out.elapsed_ms = m.step_ms;
    return Status::ok();
  }

  Status step_batch(const std::vector<BatchedStepItem> &items,
                    std::vector<BackendStepOutput> &outs) override {
    const int32_t n = static_cast<int32_t>(items.size());
    outs.resize(static_cast<size_t>(n));
    if (n == 0)
      return Status::ok();
    std::vector<int32_t> sids(static_cast<size_t>(n));
    std::vector<float> temps(static_cast<size_t>(n));
    std::vector<float> top_ps(static_cast<size_t>(n));
    std::vector<int32_t> top_ks(static_cast<size_t>(n));
    int32_t min_k = items[0].mtp_k;
    for (int32_t i = 0; i < n; ++i) {
      sids[i] = items[i].slot_id;
      temps[i] = items[i].temperature;
      top_ps[i] = items[i].top_p;
      top_ks[i] = items[i].top_k;
      min_k = std::min(min_k, items[i].mtp_k);
    }
    std::vector<std::vector<int32_t>> acc(static_cast<size_t>(n));
    std::vector<int32_t> props(static_cast<size_t>(n), 0);
    double step_ms = 0.0;
    EDGENG_TRY(engine_.step_batch(sids.data(), n, min_k, temps.data(),
                                  top_ps.data(), top_ks.data(), acc.data(),
                                  props.data(), &step_ms));
    for (int32_t i = 0; i < n; ++i) {
      auto &o = outs[static_cast<size_t>(i)];
      o = BackendStepOutput{};
      o.token_ids = std::move(acc[static_cast<size_t>(i)]);
      o.draft_proposed = props[static_cast<size_t>(i)];
      o.draft_accepted =
          std::max<int32_t>(0, static_cast<int32_t>(o.token_ids.size()) - 1);
      o.hit_eos =
          !o.token_ids.empty() && (o.token_ids.back() == eos_token_id());
      o.elapsed_ms = step_ms;
    }
    return Status::ok();
  }

  Status force_tokens(const std::vector<int32_t> &tokens, float temperature,
                      BackendStepOutput &out) override {
    return force_tokens_slot(0, tokens, temperature, out);
  }

  Status force_tokens_slot(int32_t slot_id, const std::vector<int32_t> &tokens,
                           float /*temperature*/, BackendStepOutput &out,
                           float /*top_p*/ = 1.0f,
                           int32_t /*top_k*/ = 0) override {
    EDGENG_TRY(engine_.force_tokens_slot(slot_id, tokens.data(),
                                         static_cast<int32_t>(tokens.size())));
    out = BackendStepOutput{};
    out.hit_eos = false;
    return Status::ok();
  }

  int32_t eos_token_id() const override {
    return engine_.config().eos_token_id;
  }
  int32_t think_open_token_id() const override { return 248068; }
  int32_t think_close_token_id() const override { return 248069; }
  int32_t default_mtp_k() const override {
    return engine_.has_mtp() ? default_mtp_k_ : 0;
  }
  int32_t max_mtp_k_for_batch(int32_t batch_size) const override {
    return (batch_size <= 1) ? 3 : ((batch_size == 2) ? 2 : 1);
  }
  bool has_mtp() const override { return engine_.has_mtp(); }
  bool has_vision() const override { return engine_.has_vision(); }
  bool has_prefix_cache() const override { return engine_.has_prefix_cache(); }
  size_t weight_bytes(int rank) const override {
    return engine_.rank_weight_bytes(rank) +
           engine_.rank_vision_weight_bytes(rank);
  }
  int32_t effective_max_seq_len() const override {
    return engine_.memory_plan().effective_max_seq_len;
  }
  size_t kv_pool_gpu_bytes() const override {
    return engine_.memory_plan().per_gpu_kv_pool_bytes;
  }
  int32_t kv_pool_gpu_pages() const override {
    return engine_.memory_plan().gpu_total_kv_pages;
  }
  int32_t kv_pool_gpu_tokens() const override {
    return kv_pool_gpu_pages() * kPageSize;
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
  Qwen35Engine engine_;
  int32_t default_mtp_k_ = 3;
};

struct Qwen35BackendRegistrar {
  Qwen35BackendRegistrar() { register_qwen3_5_model(); }
};

static Qwen35BackendRegistrar g_qwen3_5_backend_registrar;

} // namespace

void register_qwen3_5_model() {
  ServingBackendRegistry::instance().register_backend(
      "qwen3_5", [](std::unique_ptr<IServingBackend> &out) {
        out = std::make_unique<Qwen35ServingBackend>();
        return Status::ok();
      });
}

} // namespace edgeng::models::qwen3_5
