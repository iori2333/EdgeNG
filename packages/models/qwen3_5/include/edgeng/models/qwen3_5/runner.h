#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "edgeng/models/qwen3_5/config.h"
#include "edgeng/models/qwen3_5/prefix_cache.h"
#include "edgeng/models/qwen3_5/vision_encoder.h"
#include "edgeng/spi/parallel.h"
#include "edgeng/spi/serving_engine.h"
#include "edgeng/spi/types.h"

namespace edgeng::models::qwen3_5 {

struct Qwen35MemoryPlan {
  size_t per_gpu_target_bytes = 0;
  size_t per_gpu_fixed_bytes = 0;
  size_t per_gpu_kv_pool_bytes = 0;
  int32_t gpu_total_kv_pages = 0;
  int32_t effective_max_seq_len = 0;
  int32_t gpu_prefix_snapshots = 0;
  size_t host_kv_pool_bytes_total = 0;
  int32_t host_prefix_snapshots = 0;
  int32_t host_prefix_kv_pages = 0;
};

struct Qwen35EngineConfig {
  std::string model_dir;
  std::vector<int32_t> device_ids = {0, 1};
  int32_t max_seq_len = 0; // 0 = auto from VRAM budget (capped at 262,144)
  int32_t max_chunk_tokens = 512;
  int32_t max_mtp_k = 3;
  int32_t max_batch_slots = 4;

  size_t max_vram_bytes = 0; // 0 = gpu_memory_utilization * total
  std::vector<size_t> max_vram_bytes_per_gpu;
  float gpu_memory_utilization = 0.90f;
  int64_t host_kv_cache_bytes = -1; // -1 = auto, 0 = disabled

  bool enable_mtp = true;
  bool enable_vision = true;
  bool enable_prefix_cache = true;
  bool use_cuda_graph = true;
  bool force_fp32_gdn_verify = false;
  bool force_host_shm = false;
  int32_t prefix_cache_gpu_entries = 0; // 0 = auto
  ParallelPlan parallel_plan;
};

struct Qwen35StepMetrics {
  int32_t num_tokens_accepted = 0;
  int32_t num_draft_proposed = 0;
  double step_ms = 0.0;
};

struct Qwen35PrefillMetrics {
  int32_t prompt_tokens = 0;
  int32_t cached_tokens = 0;
  double prefill_ms = 0.0;
};

class Qwen35Engine {
public:
  Qwen35Engine();
  ~Qwen35Engine();

  Qwen35Engine(const Qwen35Engine &) = delete;
  Qwen35Engine &operator=(const Qwen35Engine &) = delete;

  Status init(const Qwen35EngineConfig &cfg);
  Status warmup();
  void set_rng_seed(uint64_t seed);

  Status acquire_slot(int32_t &slot_id_out);
  void release_slot(int32_t slot_id);
  void reset_slot(int32_t slot_id);

  Status prefill(int32_t slot_id, const int32_t *token_ids, int32_t num_tokens,
                 int32_t &first_token_out,
                 Qwen35PrefillMetrics *metrics = nullptr,
                 float temperature = 0.0f, float top_p = 1.0f,
                 int32_t top_k = 0);

  Status prefill_multimodal(int32_t slot_id, const int32_t *token_ids,
                            int32_t num_tokens,
                            const std::vector<OwnedImageInput> &images,
                            int32_t &first_token_out,
                            Qwen35PrefillMetrics *metrics = nullptr,
                            float temperature = 0.0f, float top_p = 1.0f,
                            int32_t top_k = 0);

  Status begin_prefill_multimodal(int32_t slot_id, const int32_t *token_ids,
                                  int32_t num_tokens,
                                  const std::vector<OwnedImageInput> &images,
                                  float temperature = 0.0f, float top_p = 1.0f,
                                  int32_t top_k = 0);

  Status step_prefill_chunk(int32_t slot_id, int32_t max_chunks, bool &done_out,
                            int32_t &first_token_out,
                            Qwen35PrefillMetrics *metrics = nullptr);

  Status step_decode(int32_t slot_id, int32_t mtp_k,
                     std::vector<int32_t> &accepted_tokens_out,
                     Qwen35StepMetrics *metrics = nullptr,
                     float temperature = 0.0f, float top_p = 1.0f,
                     int32_t top_k = 0);

  Status step_batch(const int32_t *slot_ids, int32_t num_active, int32_t mtp_k,
                    const float *temperatures, const float *top_ps,
                    const int32_t *top_ks,
                    std::vector<int32_t> *accepted_tokens_per_slot,
                    int32_t *draft_proposed_per_slot = nullptr,
                    double *step_ms_out = nullptr);

  Status force_tokens_slot(int32_t slot_id, const int32_t *tokens,
                           int32_t num_tokens);

  const Qwen35Config &config() const;
  const QwenVisionConfig &vision_config() const;
  const Qwen35MemoryPlan &memory_plan() const;
  const Qwen35PrefixCacheStats &prefix_cache_stats() const;
  const std::string &comm_backend_name() const;
  const std::string &parallel_plan_summary() const;
  bool has_mtp() const;
  bool has_vision() const;
  bool has_prefix_cache() const;
  int32_t slot_seq_len(int32_t slot_id) const;
  int32_t max_batch_slots() const;
  int32_t available_kv_pages() const;
  size_t rank_weight_bytes(int32_t rank) const;
  size_t rank_vision_weight_bytes(int32_t rank) const;
  size_t rank_scratch_bytes(int32_t rank) const;

  class ImplBase {
  public:
    virtual ~ImplBase() = default;
    virtual Status init(const Qwen35EngineConfig &cfg) = 0;
    virtual Status warmup() = 0;
    virtual void set_rng_seed(uint64_t seed) = 0;
    virtual Status acquire_slot(int32_t &slot_id_out) = 0;
    virtual void release_slot(int32_t slot_id) = 0;
    virtual void reset_slot(int32_t slot_id) = 0;
    virtual Status
    prefill_multimodal(int32_t slot_id, const int32_t *token_ids,
                       int32_t num_tokens,
                       const std::vector<OwnedImageInput> &images,
                       int32_t &first_token_out, Qwen35PrefillMetrics *metrics,
                       float temperature, float top_p, int32_t top_k) = 0;
    virtual Status
    begin_prefill_multimodal(int32_t slot_id, const int32_t *token_ids,
                             int32_t num_tokens,
                             const std::vector<OwnedImageInput> &images,
                             float temperature, float top_p, int32_t top_k) = 0;
    virtual Status step_prefill_chunk(int32_t slot_id, int32_t max_chunks,
                                      bool &done_out, int32_t &first_token_out,
                                      Qwen35PrefillMetrics *metrics) = 0;
    virtual Status step_decode(int32_t slot_id, int32_t mtp_k,
                               std::vector<int32_t> &accepted_tokens_out,
                               Qwen35StepMetrics *metrics, float temperature,
                               float top_p, int32_t top_k) = 0;
    virtual Status step_batch(const int32_t *slot_ids, int32_t num_active,
                              int32_t mtp_k, const float *temperatures,
                              const float *top_ps, const int32_t *top_ks,
                              std::vector<int32_t> *accepted_tokens_per_slot,
                              int32_t *draft_proposed_per_slot,
                              double *step_ms_out) = 0;
    virtual Status force_tokens_slot(int32_t slot_id, const int32_t *tokens,
                                     int32_t num_tokens) = 0;
    virtual const Qwen35Config &config() const = 0;
    virtual const QwenVisionConfig &vision_config() const = 0;
    virtual const Qwen35MemoryPlan &memory_plan() const = 0;
    virtual const Qwen35PrefixCacheStats &prefix_cache_stats() const = 0;
    virtual const std::string &comm_backend_name() const = 0;
    virtual const std::string &parallel_plan_summary() const = 0;
    virtual bool has_mtp() const = 0;
    virtual bool has_vision() const = 0;
    virtual bool has_prefix_cache() const = 0;
    virtual int32_t slot_seq_len(int32_t slot_id) const = 0;
    virtual int32_t max_batch_slots() const = 0;
    virtual int32_t available_kv_pages() const = 0;
    virtual size_t rank_weight_bytes(int32_t rank) const = 0;
    virtual size_t rank_vision_weight_bytes(int32_t rank) const = 0;
    virtual size_t rank_scratch_bytes(int32_t rank) const = 0;
  };

private:
  std::unique_ptr<ImplBase> impl_;
};

void register_qwen3_5_model();

} // namespace edgeng::models::qwen3_5
