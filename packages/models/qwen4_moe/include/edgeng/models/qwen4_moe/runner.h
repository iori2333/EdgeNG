#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "edgeng/models/qwen4_moe/config.h"
#include "edgeng/models/qwen4_moe/parallel_plan.h"
#include "edgeng/models/qwen4_moe/prefix_cache.h"
#include "edgeng/models/qwen4_moe/vision_encoder.h"
#include "edgeng/spi/comm.h"
#include "edgeng/spi/parallel.h"
#include "edgeng/spi/serving_engine.h"
#include "edgeng/spi/types.h"

namespace edgeng::models::qwen4_moe {

struct Qwen4MemoryPlan {
  int32_t effective_max_seq_len = 0;
  bool max_seq_len_auto = false;
  size_t gpu_total_bytes_min = 0;
  size_t gpu_target_bytes_min = 0;
  size_t gpu_fixed_used_max = 0;
  size_t gpu_kv_pool_bytes_per_rank = 0; // Unified physical KV + GDN + snaps
  int32_t gpu_total_kv_pages = 0; // Unified physical 16-tok pages (shared)
  int32_t gpu_prefix_snapshots = 0;
  size_t host_kv_pool_bytes_total = 0;
  int32_t host_prefix_snapshots = 0;
  int32_t host_prefix_kv_pages = 0;
};

struct Qwen4EngineConfig {
  std::string model_dir;
  std::string draft_model_dir; // External DFlash2 draft model directory
  bool dflash2_bf16_backbone = false;
  bool dflash2_int4_lm_head = true;
  std::vector<int> device_ids = {0, 1};
  int32_t max_seq_len = 0; // 0 = auto-derive from unified GPU KV Pool
  int32_t max_batch_slots = 1;
  int32_t max_chunk_tokens = 512;
  int32_t max_mtp_k = 7;
  size_t weight_arena_bytes = 0; // 0 = auto-size for TP2 (~10.75 GiB) or 1GPU
  size_t max_vram_bytes = 0;     // 0 = derive from gpu_memory_utilization
  std::vector<size_t> max_vram_bytes_per_gpu;
  float gpu_memory_utilization = 0.90f;
  int64_t host_kv_cache_bytes = -1; // -1 = auto, 0 = disabled, >0 = explicit
  bool force_host_shm = false;
  bool force_fp32_gdn_verify = false;
  bool use_cuda_graph = false;
  bool enable_mtp = true;
  bool enable_vision = true;
  bool enable_prefix_cache = true;
  int32_t prefix_cache_gpu_entries = 0; // 0 = auto (default 8 GDN snapshots)
  int32_t prefix_cache_host_entries = 0;
  int32_t prefix_cache_host_kv_pages = 0;
  int32_t max_gpu_kv_pages_override = 0; // 0 = use full VRAM budget
  int32_t sink_gpu_kv_pages = 8;         // Leading sink pages kept in GPU HBM
  int32_t hot_gpu_kv_window_pages = 32;  // Min local GPU pages kept per slot
  int32_t offload_low_watermark_pages =
      32; // Free GPU pages triggering proactive async D2H
  bool enable_active_uva_offload =
      true; // Offload sealed cold pages to Host UVA
  bool prefer_direct_uva_prefix_hit = false;
  bool enable_adaptive_direct_uva_prefix = true;
  float prefix_promote_max_pool_fraction = 0.50f;
  int32_t prefix_promote_min_suffix_tokens = 128;
  bool enable_sparse_suffix_prefill = true;
  bool enable_sparse_hot_promotion = true;
  int32_t sparse_promote_interval_steps = 8;
  int32_t sparse_promote_max_pages = 32;
  bool prefault_host_tables = true;
  int32_t mtp_pos_offset = 0;
  ParallelPlan parallel_plan; // Empty => Qwen4ParallelPlanner auto-plan
};

struct Qwen4StepStats {
  int32_t tokens_emitted = 0;
  int32_t cached_tokens = 0;
  int32_t draft_tokens_proposed = 0;
  int32_t draft_tokens_accepted = 0;
  bool hit_eos = false;
  double elapsed_ms = 0.0;
  double prefix_restore_ms = 0.0;
  double ple_host_ms = 0.0;
  double draft_ms = 0.0;
  double verify_ms = 0.0;
  double catchup_ms = 0.0;
};

// Production Dual-GPU Plan-B Engine for Qwen4-35B-A3B-NVFP4.
// Dispatches once during `init()` to the compiled SM-specialized concrete
// engine implementation (`Qwen4EngineImpl<KernelsT, Qwen4T>`).
class Qwen4DualGpuEngine {
public:
  Qwen4DualGpuEngine();
  ~Qwen4DualGpuEngine();

  Qwen4DualGpuEngine(const Qwen4DualGpuEngine &) = delete;
  Qwen4DualGpuEngine &operator=(const Qwen4DualGpuEngine &) = delete;

  Status init(const Qwen4EngineConfig &cfg);

  Status warmup(int32_t default_mtp_k = 3);

  Status reset_sequence(int32_t slot_id = 0);

  int32_t max_batch_slots() const;
  Status acquire_slot(int32_t &slot_id_out);
  Status release_slot(int32_t slot_id);

  Status prepare_next_request_lazy(int32_t slot_id = 0);
  Status save_prefix_checkpoint(int32_t slot_id = 0);
  void clear_prefix_cache();

  Status prefill(const int32_t *token_ids, int32_t num_tokens,
                 float temperature, int32_t &first_token_out,
                 Qwen4StepStats *stats_out = nullptr, float top_p = 1.0f,
                 int32_t top_k = 0);
  Status prefill(std::span<const int32_t> token_ids, float temperature,
                 int32_t &first_token_out, Qwen4StepStats *stats_out = nullptr,
                 float top_p = 1.0f, int32_t top_k = 0) {
    return prefill(token_ids.data(), static_cast<int32_t>(token_ids.size()),
                   temperature, first_token_out, stats_out, top_p, top_k);
  }

  Status prefill_multimodal(const int32_t *token_ids, int32_t num_tokens,
                            const std::vector<OwnedImageInput> &images,
                            float temperature, int32_t &first_token_out,
                            Qwen4StepStats *stats_out = nullptr,
                            int32_t slot_id = 0, float top_p = 1.0f,
                            int32_t top_k = 0);

  Status begin_prefill_multimodal(const int32_t *token_ids, int32_t num_tokens,
                                  const std::vector<OwnedImageInput> &images,
                                  float temperature, int32_t slot_id = 0,
                                  float top_p = 1.0f, int32_t top_k = 0);
  Status step_prefill_chunk(int32_t slot_id, int32_t max_chunks, bool &done_out,
                            int32_t &first_token_out,
                            Qwen4StepStats *stats_out = nullptr);

  Status prefill_with_embeds(
      const int32_t *token_ids, const uint16_t *override_embeds_bf16,
      const int32_t *pos_ids_3xT, int32_t num_tokens, float temperature,
      int32_t &first_token_out, Qwen4StepStats *stats_out = nullptr,
      const std::vector<int32_t> *checkpoint_ends = nullptr,
      int32_t slot_id = 0, float top_p = 1.0f, int32_t top_k = 0);

  Status force_tokens(std::span<const int32_t> tokens, float temperature,
                      int32_t &next_token_out, int32_t slot_id = 0,
                      float top_p = 1.0f, int32_t top_k = 0);

  Status decode_step(float temperature, int32_t &next_token_out,
                     Qwen4StepStats *stats_out = nullptr, int32_t slot_id = 0,
                     float top_p = 1.0f, int32_t top_k = 0);

  Status mtp_step(int32_t num_draft_k, float temperature,
                  std::vector<int32_t> &accepted_out,
                  Qwen4StepStats *stats_out = nullptr, int32_t slot_id = 0,
                  float top_p = 1.0f, int32_t top_k = 0);

  Status step_batch(const std::vector<BatchedStepItem> &items,
                    std::vector<BackendStepOutput> &outs);

  void set_force_fp32_gdn_verify(bool enable);
  void set_use_cuda_graph(bool enable);
  void set_mtp_pos_offset(int32_t offset);
  void set_rng_seed(uint64_t seed);

  const Qwen4Config &model_config() const;
  const Qwen4VisionConfig &vision_config() const;
  const Qwen4EngineConfig &engine_config() const;
  int32_t seq_len(int32_t slot_id = 0) const;
  int32_t next_text_pos(int32_t slot_id = 0) const;
  int32_t pending_token(int32_t slot_id = 0) const;
  bool has_mtp() const;
  bool has_builtin_mtp() const;
  bool has_dflash2() const;
  int32_t dflash2_block_size() const;
  bool has_vision() const;
  bool has_prefix_cache() const;
  const Qwen4MemoryPlan &memory_plan() const;
  const Qwen4ResolvedParallelPlan &parallel_plan() const;
  const std::string &parallel_plan_summary() const;
  int32_t effective_max_seq_len() const;
  int32_t available_kv_pages() const;
  int32_t slot_host_kv_pages(int32_t slot_id = 0) const;
  int32_t slot_gpu_kv_pages(int32_t slot_id = 0) const;
  Qwen4PrefixCacheStats prefix_cache_stats() const;
  CommBackendKind comm_backend() const;
  size_t weight_bytes_used(int rank) const;
  size_t scratch_bytes_used(int rank) const;
  size_t vision_weight_bytes_used(int rank = -1) const;

  struct Impl;

private:
  std::unique_ptr<Impl> impl_;
};

// Registers the `"qwen4_moe"` plugin in `ModelFactoryRegistry`.
void register_qwen4_moe_model();

} // namespace edgeng::models::qwen4_moe
