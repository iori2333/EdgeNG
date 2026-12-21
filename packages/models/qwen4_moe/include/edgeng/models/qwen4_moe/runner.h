#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "edgeng/io/safetensors.h"
#include "edgeng/kernels/sm86/gdn.h"
#include "edgeng/kernels/sm86/int8_linear.h"
#include "edgeng/kernels/sm86/mhc_router_sample.h"
#include "edgeng/kernels/sm86/nvfp4_moe.h"
#include "edgeng/kernels/sm86/sparse_attn.h"
#include "edgeng/memory/arena.h"
#include "edgeng/models/qwen4_moe/config.h"
#include "edgeng/models/qwen4_moe/dflash2.h"
#include "edgeng/models/qwen4_moe/parallel_plan.h"
#include "edgeng/models/qwen4_moe/ple_host_table.h"
#include "edgeng/models/qwen4_moe/prefix_cache.h"
#include "edgeng/models/qwen4_moe/qwen4_ops.h"
#include "edgeng/models/qwen4_moe/vision_encoder.h"
#include "edgeng/models/qwen4_moe/weights.h"
#include "edgeng/runtime/graph_pool.h"
#include "edgeng/runtime/worker_group.h"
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

// Production Dual-GPU Plan-B Engine for Qwen4-35B-A3B-NVFP4:
//   - TP2 for GDN (30L), Full Sparse Attention (10L + 1L MTP), and LMHead
//   - EP2 for NVFP4 Routed Experts (40L x 128 local experts/GPU) + MTP W8A8 MoE
//   - Zero-VRAM Host RAM mmap tables for embed_tokens (1.02 GB) + PLE (20.48
//   GB)
//   - Split-phase PCIe AllReduce overlapped with Shared Expert MLP
//   - Read-only GDN Verify + Graph-safe Fast Commit for MTP K=1..7
class Qwen4DualGpuEngine {
public:
  Qwen4DualGpuEngine();
  ~Qwen4DualGpuEngine();

  Qwen4DualGpuEngine(const Qwen4DualGpuEngine &) = delete;
  Qwen4DualGpuEngine &operator=(const Qwen4DualGpuEngine &) = delete;

  // Opens safetensors archive, binds host tables, starts GPU workers, loads and
  // repacks all Plan-B weights across GPU 0 & GPU 1, and allocates all static
  // runtime arenas.
  Status init(const Qwen4EngineConfig &cfg);

  // Runs a lightweight startup warmup (512-token prefill, hot B=1 CUDA Graph
  // pre-capture for dense and 4K/8K/16K sparse buckets, and minimal ViT encode)
  // without polluting the prefix cache or serving metrics.
  Status warmup(int32_t default_mtp_k = 3);

  // Resets all per-sequence recurrent, conv, PLE, and KV caches for slot_id.
  Status reset_sequence(int32_t slot_id = 0);

  // Multi-slot continuous batching slot management (`0 .. max_batch_slots-1`).
  int32_t max_batch_slots() const { return eng_cfg_.max_batch_slots; }
  Status acquire_slot(int32_t &slot_id_out);
  Status release_slot(int32_t slot_id);

  // Saves a prefix checkpoint of the just-completed sequence (if eligible) and
  // defers GPU zeroing until the next prefill determines cache hit vs miss
  // (enabling zero-copy active-KV hits).
  Status prepare_next_request_lazy(int32_t slot_id = 0);

  // Saves the current active sequence state of `slot_id` into the prefix cache.
  Status save_prefix_checkpoint(int32_t slot_id = 0);

  // Evicts all cached prefix entries (useful for cold vs warm benchmarking).
  void clear_prefix_cache();

  // Prefills a text prompt `token_ids` on slot 0.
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

  // Multimodal prefill on `slot_id`: resolves prefix cache hit first, encodes
  // only suffix images through 27L Qwen4 ViT, splices visual embeddings into
  // `<|image_pad|>` slots, computes 3D MRoPE, and executes chunked prefill.
  Status prefill_multimodal(const int32_t *token_ids, int32_t num_tokens,
                            const std::vector<OwnedImageInput> &images,
                            float temperature, int32_t &first_token_out,
                            Qwen4StepStats *stats_out = nullptr,
                            int32_t slot_id = 0, float top_p = 1.0f,
                            int32_t top_k = 0);

  // Incremental chunked-prefill API for interleaving long cold prompts with
  // active decode slots without multi-second Head-of-Line stalls.
  Status begin_prefill_multimodal(const int32_t *token_ids, int32_t num_tokens,
                                  const std::vector<OwnedImageInput> &images,
                                  float temperature, int32_t slot_id = 0,
                                  float top_p = 1.0f, int32_t top_k = 0);
  Status step_prefill_chunk(int32_t slot_id, int32_t max_chunks, bool &done_out,
                            int32_t &first_token_out,
                            Qwen4StepStats *stats_out = nullptr);

  // Low-level chunked prefill on `slot_id` accepting optional pre-computed BF16
  // embeddings `[num_tokens, hidden_size]`, optional 3D MRoPE `[3,
  // num_tokens]`, and optional relative prefix-cache checkpoint lengths.
  Status prefill_with_embeds(
      const int32_t *token_ids, const uint16_t *override_embeds_bf16,
      const int32_t *pos_ids_3xT, int32_t num_tokens, float temperature,
      int32_t &first_token_out, Qwen4StepStats *stats_out = nullptr,
      const std::vector<int32_t> *checkpoint_ends = nullptr,
      int32_t slot_id = 0, float top_p = 1.0f, int32_t top_k = 0);

  // Forces explicit tokens (e.g., `</think>` for thinking_budget) into the
  // running sequence on `slot_id` and samples the next token after them.
  Status force_tokens(std::span<const int32_t> tokens, float temperature,
                      int32_t &next_token_out, int32_t slot_id = 0,
                      float top_p = 1.0f, int32_t top_k = 0);

  // Standard 1-token autoregressive decode step (K = 0) on `slot_id`.
  Status decode_step(float temperature, int32_t &next_token_out,
                     Qwen4StepStats *stats_out = nullptr, int32_t slot_id = 0,
                     float top_p = 1.0f, int32_t top_k = 0);

  // Speculative MTP step with `num_draft_k` (1..max_mtp_k) on `slot_id`.
  Status mtp_step(int32_t num_draft_k, float temperature,
                  std::vector<int32_t> &accepted_out,
                  Qwen4StepStats *stats_out = nullptr, int32_t slot_id = 0,
                  float top_p = 1.0f, int32_t top_k = 0);

  // Batched continuous-batching step across 1..max_batch_slots active slots!
  // Shares all dense linear, NVFP4 MoE, Shared MLP, PCIe AllReduce, and LMHead
  // operations across the batch (`B * (K + 1) <= 8`).
  Status step_batch(const std::vector<BatchedStepItem> &items,
                    std::vector<BackendStepOutput> &outs);

  // Runtime toggles for A/B profiling and benchmarking.
  void set_force_fp32_gdn_verify(bool enable) {
    eng_cfg_.force_fp32_gdn_verify = enable;
  }
  void set_use_cuda_graph(bool enable) { eng_cfg_.use_cuda_graph = enable; }
  void set_mtp_pos_offset(int32_t offset) { eng_cfg_.mtp_pos_offset = offset; }
  void set_rng_seed(uint64_t seed) {
    rng_state_ = seed ? seed : 0x9E3779B97F4A7C15ULL;
  }

  const Qwen4Config &model_config() const { return model_cfg_; }
  const Qwen4VisionConfig &vision_config() const { return vision_cfg_; }
  const Qwen4EngineConfig &engine_config() const { return eng_cfg_; }
  int32_t seq_len(int32_t slot_id = 0) const {
    return slots_.empty() ? 0
                          : slots_[static_cast<size_t>(slot_id)].main_kv_len;
  }
  int32_t next_text_pos(int32_t slot_id = 0) const {
    return slots_.empty() ? 0
                          : slots_[static_cast<size_t>(slot_id)].next_text_pos;
  }
  int32_t pending_token(int32_t slot_id = 0) const {
    return slots_.empty() ? -1
                          : slots_[static_cast<size_t>(slot_id)].pending_tok;
  }
  bool has_mtp() const { return has_mtp_; }
  bool has_builtin_mtp() const { return has_builtin_mtp_; }
  bool has_dflash2() const { return use_dflash2_; }
  int32_t dflash2_block_size() const { return dflash_cfg_.block_size; }
  bool has_vision() const { return has_vision_; }
  bool has_prefix_cache() const { return has_prefix_cache_; }
  const Qwen4MemoryPlan &memory_plan() const { return mem_plan_; }
  const Qwen4ResolvedParallelPlan &parallel_plan() const {
    return parallel_plan_;
  }
  const std::string &parallel_plan_summary() const {
    return parallel_plan_.summary;
  }
  int32_t effective_max_seq_len() const {
    return mem_plan_.effective_max_seq_len;
  }
  int32_t available_kv_pages() const;
  int32_t slot_host_kv_pages(int32_t slot_id = 0) const;
  int32_t slot_gpu_kv_pages(int32_t slot_id = 0) const;
  Qwen4PrefixCacheStats prefix_cache_stats() const;
  CommBackendKind comm_backend() const;
  size_t weight_bytes_used(int rank) const;
  size_t scratch_bytes_used(int rank) const;
  size_t vision_weight_bytes_used(int rank = -1) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;

  struct PendingPrefillState {
    bool active = false;
    std::vector<int32_t> suffix_tokens;
    std::vector<uint16_t> suffix_embeds; // empty for text-only prompts
    std::vector<int32_t> pos_3xT;        // empty for text-only prompts
    std::vector<int32_t> rel_checkpoints;
    int32_t cursor = 0;
    size_t cp_idx = 0;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    int32_t cached_tokens = 0;
    double restore_ms = 0.0;

    void clear() {
      active = false;
      suffix_tokens.clear();
      suffix_embeds.clear();
      pos_3xT.clear();
      rel_checkpoints.clear();
      cursor = 0;
      cp_idx = 0;
      temperature = 0.0f;
      top_p = 1.0f;
      top_k = 0;
      cached_tokens = 0;
      restore_ms = 0.0;
    }
  };

  struct HostSeqSlot {
    bool in_use = false;
    bool lazy_reset_pending = false;
    bool has_host_pages = false;
    int32_t num_host_pages = 0;
    int32_t main_kv_len = 0;
    int32_t mtp_kv_len = 0;
    int32_t next_text_pos = 0;
    int32_t mrope_pos_delta = 0;
    int32_t pending_tok = -1;
    std::array<int32_t, 2> ple_ctx = {248044, 248044};
    std::vector<int32_t> active_tokens;
    std::vector<PrefixImageSig> active_img_sigs;
    std::vector<int32_t> page_table;    // logical page -> unified physical page
    std::vector<uint32_t> page_hotness; // EMA sparse indexer hit score per lp
    int32_t decode_steps_since_hot_sync = 0;
    PendingPrefillState pending_prefill;
  };

  struct PendingActiveOffload {
    bool active = false;
    uint64_t epoch = 0;
    std::vector<int32_t> slots;
    std::vector<int32_t> lps;
    std::vector<int32_t> gpu_phys;
    std::vector<int32_t> neg_host_pages;

    void clear() {
      active = false;
      epoch = 0;
      slots.clear();
      lps.clear();
      gpu_phys.clear();
      neg_host_pages.clear();
    }
  };

  struct PendingHotPromote {
    bool active = false;
    std::vector<int32_t> slots;
    std::vector<int32_t> lps;
    std::vector<int32_t> neg_host_pages;
    std::vector<int32_t> gpu_phys;

    void clear() {
      active = false;
      slots.clear();
      lps.clear();
      neg_host_pages.clear();
      gpu_phys.clear();
    }
  };

  Status prefill_chunks_impl(
      const int32_t *token_ids, const uint16_t *override_embeds_bf16,
      const int32_t *pos_ids_3xT, int32_t num_tokens, float temperature,
      float top_p, int32_t top_k, int32_t &first_token_out,
      Qwen4StepStats *stats_out, const std::vector<int32_t> *checkpoint_ends,
      int32_t slot_id, int32_t &cursor_inout, size_t &cp_idx_inout,
      int32_t max_chunks, bool &done_out);

  Status poll_and_commit_pending_offload(bool force_wait);
  void cancel_pending_offload_for_slot(int32_t slot_id);
  Status poll_and_commit_pending_promote(bool force_wait);
  void cancel_pending_promote_for_slot(int32_t slot_id);
  Status sync_sparse_hotness_and_maybe_promote(const int32_t *slot_ids,
                                               int32_t B);
  Status maybe_start_proactive_offload(int32_t prefer_slot_id);
  Status ensure_slot_pages(int32_t slot_id, int32_t needed_pages);
  Status upload_slot_page_table_range(int32_t slot_id, int32_t start_lp,
                                      int32_t count);

  Qwen4EngineConfig eng_cfg_;
  Qwen4MemoryPlan mem_plan_;
  Qwen4Config model_cfg_;
  Qwen4VisionConfig vision_cfg_;
  DFlash2Config dflash_cfg_;
  std::vector<HostSeqSlot> slots_;
  PendingActiveOffload pending_offload_;
  PendingHotPromote pending_promote_;
  bool hot_hits_pending_ = false;
  std::vector<int32_t> hot_hits_slots_;
  std::vector<size_t> hot_hits_pages_;
  bool has_mtp_ = false;
  bool has_builtin_mtp_ = false;
  bool use_dflash2_ = false;
  bool has_vision_ = false;
  bool has_prefix_cache_ = false;
  uint64_t rng_state_ = 0x517CC1B727220A95ULL;
  DeviceMesh device_mesh_;
  Qwen4ResolvedParallelPlan parallel_plan_;
  CommGroupManager comm_groups_;
};

// Registers the `"qwen4_moe"` plugin in `ModelFactoryRegistry`.
void register_qwen4_moe_model();

} // namespace edgeng::models::qwen4_moe
