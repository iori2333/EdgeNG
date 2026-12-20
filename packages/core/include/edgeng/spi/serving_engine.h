#pragma once

#include <array>
#include <climits>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "edgeng/spi/parallel.h"
#include "edgeng/spi/types.h"

namespace edgeng {

// Model-agnostic generation sampling parameters passed from Python serve layer.
struct SamplingParams {
  float temperature = 0.0f;
  float top_p = 1.0f;
  int32_t top_k = 0;
  int32_t max_tokens = 2048;
  int32_t thinking_budget = 0; // >0 forces </think> close once budget reached
  int32_t mtp_k = -1;          // <0 uses engine default
  uint64_t seed = 0;
  std::vector<int32_t> stop_token_ids;
};

enum class FinishReason : uint8_t {
  None = 0,
  StopToken = 1,
  Length = 2,
  Aborted = 3,
  Error = 4,
};

inline constexpr const char *finish_reason_name(FinishReason r) {
  switch (r) {
  case FinishReason::None:
    return "none";
  case FinishReason::StopToken:
    return "stop";
  case FinishReason::Length:
    return "length";
  case FinishReason::Aborted:
    return "aborted";
  case FinishReason::Error:
    return "error";
  default:
    return "none";
  }
}

// Owned image payload submitted alongside a prompt (BF16 preprocessed patches).
struct OwnedImageInput {
  uint64_t image_hash = 0;
  std::array<int32_t, 3> grid_thw = {1, 0, 0};
  int32_t token_offset = 0;
  int32_t num_tokens = 0;
  std::vector<uint16_t> pixels_bf16;
};

// Event emitted by the C++ engine worker thread onto the lock-free/mutex ring
// and signaled via Linux eventfd (zero GIL touch on C++ hot path).
struct TokenEvent {
  uint64_t req_id = 0;
  std::vector<int32_t> token_ids;
  FinishReason finish_reason = FinishReason::None;
  int32_t prompt_tokens = 0;
  int32_t cached_tokens = 0;
  int32_t completion_tokens = 0;
  std::string error_message;
};

struct ServingEngineConfig {
  std::string model_type;
  std::string model_dir;
  std::vector<int> device_ids = {0, 1};
  int32_t max_seq_len = 0; // 0 = auto-derive from GPU KV Pool budget
  int32_t max_batch_size = 4;
  int32_t max_mtp_k = 3;
  size_t max_vram_bytes = 0; // 0 = derive from gpu_memory_utilization
  std::vector<size_t> max_vram_bytes_per_gpu; // Optional per-GPU VRAM caps
  float gpu_memory_utilization = 0.90f;
  int64_t host_kv_cache_bytes = -1; // -1 = auto, 0 = disabled, >0 = explicit
  bool use_cuda_graph = true;
  bool enable_mtp = true;
  bool enable_vision = true;
  bool enable_prefix_cache = true;
  bool enable_warmup = true;
  ParallelPlan parallel_plan; // Empty => model auto-planner
  std::unordered_map<std::string, std::string> model_options;
};

struct ServingMetrics {
  uint64_t requests_completed = 0;
  uint64_t total_prompt_tokens = 0;
  uint64_t total_cached_tokens = 0;
  uint64_t prefix_cache_hits = 0;
  uint64_t total_generated_tokens = 0;
  uint64_t total_draft_proposed = 0;
  uint64_t total_draft_accepted = 0;
  double last_decode_tps = 0.0;
  double avg_decode_tps = 0.0;
  size_t weight_bytes_gpu0 = 0;
  size_t weight_bytes_gpu1 = 0;
  int32_t effective_max_seq_len = 0;
  int32_t max_batch_size = 1;
  size_t kv_pool_gpu_bytes = 0;
  int32_t kv_pool_gpu_pages = 0;
  int32_t kv_pool_gpu_tokens = 0;
  size_t kv_pool_host_bytes = 0;
  int32_t kv_pool_host_entries = 0;
  int32_t kv_pool_host_pages = 0;
  bool mtp_enabled = false;
  bool vision_enabled = false;
  bool prefix_cache_enabled = false;
  std::string parallel_plan_summary;
};

struct BackendStepOutput {
  std::vector<int32_t> token_ids;
  int32_t cached_tokens = 0;
  int32_t draft_proposed = 0;
  int32_t draft_accepted = 0;
  bool hit_eos = false;
  double elapsed_ms = 0.0;
};

struct BatchedStepItem {
  int32_t slot_id = 0;
  float temperature = 0.0f;
  int32_t mtp_k = 0;
  float top_p = 1.0f;
  int32_t top_k = 0;
};

// Model-specific serving backend SPI implemented in packages/models/<model>/.
// packages/core/ and packages/serve/ interact strictly through this interface.
class IServingBackend {
public:
  virtual ~IServingBackend() = default;

  virtual Status init(const ServingEngineConfig &cfg) = 0;
  virtual Status warmup() { return Status::ok(); }
  virtual Status reset_sequence() = 0;

  virtual Status prefill(const std::vector<int32_t> &prompt_ids,
                         const std::vector<OwnedImageInput> &images,
                         float temperature, uint64_t seed,
                         BackendStepOutput &out) = 0;

  virtual Status step(int32_t mtp_k, float temperature,
                      BackendStepOutput &out) = 0;

  // Forces a token (e.g. `</think>` on thinking_budget) into the sequence.
  virtual Status force_tokens(const std::vector<int32_t> &tokens,
                              float temperature, BackendStepOutput &out) = 0;

  // Optional multi-slot continuous batching API (default: single-slot
  // fallback).
  virtual int32_t max_batch_size() const { return 1; }
  virtual Status acquire_slot(int32_t &slot_id_out) {
    slot_id_out = 0;
    return reset_sequence();
  }
  virtual void release_slot(int32_t /*slot_id*/) {}
  virtual Status prefill_slot(int32_t /*slot_id*/,
                              const std::vector<int32_t> &prompt_ids,
                              const std::vector<OwnedImageInput> &images,
                              float temperature, uint64_t seed,
                              BackendStepOutput &out, float /*top_p*/ = 1.0f,
                              int32_t /*top_k*/ = 0) {
    return prefill(prompt_ids, images, temperature, seed, out);
  }
  // Optional chunked-prefill SPI for interleaving long cold prefills with
  // active decode batches (eliminates multi-second HoL stalls on streaming
  // requests while keeping single-request and warm-cache waves full-speed).
  virtual bool supports_chunked_prefill() const { return false; }
  virtual Status begin_prefill_slot(
      int32_t /*slot_id*/, const std::vector<int32_t> & /*prompt_ids*/,
      const std::vector<OwnedImageInput> & /*images*/, float /*temperature*/,
      uint64_t /*seed*/, float /*top_p*/ = 1.0f, int32_t /*top_k*/ = 0) {
    return Status::error(-1, "Chunked prefill not supported by backend");
  }
  virtual Status step_prefill_slot(int32_t /*slot_id*/, int32_t /*max_chunks*/,
                                   bool &done_out,
                                   BackendStepOutput & /*out*/) {
    done_out = true;
    return Status::error(-1, "Chunked prefill not supported by backend");
  }
  virtual Status force_tokens_slot(int32_t /*slot_id*/,
                                   const std::vector<int32_t> &tokens,
                                   float temperature, BackendStepOutput &out,
                                   float /*top_p*/ = 1.0f,
                                   int32_t /*top_k*/ = 0) {
    return force_tokens(tokens, temperature, out);
  }
  virtual Status step_batch(const std::vector<BatchedStepItem> &items,
                            std::vector<BackendStepOutput> &outs) {
    outs.resize(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
      auto st = step(items[i].mtp_k, items[i].temperature, outs[i]);
      if (!st.is_ok())
        return st;
    }
    return Status::ok();
  }

  virtual int32_t eos_token_id() const = 0;
  virtual int32_t think_open_token_id() const { return -1; }
  virtual int32_t think_close_token_id() const { return -1; }
  virtual int32_t default_mtp_k() const = 0;
  virtual int32_t max_mtp_k_for_batch(int32_t batch_size) const {
    return (batch_size <= 1) ? 7 : ((batch_size == 2) ? 2 : 1);
  }
  virtual bool has_mtp() const = 0;
  virtual bool has_vision() const = 0;
  virtual bool has_prefix_cache() const { return false; }
  virtual size_t weight_bytes(int rank) const = 0;
  virtual int32_t effective_max_seq_len() const { return 0; }
  virtual size_t kv_pool_gpu_bytes() const { return 0; }
  virtual int32_t kv_pool_gpu_pages() const { return 0; }
  virtual int32_t kv_pool_gpu_tokens() const { return 0; }
  virtual size_t kv_pool_host_bytes() const { return 0; }
  virtual int32_t kv_pool_host_entries() const { return 0; }
  virtual int32_t kv_pool_host_pages() const { return 0; }
  virtual int32_t available_kv_pages() const { return INT32_MAX; }
  virtual std::string parallel_plan_summary() const { return ""; }
};

using ServingBackendFactoryFn =
    std::function<Status(std::unique_ptr<IServingBackend> &)>;

class ServingBackendRegistry {
public:
  static ServingBackendRegistry &instance();

  void register_backend(const std::string &model_type,
                        ServingBackendFactoryFn factory);
  Status create(const std::string &model_type,
                std::unique_ptr<IServingBackend> &out) const;
  std::vector<std::string> list_backends() const;

private:
  ServingBackendRegistry() = default;
};

} // namespace edgeng
