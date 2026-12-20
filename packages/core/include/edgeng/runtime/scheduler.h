#pragma once

#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>

#include "edgeng/memory/state_pool.h"
#include "edgeng/spi/types.h"

namespace edgeng {

struct SamplingConfig {
  float temperature = 0.0f; // 0.0f -> greedy
  float top_p = 1.0f;
  int32_t top_k = 0; // 0 -> disabled
  uint64_t seed = 42;
};

struct SequenceRequest {
  uint64_t req_id = 0;
  std::vector<int32_t> prompt_tokens;
  std::vector<uint64_t> image_hashes; // Optional per-prompt-token image hash.
  std::vector<int32_t> patch_offsets; // Optional per-prompt-token patch idx.
  std::vector<int32_t> stop_token_ids;
  int32_t max_new_tokens = 256;
  int32_t thinking_budget = 0; // 0 -> unlimited
  SamplingConfig sampling{};
};

enum class SequenceStatus : uint8_t {
  Waiting = 0,
  Prefilling = 1,
  Decoding = 2,
  FinishedStop = 3,
  FinishedLength = 4,
  Aborted = 5,
};

struct SequenceState {
  SequenceRequest request;
  SequenceStatus status = SequenceStatus::Waiting;
  int32_t recurrent_slot = -1;
  int32_t prompt_processed = 0;
  int32_t prefix_cached_tokens = 0;
  int32_t generated_tokens = 0;
  int32_t thinking_tokens = 0;
  bool in_thinking = false;
  std::vector<int32_t> output_tokens;
  std::vector<int32_t> gpu_page_table;
  std::vector<BlockKey> page_keys;
  int32_t last_token_id = 0;
};

struct MtpControllerConfig {
  int32_t min_k = 0;
  int32_t max_k = 7;
  int32_t initial_k = 5;
  int32_t disable_above_batch = 8; // Disable MTP when batch > threshold.
  float ewma_alpha = 0.2f;
  float step_up_accept_rate = 0.72f;
  float step_down_accept_rate = 0.40f;
  float disable_accept_rate = 0.20f;
};

// Adaptive Multi-Token Prediction draft depth controller.
class MtpController {
public:
  explicit MtpController(const MtpControllerConfig &cfg = {});

  int32_t select_k(int32_t active_batch_size) const;
  void record_verify_result(int32_t drafted_k, int32_t accepted_draft_tokens);

  float acceptance_rate() const { return ewma_accept_rate_; }
  int32_t current_k() const { return current_k_; }
  uint64_t total_drafted() const { return total_drafted_; }
  uint64_t total_accepted_drafts() const { return total_accepted_drafts_; }

private:
  MtpControllerConfig cfg_{};
  int32_t current_k_ = 5;
  float ewma_accept_rate_ = 0.70f;
  uint64_t total_drafted_ = 0;
  uint64_t total_accepted_drafts_ = 0;
};

struct SchedulerConfig {
  int32_t max_batch_size = 16;
  int32_t max_prefill_chunk = 512;
  int32_t page_size = 16;
  MtpControllerConfig mtp{};
};

// Concrete batch slice produced by SpeculativeScheduler::next_step().
struct ScheduledBatch {
  StepPlan plan{};
  std::vector<uint64_t> req_ids;
  // For Prefill: token slice [start, start + len) per sequence.
  std::vector<int32_t> token_starts;
  std::vector<int32_t> token_counts;
  // For DecodeVerify: number of draft tokens proposed (0 for pure Decode).
  int32_t draft_k = 0;
};

// Continuous-batching scheduler with Chunked Prefill, Radix Prefix reuse,
// adaptive MTP depth control, and stop/length lifecycle management.
class SpeculativeScheduler {
public:
  explicit SpeculativeScheduler(const SchedulerConfig &cfg = {});

  Status enqueue(SequenceRequest req);
  Status abort(uint64_t req_id);

  // Plans the next engine step (Prefill chunk takes priority while waiting
  // queue has work and batch has capacity; otherwise schedules Decode/Verify).
  // If `state_pool != nullptr`, performs Radix prefix match + GPU page &
  // recurrent slot allocation on newly admitted requests.
  bool schedule_next(ScheduledBatch &out,
                     UnifiedStatePool *state_pool = nullptr,
                     cudaStream_t dma_stream = nullptr);

  // Commits completed Prefill chunk progress and optionally registers newly
  // completed full pages into the Radix prefix cache.
  Status commit_prefill(uint64_t req_id, int32_t tokens_processed,
                        int32_t first_sampled_token,
                        UnifiedStatePool *state_pool = nullptr);

  // Commits Decode/MTP Verify outputs (`accepted_tokens` has length 1..K+1,
  // where `drafted_k` is the number of proposed draft tokens). Handles stop
  // tokens, max_new_tokens, and releases GPU resources on completion.
  Status commit_decode(uint64_t req_id,
                       const std::vector<int32_t> &accepted_tokens,
                       int32_t drafted_k,
                       UnifiedStatePool *state_pool = nullptr);

  const SequenceState *get_sequence(uint64_t req_id) const;
  const MtpController &mtp_controller() const { return mtp_; }
  size_t num_waiting() const { return waiting_.size(); }
  size_t num_running() const { return running_.size(); }
  bool has_work() const { return !waiting_.empty() || !running_.empty(); }

private:
  Status admit_one(UnifiedStatePool *state_pool, cudaStream_t dma_stream);
  void release_sequence_resources(SequenceState &seq,
                                  UnifiedStatePool *state_pool);

  SchedulerConfig cfg_{};
  MtpController mtp_;
  uint64_t next_step_id_ = 1;

  std::unordered_map<uint64_t, SequenceState> seqs_;
  std::deque<uint64_t> waiting_;
  std::vector<uint64_t> running_;
};

} // namespace edgeng
