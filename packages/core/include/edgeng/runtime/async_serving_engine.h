#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>

#include "edgeng/spi/serving_engine.h"

namespace edgeng {

// Model-agnostic asynchronous C++20 inference engine bridge backed by Linux
// `eventfd` so Python AsyncIO (`loop.add_reader`) wakes up with <10 us latency
// and zero GIL contention on the C++ GPU execution thread.
class AsyncServingEngine {
public:
  AsyncServingEngine() = default;
  ~AsyncServingEngine();

  AsyncServingEngine(const AsyncServingEngine &) = delete;
  AsyncServingEngine &operator=(const AsyncServingEngine &) = delete;

  // Instantiates the requested model backend via `ServingBackendRegistry`
  // (optionally dlopening `plugin_so_path` first if provided), initializes the
  // GPUs, creates the Linux `eventfd`, and spawns the C++ worker thread.
  Status start(const ServingEngineConfig &cfg,
               const std::string &plugin_so_path = "");

  void stop();

  // Returns the non-blocking Linux eventfd for `asyncio.loop.add_reader`.
  int event_fd() const { return event_fd_; }

  // Submits a generation request (non-blocking) and returns its `req_id`.
  uint64_t submit(std::vector<int32_t> prompt_ids,
                  std::vector<OwnedImageInput> images, SamplingParams params);

  // Cancels an active or queued request immediately (preempts GPU within
  // <10ms).
  void cancel(uint64_t req_id);

  // Lock-free, signal-safe cancellation of all currently queued, prefilling,
  // and active requests (used during graceful SIGINT/SIGTERM shutdown).
  void cancel_all() noexcept;

  // Drains all queued TokenEvents and clears the eventfd counter.
  std::vector<TokenEvent> drain_events();

  ServingMetrics metrics() const;

private:
  struct PendingRequest {
    uint64_t req_id = 0;
    std::vector<int32_t> prompt_ids;
    std::vector<OwnedImageInput> images;
    SamplingParams params;
  };

  void worker_main();
  void push_event(TokenEvent ev);
  bool is_cancelled(uint64_t req_id);

  ServingEngineConfig cfg_;
  std::unique_ptr<IServingBackend> backend_;
  void *plugin_handle_ = nullptr;

  int event_fd_ = -1;
  std::thread worker_;
  std::atomic<bool> stopping_{false};
  std::atomic<uint64_t> next_req_id_{1};
  std::atomic<uint64_t> cancel_all_watermark_{0};

  std::mutex req_mu_;
  std::condition_variable req_cv_;
  std::deque<PendingRequest> req_queue_;
  std::unordered_set<uint64_t> cancelled_ids_;

  std::mutex ev_mu_;
  std::vector<TokenEvent> ev_queue_;

  mutable std::mutex metrics_mu_;
  ServingMetrics metrics_;
  double total_decode_ms_ = 0.0;
};

} // namespace edgeng
