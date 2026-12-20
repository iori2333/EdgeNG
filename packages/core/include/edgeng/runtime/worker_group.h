#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "edgeng/spi/types.h"

namespace edgeng {

// Single-process, 1-thread-per-GPU worker pool for low-latency multi-GPU
// orchestration without inter-process IPC overhead.
class WorkerGroup {
public:
  using TaskFn = std::function<Status(int rank, int device_id)>;

  WorkerGroup() = default;
  ~WorkerGroup();

  WorkerGroup(const WorkerGroup &) = delete;
  WorkerGroup &operator=(const WorkerGroup &) = delete;

  Status start(const std::vector<int> &device_ids);
  void stop();

  // Executes `task` concurrently across all GPU worker threads and waits until
  // every worker finishes. Returns the first error status if any rank fails.
  Status run_all(const TaskFn &task);

  int world_size() const { return static_cast<int>(device_ids_.size()); }
  int device_id(int rank) const {
    return device_ids_[static_cast<size_t>(rank)];
  }

private:
  void worker_loop(int rank, int dev_id);

  std::vector<int> device_ids_;
  std::vector<std::thread> threads_;
  std::vector<Status> statuses_;

  std::mutex mu_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  const TaskFn *active_task_ = nullptr;
  std::atomic<uint64_t> generation_{0};
  std::atomic<int> remaining_{0};
  std::atomic<int> sleepers_{0};
  std::atomic<bool> main_sleeping_{false};
  std::atomic<bool> stopping_{false};
  bool started_ = false;
};

} // namespace edgeng
