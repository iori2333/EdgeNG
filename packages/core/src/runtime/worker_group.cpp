#include "edgeng/runtime/worker_group.h"

#include <cuda_runtime.h>

#include <chrono>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace edgeng {

namespace {

inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
  _mm_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

// Hybrid spin duration before yielding to futex/condvar (keeps idle CPU at 0%
// while eliminating ~50-100 us OS futex wakeup latency on active decode loops).
constexpr int kWorkerSpinIters = 12000; // ~250 us on modern x86_64
constexpr int kMainSpinIters = 24000;   // ~500 us (covers MTP draft steps)

} // namespace

WorkerGroup::~WorkerGroup() { stop(); }

Status WorkerGroup::start(const std::vector<int> &device_ids) {
  if (started_) {
    return Status::error(-1, "WorkerGroup already started");
  }
  if (device_ids.empty()) {
    return Status::error(-1, "WorkerGroup requires at least one device");
  }

  device_ids_ = device_ids;
  statuses_.assign(device_ids.size(), Status::ok());
  active_task_ = nullptr;
  stopping_.store(false, std::memory_order_relaxed);
  generation_.store(0, std::memory_order_relaxed);
  remaining_.store(0, std::memory_order_relaxed);
  sleepers_.store(0, std::memory_order_relaxed);
  main_sleeping_.store(false, std::memory_order_relaxed);

  threads_.reserve(device_ids.size());
  for (size_t i = 0; i < device_ids.size(); ++i) {
    threads_.emplace_back(&WorkerGroup::worker_loop, this, static_cast<int>(i),
                          device_ids[i]);
  }
  started_ = true;

  // Bind CUDA context on each worker thread immediately.
  return run_all([](int, int dev_id) -> Status {
    cudaError_t err = cudaSetDevice(dev_id);
    if (err != cudaSuccess) {
      return Status::error(static_cast<int>(err), cudaGetErrorString(err));
    }
    return Status::ok();
  });
}

void WorkerGroup::stop() {
  if (!started_)
    return;
  {
    std::lock_guard<std::mutex> lock(mu_);
    stopping_.store(true, std::memory_order_seq_cst);
    generation_.fetch_add(1, std::memory_order_seq_cst);
  }
  cv_start_.notify_all();
  for (auto &t : threads_) {
    if (t.joinable())
      t.join();
  }
  threads_.clear();
  device_ids_.clear();
  statuses_.clear();
  started_ = false;
}

Status WorkerGroup::run_all(const TaskFn &task) {
  if (!started_) {
    return Status::error(-1, "WorkerGroup is not started");
  }
  active_task_ = &task;
  remaining_.store(static_cast<int>(device_ids_.size()),
                   std::memory_order_release);
  generation_.fetch_add(1, std::memory_order_seq_cst);

  // Only acquire mutex + futex-wake if at least one worker fell asleep.
  if (sleepers_.load(std::memory_order_seq_cst) > 0) {
    std::lock_guard<std::mutex> lock(mu_);
    cv_start_.notify_all();
  }

  // Hybrid spin-then-sleep wait for worker completion.
  for (int i = 0; i < kMainSpinIters; ++i) {
    if (remaining_.load(std::memory_order_acquire) == 0)
      break;
    cpu_relax();
  }
  if (remaining_.load(std::memory_order_acquire) != 0) {
    main_sleeping_.store(true, std::memory_order_seq_cst);
    if (remaining_.load(std::memory_order_seq_cst) != 0) {
      std::unique_lock<std::mutex> lock(mu_);
      cv_done_.wait(lock, [this]() {
        return remaining_.load(std::memory_order_acquire) == 0;
      });
    }
    main_sleeping_.store(false, std::memory_order_relaxed);
  }
  active_task_ = nullptr;

  for (const auto &st : statuses_) {
    if (!st.is_ok()) {
      return st;
    }
  }
  return Status::ok();
}

void WorkerGroup::worker_loop(int rank, int dev_id) {
  uint64_t seen_gen = 0;
  while (true) {
    uint64_t g = generation_.load(std::memory_order_acquire);
    if (g == seen_gen) {
      for (int i = 0; i < kWorkerSpinIters; ++i) {
        g = generation_.load(std::memory_order_acquire);
        if (g != seen_gen)
          break;
        cpu_relax();
      }
    }
    if (g == seen_gen) {
      sleepers_.fetch_add(1, std::memory_order_seq_cst);
      if (generation_.load(std::memory_order_seq_cst) == seen_gen &&
          !stopping_.load(std::memory_order_seq_cst)) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_start_.wait(lock, [this, seen_gen]() {
          return stopping_.load(std::memory_order_acquire) ||
                 generation_.load(std::memory_order_acquire) != seen_gen;
        });
      }
      sleepers_.fetch_sub(1, std::memory_order_seq_cst);
      g = generation_.load(std::memory_order_acquire);
    }

    if (stopping_.load(std::memory_order_acquire)) {
      return;
    }
    seen_gen = g;
    const TaskFn *task = active_task_;

    statuses_[static_cast<size_t>(rank)] = (*task)(rank, dev_id);

    if (remaining_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
      if (main_sleeping_.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lock(mu_);
        cv_done_.notify_one();
      }
    }
  }
}

} // namespace edgeng
