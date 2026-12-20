#include "edgeng/runtime/worker_group.h"

#include <cuda_runtime.h>

namespace edgeng {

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
  stopping_ = false;
  generation_ = 0;
  remaining_ = 0;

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
    stopping_ = true;
    ++generation_;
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
  {
    std::lock_guard<std::mutex> lock(mu_);
    current_task_ = task;
    remaining_ = static_cast<int>(device_ids_.size());
    ++generation_;
  }
  cv_start_.notify_all();

  std::unique_lock<std::mutex> lock(mu_);
  cv_done_.wait(lock, [this]() { return remaining_ == 0; });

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
    TaskFn task;
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_start_.wait(lock,
                     [this, seen_gen]() { return generation_ != seen_gen; });
      if (stopping_) {
        return;
      }
      seen_gen = generation_;
      task = current_task_;
    }

    statuses_[static_cast<size_t>(rank)] = task(rank, dev_id);

    {
      std::lock_guard<std::mutex> lock(mu_);
      --remaining_;
      if (remaining_ == 0) {
        cv_done_.notify_one();
      }
    }
  }
}

} // namespace edgeng
