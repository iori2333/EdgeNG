#include "edgeng/memory/arena.h"

#include <cuda_runtime.h>

#include "edgeng/common/cuda_utils.h"

namespace edgeng {

namespace {
constexpr size_t align_up(size_t value, size_t alignment) {
  return (value + alignment - 1) & ~(alignment - 1);
}
} // namespace

StaticArena::~StaticArena() { release(); }

Status StaticArena::init(int device_id, size_t capacity_bytes) {
  release();
  if (capacity_bytes == 0) {
    return Status::error(-1, "StaticArena capacity must be positive");
  }
  CudaDeviceGuard guard(device_id);
  void *ptr = nullptr;
  EDGENG_CUDA_CHECK(cudaMalloc(&ptr, capacity_bytes));
  device_id_ = device_id;
  base_ = static_cast<uint8_t *>(ptr);
  capacity_bytes_ = capacity_bytes;
  offset_ = 0;
  return Status::ok();
}

void StaticArena::release() {
  if (base_ != nullptr) {
    CudaDeviceGuard guard(device_id_);
    cudaFree(base_);
    base_ = nullptr;
    device_id_ = -1;
    capacity_bytes_ = 0;
    offset_ = 0;
  }
}

void *StaticArena::allocate(size_t bytes, size_t alignment) {
  if (base_ == nullptr || alignment == 0 ||
      (alignment & (alignment - 1)) != 0) {
    return nullptr;
  }
  const size_t aligned = align_up(offset_, alignment);
  if (aligned > capacity_bytes_ || bytes > capacity_bytes_ - aligned) {
    return nullptr;
  }
  offset_ = aligned + bytes;
  return base_ + aligned;
}

void StaticArena::reset() { offset_ = 0; }

void StaticArena::restore(size_t saved_mark) {
  if (saved_mark <= offset_) {
    offset_ = saved_mark;
  }
}

} // namespace edgeng
