#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "edgeng/spi/types.h"

#define EDGENG_CUDA_CHECK(expr)                                                \
  do {                                                                         \
    cudaError_t err__ = (expr);                                                \
    if (err__ != cudaSuccess) {                                                \
      return ::edgeng::Status::error(                                          \
          static_cast<int>(err__),                                             \
          std::string("CUDA error at ") + __FILE__ + ":" +                     \
              std::to_string(__LINE__) +                                       \
              " (" #expr "): " + cudaGetErrorString(err__));                   \
    }                                                                          \
  } while (0)

#define EDGENG_CUDA_ABORT(expr)                                                \
  do {                                                                         \
    cudaError_t err__ = (expr);                                                \
    if (err__ != cudaSuccess) {                                                \
      std::fprintf(stderr, "Fatal CUDA error at %s:%d (%s): %s\n", __FILE__,   \
                   __LINE__, #expr, cudaGetErrorString(err__));                \
      std::abort();                                                            \
    }                                                                          \
  } while (0)

namespace edgeng {

class CudaDeviceGuard {
public:
  explicit CudaDeviceGuard(int device_id) {
    cudaGetDevice(&prev_device_);
    if (prev_device_ != device_id) {
      cudaSetDevice(device_id);
      switched_ = true;
    }
  }
  ~CudaDeviceGuard() {
    if (switched_ && prev_device_ >= 0) {
      cudaSetDevice(prev_device_);
    }
  }
  CudaDeviceGuard(const CudaDeviceGuard &) = delete;
  CudaDeviceGuard &operator=(const CudaDeviceGuard &) = delete;

private:
  int prev_device_ = -1;
  bool switched_ = false;
};

class CudaStream {
public:
  CudaStream() = default;
  ~CudaStream() { reset(); }

  CudaStream(const CudaStream &) = delete;
  CudaStream &operator=(const CudaStream &) = delete;

  CudaStream(CudaStream &&other) noexcept
      : device_id_(other.device_id_), stream_(other.stream_) {
    other.device_id_ = -1;
    other.stream_ = nullptr;
  }

  CudaStream &operator=(CudaStream &&other) noexcept {
    if (this != &other) {
      reset();
      device_id_ = other.device_id_;
      stream_ = other.stream_;
      other.device_id_ = -1;
      other.stream_ = nullptr;
    }
    return *this;
  }

  Status create(int device_id, unsigned int flags = cudaStreamNonBlocking) {
    reset();
    CudaDeviceGuard guard(device_id);
    EDGENG_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, flags));
    device_id_ = device_id;
    return Status::ok();
  }

  Status create_with_priority(int device_id, int priority,
                              unsigned int flags = cudaStreamNonBlocking) {
    reset();
    CudaDeviceGuard guard(device_id);
    EDGENG_CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, flags, priority));
    device_id_ = device_id;
    return Status::ok();
  }

  void reset() {
    if (stream_ != nullptr) {
      CudaDeviceGuard guard(device_id_);
      cudaStreamDestroy(stream_);
      stream_ = nullptr;
      device_id_ = -1;
    }
  }

  cudaStream_t get() const noexcept { return stream_; }
  int device_id() const noexcept { return device_id_; }
  explicit operator bool() const noexcept { return stream_ != nullptr; }

  Status synchronize() const {
    if (stream_ == nullptr)
      return Status::ok();
    CudaDeviceGuard guard(device_id_);
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return Status::ok();
  }

private:
  int device_id_ = -1;
  cudaStream_t stream_ = nullptr;
};

class CudaEvent {
public:
  CudaEvent() = default;
  ~CudaEvent() { reset(); }

  CudaEvent(const CudaEvent &) = delete;
  CudaEvent &operator=(const CudaEvent &) = delete;

  CudaEvent(CudaEvent &&other) noexcept
      : device_id_(other.device_id_), event_(other.event_) {
    other.device_id_ = -1;
    other.event_ = nullptr;
  }

  CudaEvent &operator=(CudaEvent &&other) noexcept {
    if (this != &other) {
      reset();
      device_id_ = other.device_id_;
      event_ = other.event_;
      other.device_id_ = -1;
      other.event_ = nullptr;
    }
    return *this;
  }

  Status create(int device_id, unsigned int flags = cudaEventDefault) {
    reset();
    CudaDeviceGuard guard(device_id);
    EDGENG_CUDA_CHECK(cudaEventCreateWithFlags(&event_, flags));
    device_id_ = device_id;
    return Status::ok();
  }

  void reset() {
    if (event_ != nullptr) {
      CudaDeviceGuard guard(device_id_);
      cudaEventDestroy(event_);
      event_ = nullptr;
      device_id_ = -1;
    }
  }

  cudaEvent_t get() const noexcept { return event_; }
  int device_id() const noexcept { return device_id_; }
  explicit operator bool() const noexcept { return event_ != nullptr; }

private:
  int device_id_ = -1;
  cudaEvent_t event_ = nullptr;
};

// Move-only RAII owner for a device-side `cudaMalloc` allocation.
template <typename T> class DeviceBuffer {
public:
  DeviceBuffer() = default;
  ~DeviceBuffer() { reset(); }

  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;

  DeviceBuffer(DeviceBuffer &&other) noexcept
      : device_id_(other.device_id_), ptr_(other.ptr_), count_(other.count_) {
    other.device_id_ = -1;
    other.ptr_ = nullptr;
    other.count_ = 0;
  }

  DeviceBuffer &operator=(DeviceBuffer &&other) noexcept {
    if (this != &other) {
      reset();
      device_id_ = other.device_id_;
      ptr_ = other.ptr_;
      count_ = other.count_;
      other.device_id_ = -1;
      other.ptr_ = nullptr;
      other.count_ = 0;
    }
    return *this;
  }

  Status allocate(int device_id, size_t count) {
    reset();
    if (count == 0) {
      device_id_ = device_id;
      return Status::ok();
    }
    CudaDeviceGuard guard(device_id);
    T *raw = nullptr;
    EDGENG_CUDA_CHECK(cudaMalloc(&raw, count * sizeof(T)));
    device_id_ = device_id;
    ptr_ = raw;
    count_ = count;
    return Status::ok();
  }

  Status allocate_zeroed(int device_id, size_t count,
                         cudaStream_t stream = nullptr) {
    EDGENG_TRY(allocate(device_id, count));
    if (ptr_ != nullptr) {
      CudaDeviceGuard guard(device_id_);
      if (stream != nullptr) {
        EDGENG_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, bytes(), stream));
      } else {
        EDGENG_CUDA_CHECK(cudaMemset(ptr_, 0, bytes()));
      }
    }
    return Status::ok();
  }

  void reset() noexcept {
    if (ptr_ != nullptr) {
      CudaDeviceGuard guard(device_id_);
      cudaFree(ptr_);
      ptr_ = nullptr;
      count_ = 0;
      device_id_ = -1;
    }
  }

  T *data() noexcept { return ptr_; }
  const T *data() const noexcept { return ptr_; }
  size_t size() const noexcept { return count_; }
  size_t bytes() const noexcept { return count_ * sizeof(T); }
  bool empty() const noexcept { return count_ == 0; }
  int device_id() const noexcept { return device_id_; }
  explicit operator bool() const noexcept { return ptr_ != nullptr; }

private:
  int device_id_ = -1;
  T *ptr_ = nullptr;
  size_t count_ = 0;
};

// Move-only RAII owner for a pinned/mapped `cudaHostAlloc` buffer.
template <typename T> class PinnedHostBuffer {
public:
  PinnedHostBuffer() = default;
  ~PinnedHostBuffer() { reset(); }

  PinnedHostBuffer(const PinnedHostBuffer &) = delete;
  PinnedHostBuffer &operator=(const PinnedHostBuffer &) = delete;

  PinnedHostBuffer(PinnedHostBuffer &&other) noexcept
      : ptr_(other.ptr_), count_(other.count_) {
    other.ptr_ = nullptr;
    other.count_ = 0;
  }

  PinnedHostBuffer &operator=(PinnedHostBuffer &&other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = other.ptr_;
      count_ = other.count_;
      other.ptr_ = nullptr;
      other.count_ = 0;
    }
    return *this;
  }

  Status allocate(size_t count, unsigned int flags = cudaHostAllocDefault) {
    reset();
    if (count == 0)
      return Status::ok();
    T *raw = nullptr;
    EDGENG_CUDA_CHECK(cudaHostAlloc(&raw, count * sizeof(T), flags));
    ptr_ = raw;
    count_ = count;
    return Status::ok();
  }

  template <typename U = T>
  Status device_ptr(int device_id, U *&out_dev_ptr) const {
    out_dev_ptr = nullptr;
    if (ptr_ == nullptr)
      return Status::ok();
    CudaDeviceGuard guard(device_id);
    EDGENG_CUDA_CHECK(cudaHostGetDevicePointer(
        reinterpret_cast<void **>(&out_dev_ptr), static_cast<void *>(ptr_), 0));
    return Status::ok();
  }

  void reset() noexcept {
    if (ptr_ != nullptr) {
      cudaFreeHost(ptr_);
      ptr_ = nullptr;
      count_ = 0;
    }
  }

  T *data() noexcept { return ptr_; }
  const T *data() const noexcept { return ptr_; }
  T &operator[](size_t i) noexcept { return ptr_[i]; }
  const T &operator[](size_t i) const noexcept { return ptr_[i]; }
  size_t size() const noexcept { return count_; }
  size_t bytes() const noexcept { return count_ * sizeof(T); }
  bool empty() const noexcept { return count_ == 0; }
  explicit operator bool() const noexcept { return ptr_ != nullptr; }

private:
  T *ptr_ = nullptr;
  size_t count_ = 0;
};

Status probe_devices(std::vector<DeviceInfo> &out_devices);
bool can_access_peer(int src_device, int dst_device);

} // namespace edgeng
