#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// Move-only RAII owner for pinned DMA-staging host memory (`cudaHostAlloc`).
// For zero-copy GPU-accessible Unified Virtual Address memory, use `UvaBuffer`.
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

// Move-only RAII owner for zero-copy host-pinned memory mapped into GPU
// Unified Virtual Address (UVA) space (`cudaHostAllocMapped |
// cudaHostAllocPortable`). Keeps host and per-device UVA pointers strictly
// synchronized across allocation, move, and destruction.
template <typename T> class UvaBuffer {
public:
  static constexpr int kMaxCachedDevices = 16;

  UvaBuffer() = default;
  ~UvaBuffer() { reset(); }

  UvaBuffer(const UvaBuffer &) = delete;
  UvaBuffer &operator=(const UvaBuffer &) = delete;

  UvaBuffer(UvaBuffer &&other) noexcept
      : host_ptr_(other.host_ptr_), default_dev_ptr_(other.default_dev_ptr_),
        count_(other.count_), dev_ptrs_(other.dev_ptrs_) {
    other.host_ptr_ = nullptr;
    other.default_dev_ptr_ = nullptr;
    other.count_ = 0;
    other.dev_ptrs_.fill(nullptr);
  }

  UvaBuffer &operator=(UvaBuffer &&other) noexcept {
    if (this != &other) {
      reset();
      host_ptr_ = other.host_ptr_;
      default_dev_ptr_ = other.default_dev_ptr_;
      count_ = other.count_;
      dev_ptrs_ = other.dev_ptrs_;
      other.host_ptr_ = nullptr;
      other.default_dev_ptr_ = nullptr;
      other.count_ = 0;
      other.dev_ptrs_.fill(nullptr);
    }
    return *this;
  }

  Status allocate(size_t count, unsigned int extra_flags = 0) {
    reset();
    if (count == 0)
      return Status::ok();
    T *raw = nullptr;
    const unsigned int flags =
        cudaHostAllocMapped | cudaHostAllocPortable | extra_flags;
    EDGENG_CUDA_CHECK(cudaHostAlloc(&raw, count * sizeof(T), flags));
    T *dev = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(reinterpret_cast<void **>(&dev),
                                               static_cast<void *>(raw), 0);
    if (err != cudaSuccess) {
      cudaFreeHost(raw);
      return Status::error(static_cast<int>(err),
                           std::string("cudaHostGetDevicePointer failed: ") +
                               cudaGetErrorString(err));
    }
    host_ptr_ = raw;
    default_dev_ptr_ = dev;
    count_ = count;
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev >= 0 &&
        cur_dev < kMaxCachedDevices) {
      dev_ptrs_[static_cast<size_t>(cur_dev)] = dev;
    }
    return Status::ok();
  }

  Status allocate_for_device(int device_id, size_t count,
                             unsigned int extra_flags = 0) {
    CudaDeviceGuard guard(device_id);
    return allocate(count, extra_flags);
  }

  Status allocate_for_devices(const std::vector<int> &device_ids, size_t count,
                              unsigned int extra_flags = 0) {
    if (device_ids.empty())
      return allocate(count, extra_flags);
    EDGENG_TRY(allocate_for_device(device_ids[0], count, extra_flags));
    for (size_t i = 1; i < device_ids.size(); ++i) {
      T *mapped = nullptr;
      auto st = map_device(device_ids[i], mapped);
      if (!st.is_ok()) {
        reset();
        return st;
      }
    }
    return Status::ok();
  }

  Status map_device(int device_id, T *&out_dev_ptr) {
    out_dev_ptr = nullptr;
    if (host_ptr_ == nullptr)
      return Status::ok();
    if (device_id >= 0 && device_id < kMaxCachedDevices &&
        dev_ptrs_[static_cast<size_t>(device_id)] != nullptr) {
      out_dev_ptr = dev_ptrs_[static_cast<size_t>(device_id)];
      return Status::ok();
    }
    CudaDeviceGuard guard(device_id);
    T *dev = nullptr;
    EDGENG_CUDA_CHECK(cudaHostGetDevicePointer(
        reinterpret_cast<void **>(&dev), static_cast<void *>(host_ptr_), 0));
    if (device_id >= 0 && device_id < kMaxCachedDevices) {
      dev_ptrs_[static_cast<size_t>(device_id)] = dev;
    }
    out_dev_ptr = dev;
    return Status::ok();
  }

  void zero() noexcept {
    if (host_ptr_ != nullptr) {
      std::memset(host_ptr_, 0, bytes());
    }
  }

  void reset() noexcept {
    if (host_ptr_ != nullptr) {
      cudaFreeHost(host_ptr_);
      host_ptr_ = nullptr;
    }
    default_dev_ptr_ = nullptr;
    count_ = 0;
    dev_ptrs_.fill(nullptr);
  }

  T *host_data() noexcept { return host_ptr_; }
  const T *host_data() const noexcept { return host_ptr_; }
  T &operator[](size_t i) noexcept { return host_ptr_[i]; }
  const T &operator[](size_t i) const noexcept { return host_ptr_[i]; }

  T *device_data() noexcept { return default_dev_ptr_; }
  const T *device_data() const noexcept { return default_dev_ptr_; }
  T *device_data(int device_id) noexcept {
    if (device_id >= 0 && device_id < kMaxCachedDevices &&
        dev_ptrs_[static_cast<size_t>(device_id)] != nullptr) {
      return dev_ptrs_[static_cast<size_t>(device_id)];
    }
    return default_dev_ptr_;
  }
  const T *device_data(int device_id) const noexcept {
    if (device_id >= 0 && device_id < kMaxCachedDevices &&
        dev_ptrs_[static_cast<size_t>(device_id)] != nullptr) {
      return dev_ptrs_[static_cast<size_t>(device_id)];
    }
    return default_dev_ptr_;
  }

  size_t size() const noexcept { return count_; }
  size_t bytes() const noexcept { return count_ * sizeof(T); }
  bool empty() const noexcept { return count_ == 0; }
  explicit operator bool() const noexcept { return host_ptr_ != nullptr; }

private:
  T *host_ptr_ = nullptr;
  T *default_dev_ptr_ = nullptr;
  size_t count_ = 0;
  std::array<T *, kMaxCachedDevices> dev_ptrs_{};
};

Status probe_devices(std::vector<DeviceInfo> &out_devices);
bool can_access_peer(int src_device, int dst_device);

} // namespace edgeng
