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

  void reset() {
    if (stream_ != nullptr) {
      CudaDeviceGuard guard(device_id_);
      cudaStreamDestroy(stream_);
      stream_ = nullptr;
      device_id_ = -1;
    }
  }

  cudaStream_t get() const { return stream_; }
  int device_id() const { return device_id_; }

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

  cudaEvent_t get() const { return event_; }

private:
  int device_id_ = -1;
  cudaEvent_t event_ = nullptr;
};

Status probe_devices(std::vector<DeviceInfo> &out_devices);
bool can_access_peer(int src_device, int dst_device);

} // namespace edgeng
