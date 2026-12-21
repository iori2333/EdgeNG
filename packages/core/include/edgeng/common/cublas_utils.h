#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <string>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/spi/types.h"

#define EDGENG_CUBLAS_CHECK(expr)                                              \
  do {                                                                         \
    cublasStatus_t st__ = (expr);                                              \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                       \
      return ::edgeng::Status::error(                                          \
          static_cast<int>(st__),                                              \
          std::string("cuBLAS error at ") + __FILE__ + ":" +                   \
              std::to_string(__LINE__) +                                       \
              " (" #expr "): code=" + std::to_string(static_cast<int>(st__))); \
    }                                                                          \
  } while (0)

namespace edgeng {

// Move-only RAII owner for a device-bound cuBLAS handle.
class CublasHandle {
public:
  CublasHandle() = default;
  ~CublasHandle() { reset(); }

  CublasHandle(const CublasHandle &) = delete;
  CublasHandle &operator=(const CublasHandle &) = delete;

  CublasHandle(CublasHandle &&other) noexcept
      : device_id_(other.device_id_), handle_(other.handle_) {
    other.device_id_ = -1;
    other.handle_ = nullptr;
  }

  CublasHandle &operator=(CublasHandle &&other) noexcept {
    if (this != &other) {
      reset();
      device_id_ = other.device_id_;
      handle_ = other.handle_;
      other.device_id_ = -1;
      other.handle_ = nullptr;
    }
    return *this;
  }

  Status create(int device_id, cudaStream_t stream = nullptr) {
    reset();
    CudaDeviceGuard guard(device_id);
    EDGENG_CUBLAS_CHECK(cublasCreate(&handle_));
    device_id_ = device_id;
    if (stream != nullptr) {
      EDGENG_CUBLAS_CHECK(cublasSetStream(handle_, stream));
    }
    return Status::ok();
  }

  void reset() noexcept {
    if (handle_ != nullptr) {
      CudaDeviceGuard guard(device_id_);
      cublasDestroy(handle_);
      handle_ = nullptr;
      device_id_ = -1;
    }
  }

  cublasHandle_t get() const noexcept { return handle_; }
  int device_id() const noexcept { return device_id_; }
  explicit operator bool() const noexcept { return handle_ != nullptr; }

private:
  int device_id_ = -1;
  cublasHandle_t handle_ = nullptr;
};

} // namespace edgeng
