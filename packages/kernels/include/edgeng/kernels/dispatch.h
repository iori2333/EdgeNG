#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

#include "edgeng/kernels/backend.h"
#include "edgeng/spi/types.h"

#ifdef EDGENG_KERNELS_HAS_SM86
#include "edgeng/kernels/arch/sm86.h"
#endif

namespace edgeng::kernels {

// Returns the name of the compiled SM backend selected for `sm_arch`,
// or nullptr if no compiled backend supports `sm_arch`.
const char *selected_arch_name(int32_t sm_arch);

// Top-level architecture dispatcher.
// Called ONCE at initialization (`init()` / test `main()`), passing a concrete
// `final` backend object (e.g. `Sm86KernelBackend`) to `fn` so every inner
// kernel call devirtualizes directly to a static call with zero vtable cost.
template <typename Fn> Status dispatch_arch(int32_t sm_arch, Fn &&fn) {
#ifdef EDGENG_KERNELS_HAS_SM120
  if (sm_arch >= 120) {
    return fn(Sm120KernelBackend{});
  }
#endif
#ifdef EDGENG_KERNELS_HAS_SM89
  if (sm_arch >= 89) {
    return fn(Sm89KernelBackend{});
  }
#endif
#ifdef EDGENG_KERNELS_HAS_SM86
  if (sm_arch >= 86) {
    return fn(Sm86KernelBackend{});
  }
#endif
  return Status::error(-1, "No compiled kernel backend for sm_" +
                               std::to_string(sm_arch));
}

template <typename Fn> Status dispatch_device_arch(int32_t device_id, Fn &&fn) {
  cudaDeviceProp prop{};
  cudaError_t err = cudaGetDeviceProperties(&prop, device_id);
  if (err != cudaSuccess) {
    return Status::error(static_cast<int32_t>(err),
                         std::string("cudaGetDeviceProperties failed: ") +
                             cudaGetErrorString(err));
  }
  return dispatch_arch(prop.major * 10 + prop.minor, static_cast<Fn &&>(fn));
}

template <typename Fn> Status dispatch_current_device_arch(Fn &&fn) {
  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) {
    return Status::error(static_cast<int32_t>(err),
                         std::string("cudaGetDevice failed: ") +
                             cudaGetErrorString(err));
  }
  return dispatch_device_arch(dev, static_cast<Fn &&>(fn));
}

} // namespace edgeng::kernels
