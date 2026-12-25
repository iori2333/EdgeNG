#pragma once

#include <type_traits>

#include "edgeng/kernels/dispatch.h"
#include "edgeng/models/qwen4_moe/arch_ops.h"

#ifdef EDGENG_QWEN4_HAS_SM86
#include "edgeng/models/qwen4_moe/arch/sm86.h"
#endif

namespace edgeng::models::qwen4_moe {

template <typename KernelsT> struct Qwen4BackendFor;

#ifdef EDGENG_QWEN4_HAS_SM86
template <> struct Qwen4BackendFor<kernels::Sm86KernelBackend> {
  using Type = Sm86Qwen4Backend;
};
#endif

// Explicit template instantiation helper invoked at the end of qwen4_moe
// implementation `.cu` files so each translation unit compiles in parallel
// for every enabled SM architecture.
#ifdef EDGENG_QWEN4_HAS_SM86
#define EDGENG_INSTANTIATE_QWEN4_SM86(Macro)                                   \
  Macro(::edgeng::kernels::Sm86KernelBackend,                                  \
        ::edgeng::models::qwen4_moe::Sm86Qwen4Backend)
#else
#define EDGENG_INSTANTIATE_QWEN4_SM86(Macro)
#endif

#define EDGENG_FOR_EACH_QWEN4_ARCH(Macro) EDGENG_INSTANTIATE_QWEN4_SM86(Macro)

// Top-level compile-time dispatcher yielding BOTH `final` backend objects
// `(kops, qops)` so every generic & Qwen4-specific kernel call devirtualizes.
template <typename Fn> Status dispatch_qwen4_arch(int32_t sm_arch, Fn &&fn) {
  return kernels::dispatch_arch(sm_arch, [&](auto kops) {
    using KernelsT = std::decay_t<decltype(kops)>;
    using Qwen4T = typename Qwen4BackendFor<KernelsT>::Type;
    return fn(kops, Qwen4T{});
  });
}

template <typename Fn>
Status dispatch_device_qwen4_arch(int32_t device_id, Fn &&fn) {
  return kernels::dispatch_device_arch(device_id, [&](auto kops) {
    using KernelsT = std::decay_t<decltype(kops)>;
    using Qwen4T = typename Qwen4BackendFor<KernelsT>::Type;
    return fn(kops, Qwen4T{});
  });
}

template <typename Fn> Status dispatch_current_device_qwen4_arch(Fn &&fn) {
  return kernels::dispatch_current_device_arch([&](auto kops) {
    using KernelsT = std::decay_t<decltype(kops)>;
    using Qwen4T = typename Qwen4BackendFor<KernelsT>::Type;
    return fn(kops, Qwen4T{});
  });
}

} // namespace edgeng::models::qwen4_moe
