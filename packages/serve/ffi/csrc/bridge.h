#pragma once

#include <cstdint>
#include <memory>

#include "edgeng/runtime/async_serving_engine.h"
#include "rust/cxx.h"

namespace edgeng::ffi {

struct FfiEngineConfig;
struct FfiSamplingParams;
struct FfiImageInput;
struct FfiTokenEvent;
struct FfiServingMetrics;

// Thin cxx-compatible wrapper around `edgeng::AsyncServingEngine`.
// Thread-safe runtime methods (`submit`, `cancel`, `cancel_all`,
// `drain_events`, `metrics`, `event_fd`, `stop`) are exposed as `const` so Rust
// can share `EngineHandle` behind `Arc` without an outer mutex.
class EngineHandle {
public:
  EngineHandle() = default;
  ~EngineHandle() = default;

  void start(const FfiEngineConfig &cfg, rust::Str plugin_so_path);
  void stop() const;
  int32_t event_fd() const;

  uint64_t submit(rust::Slice<const int32_t> prompt_ids,
                  rust::Slice<const FfiImageInput> images,
                  const FfiSamplingParams &params) const;

  void cancel(uint64_t req_id) const;
  void cancel_all() const noexcept;
  rust::Vec<FfiTokenEvent> drain_events() const;
  FfiServingMetrics metrics() const;

private:
  mutable AsyncServingEngine engine_;
};

std::unique_ptr<EngineHandle> new_engine();
rust::Vec<rust::String> list_backends();
void validate_parallel_plan(rust::Str json_text,
                            rust::Slice<const rust::String> overrides);

} // namespace edgeng::ffi
