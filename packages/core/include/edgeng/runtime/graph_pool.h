#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <unordered_map>

#include "edgeng/spi/types.h"

namespace edgeng {

// Strongly-typed lookup key for bucketed whole-step CUDA Graphs.
// `tag` is a model-defined category ID (keeping core model-agnostic while
// eliminating magic integer offsets in `batch_size`).
struct GraphKey {
  StepKind kind = StepKind::DecodeVerify;
  uint16_t tag = 0;
  int32_t batch_size = 1;
  int32_t num_tokens = 1;
  int32_t sub_id = 0;
  uint32_t variant_id = 0;

  bool operator==(const GraphKey &) const = default;
};

struct GraphKeyHash {
  size_t operator()(const GraphKey &k) const noexcept {
    uint64_t h = static_cast<uint64_t>(k.kind);
    h = (h * 1315423911ULL) ^ static_cast<uint64_t>(k.tag);
    h = (h * 1315423911ULL) ^ static_cast<uint64_t>(k.batch_size);
    h = (h * 1315423911ULL) ^ static_cast<uint64_t>(k.num_tokens);
    h = (h * 1315423911ULL) ^ static_cast<uint64_t>(k.sub_id);
    h = (h * 1315423911ULL) ^ static_cast<uint64_t>(k.variant_id);
    return static_cast<size_t>(h);
  }
};

// Device-side loop controller kernel for CUDA 13.5 WHILE conditional graphs.
// Increments `*d_step_counter`; sets conditional handle to 0 when
// `*d_step_counter >= *d_max_steps` OR (`d_stop_flag != nullptr && *d_stop_flag
// != 0`), terminating the device-side WHILE loop with zero CPU intervention.
Status launch_while_loop_gate(cudaGraphConditionalHandle handle,
                              int32_t *d_step_counter,
                              const int32_t *d_max_steps,
                              const int32_t *d_stop_flag, cudaStream_t stream);

// Resets `*d_step_counter = 0` inside a graph prologue before a WHILE node.
Status launch_reset_counter(int32_t *d_step_counter, cudaStream_t stream);

// Bucketed CUDA Graph cache supporting standard stream-captured graphs and
// CUDA 13.5 device-side WHILE conditional graphs (e.g. MTP draft rollouts).
class CudaGraphPool {
public:
  using CaptureFn = std::function<Status(cudaStream_t stream)>;
  using WhileBodyFn =
      std::function<Status(cudaStream_t stream, cudaGraphConditionalHandle h)>;

  CudaGraphPool() = default;
  ~CudaGraphPool();

  CudaGraphPool(const CudaGraphPool &) = delete;
  CudaGraphPool &operator=(const CudaGraphPool &) = delete;

  void set_device(int device_id) { device_id_ = device_id; }
  int device_id() const { return device_id_; }

  bool contains(const GraphKey &key) const;
  size_t size() const { return entries_.size(); }

  // Captures `fn` on `stream` if `key` is not cached, then instantiates it.
  // Does NOT automatically launch the newly captured graph.
  Status capture(const GraphKey &key, cudaStream_t stream, const CaptureFn &fn);

  // Captures a CUDA 13.5 WHILE conditional graph: optional `prologue` runs once
  // before the loop, and `body` runs repeatedly while the conditional handle is
  // non-zero (initial default value = 1 on every graph launch).
  Status capture_while(const GraphKey &key, cudaStream_t stream,
                       const CaptureFn &prologue, const WhileBodyFn &body);

  // Launches an already-captured graph on `stream`.
  Status launch(const GraphKey &key, cudaStream_t stream) const;

  // Captures if missing, then launches on `stream`.
  Status launch_or_capture(const GraphKey &key, cudaStream_t stream,
                           const CaptureFn &fn);

  void clear();

private:
  struct Entry {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
  };

  int device_id_ = 0;
  std::unordered_map<GraphKey, Entry, GraphKeyHash> entries_;
};

} // namespace edgeng
