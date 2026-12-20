#include "edgeng/runtime/graph_pool.h"

#include "edgeng/common/cuda_utils.h"

namespace edgeng {

namespace {

__global__ void reset_counter_kernel(int32_t *counter) { *counter = 0; }

__global__ void while_loop_gate_kernel(cudaGraphConditionalHandle handle,
                                       int32_t *step_counter,
                                       const int32_t *max_steps,
                                       const int32_t *stop_flag) {
  const int32_t next_step = (*step_counter) + 1;
  *step_counter = next_step;
  const int32_t limit = *max_steps;
  const bool early_stop = (stop_flag != nullptr) && (*stop_flag != 0);
  if (next_step >= limit || early_stop) {
    cudaGraphSetConditional(handle, 0u);
  }
}

} // namespace

Status launch_reset_counter(int32_t *d_step_counter, cudaStream_t stream) {
  if (!d_step_counter) {
    return Status::error(-1, "d_step_counter is null");
  }
  reset_counter_kernel<<<1, 1, 0, stream>>>(d_step_counter);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

Status launch_while_loop_gate(cudaGraphConditionalHandle handle,
                              int32_t *d_step_counter,
                              const int32_t *d_max_steps,
                              const int32_t *d_stop_flag, cudaStream_t stream) {
  if (!d_step_counter || !d_max_steps) {
    return Status::error(-1, "d_step_counter or d_max_steps is null");
  }
  while_loop_gate_kernel<<<1, 1, 0, stream>>>(handle, d_step_counter,
                                              d_max_steps, d_stop_flag);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

CudaGraphPool::~CudaGraphPool() { clear(); }

void CudaGraphPool::clear() {
  if (entries_.empty())
    return;
  CudaDeviceGuard guard(device_id_);
  for (auto &kv : entries_) {
    if (kv.second.exec != nullptr) {
      cudaGraphExecDestroy(kv.second.exec);
    }
    if (kv.second.graph != nullptr) {
      cudaGraphDestroy(kv.second.graph);
    }
  }
  entries_.clear();
}

bool CudaGraphPool::contains(const GraphKey &key) const {
  return entries_.find(key) != entries_.end();
}

Status CudaGraphPool::capture(const GraphKey &key, cudaStream_t stream,
                              const CaptureFn &fn) {
  CudaDeviceGuard guard(device_id_);
  auto old = entries_.find(key);
  if (old != entries_.end()) {
    if (old->second.exec)
      cudaGraphExecDestroy(old->second.exec);
    if (old->second.graph)
      cudaGraphDestroy(old->second.graph);
    entries_.erase(old);
  }

  EDGENG_CUDA_CHECK(
      cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  Status fn_st = fn(stream);
  cudaGraph_t graph = nullptr;
  cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
  if (!fn_st.is_ok()) {
    if (graph != nullptr)
      cudaGraphDestroy(graph);
    return fn_st;
  }
  if (end_err != cudaSuccess) {
    if (graph != nullptr)
      cudaGraphDestroy(graph);
    return Status::error(static_cast<int>(end_err),
                         std::string("cudaStreamEndCapture failed: ") +
                             cudaGetErrorString(end_err));
  }

  cudaGraphExec_t exec = nullptr;
  cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, 0);
  if (inst_err != cudaSuccess) {
    cudaGraphDestroy(graph);
    return Status::error(static_cast<int>(inst_err),
                         std::string("cudaGraphInstantiate failed: ") +
                             cudaGetErrorString(inst_err));
  }

  entries_.emplace(key, Entry{graph, exec});
  return Status::ok();
}

Status CudaGraphPool::capture_while(const GraphKey &key, cudaStream_t stream,
                                    const CaptureFn &prologue,
                                    const WhileBodyFn &body) {
  CudaDeviceGuard guard(device_id_);
  auto old = entries_.find(key);
  if (old != entries_.end()) {
    if (old->second.exec)
      cudaGraphExecDestroy(old->second.exec);
    if (old->second.graph)
      cudaGraphDestroy(old->second.graph);
    entries_.erase(old);
  }

  cudaGraph_t root = nullptr;
  EDGENG_CUDA_CHECK(cudaGraphCreate(&root, 0));

  cudaGraphNode_t prologue_node = nullptr;
  if (prologue) {
    cudaGraph_t pro_graph = nullptr;
    EDGENG_CUDA_CHECK(
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    Status pst = prologue(stream);
    cudaError_t end_err = cudaStreamEndCapture(stream, &pro_graph);
    if (!pst.is_ok() || end_err != cudaSuccess) {
      if (pro_graph)
        cudaGraphDestroy(pro_graph);
      cudaGraphDestroy(root);
      return !pst.is_ok()
                 ? pst
                 : Status::error(static_cast<int>(end_err),
                                 "Prologue cudaStreamEndCapture failed");
    }
    cudaError_t add_err =
        cudaGraphAddChildGraphNode(&prologue_node, root, nullptr, 0, pro_graph);
    cudaGraphDestroy(pro_graph);
    if (add_err != cudaSuccess) {
      cudaGraphDestroy(root);
      return Status::error(static_cast<int>(add_err),
                           "cudaGraphAddChildGraphNode failed");
    }
  }

  cudaGraphConditionalHandle handle{};
  cudaError_t h_err = cudaGraphConditionalHandleCreate(
      &handle, root, 1u, cudaGraphCondAssignDefault);
  if (h_err != cudaSuccess) {
    cudaGraphDestroy(root);
    return Status::error(static_cast<int>(h_err),
                         std::string("cudaGraphConditionalHandleCreate: ") +
                             cudaGetErrorString(h_err));
  }

  cudaGraphNodeParams cparams{};
  cparams.type = cudaGraphNodeTypeConditional;
  cparams.conditional.handle = handle;
  cparams.conditional.type = cudaGraphCondTypeWhile;
  cparams.conditional.size = 1;

  cudaGraphNode_t cond_node = nullptr;
  const cudaGraphNode_t *deps = prologue_node ? &prologue_node : nullptr;
  const size_t num_deps = prologue_node ? 1 : 0;
  cudaError_t cn_err =
      cudaGraphAddNode(&cond_node, root, deps, nullptr, num_deps, &cparams);
  if (cn_err != cudaSuccess) {
    cudaGraphDestroy(root);
    return Status::error(static_cast<int>(cn_err),
                         std::string("cudaGraphAddNode(WHILE) failed: ") +
                             cudaGetErrorString(cn_err));
  }

  cudaGraph_t body_graph = cparams.conditional.phGraph_out[0];
  cudaError_t beg_err =
      cudaStreamBeginCaptureToGraph(stream, body_graph, nullptr, nullptr, 0,
                                    cudaStreamCaptureModeThreadLocal);
  if (beg_err != cudaSuccess) {
    cudaGraphDestroy(root);
    return Status::error(static_cast<int>(beg_err),
                         std::string("cudaStreamBeginCaptureToGraph failed: ") +
                             cudaGetErrorString(beg_err));
  }

  Status bst = body(stream, handle);
  cudaGraph_t captured_body = nullptr;
  cudaError_t end_err = cudaStreamEndCapture(stream, &captured_body);
  if (!bst.is_ok() || end_err != cudaSuccess) {
    cudaGraphDestroy(root);
    return !bst.is_ok() ? bst
                        : Status::error(static_cast<int>(end_err),
                                        "Body cudaStreamEndCapture failed");
  }

  cudaGraphExec_t exec = nullptr;
  cudaError_t inst_err = cudaGraphInstantiate(&exec, root, 0);
  if (inst_err != cudaSuccess) {
    cudaGraphDestroy(root);
    return Status::error(static_cast<int>(inst_err),
                         std::string("cudaGraphInstantiate(WHILE) failed: ") +
                             cudaGetErrorString(inst_err));
  }

  entries_.emplace(key, Entry{root, exec});
  return Status::ok();
}

Status CudaGraphPool::launch(const GraphKey &key, cudaStream_t stream) const {
  auto it = entries_.find(key);
  if (it == entries_.end()) {
    return Status::error(-1, "Requested GraphKey is not captured");
  }
  CudaDeviceGuard guard(device_id_);
  EDGENG_CUDA_CHECK(cudaGraphLaunch(it->second.exec, stream));
  return Status::ok();
}

Status CudaGraphPool::launch_or_capture(const GraphKey &key,
                                        cudaStream_t stream,
                                        const CaptureFn &fn) {
  if (!contains(key)) {
    auto st = capture(key, stream, fn);
    if (!st.is_ok())
      return st;
  }
  return launch(key, stream);
}

} // namespace edgeng
