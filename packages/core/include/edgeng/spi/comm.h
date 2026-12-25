#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "edgeng/spi/types.h"

namespace edgeng {

enum class CommBackendKind : uint8_t {
  Unknown = 0,
  P2PDirect = 1,
  HostMappedShm = 2,
  External = 3,
};

inline constexpr const char *comm_backend_kind_name(CommBackendKind kind) {
  switch (kind) {
  case CommBackendKind::P2PDirect:
    return "p2p_direct";
  case CommBackendKind::HostMappedShm:
    return "host_mapped_shm";
  case CommBackendKind::External:
    return "external";
  default:
    return "unknown";
  }
}

struct CommConfig {
  std::vector<int> device_ids;
  size_t buffer_bytes = 64 * 1024 * 1024;
  bool force_host_shm = false;
};

// Graph-safe multi-GPU collective communication SPI.
// All collective entry points must avoid host blocking and dynamic allocation
// so they can be captured inside CUDA Graphs and replayed indefinitely.
class ICommunicator {
public:
  virtual ~ICommunicator() = default;

  virtual CommBackendKind active_kind() const = 0;
  virtual int world_size() const = 0;
  virtual int device_id(int rank) const = 0;
  virtual bool p2p_enabled() const = 0;

  // Standard AllReduce sum (supports in-place when send_buf == recv_buf).
  virtual Status all_reduce_sum(const void *send_buf, void *recv_buf,
                                size_t num_elems, DType dtype, int rank,
                                cudaStream_t stream) = 0;

  // Single-phase AllReduce sum with optional fused residual/extra add:
  //   recv_buf = sum_ranks(send_buf) + (extra_add_buf ? *extra_add_buf : 0)
  // Preferred over split push+wait when no local compute overlaps the transfer.
  virtual Status all_reduce_add(const void *send_buf, const void *extra_add_buf,
                                void *recv_buf, size_t num_elems, DType dtype,
                                int rank, cudaStream_t stream) {
    if (extra_add_buf == nullptr) {
      return all_reduce_sum(send_buf, recv_buf, num_elems, dtype, rank, stream);
    }
    Status st = all_reduce_push(send_buf, num_elems, dtype, rank, stream);
    if (!st.is_ok()) {
      return st;
    }
    return all_reduce_wait_reduce(send_buf, extra_add_buf, recv_buf, num_elems,
                                  dtype, rank, stream);
  }

  // Optional fused AllReduce + residual add + RMSNorm + per-row quantization:
  //   1. recv_buf[m, h] = sum_ranks(send_buf[m, h]) +
  //                       (extra_add_buf ? extra_add_buf[m, h] : 0)
  //   2. out_quant[m, h] = quant(rmsnorm(recv_buf[m, :],
  //                                      norm_weight + rms_weight_offset, eps))
  // Sets `fused_executed = true` when executed in one fused kernel, or `false`
  // when unsupported for the given shape/dtypes (caller falls back to
  // `all_reduce_add` + backend `rmsnorm_quant`).
  virtual Status all_reduce_add_rmsnorm_quant(
      const void *send_buf, const void *extra_add_buf, void *recv_buf,
      const void *norm_weight, void *out_quant_data, void *out_quant_scales,
      int32_t num_tokens, int32_t hidden_size, DType hidden_dtype,
      DType quant_dtype, float eps, float rms_weight_offset, int rank,
      cudaStream_t stream, bool &fused_executed) {
    fused_executed = false;
    (void)send_buf;
    (void)extra_add_buf;
    (void)recv_buf;
    (void)norm_weight;
    (void)out_quant_data;
    (void)out_quant_scales;
    (void)num_tokens;
    (void)hidden_size;
    (void)hidden_dtype;
    (void)quant_dtype;
    (void)eps;
    (void)rms_weight_offset;
    (void)rank;
    (void)stream;
    return Status::ok();
  }

  // Split-phase AllReduce enabling compute/communication overlap:
  //   1. all_reduce_push() writes local partial results and signals peer.
  //   2. Independent local compute runs while data traverses interconnect.
  //   3. all_reduce_wait_reduce() waits for peer and sums local + peer (+ opt
  //      residual/shared term).
  virtual Status all_reduce_push(const void *send_buf, size_t num_elems,
                                 DType dtype, int rank,
                                 cudaStream_t stream) = 0;

  virtual Status all_reduce_wait_reduce(const void *local_buf,
                                        const void *extra_add_buf,
                                        void *recv_buf, size_t num_elems,
                                        DType dtype, int rank,
                                        cudaStream_t stream) = 0;

  // Point-to-point copy (e.g. pipeline relay).
  virtual Status p2p_copy(const void *send_buf, void *recv_buf, size_t bytes,
                          int src_rank, int dst_rank, int rank,
                          cudaStream_t stream) = 0;

  // Graph-safe small-payload AllGather (e.g., TP vocab Top-K packets).
  // Rank `rank` provides `per_rank_bytes` at `send_buf` and receives every
  // rank r's bytes at `static_cast<uint8_t*>(recv_all_buf) + r * stride`,
  // where `stride = recv_rank_stride_bytes ? recv_rank_stride_bytes :
  // per_rank_bytes`.
  virtual Status all_gather_small(const void *send_buf, void *recv_all_buf,
                                  size_t per_rank_bytes,
                                  size_t recv_rank_stride_bytes, int rank,
                                  cudaStream_t stream) = 0;
};

using CommFactoryFn =
    std::function<Status(const CommConfig &, std::unique_ptr<ICommunicator> &)>;

class CommFactoryRegistry {
public:
  static CommFactoryRegistry &instance();

  void register_backend(const std::string &name, CommFactoryFn factory);
  Status create(const std::string &name, const CommConfig &cfg,
                std::unique_ptr<ICommunicator> &out) const;
  std::vector<std::string> list_backends() const;

private:
  CommFactoryRegistry() = default;
};

} // namespace edgeng
