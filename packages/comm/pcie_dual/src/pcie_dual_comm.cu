#include "edgeng/comm/pcie_dual.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstring>

#include "edgeng/common/cuda_utils.h"

namespace edgeng::comm {

namespace {

constexpr int kNumRanks = 2;
constexpr int kNumSlots = 2;
constexpr size_t kFastPathMaxBytes = 256 * 1024;
constexpr int kThreadsPerBlock = 256;

// Cache-line aligned signal slot to avoid false sharing on host-mapped memory.
struct alignas(64) SignalSlot {
  uint32_t value;
  uint32_t pad[15];
};

__device__ __forceinline__ void
copy_bytes_vec16(uint8_t *__restrict__ dst, const uint8_t *__restrict__ src,
                 size_t bytes, size_t tid, size_t stride) {
  const size_t n_vec = bytes >> 4;
  auto *dst_v = reinterpret_cast<uint4 *>(dst);
  const auto *src_v = reinterpret_cast<const uint4 *>(src);
  for (size_t i = tid; i < n_vec; i += stride) {
    dst_v[i] = src_v[i];
  }
  const size_t tail_start = n_vec << 4;
  for (size_t i = tail_start + tid; i < bytes; i += stride) {
    dst[i] = src[i];
  }
}

template <typename T> __device__ __forceinline__ T add_elem(T a, T b);

template <>
__device__ __forceinline__ __half add_elem<__half>(__half a, __half b) {
  return __hadd(a, b);
}

template <>
__device__ __forceinline__ __nv_bfloat16
add_elem<__nv_bfloat16>(__nv_bfloat16 a, __nv_bfloat16 b) {
  return __hadd(a, b);
}

__device__ __forceinline__ uint4 ld_global_cv_v4(const uint4 *ptr) {
  uint4 v;
  asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ float4 ld_global_cv_f4(const float4 *ptr) {
  float4 v;
  asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr));
  return v;
}

// System-scope release/acquire primitives avoid PCIe AtomicOps, which are
// unsupported on many consumer root complexes (HostNativeAtomicSupported == 0).
__device__ __forceinline__ void st_release_sys_u32(uint32_t *ptr,
                                                   uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(ptr), "r"(val)
               : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t *ptr) {
  uint32_t val;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
               : "=r"(val)
               : "l"(ptr)
               : "memory");
  return val;
}

template <typename T>
__device__ __forceinline__ void
reduce_two_or_three(const T *__restrict__ a, const T *__restrict__ b,
                    const T *__restrict__ extra, T *__restrict__ out, size_t n,
                    size_t tid, size_t stride) {
  if constexpr (sizeof(T) == 2) {
    // Vectorized 128-bit (8x 16-bit elements) load/store path.
    // Peer buffer uses cache-volatile loads (ld.global.cv) across ping-pong
    // slot reuse on host-mapped / P2P memory.
    const size_t n_vec = n >> 3;
    const auto *av = reinterpret_cast<const uint4 *>(a);
    const auto *bv = reinterpret_cast<const uint4 *>(b);
    auto *ov = reinterpret_cast<uint4 *>(out);
    if (extra != nullptr) {
      const auto *ev = reinterpret_cast<const uint4 *>(extra);
      for (size_t i = tid; i < n_vec; i += stride) {
        uint4 va = av[i];
        uint4 vb = ld_global_cv_v4(bv + i);
        uint4 ve = ev[i];
        uint4 vo;
        auto *pa = reinterpret_cast<const T *>(&va);
        auto *pb = reinterpret_cast<const T *>(&vb);
        auto *pe = reinterpret_cast<const T *>(&ve);
        auto *po = reinterpret_cast<T *>(&vo);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          po[k] = add_elem(add_elem(pa[k], pb[k]), pe[k]);
        }
        ov[i] = vo;
      }
      for (size_t i = (n_vec << 3) + tid; i < n; i += stride) {
        out[i] = add_elem(add_elem(a[i], b[i]), extra[i]);
      }
    } else {
      for (size_t i = tid; i < n_vec; i += stride) {
        uint4 va = av[i];
        uint4 vb = ld_global_cv_v4(bv + i);
        uint4 vo;
        auto *pa = reinterpret_cast<const T *>(&va);
        auto *pb = reinterpret_cast<const T *>(&vb);
        auto *po = reinterpret_cast<T *>(&vo);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          po[k] = add_elem(pa[k], pb[k]);
        }
        ov[i] = vo;
      }
      for (size_t i = (n_vec << 3) + tid; i < n; i += stride) {
        out[i] = add_elem(a[i], b[i]);
      }
    }
  } else {
    const size_t n_vec = n >> 2;
    const auto *av = reinterpret_cast<const float4 *>(a);
    const auto *bv = reinterpret_cast<const float4 *>(b);
    auto *ov = reinterpret_cast<float4 *>(out);
    if (extra != nullptr) {
      const auto *ev = reinterpret_cast<const float4 *>(extra);
      for (size_t i = tid; i < n_vec; i += stride) {
        float4 va = av[i];
        float4 vb = ld_global_cv_f4(bv + i);
        float4 ve = ev[i];
        ov[i] = make_float4(va.x + vb.x + ve.x, va.y + vb.y + ve.y,
                            va.z + vb.z + ve.z, va.w + vb.w + ve.w);
      }
      for (size_t i = (n_vec << 2) + tid; i < n; i += stride) {
        out[i] = a[i] + b[i] + extra[i];
      }
    } else {
      for (size_t i = tid; i < n_vec; i += stride) {
        float4 va = av[i];
        float4 vb = ld_global_cv_f4(bv + i);
        ov[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
      }
      for (size_t i = (n_vec << 2) + tid; i < n; i += stride) {
        out[i] = a[i] + b[i];
      }
    }
  }
}

__device__ __forceinline__ void signal_peer(uint32_t *flag_ptr, uint32_t seq) {
  __threadfence_system();
  st_release_sys_u32(flag_ptr, seq);
}

__device__ __forceinline__ void wait_for_signal(const uint32_t *flag_ptr,
                                                uint32_t expected) {
  while (ld_acquire_sys_u32(flag_ptr) < expected) {
#if __CUDA_ARCH__ >= 700
    __nanosleep(32);
#endif
  }
}

// Single-block low-latency fused AllReduce for small messages (<= 256 KB).
template <typename T>
__global__ void fused_allreduce_small_kernel(
    const T *__restrict__ send_buf, T *__restrict__ recv_buf, size_t num_elems,
    uint8_t *peer_write_slot0, uint8_t *peer_write_slot1,
    const uint8_t *local_read_slot0, const uint8_t *local_read_slot1,
    uint32_t *peer_flag0, uint32_t *peer_flag1, uint32_t *local_flag0,
    uint32_t *local_flag1, uint32_t *d_step_counter) {
  const uint32_t seq = (*d_step_counter) + 1u;
  const uint32_t slot = seq & 1u;
  uint8_t *dst_peer = (slot == 0u) ? peer_write_slot0 : peer_write_slot1;
  const uint8_t *src_peer = (slot == 0u) ? local_read_slot0 : local_read_slot1;
  uint32_t *pflag = (slot == 0u) ? peer_flag0 : peer_flag1;
  uint32_t *lflag = (slot == 0u) ? local_flag0 : local_flag1;

  const size_t bytes = num_elems * sizeof(T);
  copy_bytes_vec16(dst_peer, reinterpret_cast<const uint8_t *>(send_buf), bytes,
                   threadIdx.x, blockDim.x);
  __syncthreads();

  if (threadIdx.x == 0) {
    signal_peer(pflag, seq);
    wait_for_signal(lflag, seq);
  }
  __syncthreads();

  reduce_two_or_three<T>(send_buf, reinterpret_cast<const T *>(src_peer),
                         nullptr, recv_buf, num_elems, threadIdx.x, blockDim.x);
  __syncthreads();

  if (threadIdx.x == 0) {
    *d_step_counter = seq;
  }
}

// Multi-block bulk push kernel for larger messages (> 256 KB) or split-phase
// overlap. Note: d_step_counter is NOT incremented here; wait_reduce increments
// it so both phases observe the exact same (seq, slot).
__global__ void split_push_kernel(const uint8_t *__restrict__ send_buf,
                                  size_t bytes, uint8_t *peer_write_slot0,
                                  uint8_t *peer_write_slot1,
                                  uint32_t *peer_flag0, uint32_t *peer_flag1,
                                  uint32_t *d_step_counter,
                                  uint32_t *d_arrived_blocks) {
  const uint32_t seq = (*d_step_counter) + 1u;
  const uint32_t slot = seq & 1u;
  uint8_t *dst_peer = (slot == 0u) ? peer_write_slot0 : peer_write_slot1;
  uint32_t *pflag = (slot == 0u) ? peer_flag0 : peer_flag1;

  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  copy_bytes_vec16(dst_peer, send_buf, bytes, tid, stride);

  if (gridDim.x == 1) {
    __syncthreads();
    if (threadIdx.x == 0) {
      signal_peer(pflag, seq);
    }
    return;
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    const uint32_t done = atomicAdd(d_arrived_blocks, 1u) + 1u;
    if (done == gridDim.x) {
      *d_arrived_blocks = 0u;
      signal_peer(pflag, seq);
    }
  }
}

template <typename T>
__global__ void split_wait_reduce_kernel(
    const T *__restrict__ local_buf, const T *__restrict__ extra_add_buf,
    T *__restrict__ recv_buf, size_t num_elems, const uint8_t *local_read_slot0,
    const uint8_t *local_read_slot1, uint32_t *local_flag0,
    uint32_t *local_flag1, uint32_t *d_step_counter,
    uint32_t *d_arrived_blocks) {
  const uint32_t seq = (*d_step_counter) + 1u;
  const uint32_t slot = seq & 1u;
  const uint8_t *src_peer = (slot == 0u) ? local_read_slot0 : local_read_slot1;
  uint32_t *lflag = (slot == 0u) ? local_flag0 : local_flag1;

  if (threadIdx.x == 0) {
    wait_for_signal(lflag, seq);
  }
  __syncthreads();

  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  reduce_two_or_three<T>(local_buf, reinterpret_cast<const T *>(src_peer),
                         extra_add_buf, recv_buf, num_elems, tid, stride);

  if (gridDim.x == 1) {
    __syncthreads();
    if (threadIdx.x == 0) {
      *d_step_counter = seq;
    }
    return;
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t done = atomicAdd(d_arrived_blocks, 1u) + 1u;
    if (done == gridDim.x) {
      *d_arrived_blocks = 0u;
      *d_step_counter = seq;
    }
  }
}

int choose_grid_blocks(size_t bytes) {
  if (bytes <= kFastPathMaxBytes) {
    return 1;
  }
  const size_t vec16_count = (bytes + 15) >> 4;
  size_t blocks =
      (vec16_count + kThreadsPerBlock * 4 - 1) / (kThreadsPerBlock * 4);
  if (blocks < 1)
    blocks = 1;
  if (blocks > 64)
    blocks = 64;
  return static_cast<int>(blocks);
}

class PcieDualCommunicator final : public ICommunicator {
public:
  ~PcieDualCommunicator() override { cleanup(); }

  Status init(const CommConfig &cfg) {
    if (cfg.device_ids.size() != kNumRanks) {
      return Status::error(-1,
                           "pcie_dual communicator requires exactly 2 devices");
    }
    if (cfg.device_ids[0] == cfg.device_ids[1]) {
      return Status::error(-1, "pcie_dual requires two distinct CUDA devices");
    }
    if (cfg.buffer_bytes == 0 || (cfg.buffer_bytes % 256) != 0) {
      return Status::error(
          -1, "CommConfig::buffer_bytes must be positive and 256B aligned");
    }

    dev_ids_[0] = cfg.device_ids[0];
    dev_ids_[1] = cfg.device_ids[1];
    buffer_bytes_ = cfg.buffer_bytes;

    // Probe bidirectional P2P capability unless forced to HostMappedShm.
    bool use_p2p = false;
    if (!cfg.force_host_shm && can_access_peer(dev_ids_[0], dev_ids_[1]) &&
        can_access_peer(dev_ids_[1], dev_ids_[0])) {
      bool ok0 = enable_peer_access(dev_ids_[0], dev_ids_[1]);
      bool ok1 = enable_peer_access(dev_ids_[1], dev_ids_[0]);
      if (ok0 && ok1) {
        use_p2p = true;
      }
    }

    p2p_enabled_ = use_p2p;
    kind_ =
        use_p2p ? CommBackendKind::P2PDirect : CommBackendKind::HostMappedShm;

    // Per-rank device counters (graph-safe monotonic step counters & block
    // barriers).
    for (int r = 0; r < kNumRanks; ++r) {
      CudaDeviceGuard guard(dev_ids_[r]);
      EDGENG_CUDA_CHECK(cudaMalloc(&d_step_counter_[r], sizeof(uint32_t)));
      EDGENG_CUDA_CHECK(cudaMalloc(&d_push_blocks_[r], sizeof(uint32_t)));
      EDGENG_CUDA_CHECK(cudaMalloc(&d_wait_blocks_[r], sizeof(uint32_t)));
      EDGENG_CUDA_CHECK(cudaMemset(d_step_counter_[r], 0, sizeof(uint32_t)));
      EDGENG_CUDA_CHECK(cudaMemset(d_push_blocks_[r], 0, sizeof(uint32_t)));
      EDGENG_CUDA_CHECK(cudaMemset(d_wait_blocks_[r], 0, sizeof(uint32_t)));
    }

    if (use_p2p) {
      for (int r = 0; r < kNumRanks; ++r) {
        CudaDeviceGuard guard(dev_ids_[r]);
        EDGENG_CUDA_CHECK(
            cudaMalloc(&p2p_recv_buf_[r], buffer_bytes_ * kNumSlots));
        EDGENG_CUDA_CHECK(
            cudaMalloc(&p2p_recv_flags_[r], sizeof(SignalSlot) * kNumSlots));
        EDGENG_CUDA_CHECK(
            cudaMemset(p2p_recv_flags_[r], 0, sizeof(SignalSlot) * kNumSlots));
      }
      for (int r = 0; r < kNumRanks; ++r) {
        const int peer = 1 - r;
        for (int s = 0; s < kNumSlots; ++s) {
          peer_write_buf_[r][s] = p2p_recv_buf_[peer] + s * buffer_bytes_;
          local_read_buf_[r][s] = p2p_recv_buf_[r] + s * buffer_bytes_;
          peer_flag_ptr_[r][s] = &p2p_recv_flags_[peer][s].value;
          local_flag_ptr_[r][s] = &p2p_recv_flags_[r][s].value;
        }
      }
    } else {
      const size_t total_shm_data = buffer_bytes_ * kNumSlots * kNumRanks;
      const size_t total_shm_flags = sizeof(SignalSlot) * kNumSlots * kNumRanks;
      EDGENG_CUDA_CHECK(
          cudaHostAlloc(&h_shm_data_, total_shm_data,
                        cudaHostAllocMapped | cudaHostAllocPortable));
      EDGENG_CUDA_CHECK(
          cudaHostAlloc(&h_shm_flags_, total_shm_flags,
                        cudaHostAllocMapped | cudaHostAllocPortable));
      std::memset(h_shm_flags_, 0, total_shm_flags);

      for (int r = 0; r < kNumRanks; ++r) {
        CudaDeviceGuard guard(dev_ids_[r]);
        uint8_t *dev_data_base = nullptr;
        SignalSlot *dev_flag_base = nullptr;
        EDGENG_CUDA_CHECK(
            cudaHostGetDevicePointer(&dev_data_base, h_shm_data_, 0));
        EDGENG_CUDA_CHECK(
            cudaHostGetDevicePointer(&dev_flag_base, h_shm_flags_, 0));
        const int peer = 1 - r;
        for (int s = 0; s < kNumSlots; ++s) {
          // Rank r writes into its own outgoing lane [r][s] and reads peer's
          // lane [peer][s].
          peer_write_buf_[r][s] =
              dev_data_base + (r * kNumSlots + s) * buffer_bytes_;
          local_read_buf_[r][s] =
              dev_data_base + (peer * kNumSlots + s) * buffer_bytes_;
          peer_flag_ptr_[r][s] = &dev_flag_base[r * kNumSlots + s].value;
          local_flag_ptr_[r][s] = &dev_flag_base[peer * kNumSlots + s].value;
        }
      }
    }

    return Status::ok();
  }

  CommBackendKind active_kind() const override { return kind_; }
  int world_size() const override { return kNumRanks; }
  int device_id(int rank) const override { return dev_ids_[rank]; }
  bool p2p_enabled() const override { return p2p_enabled_; }

  Status all_reduce_sum(const void *send_buf, void *recv_buf, size_t num_elems,
                        DType dtype, int rank, cudaStream_t stream) override {
    Status st = validate_args(rank, num_elems, dtype);
    if (!st.is_ok())
      return st;

    const size_t elem_bytes = dtype_element_bytes(dtype);
    const size_t bytes = num_elems * elem_bytes;

    if (bytes <= kFastPathMaxBytes) {
      return dispatch_small_fused(send_buf, recv_buf, num_elems, dtype, rank,
                                  stream);
    }
    st = all_reduce_push(send_buf, num_elems, dtype, rank, stream);
    if (!st.is_ok())
      return st;
    return all_reduce_wait_reduce(send_buf, nullptr, recv_buf, num_elems, dtype,
                                  rank, stream);
  }

  Status all_reduce_push(const void *send_buf, size_t num_elems, DType dtype,
                         int rank, cudaStream_t stream) override {
    Status st = validate_args(rank, num_elems, dtype);
    if (!st.is_ok())
      return st;
    const size_t bytes = num_elems * dtype_element_bytes(dtype);
    const int blocks = choose_grid_blocks(bytes);

    CudaDeviceGuard guard(dev_ids_[rank]);
    split_push_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
        static_cast<const uint8_t *>(send_buf), bytes, peer_write_buf_[rank][0],
        peer_write_buf_[rank][1], peer_flag_ptr_[rank][0],
        peer_flag_ptr_[rank][1], d_step_counter_[rank], d_push_blocks_[rank]);
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }

  Status all_reduce_wait_reduce(const void *local_buf,
                                const void *extra_add_buf, void *recv_buf,
                                size_t num_elems, DType dtype, int rank,
                                cudaStream_t stream) override {
    Status st = validate_args(rank, num_elems, dtype);
    if (!st.is_ok())
      return st;
    const size_t bytes = num_elems * dtype_element_bytes(dtype);
    const int blocks = choose_grid_blocks(bytes);

    CudaDeviceGuard guard(dev_ids_[rank]);
    switch (dtype) {
    case DType::BF16:
      split_wait_reduce_kernel<__nv_bfloat16>
          <<<blocks, kThreadsPerBlock, 0, stream>>>(
              static_cast<const __nv_bfloat16 *>(local_buf),
              static_cast<const __nv_bfloat16 *>(extra_add_buf),
              static_cast<__nv_bfloat16 *>(recv_buf), num_elems,
              local_read_buf_[rank][0], local_read_buf_[rank][1],
              local_flag_ptr_[rank][0], local_flag_ptr_[rank][1],
              d_step_counter_[rank], d_wait_blocks_[rank]);
      break;
    case DType::FP16:
      split_wait_reduce_kernel<__half><<<blocks, kThreadsPerBlock, 0, stream>>>(
          static_cast<const __half *>(local_buf),
          static_cast<const __half *>(extra_add_buf),
          static_cast<__half *>(recv_buf), num_elems, local_read_buf_[rank][0],
          local_read_buf_[rank][1], local_flag_ptr_[rank][0],
          local_flag_ptr_[rank][1], d_step_counter_[rank],
          d_wait_blocks_[rank]);
      break;
    case DType::FP32:
      split_wait_reduce_kernel<float><<<blocks, kThreadsPerBlock, 0, stream>>>(
          static_cast<const float *>(local_buf),
          static_cast<const float *>(extra_add_buf),
          static_cast<float *>(recv_buf), num_elems, local_read_buf_[rank][0],
          local_read_buf_[rank][1], local_flag_ptr_[rank][0],
          local_flag_ptr_[rank][1], d_step_counter_[rank],
          d_wait_blocks_[rank]);
      break;
    default:
      return Status::error(-1, "Unsupported dtype for all_reduce_wait_reduce");
    }
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }

  Status p2p_copy(const void *send_buf, void *recv_buf, size_t bytes,
                  int src_rank, int dst_rank, int rank,
                  cudaStream_t stream) override {
    if (src_rank < 0 || src_rank >= kNumRanks || dst_rank < 0 ||
        dst_rank >= kNumRanks) {
      return Status::error(-1, "Invalid rank in p2p_copy");
    }
    if (rank != src_rank) {
      return Status::ok();
    }
    CudaDeviceGuard guard(dev_ids_[src_rank]);
    EDGENG_CUDA_CHECK(cudaMemcpyPeerAsync(recv_buf, dev_ids_[dst_rank],
                                          send_buf, dev_ids_[src_rank], bytes,
                                          stream));
    return Status::ok();
  }

private:
  static bool enable_peer_access(int src_dev, int dst_dev) {
    CudaDeviceGuard guard(src_dev);
    cudaError_t err = cudaDeviceEnablePeerAccess(dst_dev, 0);
    if (err == cudaErrorPeerAccessAlreadyEnabled) {
      cudaGetLastError();
      return true;
    }
    return err == cudaSuccess;
  }

  Status validate_args(int rank, size_t num_elems, DType dtype) const {
    if (rank < 0 || rank >= kNumRanks) {
      return Status::error(-1, "Invalid rank");
    }
    const size_t elem_bytes = dtype_element_bytes(dtype);
    if (elem_bytes == 0) {
      return Status::error(-1, "Unsupported dtype for collective");
    }
    if (num_elems * elem_bytes > buffer_bytes_) {
      return Status::error(-1, "Collective payload exceeds comm buffer size");
    }
    return Status::ok();
  }

  Status dispatch_small_fused(const void *send_buf, void *recv_buf,
                              size_t num_elems, DType dtype, int rank,
                              cudaStream_t stream) {
    CudaDeviceGuard guard(dev_ids_[rank]);
    switch (dtype) {
    case DType::BF16:
      fused_allreduce_small_kernel<__nv_bfloat16>
          <<<1, kThreadsPerBlock, 0, stream>>>(
              static_cast<const __nv_bfloat16 *>(send_buf),
              static_cast<__nv_bfloat16 *>(recv_buf), num_elems,
              peer_write_buf_[rank][0], peer_write_buf_[rank][1],
              local_read_buf_[rank][0], local_read_buf_[rank][1],
              peer_flag_ptr_[rank][0], peer_flag_ptr_[rank][1],
              local_flag_ptr_[rank][0], local_flag_ptr_[rank][1],
              d_step_counter_[rank]);
      break;
    case DType::FP16:
      fused_allreduce_small_kernel<__half><<<1, kThreadsPerBlock, 0, stream>>>(
          static_cast<const __half *>(send_buf),
          static_cast<__half *>(recv_buf), num_elems, peer_write_buf_[rank][0],
          peer_write_buf_[rank][1], local_read_buf_[rank][0],
          local_read_buf_[rank][1], peer_flag_ptr_[rank][0],
          peer_flag_ptr_[rank][1], local_flag_ptr_[rank][0],
          local_flag_ptr_[rank][1], d_step_counter_[rank]);
      break;
    case DType::FP32:
      fused_allreduce_small_kernel<float><<<1, kThreadsPerBlock, 0, stream>>>(
          static_cast<const float *>(send_buf), static_cast<float *>(recv_buf),
          num_elems, peer_write_buf_[rank][0], peer_write_buf_[rank][1],
          local_read_buf_[rank][0], local_read_buf_[rank][1],
          peer_flag_ptr_[rank][0], peer_flag_ptr_[rank][1],
          local_flag_ptr_[rank][0], local_flag_ptr_[rank][1],
          d_step_counter_[rank]);
      break;
    default:
      return Status::error(-1, "Unsupported dtype for all_reduce_sum");
    }
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }

  void cleanup() {
    for (int r = 0; r < kNumRanks; ++r) {
      if (dev_ids_[r] < 0)
        continue;
      CudaDeviceGuard guard(dev_ids_[r]);
      if (d_step_counter_[r] != nullptr)
        cudaFree(d_step_counter_[r]);
      if (d_push_blocks_[r] != nullptr)
        cudaFree(d_push_blocks_[r]);
      if (d_wait_blocks_[r] != nullptr)
        cudaFree(d_wait_blocks_[r]);
      if (p2p_recv_buf_[r] != nullptr)
        cudaFree(p2p_recv_buf_[r]);
      if (p2p_recv_flags_[r] != nullptr)
        cudaFree(p2p_recv_flags_[r]);
      d_step_counter_[r] = nullptr;
      d_push_blocks_[r] = nullptr;
      d_wait_blocks_[r] = nullptr;
      p2p_recv_buf_[r] = nullptr;
      p2p_recv_flags_[r] = nullptr;
    }
    if (h_shm_data_ != nullptr) {
      cudaFreeHost(h_shm_data_);
      h_shm_data_ = nullptr;
    }
    if (h_shm_flags_ != nullptr) {
      cudaFreeHost(h_shm_flags_);
      h_shm_flags_ = nullptr;
    }
  }

  std::array<int, kNumRanks> dev_ids_ = {-1, -1};
  size_t buffer_bytes_ = 0;
  CommBackendKind kind_ = CommBackendKind::Unknown;
  bool p2p_enabled_ = false;

  std::array<uint32_t *, kNumRanks> d_step_counter_ = {nullptr, nullptr};
  std::array<uint32_t *, kNumRanks> d_push_blocks_ = {nullptr, nullptr};
  std::array<uint32_t *, kNumRanks> d_wait_blocks_ = {nullptr, nullptr};

  std::array<uint8_t *, kNumRanks> p2p_recv_buf_ = {nullptr, nullptr};
  std::array<SignalSlot *, kNumRanks> p2p_recv_flags_ = {nullptr, nullptr};

  void *h_shm_data_ = nullptr;
  void *h_shm_flags_ = nullptr;

  std::array<std::array<uint8_t *, kNumSlots>, kNumRanks> peer_write_buf_{};
  std::array<std::array<uint8_t *, kNumSlots>, kNumRanks> local_read_buf_{};
  std::array<std::array<uint32_t *, kNumSlots>, kNumRanks> peer_flag_ptr_{};
  std::array<std::array<uint32_t *, kNumSlots>, kNumRanks> local_flag_ptr_{};
};

struct PcieDualRegistrar {
  PcieDualRegistrar() {
    CommFactoryRegistry::instance().register_backend(
        "pcie_dual", create_pcie_dual_communicator);
  }
};

static PcieDualRegistrar g_pcie_dual_registrar;

} // namespace

Status create_pcie_dual_communicator(const CommConfig &cfg,
                                     std::unique_ptr<ICommunicator> &out) {
  auto comm = std::make_unique<PcieDualCommunicator>();
  Status st = comm->init(cfg);
  if (!st.is_ok()) {
    return st;
  }
  out = std::move(comm);
  return Status::ok();
}

} // namespace edgeng::comm
