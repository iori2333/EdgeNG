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
constexpr int kFullDuplexChunks = 8;
constexpr int kCeChunks = 4;
constexpr size_t kFastPathMaxBytes = 64 * 1024;
constexpr size_t kCeOverlapMinBytes = 256 * 1024;
constexpr int kThreadsPerBlock = 256;

// Cache-line aligned signal slot to avoid false sharing on host-mapped memory.
struct alignas(64) SignalSlot {
  uint32_t value;
  uint32_t pad[15];
};

__device__ __forceinline__ void st_global_cs_v4(uint4 *ptr, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void
copy_bytes_vec16_cs(uint8_t *__restrict__ dst, const uint8_t *__restrict__ src,
                    size_t bytes, size_t tid, size_t stride) {
  const size_t n_vec = bytes >> 4;
  auto *dst_v = reinterpret_cast<uint4 *>(dst);
  const auto *src_v = reinterpret_cast<const uint4 *>(src);
  size_t i = tid;
  for (; i + 3 * stride < n_vec; i += 4 * stride) {
    uint4 v0 = src_v[i];
    uint4 v1 = src_v[i + stride];
    uint4 v2 = src_v[i + 2 * stride];
    uint4 v3 = src_v[i + 3 * stride];
    st_global_cs_v4(dst_v + i, v0);
    st_global_cs_v4(dst_v + i + stride, v1);
    st_global_cs_v4(dst_v + i + 2 * stride, v2);
    st_global_cs_v4(dst_v + i + 3 * stride, v3);
  }
  for (; i < n_vec; i += stride) {
    st_global_cs_v4(dst_v + i, src_v[i]);
  }
  const size_t tail_start = n_vec << 4;
  for (size_t j = tail_start + tid; j < bytes; j += stride) {
    dst[j] = src[j];
  }
}

__device__ __forceinline__ void
copy_vec16_range_cs(uint4 *__restrict__ dst_v, const uint4 *__restrict__ src_v,
                    size_t s0, size_t s1, size_t tid, size_t stride) {
  size_t i = s0 + tid;
  for (; i + 3 * stride < s1; i += 4 * stride) {
    uint4 v0 = src_v[i];
    uint4 v1 = src_v[i + stride];
    uint4 v2 = src_v[i + 2 * stride];
    uint4 v3 = src_v[i + 3 * stride];
    st_global_cs_v4(dst_v + i, v0);
    st_global_cs_v4(dst_v + i + stride, v1);
    st_global_cs_v4(dst_v + i + 2 * stride, v2);
    st_global_cs_v4(dst_v + i + 3 * stride, v3);
  }
  for (; i < s1; i += stride) {
    st_global_cs_v4(dst_v + i, src_v[i]);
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

template <typename T>
__device__ __forceinline__ uint4 add_vec16_2(uint4 a, uint4 b);

template <>
__device__ __forceinline__ uint4 add_vec16_2<__nv_bfloat16>(uint4 a, uint4 b) {
  uint4 o;
  const auto *pa = reinterpret_cast<const __nv_bfloat162 *>(&a);
  const auto *pb = reinterpret_cast<const __nv_bfloat162 *>(&b);
  auto *po = reinterpret_cast<__nv_bfloat162 *>(&o);
  po[0] = __hadd2(pa[0], pb[0]);
  po[1] = __hadd2(pa[1], pb[1]);
  po[2] = __hadd2(pa[2], pb[2]);
  po[3] = __hadd2(pa[3], pb[3]);
  return o;
}

template <>
__device__ __forceinline__ uint4 add_vec16_2<__half>(uint4 a, uint4 b) {
  uint4 o;
  const auto *pa = reinterpret_cast<const __half2 *>(&a);
  const auto *pb = reinterpret_cast<const __half2 *>(&b);
  auto *po = reinterpret_cast<__half2 *>(&o);
  po[0] = __hadd2(pa[0], pb[0]);
  po[1] = __hadd2(pa[1], pb[1]);
  po[2] = __hadd2(pa[2], pb[2]);
  po[3] = __hadd2(pa[3], pb[3]);
  return o;
}

__device__ __forceinline__ uint32_t ld_global_cv_u32(const uint32_t *ptr) {
  uint32_t v;
  asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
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
reduce_vec16_range(const T *__restrict__ a, const T *__restrict__ b,
                   const T *__restrict__ extra, T *__restrict__ out, size_t s0,
                   size_t s1, size_t tid, size_t stride) {
  if constexpr (sizeof(T) == 2) {
    const auto *av = reinterpret_cast<const uint4 *>(a);
    const auto *bv = reinterpret_cast<const uint4 *>(b);
    auto *ov = reinterpret_cast<uint4 *>(out);
    if (extra != nullptr) {
      const auto *ev = reinterpret_cast<const uint4 *>(extra);
      size_t i = s0 + tid;
      for (; i + 3 * stride < s1; i += 4 * stride) {
        uint4 p0 = ld_global_cv_v4(bv + i);
        uint4 p1 = ld_global_cv_v4(bv + i + stride);
        uint4 p2 = ld_global_cv_v4(bv + i + 2 * stride);
        uint4 p3 = ld_global_cv_v4(bv + i + 3 * stride);
        uint4 a0 = av[i], a1 = av[i + stride], a2 = av[i + 2 * stride],
              a3 = av[i + 3 * stride];
        uint4 e0 = ev[i], e1 = ev[i + stride], e2 = ev[i + 2 * stride],
              e3 = ev[i + 3 * stride];
        ov[i] = add_vec16_2<T>(add_vec16_2<T>(a0, p0), e0);
        ov[i + stride] = add_vec16_2<T>(add_vec16_2<T>(a1, p1), e1);
        ov[i + 2 * stride] = add_vec16_2<T>(add_vec16_2<T>(a2, p2), e2);
        ov[i + 3 * stride] = add_vec16_2<T>(add_vec16_2<T>(a3, p3), e3);
      }
      for (; i < s1; i += stride) {
        ov[i] = add_vec16_2<T>(add_vec16_2<T>(av[i], ld_global_cv_v4(bv + i)),
                               ev[i]);
      }
    } else {
      size_t i = s0 + tid;
      for (; i + 3 * stride < s1; i += 4 * stride) {
        uint4 p0 = ld_global_cv_v4(bv + i);
        uint4 p1 = ld_global_cv_v4(bv + i + stride);
        uint4 p2 = ld_global_cv_v4(bv + i + 2 * stride);
        uint4 p3 = ld_global_cv_v4(bv + i + 3 * stride);
        uint4 a0 = av[i], a1 = av[i + stride], a2 = av[i + 2 * stride],
              a3 = av[i + 3 * stride];
        ov[i] = add_vec16_2<T>(a0, p0);
        ov[i + stride] = add_vec16_2<T>(a1, p1);
        ov[i + 2 * stride] = add_vec16_2<T>(a2, p2);
        ov[i + 3 * stride] = add_vec16_2<T>(a3, p3);
      }
      for (; i < s1; i += stride) {
        ov[i] = add_vec16_2<T>(av[i], ld_global_cv_v4(bv + i));
      }
    }
  } else {
    const auto *av = reinterpret_cast<const float4 *>(a);
    const auto *bv = reinterpret_cast<const float4 *>(b);
    auto *ov = reinterpret_cast<float4 *>(out);
    if (extra != nullptr) {
      const auto *ev = reinterpret_cast<const float4 *>(extra);
      size_t i = s0 + tid;
      for (; i + 3 * stride < s1; i += 4 * stride) {
        float4 p0 = ld_global_cv_f4(bv + i);
        float4 p1 = ld_global_cv_f4(bv + i + stride);
        float4 p2 = ld_global_cv_f4(bv + i + 2 * stride);
        float4 p3 = ld_global_cv_f4(bv + i + 3 * stride);
        float4 a0 = av[i], a1 = av[i + stride], a2 = av[i + 2 * stride],
               a3 = av[i + 3 * stride];
        float4 e0 = ev[i], e1 = ev[i + stride], e2 = ev[i + 2 * stride],
               e3 = ev[i + 3 * stride];
        ov[i] = make_float4(a0.x + p0.x + e0.x, a0.y + p0.y + e0.y,
                            a0.z + p0.z + e0.z, a0.w + p0.w + e0.w);
        ov[i + stride] = make_float4(a1.x + p1.x + e1.x, a1.y + p1.y + e1.y,
                                     a1.z + p1.z + e1.z, a1.w + p1.w + e1.w);
        ov[i + 2 * stride] =
            make_float4(a2.x + p2.x + e2.x, a2.y + p2.y + e2.y,
                        a2.z + p2.z + e2.z, a2.w + p2.w + e2.w);
        ov[i + 3 * stride] =
            make_float4(a3.x + p3.x + e3.x, a3.y + p3.y + e3.y,
                        a3.z + p3.z + e3.z, a3.w + p3.w + e3.w);
      }
      for (; i < s1; i += stride) {
        float4 va = av[i];
        float4 vb = ld_global_cv_f4(bv + i);
        float4 ve = ev[i];
        ov[i] = make_float4(va.x + vb.x + ve.x, va.y + vb.y + ve.y,
                            va.z + vb.z + ve.z, va.w + vb.w + ve.w);
      }
    } else {
      size_t i = s0 + tid;
      for (; i + 3 * stride < s1; i += 4 * stride) {
        float4 p0 = ld_global_cv_f4(bv + i);
        float4 p1 = ld_global_cv_f4(bv + i + stride);
        float4 p2 = ld_global_cv_f4(bv + i + 2 * stride);
        float4 p3 = ld_global_cv_f4(bv + i + 3 * stride);
        float4 a0 = av[i], a1 = av[i + stride], a2 = av[i + 2 * stride],
               a3 = av[i + 3 * stride];
        ov[i] = make_float4(a0.x + p0.x, a0.y + p0.y, a0.z + p0.z, a0.w + p0.w);
        ov[i + stride] =
            make_float4(a1.x + p1.x, a1.y + p1.y, a1.z + p1.z, a1.w + p1.w);
        ov[i + 2 * stride] =
            make_float4(a2.x + p2.x, a2.y + p2.y, a2.z + p2.z, a2.w + p2.w);
        ov[i + 3 * stride] =
            make_float4(a3.x + p3.x, a3.y + p3.y, a3.z + p3.z, a3.w + p3.w);
      }
      for (; i < s1; i += stride) {
        float4 va = av[i];
        float4 vb = ld_global_cv_f4(bv + i);
        ov[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
      }
    }
  }
}

template <typename T>
__device__ __forceinline__ void
reduce_two_or_three(const T *__restrict__ a, const T *__restrict__ b,
                    const T *__restrict__ extra, T *__restrict__ out, size_t n,
                    size_t tid, size_t stride) {
  if constexpr (sizeof(T) == 2) {
    const size_t n_vec = n >> 3;
    reduce_vec16_range<T>(a, b, extra, out, 0, n_vec, tid, stride);
    if (extra != nullptr) {
      for (size_t i = (n_vec << 3) + tid; i < n; i += stride) {
        out[i] = add_elem(add_elem(a[i], b[i]), extra[i]);
      }
    } else {
      for (size_t i = (n_vec << 3) + tid; i < n; i += stride) {
        out[i] = add_elem(a[i], b[i]);
      }
    }
  } else {
    const size_t n_vec = n >> 2;
    reduce_vec16_range<T>(a, b, extra, out, 0, n_vec, tid, stride);
    if (extra != nullptr) {
      for (size_t i = (n_vec << 2) + tid; i < n; i += stride) {
        out[i] = a[i] + b[i] + extra[i];
      }
    } else {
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
    __nanosleep(4);
#endif
  }
}

// Single-block low-latency Graph-safe AllGather for small payloads (<= 64 KB).
__global__ void fused_allgather_small_kernel(
    const uint8_t *__restrict__ send_buf, uint8_t *__restrict__ recv_all_buf,
    size_t per_rank_bytes, size_t recv_stride_bytes, int rank,
    uint8_t *peer_write_slot0, uint8_t *peer_write_slot1,
    const uint8_t *local_read_slot0, const uint8_t *local_read_slot1,
    SignalSlot *peer_flags0, SignalSlot *peer_flags1, SignalSlot *local_flags0,
    SignalSlot *local_flags1, uint32_t *d_step_counter) {
  const uint32_t seq = (*d_step_counter) + 1u;
  const uint32_t slot = seq & 1u;
  uint8_t *dst_peer = (slot == 0u) ? peer_write_slot0 : peer_write_slot1;
  const uint8_t *src_peer = (slot == 0u) ? local_read_slot0 : local_read_slot1;
  uint32_t *pflag =
      (slot == 0u) ? &peer_flags0[0].value : &peer_flags1[0].value;
  uint32_t *lflag =
      (slot == 0u) ? &local_flags0[0].value : &local_flags1[0].value;

  const size_t n_u32 = per_rank_bytes >> 2;
  const auto *src_u32 = reinterpret_cast<const uint32_t *>(send_buf);
  auto *dst_peer_u32 = reinterpret_cast<uint32_t *>(dst_peer);
  for (size_t i = threadIdx.x; i < n_u32; i += blockDim.x) {
    dst_peer_u32[i] = src_u32[i];
  }
  for (size_t j = (n_u32 << 2) + threadIdx.x; j < per_rank_bytes;
       j += blockDim.x) {
    dst_peer[j] = send_buf[j];
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    signal_peer(pflag, seq);
    wait_for_signal(lflag, seq);
  }
  __syncthreads();

  uint8_t *dst_self =
      recv_all_buf + static_cast<size_t>(rank) * recv_stride_bytes;
  uint8_t *dst_other =
      recv_all_buf + static_cast<size_t>(1 - rank) * recv_stride_bytes;
  auto *dst_self_u32 = reinterpret_cast<uint32_t *>(dst_self);
  auto *dst_other_u32 = reinterpret_cast<uint32_t *>(dst_other);
  const auto *src_peer_u32 = reinterpret_cast<const uint32_t *>(src_peer);

  for (size_t i = threadIdx.x; i < n_u32; i += blockDim.x) {
    if (dst_self != send_buf) {
      dst_self_u32[i] = src_u32[i];
    }
    dst_other_u32[i] = ld_global_cv_u32(src_peer_u32 + i);
  }
  for (size_t j = (n_u32 << 2) + threadIdx.x; j < per_rank_bytes;
       j += blockDim.x) {
    if (dst_self != send_buf) {
      dst_self[j] = send_buf[j];
    }
    dst_other[j] = src_peer[j];
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    *d_step_counter = seq;
  }
}

// Single-block low-latency fused AllReduce (+ optional residual add) for small
// messages (<= 64 KB). When num_elems fits in register-cached 16B vectors
// (<= 5 vectors/thread = 40 KB at 512T), caches send_buf in registers during TX
// and preloads extra_add_buf while waiting on peer (bit-exact (a+p)+e order!).
template <typename T, int kRegVecs = 0>
__global__ void fused_allreduce_small_kernel(
    const T *__restrict__ send_buf, const T *__restrict__ extra_add_buf,
    T *__restrict__ recv_buf, size_t num_elems, uint8_t *peer_write_slot0,
    uint8_t *peer_write_slot1, const uint8_t *local_read_slot0,
    const uint8_t *local_read_slot1, SignalSlot *peer_flags0,
    SignalSlot *peer_flags1, SignalSlot *local_flags0, SignalSlot *local_flags1,
    uint32_t *d_step_counter) {
  const uint32_t seq = (*d_step_counter) + 1u;
  const uint32_t slot = seq & 1u;
  uint8_t *dst_peer = (slot == 0u) ? peer_write_slot0 : peer_write_slot1;
  const uint8_t *src_peer = (slot == 0u) ? local_read_slot0 : local_read_slot1;
  uint32_t *pflag =
      (slot == 0u) ? &peer_flags0[0].value : &peer_flags1[0].value;
  uint32_t *lflag =
      (slot == 0u) ? &local_flags0[0].value : &local_flags1[0].value;

  if constexpr (kRegVecs > 0 && sizeof(T) == 2) {
    const size_t n_vec = (num_elems * sizeof(T)) >> 4;
    const auto *send_v = reinterpret_cast<const uint4 *>(send_buf);
    auto *dst_peer_v = reinterpret_cast<uint4 *>(dst_peer);
    uint4 a_reg[kRegVecs];
#pragma unroll
    for (int k = 0; k < kRegVecs; ++k) {
      const size_t idx = static_cast<size_t>(k) * blockDim.x +
                         static_cast<size_t>(threadIdx.x);
      if (idx < n_vec) {
        a_reg[k] = send_v[idx];
        st_global_cs_v4(dst_peer_v + idx, a_reg[k]);
      }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
      signal_peer(pflag, seq);
    }

    // Overlap extra_add_buf (residual) loads with PCIe flight while thread 0
    // polls for peer completion!
    uint4 e_reg[kRegVecs];
    if (extra_add_buf != nullptr) {
      const auto *extra_v = reinterpret_cast<const uint4 *>(extra_add_buf);
#pragma unroll
      for (int k = 0; k < kRegVecs; ++k) {
        const size_t idx = static_cast<size_t>(k) * blockDim.x +
                           static_cast<size_t>(threadIdx.x);
        if (idx < n_vec) {
          e_reg[k] = extra_v[idx];
        }
      }
    }

    if (threadIdx.x == 0) {
      wait_for_signal(lflag, seq);
    }
    __syncthreads();

    const auto *peer_v = reinterpret_cast<const uint4 *>(src_peer);
    auto *out_v = reinterpret_cast<uint4 *>(recv_buf);
    if (extra_add_buf != nullptr) {
#pragma unroll
      for (int k = 0; k < kRegVecs; ++k) {
        const size_t idx = static_cast<size_t>(k) * blockDim.x +
                           static_cast<size_t>(threadIdx.x);
        if (idx < n_vec) {
          const uint4 p = ld_global_cv_v4(peer_v + idx);
          out_v[idx] = add_vec16_2<T>(add_vec16_2<T>(a_reg[k], p), e_reg[k]);
        }
      }
    } else {
#pragma unroll
      for (int k = 0; k < kRegVecs; ++k) {
        const size_t idx = static_cast<size_t>(k) * blockDim.x +
                           static_cast<size_t>(threadIdx.x);
        if (idx < n_vec) {
          const uint4 p = ld_global_cv_v4(peer_v + idx);
          out_v[idx] = add_vec16_2<T>(a_reg[k], p);
        }
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      *d_step_counter = seq;
    }
    return;
  }

  const size_t bytes = num_elems * sizeof(T);
  copy_bytes_vec16_cs(dst_peer, reinterpret_cast<const uint8_t *>(send_buf),
                      bytes, threadIdx.x, blockDim.x);
  __syncthreads();

  if (threadIdx.x == 0) {
    signal_peer(pflag, seq);
    wait_for_signal(lflag, seq);
  }
  __syncthreads();

  reduce_two_or_three<T>(send_buf, reinterpret_cast<const T *>(src_peer),
                         extra_add_buf, recv_buf, num_elems, threadIdx.x,
                         blockDim.x);
  __syncthreads();

  if (threadIdx.x == 0) {
    *d_step_counter = seq;
  }
}

__device__ __forceinline__ unsigned comm_warp_reduce_max_u32(unsigned v) {
#if __CUDA_ARCH__ >= 800
  unsigned out;
  asm("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(out) : "r"(v));
  return out;
#else
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    v = max(v, __shfl_xor_sync(0xFFFFFFFFu, v, d));
  }
  return v;
#endif
}

// Four-in-one single-CTA register-cached AllReduce + optional residual add +
// RMSNorm + symmetric per-row INT8 quantization for BF16 hidden states.
//   - Block size = kH / 8 threads (640T for H=5120, 256T for H=2048): each
//     thread owns the exact same 8 channels across all m = 0..kM-1, matching
//     fused_rmsnorm_quant_int8_fixed_kernel bit-for-bit across M=1..4!
//   - Preloads extra_add_buf & gamma during PCIe flight and issues all kM peer
//     PCIe RX loads in a single concurrent burst with ONE block barrier.
template <int32_t kH, int32_t kM>
__global__ void fused_allreduce_add_rmsnorm_quant_bf16_i8_kernel(
    const __nv_bfloat16 *__restrict__ send_buf,
    const __nv_bfloat16 *__restrict__ extra_add_buf,
    __nv_bfloat16 *__restrict__ recv_buf,
    const __nv_bfloat16 *__restrict__ gamma, int8_t *__restrict__ out_q,
    float *__restrict__ out_scales, float eps, float weight_offset,
    uint8_t *peer_write_slot0, uint8_t *peer_write_slot1,
    const uint8_t *local_read_slot0, const uint8_t *local_read_slot1,
    SignalSlot *peer_flags0, SignalSlot *peer_flags1, SignalSlot *local_flags0,
    SignalSlot *local_flags1, uint32_t *d_step_counter) {
  static_assert((kH % 256) == 0 && kH <= 8192, "kH must be multiple of 256");
  constexpr int32_t kRowVecs = kH >> 3; // 640 for H=5120, 256 for H=2048
  constexpr int32_t kWarps = kRowVecs >> 5;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;

  const uint32_t seq = (*d_step_counter) + 1u;
  const uint32_t slot = seq & 1u;
  uint8_t *dst_peer = (slot == 0u) ? peer_write_slot0 : peer_write_slot1;
  const uint8_t *src_peer = (slot == 0u) ? local_read_slot0 : local_read_slot1;
  uint32_t *pflag =
      (slot == 0u) ? &peer_flags0[0].value : &peer_flags1[0].value;
  uint32_t *lflag =
      (slot == 0u) ? &local_flags0[0].value : &local_flags1[0].value;

  const auto *send_v = reinterpret_cast<const uint4 *>(send_buf);
  auto *dst_peer_v = reinterpret_cast<uint4 *>(dst_peer);
  const auto *peer_v = reinterpret_cast<const uint4 *>(src_peer);
  auto *out_v = reinterpret_cast<uint4 *>(recv_buf);

  uint4 a_reg[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const size_t idx = static_cast<size_t>(m) * kRowVecs + tid;
    a_reg[m] = send_v[idx];
    st_global_cs_v4(dst_peer_v + idx, a_reg[m]);
  }
  __syncthreads();

  if (tid == 0) {
    signal_peer(pflag, seq);
  }

  // Overlap residual and gamma loads with PCIe flight before waiting on peer!
  uint4 e_reg[kM];
  if (extra_add_buf != nullptr) {
    const auto *extra_v = reinterpret_cast<const uint4 *>(extra_add_buf);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      e_reg[m] = extra_v[static_cast<size_t>(m) * kRowVecs + tid];
    }
  }
  const uint4 g_reg = reinterpret_cast<const uint4 *>(gamma)[tid];

  if (tid == 0) {
    wait_for_signal(lflag, seq);
    *d_step_counter = seq;
  }
  __syncthreads();

  uint4 p_reg[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    p_reg[m] =
        ld_global_cv_v4(peer_v + static_cast<size_t>(m) * kRowVecs + tid);
  }

  const auto *gb = reinterpret_cast<const __nv_bfloat16 *>(&g_reg);
  float g_w[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    g_w[k] = __bfloat162float(gb[k]) + weight_offset;
  }

  __shared__ float2 s_stats[kM][kWarps];

#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const size_t idx = static_cast<size_t>(m) * kRowVecs + tid;
    const uint4 h_u4 =
        (extra_add_buf != nullptr)
            ? add_vec16_2<__nv_bfloat16>(
                  add_vec16_2<__nv_bfloat16>(a_reg[m], p_reg[m]), e_reg[m])
            : add_vec16_2<__nv_bfloat16>(a_reg[m], p_reg[m]);
    out_v[idx] = h_u4;
    a_reg[m] = h_u4;

    const auto *hb = reinterpret_cast<const __nv_bfloat16 *>(&h_u4);
    float sum_sq = 0.0f;
    float local_max = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float h = __bfloat162float(hb[k]);
      sum_sq = fmaf(h, h, sum_sq);
      local_max = fmaxf(local_max, fabsf(h * g_w[k]));
    }

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, d);
    }
    const unsigned peak = comm_warp_reduce_max_u32(__float_as_uint(local_max));
    if (lane == 0) {
      s_stats[m][warp] = make_float2(sum_sq, __uint_as_float(peak));
    }
  }

  __syncthreads();

#pragma unroll
  for (int m = 0; m < kM; ++m) {
    float b_sum_sq;
    float b_abs_max;
    if constexpr (kWarps == 8) {
      const float2 pair = s_stats[m][tid & 7];
      b_sum_sq = pair.x;
#pragma unroll
      for (int d = 4; d > 0; d >>= 1) {
        b_sum_sq += __shfl_xor_sync(0xFFFFFFFFu, b_sum_sq, d);
      }
      b_abs_max =
          __uint_as_float(comm_warp_reduce_max_u32(__float_as_uint(pair.y)));
    } else {
      const float2 pair =
          (lane < kWarps) ? s_stats[m][lane] : make_float2(0.0f, 0.0f);
      b_sum_sq = pair.x;
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        b_sum_sq += __shfl_xor_sync(0xFFFFFFFFu, b_sum_sq, d);
      }
      b_abs_max =
          __uint_as_float(comm_warp_reduce_max_u32(__float_as_uint(pair.y)));
    }

    const float norm_max =
        b_abs_max * rsqrtf(b_sum_sq / static_cast<float>(kH) + eps);
    if (tid == 0) {
      out_scales[m] = (norm_max > 1e-8f) ? (norm_max / 127.0f) : 1.0f;
    }
    const float inv_scale = (norm_max > 1e-8f) ? (127.0f / b_abs_max) : 0.0f;

    const auto *hb = reinterpret_cast<const __nv_bfloat16 *>(&a_reg[m]);
    int8_t q[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float z = __bfloat162float(hb[k]) * g_w[k];
      int qi = __float2int_rn(z * inv_scale);
      qi = max(-127, min(127, qi));
      q[k] = static_cast<int8_t>(qi);
    }
    reinterpret_cast<uint2 *>(out_q + static_cast<size_t>(m) * kH)[tid] =
        *reinterpret_cast<const uint2 *>(q);
  }
}

// Pipelined Full-Duplex AllReduce (+ optional residual add).
// Block 0 streams outgoing chunks 0..kChunks-1 over PCIe TX while blocks
// 1..grid-1 pull & reduce incoming peer chunks concurrently over PCIe RX.
template <typename T, int kChunks = kFullDuplexChunks>
__global__ void fused_allreduce_fullduplex_kernel(
    const T *__restrict__ send_buf, const T *__restrict__ extra_add_buf,
    T *__restrict__ recv_buf, size_t num_elems, uint8_t *peer_write_slot0,
    uint8_t *peer_write_slot1, const uint8_t *local_read_slot0,
    const uint8_t *local_read_slot1, SignalSlot *peer_flags0,
    SignalSlot *peer_flags1, SignalSlot *local_flags0, SignalSlot *local_flags1,
    uint32_t *d_step_counter, uint32_t *d_arrived_blocks) {
  const uint32_t seq = (*d_step_counter) + 1u;
  const uint32_t slot = seq & 1u;
  uint8_t *dst_peer = (slot == 0u) ? peer_write_slot0 : peer_write_slot1;
  const uint8_t *src_peer = (slot == 0u) ? local_read_slot0 : local_read_slot1;
  SignalSlot *pflags = (slot == 0u) ? peer_flags0 : peer_flags1;
  SignalSlot *lflags = (slot == 0u) ? local_flags0 : local_flags1;

  const int bid = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int rx_blocks = static_cast<int>(gridDim.x) - 1;
  const size_t bytes = num_elems * sizeof(T);
  const size_t n_vec = bytes >> 4;
  const size_t chunk_vec = (n_vec + kChunks - 1) / kChunks;

  if (bid == 0) {
    auto *dst_v = reinterpret_cast<uint4 *>(dst_peer);
    const auto *src_v = reinterpret_cast<const uint4 *>(send_buf);
    for (int c = 0; c < kChunks; ++c) {
      const size_t c0 = static_cast<size_t>(c) * chunk_vec;
      const size_t c1 = (c0 < n_vec) ? min(n_vec, c0 + chunk_vec) : n_vec;
      if (c0 < c1) {
        copy_vec16_range_cs(dst_v, src_v, c0, c1, tid, blockDim.x);
      }
      if (c == kChunks - 1) {
        const size_t tail_start = n_vec << 4;
        const auto *src_b = reinterpret_cast<const uint8_t *>(send_buf);
        for (size_t j = tail_start + tid; j < bytes; j += blockDim.x) {
          dst_peer[j] = src_b[j];
        }
      }
      __syncthreads();
      if (tid == 0) {
        signal_peer(&pflags[c].value, seq);
      }
    }
  } else {
    const int rx_bid = bid - 1;
    const auto *peer_t = reinterpret_cast<const T *>(src_peer);
    for (int c = 0; c < kChunks; ++c) {
      const size_t c0 = static_cast<size_t>(c) * chunk_vec;
      const size_t c1 = (c0 < n_vec) ? min(n_vec, c0 + chunk_vec) : n_vec;
      if (tid == 0) {
        wait_for_signal(&lflags[c].value, seq);
      }
      __syncthreads();
      if (c0 < c1) {
        const size_t len = c1 - c0;
        const size_t sub = (len + rx_blocks - 1) / rx_blocks;
        const size_t s0 = c0 + static_cast<size_t>(rx_bid) * sub;
        const size_t s1 = min(c1, s0 + sub);
        if (s0 < s1) {
          reduce_vec16_range<T>(send_buf, peer_t, extra_add_buf, recv_buf, s0,
                                s1, tid, blockDim.x);
        }
      }
      if (c == kChunks - 1 && rx_bid == 0) {
        constexpr size_t kElemsPerVec = 16 / sizeof(T);
        for (size_t i = n_vec * kElemsPerVec + tid; i < num_elems;
             i += blockDim.x) {
          if constexpr (sizeof(T) == 2) {
            recv_buf[i] = (extra_add_buf != nullptr)
                              ? add_elem(add_elem(send_buf[i], peer_t[i]),
                                         extra_add_buf[i])
                              : add_elem(send_buf[i], peer_t[i]);
          } else {
            recv_buf[i] = (extra_add_buf != nullptr)
                              ? (send_buf[i] + peer_t[i] + extra_add_buf[i])
                              : (send_buf[i] + peer_t[i]);
          }
        }
      }
      __syncthreads();
    }
  }

  __syncthreads();
  if (tid == 0) {
    const uint32_t done = atomicAdd(d_arrived_blocks, 1u) + 1u;
    if (done == gridDim.x) {
      *d_arrived_blocks = 0u;
      *d_step_counter = seq;
    }
  }
}

// 1-thread Copy-Engine chunk completion marker on dedicated tx_stream.
__global__ void ce_signal_chunk_kernel(uint32_t *flag_ptr, uint32_t seq) {
  signal_peer(flag_ptr, seq);
}

// Chunked RX+reduce kernel paired with async Copy-Engine D2H push.
template <typename T>
__global__ void ce_wait_reduce_chunked_kernel(
    const T *__restrict__ local_buf, const T *__restrict__ extra_add_buf,
    T *__restrict__ recv_buf, size_t num_elems, const uint8_t *src_peer,
    SignalSlot *lflags, uint32_t seq) {
  const int rx_bid = static_cast<int>(blockIdx.x);
  const int rx_blocks = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const size_t bytes = num_elems * sizeof(T);
  const size_t n_vec = bytes >> 4;
  const size_t chunk_vec = (n_vec + kCeChunks - 1) / kCeChunks;
  const auto *peer_t = reinterpret_cast<const T *>(src_peer);

  for (int c = 0; c < kCeChunks; ++c) {
    const size_t c0 = static_cast<size_t>(c) * chunk_vec;
    const size_t c1 = (c0 < n_vec) ? min(n_vec, c0 + chunk_vec) : n_vec;
    if (tid == 0) {
      wait_for_signal(&lflags[c].value, seq);
    }
    __syncthreads();
    if (c0 < c1) {
      const size_t len = c1 - c0;
      const size_t sub = (len + rx_blocks - 1) / rx_blocks;
      const size_t s0 = c0 + static_cast<size_t>(rx_bid) * sub;
      const size_t s1 = min(c1, s0 + sub);
      if (s0 < s1) {
        reduce_vec16_range<T>(local_buf, peer_t, extra_add_buf, recv_buf, s0,
                              s1, tid, blockDim.x);
      }
    }
    if (c == kCeChunks - 1 && rx_bid == 0) {
      constexpr size_t kElemsPerVec = 16 / sizeof(T);
      for (size_t i = n_vec * kElemsPerVec + tid; i < num_elems;
           i += blockDim.x) {
        if constexpr (sizeof(T) == 2) {
          recv_buf[i] = (extra_add_buf != nullptr)
                            ? add_elem(add_elem(local_buf[i], peer_t[i]),
                                       extra_add_buf[i])
                            : add_elem(local_buf[i], peer_t[i]);
        } else {
          recv_buf[i] = (extra_add_buf != nullptr)
                            ? (local_buf[i] + peer_t[i] + extra_add_buf[i])
                            : (local_buf[i] + peer_t[i]);
        }
      }
    }
    __syncthreads();
  }
}

// Multi-block bulk push kernel for split-phase overlap (graph-safe path).
// Note: d_step_counter is NOT incremented here; wait_reduce increments it so
// both phases observe the exact same (seq, slot).
__global__ void
split_push_kernel(const uint8_t *__restrict__ send_buf, size_t bytes,
                  uint8_t *peer_write_slot0, uint8_t *peer_write_slot1,
                  SignalSlot *peer_flags0, SignalSlot *peer_flags1,
                  uint32_t *d_step_counter, uint32_t *d_arrived_blocks) {
  const uint32_t seq = (*d_step_counter) + 1u;
  const uint32_t slot = seq & 1u;
  uint8_t *dst_peer = (slot == 0u) ? peer_write_slot0 : peer_write_slot1;
  uint32_t *pflag =
      (slot == 0u) ? &peer_flags0[0].value : &peer_flags1[0].value;

  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  copy_bytes_vec16_cs(dst_peer, send_buf, bytes, tid, stride);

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
    const uint8_t *local_read_slot1, SignalSlot *local_flags0,
    SignalSlot *local_flags1, uint32_t *d_step_counter,
    uint32_t *d_arrived_blocks) {
  const uint32_t seq = (*d_step_counter) + 1u;
  const uint32_t slot = seq & 1u;
  const uint8_t *src_peer = (slot == 0u) ? local_read_slot0 : local_read_slot1;
  uint32_t *lflag =
      (slot == 0u) ? &local_flags0[0].value : &local_flags1[0].value;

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

int choose_push_blocks(size_t bytes) {
  return (bytes <= kFastPathMaxBytes) ? 1 : 2;
}

int choose_wait_blocks(size_t bytes) {
  return (bytes <= kFastPathMaxBytes) ? 1 : 4;
}

int choose_small_threads(size_t bytes) {
  return (bytes >= 16 * 1024) ? 512 : kThreadsPerBlock;
}

class PcieDualCommunicator final : public ICommunicator {
public:
  ~PcieDualCommunicator() override = default;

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
    // barriers) and dedicated Copy-Engine TX streams for prefill overlap.
    for (int r = 0; r < kNumRanks; ++r) {
      const int dev = dev_ids_[r];
      CudaDeviceGuard guard(dev);
      EDGENG_TRY(d_step_counter_[r].allocate_zeroed(dev, 1));
      EDGENG_TRY(d_push_blocks_[r].allocate_zeroed(dev, 1));
      EDGENG_TRY(d_wait_blocks_[r].allocate_zeroed(dev, 1));
      int least_prio = 0, greatest_prio = 0;
      EDGENG_CUDA_CHECK(
          cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
      EDGENG_TRY(tx_stream_[r].create_with_priority(dev, greatest_prio));
      EDGENG_TRY(ev_push_start_[r].create(dev, cudaEventDisableTiming));
      EDGENG_TRY(ev_push_done_[r].create(dev, cudaEventDisableTiming));
    }

    if (use_p2p) {
      for (int r = 0; r < kNumRanks; ++r) {
        const int dev = dev_ids_[r];
        EDGENG_TRY(p2p_recv_buf_[r].allocate(dev, buffer_bytes_ * kNumSlots));
        EDGENG_TRY(p2p_recv_flags_[r].allocate_zeroed(
            dev, static_cast<size_t>(kFullDuplexChunks) * kNumSlots));
      }
      for (int r = 0; r < kNumRanks; ++r) {
        const int peer = 1 - r;
        for (int s = 0; s < kNumSlots; ++s) {
          peer_write_buf_[r][s] =
              p2p_recv_buf_[peer].data() + s * buffer_bytes_;
          local_read_buf_[r][s] = p2p_recv_buf_[r].data() + s * buffer_bytes_;
          peer_flags_[r][s] =
              p2p_recv_flags_[peer].data() + s * kFullDuplexChunks;
          local_flags_[r][s] =
              p2p_recv_flags_[r].data() + s * kFullDuplexChunks;
        }
      }
    } else {
      const size_t total_shm_data = buffer_bytes_ * kNumSlots * kNumRanks;
      const size_t total_shm_flags =
          static_cast<size_t>(kFullDuplexChunks) * kNumSlots * kNumRanks;
      const size_t total_ce_flags =
          static_cast<size_t>(kCeChunks) * kNumSlots * kNumRanks;
      const std::vector<int> dev_vec(dev_ids_.begin(), dev_ids_.end());
      EDGENG_TRY(h_shm_data_.allocate_for_devices(dev_vec, total_shm_data));
      EDGENG_TRY(h_shm_flags_.allocate_for_devices(dev_vec, total_shm_flags));
      EDGENG_TRY(h_ce_data_.allocate_for_devices(dev_vec, total_shm_data));
      EDGENG_TRY(h_ce_flags_.allocate_for_devices(dev_vec, total_ce_flags));
      h_shm_flags_.zero();
      h_ce_flags_.zero();

      for (int r = 0; r < kNumRanks; ++r) {
        uint8_t *dev_data_base = h_shm_data_.device_data(dev_ids_[r]);
        SignalSlot *dev_flag_base = h_shm_flags_.device_data(dev_ids_[r]);
        uint8_t *dev_ce_data_base = h_ce_data_.device_data(dev_ids_[r]);
        SignalSlot *dev_ce_flag_base = h_ce_flags_.device_data(dev_ids_[r]);
        uint8_t *host_ce_base = h_ce_data_.host_data();
        const int peer = 1 - r;
        for (int s = 0; s < kNumSlots; ++s) {
          // Rank r writes into its own outgoing lane [r][s] and reads peer's
          // lane [peer][s].
          peer_write_buf_[r][s] =
              dev_data_base + (r * kNumSlots + s) * buffer_bytes_;
          local_read_buf_[r][s] =
              dev_data_base + (peer * kNumSlots + s) * buffer_bytes_;
          peer_flags_[r][s] =
              dev_flag_base + (r * kNumSlots + s) * kFullDuplexChunks;
          local_flags_[r][s] =
              dev_flag_base + (peer * kNumSlots + s) * kFullDuplexChunks;

          h_ce_tx_[r][s] = host_ce_base + (r * kNumSlots + s) * buffer_bytes_;
          ce_rx_dev_[r][s] =
              dev_ce_data_base + (peer * kNumSlots + s) * buffer_bytes_;
          ce_tx_flags_[r][s] =
              dev_ce_flag_base + (r * kNumSlots + s) * kCeChunks;
          ce_rx_flags_[r][s] =
              dev_ce_flag_base + (peer * kNumSlots + s) * kCeChunks;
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
    return all_reduce_add(send_buf, nullptr, recv_buf, num_elems, dtype, rank,
                          stream);
  }

  Status all_reduce_add(const void *send_buf, const void *extra_add_buf,
                        void *recv_buf, size_t num_elems, DType dtype, int rank,
                        cudaStream_t stream) override {
    EDGENG_TRY(validate_args(rank, num_elems, dtype));

    const size_t elem_bytes = dtype_element_bytes(dtype);
    const size_t bytes = num_elems * elem_bytes;

    if (bytes <= kFastPathMaxBytes) {
      return dispatch_small_fused(send_buf, extra_add_buf, recv_buf, num_elems,
                                  dtype, rank, stream);
    }
    return dispatch_fullduplex(send_buf, extra_add_buf, recv_buf, num_elems,
                               dtype, rank, stream);
  }

  Status all_reduce_add_rmsnorm_quant(
      const void *send_buf, const void *extra_add_buf, void *recv_buf,
      const void *norm_weight, void *out_quant_data, void *out_quant_scales,
      int32_t num_tokens, int32_t hidden_size, DType hidden_dtype,
      DType quant_dtype, float eps, float rms_weight_offset, int rank,
      cudaStream_t stream, bool &fused_executed) override {
    fused_executed = false;
    // Note: for H=5120, single-CTA 640T fused AR+Norm wins decisively on M=1..2
    // (7.1 us vs 9.0 us, 9.4 us vs 10.8 us). For M=3..4 (30..40 KB), 1024T
    // unfused AR + multi-SM RMSNorm runs faster (13.6 us vs 13.9 us) -> fall
    // back cleanly when H==5120 && num_tokens > 2!
    if (num_tokens <= 0 || num_tokens > 4 || hidden_dtype != DType::BF16 ||
        quant_dtype != DType::INT8 ||
        (hidden_size != 5120 && hidden_size != 2048) ||
        (hidden_size == 5120 && num_tokens > 2) || !norm_weight ||
        !out_quant_data || !out_quant_scales) {
      return Status::ok();
    }
    const size_t num_elems =
        static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size);
    EDGENG_TRY(validate_args(rank, num_elems, hidden_dtype));

    CudaDeviceGuard guard(dev_ids_[rank]);
    auto launch = [&]<int32_t kH, int32_t kM>() {
      constexpr int32_t kThreads = kH >> 3;
      fused_allreduce_add_rmsnorm_quant_bf16_i8_kernel<kH, kM>
          <<<1, kThreads, 0, stream>>>(
              static_cast<const __nv_bfloat16 *>(send_buf),
              static_cast<const __nv_bfloat16 *>(extra_add_buf),
              static_cast<__nv_bfloat16 *>(recv_buf),
              static_cast<const __nv_bfloat16 *>(norm_weight),
              static_cast<int8_t *>(out_quant_data),
              static_cast<float *>(out_quant_scales), eps, rms_weight_offset,
              peer_write_buf_[rank][0], peer_write_buf_[rank][1],
              local_read_buf_[rank][0], local_read_buf_[rank][1],
              peer_flags_[rank][0], peer_flags_[rank][1], local_flags_[rank][0],
              local_flags_[rank][1], d_step_counter_[rank].data());
    };

    if (hidden_size == 5120) {
      switch (num_tokens) {
      case 1:
        launch.template operator()<5120, 1>();
        break;
      case 2:
        launch.template operator()<5120, 2>();
        break;
      case 3:
        launch.template operator()<5120, 3>();
        break;
      case 4:
        launch.template operator()<5120, 4>();
        break;
      default:
        return Status::ok();
      }
    } else {
      switch (num_tokens) {
      case 1:
        launch.template operator()<2048, 1>();
        break;
      case 2:
        launch.template operator()<2048, 2>();
        break;
      case 3:
        launch.template operator()<2048, 3>();
        break;
      case 4:
        launch.template operator()<2048, 4>();
        break;
      default:
        return Status::ok();
      }
    }
    EDGENG_CUDA_CHECK(cudaGetLastError());
    fused_executed = true;
    return Status::ok();
  }

  Status all_reduce_push(const void *send_buf, size_t num_elems, DType dtype,
                         int rank, cudaStream_t stream) override {
    EDGENG_TRY(validate_args(rank, num_elems, dtype));
    const size_t bytes = num_elems * dtype_element_bytes(dtype);

    CudaDeviceGuard guard(dev_ids_[rank]);

    // For large non-captured prefill payloads over HostMappedShm, offload
    // chunked D2H push onto the dedicated Copy Engine stream so compute_stream
    // overlaps Shared Expert MLP at 100% SM throughput.
    if (!p2p_enabled_ && bytes >= kCeOverlapMinBytes) {
      cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
          cap_st == cudaStreamCaptureStatusNone) {
        const uint32_t seq = ++ce_seq_[rank];
        const uint32_t slot = seq & 1u;
        ce_pending_[rank] = true;

        cudaStream_t tx_s = tx_stream_[rank].get();
        EDGENG_CUDA_CHECK(cudaEventRecord(ev_push_start_[rank].get(), stream));
        EDGENG_CUDA_CHECK(
            cudaStreamWaitEvent(tx_s, ev_push_start_[rank].get(), 0));

        const size_t n_vec = bytes >> 4;
        const size_t chunk_vec = (n_vec + kCeChunks - 1) / kCeChunks;
        const auto *src_b = static_cast<const uint8_t *>(send_buf);
        for (int c = 0; c < kCeChunks; ++c) {
          const size_t off = (static_cast<size_t>(c) * chunk_vec) << 4;
          const size_t end =
              (c == kCeChunks - 1)
                  ? bytes
                  : std::min(bytes, (static_cast<size_t>(c + 1) * chunk_vec)
                                        << 4);
          if (end > off) {
            EDGENG_CUDA_CHECK(cudaMemcpyAsync(h_ce_tx_[rank][slot] + off,
                                              src_b + off, end - off,
                                              cudaMemcpyDeviceToHost, tx_s));
          }
          ce_signal_chunk_kernel<<<1, 1, 0, tx_s>>>(
              &ce_tx_flags_[rank][slot][c].value, seq);
          EDGENG_CUDA_CHECK(cudaGetLastError());
        }
        EDGENG_CUDA_CHECK(cudaEventRecord(ev_push_done_[rank].get(), tx_s));
        return Status::ok();
      }
    }

    ce_pending_[rank] = false;
    const int blocks = choose_push_blocks(bytes);
    const int threads =
        (blocks == 1) ? choose_small_threads(bytes) : kThreadsPerBlock;
    split_push_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t *>(send_buf), bytes, peer_write_buf_[rank][0],
        peer_write_buf_[rank][1], peer_flags_[rank][0], peer_flags_[rank][1],
        d_step_counter_[rank].data(), d_push_blocks_[rank].data());
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }

  Status all_reduce_wait_reduce(const void *local_buf,
                                const void *extra_add_buf, void *recv_buf,
                                size_t num_elems, DType dtype, int rank,
                                cudaStream_t stream) override {
    EDGENG_TRY(validate_args(rank, num_elems, dtype));
    const size_t bytes = num_elems * dtype_element_bytes(dtype);

    CudaDeviceGuard guard(dev_ids_[rank]);

    if (ce_pending_[rank]) {
      ce_pending_[rank] = false;
      const uint32_t seq = ce_seq_[rank];
      const uint32_t slot = seq & 1u;
      constexpr int kRxBlocks = 4;
      constexpr int kRxThreads = 512;
      switch (dtype) {
      case DType::BF16:
        ce_wait_reduce_chunked_kernel<__nv_bfloat16>
            <<<kRxBlocks, kRxThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16 *>(local_buf),
                static_cast<const __nv_bfloat16 *>(extra_add_buf),
                static_cast<__nv_bfloat16 *>(recv_buf), num_elems,
                ce_rx_dev_[rank][slot], ce_rx_flags_[rank][slot], seq);
        break;
      case DType::FP16:
        ce_wait_reduce_chunked_kernel<__half>
            <<<kRxBlocks, kRxThreads, 0, stream>>>(
                static_cast<const __half *>(local_buf),
                static_cast<const __half *>(extra_add_buf),
                static_cast<__half *>(recv_buf), num_elems,
                ce_rx_dev_[rank][slot], ce_rx_flags_[rank][slot], seq);
        break;
      case DType::FP32:
        ce_wait_reduce_chunked_kernel<float>
            <<<kRxBlocks, kRxThreads, 0, stream>>>(
                static_cast<const float *>(local_buf),
                static_cast<const float *>(extra_add_buf),
                static_cast<float *>(recv_buf), num_elems,
                ce_rx_dev_[rank][slot], ce_rx_flags_[rank][slot], seq);
        break;
      default:
        return Status::error(-1,
                             "Unsupported dtype for all_reduce_wait_reduce");
      }
      EDGENG_CUDA_CHECK(cudaGetLastError());
      // Ensure our own Copy-Engine TX finished before next layer overwrites
      // send_buf.
      EDGENG_CUDA_CHECK(
          cudaStreamWaitEvent(stream, ev_push_done_[rank].get(), 0));
      return Status::ok();
    }

    const int blocks = choose_wait_blocks(bytes);
    const int threads = (blocks == 1) ? choose_small_threads(bytes) : 512;
    switch (dtype) {
    case DType::BF16:
      split_wait_reduce_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
          static_cast<const __nv_bfloat16 *>(local_buf),
          static_cast<const __nv_bfloat16 *>(extra_add_buf),
          static_cast<__nv_bfloat16 *>(recv_buf), num_elems,
          local_read_buf_[rank][0], local_read_buf_[rank][1],
          local_flags_[rank][0], local_flags_[rank][1],
          d_step_counter_[rank].data(), d_wait_blocks_[rank].data());
      break;
    case DType::FP16:
      split_wait_reduce_kernel<__half><<<blocks, threads, 0, stream>>>(
          static_cast<const __half *>(local_buf),
          static_cast<const __half *>(extra_add_buf),
          static_cast<__half *>(recv_buf), num_elems, local_read_buf_[rank][0],
          local_read_buf_[rank][1], local_flags_[rank][0],
          local_flags_[rank][1], d_step_counter_[rank].data(),
          d_wait_blocks_[rank].data());
      break;
    case DType::FP32:
      split_wait_reduce_kernel<float><<<blocks, threads, 0, stream>>>(
          static_cast<const float *>(local_buf),
          static_cast<const float *>(extra_add_buf),
          static_cast<float *>(recv_buf), num_elems, local_read_buf_[rank][0],
          local_read_buf_[rank][1], local_flags_[rank][0],
          local_flags_[rank][1], d_step_counter_[rank].data(),
          d_wait_blocks_[rank].data());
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

  Status all_gather_small(const void *send_buf, void *recv_all_buf,
                          size_t per_rank_bytes, size_t recv_rank_stride_bytes,
                          int rank, cudaStream_t stream) override {
    if (rank < 0 || rank >= kNumRanks) {
      return Status::error(-1, "Invalid rank in all_gather_small");
    }
    if (per_rank_bytes == 0) {
      return Status::ok();
    }
    if (per_rank_bytes > kFastPathMaxBytes || per_rank_bytes > buffer_bytes_) {
      return Status::error(
          -1, "all_gather_small payload exceeds small-message buffer limit");
    }
    const size_t stride =
        (recv_rank_stride_bytes > 0) ? recv_rank_stride_bytes : per_rank_bytes;
    if (stride < per_rank_bytes) {
      return Status::error(
          -1, "all_gather_small recv_rank_stride_bytes < per_rank_bytes");
    }
    CudaDeviceGuard guard(dev_ids_[rank]);
    const int threads = choose_small_threads(per_rank_bytes);
    fused_allgather_small_kernel<<<1, threads, 0, stream>>>(
        static_cast<const uint8_t *>(send_buf),
        static_cast<uint8_t *>(recv_all_buf), per_rank_bytes, stride, rank,
        peer_write_buf_[rank][0], peer_write_buf_[rank][1],
        local_read_buf_[rank][0], local_read_buf_[rank][1],
        peer_flags_[rank][0], peer_flags_[rank][1], local_flags_[rank][0],
        local_flags_[rank][1], d_step_counter_[rank].data());
    EDGENG_CUDA_CHECK(cudaGetLastError());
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

  Status dispatch_small_fused(const void *send_buf, const void *extra_add_buf,
                              void *recv_buf, size_t num_elems, DType dtype,
                              int rank, cudaStream_t stream) {
    CudaDeviceGuard guard(dev_ids_[rank]);
    const size_t bytes = num_elems * dtype_element_bytes(dtype);
    const bool aligned16 = (bytes & 15u) == 0u;
    const size_t n_vec = bytes >> 4;

    auto launch_2b = [&]<typename T>() {
      if (aligned16 && n_vec > 0 && n_vec <= 1024) {
        // <= 16 KB (e.g. K=0 H=5120 -> 640 uint4): 1 uint4/thread -> 0 reload!
        const int threads = static_cast<int>(((n_vec + 31u) / 32u) * 32u);
        fused_allreduce_small_kernel<T, 1><<<1, threads, 0, stream>>>(
            static_cast<const T *>(send_buf),
            static_cast<const T *>(extra_add_buf), static_cast<T *>(recv_buf),
            num_elems, peer_write_buf_[rank][0], peer_write_buf_[rank][1],
            local_read_buf_[rank][0], local_read_buf_[rank][1],
            peer_flags_[rank][0], peer_flags_[rank][1], local_flags_[rank][0],
            local_flags_[rank][1], d_step_counter_[rank].data());
      } else if (aligned16 && n_vec <= 4096) {
        // 16..64 KB (e.g. K=3 M=4 H=5120 -> 2560 uint4): 1024T x 2..4 reg vecs
        // = 32 concurrent PCIe warps in 1 CTA with a single system fence!
        constexpr int threads = 1024;
        if (n_vec <= 2048) {
          fused_allreduce_small_kernel<T, 2><<<1, threads, 0, stream>>>(
              static_cast<const T *>(send_buf),
              static_cast<const T *>(extra_add_buf), static_cast<T *>(recv_buf),
              num_elems, peer_write_buf_[rank][0], peer_write_buf_[rank][1],
              local_read_buf_[rank][0], local_read_buf_[rank][1],
              peer_flags_[rank][0], peer_flags_[rank][1], local_flags_[rank][0],
              local_flags_[rank][1], d_step_counter_[rank].data());
        } else if (n_vec <= 3072) {
          fused_allreduce_small_kernel<T, 3><<<1, threads, 0, stream>>>(
              static_cast<const T *>(send_buf),
              static_cast<const T *>(extra_add_buf), static_cast<T *>(recv_buf),
              num_elems, peer_write_buf_[rank][0], peer_write_buf_[rank][1],
              local_read_buf_[rank][0], local_read_buf_[rank][1],
              peer_flags_[rank][0], peer_flags_[rank][1], local_flags_[rank][0],
              local_flags_[rank][1], d_step_counter_[rank].data());
        } else {
          fused_allreduce_small_kernel<T, 4><<<1, threads, 0, stream>>>(
              static_cast<const T *>(send_buf),
              static_cast<const T *>(extra_add_buf), static_cast<T *>(recv_buf),
              num_elems, peer_write_buf_[rank][0], peer_write_buf_[rank][1],
              local_read_buf_[rank][0], local_read_buf_[rank][1],
              peer_flags_[rank][0], peer_flags_[rank][1], local_flags_[rank][0],
              local_flags_[rank][1], d_step_counter_[rank].data());
        }
      } else {
        const int threads = choose_small_threads(bytes);
        fused_allreduce_small_kernel<T, 0><<<1, threads, 0, stream>>>(
            static_cast<const T *>(send_buf),
            static_cast<const T *>(extra_add_buf), static_cast<T *>(recv_buf),
            num_elems, peer_write_buf_[rank][0], peer_write_buf_[rank][1],
            local_read_buf_[rank][0], local_read_buf_[rank][1],
            peer_flags_[rank][0], peer_flags_[rank][1], local_flags_[rank][0],
            local_flags_[rank][1], d_step_counter_[rank].data());
      }
    };

    switch (dtype) {
    case DType::BF16:
      launch_2b.template operator()<__nv_bfloat16>();
      break;
    case DType::FP16:
      launch_2b.template operator()<__half>();
      break;
    case DType::FP32: {
      const int threads = choose_small_threads(bytes);
      fused_allreduce_small_kernel<float, 0><<<1, threads, 0, stream>>>(
          static_cast<const float *>(send_buf),
          static_cast<const float *>(extra_add_buf),
          static_cast<float *>(recv_buf), num_elems, peer_write_buf_[rank][0],
          peer_write_buf_[rank][1], local_read_buf_[rank][0],
          local_read_buf_[rank][1], peer_flags_[rank][0], peer_flags_[rank][1],
          local_flags_[rank][0], local_flags_[rank][1],
          d_step_counter_[rank].data());
      break;
    }
    default:
      return Status::error(-1, "Unsupported dtype for all_reduce_add");
    }
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }

  Status dispatch_fullduplex(const void *send_buf, const void *extra_add_buf,
                             void *recv_buf, size_t num_elems, DType dtype,
                             int rank, cudaStream_t stream) {
    CudaDeviceGuard guard(dev_ids_[rank]);
    // 1 TX block + 4 contiguous RX blocks (512 threads) saturates full-duplex
    // PCIe 4.0 x8 + DDR4 without root-complex completion thrashing.
    constexpr int kBlocks = 5;
    constexpr int kThreads = 512;
    switch (dtype) {
    case DType::BF16:
      fused_allreduce_fullduplex_kernel<__nv_bfloat16>
          <<<kBlocks, kThreads, 0, stream>>>(
              static_cast<const __nv_bfloat16 *>(send_buf),
              static_cast<const __nv_bfloat16 *>(extra_add_buf),
              static_cast<__nv_bfloat16 *>(recv_buf), num_elems,
              peer_write_buf_[rank][0], peer_write_buf_[rank][1],
              local_read_buf_[rank][0], local_read_buf_[rank][1],
              peer_flags_[rank][0], peer_flags_[rank][1], local_flags_[rank][0],
              local_flags_[rank][1], d_step_counter_[rank].data(),
              d_wait_blocks_[rank].data());
      break;
    case DType::FP16:
      fused_allreduce_fullduplex_kernel<__half>
          <<<kBlocks, kThreads, 0, stream>>>(
              static_cast<const __half *>(send_buf),
              static_cast<const __half *>(extra_add_buf),
              static_cast<__half *>(recv_buf), num_elems,
              peer_write_buf_[rank][0], peer_write_buf_[rank][1],
              local_read_buf_[rank][0], local_read_buf_[rank][1],
              peer_flags_[rank][0], peer_flags_[rank][1], local_flags_[rank][0],
              local_flags_[rank][1], d_step_counter_[rank].data(),
              d_wait_blocks_[rank].data());
      break;
    case DType::FP32:
      fused_allreduce_fullduplex_kernel<float>
          <<<kBlocks, kThreads, 0, stream>>>(
              static_cast<const float *>(send_buf),
              static_cast<const float *>(extra_add_buf),
              static_cast<float *>(recv_buf), num_elems,
              peer_write_buf_[rank][0], peer_write_buf_[rank][1],
              local_read_buf_[rank][0], local_read_buf_[rank][1],
              peer_flags_[rank][0], peer_flags_[rank][1], local_flags_[rank][0],
              local_flags_[rank][1], d_step_counter_[rank].data(),
              d_wait_blocks_[rank].data());
      break;
    default:
      return Status::error(-1, "Unsupported dtype for all_reduce_add");
    }
    EDGENG_CUDA_CHECK(cudaGetLastError());
    return Status::ok();
  }

  std::array<int, kNumRanks> dev_ids_ = {-1, -1};
  size_t buffer_bytes_ = 0;
  CommBackendKind kind_ = CommBackendKind::Unknown;
  bool p2p_enabled_ = false;

  std::array<uint32_t, kNumRanks> ce_seq_ = {0u, 0u};
  std::array<bool, kNumRanks> ce_pending_ = {false, false};

  // RAII buffers declared before streams/events so streams/events destroy
  // first in reverse declaration order.
  std::array<DeviceBuffer<uint32_t>, kNumRanks> d_step_counter_;
  std::array<DeviceBuffer<uint32_t>, kNumRanks> d_push_blocks_;
  std::array<DeviceBuffer<uint32_t>, kNumRanks> d_wait_blocks_;

  std::array<DeviceBuffer<uint8_t>, kNumRanks> p2p_recv_buf_;
  std::array<DeviceBuffer<SignalSlot>, kNumRanks> p2p_recv_flags_;

  UvaBuffer<uint8_t> h_shm_data_;
  UvaBuffer<SignalSlot> h_shm_flags_;
  UvaBuffer<uint8_t> h_ce_data_;
  UvaBuffer<SignalSlot> h_ce_flags_;

  std::array<CudaStream, kNumRanks> tx_stream_;
  std::array<CudaEvent, kNumRanks> ev_push_start_;
  std::array<CudaEvent, kNumRanks> ev_push_done_;

  std::array<std::array<uint8_t *, kNumSlots>, kNumRanks> peer_write_buf_{};
  std::array<std::array<uint8_t *, kNumSlots>, kNumRanks> local_read_buf_{};
  std::array<std::array<SignalSlot *, kNumSlots>, kNumRanks> peer_flags_{};
  std::array<std::array<SignalSlot *, kNumSlots>, kNumRanks> local_flags_{};

  std::array<std::array<uint8_t *, kNumSlots>, kNumRanks> h_ce_tx_{};
  std::array<std::array<uint8_t *, kNumSlots>, kNumRanks> ce_rx_dev_{};
  std::array<std::array<SignalSlot *, kNumSlots>, kNumRanks> ce_tx_flags_{};
  std::array<std::array<SignalSlot *, kNumSlots>, kNumRanks> ce_rx_flags_{};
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
