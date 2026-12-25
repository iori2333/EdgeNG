#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "edgeng/kernels/types.h"
#include "edgeng/spi/types.h"

namespace edgeng::kernels {

constexpr int32_t kRouterTopK = 8;
constexpr int32_t kMaxLocalExperts = 256;

enum class Nvfp4ComputeMode {
  // Architecture-native or low-bit Tensor Core path:
  //   sm_86: bit-exact FP4->INT8 unpack + INT8 Tensor Core
  //   sm_89: FP4->FP8 unpack + FP8 Tensor Core
  //   sm_120: native hardware NVFP4 Tensor Core (zero LUT)
  NativeOrLowBitTC = 0,
  // Dequantize NVFP4 weights -> BF16 + BF16 Tensor Core fallback/validation.
  W4A16Bf16TC = 1,
};

// Compact on-device schedule metadata (~1 KB total, zero task-queue traffic).
struct alignas(16) MoeScheduleMeta {
  int32_t m_tile_prefix[kMaxLocalExperts + 1];
  int32_t total_m_tiles;
  int32_t gu_split_k;
  int32_t dn_split_k;
  int32_t total_gu_tasks;
  int32_t total_dn_tasks;
  int32_t max_m_len;
  uint32_t gu_work_counter;
  uint32_t dn_work_counter;
};

// Architecture-typed persistent MoE workspace (zero dynamic alloc, Graph-safe).
template <KernelTraits TraitsT> struct MoeWorkspace {
  int32_t *expert_offsets = nullptr;   // [num_local_experts + 1]
  int32_t *permuted_tok_ids = nullptr; // [max_assignments]
  float *permuted_weights = nullptr;   // [max_assignments]
  MoeScheduleMeta *schedule = nullptr; // 1 struct in GPU memory

  typename TraitsT::QuantAct x_quant{};
  float *gate_up_f32_acc = nullptr; // [max_assignments, 2 * inter]
  __nv_bfloat16 *inter_bf16 = nullptr;
  typename TraitsT::QuantAct inter_quant{};
  float *out_f32_acc = nullptr; // [max_tokens, H]
};

// Repacked NVFP4 local-expert weights (layout defined by the active SM
// backend).
struct Nvfp4MoeWeights {
  int32_t num_local_experts = 0;
  int32_t hidden_size = 0;
  int32_t intermediate_size = 0;
  void *w_gate_up = nullptr;
  void *s_gate_up = nullptr;
  float *gscale_gate_up = nullptr; // [E_local, 2] (gate, up)
  void *w_down = nullptr;
  void *s_down = nullptr;
  float *gscale_down = nullptr; // [E_local]
};

// Scratch workspace for fused FP32 MoE Top-8 router + EP permute.
struct RouterPermuteWorkspace {
  float *router_logits = nullptr;
  int32_t *top8_ids = nullptr;
  float *top8_weights = nullptr;
  int32_t *expert_counts = nullptr;
  int32_t *expert_cursors = nullptr;
};

// Optional capability base for NVFP4 MoE FFN and Tensor-Core MoE router.
template <KernelTraits TraitsT> class Nvfp4MoeOpsBase {
public:
  using MoeWs = MoeWorkspace<TraitsT>;

  virtual ~Nvfp4MoeOpsBase() = default;

  virtual Status
  repack_nvfp4_gate_up(const uint8_t *raw_gate_u8,
                       const uint8_t *raw_gate_scales, const uint8_t *raw_up_u8,
                       const uint8_t *raw_up_scales, void *out_w_repacked,
                       void *out_s_repacked, int32_t num_local_experts,
                       int32_t intermediate_size, int32_t hidden_size,
                       Nvfp4ComputeMode mode, cudaStream_t stream) const = 0;

  virtual Status
  repack_nvfp4_down(const uint8_t *raw_down_u8, const uint8_t *raw_down_scales,
                    void *out_w_repacked, void *out_s_repacked,
                    int32_t num_local_experts, int32_t hidden_size,
                    int32_t intermediate_size, Nvfp4ComputeMode mode,
                    cudaStream_t stream) const = 0;

  virtual Status
  launch_nvfp4_moe_ffn(const __nv_bfloat16 *x_bf16, __nv_bfloat16 *out_bf16,
                       int32_t num_tokens, int32_t total_local_assignments,
                       const Nvfp4MoeWeights &weights, MoeWs &ws,
                       Nvfp4ComputeMode mode, cudaStream_t stream) const = 0;

  virtual Status router_slice_permute(
      const __nv_bfloat16 *x_bf16, const __nv_bfloat16 *router_w,
      int32_t num_tokens, int32_t hidden_size, int32_t num_total_experts,
      int32_t expert_begin, int32_t expert_count, bool renormalize_topk,
      int32_t *expert_offsets_out, int32_t *permuted_tok_ids_out,
      float *permuted_weights_out, int32_t *d_total_local_assignments,
      RouterPermuteWorkspace &ws, cudaStream_t stream) const = 0;

  // Uniform-EP convenience helper shared across all SM backends.
  Status router_ep2_permute(
      const __nv_bfloat16 *x_bf16, const __nv_bfloat16 *router_w,
      int32_t num_tokens, int32_t hidden_size, int32_t num_total_experts,
      int32_t ep_rank, int32_t ep_size, bool renormalize_topk,
      int32_t *expert_offsets_out, int32_t *permuted_tok_ids_out,
      float *permuted_weights_out, int32_t *d_total_local_assignments,
      RouterPermuteWorkspace &ws, cudaStream_t stream) const {
    if (ep_size <= 0 || ep_rank < 0 || ep_rank >= ep_size ||
        num_total_experts <= 0 || (num_total_experts % ep_size) != 0) {
      return Status::error(-1, "Invalid MoE router dimensions");
    }
    const int32_t num_local = num_total_experts / ep_size;
    const int32_t local_begin = ep_rank * num_local;
    return router_slice_permute(x_bf16, router_w, num_tokens, hidden_size,
                                num_total_experts, local_begin, num_local,
                                renormalize_topk, expert_offsets_out,
                                permuted_tok_ids_out, permuted_weights_out,
                                d_total_local_assignments, ws, stream);
  }
};

} // namespace edgeng::kernels
