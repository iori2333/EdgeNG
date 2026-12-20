#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "edgeng/spi/types.h"

namespace edgeng::kernels::sm86 {

enum class Nvfp4ComputeMode : uint8_t {
  Int8TensorCore = 0, // Bit-exact 2*FP4 -> int8 + mma.m16n8k16.s32.s8.s8.s32
  W4A16Bf16TC = 1,    // Unpack FP4 -> bf16 + mma.m16n8k16.f32.bf16.bf16.f32
};

constexpr int32_t kMaxLocalExperts = 256;

// Compact on-device schedule metadata (~1 KB total, zero task-queue traffic).
struct MoeScheduleMeta {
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

struct MoeWorkspace {
  // Permuted routing metadata (device memory, static addresses for Graph).
  int32_t *expert_offsets = nullptr;   // [num_local_experts + 1]
  int32_t *permuted_tok_ids = nullptr; // [max_assignments] -> orig token idx
  float *permuted_weights = nullptr;   // [max_assignments] -> router weight

  // Compact on-device schedule metadata (replaces bulky MoeTileTask arrays).
  MoeScheduleMeta *schedule = nullptr;

  // Dynamic INT8 activation buffers & intermediate SwiGLU buffers.
  int8_t *x_int8 = nullptr;            // [max_tokens, H]
  float *x_scales = nullptr;           // [max_tokens]
  float *gate_up_f32_acc = nullptr;    // [max_assignments, 2 * N_inter]
  __nv_bfloat16 *inter_bf16 = nullptr; // [max_assignments, N_inter]
  int8_t *inter_int8 = nullptr;        // [max_assignments, N_inter]
  float *inter_scales = nullptr;       // [max_assignments]
  float *out_f32_acc = nullptr;        // [max_tokens, H]
};

// Repacked weight views for local EP2 experts (E_local = 128 on Qwen4-35B-A3B).
// Scale layout is also repacked to match each thread's register consumption:
//   - Int8TensorCore: [tile, 4 warps, 4 tid_g, 16 bytes (uint4)] -> 0 SMEM,
//     0 __syncthreads() in the K loop!
//   - W4A16Bf16TC:    [tile, 4 k16_steps, 64 rows]
struct Sm86Nvfp4MoeWeights {
  int32_t num_local_experts = 0;
  int32_t hidden_size = 0;       // H = 2048
  int32_t intermediate_size = 0; // N_inter = 512

  uint32_t *w_gate_up = nullptr;
  uint8_t *s_gate_up = nullptr;
  float *gscale_gate_up = nullptr;

  uint32_t *w_down = nullptr;
  uint8_t *s_down = nullptr;
  float *gscale_down = nullptr;
};

Status repack_nvfp4_gate_up_sm86(
    const uint8_t *raw_gate_u8, const uint8_t *raw_gate_scales,
    const uint8_t *raw_up_u8, const uint8_t *raw_up_scales,
    uint32_t *out_w_repacked, uint8_t *out_s_repacked,
    int32_t num_local_experts, int32_t intermediate_size, int32_t hidden_size,
    Nvfp4ComputeMode mode, cudaStream_t stream);

Status repack_nvfp4_down_sm86(const uint8_t *raw_down_u8,
                              const uint8_t *raw_down_scales,
                              uint32_t *out_w_repacked, uint8_t *out_s_repacked,
                              int32_t num_local_experts, int32_t hidden_size,
                              int32_t intermediate_size, Nvfp4ComputeMode mode,
                              cudaStream_t stream);

Status quantize_bf16_to_int8_per_token(const __nv_bfloat16 *in_bf16,
                                       int8_t *out_int8, float *out_scales,
                                       int32_t num_tokens, int32_t dim,
                                       cudaStream_t stream);

// Parallel device-side schedule builder (~1.5 us, 100% Graph-safe).
Status build_moe_tile_tasks(const int32_t *expert_offsets,
                            int32_t num_local_experts, int32_t hidden_size,
                            int32_t intermediate_size, int32_t target_sm_waves,
                            MoeWorkspace &ws, cudaStream_t stream);

Status launch_nvfp4_moe_ffn(const __nv_bfloat16 *x_bf16,
                            __nv_bfloat16 *out_bf16, int32_t num_tokens,
                            int32_t total_local_assignments,
                            const Sm86Nvfp4MoeWeights &weights,
                            MoeWorkspace &ws, Nvfp4ComputeMode mode,
                            cudaStream_t stream);

} // namespace edgeng::kernels::sm86
