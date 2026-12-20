#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "edgeng/io/safetensors.h"
#include "edgeng/kernels/sm86/int8_linear.h"
#include "edgeng/kernels/sm86/nvfp4_moe.h"
#include "edgeng/memory/arena.h"
#include "edgeng/models/qwen4_moe/config.h"
#include "edgeng/models/qwen4_moe/parallel_plan.h"
#include "edgeng/models/qwen4_moe/qwen4_ops.h"
#include "edgeng/spi/types.h"

namespace edgeng::models::qwen4_moe {

struct Qwen4GatedResidualWeights {
  __nv_bfloat16 *hc_norm_w = nullptr;        // [8192]
  __nv_bfloat16 *block_inject_w = nullptr;   // [4, 8192] (null for final mixer)
  kernels::sm86::Sm86Int8LinearWeights down; // [256, 8192]
  kernels::sm86::Sm86Int8LinearWeights up;   // [8192, 256]
};

struct Qwen4PleWeights {
  bool present = false;
  kernels::sm86::Sm86Int8LinearWeights key_proj;   // [8192, 2048]
  kernels::sm86::Sm86Int8LinearWeights value_proj; // [2048, 2048]
  __nv_bfloat16 *norm_key_w = nullptr;             // [8192]
  __nv_bfloat16 *norm_query_w = nullptr;           // [8192]
  __nv_bfloat16 *norm_conv_w = nullptr;            // [8192]
  __nv_bfloat16 *conv1d_w = nullptr;               // [8192, 4]
};

struct Qwen4GdnLayerWeights {
  // Fused TP2 input projection: [Q(1024), K(1024), V(2048), Z(2048), A(16),
  // B(16)] Shape on TP2: [6176, 2048] (or [12352, 2048] for world_size=1).
  kernels::sm86::Sm86Int8LinearWeights qkvzab_proj;
  kernels::sm86::Sm86Int8LinearWeights out_proj; // [2048, D_v_local]
  __nv_bfloat16 *conv1d_w = nullptr;             // [D_qkv_local, 4]
  float *A_log = nullptr;                        // [H_v_local] FP32
  __nv_bfloat16 *dt_bias = nullptr;              // [H_v_local]
  __nv_bfloat16 *norm_w = nullptr;               // [128]
};

struct Qwen4FullAttnLayerWeights {
  // Fused TP2 input projection: [Q(H_q_l*256), Gate(H_q_l*256), K(H_kv_l*256),
  // V(H_kv_l*256)] Shape on TP2: [4608, 2048] (or [9216, 2048] for
  // world_size=1).
  kernels::sm86::Sm86Int8LinearWeights qgkv_proj;
  kernels::sm86::Sm86Int8LinearWeights o_proj; // [2048, H_q_l*256]
  __nv_bfloat16 *q_norm_w = nullptr;           // [256]
  __nv_bfloat16 *k_norm_w = nullptr;           // [256]
  kernels::sm86::Sm86Int8LinearWeights
      index_qk_proj;                   // [640, 2048] (replicated)
  __nv_bfloat16 *idx_q_ln_w = nullptr; // [128]
  __nv_bfloat16 *idx_k_ln_w = nullptr; // [128]
};

struct Qwen4SharedAndRouterWeights {
  __nv_bfloat16 *router_w = nullptr; // [256, 2048] BF16 (replicated)
  kernels::sm86::Sm86Int8LinearWeights shared_gate_up; // [1024, 2048]
  kernels::sm86::Sm86Int8LinearWeights shared_down;    // [2048, 512]
  __nv_bfloat16 *shared_gate_w = nullptr;              // [2048] BF16
};

struct Qwen4DecoderLayerWeights {
  LayerType type = LayerType::LinearAttention;
  int32_t gdn_idx = -1;  // 0..29 if LinearAttention
  int32_t attn_idx = -1; // 0..9  if FullAttention

  Qwen4PleWeights ple;
  Qwen4GatedResidualWeights attn_hc;
  Qwen4GdnLayerWeights gdn;
  Qwen4FullAttnLayerWeights attn;
  Qwen4GatedResidualWeights mlp_hc;
  Qwen4SharedAndRouterWeights moe_common;
  kernels::sm86::Sm86Nvfp4MoeWeights nvfp4_experts;
};

struct Qwen4MtpWeights {
  bool present = false;
  __nv_bfloat16 *pre_fc_norm_emb_w = nullptr;        // [2048]
  __nv_bfloat16 *pre_fc_norm_hid_w = nullptr;        // [8192]
  kernels::sm86::Sm86Int8LinearWeights fc_embedding; // [2048, 2048]
  kernels::sm86::Sm86Int8LinearWeights fc_hidden;    // [2048, 2048]

  Qwen4GatedResidualWeights attn_hc;
  Qwen4FullAttnLayerWeights attn;
  Qwen4GatedResidualWeights mlp_hc;
  Qwen4SharedAndRouterWeights moe_common;

  // MTP EP2 W8A8 INT8 experts (quantized from BF16 at load time: 0.40 GB/GPU).
  int8_t *experts_gate_up_i8 = nullptr;    // [E_local, 1024, 2048]
  float *experts_gate_up_scales = nullptr; // [E_local, 1024]
  int8_t *experts_down_i8 = nullptr;       // [E_local, 2048, 512]
  float *experts_down_scales = nullptr;    // [E_local, 2048]

  Qwen4GatedResidualWeights final_mixer;
};

// Complete per-GPU weight set sliced strictly from `Qwen4RankShardDesc`.
struct Qwen4RankWeights {
  int32_t rank = 0;
  int32_t world_size = 2;
  int32_t device_id = 0;
  int32_t vocab_start = 0;
  int32_t vocab_local = 0;
  int32_t expert_start = 0;
  int32_t expert_local = 0;

  std::vector<Qwen4DecoderLayerWeights> layers; // 40 layers
  Qwen4GatedResidualWeights final_mixer;
  kernels::sm86::Sm86Int8LinearWeights lm_head; // [vocab_local, 2048]
  Qwen4Int4G64Weights lm_head_draft_i4;         // [vocab_local, 2048] INT4-G64
  Qwen4MtpWeights mtp;
};

// Loads, shards strictly from `desc` slice ranges, quantizes non-expert BF16
// linears on-the-fly to W8A8 INT8, and repacks NVFP4 routed experts into sm_86
// INT8-TC layout inside `weight_arena`.
Status load_qwen4_rank_weights(const SafetensorsArchive &archive,
                               const Qwen4Config &cfg,
                               const Qwen4RankShardDesc &desc,
                               StaticArena &weight_arena, Qwen4RankWeights &out,
                               cudaStream_t stream,
                               bool load_builtin_mtp = true);

// Backward-compatible uniform-sharding wrapper.
Status load_qwen4_rank_weights(const SafetensorsArchive &archive,
                               const Qwen4Config &cfg, int32_t rank,
                               int32_t world_size, int32_t device_id,
                               StaticArena &weight_arena, Qwen4RankWeights &out,
                               cudaStream_t stream,
                               bool load_builtin_mtp = true);

} // namespace edgeng::models::qwen4_moe
