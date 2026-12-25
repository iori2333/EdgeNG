#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "edgeng/io/safetensors.h"
#include "edgeng/kernels/moe.h"
#include "edgeng/memory/arena.h"
#include "edgeng/models/qwen4_moe/arch_ops.h"
#include "edgeng/models/qwen4_moe/config.h"
#include "edgeng/models/qwen4_moe/parallel_plan.h"
#include "edgeng/spi/types.h"

namespace edgeng::models::qwen4_moe {

template <typename KernelsT> struct Qwen4GatedResidualWeights {
  using LinearWeight = typename KernelsT::LinearWeight;

  __nv_bfloat16 *hc_norm_w = nullptr;      // [8192]
  __nv_bfloat16 *block_inject_w = nullptr; // [4, 8192] (null for final mixer)
  LinearWeight down{};                     // [256, 8192]
  LinearWeight up{};                       // [8192, 256]
};

template <typename KernelsT> struct Qwen4PleWeights {
  using LinearWeight = typename KernelsT::LinearWeight;

  bool present = false;
  LinearWeight key_proj{};               // [8192, 2048]
  LinearWeight value_proj{};             // [2048, 2048]
  __nv_bfloat16 *norm_key_w = nullptr;   // [8192]
  __nv_bfloat16 *norm_query_w = nullptr; // [8192]
  __nv_bfloat16 *norm_conv_w = nullptr;  // [8192]
  __nv_bfloat16 *conv1d_w = nullptr;     // [8192, 4]
};

template <typename KernelsT> struct Qwen4GdnLayerWeights {
  using LinearWeight = typename KernelsT::LinearWeight;

  // Fused TP2 input projection: [Q(1024), K(1024), V(2048), Z(2048), A(16),
  // B(16)]
  LinearWeight qkvzab_proj{};
  LinearWeight out_proj{};           // [2048, D_v_local]
  __nv_bfloat16 *conv1d_w = nullptr; // [D_qkv_local, 4]
  float *A_log = nullptr;            // [H_v_local] FP32
  __nv_bfloat16 *dt_bias = nullptr;  // [H_v_local]
  __nv_bfloat16 *norm_w = nullptr;   // [128]
};

template <typename KernelsT> struct Qwen4FullAttnLayerWeights {
  using LinearWeight = typename KernelsT::LinearWeight;

  // Fused TP2 input projection: [Q(H_q_l*256), Gate(H_q_l*256), K(H_kv_l*256),
  // V(H_kv_l*256)]
  LinearWeight qgkv_proj{};
  LinearWeight o_proj{};               // [2048, H_q_l*256]
  __nv_bfloat16 *q_norm_w = nullptr;   // [256]
  __nv_bfloat16 *k_norm_w = nullptr;   // [256]
  LinearWeight index_qk_proj{};        // [640, 2048] (replicated)
  __nv_bfloat16 *idx_q_ln_w = nullptr; // [128]
  __nv_bfloat16 *idx_k_ln_w = nullptr; // [128]
};

template <typename KernelsT> struct Qwen4SharedAndRouterWeights {
  using LinearWeight = typename KernelsT::LinearWeight;

  __nv_bfloat16 *router_w = nullptr; // [256, 2048] BF16 (replicated)
  LinearWeight shared_gate_up{};     // [1024, 2048]
  LinearWeight shared_down{};        // [2048, 512]
  __nv_bfloat16 *shared_gate_w = nullptr;
};

template <typename KernelsT> struct Qwen4DecoderLayerWeights {
  LayerType type = LayerType::LinearAttention;
  int32_t gdn_idx = -1;
  int32_t attn_idx = -1;

  Qwen4PleWeights<KernelsT> ple;
  Qwen4GatedResidualWeights<KernelsT> attn_hc;
  Qwen4GdnLayerWeights<KernelsT> gdn;
  Qwen4FullAttnLayerWeights<KernelsT> attn;
  Qwen4GatedResidualWeights<KernelsT> mlp_hc;
  Qwen4SharedAndRouterWeights<KernelsT> moe_common;
  kernels::Nvfp4MoeWeights nvfp4_experts;
};

template <typename KernelsT> struct Qwen4MtpWeights {
  using LinearWeight = typename KernelsT::LinearWeight;

  bool present = false;
  __nv_bfloat16 *pre_fc_norm_emb_w = nullptr; // [2048]
  __nv_bfloat16 *pre_fc_norm_hid_w = nullptr; // [8192]
  LinearWeight fc_embedding{};                // [2048, 2048]
  LinearWeight fc_hidden{};                   // [2048, 2048]

  Qwen4GatedResidualWeights<KernelsT> attn_hc;
  Qwen4FullAttnLayerWeights<KernelsT> attn;
  Qwen4GatedResidualWeights<KernelsT> mlp_hc;
  Qwen4SharedAndRouterWeights<KernelsT> moe_common;

  // MTP EP2 quantized routed experts (`[E_local * 1024, 2048]` and
  // `[E_local * 2048, 512]`).
  LinearWeight experts_gate_up{};
  LinearWeight experts_down{};

  Qwen4GatedResidualWeights<KernelsT> final_mixer;
};

// Complete per-GPU weight set sliced strictly from `Qwen4RankShardDesc`.
template <typename KernelsT, typename Qwen4T> struct Qwen4RankWeights {
  using LinearWeight = typename KernelsT::LinearWeight;
  using DraftLmHeadWeights = typename Qwen4T::DraftLmHeadWeights;

  int32_t rank = 0;
  int32_t world_size = 2;
  int32_t device_id = 0;
  int32_t vocab_start = 0;
  int32_t vocab_local = 0;
  int32_t expert_start = 0;
  int32_t expert_local = 0;

  std::vector<Qwen4DecoderLayerWeights<KernelsT>> layers; // 40 layers
  Qwen4GatedResidualWeights<KernelsT> final_mixer;
  LinearWeight lm_head{};             // [vocab_local, 2048]
  DraftLmHeadWeights lm_head_draft{}; // [vocab_local, 2048] low-bit draft head
  Qwen4MtpWeights<KernelsT> mtp;
};

// Loads, shards strictly from `desc` slice ranges, quantizes non-expert BF16
// linears on-the-fly via `kops`/`qops`, and repacks NVFP4 routed experts into
// the active SM backend's Tensor-Core layout inside `weight_arena`.
template <typename KernelsT, typename Qwen4T>
Status load_qwen4_rank_weights(
    const KernelsT &kops, const Qwen4T &qops, const SafetensorsArchive &archive,
    const Qwen4Config &cfg, const Qwen4RankShardDesc &desc,
    StaticArena &weight_arena, Qwen4RankWeights<KernelsT, Qwen4T> &out,
    cudaStream_t stream, bool load_builtin_mtp = true);

// Backward-compatible uniform-sharding wrapper.
template <typename KernelsT, typename Qwen4T>
Status load_qwen4_rank_weights(
    const KernelsT &kops, const Qwen4T &qops, const SafetensorsArchive &archive,
    const Qwen4Config &cfg, int32_t rank, int32_t world_size, int32_t device_id,
    StaticArena &weight_arena, Qwen4RankWeights<KernelsT, Qwen4T> &out,
    cudaStream_t stream, bool load_builtin_mtp = true);

} // namespace edgeng::models::qwen4_moe
