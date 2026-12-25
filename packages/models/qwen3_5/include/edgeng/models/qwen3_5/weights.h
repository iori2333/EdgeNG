#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "edgeng/io/safetensors.h"
#include "edgeng/kernels/backend.h"
#include "edgeng/kernels/nvfp4_linear.h"
#include "edgeng/memory/arena.h"
#include "edgeng/models/qwen3_5/config.h"
#include "edgeng/models/qwen3_5/parallel_plan.h"
#include "edgeng/spi/types.h"

namespace edgeng::models::qwen3_5 {

template <typename KernelsT> struct Qwen35GdnLayerWeights {
  using LinearWeight = typename KernelsT::LinearWeight;

  // Fused [Q_l, K_l, V_l, Z_l, a_l, b_l] projection (loaded from FP8+BF16).
  LinearWeight qkvzab_proj;
  __nv_bfloat16 *conv1d_w = nullptr; // [2*dk_l + dv_l, 4]
  float *A_log = nullptr;            // [hv_l]
  __nv_bfloat16 *dt_bias = nullptr;  // [hv_l]
  __nv_bfloat16 *norm_w = nullptr;   // [128] (1-centered!)
  LinearWeight out_proj;             // [H, dv_l]
};

template <typename KernelsT> struct Qwen35FullAttnLayerWeights {
  using LinearWeight = typename KernelsT::LinearWeight;

  // Fused [Q_l, Gate_l, K_l, V_l] (or [Q_l, K_l, V_l] if !attn_output_gate).
  LinearWeight qgkv_proj;
  // Zero-copy row slice [K_l, V_l] inside qgkv_proj for KV-only catch-up.
  LinearWeight kv_proj;
  LinearWeight o_proj;               // [H, hq_l * D]
  __nv_bfloat16 *q_norm_w = nullptr; // [D] (0-centered 1+w)
  __nv_bfloat16 *k_norm_w = nullptr; // [D] (0-centered 1+w)
};

// Supports either native NVFP4 MLP weights (Qwen3.8-27B-NVFP4) OR standard
// quantized dense linear weights (BF16/FP8 checkpoints).
template <typename KernelsT> struct Qwen35MlpWeights {
  using LinearWeight = typename KernelsT::LinearWeight;

  bool is_nvfp4 = false;
  kernels::Nvfp4GateUpWeight nvfp4_gate_up;
  kernels::Nvfp4LinearWeight nvfp4_down;
  LinearWeight linear_gate_up; // fallback for BF16/FP8 MLP (e.g. MTP layer)
  LinearWeight linear_down;
};

template <typename KernelsT> struct Qwen35LayerWeights {
  LayerType type = LayerType::LinearAttention;
  int32_t gdn_idx = -1;
  int32_t attn_idx = -1;

  __nv_bfloat16 *input_ln_w = nullptr;     // [H] (0-centered 1+w)
  __nv_bfloat16 *post_attn_ln_w = nullptr; // [H] (0-centered 1+w)

  Qwen35GdnLayerWeights<KernelsT> gdn;
  Qwen35FullAttnLayerWeights<KernelsT> attn;
  Qwen35MlpWeights<KernelsT> mlp;
};

template <typename KernelsT> struct Qwen35MtpWeights {
  using LinearWeight = typename KernelsT::LinearWeight;

  bool present = false;
  bool fc_is_tp2_sharded = false;
  __nv_bfloat16 *pre_fc_norm_emb_w = nullptr; // [H] (0-centered 1+w)
  __nv_bfloat16 *pre_fc_norm_hid_w = nullptr; // [H] (0-centered 1+w)
  LinearWeight fc;                            // [H, H] (TP2) or [H, 2*H] (TP1)
  __nv_bfloat16 *input_ln_w = nullptr;        // [H] (0-centered 1+w)
  __nv_bfloat16 *post_attn_ln_w = nullptr;    // [H] (0-centered 1+w)
  Qwen35FullAttnLayerWeights<KernelsT> attn;
  Qwen35MlpWeights<KernelsT> mlp;
  __nv_bfloat16 *norm_w = nullptr; // [H] (0-centered 1+w)
};

template <typename KernelsT> struct Qwen35RankWeights {
  using LinearWeight = typename KernelsT::LinearWeight;

  int32_t rank = 0;
  int32_t world_size = 1;
  int32_t device_id = 0;
  int32_t vocab_start = 0;
  int32_t vocab_local = 0;

  std::vector<Qwen35LayerWeights<KernelsT>> layers;
  __nv_bfloat16 *final_norm_w = nullptr; // [H] (0-centered 1+w)

  bool lm_head_is_nvfp4 = false;
  kernels::Nvfp4LinearWeight lm_head_nvfp4;
  LinearWeight lm_head_linear;

  Qwen35MtpWeights<KernelsT> mtp;
};

template <typename KernelsT>
Status load_qwen3_5_rank_weights(const KernelsT &kops,
                                 const SafetensorsArchive &archive,
                                 const Qwen35Config &cfg,
                                 const Qwen35RankShardDesc &desc,
                                 StaticArena &weight_arena,
                                 Qwen35RankWeights<KernelsT> &out,
                                 cudaStream_t stream, bool load_mtp = true);

} // namespace edgeng::models::qwen3_5
