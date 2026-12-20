#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "edgeng/models/qwen4_moe/config.h"
#include "edgeng/models/qwen4_moe/dflash2.h"
#include "edgeng/models/qwen4_moe/vision_encoder.h"
#include "edgeng/spi/parallel.h"
#include "edgeng/spi/types.h"

namespace edgeng::models::qwen4_moe {

// Resolved ViT stage layout (supports Single GPU or arbitrary N-stage PP).
struct Qwen4VisionPlan {
  using Stage = Qwen4VisionStageSpec;

  bool enabled = false;
  ParallelMode mode = ParallelMode::Single;
  std::vector<Stage> stages;

  int32_t num_stages() const { return static_cast<int32_t>(stages.size()); }

  // Returns total ViT weight bytes allocated on `mesh_rank` (0 if not used).
  size_t estimate_rank_weight_bytes(const Qwen4VisionConfig &vcfg,
                                    int32_t mesh_rank) const;
  size_t estimate_stage_weight_bytes(const Qwen4VisionConfig &vcfg,
                                     int32_t stage_idx) const;
};

// Flat, read-only per-rank sharding descriptor compiled ONCE during init().
// Single source of truth consumed by Weight Loader, DFlash2 Loader, Vision
// Encoder, Two-Phase Memory Planner, and Runner / CUDA Graph Capture.
struct Qwen4RankShardDesc {
  // Global rank identity in DeviceMesh.
  int32_t rank = 0;
  int32_t world_size = 1;
  int device_id = 0;

  // Host RAM table placement.
  ParallelMode embed_mode = ParallelMode::HostUva;
  ParallelMode ple_mode = ParallelMode::HostMmap;

  // 30L GDN Linear Attention sharding.
  ParallelMode gdn_mode = ParallelMode::TP;
  int32_t gdn_tp_rank = 0;
  int32_t gdn_tp_size = 1;
  int32_t gdn_k_head_begin = 0;
  int32_t gdn_k_head_count = 16;
  int32_t gdn_v_head_begin = 0;
  int32_t gdn_v_head_count = 32;
  TransitionOp gdn_out_op = TransitionOp::NoOp;
  std::vector<int32_t> gdn_group_ranks;

  // 10L Sparse Full Attention (+ 1L builtin MTP Full Attention) sharding.
  ParallelMode attn_mode = ParallelMode::TP;
  int32_t attn_tp_rank = 0;
  int32_t attn_tp_size = 1;
  int32_t attn_q_head_begin = 0;
  int32_t attn_q_head_count = 16;
  int32_t attn_kv_head_begin = 0;
  int32_t attn_kv_head_count = 2;
  TransitionOp attn_out_op = TransitionOp::NoOp;
  std::vector<int32_t> attn_group_ranks;

  // 40L NVFP4 Routed MoE (+ 1L builtin MTP W8A8 MoE) sharding.
  ParallelMode moe_mode = ParallelMode::EP;
  int32_t moe_ep_rank = 0;
  int32_t moe_ep_size = 1;
  int32_t expert_begin = 0;
  int32_t expert_count = 256;
  TransitionOp moe_out_op = TransitionOp::NoOp;
  std::vector<int32_t> moe_group_ranks;

  // Shared Expert MLP placement.
  ParallelMode shared_mode = ParallelMode::Replicated;
  bool compute_shared_on_rank = true;

  // Target LMHead (+ Draft INT4-G64 LMHead) vocab sharding.
  ParallelMode lm_mode = ParallelMode::TP;
  int32_t lm_tp_rank = 0;
  int32_t lm_tp_size = 1;
  int32_t vocab_begin = 0;
  int32_t vocab_count = 248320;
  TransitionOp lm_out_op = TransitionOp::NoOp;
  std::vector<int32_t> lm_group_ranks;

  // Optional 5L DFlash2 Draft backbone sharding.
  ParallelMode dflash_mode = ParallelMode::TP;
  int32_t dflash_tp_rank = 0;
  int32_t dflash_tp_size = 1;
  int32_t dflash_q_head_begin = 0;
  int32_t dflash_q_head_count = 16;
  int32_t dflash_kv_head_begin = 0;
  int32_t dflash_kv_head_count = 2;
  int32_t dflash_inter_begin = 0;
  int32_t dflash_inter_count = 6144;
  TransitionOp dflash_out_op = TransitionOp::NoOp;
  std::vector<int32_t> dflash_group_ranks;

  // Derived convenience helpers.
  int32_t gdn_dk_local(const Qwen4Config &cfg) const {
    return gdn_k_head_count * cfg.linear_key_head_dim;
  }
  int32_t gdn_dv_local(const Qwen4Config &cfg) const {
    return gdn_v_head_count * cfg.linear_value_head_dim;
  }
  int32_t gdn_dqkv_local(const Qwen4Config &cfg) const {
    return 2 * gdn_dk_local(cfg) + gdn_dv_local(cfg);
  }
};

// Complete resolved parallel plan across all ranks in the DeviceMesh.
struct Qwen4ResolvedParallelPlan {
  std::vector<Qwen4RankShardDesc> ranks;
  Qwen4VisionPlan vision;
  std::string summary;

  int32_t world_size() const { return static_cast<int32_t>(ranks.size()); }
};

// Resolves a user/recipe `ParallelPlan` (or synthesizes the optimal default
// plan when empty) against `DeviceMesh` and model configs, performing strict
// fail-fast validation before any GPU allocation or weight loading begins.
class Qwen4ParallelPlanner {
public:
  static Status resolve(const DeviceMesh &mesh, const Qwen4Config &cfg,
                        const Qwen4VisionConfig *vision_cfg,
                        const DFlash2Config *dflash_cfg, bool enable_vision,
                        bool enable_builtin_mtp, bool enable_dflash2,
                        const ParallelPlan &requested,
                        Qwen4ResolvedParallelPlan &out);

  // Computes exact per-rank weight arena requirement (with safety margin) from
  // `desc`, serving as the single source of truth for arena sizing and memory
  // planning across symmetric and asymmetric (heterogeneous VRAM) plans.
  static size_t estimate_rank_weight_arena_bytes(
      const Qwen4Config &cfg, const DFlash2Config *dflash_cfg,
      const Qwen4RankShardDesc &desc, bool load_builtin_mtp, bool use_dflash2,
      bool dflash2_bf16_backbone);
};

} // namespace edgeng::models::qwen4_moe
