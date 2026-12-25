#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "edgeng/models/qwen3_5/config.h"
#include "edgeng/spi/parallel.h"
#include "edgeng/spi/types.h"

namespace edgeng::models::qwen3_5 {

struct Qwen35RankShardDesc {
  int32_t rank = 0;
  int32_t world_size = 1;
  int32_t device_id = 0;

  // GDN (Linear Attention) TP slice
  int32_t gdn_tp_rank = 0;
  int32_t gdn_tp_size = 1;
  int32_t gdn_k_head_begin = 0;
  int32_t gdn_k_head_count = 16;
  int32_t gdn_v_head_begin = 0;
  int32_t gdn_v_head_count = 48;
  TransitionOp gdn_out_op = TransitionOp::NoOp;

  // Full Attention (Dense GQA) TP slice
  int32_t attn_tp_rank = 0;
  int32_t attn_tp_size = 1;
  int32_t attn_q_head_begin = 0;
  int32_t attn_q_head_count = 24;
  int32_t attn_kv_head_begin = 0;
  int32_t attn_kv_head_count = 4;
  TransitionOp attn_out_op = TransitionOp::NoOp;

  // Dense SwiGLU MLP TP slice
  int32_t mlp_tp_rank = 0;
  int32_t mlp_tp_size = 1;
  int32_t mlp_inter_begin = 0;
  int32_t mlp_inter_count = 17408;
  TransitionOp mlp_out_op = TransitionOp::NoOp;

  // LMHead TP slice
  int32_t lm_tp_rank = 0;
  int32_t lm_tp_size = 1;
  int32_t vocab_begin = 0;
  int32_t vocab_count = 248320;

  // Embedding placement
  ParallelMode embed_mode = ParallelMode::HostUva;
};

struct Qwen35ResolvedParallelPlan {
  std::vector<int32_t> device_ids;
  std::vector<Qwen35RankShardDesc> ranks;
  std::string summary;
};

class Qwen35ParallelPlanner {
public:
  static Status resolve(const Qwen35Config &cfg, const DeviceMesh &mesh,
                        const ParallelPlan &requested, bool enable_mtp,
                        Qwen35ResolvedParallelPlan &out);

  static size_t estimate_rank_weight_bytes(const Qwen35Config &cfg,
                                           const Qwen35RankShardDesc &desc,
                                           bool load_mtp);
};

} // namespace edgeng::models::qwen3_5
