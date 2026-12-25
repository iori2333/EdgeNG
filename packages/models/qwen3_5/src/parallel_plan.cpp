#include "edgeng/models/qwen3_5/parallel_plan.h"

#include <sstream>

namespace edgeng::models::qwen3_5 {

Status Qwen35ParallelPlanner::resolve(const Qwen35Config &cfg,
                                      const DeviceMesh &mesh,
                                      const ParallelPlan &requested,
                                      bool enable_mtp,
                                      Qwen35ResolvedParallelPlan &out) {
  (void)requested;
  const int32_t W = mesh.num_gpus();
  if (W <= 0) {
    return Status::error(-1, "Qwen35ParallelPlanner requires >= 1 GPU");
  }
  if ((cfg.linear_num_key_heads % W) != 0 ||
      (cfg.linear_num_value_heads % W) != 0 ||
      (cfg.num_attention_heads % W) != 0 ||
      (cfg.num_key_value_heads % W) != 0 || (cfg.intermediate_size % W) != 0 ||
      ((cfg.intermediate_size / W) % 16) != 0 || (cfg.vocab_size % W) != 0) {
    return Status::error(-1,
                         "Qwen3.5 dimensions are not evenly divisible by TP=" +
                             std::to_string(W));
  }

  out = Qwen35ResolvedParallelPlan{};
  out.device_ids.reserve(static_cast<size_t>(W));
  out.ranks.resize(static_cast<size_t>(W));

  const TransitionOp tp_op =
      (W > 1) ? TransitionOp::AllReduce : TransitionOp::NoOp;

  for (int32_t r = 0; r < W; ++r) {
    out.device_ids.push_back(mesh.gpus[static_cast<size_t>(r)].device_id);
    auto &d = out.ranks[static_cast<size_t>(r)];
    d.rank = r;
    d.world_size = W;
    d.device_id = mesh.gpus[static_cast<size_t>(r)].device_id;

    d.gdn_tp_rank = r;
    d.gdn_tp_size = W;
    d.gdn_k_head_count = cfg.linear_num_key_heads / W;
    d.gdn_k_head_begin = r * d.gdn_k_head_count;
    d.gdn_v_head_count = cfg.linear_num_value_heads / W;
    d.gdn_v_head_begin = r * d.gdn_v_head_count;
    d.gdn_out_op = tp_op;

    d.attn_tp_rank = r;
    d.attn_tp_size = W;
    d.attn_q_head_count = cfg.num_attention_heads / W;
    d.attn_q_head_begin = r * d.attn_q_head_count;
    d.attn_kv_head_count = cfg.num_key_value_heads / W;
    d.attn_kv_head_begin = r * d.attn_kv_head_count;
    d.attn_out_op = tp_op;

    d.mlp_tp_rank = r;
    d.mlp_tp_size = W;
    d.mlp_inter_count = cfg.intermediate_size / W;
    d.mlp_inter_begin = r * d.mlp_inter_count;
    d.mlp_out_op = tp_op;

    d.lm_tp_rank = r;
    d.lm_tp_size = W;
    d.vocab_count = cfg.vocab_size / W;
    d.vocab_begin = r * d.vocab_count;

    d.embed_mode = ParallelMode::HostUva;
  }

  std::ostringstream oss;
  oss << "embed=host_uva gdn=tp" << W << " attn=tp" << W << " mlp=tp" << W
      << " lm_head=tp" << W << " mtp=" << (enable_mtp ? "builtin" : "off");
  out.summary = oss.str();
  return Status::ok();
}

size_t Qwen35ParallelPlanner::estimate_rank_weight_bytes(
    const Qwen35Config &cfg, const Qwen35RankShardDesc &desc, bool load_mtp) {
  const size_t H = static_cast<size_t>(cfg.hidden_size);
  const size_t inter_l = static_cast<size_t>(desc.mlp_inter_count);
  const size_t dk_l =
      static_cast<size_t>(desc.gdn_k_head_count) * cfg.linear_key_head_dim;
  const size_t dv_l =
      static_cast<size_t>(desc.gdn_v_head_count) * cfg.linear_value_head_dim;
  const size_t hv_l = static_cast<size_t>(desc.gdn_v_head_count);
  const size_t q_l = static_cast<size_t>(desc.attn_q_head_count) * cfg.head_dim;
  const size_t kv_l =
      static_cast<size_t>(desc.attn_kv_head_count) * cfg.head_dim;
  const size_t v_l = static_cast<size_t>(desc.vocab_count);

  auto nvfp4_bytes = [](size_t N, size_t K) -> size_t {
    return N * (K / 2) + N * (K / 16) + 1024;
  };
  auto w8_bytes = [](size_t N, size_t K) -> size_t {
    return N * K + N * 4 + 1024;
  };

  size_t total = 0;
  // 1. GDN layers (W8A8)
  const size_t gdn_in_n = 2 * dk_l + 2 * dv_l + 2 * hv_l;
  const size_t per_gdn = w8_bytes(gdn_in_n, H) + w8_bytes(H, dv_l) +
                         (2 * dk_l + dv_l) * 4 * 2 + hv_l * 6 +
                         cfg.linear_value_head_dim * 2 + 2 * H * 2;
  total += static_cast<size_t>(cfg.num_gdn_layers()) * per_gdn;

  // 2. FullAttn layers (W8A8)
  const size_t attn_in_n = (cfg.attn_output_gate ? 2 * q_l : q_l) + 2 * kv_l;
  const size_t per_attn =
      w8_bytes(attn_in_n, H) + w8_bytes(H, q_l) + cfg.head_dim * 4 + 2 * H * 2;
  total += static_cast<size_t>(cfg.num_full_attn_layers()) * per_attn;

  // 3. Dense NVFP4 MLPs across all layers
  const size_t per_mlp = nvfp4_bytes(2 * inter_l, H) + nvfp4_bytes(H, inter_l);
  total += static_cast<size_t>(cfg.num_hidden_layers) * per_mlp;

  // 4. Final norm + NVFP4 LMHead (with headroom for non-NVFP4 fallback)
  total += H * 2 + nvfp4_bytes(v_l, H);

  // 5. Built-in 1L MTP (W8A8)
  if (load_mtp && cfg.mtp_num_hidden_layers > 0) {
    total += w8_bytes(H, 2 * H) + per_attn + w8_bytes(2 * inter_l, H) +
             w8_bytes(H, inter_l) + 4 * H * 2;
  }

  // Add 8% alignment/arena headroom.
  return total + (total / 12) + (64ULL << 20);
}

} // namespace edgeng::models::qwen3_5
