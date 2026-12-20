#include "edgeng/models/qwen4_moe/parallel_plan.h"

#include <algorithm>
#include <numeric>
#include <sstream>
#include <unordered_set>

namespace edgeng::models::qwen4_moe {

namespace {

inline size_t align256(size_t bytes) { return (bytes + 255ULL) & ~255ULL; }

inline size_t align64m(size_t bytes) {
  constexpr size_t k64M = 64ULL * 1024 * 1024;
  return (bytes + k64M - 1ULL) & ~(k64M - 1ULL);
}

inline size_t i8_linear_bytes(int64_t n, int64_t k) {
  return align256(static_cast<size_t>(n) * static_cast<size_t>(k)) +
         align256(static_cast<size_t>(n) * sizeof(float));
}

inline size_t bf16_bytes(int64_t elems) {
  return align256(static_cast<size_t>(elems) * sizeof(uint16_t));
}

inline size_t f32_bytes(int64_t elems) {
  return align256(static_cast<size_t>(elems) * sizeof(float));
}

std::vector<int32_t> all_mesh_ranks(int32_t world_size) {
  std::vector<int32_t> r(static_cast<size_t>(world_size));
  std::iota(r.begin(), r.end(), 0);
  return r;
}

bool is_known_component(const std::string &name) {
  static const std::unordered_set<std::string> kKnown = {
      "embed",      "ple",        "vision",  "linear_attn", "full_attn",
      "moe_routed", "moe_shared", "lm_head", "mtp",         "dflash2",
  };
  return kKnown.count(name) > 0;
}

Status validate_rank_idx(int32_t r, int32_t world_size,
                         const std::string &ctx) {
  if (r < 0 || r >= world_size) {
    return Status::error(-1, ctx + ": mesh rank " + std::to_string(r) +
                                 " out of range [0, " +
                                 std::to_string(world_size) + ")");
  }
  return Status::ok();
}

} // namespace

size_t
Qwen4VisionPlan::estimate_stage_weight_bytes(const Qwen4VisionConfig &vcfg,
                                             int32_t stage_idx) const {
  if (!enabled || stage_idx < 0 || stage_idx >= num_stages())
    return 0;
  const size_t D = static_cast<size_t>(vcfg.hidden_size);
  const size_t I = static_cast<size_t>(vcfg.intermediate_size);
  const size_t Pin = static_cast<size_t>(vcfg.patch_input_dim());
  const size_t Mdim = static_cast<size_t>(vcfg.merged_hidden_size());
  const size_t out_H = static_cast<size_t>(vcfg.out_hidden_size);

  const size_t patch_bytes =
      bf16_bytes(D * Pin) + bf16_bytes(D) +
      bf16_bytes(static_cast<size_t>(vcfg.num_position_embeddings) * D);
  const size_t block_bytes = bf16_bytes(D) * 4 + bf16_bytes(3 * D * D) +
                             bf16_bytes(3 * D) + bf16_bytes(D * D) +
                             bf16_bytes(D) + bf16_bytes(I * D) + bf16_bytes(I) +
                             bf16_bytes(D * I) + bf16_bytes(D);
  const size_t merger_bytes = bf16_bytes(D) * 2 + bf16_bytes(Mdim * Mdim) +
                              bf16_bytes(Mdim) + bf16_bytes(out_H * Mdim) +
                              bf16_bytes(out_H);
  constexpr size_t kArenaMargin = 4ULL * 1024 * 1024;

  const auto &stg = stages[static_cast<size_t>(stage_idx)];
  size_t total =
      static_cast<size_t>(stg.layer_count) * block_bytes + kArenaMargin;
  if (stage_idx == 0)
    total += patch_bytes;
  if (stage_idx == num_stages() - 1)
    total += merger_bytes;
  return total;
}

size_t
Qwen4VisionPlan::estimate_rank_weight_bytes(const Qwen4VisionConfig &vcfg,
                                            int32_t mesh_rank) const {
  size_t sum = 0;
  for (int32_t i = 0; i < num_stages(); ++i) {
    if (stages[static_cast<size_t>(i)].mesh_rank == mesh_rank) {
      sum += estimate_stage_weight_bytes(vcfg, i);
    }
  }
  return sum;
}

Status Qwen4ParallelPlanner::resolve(
    const DeviceMesh &mesh, const Qwen4Config &cfg,
    const Qwen4VisionConfig *vision_cfg, const DFlash2Config *dflash_cfg,
    bool enable_vision, bool enable_builtin_mtp, bool enable_dflash2,
    const ParallelPlan &requested, Qwen4ResolvedParallelPlan &out) {
  out = Qwen4ResolvedParallelPlan{};
  const int32_t W = mesh.num_gpus();
  if (W <= 0) {
    return Status::error(-1, "Qwen4ParallelPlanner requires >= 1 GPU");
  }
  if (W > 2) {
    return Status::error(
        -1, "Qwen4-MoE currently supports 1 or 2 GPUs (requested " +
                std::to_string(W) +
                " GPUs). Multi-node/4-GPU AllToAll and LLM PP relays are "
                "planned as incremental extensions.");
  }

  // Fail-fast on unknown component names to catch config typos early.
  for (const auto &kv : requested.components) {
    if (!is_known_component(kv.first)) {
      return Status::error(
          -1, "Unknown component '" + kv.first +
                  "' in ParallelPlan (supported: embed, ple, vision, "
                  "linear_attn, full_attn, moe_routed, moe_shared, lm_head, "
                  "mtp, dflash2)");
    }
  }

  const std::vector<int32_t> full_group = all_mesh_ranks(W);
  out.ranks.resize(static_cast<size_t>(W));
  for (int32_t r = 0; r < W; ++r) {
    auto &d = out.ranks[static_cast<size_t>(r)];
    d.rank = r;
    d.world_size = W;
    d.device_id = mesh.device_id(r);
  }

  // 1. Host tables: embed & ple.
  ParallelMode embed_mode = ParallelMode::HostUva;
  if (const ComponentSpec *cs = requested.find("embed")) {
    if (cs->mode == ParallelMode::Auto) {
      embed_mode = ParallelMode::HostUva;
    } else if (cs->mode == ParallelMode::HostUva ||
               cs->mode == ParallelMode::HostMmap) {
      embed_mode = cs->mode;
    } else {
      return Status::error(-1, "Qwen4 'embed' supports only host_uva or "
                               "host_mmap (got '" +
                                   std::string(parallel_mode_name(cs->mode)) +
                                   "')");
    }
  }
  if (embed_mode == ParallelMode::HostUva) {
    for (int32_t r = 0; r < W; ++r) {
      if (!mesh.gpus[static_cast<size_t>(r)].can_map_host_memory) {
        embed_mode = ParallelMode::HostMmap;
        break;
      }
    }
  }
  if (enable_dflash2 && dflash_cfg != nullptr &&
      embed_mode != ParallelMode::HostUva) {
    return Status::error(
        -1, "DFlash2 draft requires embed=host_uva (disable DFlash2 to use "
            "embed=host_mmap)");
  }

  ParallelMode ple_mode = ParallelMode::HostMmap;
  if (const ComponentSpec *cs = requested.find("ple")) {
    if (cs->mode != ParallelMode::Auto && cs->mode != ParallelMode::HostMmap) {
      return Status::error(-1, "Qwen4 'ple' supports only host_mmap (got '" +
                                   std::string(parallel_mode_name(cs->mode)) +
                                   "')");
    }
  }
  for (int32_t r = 0; r < W; ++r) {
    out.ranks[static_cast<size_t>(r)].embed_mode = embed_mode;
    out.ranks[static_cast<size_t>(r)].ple_mode = ple_mode;
  }

  // 2. Vision encoder (Single or N-stage PP).
  out.vision = Qwen4VisionPlan{};
  if (enable_vision && vision_cfg != nullptr && vision_cfg->depth > 0) {
    out.vision.enabled = true;
    const int32_t depth = vision_cfg->depth;
    const ComponentSpec *vcs = requested.find("vision");
    ParallelMode vmode = (vcs != nullptr) ? vcs->mode : ParallelMode::Auto;
    if (vmode == ParallelMode::Auto) {
      vmode = (W >= 2 && depth >= 2) ? ParallelMode::PP : ParallelMode::Single;
    }

    if (vmode == ParallelMode::Single) {
      int32_t owner = 0;
      if (vcs != nullptr && !vcs->ranks.empty()) {
        owner = vcs->ranks[0];
      }
      auto st = validate_rank_idx(owner, W, "vision");
      if (!st.is_ok())
        return st;
      out.vision.mode = ParallelMode::Single;
      out.vision.stages.push_back({owner, mesh.device_id(owner), 0, depth});
    } else if (vmode == ParallelMode::PP) {
      std::vector<int32_t> stage_ranks;
      if (vcs != nullptr && !vcs->stages.empty()) {
        for (const auto &sr : vcs->stages) {
          if (sr.size() != 1) {
            return Status::error(
                -1, "vision PP currently requires exactly 1 rank per stage");
          }
          auto st = validate_rank_idx(sr[0], W, "vision.stages");
          if (!st.is_ok())
            return st;
          stage_ranks.push_back(sr[0]);
        }
      } else {
        const int32_t n_stg = (vcs != nullptr && vcs->size > 0) ? vcs->size : W;
        if (n_stg <= 0 || n_stg > W) {
          return Status::error(
              -1, "vision PP stage count " + std::to_string(n_stg) +
                      " exceeds available GPUs (" + std::to_string(W) + ")");
        }
        for (int32_t i = 0; i < n_stg; ++i)
          stage_ranks.push_back(i);
      }

      const int32_t n_stg = static_cast<int32_t>(stage_ranks.size());
      std::vector<int32_t> stage_layers;
      if (vcs != nullptr && !vcs->stage_layers.empty()) {
        if (static_cast<int32_t>(vcs->stage_layers.size()) != n_stg) {
          return Status::error(
              -1, "vision.stage_layers length must match number of PP stages");
        }
        stage_layers = vcs->stage_layers;
      } else {
        // Balanced ceiling-first split (e.g. 27 -> [14, 13]).
        stage_layers.resize(static_cast<size_t>(n_stg));
        const int32_t base = depth / n_stg;
        const int32_t rem = depth % n_stg;
        for (int32_t i = 0; i < n_stg; ++i) {
          stage_layers[static_cast<size_t>(i)] = base + (i < rem ? 1 : 0);
        }
      }

      int32_t layer_cur = 0;
      for (int32_t i = 0; i < n_stg; ++i) {
        const int32_t lc = stage_layers[static_cast<size_t>(i)];
        if (lc <= 0) {
          return Status::error(-1, "vision.stage_layers entries must be >= 1");
        }
        out.vision.stages.push_back(
            {stage_ranks[static_cast<size_t>(i)],
             mesh.device_id(stage_ranks[static_cast<size_t>(i)]), layer_cur,
             lc});
        layer_cur += lc;
      }
      if (layer_cur != depth) {
        return Status::error(-1, "vision.stage_layers sum (" +
                                     std::to_string(layer_cur) +
                                     ") does not equal vision depth (" +
                                     std::to_string(depth) + ")");
      }
      out.vision.mode = (n_stg > 1) ? ParallelMode::PP : ParallelMode::Single;
    } else {
      return Status::error(-1, "Qwen4 'vision' supports only single or pp "
                               "(got '" +
                                   std::string(parallel_mode_name(vmode)) +
                                   "')");
    }
  }

  // Helper to resolve a TP-or-Replicated component across the mesh.
  auto resolve_tp_component = [&](const std::string &comp_name,
                                  int32_t total_div_a, int32_t total_div_b,
                                  const char *dim_desc, ParallelMode &mode_out,
                                  int32_t &tp_size_out) -> Status {
    const ComponentSpec *cs = requested.find(comp_name);
    ParallelMode m = (cs != nullptr) ? cs->mode : ParallelMode::Auto;
    int32_t req_tp = (cs != nullptr) ? (cs->tp > 0 ? cs->tp : cs->size) : 0;

    if (m == ParallelMode::Auto) {
      m = (W > 1) ? ParallelMode::TP : ParallelMode::Single;
      req_tp = W;
    }

    if (m == ParallelMode::Single) {
      if (W > 1) {
        return Status::error(
            -1, comp_name +
                    "=single is only valid on 1 GPU (use 'replicated' or 'tp:" +
                    std::to_string(W) + "' on " + std::to_string(W) + " GPUs)");
      }
      mode_out = ParallelMode::Single;
      tp_size_out = 1;
      return Status::ok();
    }
    if (m == ParallelMode::Replicated) {
      mode_out = ParallelMode::Replicated;
      tp_size_out = 1;
      return Status::ok();
    }
    if (m == ParallelMode::TP) {
      const int32_t tp = (req_tp > 0) ? req_tp : W;
      if (tp == 1) {
        mode_out = (W > 1) ? ParallelMode::Replicated : ParallelMode::Single;
        tp_size_out = 1;
        return Status::ok();
      }
      if (tp != W) {
        return Status::error(
            -1, comp_name + " requested tp=" + std::to_string(tp) + " on " +
                    std::to_string(W) +
                    " GPU(s); currently TP size must equal 1 or device count");
      }
      if ((total_div_a % tp) != 0 || (total_div_b % tp) != 0) {
        return Status::error(-1,
                             comp_name + ": " + std::string(dim_desc) +
                                 " not divisible by tp=" + std::to_string(tp));
      }
      mode_out = ParallelMode::TP;
      tp_size_out = tp;
      return Status::ok();
    }
    return Status::error(
        -1, comp_name + ": unsupported mode '" +
                std::string(parallel_mode_name(m)) +
                "' on current backend (supported: auto, tp, replicated" +
                (W == 1 ? ", single" : "") + ")");
  };

  // 3. Linear Attention (GDN, 30L).
  ParallelMode gdn_mode = ParallelMode::TP;
  int32_t gdn_tp = 1;
  auto st = resolve_tp_component(
      "linear_attn", cfg.linear_num_key_heads, cfg.linear_num_value_heads,
      "linear_num_key_heads/linear_num_value_heads", gdn_mode, gdn_tp);
  if (!st.is_ok())
    return st;
  for (int32_t r = 0; r < W; ++r) {
    auto &d = out.ranks[static_cast<size_t>(r)];
    d.gdn_mode = gdn_mode;
    d.gdn_tp_size = gdn_tp;
    d.gdn_tp_rank = (gdn_tp > 1) ? r : 0;
    d.gdn_k_head_count = cfg.linear_num_key_heads / gdn_tp;
    d.gdn_k_head_begin = d.gdn_tp_rank * d.gdn_k_head_count;
    d.gdn_v_head_count = cfg.linear_num_value_heads / gdn_tp;
    d.gdn_v_head_begin = d.gdn_tp_rank * d.gdn_v_head_count;
    d.gdn_out_op = (gdn_tp > 1) ? TransitionOp::AllReduce : TransitionOp::NoOp;
    d.gdn_group_ranks = (gdn_tp > 1) ? full_group : std::vector<int32_t>{r};
  }

  // 4. Full Attention (10L + builtin MTP).
  ParallelMode attn_mode = ParallelMode::TP;
  int32_t attn_tp = 1;
  st = resolve_tp_component(
      "full_attn", cfg.num_attention_heads, cfg.num_key_value_heads,
      "num_attention_heads/num_key_value_heads", attn_mode, attn_tp);
  if (!st.is_ok())
    return st;
  for (int32_t r = 0; r < W; ++r) {
    auto &d = out.ranks[static_cast<size_t>(r)];
    d.attn_mode = attn_mode;
    d.attn_tp_size = attn_tp;
    d.attn_tp_rank = (attn_tp > 1) ? r : 0;
    d.attn_q_head_count = cfg.num_attention_heads / attn_tp;
    d.attn_q_head_begin = d.attn_tp_rank * d.attn_q_head_count;
    d.attn_kv_head_count = cfg.num_key_value_heads / attn_tp;
    d.attn_kv_head_begin = d.attn_tp_rank * d.attn_kv_head_count;
    d.attn_out_op =
        (attn_tp > 1) ? TransitionOp::AllReduce : TransitionOp::NoOp;
    d.attn_group_ranks = (attn_tp > 1) ? full_group : std::vector<int32_t>{r};
  }

  // 5. Shared Expert MLP.
  ParallelMode shared_mode = ParallelMode::Replicated;
  if (const ComponentSpec *scs = requested.find("moe_shared")) {
    if (scs->mode == ParallelMode::Auto ||
        scs->mode == ParallelMode::Replicated) {
      shared_mode = ParallelMode::Replicated;
    } else if (scs->mode == ParallelMode::Single && W == 1) {
      shared_mode = ParallelMode::Single;
    } else {
      return Status::error(
          -1, "Qwen4 'moe_shared' supports only replicated" +
                  std::string(W == 1 ? "/single" : "") + " (got '" +
                  std::string(parallel_mode_name(scs->mode)) + "')");
    }
  }
  for (int32_t r = 0; r < W; ++r) {
    out.ranks[static_cast<size_t>(r)].shared_mode = shared_mode;
    out.ranks[static_cast<size_t>(r)].compute_shared_on_rank = true;
  }

  // 6. Routed MoE Experts (uniform EP, asymmetric experts_per_rank, or
  //    Replicated / Single).
  const ComponentSpec *mcs = requested.find("moe_routed");
  ParallelMode moe_mode = (mcs != nullptr) ? mcs->mode : ParallelMode::Auto;
  if (moe_mode == ParallelMode::Auto) {
    moe_mode = (W > 1) ? ParallelMode::EP : ParallelMode::Single;
  }

  std::vector<int32_t> e_counts(static_cast<size_t>(W), 0);
  std::vector<int32_t> e_begins(static_cast<size_t>(W), 0);
  int32_t moe_ep_size = 1;

  if (moe_mode == ParallelMode::Single) {
    if (W > 1) {
      return Status::error(
          -1, "moe_routed=single is only valid on 1 GPU (use 'ep:" +
                  std::to_string(W) + "' or 'replicated' on " +
                  std::to_string(W) + " GPUs)");
    }
    e_begins[0] = 0;
    e_counts[0] = cfg.num_experts;
    moe_ep_size = 1;
  } else if (moe_mode == ParallelMode::Replicated) {
    for (int32_t r = 0; r < W; ++r) {
      e_begins[static_cast<size_t>(r)] = 0;
      e_counts[static_cast<size_t>(r)] = cfg.num_experts;
    }
    moe_ep_size = 1;
  } else if (moe_mode == ParallelMode::EP) {
    if (mcs != nullptr && !mcs->experts_per_rank.empty()) {
      if (static_cast<int32_t>(mcs->experts_per_rank.size()) != W) {
        return Status::error(
            -1, "moe_routed.experts_per_rank length (" +
                    std::to_string(mcs->experts_per_rank.size()) +
                    ") must match GPU count (" + std::to_string(W) + ")");
      }
      int32_t cur = 0;
      for (int32_t r = 0; r < W; ++r) {
        const int32_t ec = mcs->experts_per_rank[static_cast<size_t>(r)];
        if (ec <= 0) {
          return Status::error(
              -1, "moe_routed.experts_per_rank entries must be >= 1");
        }
        e_begins[static_cast<size_t>(r)] = cur;
        e_counts[static_cast<size_t>(r)] = ec;
        cur += ec;
      }
      if (cur != cfg.num_experts) {
        return Status::error(-1, "moe_routed.experts_per_rank sum (" +
                                     std::to_string(cur) +
                                     ") does not equal num_experts (" +
                                     std::to_string(cfg.num_experts) + ")");
      }
      moe_ep_size = W;
    } else {
      const int32_t req_ep = (mcs != nullptr && (mcs->ep > 0 || mcs->size > 0))
                                 ? (mcs->ep > 0 ? mcs->ep : mcs->size)
                                 : W;
      if (req_ep == 1) {
        moe_mode = (W > 1) ? ParallelMode::Replicated : ParallelMode::Single;
        for (int32_t r = 0; r < W; ++r) {
          e_begins[static_cast<size_t>(r)] = 0;
          e_counts[static_cast<size_t>(r)] = cfg.num_experts;
        }
        moe_ep_size = 1;
      } else {
        if (req_ep != W) {
          return Status::error(
              -1, "moe_routed requested ep=" + std::to_string(req_ep) + " on " +
                      std::to_string(W) + " GPU(s)");
        }
        if ((cfg.num_experts % req_ep) != 0) {
          return Status::error(-1, "num_experts not divisible by ep=" +
                                       std::to_string(req_ep));
        }
        const int32_t per = cfg.num_experts / req_ep;
        for (int32_t r = 0; r < W; ++r) {
          e_begins[static_cast<size_t>(r)] = r * per;
          e_counts[static_cast<size_t>(r)] = per;
        }
        moe_ep_size = req_ep;
      }
    }
  } else {
    return Status::error(
        -1, "Qwen4 'moe_routed' supports ep, replicated, or single (got '" +
                std::string(parallel_mode_name(moe_mode)) + "')");
  }

  for (int32_t r = 0; r < W; ++r) {
    auto &d = out.ranks[static_cast<size_t>(r)];
    d.moe_mode = moe_mode;
    d.moe_ep_size = moe_ep_size;
    d.moe_ep_rank = (moe_ep_size > 1) ? r : 0;
    d.expert_begin = e_begins[static_cast<size_t>(r)];
    d.expert_count = e_counts[static_cast<size_t>(r)];
    d.moe_out_op = (moe_ep_size > 1) ? TransitionOp::SplitPushOverlapWait
                                     : TransitionOp::NoOp;
    d.moe_group_ranks =
        (moe_ep_size > 1) ? full_group : std::vector<int32_t>{r};
  }

  // 7. LMHead (vocab TP or Replicated).
  ParallelMode lm_mode = ParallelMode::TP;
  int32_t lm_tp = 1;
  st = resolve_tp_component("lm_head", cfg.vocab_size, cfg.vocab_size,
                            "vocab_size", lm_mode, lm_tp);
  if (!st.is_ok())
    return st;
  for (int32_t r = 0; r < W; ++r) {
    auto &d = out.ranks[static_cast<size_t>(r)];
    d.lm_mode = lm_mode;
    d.lm_tp_size = lm_tp;
    d.lm_tp_rank = (lm_tp > 1) ? r : 0;
    d.vocab_count = cfg.vocab_size / lm_tp;
    d.vocab_begin = d.lm_tp_rank * d.vocab_count;
    d.lm_out_op = (lm_tp > 1) ? TransitionOp::TpTopKPacket : TransitionOp::NoOp;
    d.lm_group_ranks = (lm_tp > 1) ? full_group : std::vector<int32_t>{r};
  }

  // 8. Optional DFlash2 draft backbone (TP or Replicated).
  if (enable_dflash2 && dflash_cfg != nullptr) {
    ParallelMode df_mode = ParallelMode::TP;
    int32_t df_tp = 1;
    st = resolve_tp_component("dflash2", dflash_cfg->num_key_value_heads,
                              dflash_cfg->intermediate_size,
                              "dflash2 num_key_value_heads/intermediate_size",
                              df_mode, df_tp);
    if (!st.is_ok())
      return st;
    if ((dflash_cfg->num_attention_heads % df_tp) != 0) {
      return Status::error(-1,
                           "dflash2 num_attention_heads not divisible by tp");
    }
    for (int32_t r = 0; r < W; ++r) {
      auto &d = out.ranks[static_cast<size_t>(r)];
      d.dflash_mode = df_mode;
      d.dflash_tp_size = df_tp;
      d.dflash_tp_rank = (df_tp > 1) ? r : 0;
      d.dflash_q_head_count = dflash_cfg->num_attention_heads / df_tp;
      d.dflash_q_head_begin = d.dflash_tp_rank * d.dflash_q_head_count;
      d.dflash_kv_head_count = dflash_cfg->num_key_value_heads / df_tp;
      d.dflash_kv_head_begin = d.dflash_tp_rank * d.dflash_kv_head_count;
      d.dflash_inter_count = dflash_cfg->intermediate_size / df_tp;
      d.dflash_inter_begin = d.dflash_tp_rank * d.dflash_inter_count;
      d.dflash_out_op =
          (df_tp > 1) ? TransitionOp::AllReduce : TransitionOp::NoOp;
      d.dflash_group_ranks = (df_tp > 1) ? full_group : std::vector<int32_t>{r};
    }
  }

  // 9. Build compact 1-line summary banner.
  std::ostringstream oss;
  oss << "embed=" << parallel_mode_name(embed_mode)
      << " ple=" << parallel_mode_name(ple_mode);
  if (out.vision.enabled) {
    oss << " vision=";
    if (out.vision.mode == ParallelMode::PP && out.vision.num_stages() > 1) {
      oss << "pp" << out.vision.num_stages() << "(";
      for (int32_t i = 0; i < out.vision.num_stages(); ++i) {
        if (i > 0)
          oss << "+";
        oss << out.vision.stages[static_cast<size_t>(i)].layer_count;
      }
      oss << ")";
    } else {
      oss << "single:" << out.vision.stages[0].mesh_rank;
    }
  } else {
    oss << " vision=off";
  }

  auto fmt_tp = [](ParallelMode m, int32_t sz) -> std::string {
    if (m == ParallelMode::TP)
      return "tp" + std::to_string(sz);
    if (m == ParallelMode::Replicated)
      return "rep";
    return "single";
  };
  oss << " gdn=" << fmt_tp(gdn_mode, gdn_tp)
      << " attn=" << fmt_tp(attn_mode, attn_tp);

  if (moe_ep_size > 1) {
    oss << " moe=ep" << moe_ep_size << "(";
    for (int32_t r = 0; r < W; ++r) {
      if (r > 0)
        oss << "+";
      oss << e_counts[static_cast<size_t>(r)];
    }
    oss << ")";
  } else {
    oss << " moe=" << (moe_mode == ParallelMode::Replicated ? "rep" : "single");
  }
  oss << " shared="
      << (shared_mode == ParallelMode::Replicated ? "rep" : "single")
      << " lm_head=" << fmt_tp(lm_mode, lm_tp);
  if (enable_dflash2 && dflash_cfg != nullptr) {
    oss << " dflash2="
        << fmt_tp(out.ranks[0].dflash_mode, out.ranks[0].dflash_tp_size);
  } else if (enable_builtin_mtp) {
    oss << " mtp=builtin";
  }
  out.summary = oss.str();
  return Status::ok();
}

size_t Qwen4ParallelPlanner::estimate_rank_weight_arena_bytes(
    const Qwen4Config &cfg, const DFlash2Config *dflash_cfg,
    const Qwen4RankShardDesc &desc, bool load_builtin_mtp, bool use_dflash2,
    bool dflash2_bf16_backbone) {
  const int64_t H = cfg.hidden_size;
  const int64_t hc_dim = cfg.hc_hidden_size();
  const int64_t D = cfg.head_dim;
  const int64_t inter = cfg.moe_intermediate_size;
  const int64_t shared_inter = cfg.shared_expert_intermediate_size;

  auto gated_res_bytes = [&](bool has_inject) -> size_t {
    return bf16_bytes(hc_dim) + (has_inject ? bf16_bytes(4 * hc_dim) : 0ULL) +
           i8_linear_bytes(cfg.hc_lowrank, hc_dim) +
           i8_linear_bytes(hc_dim, cfg.hc_lowrank);
  };
  auto shared_router_bytes = [&]() -> size_t {
    return bf16_bytes(static_cast<int64_t>(cfg.num_experts) * H) +
           bf16_bytes(H) + i8_linear_bytes(2 * shared_inter, H) +
           i8_linear_bytes(H, shared_inter);
  };
  auto full_attn_bytes = [&]() -> size_t {
    const int64_t hq_l = desc.attn_q_head_count;
    const int64_t hkv_l = desc.attn_kv_head_count;
    const int64_t fused_n = (2 * hq_l + 2 * hkv_l) * D;
    const int64_t idx_n =
        static_cast<int64_t>(cfg.indexer_n_heads + cfg.indexer_kv_heads) *
        cfg.indexer_head_dim;
    return i8_linear_bytes(fused_n, H) + i8_linear_bytes(H, hq_l * D) +
           bf16_bytes(D) * 2 + i8_linear_bytes(idx_n, H) +
           bf16_bytes(cfg.indexer_head_dim) * 2;
  };
  auto gdn_bytes = [&]() -> size_t {
    const int64_t dk_l = desc.gdn_dk_local(cfg);
    const int64_t dv_l = desc.gdn_dv_local(cfg);
    const int64_t hv_l = desc.gdn_v_head_count;
    const int64_t fused_n = 2 * dk_l + 2 * dv_l + 2 * hv_l;
    const int64_t dqkv_l = 2 * dk_l + dv_l;
    return i8_linear_bytes(fused_n, H) + bf16_bytes(dqkv_l * 4) +
           f32_bytes(hv_l) + bf16_bytes(hv_l) +
           bf16_bytes(cfg.linear_value_head_dim) + i8_linear_bytes(H, dv_l);
  };

  size_t total = 0;
  const int64_t e_l = desc.expert_count;
  const size_t nvfp4_e_bytes =
      align256(static_cast<size_t>(e_l) * 2 * inter * (H / 2)) +
      align256(static_cast<size_t>(e_l) * 2 * inter * (H / 16)) +
      align256(static_cast<size_t>(e_l) * 2 * sizeof(float)) +
      align256(static_cast<size_t>(e_l) * H * (inter / 2)) +
      align256(static_cast<size_t>(e_l) * H * (inter / 16)) +
      align256(static_cast<size_t>(e_l) * sizeof(float));

  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    if (cfg.is_ple_layer(l)) {
      total += i8_linear_bytes(hc_dim, H) + i8_linear_bytes(H, H) +
               bf16_bytes(hc_dim) * 3 +
               bf16_bytes(hc_dim * cfg.ple_conv_kernel_size);
    }
    total += gated_res_bytes(true);
    if (cfg.layer_types[static_cast<size_t>(l)] == LayerType::LinearAttention) {
      total += gdn_bytes();
    } else {
      total += full_attn_bytes();
    }
    total += gated_res_bytes(true);
    total += shared_router_bytes();
    total += nvfp4_e_bytes;
  }

  // Final mixer + LMHead (W8A8 + INT4-G64 draft copy).
  total += gated_res_bytes(false);
  const int64_t v_l = desc.vocab_count;
  total += i8_linear_bytes(v_l, H);
  if (H == 2048) {
    total += align256(static_cast<size_t>(v_l) * 64 * 16) +
             align256(static_cast<size_t>(v_l) * 32 * sizeof(uint16_t));
  }

  // Optional Builtin 1L MTP (W8A8 experts).
  if (load_builtin_mtp && cfg.mtp_num_hidden_layers > 0) {
    total += bf16_bytes(H) + bf16_bytes(hc_dim) + i8_linear_bytes(H, H) * 2 +
             gated_res_bytes(true) + full_attn_bytes() + gated_res_bytes(true) +
             shared_router_bytes() +
             align256(static_cast<size_t>(e_l) * 2 * inter * H) +
             align256(static_cast<size_t>(e_l) * 2 * inter * sizeof(float)) +
             align256(static_cast<size_t>(e_l) * H * inter) +
             align256(static_cast<size_t>(e_l) * H * sizeof(float)) +
             gated_res_bytes(false);
  }

  // Optional 5L DFlash2 Draft backbone.
  if (use_dflash2 && dflash_cfg != nullptr) {
    auto df_lin = [&](int64_t n, int64_t k) -> size_t {
      return dflash2_bf16_backbone ? bf16_bytes(n * k) : i8_linear_bytes(n, k);
    };
    const int64_t dH = dflash_cfg->hidden_size;
    const int64_t dD = dflash_cfg->head_dim;
    const int64_t q_l = static_cast<int64_t>(desc.dflash_q_head_count) * dD;
    const int64_t kv_l = static_cast<int64_t>(desc.dflash_kv_head_count) * dD;
    const int64_t I_l = desc.dflash_inter_count;
    const int64_t conv_n =
        2LL * dflash_cfg->conv_kernel_size * (dH / dflash_cfg->conv_group_size);
    total += df_lin(dH, static_cast<int64_t>(dflash_cfg->num_taps()) * dH) +
             bf16_bytes(dH) * 2 + df_lin(dflash_cfg->selector_rank, dH);
    const size_t per_l =
        bf16_bytes(dH) * 2 + bf16_bytes(dD) * 2 +
        bf16_bytes(2LL * dflash_cfg->conv_kernel_size * dH) * 2 +
        df_lin(conv_n, dH) * 2 + df_lin(q_l + 2 * kv_l, dH) + df_lin(dH, q_l) +
        df_lin(2 * I_l, dH) + df_lin(dH, I_l);
    total += static_cast<size_t>(dflash_cfg->num_hidden_layers) * per_l;
  }

  // Add 320 MiB arena alignment / safety margin and round up to 64 MiB.
  constexpr size_t kSafetyMargin = 320ULL * 1024 * 1024;
  return align64m(total + kSafetyMargin);
}

} // namespace edgeng::models::qwen4_moe
