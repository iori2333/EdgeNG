#include "edgeng/models/qwen4_moe/arch_dispatch.h"
#include "runner_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace edgeng::models::qwen4_moe {

namespace {

// Extracts exact draft probability q(draft_tok) from merged TP2 packets for
// mathematically unbiased stochastic rejection sampling (temperature > 0),
// matching tp2_merge_and_mtp_sample_kernel's sorted Top-64 + top_k/top_p
// filtering and reading optional device-side (temp, top_p, top_k) overrides for
// temperature-agnostic CUDA Graphs.
__global__ void extract_draft_prob_kernel(
    const kernels::LocalTopKPacket *__restrict__ pkt0,
    const kernels::LocalTopKPacket *__restrict__ pkt1,
    const int32_t *__restrict__ d_sampled_tok, float temperature,
    const float *__restrict__ d_temperature, const float *__restrict__ d_top_p,
    const int32_t *__restrict__ d_top_k, float *__restrict__ d_draft_prob_out) {
  if (threadIdx.x != 0)
    return;
  const float temp = (d_temperature != nullptr) ? *d_temperature : temperature;
  if (temp <= 0.0f) {
    *d_draft_prob_out = 1.0f;
    return;
  }
  const float top_p = (d_top_p != nullptr) ? *d_top_p : 1.0f;
  const int32_t top_k = (d_top_k != nullptr) ? *d_top_k : 0;
  const bool use_top_k = (top_k > 0);
  const bool use_top_p = (top_p > 0.0f && top_p < 1.0f - 1e-6f);

  const int32_t tok = *d_sampled_tok;
  const float inv_temp = 1.0f / fmaxf(temp, 1e-5f);
  const kernels::LocalTopKPacket &p0 = pkt0[0];
  const kernels::LocalTopKPacket &p1 = pkt1[0];

  int32_t ids[2 * kernels::kTp2TopK];
  float logits[2 * kernels::kTp2TopK];
  int32_t i0 = 0, i1 = 0, n_valid = 0;
  while (n_valid < 2 * kernels::kTp2TopK) {
    const bool v0 = (i0 < kernels::kTp2TopK && p0.topk_ids[i0] >= 0);
    const bool v1 = (i1 < kernels::kTp2TopK && p1.topk_ids[i1] >= 0);
    if (!v0 && !v1)
      break;
    bool take0 = false;
    if (v0 && v1) {
      const float l0 = p0.topk_logits[i0];
      const float l1 = p1.topk_logits[i1];
      take0 = (l0 > l1) || (l0 == l1 && p0.topk_ids[i0] <= p1.topk_ids[i1]);
    } else {
      take0 = v0;
    }
    if (take0) {
      ids[n_valid] = p0.topk_ids[i0];
      logits[n_valid] = p0.topk_logits[i0];
      ++i0;
    } else {
      ids[n_valid] = p1.topk_ids[i1];
      logits[n_valid] = p1.topk_logits[i1];
      ++i1;
    }
    ++n_valid;
  }
  if (n_valid == 0) {
    *d_draft_prob_out = 1.0f;
    return;
  }

  const float g_max = logits[0];
  float w[2 * kernels::kTp2TopK];
  float sum_w = 0.0f;
  for (int32_t i = 0; i < n_valid; ++i) {
    w[i] = __expf((logits[i] - g_max) * inv_temp);
    sum_w += w[i];
  }

  float denom_full = sum_w;
  if (fabsf(temp - 1.0f) < 1e-5f) {
    const float lse_max = fmaxf(p0.log_sum_exp, p1.log_sum_exp);
    const float global_lse = lse_max + logf(__expf(p0.log_sum_exp - lse_max) +
                                            __expf(p1.log_sum_exp - lse_max));
    denom_full = fmaxf(sum_w, __expf(global_lse - g_max));
  }

  int32_t n_keep = n_valid;
  float denom = denom_full;
  if (use_top_k || use_top_p) {
    if (use_top_k && top_k < n_keep)
      n_keep = top_k;
    float sum_k = 0.0f;
    for (int32_t i = 0; i < n_keep; ++i)
      sum_k += w[i];
    if (use_top_p) {
      const float base_sum = use_top_k ? sum_k : denom_full;
      const float p_thresh = top_p * base_sum;
      float cum_w = 0.0f;
      int32_t cut = 0;
      for (int32_t i = 0; i < n_keep; ++i) {
        cum_w += w[i];
        cut = i + 1;
        if (cum_w >= p_thresh)
          break;
      }
      n_keep = max(1, cut);
      sum_k = cum_w;
    }
    denom = sum_k;
  }

  float tok_w = 0.0f;
  for (int32_t i = 0; i < n_keep; ++i) {
    if (ids[i] == tok) {
      tok_w = w[i];
      break;
    }
  }
  *d_draft_prob_out = (denom > 1e-30f) ? (tok_w / denom) : 1.0f;
}

__global__ void
copy_strided_qkv_rows_kernel(const __nv_bfloat16 *__restrict__ src,
                             __nv_bfloat16 *__restrict__ dst, int32_t T,
                             int32_t src_stride, int32_t width) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t vec_w = width >> 3;
  const auto *s_row = reinterpret_cast<const uint4 *>(
      src + static_cast<size_t>(tok) * src_stride);
  auto *d_row =
      reinterpret_cast<uint4 *>(dst + static_cast<size_t>(tok) * width);
  for (int32_t i = tid; i < vec_w; i += static_cast<int32_t>(blockDim.x)) {
    d_row[i] = s_row[i];
  }
}

} // namespace

// ============================================================================
// Shared Sublayer Helpers (zero change to kernel launch order or CUDA Graphs)
// ============================================================================

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::maybe_capture_dflash2_tap(
    RankRt &rt, int32_t layer_idx, int32_t T, const Qwen4Config &cfg,
    cudaStream_t stream) {
  if (!rt.dflash2.active)
    return Status::ok();
  const int32_t tap_idx = rt.dflash2.cfg.tap_index_for_layer(layer_idx);
  if (tap_idx < 0)
    return Status::ok();
  return launch_dflash2_pack_aux_tap(rt.sub_in_bf16, rt.dflash2.aux_hidden, T,
                                     tap_idx, rt.dflash2.cfg.num_taps(),
                                     cfg.hidden_size, stream);
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_sublayer_out_proj(
    RankRt &rt, const LinearWeight &w, int32_t T, int32_t hidden_size,
    TransitionOp out_op, const CommGroup *comm_grp, int32_t tp_rank,
    cudaStream_t stream) {
  const bool do_ar = (out_op == TransitionOp::AllReduce &&
                      comm_grp != nullptr && comm_grp->comm != nullptr);
  __nv_bfloat16 *o_dst = do_ar ? rt.sub_out_local : rt.sub_out_reduced;
  EDGENG_TRY(kops_.launch_linear(rt.attn_out_quant, o_dst, nullptr, T, w,
                                 &rt.lin_ws, stream));
  if (do_ar) {
    return comm_grp->comm->all_reduce_sum(rt.sub_out_local, rt.sub_out_reduced,
                                          static_cast<size_t>(T) * hidden_size,
                                          DType::BF16, tp_rank, stream);
  }
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_layer_attn_gated_residual(
    RankRt &rt, const Qwen4GatedResidualWeights<KernelsT> &hc,
    bool pending_mlp_inject, int32_t T, const Qwen4Config &cfg,
    cudaStream_t stream) {
  return qops_.launch_gated_residual(
      {.x_hc = rt.x_hc,
       .prev_sub_out = pending_mlp_inject ? rt.sub_out_reduced : nullptr,
       .prev_shared_out = pending_mlp_inject ? rt.shared_out : nullptr,
       .prev_shared_gate_logit =
           pending_mlp_inject ? rt.shared_gate_logit : nullptr,
       .prev_alpha_inj = pending_mlp_inject ? rt.alpha_inj : nullptr,
       .hc_norm_w = hc.hc_norm_w,
       .block_inject_w = hc.block_inject_w,
       .down_w = &hc.down,
       .up_w = &hc.up,
       .out_bf16 = rt.sub_in_bf16,
       .out_quant = rt.sub_in_quant,
       .next_alpha_inj = rt.alpha_inj,
       .num_tokens = T,
       .eps = cfg.rms_norm_eps,
       .ws = &rt.hc_ws,
       .lin_ws = &rt.lin_ws},
      stream);
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_layer_mlp_gated_residual(
    RankRt &rt, __nv_bfloat16 *x_hc,
    const Qwen4GatedResidualWeights<KernelsT> &hc, int32_t T,
    const Qwen4Config &cfg, cudaStream_t stream) {
  return qops_.launch_gated_residual({.x_hc = x_hc,
                                      .prev_sub_out = rt.sub_out_reduced,
                                      .prev_alpha_inj = rt.alpha_inj,
                                      .hc_norm_w = hc.hc_norm_w,
                                      .block_inject_w = hc.block_inject_w,
                                      .down_w = &hc.down,
                                      .up_w = &hc.up,
                                      .out_bf16 = rt.sub_in_bf16,
                                      .out_quant = rt.sub_in_quant,
                                      .next_alpha_inj = rt.alpha_inj,
                                      .num_tokens = T,
                                      .eps = cfg.rms_norm_eps,
                                      .ws = &rt.hc_ws,
                                      .lin_ws = &rt.lin_ws},
                                     stream);
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_layer_moe_half(
    RankRt &rt, const Qwen4DecoderLayerWeights<KernelsT> &lw, int32_t layer_idx,
    int32_t n_layers, int32_t T, const Qwen4Config &cfg, cudaStream_t stream) {
  EDGENG_TRY(
      run_layer_mlp_gated_residual(rt, rt.x_hc, lw.mlp_hc, T, cfg, stream));
  EDGENG_TRY(run_nvfp4_moe_and_shared(rt, lw, T, cfg, stream));
  if (layer_idx == n_layers - 1) {
    return launch_mhc_post_inject(rt.x_hc, rt.sub_out_reduced, nullptr,
                                  rt.shared_out, rt.shared_gate_logit,
                                  rt.alpha_inj, T, cfg.hidden_size, stream);
  }
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_mtp_pre_attn(
    RankRt &rt, const __nv_bfloat16 *embed_in, const __nv_bfloat16 *hc_in,
    int32_t T, bool write_alpha_inj, const Qwen4Config &cfg,
    cudaStream_t stream) {
  const auto &mw = rt.weights.mtp;
  EDGENG_TRY(qops_.launch_mtp_input_fuse(
      embed_in, hc_in, mw.pre_fc_norm_emb_w, mw.pre_fc_norm_hid_w,
      mw.fc_embedding, mw.fc_hidden, rt.mtp_hc, T, cfg.rms_norm_eps,
      rt.mtp_fuse_ws, &rt.lin_ws, stream));
  return qops_.launch_gated_residual(
      {.x_hc = rt.mtp_hc,
       .hc_norm_w = mw.attn_hc.hc_norm_w,
       .block_inject_w = mw.attn_hc.block_inject_w,
       .down_w = &mw.attn_hc.down,
       .up_w = &mw.attn_hc.up,
       .out_bf16 = rt.sub_in_bf16,
       .out_quant = rt.sub_in_quant,
       .next_alpha_inj = write_alpha_inj ? rt.alpha_inj : nullptr,
       .num_tokens = T,
       .eps = cfg.rms_norm_eps,
       .ws = &rt.hc_ws,
       .lin_ws = &rt.lin_ws},
      stream);
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_mtp_mlp_and_moe(
    RankRt &rt, int32_t T, const Qwen4Config &cfg, cudaStream_t stream) {
  const auto &mw = rt.weights.mtp;
  const bool do_split_ar =
      (rt.shard.moe_out_op == TransitionOp::SplitPushOverlapWait &&
       rt.moe_comm != nullptr && rt.moe_comm->comm != nullptr);
  const int32_t e_local = rt.shard.expert_count;

  EDGENG_TRY(
      run_layer_mlp_gated_residual(rt, rt.mtp_hc, mw.mlp_hc, T, cfg, stream));
  EDGENG_TRY(kops_.router_slice_permute(
      rt.sub_in_bf16, mw.moe_common.router_w, T, cfg.hidden_size,
      cfg.num_experts, rt.shard.expert_begin, e_local, cfg.norm_topk_prob,
      rt.moe_ws.expert_offsets, rt.moe_ws.permuted_tok_ids,
      rt.moe_ws.permuted_weights, rt.d_total_local_assign, rt.router_ws,
      stream));

  __nv_bfloat16 *moe_dst = do_split_ar ? rt.sub_out_local : rt.sub_out_reduced;
  EDGENG_TRY(qops_.launch_mtp_experts(
      {.x = rt.sub_in_quant,
       .gate_up = mw.experts_gate_up,
       .down = mw.experts_down,
       .expert_offsets = rt.moe_ws.expert_offsets,
       .permuted_tok_ids = rt.moe_ws.permuted_tok_ids,
       .permuted_weights = rt.moe_ws.permuted_weights,
       .d_total_local_assignments = rt.d_total_local_assign,
       .out_bf16 = moe_dst,
       .ws = &rt.mtp_moe_ws,
       .num_tokens = T,
       .num_local_experts = e_local},
      stream));

  if (do_split_ar) {
    EDGENG_TRY(rt.moe_comm->comm->all_reduce_push(
        rt.sub_out_local, static_cast<size_t>(T) * cfg.hidden_size, DType::BF16,
        rt.shard.moe_ep_rank, stream));
  }

  EDGENG_TRY(qops_.launch_shared_mlp(
      rt.sub_in_quant, rt.sub_in_bf16, mw.moe_common.shared_gate_up,
      mw.moe_common.shared_down, mw.moe_common.shared_gate_w, rt.shared_out,
      rt.shared_gate_logit, T, rt.shared_ws, &rt.lin_ws, stream));

  if (do_split_ar) {
    EDGENG_TRY(rt.moe_comm->comm->all_reduce_wait_reduce(
        rt.sub_out_local, nullptr, rt.sub_out_reduced,
        static_cast<size_t>(T) * cfg.hidden_size, DType::BF16,
        rt.shard.moe_ep_rank, stream));
  }

  return launch_mhc_post_inject(rt.mtp_hc, rt.sub_out_reduced, nullptr,
                                rt.shared_out, rt.shared_gate_logit,
                                rt.alpha_inj, T, cfg.hidden_size, stream);
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_mtp_batch_sample(
    RankRt &rt, const int32_t *slot_ids, int32_t B, const float *temps,
    int32_t draft_step, int32_t K_total, int32_t rand_u_step_stride,
    const Qwen4Config &cfg, cudaStream_t stream) {
  const auto &mw = rt.weights.mtp;
  const int32_t hc_dim = cfg.hc_hidden_size();

  for (int32_t b = 0; b < B; ++b) {
    auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(
        sl.mtp_hc_save, rt.mtp_hc + static_cast<size_t>(b) * hc_dim,
        static_cast<size_t>(hc_dim) * sizeof(__nv_bfloat16),
        cudaMemcpyDeviceToDevice, stream));
  }

  EDGENG_TRY(qops_.launch_gated_residual({.x_hc = rt.mtp_hc,
                                          .hc_norm_w = mw.final_mixer.hc_norm_w,
                                          .down_w = &mw.final_mixer.down,
                                          .up_w = &mw.final_mixer.up,
                                          .out_bf16 = rt.sub_in_bf16,
                                          .out_quant = rt.sub_in_quant,
                                          .num_tokens = B,
                                          .eps = cfg.rms_norm_eps,
                                          .ws = &rt.hc_ws,
                                          .lin_ws = &rt.lin_ws},
                                         stream));

  if (rt.weights.lm_head_draft.is_valid() && B >= 1 && B <= 4) {
    EDGENG_TRY(qops_.launch_draft_lm_head_gemv(
        rt.sub_in_quant, rt.lm_logits, rt.weights.lm_head_draft, stream, B));
  } else {
    EDGENG_TRY(kops_.launch_linear(rt.sub_in_quant, rt.lm_logits, nullptr, B,
                                   rt.weights.lm_head, &rt.lin_ws, stream));
  }

  EDGENG_TRY(kernels::tp2_local_topk(
      rt.lm_logits, nullptr, rt.weights.vocab_start, B, rt.weights.vocab_local,
      rt.local_pkts, rt.topk_ws, stream));

  EDGENG_TRY(exchange_topk_packets(rt, B, stream));

  const int32_t rand_base = draft_step * rand_u_step_stride;
  for (int32_t b = 0; b < B; ++b) {
    kernels::Tp2MtpSampleOptions sopts;
    sopts.d_temperature = rt.d_temperatures + b;
    sopts.d_top_p = rt.d_top_p + b;
    sopts.d_top_k = rt.d_top_k + b;
    sopts.rand_u_resample = rt.d_rand_u_res + rand_base + b;
    EDGENG_TRY(kernels::tp2_merge_and_mtp_sample(
        rt.pkt_rank0 + b, rt.pkt_rank1 + b, nullptr, nullptr,
        rt.d_rand_u + rand_base + b, 0, temps[b], cfg.eos_token_id,
        rt.d_accepted_tokens + b, rt.d_num_accept + b, rt.d_stop_flag + b,
        sopts, stream));
    extract_draft_prob_kernel<<<1, 32, 0, stream>>>(
        rt.pkt_rank0 + b, rt.pkt_rank1 + b, rt.d_accepted_tokens + b, temps[b],
        rt.d_temperatures + b, rt.d_top_p + b, rt.d_top_k + b,
        rt.d_draft_probs + b * K_total + draft_step);
    EDGENG_CUDA_CHECK(cudaGetLastError());
  }
  return Status::ok();
}

// ============================================================================
// Single-Slot Forward Sublayers & Layer Ranges
// ============================================================================

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_full_attn_sublayer(
    RankRt &rt, const Qwen4FullAttnLayerWeights<KernelsT> &aw,
    FullAttnCacheSlot<Qwen4T> &cache, int32_t attn_layer_idx,
    int32_t kv_len_before, int32_t T, const Qwen4Config &cfg,
    cudaStream_t stream, const DevKvBucket *dev_bkt) {
  const int32_t hq_l = rt.attn_cfg.num_q_heads;
  const int32_t hkv_l = rt.attn_cfg.num_kv_heads;
  const int32_t D = cfg.head_dim;
  const int32_t q_off = 0;
  const int32_t gate_off = hq_l * D;
  const int32_t k_off = 2 * hq_l * D;
  const int32_t v_off = (2 * hq_l + hkv_l) * D;
  const bool use_dev = (dev_bkt != nullptr && dev_bkt->active && T <= 8);
  const int32_t *d_kv_ptr = use_dev ? rt.d_kv_lens : nullptr;

  typename Qwen4T::PagedKvCache kv_view = cache.kv;
  if (rt.active_has_host_pages && attn_layer_idx >= 0 &&
      attn_layer_idx < static_cast<int32_t>(rt.host_kv_uva_ptrs.size()) &&
      rt.host_kv_uva_ptrs[static_cast<size_t>(attn_layer_idx)] != nullptr &&
      rt.host_kv_page_stride > 0) {
    kv_view.host_kv_uva =
        rt.host_kv_uva_ptrs[static_cast<size_t>(attn_layer_idx)];
    kv_view.host_page_stride = rt.host_kv_page_stride;
  }

  // 1. Fused Q/Gate/K/V quantized projection -> [T, 4608]
  EDGENG_TRY(kops_.launch_linear(rt.sub_in_quant, rt.proj_buf, nullptr, T,
                                 aw.qgkv_proj, &rt.lin_ws, stream));

  // 2. Q/K (1+w) RMSNorm + 25% MRoPE + KV Cache Append.
  EDGENG_TRY(
      qops_.launch_qknorm_mrope_kv_append({.q_in = rt.proj_buf + q_off,
                                           .k_in = rt.proj_buf + k_off,
                                           .v_in = rt.proj_buf + v_off,
                                           .q_norm_w = aw.q_norm_w,
                                           .k_norm_w = aw.k_norm_w,
                                           .pos_ids = rt.d_pos_ids,
                                           .slot_mapping = rt.d_slot_mapping,
                                           .q_quant_out = rt.q_quant,
                                           .q_scales_out = rt.q_sc,
                                           .kv = &cache.kv,
                                           .num_tokens = T,
                                           .cfg = &rt.attn_cfg},
                                          stream));

  // 3. Always update Indexer Q/K and 4-token compressed keys.
  EDGENG_TRY(
      qops_.launch_indexer_prep({.x = rt.sub_in_quant,
                                 .index_qk_proj = &aw.index_qk_proj,
                                 .qk_scratch = rt.idx_qk_scratch,
                                 .lin_ws = &rt.lin_ws,
                                 .prep = {.q_ln_w = aw.idx_q_ln_w,
                                          .k_ln_w = aw.idx_k_ln_w,
                                          .pos_ids = rt.d_pos_ids,
                                          .kv_len_before = kv_len_before,
                                          .num_tokens = T,
                                          .eps = cfg.rms_norm_eps,
                                          .rope_theta = cfg.rope_theta,
                                          .mrope_sec0 = cfg.mrope_section[0],
                                          .mrope_sec1 = cfg.mrope_section[1],
                                          .mrope_sec2 = cfg.mrope_section[2],
                                          .q_idx_quant = rt.q_idx_quant,
                                          .q_idx_scales = rt.q_idx_sc,
                                          .k_raw_cache = cache.k_raw_ring,
                                          .k_pos_cache = cache.k_pos_ring,
                                          .k_comp_quant = cache.k_comp,
                                          .k_comp_scale = cache.k_comp_scale,
                                          .d_kv_len_before = d_kv_ptr,
                                          .page_table = rt.page_table}},
                                stream));

  // 4. Attention (Sparse Suffix Prefill / Dense Prefill TC FA2 / Split-KV
  //    FlashDecode).
  const int32_t total_kv = kv_len_before + T;
  const bool track_hits =
      (rt.rank == 0 && rt.enable_sparse_hot_promotion &&
       rt.active_has_host_pages && rt.page_hit_counts != nullptr &&
       rt.max_logical_pages > 0);
  uint32_t *hit_ptr = track_hits ? rt.page_hit_counts : nullptr;
  const int32_t hit_cap = track_hits ? rt.max_logical_pages : 0;

  if (T > 8) {
    const bool use_sparse_suffix =
        rt.enable_sparse_suffix_prefill && (total_kv > cfg.indexer_budget) &&
        ((T <= 64 && kv_len_before >= T * 128) ||
         (rt.active_has_host_pages && T <= 256 && kv_len_before >= T * 256));
    if (use_sparse_suffix) {
      const int32_t top_k_blocks = cfg.indexer_budget / 4;
      const int32_t local_keep = 32;
      const int32_t idx_q_stride = cfg.indexer_n_heads * cfg.indexer_head_dim;
      const int32_t out_dim = hq_l * D;
      for (int32_t g0 = 0; g0 < T; g0 += 8) {
        const int32_t g_len = std::min(8, T - g0);
        const int32_t kv_g = kv_len_before + g0 + g_len;
        const int32_t num_comp_g = (kv_g + 3) / 4;
        const bool shared_g = (g_len > 1);
        EDGENG_TRY(qops_.launch_indexer_topk_blocks(
            {.q_idx_quant =
                 rt.q_idx_quant + static_cast<size_t>(g0) * idx_q_stride,
             .q_idx_scales =
                 rt.q_idx_sc + static_cast<size_t>(g0) * cfg.indexer_n_heads,
             .k_comp_quant = cache.k_comp,
             .k_comp_scale = cache.k_comp_scale,
             .num_tokens = g_len,
             .num_comp_blocks = num_comp_g,
             .top_k_blocks = top_k_blocks,
             .local_keep_blocks = local_keep,
             .ws = &rt.attn_ws,
             .cfg = &rt.attn_cfg,
             .shared_across_tokens = shared_g,
             .page_table = rt.page_table,
             .gpu_kv_pages = cache.kv.num_pages,
             .page_hit_counts = hit_ptr,
             .page_hit_capacity = hit_cap},
            stream));
        EDGENG_TRY(qops_.launch_kv_flash_decode(
            {.q_quant = rt.q_quant + static_cast<size_t>(g0) * out_dim,
             .q_scales = rt.q_sc + static_cast<size_t>(g0) * hq_l,
             .q_gate = rt.proj_buf +
                       static_cast<size_t>(g0) * rt.attn_cfg.gate_row_stride +
                       gate_off,
             .kv = &kv_view,
             .page_table = rt.page_table,
             .kv_len = kv_g,
             .selected_blocks = rt.attn_ws.selected_blocks,
             .num_selected_blocks = top_k_blocks,
             .num_tokens = g_len,
             .out_bf16 = rt.attn_out_bf16 + static_cast<size_t>(g0) * out_dim,
             .out_quant = kops_.slice_act_rows(rt.attn_out_quant, g0, out_dim),
             .ws = &rt.attn_ws,
             .cfg = &rt.attn_cfg,
             .shared_selected_blocks = shared_g},
            stream));
      }
    } else {
      EDGENG_TRY(qops_.launch_kv_prefill_attn(
          rt.q_quant, rt.q_sc, rt.proj_buf + gate_off, kv_view, rt.page_table,
          total_kv, T, rt.attn_out_bf16, &rt.attn_out_quant, rt.attn_cfg,
          stream, &rt.attn_ws));
    }
  } else if (use_dev ? !dev_bkt->is_sparse[0]
                     : (total_kv <= cfg.indexer_budget)) {
    const int32_t kv_arg = use_dev ? dev_bkt->dense_kv_bucket : total_kv;
    EDGENG_TRY(qops_.launch_kv_flash_decode({.q_quant = rt.q_quant,
                                             .q_scales = rt.q_sc,
                                             .q_gate = rt.proj_buf + gate_off,
                                             .kv = &kv_view,
                                             .page_table = rt.page_table,
                                             .kv_len = kv_arg,
                                             .num_tokens = T,
                                             .out_bf16 = rt.attn_out_bf16,
                                             .out_quant = rt.attn_out_quant,
                                             .ws = &rt.attn_ws,
                                             .cfg = &rt.attn_cfg,
                                             .d_kv_len_before = d_kv_ptr},
                                            stream));
  } else {
    const int32_t num_comp_blocks =
        use_dev ? dev_bkt->sparse_comp_bucket : ((total_kv + 3) / 4);
    const int32_t kv_arg =
        use_dev ? (dev_bkt->sparse_comp_bucket * 4) : total_kv;
    const int32_t top_k_blocks = cfg.indexer_budget / 4;
    const int32_t local_keep = 32;
    const bool shared = (T > 1);
    EDGENG_TRY(
        qops_.launch_indexer_topk_blocks({.q_idx_quant = rt.q_idx_quant,
                                          .q_idx_scales = rt.q_idx_sc,
                                          .k_comp_quant = cache.k_comp,
                                          .k_comp_scale = cache.k_comp_scale,
                                          .num_tokens = T,
                                          .num_comp_blocks = num_comp_blocks,
                                          .top_k_blocks = top_k_blocks,
                                          .local_keep_blocks = local_keep,
                                          .ws = &rt.attn_ws,
                                          .cfg = &rt.attn_cfg,
                                          .shared_across_tokens = shared,
                                          .d_kv_len_before = d_kv_ptr,
                                          .page_table = rt.page_table,
                                          .gpu_kv_pages = cache.kv.num_pages,
                                          .page_hit_counts = hit_ptr,
                                          .page_hit_capacity = hit_cap},
                                         stream));
    EDGENG_TRY(qops_.launch_kv_flash_decode(
        {.q_quant = rt.q_quant,
         .q_scales = rt.q_sc,
         .q_gate = rt.proj_buf + gate_off,
         .kv = &kv_view,
         .page_table = rt.page_table,
         .kv_len = kv_arg,
         .selected_blocks = rt.attn_ws.selected_blocks,
         .num_selected_blocks = top_k_blocks,
         .num_tokens = T,
         .out_bf16 = rt.attn_out_bf16,
         .out_quant = rt.attn_out_quant,
         .ws = &rt.attn_ws,
         .cfg = &rt.attn_cfg,
         .shared_selected_blocks = shared,
         .d_kv_len_before = d_kv_ptr},
        stream));
  }

  // 5. Column-parallel o_proj + component-scoped boundary transition.
  return run_sublayer_out_proj(rt, aw.o_proj, T, cfg.hidden_size,
                               rt.shard.attn_out_op, rt.attn_comm,
                               rt.shard.attn_tp_rank, stream);
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_gdn_sublayer(
    RankRt &rt, const Qwen4GdnLayerWeights<KernelsT> &gw, int32_t gdn_idx,
    int32_t T, bool update_state, bool force_fp32_verify,
    const Qwen4Config &cfg, cudaStream_t stream) {
  kernels::GdnConfig gcfg = rt.gdn_cfg;
  gcfg.force_fp32_verify = force_fp32_verify;
  const int32_t dk_l = gcfg.num_k_heads * gcfg.head_dim;
  const int32_t dv_l = gcfg.num_v_heads * gcfg.head_dim;
  const int32_t dqkv_l = 2 * dk_l + dv_l;
  const int32_t z_off = dqkv_l;
  const int32_t a_off = dqkv_l + dv_l;
  const int32_t b_off = a_off + gcfg.num_v_heads;

  // 1. Fused QKVZAB quantized projection -> [T, 6176]
  EDGENG_TRY(kops_.launch_linear(rt.sub_in_quant, rt.proj_buf, nullptr, T,
                                 gw.qkvzab_proj, &rt.lin_ws, stream));

  // Choose workspace: during read-only MTP Verify, write directly into this
  // layer's tiny Verify Commit buffer so Fast Commit needs ZERO recompute!
  kernels::GdnWorkspace ws = rt.gdn_ws;
  if (!update_state) {
    auto &vb = rt.gdn_verify_buf[static_cast<size_t>(gdn_idx)];
    ws.q_f32 = vb.q_f32;
    ws.k_f32 = vb.k_f32;
    ws.v_f32 = vb.v_f32;
    ws.alpha_f32 = vb.alpha_f32;
    ws.beta_f32 = vb.beta_f32;
    copy_strided_qkv_rows_kernel<<<T, 256, 0, stream>>>(
        rt.proj_buf, vb.qkv_raw, T, gcfg.qkv_row_stride, dqkv_l);
    EDGENG_CUDA_CHECK(cudaGetLastError());
  }

  // 2. Causal Conv1D + SiLU + L2Norm(Q, K) + Alpha/Beta Gate.
  EDGENG_TRY(kops_.gdn_conv_l2norm_gates(
      rt.proj_buf, rt.proj_buf + a_off, rt.proj_buf + b_off,
      rt.gdn_convs[static_cast<size_t>(gdn_idx)], gw.conv1d_w, nullptr,
      gw.A_log, gw.dt_bias, ws, T, nullptr, update_state, gcfg, stream));

  // 3. Delta-Rule Recurrence (Chunk-32 WY Prefill / Decode / Read-Only Verify).
  EDGENG_TRY(
      kops_.gdn_recurrence(ws, rt.gdn_states[static_cast<size_t>(gdn_idx)], T,
                           nullptr, update_state, true, gcfg, stream));

  // 4. Per-Head RMSNorm(o) * Sigmoid(z) + Quant.
  EDGENG_TRY(kops_.gdn_rmsnorm_gated_quant(ws.o_f32, rt.proj_buf + z_off,
                                           gw.norm_w, &rt.attn_out_quant,
                                           nullptr, T, gcfg, stream));

  // 5. Column-parallel out_proj + component-scoped boundary transition.
  return run_sublayer_out_proj(rt, gw.out_proj, T, cfg.hidden_size,
                               rt.shard.gdn_out_op, rt.gdn_comm,
                               rt.shard.gdn_tp_rank, stream);
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_nvfp4_moe_and_shared(
    RankRt &rt, const Qwen4DecoderLayerWeights<KernelsT> &lw, int32_t T,
    const Qwen4Config &cfg, cudaStream_t stream) {
  const bool do_split_ar =
      (rt.shard.moe_out_op == TransitionOp::SplitPushOverlapWait &&
       rt.moe_comm != nullptr && rt.moe_comm->comm != nullptr);
  const bool do_sync_ar =
      (rt.shard.moe_out_op == TransitionOp::AllReduce &&
       rt.moe_comm != nullptr && rt.moe_comm->comm != nullptr);
  const bool needs_ar = do_split_ar || do_sync_ar;

  // 1. FP32 Router + Top-8 + slice [expert_begin, +expert_count) permute.
  EDGENG_TRY(kops_.router_slice_permute(
      rt.sub_in_bf16, lw.moe_common.router_w, T, cfg.hidden_size,
      cfg.num_experts, rt.shard.expert_begin, rt.shard.expert_count,
      cfg.norm_topk_prob, rt.moe_ws.expert_offsets, rt.moe_ws.permuted_tok_ids,
      rt.moe_ws.permuted_weights, rt.d_total_local_assign, rt.router_ws,
      stream));

  // 2. Persistent NVFP4 Tensor-Core Routed Experts (upper bound T*8, 0 sync!).
  __nv_bfloat16 *moe_dst = needs_ar ? rt.sub_out_local : rt.sub_out_reduced;
  EDGENG_TRY(kops_.launch_nvfp4_moe_ffn(
      rt.sub_in_bf16, moe_dst, T, T * 8, lw.nvfp4_experts, rt.moe_ws,
      kernels::Nvfp4ComputeMode::NativeOrLowBitTC, stream));

  // 3. Split-Phase AllReduce Push -> hides PCIe transfer behind Shared MLP!
  if (do_split_ar) {
    EDGENG_TRY(rt.moe_comm->comm->all_reduce_push(
        rt.sub_out_local, static_cast<size_t>(T) * cfg.hidden_size, DType::BF16,
        rt.shard.moe_ep_rank, stream));
  }

  // 4. Shared Expert SwiGLU MLP + Sigmoid Gate Logit (overlaps with PCIe!).
  EDGENG_TRY(qops_.launch_shared_mlp(
      rt.sub_in_quant, rt.sub_in_bf16, lw.moe_common.shared_gate_up,
      lw.moe_common.shared_down, lw.moe_common.shared_gate_w, rt.shared_out,
      rt.shared_gate_logit, T, rt.shared_ws, &rt.lin_ws, stream));

  // 5. Split-Phase AllReduce Wait + Reduce (or synchronous AllReduce).
  if (do_split_ar) {
    return rt.moe_comm->comm->all_reduce_wait_reduce(
        rt.sub_out_local, nullptr, rt.sub_out_reduced,
        static_cast<size_t>(T) * cfg.hidden_size, DType::BF16,
        rt.shard.moe_ep_rank, stream);
  }
  if (do_sync_ar) {
    return rt.moe_comm->comm->all_reduce_sum(
        rt.sub_out_local, rt.sub_out_reduced,
        static_cast<size_t>(T) * cfg.hidden_size, DType::BF16,
        rt.shard.moe_ep_rank, stream);
  }
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_main_layer_range(
    RankRt &rt, int32_t l_begin, int32_t l_end, int32_t T,
    int32_t kv_len_before, bool update_state, bool force_fp32_verify,
    bool &pending_mlp_inject, const Qwen4Config &cfg, cudaStream_t stream,
    const DevKvBucket *dev_bkt, const LayerRestoreEvents *layer_wait) {
  for (int32_t l = l_begin; l < l_end; ++l) {
    const auto &lw = rt.weights.layers[static_cast<size_t>(l)];

    // Layer 1 PLE must see the fully updated x_hc BEFORE running PLE!
    if (lw.ple.present) {
      if (pending_mlp_inject) {
        EDGENG_TRY(launch_mhc_post_inject(
            rt.x_hc, rt.sub_out_reduced, nullptr, rt.shared_out,
            rt.shared_gate_logit, rt.alpha_inj, T, cfg.hidden_size, stream));
        pending_mlp_inject = false;
      }
      if (layer_wait && layer_wait->active && layer_wait->meta_ready) {
        EDGENG_CUDA_CHECK(
            cudaStreamWaitEvent(stream, layer_wait->meta_ready, 0));
      }
      EDGENG_TRY(launch_qwen4_ple_layer(
          kops_,
          Qwen4PleLayerArgs<KernelsT>{.x_hc = rt.x_hc,
                                      .ple_emb_bf16 = rt.ple_emb_dev,
                                      .key_proj = &lw.ple.key_proj,
                                      .value_proj = &lw.ple.value_proj,
                                      .norm_key_w = lw.ple.norm_key_w,
                                      .norm_query_w = lw.ple.norm_query_w,
                                      .norm_conv_w = lw.ple.norm_conv_w,
                                      .conv1d_w = lw.ple.conv1d_w,
                                      .ple_conv_state = rt.ple_conv_state,
                                      .num_tokens = T,
                                      .eps = cfg.rms_norm_eps,
                                      .update_conv_state = update_state,
                                      .ws = &rt.ple_ws,
                                      .lin_ws = &rt.lin_ws},
          stream));
    }

    // Attn GatedResidual (fused with previous layer's MLP PostInject!).
    EDGENG_TRY(run_layer_attn_gated_residual(rt, lw.attn_hc, pending_mlp_inject,
                                             T, cfg, stream));
    pending_mlp_inject = false;
    EDGENG_TRY(maybe_capture_dflash2_tap(rt, l, T, cfg, stream));

    // Attention or GDN sublayer (with per-layer hardware wait when async
    // Tier-2 Host H2D prefetch is active on `h2d_stream`!).
    if (lw.type == LayerType::LinearAttention) {
      if (layer_wait && layer_wait->active && (lw.gdn_idx % 3 == 0)) {
        const int32_t grp = lw.gdn_idx / 3;
        if (grp < layer_wait->num_gdn_groups &&
            layer_wait->gdn_grp_ready[grp]) {
          EDGENG_CUDA_CHECK(
              cudaStreamWaitEvent(stream, layer_wait->gdn_grp_ready[grp], 0));
        }
      }
      EDGENG_TRY(run_gdn_sublayer(rt, lw.gdn, lw.gdn_idx, T, update_state,
                                  force_fp32_verify, cfg, stream));
    } else {
      if (layer_wait && layer_wait->active) {
        if (layer_wait->meta_ready) {
          EDGENG_CUDA_CHECK(
              cudaStreamWaitEvent(stream, layer_wait->meta_ready, 0));
        }
        if (lw.attn_idx < layer_wait->num_attn_layers &&
            layer_wait->attn_ready[lw.attn_idx]) {
          EDGENG_CUDA_CHECK(cudaStreamWaitEvent(
              stream, layer_wait->attn_ready[lw.attn_idx], 0));
        }
      }
      EDGENG_TRY(run_full_attn_sublayer(
          rt, lw.attn, rt.attn_kv[static_cast<size_t>(lw.attn_idx)],
          lw.attn_idx, kv_len_before, T, cfg, stream, dev_bkt));
    }

    // MLP GatedResidual (ALWAYS fused with Attn/GDN PostInject!).
    EDGENG_TRY(
        run_layer_mlp_gated_residual(rt, rt.x_hc, lw.mlp_hc, T, cfg, stream));

    // Routed NVFP4 Experts + Overlapped Shared Expert MLP + AllReduce.
    EDGENG_TRY(run_nvfp4_moe_and_shared(rt, lw, T, cfg, stream));
    pending_mlp_inject = true;
  }
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_main_40_layers(
    RankRt &rt, int32_t T, int32_t kv_len_before, bool update_state,
    const Qwen4EngineConfig &ecfg, const Qwen4Config &cfg,
    const LayerRestoreEvents *layer_wait) {
  cudaStream_t stream = rt.stream.get();

  // Init 4-stream x_hc [T, 8192] from embed_dev [T, 2048].
  EDGENG_TRY(
      launch_qwen4_init_hc(rt.embed_dev, rt.x_hc, T, cfg.hidden_size, stream));

  const bool has_async_wait = (layer_wait != nullptr && layer_wait->active);
  const bool use_graph =
      ecfg.use_cuda_graph && (T <= kMaxExchangeTokens) && !has_async_wait;
  bool pending_mlp_inject = false;

  int32_t l = 0;
  const int32_t n_layers = cfg.num_hidden_layers;
  while (l < n_layers) {
    if (cfg.layer_types[static_cast<size_t>(l)] == LayerType::FullAttention) {
      const auto &lw = rt.weights.layers[static_cast<size_t>(l)];
      // 1. Attn GatedResidual + Full Attention (kv_len-dependent!).
      EDGENG_TRY(run_layer_attn_gated_residual(
          rt, lw.attn_hc, pending_mlp_inject, T, cfg, stream));
      pending_mlp_inject = false;
      EDGENG_TRY(maybe_capture_dflash2_tap(rt, l, T, cfg, stream));

      if (has_async_wait) {
        if (layer_wait->meta_ready) {
          EDGENG_CUDA_CHECK(
              cudaStreamWaitEvent(stream, layer_wait->meta_ready, 0));
        }
        if (lw.attn_idx < layer_wait->num_attn_layers &&
            layer_wait->attn_ready[lw.attn_idx]) {
          EDGENG_CUDA_CHECK(cudaStreamWaitEvent(
              stream, layer_wait->attn_ready[lw.attn_idx], 0));
        }
      }
      EDGENG_TRY(run_full_attn_sublayer(
          rt, lw.attn, rt.attn_kv[static_cast<size_t>(lw.attn_idx)],
          lw.attn_idx, kv_len_before, T, cfg, stream));

      // 2. MLP GatedResidual + NVFP4 MoE + SharedMLP + AllReduce (100%
      //    kv_len-invariant -> CUDA Graph capturable across all 10 layers!).
      auto run_moe_half = [&](cudaStream_t s) -> Status {
        return run_layer_moe_half(rt, lw, l, n_layers, T, cfg, s);
      };
      if (use_graph) {
        const GraphKey gk = make_graph_key(StepKind::DecodeVerify,
                                           Qwen4GraphTag::MoeHalf, 1, T, l);
        EDGENG_TRY(rt.graph_pool.launch_or_capture(gk, stream, run_moe_half));
      } else {
        EDGENG_TRY(run_moe_half(stream));
      }
      pending_mlp_inject = (l != n_layers - 1);
      ++l;
    } else {
      // Find contiguous run of GDN layers (typically 3 layers!).
      int32_t r = l;
      while (r < n_layers && cfg.layer_types[static_cast<size_t>(r)] ==
                                 LayerType::LinearAttention) {
        ++r;
      }
      if (use_graph) {
        const uint32_t vid = static_cast<uint32_t>(
            (pending_mlp_inject ? 1 : 0) |
            (ecfg.force_fp32_gdn_verify ? 2 : 0) | (rt.active_slot_id << 4));
        const GraphKey gk = make_graph_key(
            update_state ? StepKind::DecodeVerify : StepKind::MtpDraft,
            Qwen4GraphTag::GdnSegment, 1, T, l, vid);
        const bool init_pending = pending_mlp_inject;
        EDGENG_TRY(rt.graph_pool.launch_or_capture(
            gk, stream, [&](cudaStream_t cap_s) -> Status {
              bool p_flag = init_pending;
              return run_main_layer_range(
                  rt, l, r, T, kv_len_before, update_state,
                  ecfg.force_fp32_gdn_verify, p_flag, cfg, cap_s);
            }));
        pending_mlp_inject = true;
      } else {
        EDGENG_TRY(
            run_main_layer_range(rt, l, r, T, kv_len_before, update_state,
                                 ecfg.force_fp32_gdn_verify, pending_mlp_inject,
                                 cfg, stream, nullptr, layer_wait));
      }
      l = r;
    }
  }

  // Finalize Layer 39 PostInject so `rt.x_hc` holds the exact final HC states
  // (`hc_last [T, 8192]`) required by both `final_mixer` AND MTP!
  if (pending_mlp_inject) {
    EDGENG_TRY(launch_mhc_post_inject(
        rt.x_hc, rt.sub_out_reduced, nullptr, rt.shared_out,
        rt.shared_gate_logit, rt.alpha_inj, T, cfg.hidden_size, stream));
  }
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_lm_head_and_sample(
    RankRt &rt, const Qwen4GatedResidualWeights<KernelsT> &mixer,
    __nv_bfloat16 *hc_src, int32_t M_logits, int32_t num_draft_k,
    float temperature, bool use_draft_lowbit, const Qwen4Config &cfg,
    cudaStream_t stream, int32_t rand_u_offset) {
  EDGENG_TRY(qops_.launch_gated_residual({.x_hc = hc_src,
                                          .hc_norm_w = mixer.hc_norm_w,
                                          .down_w = &mixer.down,
                                          .up_w = &mixer.up,
                                          .out_bf16 = rt.sub_in_bf16,
                                          .out_quant = rt.sub_in_quant,
                                          .num_tokens = M_logits,
                                          .eps = cfg.rms_norm_eps,
                                          .ws = &rt.hc_ws,
                                          .lin_ws = &rt.lin_ws},
                                         stream));

  if (use_draft_lowbit && M_logits == 1 &&
      rt.weights.lm_head_draft.is_valid()) {
    EDGENG_TRY(qops_.launch_draft_lm_head_gemv(
        rt.sub_in_quant, rt.lm_logits, rt.weights.lm_head_draft, stream));
  } else {
    EDGENG_TRY(kops_.launch_linear(rt.sub_in_quant, rt.lm_logits, nullptr,
                                   M_logits, rt.weights.lm_head, &rt.lin_ws,
                                   stream));
  }

  EDGENG_TRY(kernels::tp2_local_topk(
      rt.lm_logits, nullptr, rt.weights.vocab_start, M_logits,
      rt.weights.vocab_local, rt.local_pkts, rt.topk_ws, stream));

  EDGENG_TRY(exchange_topk_packets(rt, M_logits, stream));

  kernels::Tp2MtpSampleOptions sopts;
  sopts.d_temperature = rt.d_temperatures;
  sopts.d_top_p = rt.d_top_p;
  sopts.d_top_k = rt.d_top_k;
  sopts.rand_u_resample = rt.d_rand_u_res + rand_u_offset;
  if (num_draft_k > 0 && rt.dflash2.active) {
    sopts.draft_cand_ids = rt.dflash2.ws.cand_ids;
    sopts.draft_q_rows = rt.dflash2.ws.q_rows;
    sopts.draft_top_k = rt.dflash2.cfg.selector_top_k;
  }
  return kernels::tp2_merge_and_mtp_sample(
      rt.pkt_rank0, rt.pkt_rank1,
      (num_draft_k > 0) ? rt.d_draft_tokens : nullptr,
      (num_draft_k > 0) ? rt.d_draft_probs : nullptr,
      rt.d_rand_u + rand_u_offset, num_draft_k, temperature, cfg.eos_token_id,
      rt.d_accepted_tokens, rt.d_num_accept, rt.d_stop_flag, sopts, stream);
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_mtp_kv_only(
    RankRt &rt, const __nv_bfloat16 *embed_in, const __nv_bfloat16 *hc_in,
    int32_t mtp_kv_before, int32_t T, const Qwen4Config &cfg,
    cudaStream_t stream, const int32_t *d_kv_ptr, const int32_t *d_valid_accept,
    int32_t pos_stride, int32_t pos_offset) {
  const auto &mw = rt.weights.mtp;
  const int32_t hq_l = rt.attn_cfg.num_q_heads;
  const int32_t hkv_l = rt.attn_cfg.num_kv_heads;
  const int32_t D = cfg.head_dim;
  const int32_t q_off = 0;
  const int32_t k_off = 2 * hq_l * D;
  const int32_t v_off = (2 * hq_l + hkv_l) * D;

  EDGENG_TRY(run_mtp_pre_attn(rt, embed_in, hc_in, T, /*write_alpha_inj=*/false,
                              cfg, stream));
  EDGENG_TRY(kops_.launch_linear(rt.sub_in_quant, rt.proj_buf, nullptr, T,
                                 mw.attn.qgkv_proj, &rt.lin_ws, stream));
  EDGENG_TRY(
      qops_.launch_qknorm_mrope_kv_append({.q_in = rt.proj_buf + q_off,
                                           .k_in = rt.proj_buf + k_off,
                                           .v_in = rt.proj_buf + v_off,
                                           .q_norm_w = mw.attn.q_norm_w,
                                           .k_norm_w = mw.attn.k_norm_w,
                                           .pos_ids = rt.d_pos_ids,
                                           .slot_mapping = rt.d_slot_mapping,
                                           .q_quant_out = rt.q_quant,
                                           .q_scales_out = rt.q_sc,
                                           .kv = &rt.mtp_kv.kv,
                                           .num_tokens = T,
                                           .cfg = &rt.attn_cfg,
                                           .kv_only = true,
                                           .d_valid_accept = d_valid_accept,
                                           .pos_stride = pos_stride,
                                           .pos_offset = pos_offset},
                                          stream));
  return qops_.launch_indexer_prep(
      {.x = rt.sub_in_quant,
       .index_qk_proj = &mw.attn.index_qk_proj,
       .qk_scratch = rt.idx_qk_scratch,
       .lin_ws = &rt.lin_ws,
       .prep = {.q_ln_w = mw.attn.idx_q_ln_w,
                .k_ln_w = mw.attn.idx_k_ln_w,
                .pos_ids = rt.d_pos_ids,
                .kv_len_before = mtp_kv_before,
                .num_tokens = T,
                .eps = cfg.rms_norm_eps,
                .rope_theta = cfg.rope_theta,
                .mrope_sec0 = cfg.mrope_section[0],
                .mrope_sec1 = cfg.mrope_section[1],
                .mrope_sec2 = cfg.mrope_section[2],
                .q_idx_quant = rt.q_idx_quant,
                .q_idx_scales = rt.q_idx_sc,
                .k_raw_cache = rt.mtp_kv.k_raw_ring,
                .k_pos_cache = rt.mtp_kv.k_pos_ring,
                .k_comp_quant = rt.mtp_kv.k_comp,
                .k_comp_scale = rt.mtp_kv.k_comp_scale,
                .d_kv_len_before = d_kv_ptr,
                .page_table = rt.page_table,
                .kv_only = true,
                .d_valid_accept = d_valid_accept,
                .pos_stride = pos_stride,
                .pos_offset = pos_offset}},
      stream);
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_mtp_draft_step_on_stream(
    RankRt &rt, const __nv_bfloat16 *embed_in, const __nv_bfloat16 *hc_in,
    int32_t mtp_kv_before, float temperature, int32_t draft_prob_slot,
    const Qwen4Config &cfg, cudaStream_t s, const DevKvBucket *dev_bkt) {
  const auto &mw = rt.weights.mtp;
  EDGENG_TRY(run_mtp_pre_attn(rt, embed_in, hc_in, 1, /*write_alpha_inj=*/true,
                              cfg, s));
  EDGENG_TRY(run_full_attn_sublayer(rt, mw.attn, rt.mtp_kv,
                                    static_cast<int32_t>(rt.attn_kv.size()),
                                    mtp_kv_before, 1, cfg, s, dev_bkt));
  EDGENG_TRY(run_mtp_mlp_and_moe(rt, 1, cfg, s));
  EDGENG_TRY(run_lm_head_and_sample(
      rt, mw.final_mixer, rt.mtp_hc, 1, 0, temperature, /*use_draft_i4=*/true,
      cfg, s, /*rand_u_offset=*/std::max(0, draft_prob_slot)));
  if (draft_prob_slot >= 0) {
    extract_draft_prob_kernel<<<1, 32, 0, s>>>(
        rt.pkt_rank0, rt.pkt_rank1, rt.d_accepted_tokens, temperature,
        rt.d_temperatures, rt.d_top_p, rt.d_top_k,
        rt.d_draft_probs + draft_prob_slot);
    EDGENG_CUDA_CHECK(cudaGetLastError());
  }
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_mtp_layer(
    RankRt &rt, const __nv_bfloat16 *embed_in, const __nv_bfloat16 *hc_in,
    int32_t mtp_kv_before, int32_t T, bool do_sample, float temperature,
    int32_t draft_prob_slot, bool use_graph, const Qwen4Config &cfg,
    const DevKvBucket *dev_bkt) {
  cudaStream_t stream = rt.stream.get();
  const auto &mw = rt.weights.mtp;

  auto run_mtp_pre = [&](cudaStream_t s) -> Status {
    return run_mtp_pre_attn(rt, embed_in, hc_in, T, /*write_alpha_inj=*/true,
                            cfg, s);
  };

  auto run_mtp_tail = [&](cudaStream_t s) -> Status {
    EDGENG_TRY(run_mtp_mlp_and_moe(rt, T, cfg, s));
    if (do_sample) {
      EDGENG_TRY(run_lm_head_and_sample(rt, mw.final_mixer, rt.mtp_hc, 1, 0,
                                        temperature, /*use_draft_i4=*/true, cfg,
                                        s));
      if (draft_prob_slot >= 0) {
        extract_draft_prob_kernel<<<1, 32, 0, s>>>(
            rt.pkt_rank0, rt.pkt_rank1, rt.d_accepted_tokens, temperature,
            rt.d_temperatures, rt.d_top_p, rt.d_top_k,
            rt.d_draft_probs + draft_prob_slot);
        EDGENG_CUDA_CHECK(cudaGetLastError());
      }
    }
    return Status::ok();
  };

  // Whole-Step Single CUDA Graph for B=1 MTP Draft (Pre + FullAttn + Tail),
  // serving both greedy and T>0 via device-side (d_temperatures, d_top_p,
  // d_top_k)!
  const int32_t mtp_attn_layer_idx = static_cast<int32_t>(rt.attn_kv.size());
  if (use_graph && dev_bkt != nullptr && dev_bkt->active && T == 1 &&
      do_sample) {
    const uint32_t vid =
        static_cast<uint32_t>(dev_bkt->bucket_key |
                              (((hc_in == rt.last_hc) ? 0 : 1) << 12) |
                              ((std::max(0, draft_prob_slot) & 7) << 13)) |
        (rt.active_has_host_pages ? (1u << 31) : 0u);
    const GraphKey gk =
        make_graph_key(StepKind::MtpDraft, Qwen4GraphTag::MtpSingleWhole, 1, 1,
                       rt.active_slot_id, vid);
    return rt.graph_pool.launch_or_capture(
        gk, stream, [&](cudaStream_t cap_s) -> Status {
          EDGENG_TRY(run_mtp_pre(cap_s));
          EDGENG_TRY(run_full_attn_sublayer(rt, mw.attn, rt.mtp_kv,
                                            mtp_attn_layer_idx, mtp_kv_before,
                                            T, cfg, cap_s, dev_bkt));
          return run_mtp_tail(cap_s);
        });
  }

  if (use_graph && T == 1 && do_sample) {
    const uint32_t vid = static_cast<uint32_t>(((hc_in == rt.last_hc) ? 0 : 1) |
                                               (rt.active_slot_id << 4));
    const GraphKey gk = make_graph_key(
        StepKind::MtpDraft, Qwen4GraphTag::MtpSinglePre, 1, 1, 0, vid);
    EDGENG_TRY(rt.graph_pool.launch_or_capture(gk, stream, run_mtp_pre));
  } else {
    EDGENG_TRY(run_mtp_pre(stream));
  }

  EDGENG_TRY(run_full_attn_sublayer(rt, mw.attn, rt.mtp_kv, mtp_attn_layer_idx,
                                    mtp_kv_before, T, cfg, stream, nullptr));

  if (use_graph && T == 1 && do_sample) {
    const GraphKey gk =
        make_graph_key(StepKind::MtpDraft, Qwen4GraphTag::MtpSingleTail, 1, 1,
                       std::max(0, draft_prob_slot));
    return rt.graph_pool.launch_or_capture(gk, stream, run_mtp_tail);
  }
  return run_mtp_tail(stream);
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_fast_commit_on_rank(
    RankRt &rt, int32_t verify_W, const Qwen4Config &cfg, cudaStream_t stream) {
  // 1. Layer 1 PLE conv state commit.
  if (host_tables.has_ple()) {
    EDGENG_TRY(launch_qwen4_ple_commit_conv_state(
        rt.ple_ws.gv_normed, rt.ple_conv_state, rt.d_num_accept, verify_W,
        stream));
  }

  // 2. All 30 GDN layers: commit conv_state + commit FP32 delta-rule state!
  kernels::GdnConfig commit_cfg = rt.gdn_cfg;
  commit_cfg.qkv_row_stride =
      (2 * commit_cfg.num_k_heads + commit_cfg.num_v_heads) *
      commit_cfg.head_dim;
  commit_cfg.force_fp32_verify = false;

  const int32_t num_gdn = static_cast<int32_t>(rt.gdn_states.size());
  for (int32_t i = 0; i < num_gdn; ++i) {
    const auto &vb = rt.gdn_verify_buf[static_cast<size_t>(i)];
    EDGENG_TRY(kops_.gdn_commit_conv_state(
        vb.qkv_raw, rt.gdn_convs[static_cast<size_t>(i)], rt.d_num_accept,
        commit_cfg, stream));

    kernels::GdnWorkspace cws{};
    cws.q_f32 = vb.q_f32;
    cws.k_f32 = vb.k_f32;
    cws.v_f32 = vb.v_f32;
    cws.alpha_f32 = vb.alpha_f32;
    cws.beta_f32 = vb.beta_f32;
    cws.o_f32 = rt.gdn_ws.o_f32;
    EDGENG_TRY(kops_.gdn_recurrence(
        cws, rt.gdn_states[static_cast<size_t>(i)], verify_W, rt.d_num_accept,
        /*write_state=*/true, /*write_output=*/false, commit_cfg, stream));
  }

  // 3. Select `last_hc = hc_verify[*d_num_accept - 1]` on device.
  return launch_qwen4_select_row(rt.hc_verify, rt.last_hc, rt.d_num_accept, 0,
                                 cfg.hc_hidden_size(), stream);
}

// ============================================================================
// Multi-Slot Batched Execution Helpers (B = 2..4, total tokens T <= 8)
// ============================================================================

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_full_attn_sublayer_batch(
    RankRt &rt, const Qwen4FullAttnLayerWeights<KernelsT> &aw,
    const int32_t *slot_ids, const int32_t *kv_lens_before,
    const int32_t *tok_counts, int32_t B, int32_t T, bool is_mtp_layer,
    int32_t attn_idx, const Qwen4Config &cfg, cudaStream_t stream,
    const DevKvBucket *dev_bkt) {
  const int32_t hq_l = rt.attn_cfg.num_q_heads;
  const int32_t hkv_l = rt.attn_cfg.num_kv_heads;
  const int32_t D = cfg.head_dim;
  const int32_t H = cfg.hidden_size;
  const int32_t qgkv_dim = rt.attn_cfg.q_row_stride;
  const int32_t q_off = 0;
  const int32_t gate_off = hq_l * D;
  const int32_t k_off = 2 * hq_l * D;
  const int32_t v_off = (2 * hq_l + hkv_l) * D;
  const bool use_dev = (dev_bkt != nullptr && dev_bkt->active);

  // 1. Batched quantized Q/Gate/K/V AND Indexer Q/K projections across ALL T!
  EDGENG_TRY(kops_.launch_linear(rt.sub_in_quant, rt.proj_buf, nullptr, T,
                                 aw.qgkv_proj, &rt.lin_ws, stream));
  EDGENG_TRY(kops_.launch_linear(rt.sub_in_quant, rt.idx_qk_scratch, nullptr, T,
                                 aw.index_qk_proj, &rt.lin_ws, stream));

  // 2. Check if all B slots share uniform W and uniform dense/sparse regime.
  bool uniform_w = (B > 0 && tok_counts[0] > 0);
  const int32_t w0 = uniform_w ? tok_counts[0] : 0;
  bool all_sparse = true;
  bool all_dense = true;
  int32_t max_total_kv = 0;
  for (int32_t b = 0; b < B; ++b) {
    if (tok_counts[b] != w0)
      uniform_w = false;
    const int32_t tkv = kv_lens_before[b] + tok_counts[b];
    max_total_kv = std::max(max_total_kv, tkv);
    const bool sp =
        use_dev ? dev_bkt->is_sparse[b] : (tkv > cfg.indexer_budget);
    all_sparse = all_sparse && sp;
    all_dense = all_dense && !sp;
  }

  if (uniform_w && (all_sparse || all_dense)) {
    SparseAttnBatchDesc bdesc{};
    bdesc.batch_size = B;
    bdesc.score_row_stride = rt.attn_ws.max_comp_blocks;
    for (int32_t b = 0; b < B; ++b) {
      const int32_t tok_off = b * w0;
      auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
      auto &cache =
          is_mtp_layer ? sl.mtp_kv : sl.attn_kv[static_cast<size_t>(attn_idx)];
      const int32_t kv_before = kv_lens_before[b];
      const int32_t *d_kv_b = use_dev ? (rt.d_kv_lens + b) : nullptr;
      const __nv_bfloat16 *p_b =
          rt.proj_buf + static_cast<size_t>(tok_off) * qgkv_dim;
      const int32_t *pos_b = rt.d_pos_ids + static_cast<size_t>(tok_off) * 3;
      const int32_t *slot_b = rt.d_slot_mapping + tok_off;
      auto *q_quant_b = rt.q_quant + static_cast<size_t>(tok_off) * hq_l * D;
      auto *q_sc_b = rt.q_sc + static_cast<size_t>(tok_off) * hq_l;
      auto *q_idx_b = rt.q_idx_quant + static_cast<size_t>(tok_off) * 4 * 128;
      auto *q_idx_sc_b = rt.q_idx_sc + static_cast<size_t>(tok_off) * 4;

      EDGENG_TRY(qops_.launch_qknorm_mrope_kv_append({.q_in = p_b + q_off,
                                                      .k_in = p_b + k_off,
                                                      .v_in = p_b + v_off,
                                                      .q_norm_w = aw.q_norm_w,
                                                      .k_norm_w = aw.k_norm_w,
                                                      .pos_ids = pos_b,
                                                      .slot_mapping = slot_b,
                                                      .q_quant_out = q_quant_b,
                                                      .q_scales_out = q_sc_b,
                                                      .kv = &cache.kv,
                                                      .num_tokens = w0,
                                                      .cfg = &rt.attn_cfg},
                                                     stream));

      EDGENG_TRY(qops_.launch_indexer_prep_from_proj(
          {.qk_proj_bf16 =
               rt.idx_qk_scratch + static_cast<size_t>(tok_off) * 640,
           .q_ln_w = aw.idx_q_ln_w,
           .k_ln_w = aw.idx_k_ln_w,
           .pos_ids = pos_b,
           .kv_len_before = kv_before,
           .num_tokens = w0,
           .eps = cfg.rms_norm_eps,
           .rope_theta = cfg.rope_theta,
           .mrope_sec0 = cfg.mrope_section[0],
           .mrope_sec1 = cfg.mrope_section[1],
           .mrope_sec2 = cfg.mrope_section[2],
           .q_idx_quant = q_idx_b,
           .q_idx_scales = q_idx_sc_b,
           .k_raw_cache = cache.k_raw_ring,
           .k_pos_cache = cache.k_pos_ring,
           .k_comp_quant = cache.k_comp,
           .k_comp_scale = cache.k_comp_scale,
           .d_kv_len_before = d_kv_b,
           .page_table = sl.d_page_table},
          stream));

      bdesc.page_tables[b] = sl.d_page_table;
      bdesc.kv_lens[b] = kv_before + w0;
      bdesc.num_comp_blocks[b] = (kv_before + w0 + 3) / 4;
    }

    auto &sl0 = rt.slots[static_cast<size_t>(slot_ids[0])];
    auto &cache0 =
        is_mtp_layer ? sl0.mtp_kv : sl0.attn_kv[static_cast<size_t>(attn_idx)];
    const int32_t host_layer_idx =
        is_mtp_layer ? static_cast<int32_t>(rt.attn_kv.size()) : attn_idx;
    bool any_host = false;
    for (int32_t b = 0; b < B; ++b) {
      any_host =
          any_host || rt.slots[static_cast<size_t>(slot_ids[b])].has_host_pages;
    }
    typename Qwen4T::PagedKvCache kv_view0 = cache0.kv;
    if (any_host && host_layer_idx >= 0 &&
        host_layer_idx < static_cast<int32_t>(rt.host_kv_uva_ptrs.size()) &&
        rt.host_kv_uva_ptrs[static_cast<size_t>(host_layer_idx)] != nullptr &&
        rt.host_kv_page_stride > 0) {
      kv_view0.host_kv_uva =
          rt.host_kv_uva_ptrs[static_cast<size_t>(host_layer_idx)];
      kv_view0.host_page_stride = rt.host_kv_page_stride;
    }
    const int32_t *d_kv_all = use_dev ? rt.d_kv_lens : nullptr;
    if (all_dense) {
      const int32_t kv_arg = use_dev ? dev_bkt->dense_kv_bucket : max_total_kv;
      EDGENG_TRY(
          qops_.launch_kv_flash_decode_batch({.q_quant = rt.q_quant,
                                              .q_scales = rt.q_sc,
                                              .q_gate = rt.proj_buf + gate_off,
                                              .kv = &kv_view0,
                                              .batch = &bdesc,
                                              .kv_len_bucket = kv_arg,
                                              .tokens_per_slot = w0,
                                              .out_bf16 = rt.attn_out_bf16,
                                              .out_quant = rt.attn_out_quant,
                                              .ws = &rt.attn_ws,
                                              .cfg = &rt.attn_cfg,
                                              .d_kv_lens_before = d_kv_all},
                                             stream));
    } else {
      const int32_t num_comp_bucket =
          use_dev ? dev_bkt->sparse_comp_bucket : ((max_total_kv + 3) / 4);
      const int32_t kv_arg =
          use_dev ? (dev_bkt->sparse_comp_bucket * 4) : max_total_kv;
      const int32_t top_k_blocks = cfg.indexer_budget / 4;
      const int32_t local_keep = 32;
      typename Qwen4T::IdxTopKBatchArgs idx_args;
      idx_args.q_idx_quant = rt.q_idx_quant;
      idx_args.q_idx_scales = rt.q_idx_sc;
      idx_args.k_comp_quant = cache0.k_comp;
      idx_args.k_comp_scale = cache0.k_comp_scale;
      idx_args.tokens_per_slot = w0;
      idx_args.max_comp_blocks_bucket = num_comp_bucket;
      idx_args.top_k_blocks = top_k_blocks;
      idx_args.local_keep_blocks = local_keep;
      idx_args.batch = &bdesc;
      idx_args.ws = &rt.attn_ws;
      idx_args.cfg = &rt.attn_cfg;
      idx_args.d_kv_lens_before = d_kv_all;
      idx_args.gpu_kv_pages = cache0.kv.num_pages;
      if (rt.rank == 0 && rt.enable_sparse_hot_promotion && any_host &&
          rt.max_logical_pages > 0) {
        idx_args.page_hit_capacity = rt.max_logical_pages;
        for (int32_t b = 0; b < B; ++b) {
          auto &sl_b = rt.slots[static_cast<size_t>(slot_ids[b])];
          if (sl_b.has_host_pages) {
            idx_args.page_hit_counts[b] = sl_b.d_page_hit_counts;
          }
        }
      }
      EDGENG_TRY(qops_.launch_indexer_topk_blocks_batch(idx_args, stream));
      EDGENG_TRY(qops_.launch_kv_flash_decode_batch(
          {.q_quant = rt.q_quant,
           .q_scales = rt.q_sc,
           .q_gate = rt.proj_buf + gate_off,
           .kv = &kv_view0,
           .batch = &bdesc,
           .kv_len_bucket = kv_arg,
           .selected_blocks = rt.attn_ws.selected_blocks,
           .num_selected_blocks = top_k_blocks,
           .tokens_per_slot = w0,
           .out_bf16 = rt.attn_out_bf16,
           .out_quant = rt.attn_out_quant,
           .ws = &rt.attn_ws,
           .cfg = &rt.attn_cfg,
           .d_kv_lens_before = d_kv_all},
          stream));
    }
  } else {
    // Fallback per-sequence loop (mixed dense/sparse or variable tok_counts).
    int32_t tok_off = 0;
    for (int32_t b = 0; b < B; ++b) {
      const int32_t w_b = tok_counts[b];
      if (w_b <= 0)
        continue;
      auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
      auto &cache =
          is_mtp_layer ? sl.mtp_kv : sl.attn_kv[static_cast<size_t>(attn_idx)];
      const int32_t kv_before = kv_lens_before[b];
      const int32_t *d_kv_b = use_dev ? (rt.d_kv_lens + b) : nullptr;
      const __nv_bfloat16 *p_b =
          rt.proj_buf + static_cast<size_t>(tok_off) * qgkv_dim;
      const int32_t *pos_b = rt.d_pos_ids + static_cast<size_t>(tok_off) * 3;
      const int32_t *slot_b = rt.d_slot_mapping + tok_off;
      auto *q_quant_b = rt.q_quant + static_cast<size_t>(tok_off) * hq_l * D;
      auto *q_sc_b = rt.q_sc + static_cast<size_t>(tok_off) * hq_l;

      EDGENG_TRY(qops_.launch_qknorm_mrope_kv_append({.q_in = p_b + q_off,
                                                      .k_in = p_b + k_off,
                                                      .v_in = p_b + v_off,
                                                      .q_norm_w = aw.q_norm_w,
                                                      .k_norm_w = aw.k_norm_w,
                                                      .pos_ids = pos_b,
                                                      .slot_mapping = slot_b,
                                                      .q_quant_out = q_quant_b,
                                                      .q_scales_out = q_sc_b,
                                                      .kv = &cache.kv,
                                                      .num_tokens = w_b,
                                                      .cfg = &rt.attn_cfg},
                                                     stream));

      EDGENG_TRY(qops_.launch_indexer_prep_from_proj(
          {.qk_proj_bf16 =
               rt.idx_qk_scratch + static_cast<size_t>(tok_off) * 640,
           .q_ln_w = aw.idx_q_ln_w,
           .k_ln_w = aw.idx_k_ln_w,
           .pos_ids = pos_b,
           .kv_len_before = kv_before,
           .num_tokens = w_b,
           .eps = cfg.rms_norm_eps,
           .rope_theta = cfg.rope_theta,
           .mrope_sec0 = cfg.mrope_section[0],
           .mrope_sec1 = cfg.mrope_section[1],
           .mrope_sec2 = cfg.mrope_section[2],
           .q_idx_quant = rt.q_idx_quant,
           .q_idx_scales = rt.q_idx_sc,
           .k_raw_cache = cache.k_raw_ring,
           .k_pos_cache = cache.k_pos_ring,
           .k_comp_quant = cache.k_comp,
           .k_comp_scale = cache.k_comp_scale,
           .d_kv_len_before = d_kv_b,
           .page_table = sl.d_page_table},
          stream));

      const int32_t total_kv = kv_before + w_b;
      const int32_t host_layer_idx =
          is_mtp_layer ? static_cast<int32_t>(rt.attn_kv.size()) : attn_idx;
      typename Qwen4T::PagedKvCache kv_view = cache.kv;
      if (sl.has_host_pages && host_layer_idx >= 0 &&
          host_layer_idx < static_cast<int32_t>(rt.host_kv_uva_ptrs.size()) &&
          rt.host_kv_uva_ptrs[static_cast<size_t>(host_layer_idx)] != nullptr &&
          rt.host_kv_page_stride > 0) {
        kv_view.host_kv_uva =
            rt.host_kv_uva_ptrs[static_cast<size_t>(host_layer_idx)];
        kv_view.host_page_stride = rt.host_kv_page_stride;
      }
      __nv_bfloat16 *ao_bf =
          rt.attn_out_bf16 + static_cast<size_t>(tok_off) * H;
      auto ao_quant = kops_.slice_act_rows(rt.attn_out_quant, tok_off, H);
      const bool slot_sparse =
          use_dev ? dev_bkt->is_sparse[b] : (total_kv > cfg.indexer_budget);
      if (!slot_sparse) {
        const int32_t kv_arg = use_dev ? dev_bkt->dense_kv_bucket : total_kv;
        EDGENG_TRY(qops_.launch_kv_flash_decode({.q_quant = q_quant_b,
                                                 .q_scales = q_sc_b,
                                                 .q_gate = p_b + gate_off,
                                                 .kv = &kv_view,
                                                 .page_table = sl.d_page_table,
                                                 .kv_len = kv_arg,
                                                 .num_tokens = w_b,
                                                 .out_bf16 = ao_bf,
                                                 .out_quant = ao_quant,
                                                 .ws = &rt.attn_ws,
                                                 .cfg = &rt.attn_cfg,
                                                 .d_kv_len_before = d_kv_b},
                                                stream));
      } else {
        const int32_t num_comp_blocks =
            use_dev ? dev_bkt->sparse_comp_bucket : ((total_kv + 3) / 4);
        const int32_t kv_arg =
            use_dev ? (dev_bkt->sparse_comp_bucket * 4) : total_kv;
        const int32_t top_k_blocks = cfg.indexer_budget / 4;
        const int32_t local_keep = 32;
        const bool shared = (w_b > 1);
        const bool track_b =
            (rt.rank == 0 && rt.enable_sparse_hot_promotion &&
             sl.has_host_pages && sl.d_page_hit_counts != nullptr &&
             rt.max_logical_pages > 0);
        EDGENG_TRY(qops_.launch_indexer_topk_blocks(
            {.q_idx_quant = rt.q_idx_quant,
             .q_idx_scales = rt.q_idx_sc,
             .k_comp_quant = cache.k_comp,
             .k_comp_scale = cache.k_comp_scale,
             .num_tokens = w_b,
             .num_comp_blocks = num_comp_blocks,
             .top_k_blocks = top_k_blocks,
             .local_keep_blocks = local_keep,
             .ws = &rt.attn_ws,
             .cfg = &rt.attn_cfg,
             .shared_across_tokens = shared,
             .d_kv_len_before = d_kv_b,
             .page_table = sl.d_page_table,
             .gpu_kv_pages = cache.kv.num_pages,
             .page_hit_counts = track_b ? sl.d_page_hit_counts : nullptr,
             .page_hit_capacity = track_b ? rt.max_logical_pages : 0},
            stream));
        EDGENG_TRY(qops_.launch_kv_flash_decode(
            {.q_quant = q_quant_b,
             .q_scales = q_sc_b,
             .q_gate = p_b + gate_off,
             .kv = &kv_view,
             .page_table = sl.d_page_table,
             .kv_len = kv_arg,
             .selected_blocks = rt.attn_ws.selected_blocks,
             .num_selected_blocks = top_k_blocks,
             .num_tokens = w_b,
             .out_bf16 = ao_bf,
             .out_quant = ao_quant,
             .ws = &rt.attn_ws,
             .cfg = &rt.attn_cfg,
             .shared_selected_blocks = shared,
             .d_kv_len_before = d_kv_b},
            stream));
      }
      tok_off += w_b;
    }
  }

  // 3. Batched o_proj + component-scoped boundary transition across ALL T!
  return run_sublayer_out_proj(rt, aw.o_proj, T, H, rt.shard.attn_out_op,
                               rt.attn_comm, rt.shard.attn_tp_rank, stream);
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_gdn_sublayer_batch(
    RankRt &rt, const Qwen4GdnLayerWeights<KernelsT> &gw, int32_t gdn_idx,
    const int32_t *slot_ids, int32_t B, int32_t W, bool update_state,
    bool force_fp32_verify, const Qwen4Config &cfg, cudaStream_t stream) {
  kernels::GdnConfig gcfg = rt.gdn_cfg;
  gcfg.force_fp32_verify = force_fp32_verify;
  const int32_t T = B * W;
  const int32_t dk_l = gcfg.num_k_heads * gcfg.head_dim;
  const int32_t dv_l = gcfg.num_v_heads * gcfg.head_dim;
  const int32_t dqkv_l = 2 * dk_l + dv_l;
  const int32_t z_off = dqkv_l;
  const int32_t a_off = dqkv_l + dv_l;
  const int32_t b_off = a_off + gcfg.num_v_heads;

  // 1. Batched quantized QKVZAB projection across ALL T = B*W tokens!
  EDGENG_TRY(kops_.launch_linear(rt.sub_in_quant, rt.proj_buf, nullptr, T,
                                 gw.qkvzab_proj, &rt.lin_ws, stream));

  // 2. Batched causal conv (with fused qkv_raw save) + batched delta-rule
  //    recurrence across ALL B slots in TWO launches instead of 3*B launches!
  kernels::GdnBatchSlots gslots;
  gslots.batch_size = B;
  for (int32_t b = 0; b < B; ++b) {
    auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
    gslots.conv_state[b] = sl.gdn_convs[static_cast<size_t>(gdn_idx)];
    gslots.state_s[b] = sl.gdn_states[static_cast<size_t>(gdn_idx)];
    gslots.o_f32[b] = rt.gdn_ws.o_f32 + static_cast<size_t>(b) * W * dv_l;
    if (!update_state) {
      auto &vb = sl.gdn_verify_buf[static_cast<size_t>(gdn_idx)];
      gslots.qkv_raw_save[b] = vb.qkv_raw;
      gslots.q_f32[b] = vb.q_f32;
      gslots.k_f32[b] = vb.k_f32;
      gslots.v_f32[b] = vb.v_f32;
      gslots.alpha_f32[b] = vb.alpha_f32;
      gslots.beta_f32[b] = vb.beta_f32;
    } else {
      gslots.qkv_raw_save[b] = nullptr;
      gslots.q_f32[b] = rt.gdn_ws.q_f32 + static_cast<size_t>(b) * W * dk_l;
      gslots.k_f32[b] = rt.gdn_ws.k_f32 + static_cast<size_t>(b) * W * dk_l;
      gslots.v_f32[b] = rt.gdn_ws.v_f32 + static_cast<size_t>(b) * W * dv_l;
      gslots.alpha_f32[b] =
          rt.gdn_ws.alpha_f32 + static_cast<size_t>(b) * W * gcfg.num_v_heads;
      gslots.beta_f32[b] =
          rt.gdn_ws.beta_f32 + static_cast<size_t>(b) * W * gcfg.num_v_heads;
    }
  }
  EDGENG_TRY(kops_.gdn_conv_l2norm_gates_batch(
      rt.proj_buf, rt.proj_buf + a_off, rt.proj_buf + b_off, gslots,
      gw.conv1d_w, nullptr, gw.A_log, gw.dt_bias, W, nullptr, update_state,
      gcfg, stream));

  EDGENG_TRY(kops_.gdn_recurrence_batch(gslots, W, nullptr, update_state, true,
                                        gcfg, stream));

  // 3. Batched RMSNorm*Sigmoid(z) + quant + out_proj + AllReduce!
  EDGENG_TRY(kops_.gdn_rmsnorm_gated_quant(rt.gdn_ws.o_f32, rt.proj_buf + z_off,
                                           gw.norm_w, &rt.attn_out_quant,
                                           nullptr, T, gcfg, stream));

  return run_sublayer_out_proj(rt, gw.out_proj, T, cfg.hidden_size,
                               rt.shard.gdn_out_op, rt.gdn_comm,
                               rt.shard.gdn_tp_rank, stream);
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_main_layer_range_batch(
    RankRt &rt, int32_t l_begin, int32_t l_end, const int32_t *slot_ids,
    const int32_t *kv_lens_before, const int32_t *tok_counts, int32_t B,
    int32_t W, bool update_state, bool force_fp32_verify,
    bool &pending_mlp_inject, const Qwen4Config &cfg, cudaStream_t stream,
    const DevKvBucket *dev_bkt) {
  const int32_t T = B * W;
  const int32_t H = cfg.hidden_size;
  const int32_t hc_dim = cfg.hc_hidden_size();
  for (int32_t l = l_begin; l < l_end; ++l) {
    const auto &lw = rt.weights.layers[static_cast<size_t>(l)];

    if (lw.ple.present) {
      if (pending_mlp_inject) {
        EDGENG_TRY(launch_mhc_post_inject(rt.x_hc, rt.sub_out_reduced, nullptr,
                                          rt.shared_out, rt.shared_gate_logit,
                                          rt.alpha_inj, T, H, stream));
        pending_mlp_inject = false;
      }
      for (int32_t b = 0; b < B; ++b) {
        auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
        Qwen4PleWorkspace<KernelsT> pws = rt.ple_ws;
        pws.gv_normed =
            rt.ple_ws.gv_normed + static_cast<size_t>(b) * W * hc_dim;
        EDGENG_TRY(launch_qwen4_ple_layer(
            kops_,
            Qwen4PleLayerArgs<KernelsT>{
                .x_hc = rt.x_hc + static_cast<size_t>(b) * W * hc_dim,
                .ple_emb_bf16 = rt.ple_emb_dev + static_cast<size_t>(b) * W * H,
                .key_proj = &lw.ple.key_proj,
                .value_proj = &lw.ple.value_proj,
                .norm_key_w = lw.ple.norm_key_w,
                .norm_query_w = lw.ple.norm_query_w,
                .norm_conv_w = lw.ple.norm_conv_w,
                .conv1d_w = lw.ple.conv1d_w,
                .ple_conv_state = sl.ple_conv_state,
                .num_tokens = W,
                .eps = cfg.rms_norm_eps,
                .update_conv_state = update_state,
                .ws = &pws,
                .lin_ws = &rt.lin_ws},
            stream));
      }
    }

    EDGENG_TRY(run_layer_attn_gated_residual(rt, lw.attn_hc, pending_mlp_inject,
                                             T, cfg, stream));
    pending_mlp_inject = false;
    EDGENG_TRY(maybe_capture_dflash2_tap(rt, l, T, cfg, stream));

    if (lw.type == LayerType::LinearAttention) {
      EDGENG_TRY(run_gdn_sublayer_batch(rt, lw.gdn, lw.gdn_idx, slot_ids, B, W,
                                        update_state, force_fp32_verify, cfg,
                                        stream));
    } else {
      EDGENG_TRY(run_full_attn_sublayer_batch(
          rt, lw.attn, slot_ids, kv_lens_before, tok_counts, B, T,
          /*is_mtp_layer=*/false, lw.attn_idx, cfg, stream, dev_bkt));
    }

    EDGENG_TRY(
        run_layer_mlp_gated_residual(rt, rt.x_hc, lw.mlp_hc, T, cfg, stream));
    EDGENG_TRY(run_nvfp4_moe_and_shared(rt, lw, T, cfg, stream));
    pending_mlp_inject = true;
  }
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_main_40_layers_batch(
    RankRt &rt, const int32_t *slot_ids, const int32_t *kv_lens_before,
    int32_t B, int32_t W, bool update_state, const Qwen4EngineConfig &ecfg,
    const Qwen4Config &cfg) {
  cudaStream_t stream = rt.stream.get();
  const int32_t T = B * W;
  const int32_t H = cfg.hidden_size;
  std::array<int32_t, kMaxBatchSlots> tok_counts{};
  int32_t slot_mask = 0;
  for (int32_t b = 0; b < B; ++b) {
    tok_counts[static_cast<size_t>(b)] = W;
    slot_mask |= ((slot_ids[b] & 3) << (2 * b));
  }

  EDGENG_TRY(launch_qwen4_init_hc(rt.embed_dev, rt.x_hc, T, H, stream));

  const bool use_graph = ecfg.use_cuda_graph && (T <= kMaxExchangeTokens);
  bool pending_mlp_inject = false;
  const int32_t n_layers = cfg.num_hidden_layers;

  int32_t l = 0;
  while (l < n_layers) {
    if (cfg.layer_types[static_cast<size_t>(l)] == LayerType::FullAttention) {
      const auto &lw = rt.weights.layers[static_cast<size_t>(l)];
      EDGENG_TRY(run_layer_attn_gated_residual(
          rt, lw.attn_hc, pending_mlp_inject, T, cfg, stream));
      pending_mlp_inject = false;
      EDGENG_TRY(maybe_capture_dflash2_tap(rt, l, T, cfg, stream));

      EDGENG_TRY(run_full_attn_sublayer_batch(
          rt, lw.attn, slot_ids, kv_lens_before, tok_counts.data(), B, T,
          /*is_mtp_layer=*/false, lw.attn_idx, cfg, stream));

      auto run_moe_half = [&](cudaStream_t s) -> Status {
        return run_layer_moe_half(rt, lw, l, n_layers, T, cfg, s);
      };
      if (use_graph) {
        const GraphKey gk = make_graph_key(StepKind::DecodeVerify,
                                           Qwen4GraphTag::MoeHalf, 1, T, l);
        EDGENG_TRY(rt.graph_pool.launch_or_capture(gk, stream, run_moe_half));
      } else {
        EDGENG_TRY(run_moe_half(stream));
      }
      pending_mlp_inject = (l != n_layers - 1);
      ++l;
    } else {
      int32_t r = l;
      while (r < n_layers && cfg.layer_types[static_cast<size_t>(r)] ==
                                 LayerType::LinearAttention) {
        ++r;
      }
      if (use_graph) {
        const uint32_t vid = static_cast<uint32_t>(
            slot_mask | ((B & 7) << 8) | (pending_mlp_inject ? (1 << 11) : 0) |
            (ecfg.force_fp32_gdn_verify ? (1 << 12) : 0));
        const GraphKey gk = make_graph_key(
            update_state ? StepKind::DecodeVerify : StepKind::MtpDraft,
            Qwen4GraphTag::BatchGdnSegment, B, T, l, vid);
        const bool init_pending = pending_mlp_inject;
        EDGENG_TRY(rt.graph_pool.launch_or_capture(
            gk, stream, [&](cudaStream_t cap_s) -> Status {
              bool p_flag = init_pending;
              return run_main_layer_range_batch(
                  rt, l, r, slot_ids, kv_lens_before, tok_counts.data(), B, W,
                  update_state, ecfg.force_fp32_gdn_verify, p_flag, cfg, cap_s);
            }));
        pending_mlp_inject = true;
      } else {
        EDGENG_TRY(run_main_layer_range_batch(
            rt, l, r, slot_ids, kv_lens_before, tok_counts.data(), B, W,
            update_state, ecfg.force_fp32_gdn_verify, pending_mlp_inject, cfg,
            stream));
      }
      l = r;
    }
  }
  if (pending_mlp_inject) {
    EDGENG_TRY(launch_mhc_post_inject(rt.x_hc, rt.sub_out_reduced, nullptr,
                                      rt.shared_out, rt.shared_gate_logit,
                                      rt.alpha_inj, T, H, stream));
  }
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_mtp_layer_batch(
    RankRt &rt, const __nv_bfloat16 *embed_in, const __nv_bfloat16 *hc_in,
    const int32_t *slot_ids, const int32_t *mtp_kv_before,
    const int32_t *tok_counts, int32_t B, int32_t T, bool do_sample,
    const float *temps, int32_t draft_step, int32_t K_total, bool use_graph,
    const Qwen4Config &cfg, const DevKvBucket *dev_bkt) {
  cudaStream_t stream = rt.stream.get();
  const auto &mw = rt.weights.mtp;
  const int32_t hc_dim = cfg.hc_hidden_size();

  int32_t slot_mask = 0;
  bool any_host = false;
  for (int32_t b = 0; b < B; ++b) {
    slot_mask |= ((slot_ids[b] & 3) << (2 * b));
    any_host =
        any_host || rt.slots[static_cast<size_t>(slot_ids[b])].has_host_pages;
  }

  auto run_pre = [&](cudaStream_t s) -> Status {
    return run_mtp_pre_attn(rt, embed_in, hc_in, T, /*write_alpha_inj=*/true,
                            cfg, s);
  };

  auto run_tail = [&](cudaStream_t s) -> Status {
    EDGENG_TRY(run_mtp_mlp_and_moe(rt, T, cfg, s));
    if (do_sample) {
      return run_mtp_batch_sample(rt, slot_ids, B, temps, draft_step, K_total,
                                  /*rand_u_step_stride=*/0, cfg, s);
    }
    return Status::ok();
  };

  // Whole-Step Single CUDA Graph for Batched MTP Draft (Pack+Pre+Attn+Tail),
  // serving both greedy and T>0 via device-side sampling buffers!
  if (use_graph && dev_bkt != nullptr && dev_bkt->active && do_sample) {
    const GraphKey gk = make_graph_key(
        StepKind::MtpDraft, Qwen4GraphTag::BatchMtpWhole, B, T,
        ((K_total & 7) << 3) | (draft_step & 7),
        static_cast<uint32_t>(slot_mask | (dev_bkt->bucket_key << 8)) |
            (any_host ? (1u << 31) : 0u));
    return rt.graph_pool.launch_or_capture(
        gk, stream, [&](cudaStream_t cap_s) -> Status {
          for (int32_t b = 0; b < B; ++b) {
            const auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
            const __nv_bfloat16 *src =
                (draft_step == 0) ? sl.last_hc : sl.mtp_hc_save;
            EDGENG_CUDA_CHECK(cudaMemcpyAsync(
                rt.batch_hc_in + static_cast<size_t>(b) * hc_dim, src,
                static_cast<size_t>(hc_dim) * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, cap_s));
          }
          EDGENG_TRY(run_pre(cap_s));
          EDGENG_TRY(run_full_attn_sublayer_batch(
              rt, mw.attn, slot_ids, mtp_kv_before, tok_counts, B, T,
              /*is_mtp_layer=*/true, 0, cfg, cap_s, dev_bkt));
          return run_tail(cap_s);
        });
  }

  if (do_sample) {
    for (int32_t b = 0; b < B; ++b) {
      const auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
      const __nv_bfloat16 *src =
          (draft_step == 0) ? sl.last_hc : sl.mtp_hc_save;
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.batch_hc_in + static_cast<size_t>(b) * hc_dim, src,
                          static_cast<size_t>(hc_dim) * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToDevice, stream));
    }
  }

  if (use_graph && do_sample) {
    const GraphKey gk =
        make_graph_key(StepKind::MtpDraft, Qwen4GraphTag::BatchMtpPre, B, T);
    EDGENG_TRY(rt.graph_pool.launch_or_capture(gk, stream, run_pre));
  } else {
    EDGENG_TRY(run_pre(stream));
  }

  EDGENG_TRY(run_full_attn_sublayer_batch(
      rt, mw.attn, slot_ids, mtp_kv_before, tok_counts, B, T,
      /*is_mtp_layer=*/true, 0, cfg, stream, nullptr));

  if (use_graph && do_sample) {
    const uint32_t vid = static_cast<uint32_t>(
        slot_mask | ((draft_step & 7) << 8) | ((K_total & 7) << 11));
    const GraphKey gk = make_graph_key(
        StepKind::MtpDraft, Qwen4GraphTag::BatchMtpTail, B, T, 0, vid);
    return rt.graph_pool.launch_or_capture(gk, stream, run_tail);
  }
  return run_tail(stream);
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_mtp_kv_only_batch(
    RankRt &rt, const __nv_bfloat16 *embed_in, const __nv_bfloat16 *hc_in,
    const int32_t *slot_ids, const int32_t *kv_lens_before, int32_t B,
    int32_t K, int32_t W, const Qwen4Config &cfg, cudaStream_t stream,
    const int32_t *d_kv_lens, const int32_t *d_valid_accept,
    int32_t pos_offset) {
  const int32_t T = B * K;
  if (T <= 0)
    return Status::ok();
  const auto &mw = rt.weights.mtp;
  const int32_t hq_l = rt.attn_cfg.num_q_heads;
  const int32_t hkv_l = rt.attn_cfg.num_kv_heads;
  const int32_t D = cfg.head_dim;
  const int32_t qgkv_dim = rt.attn_cfg.q_row_stride;
  const int32_t q_off = 0;
  const int32_t k_off = 2 * hq_l * D;
  const int32_t v_off = (2 * hq_l + hkv_l) * D;

  EDGENG_TRY(run_mtp_pre_attn(rt, embed_in, hc_in, T, /*write_alpha_inj=*/false,
                              cfg, stream));
  EDGENG_TRY(kops_.launch_linear(rt.sub_in_quant, rt.proj_buf, nullptr, T,
                                 mw.attn.qgkv_proj, &rt.lin_ws, stream));
  EDGENG_TRY(kops_.launch_linear(rt.sub_in_quant, rt.idx_qk_scratch, nullptr, T,
                                 mw.attn.index_qk_proj, &rt.lin_ws, stream));

  for (int32_t b = 0; b < B; ++b) {
    auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
    const __nv_bfloat16 *p_b =
        rt.proj_buf + static_cast<size_t>(b * K) * qgkv_dim;
    const int32_t *pos_b = rt.d_pos_ids + static_cast<size_t>(b * W) * 3;
    const int32_t *slot_b = rt.d_slot_mapping + b * W;
    const int32_t *d_kv_b = (d_kv_lens != nullptr) ? (d_kv_lens + b) : nullptr;
    const int32_t *d_acc_b =
        (d_valid_accept != nullptr) ? (d_valid_accept + b) : nullptr;

    EDGENG_TRY(
        qops_.launch_qknorm_mrope_kv_append({.q_in = p_b + q_off,
                                             .k_in = p_b + k_off,
                                             .v_in = p_b + v_off,
                                             .q_norm_w = mw.attn.q_norm_w,
                                             .k_norm_w = mw.attn.k_norm_w,
                                             .pos_ids = pos_b,
                                             .slot_mapping = slot_b,
                                             .q_quant_out = rt.q_quant,
                                             .q_scales_out = rt.q_sc,
                                             .kv = &sl.mtp_kv.kv,
                                             .num_tokens = K,
                                             .cfg = &rt.attn_cfg,
                                             .kv_only = true,
                                             .d_valid_accept = d_acc_b,
                                             .pos_stride = W,
                                             .pos_offset = pos_offset},
                                            stream));
    EDGENG_TRY(qops_.launch_indexer_prep_from_proj(
        {.qk_proj_bf16 = rt.idx_qk_scratch + static_cast<size_t>(b * K) * 640,
         .q_ln_w = mw.attn.idx_q_ln_w,
         .k_ln_w = mw.attn.idx_k_ln_w,
         .pos_ids = pos_b,
         .kv_len_before = kv_lens_before[b],
         .num_tokens = K,
         .eps = cfg.rms_norm_eps,
         .rope_theta = cfg.rope_theta,
         .mrope_sec0 = cfg.mrope_section[0],
         .mrope_sec1 = cfg.mrope_section[1],
         .mrope_sec2 = cfg.mrope_section[2],
         .q_idx_quant = rt.q_idx_quant,
         .q_idx_scales = rt.q_idx_sc,
         .k_raw_cache = sl.mtp_kv.k_raw_ring,
         .k_pos_cache = sl.mtp_kv.k_pos_ring,
         .k_comp_quant = sl.mtp_kv.k_comp,
         .k_comp_scale = sl.mtp_kv.k_comp_scale,
         .d_kv_len_before = d_kv_b,
         .page_table = sl.d_page_table,
         .kv_only = true,
         .d_valid_accept = d_acc_b,
         .pos_stride = W,
         .pos_offset = pos_offset},
        stream));
  }
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_mtp_draft_step_batch_on_stream(
    RankRt &rt, const __nv_bfloat16 *embed_in, const int32_t *slot_ids,
    const int32_t *mtp_kv_before, const int32_t *tok_counts, int32_t B,
    const float *temps, int32_t draft_step, int32_t K_total,
    const Qwen4Config &cfg, cudaStream_t s, const DevKvBucket *dev_bkt) {
  const auto &mw = rt.weights.mtp;
  const int32_t hc_dim = cfg.hc_hidden_size();

  for (int32_t b = 0; b < B; ++b) {
    const auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
    const __nv_bfloat16 *src = (draft_step == 0) ? sl.last_hc : sl.mtp_hc_save;
    EDGENG_CUDA_CHECK(
        cudaMemcpyAsync(rt.batch_hc_in + static_cast<size_t>(b) * hc_dim, src,
                        static_cast<size_t>(hc_dim) * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, s));
  }
  EDGENG_TRY(run_mtp_pre_attn(rt, embed_in, rt.batch_hc_in, B,
                              /*write_alpha_inj=*/true, cfg, s));
  EDGENG_TRY(run_full_attn_sublayer_batch(
      rt, mw.attn, slot_ids, mtp_kv_before, tok_counts, B, B,
      /*is_mtp_layer=*/true, 0, cfg, s, dev_bkt));
  EDGENG_TRY(run_mtp_mlp_and_moe(rt, B, cfg, s));
  return run_mtp_batch_sample(rt, slot_ids, B, temps, draft_step, K_total,
                              /*rand_u_step_stride=*/B, cfg, s);
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_fast_commit_batch(
    RankRt &rt, const int32_t *slot_ids, int32_t B, int32_t verify_W,
    const Qwen4Config &cfg, cudaStream_t stream) {
  const int32_t hc_dim = cfg.hc_hidden_size();

  if (host_tables.has_ple()) {
    for (int32_t b = 0; b < B; ++b) {
      auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
      EDGENG_TRY(launch_qwen4_ple_commit_conv_state(
          rt.ple_ws.gv_normed + static_cast<size_t>(b) * verify_W * hc_dim,
          sl.ple_conv_state, rt.d_num_accept + b, verify_W, stream));
    }
  }

  kernels::GdnConfig commit_cfg = rt.gdn_cfg;
  commit_cfg.qkv_row_stride =
      (2 * commit_cfg.num_k_heads + commit_cfg.num_v_heads) *
      commit_cfg.head_dim;
  commit_cfg.force_fp32_verify = false;

  const int32_t num_gdn = static_cast<int32_t>(rt.slots[0].gdn_states.size());
  for (int32_t i = 0; i < num_gdn; ++i) {
    kernels::GdnBatchSlots gslots;
    gslots.batch_size = B;
    for (int32_t b = 0; b < B; ++b) {
      auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
      const auto &vb = sl.gdn_verify_buf[static_cast<size_t>(i)];
      gslots.conv_state[b] = sl.gdn_convs[static_cast<size_t>(i)];
      gslots.qkv_raw_save[b] = vb.qkv_raw;
      gslots.state_s[b] = sl.gdn_states[static_cast<size_t>(i)];
      gslots.q_f32[b] = vb.q_f32;
      gslots.k_f32[b] = vb.k_f32;
      gslots.v_f32[b] = vb.v_f32;
      gslots.alpha_f32[b] = vb.alpha_f32;
      gslots.beta_f32[b] = vb.beta_f32;
      gslots.o_f32[b] = rt.gdn_ws.o_f32;
    }
    EDGENG_TRY(kops_.gdn_commit_conv_state_batch(gslots, rt.d_num_accept,
                                                 commit_cfg, stream));
    EDGENG_TRY(kops_.gdn_recurrence_batch(gslots, verify_W, rt.d_num_accept,
                                          /*write_state=*/true,
                                          /*write_output=*/false, commit_cfg,
                                          stream));
  }

  for (int32_t b = 0; b < B; ++b) {
    auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
    EDGENG_TRY(launch_qwen4_select_row(
        rt.hc_verify + static_cast<size_t>(b) * verify_W * hc_dim, sl.last_hc,
        rt.d_num_accept + b, 0, hc_dim, stream));
  }
  return Status::ok();
}

#define EDGENG_INST_QWEN4_FORWARD(KernelsT, Qwen4T)                            \
  template Status                                                              \
  Qwen4EngineImpl<KernelsT, Qwen4T>::maybe_capture_dflash2_tap(                \
      RankRuntime<KernelsT, Qwen4T> &, int32_t, int32_t, const Qwen4Config &,  \
      cudaStream_t);                                                           \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_sublayer_out_proj(    \
      RankRuntime<KernelsT, Qwen4T> &,                                         \
      const typename KernelsT::LinearWeight &, int32_t, int32_t, TransitionOp, \
      const CommGroup *, int32_t, cudaStream_t);                               \
  template Status                                                              \
  Qwen4EngineImpl<KernelsT, Qwen4T>::run_layer_attn_gated_residual(            \
      RankRuntime<KernelsT, Qwen4T> &,                                         \
      const Qwen4GatedResidualWeights<KernelsT> &, bool, int32_t,              \
      const Qwen4Config &, cudaStream_t);                                      \
  template Status                                                              \
  Qwen4EngineImpl<KernelsT, Qwen4T>::run_layer_mlp_gated_residual(             \
      RankRuntime<KernelsT, Qwen4T> &, __nv_bfloat16 *,                        \
      const Qwen4GatedResidualWeights<KernelsT> &, int32_t,                    \
      const Qwen4Config &, cudaStream_t);                                      \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_layer_moe_half(       \
      RankRuntime<KernelsT, Qwen4T> &,                                         \
      const Qwen4DecoderLayerWeights<KernelsT> &, int32_t, int32_t, int32_t,   \
      const Qwen4Config &, cudaStream_t);                                      \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_mtp_pre_attn(         \
      RankRuntime<KernelsT, Qwen4T> &, const __nv_bfloat16 *,                  \
      const __nv_bfloat16 *, int32_t, bool, const Qwen4Config &,               \
      cudaStream_t);                                                           \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_mtp_mlp_and_moe(      \
      RankRuntime<KernelsT, Qwen4T> &, int32_t, const Qwen4Config &,           \
      cudaStream_t);                                                           \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_mtp_batch_sample(     \
      RankRuntime<KernelsT, Qwen4T> &, const int32_t *, int32_t,               \
      const float *, int32_t, int32_t, int32_t, const Qwen4Config &,           \
      cudaStream_t);                                                           \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_full_attn_sublayer(   \
      RankRuntime<KernelsT, Qwen4T> &,                                         \
      const Qwen4FullAttnLayerWeights<KernelsT> &,                             \
      FullAttnCacheSlot<Qwen4T> &, int32_t, int32_t, int32_t,                  \
      const Qwen4Config &, cudaStream_t,                                       \
      const Qwen4DualGpuEngine::Impl::DevKvBucket *);                          \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_gdn_sublayer(         \
      RankRuntime<KernelsT, Qwen4T> &, const Qwen4GdnLayerWeights<KernelsT> &, \
      int32_t, int32_t, bool, bool, const Qwen4Config &, cudaStream_t);        \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_nvfp4_moe_and_shared( \
      RankRuntime<KernelsT, Qwen4T> &,                                         \
      const Qwen4DecoderLayerWeights<KernelsT> &, int32_t,                     \
      const Qwen4Config &, cudaStream_t);                                      \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_main_layer_range(     \
      RankRuntime<KernelsT, Qwen4T> &, int32_t, int32_t, int32_t, int32_t,     \
      bool, bool, bool &, const Qwen4Config &, cudaStream_t,                   \
      const Qwen4DualGpuEngine::Impl::DevKvBucket *,                           \
      const LayerRestoreEvents *);                                             \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_main_40_layers(       \
      RankRuntime<KernelsT, Qwen4T> &, int32_t, int32_t, bool,                 \
      const Qwen4EngineConfig &, const Qwen4Config &,                          \
      const LayerRestoreEvents *);                                             \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_lm_head_and_sample(   \
      RankRuntime<KernelsT, Qwen4T> &,                                         \
      const Qwen4GatedResidualWeights<KernelsT> &, __nv_bfloat16 *, int32_t,   \
      int32_t, float, bool, const Qwen4Config &, cudaStream_t, int32_t);       \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_mtp_kv_only(          \
      RankRuntime<KernelsT, Qwen4T> &, const __nv_bfloat16 *,                  \
      const __nv_bfloat16 *, int32_t, int32_t, const Qwen4Config &,            \
      cudaStream_t, const int32_t *, const int32_t *, int32_t, int32_t);       \
  template Status                                                              \
  Qwen4EngineImpl<KernelsT, Qwen4T>::run_mtp_draft_step_on_stream(             \
      RankRuntime<KernelsT, Qwen4T> &, const __nv_bfloat16 *,                  \
      const __nv_bfloat16 *, int32_t, float, int32_t, const Qwen4Config &,     \
      cudaStream_t, const Qwen4DualGpuEngine::Impl::DevKvBucket *);            \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_mtp_layer(            \
      RankRuntime<KernelsT, Qwen4T> &, const __nv_bfloat16 *,                  \
      const __nv_bfloat16 *, int32_t, int32_t, bool, float, int32_t, bool,     \
      const Qwen4Config &, const Qwen4DualGpuEngine::Impl::DevKvBucket *);     \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_fast_commit_on_rank(  \
      RankRuntime<KernelsT, Qwen4T> &, int32_t, const Qwen4Config &,           \
      cudaStream_t);                                                           \
  template Status                                                              \
  Qwen4EngineImpl<KernelsT, Qwen4T>::run_full_attn_sublayer_batch(             \
      RankRuntime<KernelsT, Qwen4T> &,                                         \
      const Qwen4FullAttnLayerWeights<KernelsT> &, const int32_t *,            \
      const int32_t *, const int32_t *, int32_t, int32_t, bool, int32_t,       \
      const Qwen4Config &, cudaStream_t,                                       \
      const Qwen4DualGpuEngine::Impl::DevKvBucket *);                          \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_gdn_sublayer_batch(   \
      RankRuntime<KernelsT, Qwen4T> &, const Qwen4GdnLayerWeights<KernelsT> &, \
      int32_t, const int32_t *, int32_t, int32_t, bool, bool,                  \
      const Qwen4Config &, cudaStream_t);                                      \
  template Status                                                              \
  Qwen4EngineImpl<KernelsT, Qwen4T>::run_main_layer_range_batch(               \
      RankRuntime<KernelsT, Qwen4T> &, int32_t, int32_t, const int32_t *,      \
      const int32_t *, const int32_t *, int32_t, int32_t, bool, bool, bool &,  \
      const Qwen4Config &, cudaStream_t,                                       \
      const Qwen4DualGpuEngine::Impl::DevKvBucket *);                          \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_main_40_layers_batch( \
      RankRuntime<KernelsT, Qwen4T> &, const int32_t *, const int32_t *,       \
      int32_t, int32_t, bool, const Qwen4EngineConfig &, const Qwen4Config &); \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_mtp_layer_batch(      \
      RankRuntime<KernelsT, Qwen4T> &, const __nv_bfloat16 *,                  \
      const __nv_bfloat16 *, const int32_t *, const int32_t *,                 \
      const int32_t *, int32_t, int32_t, bool, const float *, int32_t,         \
      int32_t, bool, const Qwen4Config &,                                      \
      const Qwen4DualGpuEngine::Impl::DevKvBucket *);                          \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_mtp_kv_only_batch(    \
      RankRuntime<KernelsT, Qwen4T> &, const __nv_bfloat16 *,                  \
      const __nv_bfloat16 *, const int32_t *, const int32_t *, int32_t,        \
      int32_t, int32_t, const Qwen4Config &, cudaStream_t, const int32_t *,    \
      const int32_t *, int32_t);                                               \
  template Status                                                              \
  Qwen4EngineImpl<KernelsT, Qwen4T>::run_mtp_draft_step_batch_on_stream(       \
      RankRuntime<KernelsT, Qwen4T> &, const __nv_bfloat16 *, const int32_t *, \
      const int32_t *, const int32_t *, int32_t, const float *, int32_t,       \
      int32_t, const Qwen4Config &, cudaStream_t,                              \
      const Qwen4DualGpuEngine::Impl::DevKvBucket *);                          \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::run_fast_commit_batch(    \
      RankRuntime<KernelsT, Qwen4T> &, const int32_t *, int32_t, int32_t,      \
      const Qwen4Config &, cudaStream_t);

EDGENG_FOR_EACH_QWEN4_ARCH(EDGENG_INST_QWEN4_FORWARD)
#undef EDGENG_INST_QWEN4_FORWARD

} // namespace edgeng::models::qwen4_moe
