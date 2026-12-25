#include "runner_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace edgeng::models::qwen3_5 {

namespace {

template <typename KernelsT>
Status run_mlp_block(const KernelsT &kops, const typename KernelsT::QuantAct &x,
                     __nv_bfloat16 *out_bf16, __nv_bfloat16 *inter_bf16,
                     const typename KernelsT::QuantAct &inter_quant,
                     __nv_bfloat16 *gate_up_bf16, int32_t M,
                     const Qwen35MlpWeights<KernelsT> &mlp,
                     const kernels::Nvfp4LinearWorkspace &nvfp4_ws,
                     const kernels::LinearWorkspace &lin_ws,
                     cudaStream_t stream) {
  if (mlp.is_nvfp4) {
    return kops.launch_nvfp4_swiglu_mlp(x, inter_quant, out_bf16, M,
                                        mlp.nvfp4_gate_up, mlp.nvfp4_down,
                                        &nvfp4_ws, stream);
  }
  const int32_t inter = mlp.linear_down.in_features;
  EDGENG_TRY(kops.launch_linear(x, gate_up_bf16, nullptr, M, mlp.linear_gate_up,
                                &lin_ws, stream));
  EDGENG_TRY(launch_swiglu_bf16(gate_up_bf16, inter_bf16, M, inter, stream));
  EDGENG_TRY(kops.quantize_act(inter_bf16, inter_quant, M, inter, stream));
  return kops.launch_linear(inter_quant, out_bf16, nullptr, M, mlp.linear_down,
                            &lin_ws, stream);
}

kernels::PagedAttnConfig make_paged_attn_cfg(const Qwen35Config &cfg,
                                             int32_t hq_l, int32_t hkv_l) {
  const int32_t D = cfg.head_dim;
  const int32_t q_mult = cfg.attn_output_gate ? 2 : 1;
  kernels::PagedAttnConfig acfg{};
  acfg.num_q_heads = hq_l;
  acfg.num_kv_heads = hkv_l;
  acfg.head_dim = D;
  acfg.rotary_dim = cfg.rotary_dim();
  acfg.mrope_section[0] = cfg.mrope_section[0];
  acfg.mrope_section[1] = cfg.mrope_section[1];
  acfg.mrope_section[2] = cfg.mrope_section[2];
  acfg.rope_theta = cfg.rope_theta;
  acfg.rms_norm_eps = cfg.rms_norm_eps;
  acfg.rms_weight_offset = cfg.rms_weight_offset;
  acfg.softmax_scale = 1.0f / std::sqrt(static_cast<float>(D));
  acfg.q_row_stride = (q_mult * hq_l + 2 * hkv_l) * D;
  acfg.kv_row_stride = acfg.q_row_stride;
  acfg.gate_row_stride = acfg.q_row_stride;
  return acfg;
}

} // namespace

template <typename KernelsT>
Status Qwen35EngineImpl<KernelsT>::forward_layers_prefill_rank(
    int32_t rank, int32_t slot_id, int32_t kv_len_before, int32_t pos_base,
    const int32_t *d_pos_ids_3xT, int32_t num_tokens, cudaStream_t stream,
    const Qwen35LayerRestoreEvents *layer_wait) {
  auto &rs = ranks_[static_cast<size_t>(rank)];
  auto &sl = rs.slots[static_cast<size_t>(slot_id)];
  const int32_t H = cfg_.hidden_size;
  const int32_t D = cfg_.head_dim;
  const int32_t dk_l = rs.shard.gdn_k_head_count * cfg_.linear_key_head_dim;
  const int32_t dv_l = rs.shard.gdn_v_head_count * cfg_.linear_value_head_dim;
  const int32_t hv_l = rs.shard.gdn_v_head_count;
  const int32_t hq_l = rs.shard.attn_q_head_count;
  const int32_t hkv_l = rs.shard.attn_kv_head_count;
  const int32_t q_mult = cfg_.attn_output_gate ? 2 : 1;

  kernels::GdnConfig gcfg{};
  gcfg.num_k_heads = rs.shard.gdn_k_head_count;
  gcfg.num_v_heads = rs.shard.gdn_v_head_count;
  gcfg.head_dim = cfg_.linear_key_head_dim;
  gcfg.conv_kernel_size = cfg_.linear_conv_kernel_dim;
  gcfg.rms_norm_eps = cfg_.rms_norm_eps;
  gcfg.output_gate_sigmoid = cfg_.output_gate_sigmoid;
  gcfg.qkv_row_stride = 2 * dk_l + 2 * dv_l + 2 * hv_l;
  gcfg.z_row_stride = gcfg.qkv_row_stride;
  gcfg.ab_row_stride = gcfg.qkv_row_stride;

  const kernels::PagedAttnConfig acfg = make_paged_attn_cfg(cfg_, hq_l, hkv_l);

  for (int32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
    const auto &lw = rs.weights.layers[static_cast<size_t>(l)];

    // 1. Pre-Attention RMSNorm (0-centered 1+w) + Quantize
    EDGENG_TRY(kops_.rmsnorm_quant(rs.d_hidden, nullptr, lw.input_ln_w,
                                   rs.act_h, num_tokens, H, cfg_.rms_norm_eps,
                                   cfg_.rms_weight_offset, stream));

    if (lw.type == LayerType::LinearAttention) {
      const int32_t g_idx = lw.gdn_idx;
      EDGENG_TRY(kops_.launch_linear(rs.act_h, rs.d_proj_out, nullptr,
                                     num_tokens, lw.gdn.qkvzab_proj,
                                     &rs.linear_ws, stream));
      const __nv_bfloat16 *qkv_p = rs.d_proj_out;
      const __nv_bfloat16 *z_p = rs.d_proj_out + (2 * dk_l + dv_l);
      const __nv_bfloat16 *a_p = rs.d_proj_out + (2 * dk_l + 2 * dv_l);
      const __nv_bfloat16 *b_p = rs.d_proj_out + (2 * dk_l + 2 * dv_l + hv_l);

      if (layer_wait != nullptr && layer_wait->active &&
          g_idx < layer_wait->num_gdn_layers &&
          layer_wait->gdn_ready[static_cast<size_t>(g_idx)] != nullptr) {
        EDGENG_CUDA_CHECK(cudaStreamWaitEvent(
            stream, layer_wait->gdn_ready[static_cast<size_t>(g_idx)], 0));
      }

      EDGENG_TRY(kops_.gdn_conv_l2norm_gates(
          qkv_p, a_p, b_p, sl.gdn_conv[g_idx], lw.gdn.conv1d_w, nullptr,
          lw.gdn.A_log, lw.gdn.dt_bias, rs.gdn_ws, num_tokens, nullptr, true,
          gcfg, stream));
      EDGENG_TRY(kops_.gdn_recurrence(rs.gdn_ws, sl.gdn_s[g_idx], num_tokens,
                                      nullptr, true, true, gcfg, stream));
      EDGENG_TRY(kops_.gdn_rmsnorm_gated_quant(
          rs.gdn_ws.o_f32, z_p, lw.gdn.norm_w, &rs.act_gdn_out, nullptr,
          num_tokens, gcfg, stream));
      EDGENG_TRY(kops_.launch_linear(rs.act_gdn_out, rs.d_sub_out, nullptr,
                                     num_tokens, lw.gdn.out_proj, &rs.linear_ws,
                                     stream));
    } else {
      const int32_t a_idx = lw.attn_idx;
      EDGENG_TRY(kops_.launch_linear(rs.act_h, rs.d_proj_out, nullptr,
                                     num_tokens, lw.attn.qgkv_proj,
                                     &rs.linear_ws, stream));
      const __nv_bfloat16 *q_p = rs.d_proj_out;
      const __nv_bfloat16 *g_p =
          cfg_.attn_output_gate ? (rs.d_proj_out + hq_l * D) : nullptr;
      const __nv_bfloat16 *k_p = rs.d_proj_out + q_mult * hq_l * D;
      const __nv_bfloat16 *v_p = rs.d_proj_out + (q_mult * hq_l + hkv_l) * D;

      if (layer_wait != nullptr && layer_wait->active &&
          a_idx < layer_wait->num_kv_layers &&
          layer_wait->kv_ready[static_cast<size_t>(a_idx)] != nullptr) {
        EDGENG_CUDA_CHECK(cudaStreamWaitEvent(
            stream, layer_wait->kv_ready[static_cast<size_t>(a_idx)], 0));
      }

      kernels::PagedAttnWriteArgs<KernelTraitsT> wa{};
      wa.q_in = q_p;
      wa.k_in = k_p;
      wa.v_in = v_p;
      wa.q_norm_w = lw.attn.q_norm_w;
      wa.k_norm_w = lw.attn.k_norm_w;
      wa.pos_ids = d_pos_ids_3xT;
      wa.pos_stride = (d_pos_ids_3xT != nullptr) ? num_tokens : 0;
      wa.pos_base = pos_base;
      wa.page_table = sl.d_page_table;
      wa.kv_len_before = kv_len_before;
      wa.q_quant_out = rs.d_q_quant;
      wa.q_scales_out = rs.d_q_scales;
      wa.kv = &rs.kv_layers[static_cast<size_t>(a_idx)];
      wa.num_tokens = num_tokens;
      wa.cfg = &acfg;
      EDGENG_TRY(kops_.paged_attn_write_kv_rope(wa, stream));

      kernels::PagedAttnForwardArgs<KernelTraitsT> fa{};
      fa.q_quant = rs.d_q_quant;
      fa.q_scales = rs.d_q_scales;
      fa.gate_bf16 = g_p;
      fa.kv = &rs.kv_layers[static_cast<size_t>(a_idx)];
      fa.page_table = sl.d_page_table;
      fa.kv_len_total = kv_len_before + num_tokens;
      fa.num_q_tokens = num_tokens;
      fa.out_bf16 = rs.d_attn_out;
      fa.out_quant = &rs.act_attn_out;
      fa.cfg = &acfg;
      EDGENG_TRY(kops_.paged_attn_prefill(fa, stream));

      EDGENG_TRY(kops_.launch_linear(rs.act_attn_out, rs.d_sub_out, nullptr,
                                     num_tokens, lw.attn.o_proj, &rs.linear_ws,
                                     stream));
    }

    // AllReduce + residual add into rs.d_hidden
    if (world_size_ > 1) {
      const size_t elems = static_cast<size_t>(num_tokens) * H;
      EDGENG_TRY(comm_->all_reduce_add(rs.d_sub_out, rs.d_hidden, rs.d_hidden,
                                       elems, DType::BF16, rank, stream));
    } else {
      EDGENG_TRY(launch_residual_add_bf16(rs.d_hidden, rs.d_sub_out, num_tokens,
                                          H, stream));
    }

    // 2. Post-Attention RMSNorm (1+w) + Dense NVFP4 SwiGLU MLP
    EDGENG_TRY(kops_.rmsnorm_quant(rs.d_hidden, nullptr, lw.post_attn_ln_w,
                                   rs.act_h, num_tokens, H, cfg_.rms_norm_eps,
                                   cfg_.rms_weight_offset, stream));
    EDGENG_TRY(run_mlp_block(kops_, rs.act_h, rs.d_sub_out, rs.d_mlp_inter,
                             rs.act_mlp_inter, rs.d_proj_out, num_tokens,
                             lw.mlp, rs.nvfp4_ws, rs.linear_ws, stream));

    if (world_size_ > 1) {
      const size_t elems = static_cast<size_t>(num_tokens) * H;
      EDGENG_TRY(comm_->all_reduce_add(rs.d_sub_out, rs.d_hidden, rs.d_hidden,
                                       elems, DType::BF16, rank, stream));
    } else {
      EDGENG_TRY(launch_residual_add_bf16(rs.d_hidden, rs.d_sub_out, num_tokens,
                                          H, stream));
    }
  }
  return Status::ok();
}

template <typename KernelsT>
Status Qwen35EngineImpl<KernelsT>::forward_layers_decode_rank(
    int32_t rank, const int32_t *slot_ids, int32_t batch_size,
    int32_t tokens_per_slot, bool read_only_gdn, cudaStream_t stream) {
  auto &rs = ranks_[static_cast<size_t>(rank)];
  const int32_t total_tokens = batch_size * tokens_per_slot;
  const int32_t H = cfg_.hidden_size;
  const int32_t D = cfg_.head_dim;
  const int32_t dk_l = rs.shard.gdn_k_head_count * cfg_.linear_key_head_dim;
  const int32_t dv_l = rs.shard.gdn_v_head_count * cfg_.linear_value_head_dim;
  const int32_t hv_l = rs.shard.gdn_v_head_count;
  const int32_t hq_l = rs.shard.attn_q_head_count;
  const int32_t hkv_l = rs.shard.attn_kv_head_count;
  const int32_t q_mult = cfg_.attn_output_gate ? 2 : 1;

  kernels::GdnConfig gcfg{};
  gcfg.num_k_heads = rs.shard.gdn_k_head_count;
  gcfg.num_v_heads = rs.shard.gdn_v_head_count;
  gcfg.head_dim = cfg_.linear_key_head_dim;
  gcfg.conv_kernel_size = cfg_.linear_conv_kernel_dim;
  gcfg.rms_norm_eps = cfg_.rms_norm_eps;
  gcfg.output_gate_sigmoid = cfg_.output_gate_sigmoid;
  gcfg.force_fp32_verify = eng_cfg_.force_fp32_gdn_verify;
  gcfg.qkv_row_stride = 2 * dk_l + 2 * dv_l + 2 * hv_l;
  gcfg.z_row_stride = gcfg.qkv_row_stride;
  gcfg.ab_row_stride = gcfg.qkv_row_stride;

  const kernels::PagedAttnConfig acfg = make_paged_attn_cfg(cfg_, hq_l, hkv_l);

  kernels::PagedAttnBatchDesc bdesc{};
  bdesc.batch_size = batch_size;
  bdesc.d_kv_lens_before = rs.d_kv_lens_before;
  bdesc.d_pos_bases = rs.d_pos_bases;
  for (int32_t b = 0; b < batch_size; ++b) {
    bdesc.page_tables[b] =
        rs.slots[static_cast<size_t>(slot_ids[b])].d_page_table;
  }

  auto ar_add_and_norm_quant = [&](const __nv_bfloat16 *send_buf,
                                   __nv_bfloat16 *residual_inout,
                                   const __nv_bfloat16 *next_norm_w) -> Status {
    if (world_size_ > 1) {
      bool fused = false;
      EDGENG_TRY(comm_->all_reduce_add_rmsnorm_quant(
          send_buf, residual_inout, residual_inout, next_norm_w, rs.act_h.data,
          rs.act_h.scales, total_tokens, H, DType::BF16,
          KernelTraitsT::kActQuantDType, cfg_.rms_norm_eps,
          cfg_.rms_weight_offset, rank, stream, fused));
      if (fused) {
        return Status::ok();
      }
      const size_t elems = static_cast<size_t>(total_tokens) * H;
      EDGENG_TRY(comm_->all_reduce_add(send_buf, residual_inout, residual_inout,
                                       elems, DType::BF16, rank, stream));
      return kops_.rmsnorm_quant(residual_inout, nullptr, next_norm_w, rs.act_h,
                                 total_tokens, H, cfg_.rms_norm_eps,
                                 cfg_.rms_weight_offset, stream);
    }
    return kops_.rmsnorm_quant(send_buf, residual_inout, next_norm_w, rs.act_h,
                               total_tokens, H, cfg_.rms_norm_eps,
                               cfg_.rms_weight_offset, stream);
  };

  if (cfg_.num_hidden_layers > 0) {
    EDGENG_TRY(kops_.rmsnorm_quant(
        rs.d_hidden, nullptr, rs.weights.layers[0].input_ln_w, rs.act_h,
        total_tokens, H, cfg_.rms_norm_eps, cfg_.rms_weight_offset, stream));
  }

  for (int32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
    const auto &lw = rs.weights.layers[static_cast<size_t>(l)];

    if (lw.type == LayerType::LinearAttention) {
      const int32_t g_idx = lw.gdn_idx;
      EDGENG_TRY(kops_.launch_linear(rs.act_h, rs.d_proj_out, nullptr,
                                     total_tokens, lw.gdn.qkvzab_proj,
                                     &rs.linear_ws, stream));
      const __nv_bfloat16 *qkv_p = rs.d_proj_out;
      const __nv_bfloat16 *z_p = rs.d_proj_out + (2 * dk_l + dv_l);
      const __nv_bfloat16 *a_p = rs.d_proj_out + (2 * dk_l + 2 * dv_l);
      const __nv_bfloat16 *b_p = rs.d_proj_out + (2 * dk_l + 2 * dv_l + hv_l);

      if (batch_size == 1 && !read_only_gdn) {
        auto &sl = rs.slots[static_cast<size_t>(slot_ids[0])];
        EDGENG_TRY(kops_.gdn_conv_l2norm_gates(
            qkv_p, a_p, b_p, sl.gdn_conv[g_idx], lw.gdn.conv1d_w, nullptr,
            lw.gdn.A_log, lw.gdn.dt_bias, rs.gdn_ws, total_tokens, nullptr,
            true, gcfg, stream));
        EDGENG_TRY(kops_.gdn_recurrence(rs.gdn_ws, sl.gdn_s[g_idx],
                                        total_tokens, nullptr, true, true, gcfg,
                                        stream));
        EDGENG_TRY(kops_.gdn_rmsnorm_gated_quant(
            rs.gdn_ws.o_f32, z_p, lw.gdn.norm_w, &rs.act_gdn_out, nullptr,
            total_tokens, gcfg, stream));
      } else {
        kernels::GdnBatchSlots gslots{};
        gslots.batch_size = batch_size;
        for (int32_t b = 0; b < batch_size; ++b) {
          auto &sl = rs.slots[static_cast<size_t>(slot_ids[b])];
          gslots.conv_state[b] = sl.gdn_conv[g_idx];
          gslots.qkv_raw_save[b] = sl.gdn_qkv_save[g_idx];
          gslots.state_s[b] = sl.gdn_s[g_idx];
          gslots.q_f32[b] = sl.gdn_q_save[g_idx];
          gslots.k_f32[b] = sl.gdn_k_save[g_idx];
          gslots.v_f32[b] = sl.gdn_v_save[g_idx];
          gslots.alpha_f32[b] = sl.gdn_alpha_save[g_idx];
          gslots.beta_f32[b] = sl.gdn_beta_save[g_idx];
          gslots.o_f32[b] = sl.gdn_o_save[g_idx];
        }
        EDGENG_TRY(kops_.gdn_conv_l2norm_gates_batch(
            qkv_p, a_p, b_p, gslots, lw.gdn.conv1d_w, nullptr, lw.gdn.A_log,
            lw.gdn.dt_bias, tokens_per_slot, nullptr, !read_only_gdn, gcfg,
            stream));
        EDGENG_TRY(kops_.gdn_recurrence_batch(gslots, tokens_per_slot, nullptr,
                                              !read_only_gdn, true, gcfg,
                                              stream));
        for (int32_t b = 0; b < batch_size; ++b) {
          auto &sl = rs.slots[static_cast<size_t>(slot_ids[b])];
          const __nv_bfloat16 *z_b =
              z_p +
              static_cast<size_t>(b * tokens_per_slot) * gcfg.z_row_stride;
          auto out_b =
              kops_.slice_act_rows(rs.act_gdn_out, b * tokens_per_slot, dv_l);
          EDGENG_TRY(kops_.gdn_rmsnorm_gated_quant(
              sl.gdn_o_save[g_idx], z_b, lw.gdn.norm_w, &out_b, nullptr,
              tokens_per_slot, gcfg, stream));
        }
      }

      EDGENG_TRY(kops_.launch_linear(rs.act_gdn_out, rs.d_sub_out, nullptr,
                                     total_tokens, lw.gdn.out_proj,
                                     &rs.linear_ws, stream));
    } else {
      const int32_t a_idx = lw.attn_idx;
      EDGENG_TRY(kops_.launch_linear(rs.act_h, rs.d_proj_out, nullptr,
                                     total_tokens, lw.attn.qgkv_proj,
                                     &rs.linear_ws, stream));
      const __nv_bfloat16 *q_p = rs.d_proj_out;
      const __nv_bfloat16 *g_p =
          cfg_.attn_output_gate ? (rs.d_proj_out + hq_l * D) : nullptr;
      const __nv_bfloat16 *k_p = rs.d_proj_out + q_mult * hq_l * D;
      const __nv_bfloat16 *v_p = rs.d_proj_out + (q_mult * hq_l + hkv_l) * D;

      EDGENG_TRY(kops_.paged_attn_write_kv_rope_batch(
          q_p, k_p, v_p, lw.attn.q_norm_w, lw.attn.k_norm_w, bdesc,
          tokens_per_slot, rs.d_q_quant, rs.d_q_scales,
          rs.kv_layers[static_cast<size_t>(a_idx)], acfg, stream));

      EDGENG_TRY(kops_.paged_attn_decode_batch(
          rs.d_q_quant, rs.d_q_scales, g_p,
          rs.kv_layers[static_cast<size_t>(a_idx)], bdesc, tokens_per_slot,
          nullptr, &rs.act_attn_out, rs.attn_ws, acfg, stream));

      EDGENG_TRY(kops_.launch_linear(rs.act_attn_out, rs.d_sub_out, nullptr,
                                     total_tokens, lw.attn.o_proj,
                                     &rs.linear_ws, stream));
    }

    EDGENG_TRY(
        ar_add_and_norm_quant(rs.d_sub_out, rs.d_hidden, lw.post_attn_ln_w));
    EDGENG_TRY(run_mlp_block(kops_, rs.act_h, rs.d_sub_out, rs.d_mlp_inter,
                             rs.act_mlp_inter, rs.d_proj_out, total_tokens,
                             lw.mlp, rs.nvfp4_ws, rs.linear_ws, stream));

    if (l + 1 < cfg_.num_hidden_layers) {
      EDGENG_TRY(ar_add_and_norm_quant(
          rs.d_sub_out, rs.d_hidden,
          rs.weights.layers[static_cast<size_t>(l + 1)].input_ln_w));
    } else if (world_size_ > 1) {
      const size_t elems = static_cast<size_t>(total_tokens) * H;
      EDGENG_TRY(comm_->all_reduce_add(rs.d_sub_out, rs.d_hidden, rs.d_hidden,
                                       elems, DType::BF16, rank, stream));
    } else {
      EDGENG_TRY(launch_residual_add_bf16(rs.d_hidden, rs.d_sub_out,
                                          total_tokens, H, stream));
    }
  }
  return Status::ok();
}

template <typename KernelsT>
Status Qwen35EngineImpl<KernelsT>::forward_lm_head_and_sample_rank(
    int32_t rank, const __nv_bfloat16 *hidden_bf16, int32_t batch_size,
    int32_t tokens_per_slot, int32_t num_draft_k,
    const int32_t *d_token_ids_base, int32_t token_stride,
    cudaStream_t stream) {
  auto &rs = ranks_[static_cast<size_t>(rank)];
  const int32_t total_tokens = batch_size * tokens_per_slot;
  const int32_t H = cfg_.hidden_size;

  EDGENG_TRY(kops_.rmsnorm_quant(hidden_bf16, nullptr, rs.weights.final_norm_w,
                                 rs.act_h, total_tokens, H, cfg_.rms_norm_eps,
                                 cfg_.rms_weight_offset, stream));
  if (rs.weights.lm_head_is_nvfp4) {
    EDGENG_TRY(kops_.launch_nvfp4_linear(rs.act_h, rs.d_logits, nullptr,
                                         total_tokens, rs.weights.lm_head_nvfp4,
                                         &rs.nvfp4_ws, stream));
  } else {
    EDGENG_TRY(kops_.launch_linear(rs.act_h, rs.d_logits, nullptr, total_tokens,
                                   rs.weights.lm_head_linear, &rs.linear_ws,
                                   stream));
  }

  EDGENG_TRY(kernels::tp2_local_topk(
      rs.d_logits, nullptr, rs.weights.vocab_start, total_tokens,
      rs.weights.vocab_local, rs.d_local_pkts, rs.d_topk_ws, stream));

  const kernels::LocalTopKPacket *pkt0 = rs.d_local_pkts;
  const kernels::LocalTopKPacket *pkt1 = rs.d_empty_pkts;
  if (world_size_ > 1) {
    const size_t pkt_bytes =
        static_cast<size_t>(total_tokens) * sizeof(kernels::LocalTopKPacket);
    EDGENG_TRY(comm_->all_gather_small(rs.d_local_pkts, rs.d_all_pkts,
                                       pkt_bytes, pkt_bytes, rank, stream));
    pkt0 = rs.d_all_pkts;
    pkt1 = rs.d_all_pkts + total_tokens;
  }

  for (int32_t b = 0; b < batch_size; ++b) {
    const int32_t off = b * tokens_per_slot;
    const int32_t *d_drafts = (num_draft_k > 0 && d_token_ids_base != nullptr)
                                  ? (d_token_ids_base + b * token_stride + 1)
                                  : nullptr;
    const float *d_dprobs =
        (num_draft_k > 0) ? (rs.d_draft_probs + b * num_draft_k) : nullptr;
    kernels::Tp2MtpSampleOptions sopts{};
    sopts.d_temperature = rs.d_temperatures + b;
    sopts.d_top_p = rs.d_top_ps + b;
    sopts.d_top_k = rs.d_top_ks + b;
    sopts.rand_u_resample = rs.d_rand_u_resample + off;
    if (num_draft_k > 0) {
      const size_t q_off =
          static_cast<size_t>(b * num_draft_k) * kernels::kTp2MergedTopK;
      sopts.draft_cand_ids = rs.d_draft_cand_ids + q_off;
      sopts.draft_q_rows = rs.d_draft_q_rows + q_off;
      sopts.draft_top_k = kernels::kTp2MergedTopK;
    }

    EDGENG_TRY(kernels::tp2_merge_and_mtp_sample(
        pkt0 + off, pkt1 + off, d_drafts, d_dprobs, rs.d_rand_u + off,
        num_draft_k, 0.0f, cfg_.eos_token_id, rs.d_accepted_tokens + off,
        rs.d_num_accept + b, rs.d_stop_flag + b, sopts, stream));
  }
  return Status::ok();
}

template <typename KernelsT>
Status Qwen35EngineImpl<KernelsT>::forward_mtp_draft_batch_rank(
    int32_t rank, const int32_t *slot_ids, int32_t batch_size,
    int32_t draft_step, int32_t num_draft_k, cudaStream_t stream) {
  auto &rs = ranks_[static_cast<size_t>(rank)];
  const auto &mtp = rs.weights.mtp;
  const int32_t H = cfg_.hidden_size;
  const int32_t D = cfg_.head_dim;
  const int32_t hq_l = rs.shard.attn_q_head_count;
  const int32_t hkv_l = rs.shard.attn_kv_head_count;
  const int32_t q_mult = cfg_.attn_output_gate ? 2 : 1;
  const int32_t W = num_draft_k + 1;
  const bool tp2_sharded_fc = (mtp.fc_is_tp2_sharded && world_size_ == 2);

  // 0. Gather prev tokens [B] and prev hiddens [B, H] (zero-copy when B==1!).
  const int32_t *d_prev_tokens = nullptr;
  const __nv_bfloat16 *d_prev_hidden = nullptr;
  if (batch_size == 1) {
    const auto &sl0 = rs.slots[static_cast<size_t>(slot_ids[0])];
    d_prev_tokens = rs.d_step_token_ids + draft_step;
    d_prev_hidden = (draft_step == 0) ? sl0.d_last_hidden : rs.d_mtp_hidden;
  } else {
    if (!tp2_sharded_fc || rank == 0) {
      EDGENG_TRY(launch_gather_strided_i32(rs.d_step_token_ids,
                                           rs.d_mtp_step_toks, batch_size, W,
                                           draft_step, 1, stream));
    }
    d_prev_tokens = rs.d_mtp_step_toks;
    if (draft_step == 0 && (!tp2_sharded_fc || rank == 1)) {
      Qwen35RowPtrPack ptrs{};
      for (int32_t b = 0; b < batch_size; ++b) {
        ptrs.ptrs[b] = rs.slots[static_cast<size_t>(slot_ids[b])].d_last_hidden;
      }
      EDGENG_TRY(launch_gather_slot_rows_bf16(ptrs, batch_size, rs.d_mtp_hidden,
                                              H, stream));
    }
    d_prev_hidden = rs.d_mtp_hidden;
  }

  // 1. Batched embedding lookup + RMSNorm + mtp.fc (+ fused input_ln) across B.
  bool mtp_input_normed = false;
  if (tp2_sharded_fc) {
    if (rank == 0) {
      EDGENG_TRY(launch_embed_lookup_uva(rs.d_embed_uva, d_prev_tokens,
                                         rs.d_mtp_emb, batch_size, H,
                                         cfg_.vocab_size, stream));
      EDGENG_TRY(kops_.rmsnorm_quant(
          rs.d_mtp_emb, nullptr, mtp.pre_fc_norm_emb_w, rs.act_h, batch_size, H,
          cfg_.rms_norm_eps, cfg_.rms_weight_offset, stream));
    } else {
      EDGENG_TRY(kops_.rmsnorm_quant(
          d_prev_hidden, nullptr, mtp.pre_fc_norm_hid_w, rs.act_h, batch_size,
          H, cfg_.rms_norm_eps, cfg_.rms_weight_offset, stream));
    }
    EDGENG_TRY(kops_.launch_linear(rs.act_h, rs.d_sub_out, nullptr, batch_size,
                                   mtp.fc, &rs.linear_ws, stream));
    EDGENG_TRY(comm_->all_reduce_add_rmsnorm_quant(
        rs.d_sub_out, nullptr, rs.d_mtp_hidden, mtp.input_ln_w, rs.act_h.data,
        rs.act_h.scales, batch_size, H, DType::BF16,
        KernelTraitsT::kActQuantDType, cfg_.rms_norm_eps,
        cfg_.rms_weight_offset, rank, stream, mtp_input_normed));
    if (!mtp_input_normed) {
      EDGENG_TRY(comm_->all_reduce_add(rs.d_sub_out, nullptr, rs.d_mtp_hidden,
                                       static_cast<size_t>(batch_size) * H,
                                       DType::BF16, rank, stream));
    }
  } else {
    EDGENG_TRY(launch_embed_lookup_uva(rs.d_embed_uva, d_prev_tokens,
                                       rs.d_mtp_emb, batch_size, H,
                                       cfg_.vocab_size, stream));
    EDGENG_TRY(launch_mtp_concat_rmsnorm(
        rs.d_mtp_emb, d_prev_hidden, mtp.pre_fc_norm_emb_w,
        mtp.pre_fc_norm_hid_w, rs.d_mtp_2h, batch_size, H, cfg_.rms_norm_eps,
        cfg_.rms_weight_offset, stream));
    EDGENG_TRY(
        kops_.quantize_act(rs.d_mtp_2h, rs.act_2h, batch_size, 2 * H, stream));
    EDGENG_TRY(kops_.launch_linear(rs.act_2h, rs.d_mtp_hidden, nullptr,
                                   batch_size, mtp.fc, &rs.linear_ws, stream));
  }

  // 2. Batched 1L FullAttn (KV layer = cfg_.num_full_attn_layers()) across B.
  const kernels::PagedAttnConfig acfg = make_paged_attn_cfg(cfg_, hq_l, hkv_l);
  if (!mtp_input_normed) {
    EDGENG_TRY(kops_.rmsnorm_quant(rs.d_mtp_hidden, nullptr, mtp.input_ln_w,
                                   rs.act_h, batch_size, H, cfg_.rms_norm_eps,
                                   cfg_.rms_weight_offset, stream));
  }
  EDGENG_TRY(kops_.launch_linear(rs.act_h, rs.d_proj_out, nullptr, batch_size,
                                 mtp.attn.qgkv_proj, &rs.linear_ws, stream));
  const __nv_bfloat16 *q_p = rs.d_proj_out;
  const __nv_bfloat16 *g_p =
      cfg_.attn_output_gate ? (rs.d_proj_out + hq_l * D) : nullptr;
  const __nv_bfloat16 *k_p = rs.d_proj_out + q_mult * hq_l * D;
  const __nv_bfloat16 *v_p = rs.d_proj_out + (q_mult * hq_l + hkv_l) * D;

  const int32_t mtp_kv_idx = cfg_.num_full_attn_layers();
  kernels::PagedAttnBatchDesc bdesc{};
  bdesc.batch_size = batch_size;
  for (int32_t b = 0; b < batch_size; ++b) {
    bdesc.page_tables[b] =
        rs.slots[static_cast<size_t>(slot_ids[b])].d_page_table;
  }
  bdesc.d_kv_lens_before = rs.d_mtp_kv_before + draft_step * batch_size;
  bdesc.d_pos_bases = rs.d_mtp_pos_before + draft_step * batch_size;

  EDGENG_TRY(kops_.paged_attn_write_kv_rope_batch(
      q_p, k_p, v_p, mtp.attn.q_norm_w, mtp.attn.k_norm_w, bdesc, 1,
      rs.d_q_quant, rs.d_q_scales,
      rs.kv_layers[static_cast<size_t>(mtp_kv_idx)], acfg, stream));

  EDGENG_TRY(kops_.paged_attn_decode_batch(
      rs.d_q_quant, rs.d_q_scales, g_p,
      rs.kv_layers[static_cast<size_t>(mtp_kv_idx)], bdesc, 1, nullptr,
      &rs.act_attn_out, rs.attn_ws, acfg, stream));

  EDGENG_TRY(kops_.launch_linear(rs.act_attn_out, rs.d_sub_out, nullptr,
                                 batch_size, mtp.attn.o_proj, &rs.linear_ws,
                                 stream));
  bool post_attn_normed = false;
  if (world_size_ > 1) {
    EDGENG_TRY(comm_->all_reduce_add_rmsnorm_quant(
        rs.d_sub_out, rs.d_mtp_hidden, rs.d_mtp_hidden, mtp.post_attn_ln_w,
        rs.act_h.data, rs.act_h.scales, batch_size, H, DType::BF16,
        KernelTraitsT::kActQuantDType, cfg_.rms_norm_eps,
        cfg_.rms_weight_offset, rank, stream, post_attn_normed));
    if (!post_attn_normed) {
      EDGENG_TRY(comm_->all_reduce_add(
          rs.d_sub_out, rs.d_mtp_hidden, rs.d_mtp_hidden,
          static_cast<size_t>(batch_size) * H, DType::BF16, rank, stream));
    }
  } else {
    EDGENG_TRY(kops_.rmsnorm_quant(
        rs.d_sub_out, rs.d_mtp_hidden, mtp.post_attn_ln_w, rs.act_h, batch_size,
        H, cfg_.rms_norm_eps, cfg_.rms_weight_offset, stream));
    post_attn_normed = true;
  }

  // 3. Batched 1L Dense MLP across B.
  if (!post_attn_normed) {
    EDGENG_TRY(kops_.rmsnorm_quant(rs.d_mtp_hidden, nullptr, mtp.post_attn_ln_w,
                                   rs.act_h, batch_size, H, cfg_.rms_norm_eps,
                                   cfg_.rms_weight_offset, stream));
  }
  EDGENG_TRY(run_mlp_block(kops_, rs.act_h, rs.d_sub_out, rs.d_mlp_inter,
                           rs.act_mlp_inter, rs.d_proj_out, batch_size, mtp.mlp,
                           rs.nvfp4_ws, rs.linear_ws, stream));
  bool final_mtp_normed = false;
  if (world_size_ > 1) {
    EDGENG_TRY(comm_->all_reduce_add_rmsnorm_quant(
        rs.d_sub_out, rs.d_mtp_hidden, rs.d_mtp_hidden, mtp.norm_w,
        rs.act_h.data, rs.act_h.scales, batch_size, H, DType::BF16,
        KernelTraitsT::kActQuantDType, cfg_.rms_norm_eps,
        cfg_.rms_weight_offset, rank, stream, final_mtp_normed));
    if (!final_mtp_normed) {
      EDGENG_TRY(comm_->all_reduce_add(
          rs.d_sub_out, rs.d_mtp_hidden, rs.d_mtp_hidden,
          static_cast<size_t>(batch_size) * H, DType::BF16, rank, stream));
    }
  } else {
    EDGENG_TRY(kops_.rmsnorm_quant(rs.d_sub_out, rs.d_mtp_hidden, mtp.norm_w,
                                   rs.act_h, batch_size, H, cfg_.rms_norm_eps,
                                   cfg_.rms_weight_offset, stream));
    final_mtp_normed = true;
  }

  // 4. Single batched NVFP4 lm_head + TP2 TopK + per-slot exact draft sample.
  if (!final_mtp_normed) {
    EDGENG_TRY(kops_.rmsnorm_quant(rs.d_mtp_hidden, nullptr, mtp.norm_w,
                                   rs.act_h, batch_size, H, cfg_.rms_norm_eps,
                                   cfg_.rms_weight_offset, stream));
  }
  if (rs.weights.lm_head_is_nvfp4) {
    EDGENG_TRY(kops_.launch_nvfp4_linear(rs.act_h, rs.d_logits, nullptr,
                                         batch_size, rs.weights.lm_head_nvfp4,
                                         &rs.nvfp4_ws, stream));
  } else {
    EDGENG_TRY(kops_.launch_linear(rs.act_h, rs.d_logits, nullptr, batch_size,
                                   rs.weights.lm_head_linear, &rs.linear_ws,
                                   stream));
  }
  EDGENG_TRY(kernels::tp2_local_topk(
      rs.d_logits, nullptr, rs.weights.vocab_start, batch_size,
      rs.weights.vocab_local, rs.d_local_pkts, rs.d_topk_ws, stream));
  const kernels::LocalTopKPacket *pkt0 = rs.d_local_pkts;
  const kernels::LocalTopKPacket *pkt1 = rs.d_empty_pkts;
  if (world_size_ > 1) {
    const size_t pkt_bytes =
        static_cast<size_t>(batch_size) * sizeof(kernels::LocalTopKPacket);
    EDGENG_TRY(comm_->all_gather_small(rs.d_local_pkts, rs.d_all_pkts,
                                       pkt_bytes, pkt_bytes, rank, stream));
    pkt0 = rs.d_all_pkts;
    pkt1 = rs.d_all_pkts + batch_size;
  }

  for (int32_t b = 0; b < batch_size; ++b) {
    const int32_t draft_slot = b * num_draft_k + draft_step;
    kernels::Tp2MtpSampleOptions sopts{};
    sopts.d_temperature = rs.d_temperatures + b;
    sopts.d_top_p = rs.d_top_ps + b;
    sopts.d_top_k = rs.d_top_ks + b;
    sopts.d_sampled_prob_out = rs.d_draft_probs + draft_slot;
    sopts.d_out_cand_ids =
        rs.d_draft_cand_ids +
        static_cast<size_t>(draft_slot) * kernels::kTp2MergedTopK;
    sopts.d_out_q_rows = rs.d_draft_q_rows + static_cast<size_t>(draft_slot) *
                                                 kernels::kTp2MergedTopK;
    sopts.out_top_k = kernels::kTp2MergedTopK;
    EDGENG_TRY(kernels::tp2_merge_and_mtp_sample(
        pkt0 + b, pkt1 + b, nullptr, nullptr, rs.d_draft_rand_u + draft_slot, 0,
        0.0f, cfg_.eos_token_id, rs.d_step_token_ids + b * W + draft_step + 1,
        rs.d_mtp_dummy_accept + b, nullptr, sopts, stream));
  }
  return Status::ok();
}

template <typename KernelsT>
Status Qwen35EngineImpl<KernelsT>::forward_mtp_kv_only_rank(
    int32_t rank, int32_t slot_id, const int32_t *d_emb_tokens,
    const __nv_bfloat16 *d_prev_hiddens, int32_t kv_len_before_mtp,
    const int32_t *d_kv_len_before_mtp, int32_t pos_base_mtp,
    const int32_t *d_pos_base_mtp, int32_t num_tokens,
    const int32_t *d_valid_tokens, cudaStream_t stream) {
  if (!has_mtp_ || num_tokens <= 0)
    return Status::ok();
  auto &rs = ranks_[static_cast<size_t>(rank)];
  auto &sl = rs.slots[static_cast<size_t>(slot_id)];
  const auto &mtp = rs.weights.mtp;
  const int32_t H = cfg_.hidden_size;
  const int32_t D = cfg_.head_dim;
  const int32_t hq_l = rs.shard.attn_q_head_count;
  const int32_t hkv_l = rs.shard.attn_kv_head_count;
  const int32_t mtp_kv_idx = cfg_.num_full_attn_layers();
  kernels::PagedAttnConfig acfg = make_paged_attn_cfg(cfg_, hq_l, hkv_l);
  // KV-only catch-up uses the zero-copy [K_l, V_l] slice (2*hkv_l*D rows)
  // instead of computing and discarding Q_l and Gate_l rows!
  acfg.kv_row_stride = 2 * hkv_l * D;

  for (int32_t off = 0; off < num_tokens; off += kQwen35MtpChunk) {
    const int32_t n = std::min(kQwen35MtpChunk, num_tokens - off);
    if (mtp.fc_is_tp2_sharded && world_size_ == 2) {
      if (rank == 0) {
        EDGENG_TRY(launch_embed_lookup_uva(rs.d_embed_uva, d_emb_tokens + off,
                                           rs.d_mtp_emb, n, H, cfg_.vocab_size,
                                           stream));
        EDGENG_TRY(kops_.rmsnorm_quant(
            rs.d_mtp_emb, nullptr, mtp.pre_fc_norm_emb_w, rs.act_h, n, H,
            cfg_.rms_norm_eps, cfg_.rms_weight_offset, stream));
      } else {
        EDGENG_TRY(kops_.rmsnorm_quant(
            d_prev_hiddens + static_cast<size_t>(off) * H, nullptr,
            mtp.pre_fc_norm_hid_w, rs.act_h, n, H, cfg_.rms_norm_eps,
            cfg_.rms_weight_offset, stream));
      }
      EDGENG_TRY(kops_.launch_linear(rs.act_h, rs.d_sub_out, nullptr, n, mtp.fc,
                                     &rs.linear_ws, stream));
      bool kv_normed = false;
      EDGENG_TRY(comm_->all_reduce_add_rmsnorm_quant(
          rs.d_sub_out, nullptr, rs.d_mtp_hidden, mtp.input_ln_w, rs.act_h.data,
          rs.act_h.scales, n, H, DType::BF16, KernelTraitsT::kActQuantDType,
          cfg_.rms_norm_eps, cfg_.rms_weight_offset, rank, stream, kv_normed));
      if (!kv_normed) {
        EDGENG_TRY(comm_->all_reduce_add(rs.d_sub_out, nullptr, rs.d_mtp_hidden,
                                         static_cast<size_t>(n) * H,
                                         DType::BF16, rank, stream));
        EDGENG_TRY(kops_.rmsnorm_quant(rs.d_mtp_hidden, nullptr, mtp.input_ln_w,
                                       rs.act_h, n, H, cfg_.rms_norm_eps,
                                       cfg_.rms_weight_offset, stream));
      }
    } else {
      EDGENG_TRY(launch_embed_lookup_uva(rs.d_embed_uva, d_emb_tokens + off,
                                         rs.d_mtp_emb, n, H, cfg_.vocab_size,
                                         stream));
      EDGENG_TRY(launch_mtp_concat_rmsnorm(
          rs.d_mtp_emb, d_prev_hiddens + static_cast<size_t>(off) * H,
          mtp.pre_fc_norm_emb_w, mtp.pre_fc_norm_hid_w, rs.d_mtp_2h, n, H,
          cfg_.rms_norm_eps, cfg_.rms_weight_offset, stream));
      EDGENG_TRY(kops_.quantize_act(rs.d_mtp_2h, rs.act_2h, n, 2 * H, stream));
      EDGENG_TRY(kops_.launch_linear(rs.act_2h, rs.d_mtp_hidden, nullptr, n,
                                     mtp.fc, &rs.linear_ws, stream));
      EDGENG_TRY(kops_.rmsnorm_quant(rs.d_mtp_hidden, nullptr, mtp.input_ln_w,
                                     rs.act_h, n, H, cfg_.rms_norm_eps,
                                     cfg_.rms_weight_offset, stream));
    }
    EDGENG_TRY(kops_.launch_linear(rs.act_h, rs.d_proj_out, nullptr, n,
                                   mtp.attn.kv_proj, &rs.linear_ws, stream));

    const __nv_bfloat16 *k_p = rs.d_proj_out;
    const __nv_bfloat16 *v_p = rs.d_proj_out + hkv_l * D;
    kernels::PagedAttnWriteArgs<KernelTraitsT> wa{};
    wa.k_in = k_p;
    wa.v_in = v_p;
    wa.k_norm_w = mtp.attn.k_norm_w;
    wa.pos_base = pos_base_mtp + off;
    wa.d_pos_base = d_pos_base_mtp;
    wa.pos_offset = (d_pos_base_mtp != nullptr) ? off : 0;
    wa.page_table = sl.d_page_table;
    wa.kv_len_before = kv_len_before_mtp + off;
    wa.d_kv_len_before = d_kv_len_before_mtp;
    wa.kv = &rs.kv_layers[static_cast<size_t>(mtp_kv_idx)];
    wa.num_tokens = n;
    wa.kv_only = true;
    wa.d_valid_tokens = d_valid_tokens;
    wa.cfg = &acfg;
    EDGENG_TRY(kops_.paged_attn_write_kv_rope(wa, stream));
  }
  return Status::ok();
}

template <typename KernelsT>
Status Qwen35EngineImpl<KernelsT>::forward_mtp_kv_only_batch_rank(
    int32_t rank, const int32_t *slot_ids, int32_t batch_size,
    int32_t num_draft_k, cudaStream_t stream) {
  if (!has_mtp_ || batch_size <= 0 || num_draft_k <= 0)
    return Status::ok();
  if (batch_size == 1) {
    auto &rs = ranks_[static_cast<size_t>(rank)];
    return forward_mtp_kv_only_rank(rank, slot_ids[0], rs.d_step_token_ids + 1,
                                    rs.d_hidden, 0, rs.d_kv_lens_before, 0,
                                    rs.d_pos_bases, num_draft_k,
                                    rs.d_accept_minus1, stream);
  }
  auto &rs = ranks_[static_cast<size_t>(rank)];
  const auto &mtp = rs.weights.mtp;
  const int32_t H = cfg_.hidden_size;
  const int32_t D = cfg_.head_dim;
  const int32_t hq_l = rs.shard.attn_q_head_count;
  const int32_t hkv_l = rs.shard.attn_kv_head_count;
  const int32_t mtp_kv_idx = cfg_.num_full_attn_layers();
  const int32_t W = num_draft_k + 1;
  const int32_t total_tok = batch_size * num_draft_k;
  const bool tp2_sharded_fc = (mtp.fc_is_tp2_sharded && world_size_ == 2);

  if (!tp2_sharded_fc || rank == 0) {
    EDGENG_TRY(launch_gather_strided_i32(rs.d_step_token_ids,
                                         rs.d_mtp_step_toks, batch_size, W, 1,
                                         num_draft_k, stream));
  }
  if (!tp2_sharded_fc || rank == 1) {
    EDGENG_TRY(launch_gather_strided_rows_bf16(
        rs.d_hidden, rs.d_mtp_hidden, batch_size, W, num_draft_k, H, stream));
  }

  if (tp2_sharded_fc) {
    if (rank == 0) {
      EDGENG_TRY(launch_embed_lookup_uva(rs.d_embed_uva, rs.d_mtp_step_toks,
                                         rs.d_mtp_emb, total_tok, H,
                                         cfg_.vocab_size, stream));
      EDGENG_TRY(kops_.rmsnorm_quant(
          rs.d_mtp_emb, nullptr, mtp.pre_fc_norm_emb_w, rs.act_h, total_tok, H,
          cfg_.rms_norm_eps, cfg_.rms_weight_offset, stream));
    } else {
      EDGENG_TRY(kops_.rmsnorm_quant(
          rs.d_mtp_hidden, nullptr, mtp.pre_fc_norm_hid_w, rs.act_h, total_tok,
          H, cfg_.rms_norm_eps, cfg_.rms_weight_offset, stream));
    }
    EDGENG_TRY(kops_.launch_linear(rs.act_h, rs.d_sub_out, nullptr, total_tok,
                                   mtp.fc, &rs.linear_ws, stream));
    bool kv_normed = false;
    EDGENG_TRY(comm_->all_reduce_add_rmsnorm_quant(
        rs.d_sub_out, nullptr, rs.d_mtp_hidden, mtp.input_ln_w, rs.act_h.data,
        rs.act_h.scales, total_tok, H, DType::BF16,
        KernelTraitsT::kActQuantDType, cfg_.rms_norm_eps,
        cfg_.rms_weight_offset, rank, stream, kv_normed));
    if (!kv_normed) {
      EDGENG_TRY(comm_->all_reduce_add(rs.d_sub_out, nullptr, rs.d_mtp_hidden,
                                       static_cast<size_t>(total_tok) * H,
                                       DType::BF16, rank, stream));
      EDGENG_TRY(kops_.rmsnorm_quant(rs.d_mtp_hidden, nullptr, mtp.input_ln_w,
                                     rs.act_h, total_tok, H, cfg_.rms_norm_eps,
                                     cfg_.rms_weight_offset, stream));
    }
  } else {
    EDGENG_TRY(launch_embed_lookup_uva(rs.d_embed_uva, rs.d_mtp_step_toks,
                                       rs.d_mtp_emb, total_tok, H,
                                       cfg_.vocab_size, stream));
    EDGENG_TRY(launch_mtp_concat_rmsnorm(
        rs.d_mtp_emb, rs.d_mtp_hidden, mtp.pre_fc_norm_emb_w,
        mtp.pre_fc_norm_hid_w, rs.d_mtp_2h, total_tok, H, cfg_.rms_norm_eps,
        cfg_.rms_weight_offset, stream));
    EDGENG_TRY(
        kops_.quantize_act(rs.d_mtp_2h, rs.act_2h, total_tok, 2 * H, stream));
    EDGENG_TRY(kops_.launch_linear(rs.act_2h, rs.d_mtp_hidden, nullptr,
                                   total_tok, mtp.fc, &rs.linear_ws, stream));
    EDGENG_TRY(kops_.rmsnorm_quant(rs.d_mtp_hidden, nullptr, mtp.input_ln_w,
                                   rs.act_h, total_tok, H, cfg_.rms_norm_eps,
                                   cfg_.rms_weight_offset, stream));
  }

  EDGENG_TRY(kops_.launch_linear(rs.act_h, rs.d_proj_out, nullptr, total_tok,
                                 mtp.attn.kv_proj, &rs.linear_ws, stream));

  kernels::PagedAttnConfig acfg = make_paged_attn_cfg(cfg_, hq_l, hkv_l);
  acfg.kv_row_stride = 2 * hkv_l * D;
  for (int32_t b = 0; b < batch_size; ++b) {
    const auto &sl = rs.slots[static_cast<size_t>(slot_ids[b])];
    const __nv_bfloat16 *row_base =
        rs.d_proj_out + static_cast<size_t>(b * num_draft_k) * (2 * hkv_l * D);
    kernels::PagedAttnWriteArgs<KernelTraitsT> wa{};
    wa.k_in = row_base;
    wa.v_in = row_base + hkv_l * D;
    wa.k_norm_w = mtp.attn.k_norm_w;
    wa.d_pos_base = rs.d_pos_bases + b;
    wa.page_table = sl.d_page_table;
    wa.d_kv_len_before = rs.d_kv_lens_before + b;
    wa.kv = &rs.kv_layers[static_cast<size_t>(mtp_kv_idx)];
    wa.num_tokens = num_draft_k;
    wa.kv_only = true;
    wa.d_valid_tokens = rs.d_accept_minus1 + b;
    wa.cfg = &acfg;
    EDGENG_TRY(kops_.paged_attn_write_kv_rope(wa, stream));
  }
  return Status::ok();
}

template <typename KernelsT>
Status Qwen35EngineImpl<KernelsT>::commit_gdn_rank(int32_t rank,
                                                   const int32_t *slot_ids,
                                                   int32_t batch_size,
                                                   int32_t tokens_per_slot,
                                                   cudaStream_t stream) {
  auto &rs = ranks_[static_cast<size_t>(rank)];

  kernels::GdnConfig gcfg{};
  gcfg.num_k_heads = rs.shard.gdn_k_head_count;
  gcfg.num_v_heads = rs.shard.gdn_v_head_count;
  gcfg.head_dim = cfg_.linear_key_head_dim;
  gcfg.conv_kernel_size = cfg_.linear_conv_kernel_dim;
  gcfg.rms_norm_eps = cfg_.rms_norm_eps;
  gcfg.output_gate_sigmoid = cfg_.output_gate_sigmoid;
  // qkv_raw_save is tightly packed with stride D_qkv = (2*H_k + H_v) * D!
  gcfg.qkv_row_stride = 0;

  const int32_t num_gdn = cfg_.num_gdn_layers();
  kernels::GdnMultiLayerCommitDesc desc{};
  desc.batch_size = batch_size;
  desc.num_layers = num_gdn;
  for (int32_t b = 0; b < batch_size; ++b) {
    desc.slot_layers[b] =
        rs.slots[static_cast<size_t>(slot_ids[b])].d_gdn_commit_ptrs;
  }
  return kops_.gdn_commit_layers_batch(desc, tokens_per_slot, rs.d_num_accept,
                                       gcfg, stream);
}

#define EDGENG_INST_QWEN3_5_FWD(KernelsT)                                      \
  template Status Qwen35EngineImpl<KernelsT>::forward_layers_prefill_rank(     \
      int32_t, int32_t, int32_t, int32_t, const int32_t *, int32_t,            \
      cudaStream_t, const Qwen35LayerRestoreEvents *);                         \
  template Status Qwen35EngineImpl<KernelsT>::forward_layers_decode_rank(      \
      int32_t, const int32_t *, int32_t, int32_t, bool, cudaStream_t);         \
  template Status Qwen35EngineImpl<KernelsT>::forward_lm_head_and_sample_rank( \
      int32_t, const __nv_bfloat16 *, int32_t, int32_t, int32_t,               \
      const int32_t *, int32_t, cudaStream_t);                                 \
  template Status Qwen35EngineImpl<KernelsT>::forward_mtp_draft_batch_rank(    \
      int32_t, const int32_t *, int32_t, int32_t, int32_t, cudaStream_t);      \
  template Status Qwen35EngineImpl<KernelsT>::forward_mtp_kv_only_rank(        \
      int32_t, int32_t, const int32_t *, const __nv_bfloat16 *, int32_t,       \
      const int32_t *, int32_t, const int32_t *, int32_t, const int32_t *,     \
      cudaStream_t);                                                           \
  template Status Qwen35EngineImpl<KernelsT>::forward_mtp_kv_only_batch_rank(  \
      int32_t, const int32_t *, int32_t, int32_t, cudaStream_t);               \
  template Status Qwen35EngineImpl<KernelsT>::commit_gdn_rank(                 \
      int32_t, const int32_t *, int32_t, int32_t, cudaStream_t);

EDGENG_FOR_EACH_QWEN3_5_ARCH(EDGENG_INST_QWEN3_5_FWD)
#undef EDGENG_INST_QWEN3_5_FWD

} // namespace edgeng::models::qwen3_5
