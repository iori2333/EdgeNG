#include "edgeng/models/qwen4_moe/arch_dispatch.h"
#include "runner_internal.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>

namespace edgeng::models::qwen4_moe {

namespace {

// Populates `verify_embed_dev [B * W, H]` directly on GPU from pinned Host UVA
// `embed_tokens [V, H]` using `[d_anchor_tokens[b], d_draft_tokens[b*K..]]`.
__global__ void dflash2_fill_verify_embeds_kernel(
    const uint16_t *__restrict__ d_embed_uva,
    const int32_t *__restrict__ d_anchor_tokens,
    const int32_t *__restrict__ d_draft_tokens, int32_t W, int32_t H,
    __nv_bfloat16 *__restrict__ verify_embed_dev) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t b = row / W;
  const int32_t j = row - b * W;
  const int32_t K = W - 1;
  const int32_t tok =
      (j == 0) ? d_anchor_tokens[b] : d_draft_tokens[b * K + (j - 1)];
  const int32_t vec_h = H >> 3;
  const auto *src = reinterpret_cast<const uint4 *>(
      d_embed_uva + static_cast<size_t>(tok) * H);
  auto *dst = reinterpret_cast<uint4 *>(verify_embed_dev +
                                        static_cast<size_t>(row) * H);
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < vec_h;
       i += static_cast<int32_t>(blockDim.x)) {
    dst[i] = src[i];
  }
}

} // namespace

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::decode_step(
    float temperature, int32_t &next_token_out, Qwen4StepStats *stats_out,
    int32_t slot_id, float top_p, int32_t top_k) {
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  if (sl.pending_tok < 0) {
    return Status::error(-1, "decode_step called before prefill");
  }
  if (sl.main_kv_len + 1 > eng_cfg_.max_seq_len) {
    return Status::error(-1, "Sequence reached max_seq_len");
  }

  const auto t0 = std::chrono::steady_clock::now();
  const int32_t H = model_cfg_.hidden_size;
  const int32_t tok = sl.pending_tok;
  const int32_t kv_before = sl.main_kv_len;
  const float u_rand = Impl::next_uniform(rng_state_);

  auto page_st = ensure_slot_pages(slot_id, (kv_before + 1 + kKvPageSize - 1) /
                                                kKvPageSize);
  if (!page_st.is_ok())
    return page_st;

  auto &r0 = *ranks[0];
  const auto t_ple0 = std::chrono::steady_clock::now();
  host_tables.lookup_embed(&tok, 1, r0.h_embed_pin.data());
  if (host_tables.has_ple()) {
    host_tables.lookup_ple_ngram(&tok, 1, sl.ple_ctx, r0.h_ple_pin.data());
  }
  const auto t_ple1 = std::chrono::steady_clock::now();
  r0.h_slot_pin[0] =
      sl.page_table[static_cast<size_t>(kv_before >> 4)] * kKvPageSize +
      (kv_before & 15);
  r0.h_pos_pin[0] = sl.next_text_pos;
  r0.h_pos_pin[1] = sl.next_text_pos;
  r0.h_pos_pin[2] = sl.next_text_pos;
  r0.h_rand_u_pin[0] = u_rand;
  r0.h_rand_u_res_pin[0] = Impl::next_uniform(rng_state_);
  r0.h_temps_pin[0] = temperature;
  r0.h_top_p_pin[0] = top_p;
  r0.h_top_k_pin[0] = top_k;
  r0.h_kv_lens_pin[0] = kv_before;

  const auto dev_bkt = Impl::make_dev_kv_bucket(
      &kv_before, 1, 1, model_cfg_.indexer_budget, r0.attn_ws.max_comp_blocks);

  auto st = workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rt = *ranks[static_cast<size_t>(rank)];
    rt.bind_slot(slot_id);
    cudaStream_t stream = rt.stream.get();

    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin.data(),
                                      static_cast<size_t>(H) * sizeof(uint16_t),
                                      cudaMemcpyHostToDevice, stream));
    if (host_tables.has_ple()) {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.ple_emb_dev, r0.h_ple_pin.data(),
                          static_cast<size_t>(H) * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, stream));
    }
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                                      3 * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin.data(),
                                      sizeof(int32_t), cudaMemcpyHostToDevice,
                                      stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                                      sizeof(float), cudaMemcpyHostToDevice,
                                      stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u_res,
                                      r0.h_rand_u_res_pin.data(), sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_temperatures, r0.h_temps_pin.data(),
                                      sizeof(float), cudaMemcpyHostToDevice,
                                      stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_p, r0.h_top_p_pin.data(),
                                      sizeof(float), cudaMemcpyHostToDevice,
                                      stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_k, r0.h_top_k_pin.data(),
                                      sizeof(int32_t), cudaMemcpyHostToDevice,
                                      stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_kv_lens, r0.h_kv_lens_pin.data(),
                                      sizeof(int32_t), cudaMemcpyHostToDevice,
                                      stream));

    Status r_st;
    if (eng_cfg_.use_cuda_graph && dev_bkt.active) {
      const uint32_t vid = static_cast<uint32_t>(dev_bkt.bucket_key) |
                           (rt.active_has_host_pages ? (1u << 31) : 0u);
      const GraphKey gk =
          make_graph_key(StepKind::DecodeVerify,
                         Qwen4GraphTag::DecodeSingleWhole, 1, 1, slot_id, vid);
      r_st = rt.graph_pool.launch_or_capture(
          gk, stream, [&](cudaStream_t cap_s) -> Status {
            auto ws = launch_qwen4_init_hc(rt.embed_dev, rt.x_hc, 1, H, cap_s);
            if (!ws.is_ok())
              return ws;
            bool p_flag = false;
            ws = run_main_layer_range(
                rt, 0, model_cfg_.num_hidden_layers, 1, kv_before,
                /*update_state=*/true, eng_cfg_.force_fp32_gdn_verify, p_flag,
                model_cfg_, cap_s, &dev_bkt);
            if (!ws.is_ok())
              return ws;
            if (p_flag) {
              ws = launch_mhc_post_inject(rt.x_hc, rt.sub_out_reduced, nullptr,
                                          rt.shared_out, rt.shared_gate_logit,
                                          rt.alpha_inj, 1, H, cap_s);
              if (!ws.is_ok())
                return ws;
            }
            ws = launch_qwen4_select_row(rt.x_hc, rt.last_hc, nullptr, 0,
                                         model_cfg_.hc_hidden_size(), cap_s);
            if (!ws.is_ok())
              return ws;
            if (rt.dflash2.active) {
              ws = rt.dflash2.materialize_context_kv_single(
                  slot_id, 1, kv_before, rt.d_kv_lens, nullptr, &rt.lin_ws,
                  cap_s);
              if (!ws.is_ok())
                return ws;
            }
            return run_lm_head_and_sample(rt, rt.weights.final_mixer,
                                          rt.last_hc, 1, 0, temperature, false,
                                          model_cfg_, cap_s);
          });
    } else {
      r_st = run_main_40_layers(rt, 1, kv_before, /*update_state=*/true,
                                eng_cfg_, model_cfg_);
      if (!r_st.is_ok())
        return r_st;

      auto run_decode_tail = [&](cudaStream_t s) -> Status {
        auto ds = launch_qwen4_select_row(rt.x_hc, rt.last_hc, nullptr, 0,
                                          model_cfg_.hc_hidden_size(), s);
        if (!ds.is_ok())
          return ds;
        if (rt.dflash2.active) {
          ds = rt.dflash2.materialize_context_kv_single(
              slot_id, 1, kv_before, rt.d_kv_lens, nullptr, &rt.lin_ws, s);
          if (!ds.is_ok())
            return ds;
        }
        return run_lm_head_and_sample(rt, rt.weights.final_mixer, rt.last_hc, 1,
                                      0, temperature, false, model_cfg_, s);
      };
      if (eng_cfg_.use_cuda_graph) {
        const GraphKey gk =
            make_graph_key(StepKind::DecodeVerify,
                           Qwen4GraphTag::DecodeSingleTail, 1, 1, slot_id);
        r_st = rt.graph_pool.launch_or_capture(gk, stream, run_decode_tail);
      } else {
        r_st = run_decode_tail(stream);
      }
    }
    if (!r_st.is_ok())
      return r_st;

    if (rank == 0) {
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.h_sample_out_pin.data(),
                                        rt.d_accepted_tokens, sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.h_sample_out_pin.data() + 1,
                                        rt.d_stop_flag, sizeof(uint32_t),
                                        cudaMemcpyDeviceToHost, stream));
    }
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
    return Status::ok();
  });
  if (!st.is_ok())
    return st;

  Qwen4HostTables::advance_ctx(sl.ple_ctx, &tok, 1);
  sl.active_tokens.push_back(tok);
  sl.main_kv_len += 1;
  sl.next_text_pos += 1;
  next_token_out = ranks[0]->h_sample_out_pin[0];
  sl.pending_tok = next_token_out;
  const bool hit_eos = (ranks[0]->h_sample_out_pin[1] != 0);

  EDGENG_TRY(sync_sparse_hotness_and_maybe_promote(&slot_id, 1));

  if (stats_out) {
    const auto t1 = std::chrono::steady_clock::now();
    stats_out->tokens_emitted = 1;
    stats_out->draft_tokens_proposed = 0;
    stats_out->draft_tokens_accepted = 0;
    stats_out->hit_eos = hit_eos;
    stats_out->elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats_out->ple_host_ms =
        std::chrono::duration<double, std::milli>(t_ple1 - t_ple0).count();
    stats_out->verify_ms =
        std::chrono::duration<double, std::milli>(t1 - t_ple1).count();
  }
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::mtp_step(
    int32_t num_draft_k, float temperature, std::vector<int32_t> &accepted_out,
    Qwen4StepStats *stats_out, int32_t slot_id, float top_p, int32_t top_k) {
  if (!has_mtp_ || num_draft_k <= 0) {
    int32_t tok = -1;
    auto st = decode_step(temperature, tok, stats_out, slot_id, top_p, top_k);
    if (st.is_ok())
      accepted_out.push_back(tok);
    return st;
  }
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  if (sl.pending_tok < 0) {
    return Status::error(-1, "mtp_step called before prefill");
  }
  const int32_t max_spec_k =
      use_dflash2_ ? std::min(eng_cfg_.max_mtp_k, dflash_cfg_.block_size - 1)
                   : eng_cfg_.max_mtp_k;
  const int32_t K = std::min(num_draft_k, max_spec_k);
  const int32_t W = K + 1;
  if (sl.main_kv_len + W > eng_cfg_.max_seq_len) {
    return Status::error(-1, "Sequence approaching max_seq_len");
  }
  auto page_st = ensure_slot_pages(
      slot_id, (sl.main_kv_len + W + kKvPageSize - 1) / kKvPageSize);
  if (!page_st.is_ok())
    return page_st;

  const auto t0 = std::chrono::steady_clock::now();
  const int32_t H = model_cfg_.hidden_size;
  auto &r0 = *ranks[0];

  std::array<int32_t, kMaxExchangeTokens> verify_tokens{};
  verify_tokens[0] = sl.pending_tok;

  bool use_whole_draft = false;
  if (use_dflash2_) {
    // Phase 1 (DFlash2): Single parallel block-diffusion pass proposing all K
    // draft tokens via 5L sliding-window GQA + dynamic conv + Host UVA
    // candidate selector. One captured CUDA Graph covers ALL context lengths!
    use_whole_draft = static_cast<bool>(embed_uva);
    r0.h_draft_tok_pin[0] = sl.pending_tok;
    r0.h_kv_lens_pin[0] = sl.main_kv_len;
    r0.h_temps_pin[0] = temperature;
    for (int32_t s = 0; s < K; ++s) {
      r0.h_rand_u_pin[s] = Impl::next_uniform(rng_state_);
    }

    auto st = workers.run_all([&](int rank, int dev_id) -> Status {
      CudaDeviceGuard guard(dev_id);
      auto &rt = *ranks[static_cast<size_t>(rank)];
      rt.bind_slot(slot_id);
      cudaStream_t stream = rt.stream.get();

      auto bst =
          rt.dflash2.bind_slots(std::span<const int32_t>{&slot_id, 1}, stream);
      if (!bst.is_ok())
        return bst;
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.dflash2.d_anchor_tokens, r0.h_draft_tok_pin.data(),
                          sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.dflash2.d_prefix_lens, r0.h_kv_lens_pin.data(),
                          sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_temperatures,
                                        r0.h_temps_pin.data(), sizeof(float),
                                        cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                                        static_cast<size_t>(K) * sizeof(float),
                                        cudaMemcpyHostToDevice, stream));

      ICommunicator *lm_comm_ptr =
          (rt.shard.lm_out_op == TransitionOp::TpTopKPacket &&
           rt.lm_comm != nullptr)
              ? rt.lm_comm->comm
              : nullptr;
      const int32_t lm_ws = (rt.shard.lm_out_op == TransitionOp::TpTopKPacket)
                                ? rt.shard.lm_tp_size
                                : 1;
      ICommunicator *df_comm =
          (rt.shard.dflash_out_op == TransitionOp::AllReduce &&
           rt.dflash_comm != nullptr)
              ? rt.dflash_comm->comm
              : nullptr;

      auto run_dflash_draft = [&](cudaStream_t cap_s) -> Status {
        const auto *emb_uva =
            reinterpret_cast<const __nv_bfloat16 *>(rt.d_embed_uva);
        auto ds = rt.dflash2.draft_step(
            /*batch_size=*/1, /*block_size=*/W, emb_uva, dflash_codebooks,
            rt.weights.lm_head, rt.weights.lm_head_draft,
            rt.weights.vocab_start, rt.weights.vocab_local, rt.lm_logits,
            rt.topk_ws, rt.local_pkts, rt.pkt_all, kMaxExchangeTokens,
            lm_comm_ptr, rt.shard.lm_tp_rank, lm_ws, df_comm, &rt.lin_ws,
            rt.d_rand_u, temperature, rt.d_draft_tokens, rt.d_draft_probs,
            cap_s, rt.d_temperatures);
        if (!ds.is_ok())
          return ds;
        if (rt.d_embed_uva != nullptr) {
          dflash2_fill_verify_embeds_kernel<<<W, 256, 0, cap_s>>>(
              rt.d_embed_uva, rt.dflash2.d_anchor_tokens, rt.d_draft_tokens, W,
              H, rt.embed_dev);
          EDGENG_CUDA_CHECK(cudaGetLastError());
        }
        return Status::ok();
      };

      Status r_st;
      if (eng_cfg_.use_cuda_graph && rt.d_embed_uva != nullptr) {
        const GraphKey gk = make_graph_key(
            StepKind::MtpDraft, Qwen4GraphTag::DFlash2SingleDraft, 1, W);
        r_st = rt.graph_pool.launch_or_capture(gk, stream, run_dflash_draft);
      } else {
        r_st = run_dflash_draft(stream);
      }
      if (!r_st.is_ok())
        return r_st;

      if (rank == 0) {
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.h_sample_out_pin.data(), rt.d_draft_tokens,
                            static_cast<size_t>(K) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream));
      }
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
      return Status::ok();
    });
    if (!st.is_ok())
      return st;

    for (int32_t s = 0; s < K; ++s) {
      verify_tokens[static_cast<size_t>(s + 1)] = r0.h_sample_out_pin[s];
    }
  } else {
    // Phase 1: Whole-Draft Single CUDA Graph for all K draft steps via UVA
    // embed_tokens lookup (eliminates K-1 host sync roundtrips & Phase-2 embed
    // H2D!). Falls back to per-step rollout only at the sparse/dense transition
    // boundary or when temperature > 0 / CUDA Graph disabled.
    const int32_t m_kv_end = sl.mtp_kv_len + K - 1;
    const auto whole_d_bkt = Impl::make_dev_kv_bucket(
        &m_kv_end, 1, 1, model_cfg_.indexer_budget, r0.attn_ws.max_comp_blocks);
    const bool same_regime =
        ((sl.mtp_kv_len + 1 <= model_cfg_.indexer_budget) ==
         (sl.mtp_kv_len + K <= model_cfg_.indexer_budget));
    use_whole_draft = eng_cfg_.use_cuda_graph && static_cast<bool>(embed_uva) &&
                      whole_d_bkt.active && same_regime;

    if (use_whole_draft) {
      const int32_t m_kv0 = sl.mtp_kv_len;
      const int32_t m_pos0 =
          m_kv0 + sl.mrope_pos_delta + eng_cfg_.mtp_pos_offset;
      host_tables.lookup_embed(&verify_tokens[0], 1, r0.h_embed_pin.data());
      r0.h_slot_pin[0] =
          sl.page_table[static_cast<size_t>(m_kv0 >> 4)] * kKvPageSize +
          (m_kv0 & 15);
      r0.h_pos_pin[0] = m_pos0;
      r0.h_pos_pin[1] = m_pos0;
      r0.h_pos_pin[2] = m_pos0;
      r0.h_kv_lens_pin[0] = m_kv0;
      r0.h_temps_pin[0] = temperature;
      r0.h_top_p_pin[0] = top_p;
      r0.h_top_k_pin[0] = top_k;
      for (int32_t s = 0; s < K; ++s) {
        r0.h_rand_u_pin[s] = Impl::next_uniform(rng_state_);
        r0.h_rand_u_res_pin[s] = Impl::next_uniform(rng_state_);
      }

      auto st = workers.run_all([&](int rank, int dev_id) -> Status {
        CudaDeviceGuard guard(dev_id);
        auto &rt = *ranks[static_cast<size_t>(rank)];
        rt.bind_slot(slot_id);
        cudaStream_t stream = rt.stream.get();

        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin.data(),
                            static_cast<size_t>(H) * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                                          3 * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_slot_mapping,
                                          r0.h_slot_pin.data(), sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                            static_cast<size_t>(K) * sizeof(float),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_rand_u_res, r0.h_rand_u_res_pin.data(),
                            static_cast<size_t>(K) * sizeof(float),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_temperatures,
                                          r0.h_temps_pin.data(), sizeof(float),
                                          cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_p, r0.h_top_p_pin.data(),
                                          sizeof(float), cudaMemcpyHostToDevice,
                                          stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_k, r0.h_top_k_pin.data(),
                                          sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_kv_lens, r0.h_kv_lens_pin.data(),
                                          sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream));

        const uint32_t draft_vid =
            static_cast<uint32_t>(whole_d_bkt.bucket_key) |
            (rt.active_has_host_pages ? (1u << 31) : 0u);
        const GraphKey gk =
            make_graph_key(StepKind::MtpDraft, Qwen4GraphTag::MtpSingleWholeK,
                           1, K, slot_id, draft_vid);
        Qwen4DraftUvaSlots uva_slots;
        uva_slots.page_tables[0] = rt.page_table;
        uva_slots.batch_size = 1;

        auto r_st = rt.graph_pool.launch_or_capture(
            gk, stream, [&](cudaStream_t cap_s) -> Status {
              for (int32_t s = 0; s < K; ++s) {
                const __nv_bfloat16 *emb_s =
                    rt.embed_dev + static_cast<size_t>(s) * H;
                const __nv_bfloat16 *hc_s = (s == 0) ? rt.last_hc : rt.mtp_hc;
                auto ds = run_mtp_draft_step_on_stream(
                    rt, emb_s, hc_s, m_kv_end, temperature, s, model_cfg_,
                    cap_s, &whole_d_bkt);
                if (!ds.is_ok())
                  return ds;
                ds = launch_qwen4_uva_draft_prep(
                    {.d_embed_uva = rt.d_embed_uva,
                     .vocab_size = model_cfg_.vocab_size,
                     .hidden_size = H,
                     .d_sampled_tokens = rt.d_accepted_tokens,
                     .d_draft_tokens = rt.d_draft_tokens,
                     .verify_embed_dev = rt.embed_dev,
                     .d_kv_lens = rt.d_kv_lens,
                     .d_pos_ids = rt.d_pos_ids,
                     .d_slot_mapping = rt.d_slot_mapping,
                     .slots = uva_slots,
                     .draft_step = s,
                     .K = K,
                     .W = W,
                     .advance_state = (s + 1 < K)},
                    cap_s);
                if (!ds.is_ok())
                  return ds;
              }
              return Status::ok();
            });
        if (!r_st.is_ok())
          return r_st;

        if (rank == 0) {
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.h_sample_out_pin.data(), rt.d_draft_tokens,
                              static_cast<size_t>(K) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, stream));
        }
        EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
        return Status::ok();
      });
      if (!st.is_ok())
        return st;

      for (int32_t s = 0; s < K; ++s) {
        verify_tokens[static_cast<size_t>(s + 1)] = r0.h_sample_out_pin[s];
      }
    } else {
      for (int32_t s = 0; s < K; ++s) {
        const int32_t cur_tok = verify_tokens[static_cast<size_t>(s)];
        const int32_t m_kv_before = sl.mtp_kv_len + s;
        const int32_t m_pos =
            m_kv_before + sl.mrope_pos_delta + eng_cfg_.mtp_pos_offset;
        const float u_d = Impl::next_uniform(rng_state_);

        host_tables.lookup_embed(&cur_tok, 1, r0.h_embed_pin.data());
        r0.h_slot_pin[0] =
            sl.page_table[static_cast<size_t>(m_kv_before >> 4)] * kKvPageSize +
            (m_kv_before & 15);
        r0.h_pos_pin[0] = m_pos;
        r0.h_pos_pin[1] = m_pos;
        r0.h_pos_pin[2] = m_pos;
        r0.h_rand_u_pin[0] = u_d;
        r0.h_rand_u_res_pin[0] = Impl::next_uniform(rng_state_);
        r0.h_temps_pin[0] = temperature;
        r0.h_top_p_pin[0] = top_p;
        r0.h_top_k_pin[0] = top_k;
        r0.h_kv_lens_pin[0] = m_kv_before;
        const auto d_bkt = Impl::make_dev_kv_bucket(&m_kv_before, 1, 1,
                                                    model_cfg_.indexer_budget,
                                                    r0.attn_ws.max_comp_blocks);

        auto st = workers.run_all([&](int rank, int dev_id) -> Status {
          CudaDeviceGuard guard(dev_id);
          auto &rt = *ranks[static_cast<size_t>(rank)];
          rt.bind_slot(slot_id);
          cudaStream_t stream = rt.stream.get();

          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin.data(),
                              static_cast<size_t>(H) * sizeof(uint16_t),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                                            3 * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin.data(),
                              sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                                            sizeof(float),
                                            cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_rand_u_res, r0.h_rand_u_res_pin.data(),
                              sizeof(float), cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_temperatures, r0.h_temps_pin.data(),
                              sizeof(float), cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_p, r0.h_top_p_pin.data(),
                                            sizeof(float),
                                            cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_k, r0.h_top_k_pin.data(),
                                            sizeof(int32_t),
                                            cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_kv_lens, r0.h_kv_lens_pin.data(),
                              sizeof(int32_t), cudaMemcpyHostToDevice, stream));

          const __nv_bfloat16 *hc_in = (s == 0) ? rt.last_hc : rt.mtp_hc;
          auto r_st = run_mtp_layer(
              rt, rt.embed_dev, hc_in, m_kv_before, 1, /*do_sample=*/true,
              temperature, s, eng_cfg_.use_cuda_graph, model_cfg_, &d_bkt);
          if (!r_st.is_ok())
            return r_st;

          if (rank == 0) {
            EDGENG_CUDA_CHECK(cudaMemcpyAsync(
                rt.h_sample_out_pin.data(), rt.d_accepted_tokens,
                sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
          }
          EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
          return Status::ok();
        });
        if (!st.is_ok())
          return st;

        verify_tokens[static_cast<size_t>(s + 1)] = r0.h_sample_out_pin[0];
      }
    }
  }
  const auto t_after_draft = std::chrono::steady_clock::now();

  if (!use_whole_draft) {
    host_tables.lookup_embed(verify_tokens.data(), W, r0.h_embed_pin.data());
  }
  if (host_tables.has_ple()) {
    host_tables.lookup_ple_ngram(verify_tokens.data(), W, sl.ple_ctx,
                                 r0.h_ple_pin.data());
  }
  const auto t_after_ple = std::chrono::steady_clock::now();
  const int32_t kv_before = sl.main_kv_len;
  const bool fuse_mtp_catchup =
      has_builtin_mtp_ && (sl.mtp_kv_len + 1 == sl.main_kv_len);
  for (int32_t i = 0; i < W; ++i) {
    const int32_t lpos = kv_before + i;
    r0.h_slot_pin[i] =
        sl.page_table[static_cast<size_t>(lpos >> 4)] * kKvPageSize +
        (lpos & 15);
    r0.h_pos_pin[0 * W + i] = sl.next_text_pos + i;
    r0.h_pos_pin[1 * W + i] = sl.next_text_pos + i;
    r0.h_pos_pin[2 * W + i] = sl.next_text_pos + i;
    r0.h_rand_u_pin[i] = Impl::next_uniform(rng_state_);
    r0.h_rand_u_res_pin[i] = Impl::next_uniform(rng_state_);
  }
  r0.h_temps_pin[0] = temperature;
  r0.h_top_p_pin[0] = top_p;
  r0.h_top_k_pin[0] = top_k;
  if (!use_whole_draft) {
    for (int32_t j = 0; j < K; ++j) {
      r0.h_draft_tok_pin[j] = verify_tokens[static_cast<size_t>(j + 1)];
    }
  }
  r0.h_kv_lens_pin[0] = kv_before;
  const auto v_bkt = Impl::make_dev_kv_bucket(
      &kv_before, 1, W, model_cfg_.indexer_budget, r0.attn_ws.max_comp_blocks);

  auto st = workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rt = *ranks[static_cast<size_t>(rank)];
    rt.bind_slot(slot_id);
    cudaStream_t stream = rt.stream.get();

    if (!use_whole_draft) {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin.data(),
                          static_cast<size_t>(W) * H * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.d_draft_tokens, r0.h_draft_tok_pin.data(),
                          static_cast<size_t>(K) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));
    }
    if (host_tables.has_ple()) {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.ple_emb_dev, r0.h_ple_pin.data(),
                          static_cast<size_t>(W) * H * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, stream));
    }
    EDGENG_CUDA_CHECK(
        cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                        static_cast<size_t>(W) * 3 * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin.data(),
                                      static_cast<size_t>(W) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                                      static_cast<size_t>(W) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u_res,
                                      r0.h_rand_u_res_pin.data(),
                                      static_cast<size_t>(W) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_temperatures, r0.h_temps_pin.data(),
                                      sizeof(float), cudaMemcpyHostToDevice,
                                      stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_p, r0.h_top_p_pin.data(),
                                      sizeof(float), cudaMemcpyHostToDevice,
                                      stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_k, r0.h_top_k_pin.data(),
                                      sizeof(int32_t), cudaMemcpyHostToDevice,
                                      stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_kv_lens, r0.h_kv_lens_pin.data(),
                                      sizeof(int32_t), cudaMemcpyHostToDevice,
                                      stream));

    auto run_verify_tail = [&](cudaStream_t s) -> Status {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.hc_verify, rt.x_hc,
                          static_cast<size_t>(W) * model_cfg_.hc_hidden_size() *
                              sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToDevice, s));
      auto vs = run_lm_head_and_sample(rt, rt.weights.final_mixer, rt.x_hc, W,
                                       K, temperature, false, model_cfg_, s);
      if (!vs.is_ok())
        return vs;
      vs = run_fast_commit_on_rank(rt, W, model_cfg_, s);
      if (!vs.is_ok())
        return vs;
      if (fuse_mtp_catchup) {
        // Fused KV-only MTP catch-up gated on device by `*d_num_accept - 1`:
        // eliminates Phase-3 eager launch + host sync roundtrip completely!
        vs = run_mtp_kv_only(
            rt, rt.embed_dev + H, rt.hc_verify, kv_before, K, model_cfg_, s,
            /*d_kv_ptr=*/rt.d_kv_lens, /*d_valid_accept=*/rt.d_num_accept,
            /*pos_stride=*/W, /*pos_offset=*/eng_cfg_.mtp_pos_offset);
      } else if (rt.dflash2.active) {
        // Fused device-gated DFlash2 context KV commit inside Verify Graph:
        // materializes exact `d_num_accept` accepted rows into the 5L sliding
        // ring buffer with zero host sync or Phase-3 catch-up!
        vs = rt.dflash2.materialize_context_kv_single(
            slot_id, W, kv_before, /*d_pos_start=*/rt.d_kv_lens,
            /*d_num_valid=*/rt.d_num_accept, &rt.lin_ws, s);
      }
      return vs;
    };

    Status r_st;
    if (eng_cfg_.use_cuda_graph && v_bkt.active) {
      const uint32_t vid =
          static_cast<uint32_t>(
              v_bkt.bucket_key |
              (eng_cfg_.force_fp32_gdn_verify ? (1 << 12) : 0) |
              (fuse_mtp_catchup ? (1 << 13) : 0)) |
          (rt.active_has_host_pages ? (1u << 31) : 0u);
      const GraphKey gk =
          make_graph_key(StepKind::DecodeVerify,
                         Qwen4GraphTag::VerifySingleWhole, 1, W, slot_id, vid);
      r_st = rt.graph_pool.launch_or_capture(
          gk, stream, [&](cudaStream_t cap_s) -> Status {
            auto ws = launch_qwen4_init_hc(rt.embed_dev, rt.x_hc, W, H, cap_s);
            if (!ws.is_ok())
              return ws;
            bool p_flag = false;
            ws = run_main_layer_range(
                rt, 0, model_cfg_.num_hidden_layers, W, kv_before,
                /*update_state=*/false, eng_cfg_.force_fp32_gdn_verify, p_flag,
                model_cfg_, cap_s, &v_bkt);
            if (!ws.is_ok())
              return ws;
            if (p_flag) {
              ws = launch_mhc_post_inject(rt.x_hc, rt.sub_out_reduced, nullptr,
                                          rt.shared_out, rt.shared_gate_logit,
                                          rt.alpha_inj, W, H, cap_s);
              if (!ws.is_ok())
                return ws;
            }
            return run_verify_tail(cap_s);
          });
    } else {
      r_st = run_main_40_layers(rt, W, kv_before, /*update_state=*/false,
                                eng_cfg_, model_cfg_);
      if (!r_st.is_ok())
        return r_st;
      if (eng_cfg_.use_cuda_graph) {
        const GraphKey gk = make_graph_key(
            StepKind::DecodeVerify, Qwen4GraphTag::VerifySingleTail, 1, W,
            slot_id, fuse_mtp_catchup ? 1u : 0u);
        r_st = rt.graph_pool.launch_or_capture(gk, stream, run_verify_tail);
      } else {
        r_st = run_verify_tail(stream);
      }
    }
    if (!r_st.is_ok())
      return r_st;

    if (rank == 0) {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.h_sample_out_pin.data(), rt.d_accepted_tokens,
                          static_cast<size_t>(W) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.h_sample_out_pin.data() + W,
                                        rt.d_num_accept, sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.h_sample_out_pin.data() + W + 1,
                                        rt.d_stop_flag, sizeof(uint32_t),
                                        cudaMemcpyDeviceToHost, stream));
    }
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
    return Status::ok();
  });
  if (!st.is_ok())
    return st;

  const auto t_after_verify = std::chrono::steady_clock::now();
  const int32_t n_accept = std::clamp(r0.h_sample_out_pin[W], 1, W);
  const bool hit_eos = (r0.h_sample_out_pin[W + 1] != 0);

  for (int32_t i = 0; i < n_accept; ++i) {
    accepted_out.push_back(r0.h_sample_out_pin[i]);
  }

  Qwen4HostTables::advance_ctx(sl.ple_ctx, verify_tokens.data(), n_accept);
  sl.active_tokens.insert(sl.active_tokens.end(), verify_tokens.data(),
                          verify_tokens.data() + n_accept);
  sl.main_kv_len += n_accept;
  sl.next_text_pos += n_accept;
  sl.pending_tok = r0.h_sample_out_pin[n_accept - 1];

  if (has_builtin_mtp_ && !fuse_mtp_catchup && n_accept > 1) {
    const int32_t catch_n = n_accept - 1;
    const int32_t m_before = sl.mtp_kv_len + 1;
    for (int32_t i = 0; i < catch_n; ++i) {
      const int32_t lpos = m_before + i;
      r0.h_slot_pin[i] =
          sl.page_table[static_cast<size_t>(lpos >> 4)] * kKvPageSize +
          (lpos & 15);
      const int32_t p =
          m_before + i + sl.mrope_pos_delta + eng_cfg_.mtp_pos_offset;
      r0.h_pos_pin[0 * catch_n + i] = p;
      r0.h_pos_pin[1 * catch_n + i] = p;
      r0.h_pos_pin[2 * catch_n + i] = p;
    }
    st = workers.run_all([&](int rank, int dev_id) -> Status {
      CudaDeviceGuard guard(dev_id);
      auto &rt = *ranks[static_cast<size_t>(rank)];
      rt.bind_slot(slot_id);
      cudaStream_t stream = rt.stream.get();

      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                          static_cast<size_t>(catch_n) * 3 * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin.data(),
                          static_cast<size_t>(catch_n) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));

      auto r_st = run_mtp_kv_only(rt, rt.embed_dev + H, rt.hc_verify, m_before,
                                  catch_n, model_cfg_, stream);
      if (!r_st.is_ok())
        return r_st;
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
      return Status::ok();
    });
    if (!st.is_ok())
      return st;
  }
  if (has_builtin_mtp_) {
    sl.mtp_kv_len += n_accept;
  }

  EDGENG_TRY(sync_sparse_hotness_and_maybe_promote(&slot_id, 1));

  if (stats_out) {
    const auto t1 = std::chrono::steady_clock::now();
    stats_out->tokens_emitted = n_accept;
    stats_out->draft_tokens_proposed = K;
    stats_out->draft_tokens_accepted = n_accept - 1;
    stats_out->hit_eos = hit_eos;
    stats_out->elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats_out->draft_ms =
        std::chrono::duration<double, std::milli>(t_after_draft - t0).count();
    stats_out->ple_host_ms =
        std::chrono::duration<double, std::milli>(t_after_ple - t_after_draft)
            .count();
    stats_out->verify_ms =
        std::chrono::duration<double, std::milli>(t_after_verify - t_after_ple)
            .count();
    stats_out->catchup_ms =
        std::chrono::duration<double, std::milli>(t1 - t_after_verify).count();
  }
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::step_batch(
    const std::vector<BatchedStepItem> &items,
    std::vector<BackendStepOutput> &outs) {
  const int32_t B = static_cast<int32_t>(items.size());
  outs.assign(static_cast<size_t>(B), BackendStepOutput{});
  if (B == 0)
    return Status::ok();

  // Fast single-slot path: preserves 100% full CUDA Graph speed for B == 1!
  if (B == 1) {
    Qwen4StepStats stats;
    Status st;
    if (has_mtp_ && items[0].mtp_k > 0) {
      st = mtp_step(items[0].mtp_k, items[0].temperature, outs[0].token_ids,
                    &stats, items[0].slot_id, items[0].top_p, items[0].top_k);
    } else {
      int32_t tok = -1;
      st = decode_step(items[0].temperature, tok, &stats, items[0].slot_id,
                       items[0].top_p, items[0].top_k);
      if (st.is_ok())
        outs[0].token_ids.push_back(tok);
    }
    if (!st.is_ok())
      return st;
    outs[0].draft_proposed = stats.draft_tokens_proposed;
    outs[0].draft_accepted = stats.draft_tokens_accepted;
    outs[0].hit_eos = stats.hit_eos;
    outs[0].elapsed_ms = stats.elapsed_ms;
    return Status::ok();
  }

  if (B > kMaxBatchSlots) {
    return Status::error(-1, "step_batch exceeds max_batch_slots");
  }

  // Cap uniform K so total batched verify tokens T = B * (K + 1) <= 8!
  const int32_t max_k_for_b = (kMaxExchangeTokens / B) - 1;
  const int32_t max_spec_k =
      use_dflash2_ ? std::min(eng_cfg_.max_mtp_k, dflash_cfg_.block_size - 1)
                   : eng_cfg_.max_mtp_k;
  int32_t K = has_mtp_ ? std::min(max_spec_k, max_k_for_b) : 0;
  for (const auto &it : items) {
    K = std::min(K, std::max(0, it.mtp_k));
  }
  const int32_t W = K + 1;
  const int32_t T = B * W;
  const int32_t H = model_cfg_.hidden_size;
  const int32_t hc_dim = model_cfg_.hc_hidden_size();
  const auto t0 = std::chrono::steady_clock::now();

  std::array<int32_t, kMaxBatchSlots> slot_ids{};
  std::array<int32_t, kMaxBatchSlots> kv_lens{};
  std::array<int32_t, kMaxBatchSlots> mtp_kv_lens{};
  std::array<float, kMaxBatchSlots> temps{};
  std::array<float, kMaxBatchSlots> top_ps{};
  std::array<int32_t, kMaxBatchSlots> top_ks{};
  std::array<std::array<int32_t, kMaxExchangeTokens>, kMaxBatchSlots>
      verify_tokens{};

  for (int32_t b = 0; b < B; ++b) {
    const int32_t sid = items[static_cast<size_t>(b)].slot_id;
    if (sid < 0 || sid >= static_cast<int32_t>(slots_.size())) {
      return Status::error(-1, "Invalid slot_id in step_batch");
    }
    const auto &sl = slots_[static_cast<size_t>(sid)];
    if (sl.pending_tok < 0) {
      return Status::error(-1, "step_batch called on unprefilled slot");
    }
    if (sl.main_kv_len + W > eng_cfg_.max_seq_len) {
      return Status::error(-1, "Sequence reached max_seq_len in step_batch");
    }
    auto page_st = ensure_slot_pages(
        sid, (sl.main_kv_len + W + kKvPageSize - 1) / kKvPageSize);
    if (!page_st.is_ok())
      return page_st;
    slot_ids[static_cast<size_t>(b)] = sid;
    kv_lens[static_cast<size_t>(b)] = sl.main_kv_len;
    mtp_kv_lens[static_cast<size_t>(b)] = sl.mtp_kv_len;
    temps[static_cast<size_t>(b)] = items[static_cast<size_t>(b)].temperature;
    top_ps[static_cast<size_t>(b)] = items[static_cast<size_t>(b)].top_p;
    top_ks[static_cast<size_t>(b)] = items[static_cast<size_t>(b)].top_k;
    verify_tokens[static_cast<size_t>(b)][0] = sl.pending_tok;
  }

  auto &r0 = *ranks[0];

  int32_t slot_mask = 0;
  bool fuse_mtp_catchup = (has_builtin_mtp_ && K > 0);
  for (int32_t b = 0; b < B; ++b) {
    slot_mask |= ((slot_ids[b] & 3) << (2 * b));
    r0.h_temps_pin[b] = temps[static_cast<size_t>(b)];
    r0.h_top_p_pin[b] = top_ps[static_cast<size_t>(b)];
    r0.h_top_k_pin[b] = top_ks[static_cast<size_t>(b)];
    if (has_builtin_mtp_ &&
        slots_[static_cast<size_t>(slot_ids[b])].mtp_kv_len + 1 !=
            slots_[static_cast<size_t>(slot_ids[b])].main_kv_len) {
      fuse_mtp_catchup = false;
    }
  }

  // ==========================================================================
  // Phase 1: Batched Speculative Draft (DFlash2 parallel OR 1L MTP K steps)
  // ==========================================================================
  bool used_whole_draft = false;
  if (K > 0 && use_dflash2_) {
    used_whole_draft = static_cast<bool>(embed_uva);
    for (int32_t b = 0; b < B; ++b) {
      r0.h_draft_tok_pin[b] = verify_tokens[static_cast<size_t>(b)][0];
      r0.h_kv_lens_pin[b] = kv_lens[static_cast<size_t>(b)];
      for (int32_t s = 0; s < K; ++s) {
        r0.h_rand_u_pin[b * K + s] = Impl::next_uniform(rng_state_);
      }
    }

    auto st = workers.run_all([&](int rank, int dev_id) -> Status {
      CudaDeviceGuard guard(dev_id);
      auto &rt = *ranks[static_cast<size_t>(rank)];
      cudaStream_t stream = rt.stream.get();

      auto bst = rt.dflash2.bind_slots(
          std::span<const int32_t>{slot_ids.data(), static_cast<size_t>(B)},
          stream);
      if (!bst.is_ok())
        return bst;
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.dflash2.d_anchor_tokens, r0.h_draft_tok_pin.data(),
                          static_cast<size_t>(B) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.dflash2.d_prefix_lens, r0.h_kv_lens_pin.data(),
                          static_cast<size_t>(B) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_temperatures,
                                        r0.h_temps_pin.data(),
                                        static_cast<size_t>(B) * sizeof(float),
                                        cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                          static_cast<size_t>(B * K) * sizeof(float),
                          cudaMemcpyHostToDevice, stream));

      ICommunicator *lm_comm_ptr =
          (rt.shard.lm_out_op == TransitionOp::TpTopKPacket &&
           rt.lm_comm != nullptr)
              ? rt.lm_comm->comm
              : nullptr;
      const int32_t lm_ws = (rt.shard.lm_out_op == TransitionOp::TpTopKPacket)
                                ? rt.shard.lm_tp_size
                                : 1;
      ICommunicator *df_comm =
          (rt.shard.dflash_out_op == TransitionOp::AllReduce &&
           rt.dflash_comm != nullptr)
              ? rt.dflash_comm->comm
              : nullptr;

      auto run_dflash_batch = [&](cudaStream_t cap_s) -> Status {
        const auto *emb_uva =
            reinterpret_cast<const __nv_bfloat16 *>(rt.d_embed_uva);
        auto ds = rt.dflash2.draft_step(
            B, W, emb_uva, dflash_codebooks, rt.weights.lm_head,
            rt.weights.lm_head_draft, rt.weights.vocab_start,
            rt.weights.vocab_local, rt.lm_logits, rt.topk_ws, rt.local_pkts,
            rt.pkt_all, kMaxExchangeTokens, lm_comm_ptr, rt.shard.lm_tp_rank,
            lm_ws, df_comm, &rt.lin_ws, rt.d_rand_u, 0.0f, rt.d_draft_tokens,
            rt.d_draft_probs, cap_s, rt.d_temperatures);
        if (!ds.is_ok())
          return ds;
        if (rt.d_embed_uva != nullptr) {
          dflash2_fill_verify_embeds_kernel<<<T, 256, 0, cap_s>>>(
              rt.d_embed_uva, rt.dflash2.d_anchor_tokens, rt.d_draft_tokens, W,
              H, rt.embed_dev);
          EDGENG_CUDA_CHECK(cudaGetLastError());
        }
        return Status::ok();
      };

      Status r_st;
      if (eng_cfg_.use_cuda_graph && rt.d_embed_uva != nullptr) {
        const GraphKey gk = make_graph_key(
            StepKind::MtpDraft, Qwen4GraphTag::DFlash2BatchDraft, B, T, W);
        r_st = rt.graph_pool.launch_or_capture(gk, stream, run_dflash_batch);
      } else {
        r_st = run_dflash_batch(stream);
      }
      if (!r_st.is_ok())
        return r_st;

      if (rank == 0) {
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.h_sample_out_pin.data(), rt.d_draft_tokens,
                            static_cast<size_t>(B * K) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream));
      }
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
      return Status::ok();
    });
    if (!st.is_ok())
      return st;

    for (int32_t b = 0; b < B; ++b) {
      for (int32_t s = 0; s < K; ++s) {
        verify_tokens[static_cast<size_t>(b)][static_cast<size_t>(s + 1)] =
            r0.h_sample_out_pin[b * K + s];
      }
    }
  } else if (K > 0) {
    std::array<int32_t, kMaxBatchSlots> ones{};
    std::array<int32_t, kMaxBatchSlots> m_kv_end{};
    bool same_regime = true;
    for (int32_t b = 0; b < B; ++b) {
      ones[static_cast<size_t>(b)] = 1;
      const int32_t mkv0 = slots_[static_cast<size_t>(slot_ids[b])].mtp_kv_len;
      m_kv_end[static_cast<size_t>(b)] = mkv0 + K - 1;
      if ((mkv0 + 1 <= model_cfg_.indexer_budget) !=
          (mkv0 + K <= model_cfg_.indexer_budget)) {
        same_regime = false;
      }
    }

    const auto whole_d_bkt = Impl::make_dev_kv_bucket(
        m_kv_end.data(), B, 1, model_cfg_.indexer_budget,
        r0.attn_ws.max_comp_blocks);
    const bool can_whole_draft = eng_cfg_.use_cuda_graph &&
                                 static_cast<bool>(embed_uva) &&
                                 whole_d_bkt.active && same_regime;

    if (can_whole_draft) {
      used_whole_draft = true;
      std::array<int32_t, kMaxBatchSlots> cur_toks{};
      for (int32_t b = 0; b < B; ++b) {
        const auto &sl = slots_[static_cast<size_t>(slot_ids[b])];
        cur_toks[static_cast<size_t>(b)] =
            verify_tokens[static_cast<size_t>(b)][0];
        const int32_t mkv = sl.mtp_kv_len;
        const int32_t mpos = mkv + sl.mrope_pos_delta + eng_cfg_.mtp_pos_offset;
        r0.h_slot_pin[b] =
            sl.page_table[static_cast<size_t>(mkv >> 4)] * kKvPageSize +
            (mkv & 15);
        r0.h_kv_lens_pin[b] = mkv;
        r0.h_pos_pin[b * 3 + 0] = mpos;
        r0.h_pos_pin[b * 3 + 1] = mpos;
        r0.h_pos_pin[b * 3 + 2] = mpos;
        for (int32_t s = 0; s < K; ++s) {
          r0.h_rand_u_pin[s * B + b] = Impl::next_uniform(rng_state_);
          r0.h_rand_u_res_pin[s * B + b] = Impl::next_uniform(rng_state_);
        }
      }
      host_tables.lookup_embed(cur_toks.data(), B, r0.h_embed_pin.data());

      auto st = workers.run_all([&](int rank, int dev_id) -> Status {
        CudaDeviceGuard guard(dev_id);
        auto &rt = *ranks[static_cast<size_t>(rank)];
        cudaStream_t stream = rt.stream.get();

        __nv_bfloat16 *draft_emb_buf =
            rt.embed_dev + static_cast<size_t>(32) * H;
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(draft_emb_buf, r0.h_embed_pin.data(),
                            static_cast<size_t>(B) * H * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                            static_cast<size_t>(B) * 3 * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin.data(),
                            static_cast<size_t>(B) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                            static_cast<size_t>(B * K) * sizeof(float),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_rand_u_res, r0.h_rand_u_res_pin.data(),
                            static_cast<size_t>(B * K) * sizeof(float),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_temperatures, r0.h_temps_pin.data(),
                            static_cast<size_t>(B) * sizeof(float),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_top_p, r0.h_top_p_pin.data(),
                            static_cast<size_t>(B) * sizeof(float),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_top_k, r0.h_top_k_pin.data(),
                            static_cast<size_t>(B) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_kv_lens, r0.h_kv_lens_pin.data(),
                            static_cast<size_t>(B) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream));

        bool any_host_draft = false;
        for (int32_t b = 0; b < B; ++b) {
          if (rt.slots[static_cast<size_t>(slot_ids[b])].has_host_pages)
            any_host_draft = true;
        }
        const GraphKey gk = make_graph_key(
            StepKind::MtpDraft, Qwen4GraphTag::MtpBatchWholeK, B, K, 0,
            static_cast<uint32_t>(slot_mask | (whole_d_bkt.bucket_key << 8)) |
                (any_host_draft ? (1u << 31) : 0u));
        Qwen4DraftUvaSlots uva_slots;
        uva_slots.batch_size = B;
        for (int32_t b = 0; b < B; ++b) {
          uva_slots.page_tables[b] =
              rt.slots[static_cast<size_t>(slot_ids[b])].d_page_table;
        }

        auto r_st = rt.graph_pool.launch_or_capture(
            gk, stream, [&](cudaStream_t cap_s) -> Status {
              // Seed verify_embed_dev[b * W + 0] from initial pending_tok
              // embeddings already in draft_emb_buf[b].
              for (int32_t b = 0; b < B; ++b) {
                EDGENG_CUDA_CHECK(cudaMemcpyAsync(
                    rt.embed_dev + static_cast<size_t>(b * W) * H,
                    draft_emb_buf + static_cast<size_t>(b) * H,
                    static_cast<size_t>(H) * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, cap_s));
              }
              for (int32_t s = 0; s < K; ++s) {
                auto ds = run_mtp_draft_step_batch_on_stream(
                    rt, draft_emb_buf, slot_ids.data(), m_kv_end.data(),
                    ones.data(), B, temps.data(), s, K, model_cfg_, cap_s,
                    &whole_d_bkt);
                if (!ds.is_ok())
                  return ds;
                ds = launch_qwen4_uva_draft_prep(
                    {.d_embed_uva = rt.d_embed_uva,
                     .vocab_size = model_cfg_.vocab_size,
                     .hidden_size = H,
                     .d_sampled_tokens = rt.d_accepted_tokens,
                     .d_draft_tokens = rt.d_draft_tokens,
                     .draft_embed_dev = (s + 1 < K) ? draft_emb_buf : nullptr,
                     .verify_embed_dev = rt.embed_dev,
                     .d_kv_lens = rt.d_kv_lens,
                     .d_pos_ids = rt.d_pos_ids,
                     .d_slot_mapping = rt.d_slot_mapping,
                     .slots = uva_slots,
                     .draft_step = s,
                     .K = K,
                     .W = W,
                     .advance_state = (s + 1 < K)},
                    cap_s);
                if (!ds.is_ok())
                  return ds;
              }
              return Status::ok();
            });
        if (!r_st.is_ok())
          return r_st;

        if (rank == 0) {
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.h_sample_out_pin.data(), rt.d_draft_tokens,
                              static_cast<size_t>(B * K) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, stream));
        }
        EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
        return Status::ok();
      });
      if (!st.is_ok())
        return st;

      for (int32_t b = 0; b < B; ++b) {
        for (int32_t s = 0; s < K; ++s) {
          verify_tokens[static_cast<size_t>(b)][static_cast<size_t>(s + 1)] =
              r0.h_sample_out_pin[b * K + s];
        }
      }
    } else {
      for (int32_t s = 0; s < K; ++s) {
        std::array<int32_t, kMaxBatchSlots> cur_toks{};
        std::array<int32_t, kMaxBatchSlots> m_kv_cur{};
        for (int32_t b = 0; b < B; ++b) {
          const auto &sl = slots_[static_cast<size_t>(slot_ids[b])];
          cur_toks[static_cast<size_t>(b)] =
              verify_tokens[static_cast<size_t>(b)][static_cast<size_t>(s)];
          const int32_t mkv = sl.mtp_kv_len + s;
          const int32_t mpos =
              mkv + sl.mrope_pos_delta + eng_cfg_.mtp_pos_offset;
          m_kv_cur[static_cast<size_t>(b)] = mkv;
          r0.h_slot_pin[b] =
              sl.page_table[static_cast<size_t>(mkv >> 4)] * kKvPageSize +
              (mkv & 15);
          r0.h_kv_lens_pin[b] = mkv;
          // Slot-major [B, 3, 1] layout matches d_pos_ids + tok_off * 3!
          r0.h_pos_pin[b * 3 + 0] = mpos;
          r0.h_pos_pin[b * 3 + 1] = mpos;
          r0.h_pos_pin[b * 3 + 2] = mpos;
          r0.h_rand_u_pin[b] = Impl::next_uniform(rng_state_);
          r0.h_rand_u_res_pin[b] = Impl::next_uniform(rng_state_);
        }
        host_tables.lookup_embed(cur_toks.data(), B, r0.h_embed_pin.data());
        const auto d_bkt = Impl::make_dev_kv_bucket(m_kv_cur.data(), B, 1,
                                                    model_cfg_.indexer_budget,
                                                    r0.attn_ws.max_comp_blocks);

        auto st = workers.run_all([&](int rank, int dev_id) -> Status {
          CudaDeviceGuard guard(dev_id);
          auto &rt = *ranks[static_cast<size_t>(rank)];
          cudaStream_t stream = rt.stream.get();

          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin.data(),
                              static_cast<size_t>(B) * H * sizeof(uint16_t),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                              static_cast<size_t>(B) * 3 * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin.data(),
                              static_cast<size_t>(B) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                              static_cast<size_t>(B) * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_rand_u_res, r0.h_rand_u_res_pin.data(),
                              static_cast<size_t>(B) * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_temperatures, r0.h_temps_pin.data(),
                              static_cast<size_t>(B) * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_top_p, r0.h_top_p_pin.data(),
                              static_cast<size_t>(B) * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_top_k, r0.h_top_k_pin.data(),
                              static_cast<size_t>(B) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_kv_lens, r0.h_kv_lens_pin.data(),
                              static_cast<size_t>(B) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));

          auto r_st = run_mtp_layer_batch(
              rt, rt.embed_dev, rt.batch_hc_in, slot_ids.data(),
              m_kv_cur.data(), ones.data(), B, B, /*do_sample=*/true,
              temps.data(), s, K, eng_cfg_.use_cuda_graph, model_cfg_, &d_bkt);
          if (!r_st.is_ok())
            return r_st;

          if (rank == 0) {
            EDGENG_CUDA_CHECK(cudaMemcpyAsync(
                rt.h_sample_out_pin.data(), rt.d_accepted_tokens,
                static_cast<size_t>(B) * sizeof(int32_t),
                cudaMemcpyDeviceToHost, stream));
          }
          EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
          return Status::ok();
        });
        if (!st.is_ok())
          return st;

        for (int32_t b = 0; b < B; ++b) {
          verify_tokens[static_cast<size_t>(b)][static_cast<size_t>(s + 1)] =
              r0.h_sample_out_pin[b];
        }
      }
    }
  }

  // ==========================================================================
  // Phase 2: Batched Main 40-Layer Forward (T = B * W tokens in ONE pass!)
  // ==========================================================================
  for (int32_t b = 0; b < B; ++b) {
    const auto &sl = slots_[static_cast<size_t>(slot_ids[b])];
    const int32_t tok_off = b * W;
    if (!used_whole_draft) {
      host_tables.lookup_embed(verify_tokens[static_cast<size_t>(b)].data(), W,
                               r0.h_embed_pin.data() +
                                   static_cast<size_t>(tok_off) * H);
    }
    if (host_tables.has_ple()) {
      host_tables.lookup_ple_ngram(
          verify_tokens[static_cast<size_t>(b)].data(), W, sl.ple_ctx,
          r0.h_ple_pin.data() + static_cast<size_t>(tok_off) * H);
    }
    for (int32_t i = 0; i < W; ++i) {
      const int32_t lpos = sl.main_kv_len + i;
      r0.h_slot_pin[tok_off + i] =
          sl.page_table[static_cast<size_t>(lpos >> 4)] * kKvPageSize +
          (lpos & 15);
      const int32_t p = sl.next_text_pos + i;
      // Slot-major [B, 3, W] so slot b sits cleanly at d_pos_ids + b*3*W!
      r0.h_pos_pin[tok_off * 3 + 0 * W + i] = p;
      r0.h_pos_pin[tok_off * 3 + 1 * W + i] = p;
      r0.h_pos_pin[tok_off * 3 + 2 * W + i] = p;
      r0.h_rand_u_pin[tok_off + i] = Impl::next_uniform(rng_state_);
      r0.h_rand_u_res_pin[tok_off + i] = Impl::next_uniform(rng_state_);
    }
    if (!used_whole_draft) {
      for (int32_t j = 0; j < K; ++j) {
        r0.h_draft_tok_pin[b * K + j] =
            verify_tokens[static_cast<size_t>(b)][static_cast<size_t>(j + 1)];
      }
    }
    r0.h_kv_lens_pin[b] = sl.main_kv_len;
  }

  const bool update_main_in_place = (K == 0);
  const auto v_bkt =
      Impl::make_dev_kv_bucket(kv_lens.data(), B, W, model_cfg_.indexer_budget,
                               r0.attn_ws.max_comp_blocks);
  std::array<int32_t, kMaxBatchSlots> tok_counts_w{};
  for (int32_t b = 0; b < B; ++b) {
    tok_counts_w[static_cast<size_t>(b)] = W;
  }

  auto st = workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rt = *ranks[static_cast<size_t>(rank)];
    cudaStream_t stream = rt.stream.get();

    if (!used_whole_draft) {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin.data(),
                          static_cast<size_t>(T) * H * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, stream));
      if (K > 0) {
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_draft_tokens, r0.h_draft_tok_pin.data(),
                            static_cast<size_t>(B * K) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream));
      }
    }
    if (host_tables.has_ple()) {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.ple_emb_dev, r0.h_ple_pin.data(),
                          static_cast<size_t>(T) * H * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, stream));
    }
    EDGENG_CUDA_CHECK(
        cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                        static_cast<size_t>(T) * 3 * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin.data(),
                                      static_cast<size_t>(T) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                                      static_cast<size_t>(T) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u_res,
                                      r0.h_rand_u_res_pin.data(),
                                      static_cast<size_t>(T) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_temperatures, r0.h_temps_pin.data(),
                                      static_cast<size_t>(B) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_p, r0.h_top_p_pin.data(),
                                      static_cast<size_t>(B) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_k, r0.h_top_k_pin.data(),
                                      static_cast<size_t>(B) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_kv_lens, r0.h_kv_lens_pin.data(),
                                      static_cast<size_t>(B) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream));
    if (rt.dflash2.active) {
      auto bst = rt.dflash2.bind_slots(
          std::span<const int32_t>{slot_ids.data(), static_cast<size_t>(B)},
          stream);
      if (!bst.is_ok())
        return bst;
    }

    auto run_batch_verify_tail = [&](cudaStream_t s) -> Status {
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.hc_verify, rt.x_hc,
                                        static_cast<size_t>(T) * hc_dim *
                                            sizeof(__nv_bfloat16),
                                        cudaMemcpyDeviceToDevice, s));

      auto vs = qops_.launch_gated_residual(
          {.x_hc = rt.x_hc,
           .hc_norm_w = rt.weights.final_mixer.hc_norm_w,
           .down_w = &rt.weights.final_mixer.down,
           .up_w = &rt.weights.final_mixer.up,
           .out_bf16 = rt.sub_in_bf16,
           .out_quant = rt.sub_in_quant,
           .num_tokens = T,
           .eps = model_cfg_.rms_norm_eps,
           .ws = &rt.hc_ws,
           .lin_ws = &rt.lin_ws},
          s);
      if (!vs.is_ok())
        return vs;
      vs = kops_.launch_linear(rt.sub_in_quant, rt.lm_logits, nullptr, T,
                               rt.weights.lm_head, &rt.lin_ws, s);
      if (!vs.is_ok())
        return vs;
      vs = kernels::tp2_local_topk(
          rt.lm_logits, nullptr, rt.weights.vocab_start, T,
          rt.weights.vocab_local, rt.local_pkts, rt.topk_ws, s);
      if (!vs.is_ok())
        return vs;
      vs = exchange_topk_packets(rt, T, s);
      if (!vs.is_ok())
        return vs;

      for (int32_t b = 0; b < B; ++b) {
        kernels::Tp2MtpSampleOptions sopts;
        sopts.d_temperature = rt.d_temperatures + b;
        sopts.d_top_p = rt.d_top_p + b;
        sopts.d_top_k = rt.d_top_k + b;
        sopts.rand_u_resample = rt.d_rand_u_res + b * W;
        if (K > 0 && rt.dflash2.active) {
          const size_t q_off =
              static_cast<size_t>(b * K) * rt.dflash2.cfg.selector_top_k;
          sopts.draft_cand_ids = rt.dflash2.ws.cand_ids + q_off;
          sopts.draft_q_rows = rt.dflash2.ws.q_rows + q_off;
          sopts.draft_top_k = rt.dflash2.cfg.selector_top_k;
        }
        vs = kernels::tp2_merge_and_mtp_sample(
            rt.pkt_rank0 + b * W, rt.pkt_rank1 + b * W,
            (K > 0) ? (rt.d_draft_tokens + b * K) : nullptr,
            (K > 0) ? (rt.d_draft_probs + b * K) : nullptr, rt.d_rand_u + b * W,
            K, temps[b], model_cfg_.eos_token_id, rt.d_accepted_tokens + b * W,
            rt.d_num_accept + b, rt.d_stop_flag + b, sopts, s);
        if (!vs.is_ok())
          return vs;
      }

      if (K > 0) {
        vs = run_fast_commit_batch(rt, slot_ids.data(), B, W, model_cfg_, s);
        if (!vs.is_ok())
          return vs;
        if (fuse_mtp_catchup) {
          __nv_bfloat16 *emb_packed = rt.embed_dev + static_cast<size_t>(T) * H;
          vs = launch_qwen4_pack_mtp_catchup(rt.embed_dev, rt.hc_verify,
                                             emb_packed, rt.batch_hc_in, B, K,
                                             W, H, hc_dim, s);
          if (!vs.is_ok())
            return vs;
          vs = run_mtp_kv_only_batch(rt, emb_packed, rt.batch_hc_in,
                                     slot_ids.data(), kv_lens.data(), B, K, W,
                                     model_cfg_, s, rt.d_kv_lens,
                                     rt.d_num_accept, eng_cfg_.mtp_pos_offset);
          if (!vs.is_ok())
            return vs;
        }
      } else {
        for (int32_t b = 0; b < B; ++b) {
          auto &sl = rt.slots[static_cast<size_t>(slot_ids[b])];
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(
              sl.last_hc, rt.hc_verify + static_cast<size_t>(b) * hc_dim,
              static_cast<size_t>(hc_dim) * sizeof(__nv_bfloat16),
              cudaMemcpyDeviceToDevice, s));
        }
      }
      if (rt.dflash2.active) {
        vs = rt.dflash2.materialize_context_kv_batch(
            B, W, rt.d_kv_lens, (K > 0) ? rt.d_num_accept : nullptr, &rt.lin_ws,
            s);
        if (!vs.is_ok())
          return vs;
      }
      return Status::ok();
    };

    Status r_st;
    // Whole-Step Single CUDA Graph for ALL 40 layers + Verify Tail + Batched
    // 30L Fast Commit + Fused KV-Only MTP Catch-Up (serves both greedy and T>0
    // via device-side per-slot sampling buffers)!
    if (eng_cfg_.use_cuda_graph && v_bkt.active) {
      bool any_host_ver = false;
      for (int32_t b = 0; b < B; ++b) {
        if (rt.slots[static_cast<size_t>(slot_ids[b])].has_host_pages)
          any_host_ver = true;
      }
      const uint32_t vid =
          static_cast<uint32_t>(
              slot_mask | (v_bkt.bucket_key << 8) |
              (eng_cfg_.force_fp32_gdn_verify ? (1 << 20) : 0) |
              (fuse_mtp_catchup ? (1 << 21) : 0)) |
          (any_host_ver ? (1u << 31) : 0u);
      const GraphKey gk =
          make_graph_key(StepKind::DecodeVerify,
                         Qwen4GraphTag::VerifyBatchWhole, B, T, K, vid);
      r_st = rt.graph_pool.launch_or_capture(
          gk, stream, [&](cudaStream_t cap_s) -> Status {
            auto ws = launch_qwen4_init_hc(rt.embed_dev, rt.x_hc, T, H, cap_s);
            if (!ws.is_ok())
              return ws;
            bool p_flag = false;
            ws = run_main_layer_range_batch(
                rt, 0, model_cfg_.num_hidden_layers, slot_ids.data(),
                kv_lens.data(), tok_counts_w.data(), B, W, update_main_in_place,
                eng_cfg_.force_fp32_gdn_verify, p_flag, model_cfg_, cap_s,
                &v_bkt);
            if (!ws.is_ok())
              return ws;
            if (p_flag) {
              ws = launch_mhc_post_inject(rt.x_hc, rt.sub_out_reduced, nullptr,
                                          rt.shared_out, rt.shared_gate_logit,
                                          rt.alpha_inj, T, H, cap_s);
              if (!ws.is_ok())
                return ws;
            }
            return run_batch_verify_tail(cap_s);
          });
    } else {
      r_st =
          run_main_40_layers_batch(rt, slot_ids.data(), kv_lens.data(), B, W,
                                   update_main_in_place, eng_cfg_, model_cfg_);
      if (!r_st.is_ok())
        return r_st;
      if (eng_cfg_.use_cuda_graph) {
        const uint32_t vid = static_cast<uint32_t>(
            slot_mask | (fuse_mtp_catchup ? (1 << 12) : 0));
        const GraphKey gk =
            make_graph_key(StepKind::DecodeVerify,
                           Qwen4GraphTag::VerifyBatchTail, B, T, K, vid);
        r_st =
            rt.graph_pool.launch_or_capture(gk, stream, run_batch_verify_tail);
      } else {
        r_st = run_batch_verify_tail(stream);
      }
    }
    if (!r_st.is_ok())
      return r_st;

    if (rank == 0) {
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.h_sample_out_pin.data(), rt.d_accepted_tokens,
                          static_cast<size_t>(T) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.h_sample_out_pin.data() + T, rt.d_num_accept,
                          static_cast<size_t>(B) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.h_sample_out_pin.data() + T + B, rt.d_stop_flag,
                          static_cast<size_t>(B) * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, stream));
    }
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
    return Status::ok();
  });
  if (!st.is_ok())
    return st;

  std::array<int32_t, kMaxBatchSlots> n_accepts{};
  int32_t total_catch = 0;
  std::array<int32_t, kMaxBatchSlots> catch_counts{};
  std::array<int32_t, kMaxBatchSlots> catch_mtp_before{};

  for (int32_t b = 0; b < B; ++b) {
    auto &sl = slots_[static_cast<size_t>(slot_ids[b])];
    const int32_t na =
        (K > 0) ? std::clamp(r0.h_sample_out_pin[T + b], 1, W) : 1;
    const bool eos_hit = (r0.h_sample_out_pin[T + B + b] != 0);
    n_accepts[static_cast<size_t>(b)] = na;

    outs[static_cast<size_t>(b)].token_ids.reserve(static_cast<size_t>(na));
    for (int32_t i = 0; i < na; ++i) {
      outs[static_cast<size_t>(b)].token_ids.push_back(
          r0.h_sample_out_pin[b * W + i]);
    }
    outs[static_cast<size_t>(b)].draft_proposed = K;
    outs[static_cast<size_t>(b)].draft_accepted = na - 1;
    outs[static_cast<size_t>(b)].hit_eos = eos_hit;

    Qwen4HostTables::advance_ctx(
        sl.ple_ctx, verify_tokens[static_cast<size_t>(b)].data(), na);
    sl.active_tokens.insert(sl.active_tokens.end(),
                            verify_tokens[static_cast<size_t>(b)].data(),
                            verify_tokens[static_cast<size_t>(b)].data() + na);
    sl.main_kv_len += na;
    sl.next_text_pos += na;
    sl.pending_tok = r0.h_sample_out_pin[b * W + na - 1];

    catch_counts[static_cast<size_t>(b)] = (K > 0 && na > 1) ? (na - 1) : 0;
    catch_mtp_before[static_cast<size_t>(b)] = sl.mtp_kv_len + 1;
    total_catch += catch_counts[static_cast<size_t>(b)];
  }

  // ==========================================================================
  // Phase 3: Fallback Batched MTP KV Catch-Up (only when not fused in Phase 2)
  // ==========================================================================
  if (has_builtin_mtp_ && K > 0 && !fuse_mtp_catchup && total_catch > 0) {
    std::vector<int32_t> catch_toks;
    catch_toks.reserve(static_cast<size_t>(total_catch));
    int32_t c_off = 0;
    for (int32_t b = 0; b < B; ++b) {
      const auto &sl = slots_[static_cast<size_t>(slot_ids[b])];
      const int32_t cn = catch_counts[static_cast<size_t>(b)];
      const int32_t mb = catch_mtp_before[static_cast<size_t>(b)];
      for (int32_t j = 0; j < cn; ++j) {
        catch_toks.push_back(
            verify_tokens[static_cast<size_t>(b)][static_cast<size_t>(j + 1)]);
        const int32_t lpos = mb + j;
        r0.h_slot_pin[c_off + j] =
            sl.page_table[static_cast<size_t>(lpos >> 4)] * kKvPageSize +
            (lpos & 15);
        const int32_t p = mb + j + sl.mrope_pos_delta + eng_cfg_.mtp_pos_offset;
        r0.h_pos_pin[c_off * 3 + 0 * cn + j] = p;
        r0.h_pos_pin[c_off * 3 + 1 * cn + j] = p;
        r0.h_pos_pin[c_off * 3 + 2 * cn + j] = p;
      }
      c_off += cn;
    }
    host_tables.lookup_embed(catch_toks.data(), total_catch,
                             r0.h_embed_pin.data());

    st = workers.run_all([&](int rank, int dev_id) -> Status {
      CudaDeviceGuard guard(dev_id);
      auto &rt = *ranks[static_cast<size_t>(rank)];
      cudaStream_t stream = rt.stream.get();

      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin.data(),
                                        static_cast<size_t>(total_catch) * H *
                                            sizeof(uint16_t),
                                        cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                                        static_cast<size_t>(total_catch) * 3 *
                                            sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin.data(),
                          static_cast<size_t>(total_catch) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));

      int32_t dst_row = 0;
      for (int32_t b = 0; b < B; ++b) {
        const int32_t cn = catch_counts[static_cast<size_t>(b)];
        if (cn <= 0)
          continue;
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(
            rt.batch_hc_in + static_cast<size_t>(dst_row) * hc_dim,
            rt.hc_verify + static_cast<size_t>(b * W) * hc_dim,
            static_cast<size_t>(cn) * hc_dim * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream));
        dst_row += cn;
      }

      auto r_st = run_mtp_layer_batch(
          rt, rt.embed_dev, rt.batch_hc_in, slot_ids.data(),
          catch_mtp_before.data(), catch_counts.data(), B, total_catch,
          /*do_sample=*/false, nullptr, -1, 0, false, model_cfg_);
      if (!r_st.is_ok())
        return r_st;
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
      return Status::ok();
    });
    if (!st.is_ok())
      return st;
  }
  if (has_builtin_mtp_ && K > 0) {
    for (int32_t b = 0; b < B; ++b) {
      slots_[static_cast<size_t>(slot_ids[b])].mtp_kv_len +=
          n_accepts[static_cast<size_t>(b)];
    }
  }

  EDGENG_TRY(sync_sparse_hotness_and_maybe_promote(slot_ids.data(), B));

  const auto t1 = std::chrono::steady_clock::now();
  const double wall_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  for (int32_t b = 0; b < B; ++b) {
    outs[static_cast<size_t>(b)].elapsed_ms = wall_ms;
  }
  return Status::ok();
}

#define EDGENG_INST_QWEN4_DECODE(KernelsT, Qwen4T)                             \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::decode_step(              \
      float, int32_t &, Qwen4StepStats *, int32_t, float, int32_t);            \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::mtp_step(                 \
      int32_t, float, std::vector<int32_t> &, Qwen4StepStats *, int32_t,       \
      float, int32_t);                                                         \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::step_batch(               \
      const std::vector<BatchedStepItem> &, std::vector<BackendStepOutput> &);

EDGENG_FOR_EACH_QWEN4_ARCH(EDGENG_INST_QWEN4_DECODE)
#undef EDGENG_INST_QWEN4_DECODE

} // namespace edgeng::models::qwen4_moe
