#include "runner_internal.h"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace edgeng::models::qwen3_5 {

namespace {

int32_t pack_slot_ids(const int32_t *slot_ids, int32_t batch_size) {
  int32_t packed = 0;
  for (int32_t b = 0; b < batch_size; ++b) {
    packed |= ((slot_ids[b] & 0xF) << (4 * b));
  }
  return packed;
}

} // namespace

template <typename KernelsT>
Status Qwen35EngineImpl<KernelsT>::step_decode(
    int32_t slot_id, int32_t mtp_k, std::vector<int32_t> &accepted_tokens_out,
    Qwen35StepMetrics *metrics, float temperature, float top_p, int32_t top_k) {
  accepted_tokens_out.clear();
  int32_t draft_prop = 0;
  double step_ms = 0.0;
  EDGENG_TRY(step_batch(&slot_id, 1, mtp_k, &temperature, &top_p, &top_k,
                        &accepted_tokens_out, &draft_prop, &step_ms));
  if (metrics != nullptr) {
    metrics->num_tokens_accepted =
        static_cast<int32_t>(accepted_tokens_out.size());
    metrics->num_draft_proposed = draft_prop;
    metrics->step_ms = step_ms;
  }
  return Status::ok();
}

template <typename KernelsT>
Status Qwen35EngineImpl<KernelsT>::step_batch(
    const int32_t *slot_ids, int32_t num_active, int32_t mtp_k,
    const float *temperatures, const float *top_ps, const int32_t *top_ks,
    std::vector<int32_t> *accepted_tokens_per_slot,
    int32_t *draft_proposed_per_slot, double *step_ms_out) {
  if (!initialized_)
    return Status::error(-1, "Qwen35Engine not initialized");
  if (!slot_ids || num_active <= 0 || num_active > max_batch_slots_ ||
      !accepted_tokens_per_slot) {
    return Status::error(-1, "Invalid step_batch arguments");
  }

  const auto t0 = std::chrono::steady_clock::now();

  int32_t K = (has_mtp_ && mtp_k > 0) ? std::min(mtp_k, max_mtp_k_) : 0;
  if (K > 0) {
    for (int32_t b = 0; b < num_active; ++b) {
      const int32_t sid = slot_ids[b];
      if (sid < 0 || sid >= max_batch_slots_)
        return Status::error(-1, "Invalid slot_id in step_batch");
      const auto &sl = slots_[static_cast<size_t>(sid)];
      if (sl.seq_len <= 0 || sl.mtp_kv_len != sl.seq_len - 1) {
        K = 0;
        break;
      }
    }
  }
  const int32_t W = K + 1;

  for (int32_t b = 0; b < num_active; ++b) {
    const int32_t sid = slot_ids[b];
    if (sid < 0 || sid >= max_batch_slots_)
      return Status::error(-1, "Invalid slot_id in step_batch");
    const auto &sl = slots_[static_cast<size_t>(sid)];
    if (sl.seq_len + W > mem_plan_.effective_max_seq_len) {
      return Status::error(-1, "Sequence reached effective_max_seq_len");
    }
    EDGENG_TRY(ensure_slot_pages(sid, sl.seq_len + W));
  }

  std::uniform_real_distribution<float> u_dist(1e-6f, 1.0f - 1e-6f);
  std::array<float, kQwen35MaxBatch * kQwen35MaxVerifyW> rand_u_host{};
  std::array<float, kQwen35MaxBatch * kQwen35MaxVerifyW> rand_u_res_host{};
  for (int32_t i = 0; i < num_active * W; ++i) {
    rand_u_host[static_cast<size_t>(i)] = u_dist(rng_);
    rand_u_res_host[static_cast<size_t>(i)] = u_dist(rng_);
  }

  const int32_t slot_pack = pack_slot_ids(slot_ids, num_active);

  auto st = workers_.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rs = ranks_[static_cast<size_t>(rank)];
    cudaStream_t stream = rs.stream.get();
    const int32_t H = cfg_.hidden_size;

    // Stage all per-slot inputs into one contiguous pinned struct (single
    // DMA!).
    auto &pin_in = rs.h_step_in[0];
    for (int32_t b = 0; b < num_active; ++b) {
      const auto &sl = slots_[static_cast<size_t>(slot_ids[b])];
      pin_in.token_ids[b * W] = sl.last_token;
      pin_in.kv_lens_before[b] = sl.seq_len;
      pin_in.pos_bases[b] = sl.seq_len + sl.mrope_pos_delta;
      pin_in.temperatures[b] = temperatures ? temperatures[b] : 0.0f;
      pin_in.top_ps[b] = top_ps ? top_ps[b] : 1.0f;
      pin_in.top_ks[b] = top_ks ? top_ks[b] : 0;
      for (int32_t s = 0; s < K; ++s) {
        pin_in.mtp_kv_before[b * K + s] = sl.mtp_kv_len + s;
        pin_in.mtp_pos_before[b * K + s] =
            sl.mtp_kv_len + sl.mrope_pos_delta + s;
      }
    }
    std::memcpy(pin_in.rand_u, rand_u_host.data(),
                static_cast<size_t>(num_active * W) * sizeof(float));
    std::memcpy(pin_in.rand_u_resample, rand_u_res_host.data(),
                static_cast<size_t>(num_active * W) * sizeof(float));

    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rs.d_step_in, &pin_in,
                                      sizeof(Qwen35StepInputPack),
                                      cudaMemcpyHostToDevice, stream));

    auto run_body = [&](cudaStream_t s) -> Status {
      if (K == 0) {
        EDGENG_TRY(launch_embed_lookup_uva(rs.d_embed_uva, rs.d_step_token_ids,
                                           rs.d_hidden, num_active, H,
                                           cfg_.vocab_size, s));
        EDGENG_TRY(forward_layers_decode_rank(rank, slot_ids, num_active, 1,
                                              /*read_only_gdn=*/false, s));
        for (int32_t b = 0; b < num_active; ++b) {
          auto &rsl = rs.slots[static_cast<size_t>(slot_ids[b])];
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(
              rsl.d_last_hidden, rs.d_hidden + static_cast<size_t>(b) * H,
              static_cast<size_t>(H) * sizeof(__nv_bfloat16),
              cudaMemcpyDeviceToDevice, s));
        }
        return forward_lm_head_and_sample_rank(rank, rs.d_hidden, num_active, 1,
                                               0, nullptr, 1, s);
      }

      // 1. Built-in 1L MTP autoregressive draft rollouts on GPU (0 host sync!).
      for (int32_t b = 0; b < num_active; ++b) {
        const int32_t sid = slot_ids[b];
        auto &rsl = rs.slots[static_cast<size_t>(sid)];
        for (int32_t step = 0; step < K; ++step) {
          const __nv_bfloat16 *prev_h =
              (step == 0) ? rsl.d_last_hidden : rs.d_mtp_hidden;
          const int32_t *prev_tok = rs.d_step_token_ids + b * W + step;
          const int32_t *kv_ptr = rs.d_mtp_kv_before + b * K + step;
          const int32_t *pos_ptr = rs.d_mtp_pos_before + b * K + step;
          int32_t *draft_out = rs.d_step_token_ids + b * W + step + 1;
          EDGENG_TRY(forward_mtp_draft_rank(rank, sid, prev_h, prev_tok, kv_ptr,
                                            pos_ptr, draft_out, s));
        }
      }

      // 2. Main 64L parallel verification pass (Read-Only GDN).
      EDGENG_TRY(launch_embed_lookup_uva(rs.d_embed_uva, rs.d_step_token_ids,
                                         rs.d_hidden, num_active * W, H,
                                         cfg_.vocab_size, s));
      EDGENG_TRY(forward_layers_decode_rank(rank, slot_ids, num_active, W,
                                            /*read_only_gdn=*/true, s));

      // 3. Shared LMHead + TP2 TopK + Exact MTP Rejection Sampling.
      EDGENG_TRY(forward_lm_head_and_sample_rank(
          rank, rs.d_hidden, num_active, W, K, rs.d_step_token_ids, W, s));

      // 4. Fast GDN state & conv commit using device-side d_num_accept.
      EDGENG_TRY(commit_gdn_rank(rank, slot_ids, num_active, W, s));

      // 5. Update per-slot d_last_hidden = H_{n_accept - 1} + exact MTP KV
      //    catch-up for accepted draft positions [kv_before .. kv_before + n -
      //    2].
      EDGENG_TRY(launch_compute_accept_minus1(
          rs.d_num_accept, rs.d_accept_minus1, num_active, s));
      for (int32_t b = 0; b < num_active; ++b) {
        const int32_t sid = slot_ids[b];
        auto &rsl = rs.slots[static_cast<size_t>(sid)];
        const __nv_bfloat16 *h_slot =
            rs.d_hidden + static_cast<size_t>(b * W) * H;
        EDGENG_TRY(launch_select_row_bf16(h_slot, rs.d_accept_minus1 + b,
                                          rsl.d_last_hidden, H, s));
        EDGENG_TRY(forward_mtp_kv_only_rank(
            rank, sid, rs.d_step_token_ids + b * W + 1, h_slot, 0,
            rs.d_kv_lens_before + b, 0, rs.d_pos_bases + b, K,
            rs.d_accept_minus1 + b, s));
      }
      return Status::ok();
    };

    if (eng_cfg_.use_cuda_graph) {
      GraphKey gk{};
      gk.kind = StepKind::DecodeVerify;
      gk.tag = static_cast<uint16_t>((K == 0) ? Qwen35GraphTag::DecodeWhole
                                              : Qwen35GraphTag::MtpWhole);
      gk.batch_size = num_active;
      gk.num_tokens = W;
      gk.sub_id = slot_pack;
      gk.variant_id = 0;
      EDGENG_TRY(rs.graph_pool.launch_or_capture(gk, stream, run_body));
    } else {
      EDGENG_TRY(run_body(stream));
    }

    if (rank == 0) {
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rs.h_step_out.data(), rs.d_step_out,
                                        sizeof(Qwen35StepOutputPack),
                                        cudaMemcpyDeviceToHost, stream));
    }
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
    return Status::ok();
  });
  EDGENG_TRY(st);

  const auto &out_pack = ranks_[0].h_step_out[0];
  for (int32_t b = 0; b < num_active; ++b) {
    auto &sl = slots_[static_cast<size_t>(slot_ids[b])];
    const int32_t n_acc = std::clamp<int32_t>(out_pack.num_accept[b], 1, W);
    auto &out_vec = accepted_tokens_per_slot[b];
    out_vec.clear();
    out_vec.reserve(static_cast<size_t>(n_acc));
    for (int32_t i = 0; i < n_acc; ++i) {
      const int32_t tok = out_pack.accepted_tokens[b * W + i];
      out_vec.push_back(tok);
      sl.token_history.push_back(tok);
    }
    sl.seq_len += n_acc;
    if (K > 0) {
      sl.mtp_kv_len += n_acc;
    }
    sl.last_token = out_vec.back();
    if (draft_proposed_per_slot != nullptr) {
      draft_proposed_per_slot[b] = K;
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  if (step_ms_out != nullptr) {
    *step_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
  return Status::ok();
}

template <typename KernelsT>
Status Qwen35EngineImpl<KernelsT>::force_tokens_slot(int32_t slot_id,
                                                     const int32_t *tokens,
                                                     int32_t num_tokens) {
  if (!initialized_)
    return Status::error(-1, "Qwen35Engine not initialized");
  if (slot_id < 0 || slot_id >= max_batch_slots_ || !tokens ||
      num_tokens <= 0) {
    return Status::error(-1, "Invalid force_tokens_slot arguments");
  }
  auto &slot = slots_[static_cast<size_t>(slot_id)];
  if (slot.seq_len + num_tokens + 1 >= mem_plan_.effective_max_seq_len) {
    return Status::error(-1, "force_tokens_slot exceeds effective_max_seq_len");
  }
  EDGENG_TRY(ensure_slot_pages(slot_id, slot.seq_len + num_tokens + 2));

  // Feed [slot.last_token, tokens[0], ..., tokens[num_tokens - 1]]?
  // Note: `force_tokens` replaces pending `last_token` with forced sequence
  // (matching Qwen4 `force_tokens`: runs forced tokens through model and sets
  // next sampled token as `last_token`).
  for (int32_t off = 0; off < num_tokens; off += max_chunk_tokens_) {
    const int32_t chunk = std::min(max_chunk_tokens_, num_tokens - off);
    const int32_t kv_before = slot.seq_len + off;
    const bool is_last = (off + chunk == num_tokens);

    auto st = workers_.run_all([&](int rank, int dev_id) -> Status {
      CudaDeviceGuard guard(dev_id);
      auto &rs = ranks_[static_cast<size_t>(rank)];
      auto &sl = rs.slots[static_cast<size_t>(slot_id)];
      cudaStream_t stream = rs.stream.get();

      std::memcpy(rs.h_token_ids.data(), tokens + off,
                  static_cast<size_t>(chunk) * sizeof(int32_t));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rs.d_token_ids, rs.h_token_ids.data(),
                          static_cast<size_t>(chunk) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));
      EDGENG_TRY(launch_embed_lookup_uva(rs.d_embed_uva, rs.d_token_ids,
                                         rs.d_hidden, chunk, cfg_.hidden_size,
                                         cfg_.vocab_size, stream));
      const int32_t pos_before = kv_before + slot.mrope_pos_delta;
      EDGENG_TRY(forward_layers_prefill_rank(
          rank, slot_id, kv_before, pos_before, nullptr, chunk, stream));

      if (has_mtp_ && slot.mtp_kv_len == kv_before - 1 && kv_before > 0) {
        EDGENG_TRY(forward_mtp_kv_only_rank(
            rank, slot_id, rs.d_token_ids, sl.d_last_hidden, kv_before - 1,
            nullptr, pos_before - 1, nullptr, 1, nullptr, stream));
        if (chunk > 1) {
          EDGENG_TRY(forward_mtp_kv_only_rank(
              rank, slot_id, rs.d_token_ids + 1, rs.d_hidden, kv_before,
              nullptr, pos_before, nullptr, chunk - 1, nullptr, stream));
        }
      }

      const __nv_bfloat16 *last_h =
          rs.d_hidden + static_cast<size_t>(chunk - 1) * cfg_.hidden_size;
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(sl.d_last_hidden, last_h,
                                        static_cast<size_t>(cfg_.hidden_size) *
                                            sizeof(__nv_bfloat16),
                                        cudaMemcpyDeviceToDevice, stream));

      if (is_last) {
        rs.h_temperatures[0] = 0.0f;
        rs.h_top_ps[0] = 1.0f;
        rs.h_top_ks[0] = 0;
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rs.d_temperatures, rs.h_temperatures.data(),
                            sizeof(float), cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rs.d_top_ps, rs.h_top_ps.data(),
                                          sizeof(float), cudaMemcpyHostToDevice,
                                          stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rs.d_top_ks, rs.h_top_ks.data(),
                                          sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream));
        EDGENG_TRY(forward_lm_head_and_sample_rank(rank, last_h, 1, 1, 0,
                                                   nullptr, 0, stream));
        if (rank == 0) {
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rs.h_accepted_tokens.data(), rs.d_accepted_tokens,
                              sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        }
      }
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
      return Status::ok();
    });
    EDGENG_TRY(st);
  }

  for (int32_t i = 0; i < num_tokens; ++i) {
    slot.token_history.push_back(tokens[i]);
  }
  const bool was_aligned = (slot.mtp_kv_len == slot.seq_len - 1);
  slot.seq_len += num_tokens;
  if (has_mtp_ && was_aligned) {
    slot.mtp_kv_len = slot.seq_len - 1;
  }
  slot.last_token = ranks_[0].h_accepted_tokens[0];
  slot.token_history.push_back(slot.last_token);
  return Status::ok();
}

#define EDGENG_INST_QWEN3_5_DECODE(KernelsT)                                   \
  template Status Qwen35EngineImpl<KernelsT>::step_decode(                     \
      int32_t, int32_t, std::vector<int32_t> &, Qwen35StepMetrics *, float,    \
      float, int32_t);                                                         \
  template Status Qwen35EngineImpl<KernelsT>::step_batch(                      \
      const int32_t *, int32_t, int32_t, const float *, const float *,         \
      const int32_t *, std::vector<int32_t> *, int32_t *, double *);           \
  template Status Qwen35EngineImpl<KernelsT>::force_tokens_slot(               \
      int32_t, const int32_t *, int32_t);

EDGENG_FOR_EACH_QWEN3_5_ARCH(EDGENG_INST_QWEN3_5_DECODE)
#undef EDGENG_INST_QWEN3_5_DECODE

} // namespace edgeng::models::qwen3_5
