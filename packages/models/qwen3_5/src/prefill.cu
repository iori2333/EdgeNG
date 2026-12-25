#include "runner_internal.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>

namespace edgeng::models::qwen3_5 {

template <typename KernelsT>
Status Qwen35EngineImpl<KernelsT>::prefill_multimodal(
    int32_t slot_id, const int32_t *token_ids, int32_t num_tokens,
    const std::vector<OwnedImageInput> &images, int32_t &first_token_out,
    Qwen35PrefillMetrics *metrics, float temperature, float top_p,
    int32_t top_k) {
  EDGENG_TRY(begin_prefill_multimodal(slot_id, token_ids, num_tokens, images,
                                      temperature, top_p, top_k));
  bool done = false;
  return step_prefill_chunk(slot_id, INT_MAX, done, first_token_out, metrics);
}

template <typename KernelsT>
Status Qwen35EngineImpl<KernelsT>::begin_prefill_multimodal(
    int32_t slot_id, const int32_t *token_ids, int32_t num_tokens,
    const std::vector<OwnedImageInput> &images, float temperature, float top_p,
    int32_t top_k) {
  if (!initialized_)
    return Status::error(-1, "Qwen35Engine not initialized");
  if (slot_id < 0 || slot_id >= max_batch_slots_ || !token_ids ||
      num_tokens <= 0) {
    return Status::error(-1, "Invalid prefill arguments");
  }
  if (num_tokens >= mem_plan_.effective_max_seq_len) {
    return Status::error(-1, "Prompt exceeds effective_max_seq_len");
  }

  const auto t0 = std::chrono::steady_clock::now();

  // Sort image spans by token_offset and validate.
  std::vector<const OwnedImageInput *> sorted_imgs;
  sorted_imgs.reserve(images.size());
  for (const auto &im : images) {
    if (im.token_offset < 0 || im.num_tokens <= 0 ||
        im.token_offset + im.num_tokens > num_tokens) {
      return Status::error(-1, "Image token span out of prompt bounds");
    }
    sorted_imgs.push_back(&im);
  }
  std::sort(sorted_imgs.begin(), sorted_imgs.end(),
            [](const OwnedImageInput *a, const OwnedImageInput *b) {
              return a->token_offset < b->token_offset;
            });
  std::vector<PrefixImageSig> img_sigs;
  img_sigs.reserve(sorted_imgs.size());
  for (const OwnedImageInput *im : sorted_imgs) {
    img_sigs.push_back(
        PrefixImageSig{im->image_hash, im->token_offset, im->num_tokens});
  }

  reset_slot(slot_id);
  auto &slot = slots_[static_cast<size_t>(slot_id)];

  std::vector<cudaStream_t> rank_streams(static_cast<size_t>(world_size_));
  for (int32_t r = 0; r < world_size_; ++r) {
    rank_streams[static_cast<size_t>(r)] =
        ranks_[static_cast<size_t>(r)].stream.get();
  }

  // 1. Prefix cache lookup & zero-copy GPU / async dual-stream Host restore.
  int32_t cached_tokens = 0;
  std::vector<Qwen35LayerRestoreEvents> restore_evts;
  if (has_prefix_cache_) {
    Qwen35PrefixMatch match{};
    EDGENG_TRY(prefix_cache_.lookup_and_restore(
        slot_id, token_ids, num_tokens, img_sigs, slot.page_table_host,
        rank_streams, match, &restore_evts));
    if (match.hit && match.matched_tokens > 0 &&
        match.matched_tokens < num_tokens) {
      cached_tokens = match.matched_tokens;
      slot.mtp_kv_len = match.mtp_kv_len;
      slot.mrope_pos_delta = match.mrope_pos_delta;
      EDGENG_TRY(upload_slot_page_table(slot_id, 0));
    } else {
      restore_evts.clear();
    }
  }

  EDGENG_TRY(ensure_slot_pages(slot_id, num_tokens + kQwen35MaxVerifyW));

  // 2. Encode suffix images (if any) via shared 27L QwenVisionEncoder and build
  //    3D MRoPE positions [3, suffix_len].
  const int32_t suffix_len = num_tokens - cached_tokens;
  const int32_t H = cfg_.hidden_size;
  std::vector<const OwnedImageInput *> suffix_imgs;
  for (const OwnedImageInput *im : sorted_imgs) {
    if (im->token_offset >= cached_tokens) {
      suffix_imgs.push_back(im);
    }
  }

  auto &pp = slot.pending_prefill;
  pp = PendingPrefill{};
  pp.token_ids.assign(token_ids, token_ids + num_tokens);
  pp.img_sigs = img_sigs;
  pp.cached_tokens = cached_tokens;
  pp.suffix_len = suffix_len;
  pp.new_mrope_delta = slot.mrope_pos_delta;
  pp.has_suffix_vision = !suffix_imgs.empty();
  pp.temperature = temperature;
  pp.top_p = top_p;
  pp.top_k = top_k;
  pp.restore_evts = std::move(restore_evts);

  if (pp.has_suffix_vision) {
    if (!has_vision_) {
      pp = PendingPrefill{};
      return Status::error(
          -1, "Multimodal prompt submitted but vision encoder is disabled");
    }
    const int32_t merge = vision_cfg_.spatial_merge_size;
    pp.suffix_embeds.resize(static_cast<size_t>(suffix_len) * H);
    const auto *emb_host =
        reinterpret_cast<const uint16_t *>(h_embed_uva_.host_data());
    for (int32_t i = 0; i < suffix_len; ++i) {
      int32_t tok = token_ids[cached_tokens + i];
      tok = std::clamp(tok, 0, cfg_.vocab_size - 1);
      std::memcpy(pp.suffix_embeds.data() + static_cast<size_t>(i) * H,
                  emb_host + static_cast<size_t>(tok) * H,
                  static_cast<size_t>(H) * sizeof(uint16_t));
    }

    std::vector<uint16_t> vis_emb;
    for (const OwnedImageInput *im : suffix_imgs) {
      const int32_t expected_patches =
          im->grid_thw[0] * im->grid_thw[1] * im->grid_thw[2];
      const size_t expected_elems =
          static_cast<size_t>(expected_patches) * vision_cfg_.patch_input_dim();
      if (im->pixels_bf16.size() != expected_elems) {
        pp = PendingPrefill{};
        return Status::error(-1,
                             "Image pixels_bf16 size does not match grid_thw");
      }
      Status vst = vision_encoder_.encode_image(
          im->pixels_bf16.data(), im->grid_thw, im->image_hash, vis_emb);
      if (!vst.is_ok()) {
        pp = PendingPrefill{};
        return vst;
      }
      if (static_cast<int32_t>(vis_emb.size()) != im->num_tokens * H) {
        pp = PendingPrefill{};
        return Status::error(
            -1, "Vision encoder output length != image num_tokens");
      }
      const int32_t rel_off = im->token_offset - cached_tokens;
      std::memcpy(pp.suffix_embeds.data() + static_cast<size_t>(rel_off) * H,
                  vis_emb.data(), vis_emb.size() * sizeof(uint16_t));
    }

    pp.pos_3xT.assign(static_cast<size_t>(suffix_len) * 3, 0);
    int32_t cur_pos = cached_tokens + slot.mrope_pos_delta;
    int32_t cursor = 0;
    for (const OwnedImageInput *im : suffix_imgs) {
      const int32_t rel_off = im->token_offset - cached_tokens;
      if (rel_off < cursor) {
        pp = PendingPrefill{};
        return Status::error(-1, "Overlapping image spans in prompt");
      }
      for (int32_t i = cursor; i < rel_off; ++i) {
        pp.pos_3xT[0 * suffix_len + i] = cur_pos;
        pp.pos_3xT[1 * suffix_len + i] = cur_pos;
        pp.pos_3xT[2 * suffix_len + i] = cur_pos;
        ++cur_pos;
      }
      const int32_t llm_t = im->grid_thw[0];
      const int32_t llm_h = im->grid_thw[1] / merge;
      const int32_t llm_w = im->grid_thw[2] / merge;
      int32_t idx = rel_off;
      for (int32_t t = 0; t < llm_t; ++t) {
        for (int32_t h = 0; h < llm_h; ++h) {
          for (int32_t w = 0; w < llm_w; ++w) {
            pp.pos_3xT[0 * suffix_len + idx] = cur_pos + t;
            pp.pos_3xT[1 * suffix_len + idx] = cur_pos + h;
            pp.pos_3xT[2 * suffix_len + idx] = cur_pos + w;
            ++idx;
          }
        }
      }
      cur_pos += std::max({llm_t, llm_h, llm_w});
      cursor = rel_off + im->num_tokens;
    }
    for (int32_t i = cursor; i < suffix_len; ++i) {
      pp.pos_3xT[0 * suffix_len + i] = cur_pos;
      pp.pos_3xT[1 * suffix_len + i] = cur_pos;
      pp.pos_3xT[2 * suffix_len + i] = cur_pos;
      ++cur_pos;
    }
    pp.new_mrope_delta = cur_pos - num_tokens;
  }

  slot.token_history.assign(token_ids, token_ids + num_tokens);
  slot.active_images = img_sigs;

  std::uniform_real_distribution<float> u_dist(1e-6f, 1.0f - 1e-6f);
  pp.u_samp = u_dist(rng_);
  pp.u_res = u_dist(rng_);

  // 3. Collect `<|im_end|>` turn-boundary prefix checkpoints (>= 32 tokens)
  //    plus end-of-prompt so system prompts and multi-turn conversations hit
  //    even when the assistant suffix changes (e.g. preserve_thinking=false).
  constexpr int32_t kImEndTokenId = 248046;
  if (has_prefix_cache_) {
    auto inside_img = [&](int32_t pos) {
      for (const auto *im : sorted_imgs) {
        if (pos > im->token_offset && pos < im->token_offset + im->num_tokens) {
          return true;
        }
      }
      return false;
    };
    int32_t last_cp = cached_tokens;
    for (int32_t i = cached_tokens; i < num_tokens; ++i) {
      if (token_ids[i] == kImEndTokenId) {
        const int32_t bp = i + 1;
        if (bp >= 32 && bp > last_cp && bp < num_tokens && !inside_img(bp)) {
          pp.cp_abs.push_back(bp);
          last_cp = bp;
        }
      }
    }
    if (num_tokens >= 32 &&
        (pp.cp_abs.empty() || (num_tokens - last_cp) >= 32)) {
      pp.cp_abs.push_back(num_tokens);
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  pp.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  pp.active = true;
  return Status::ok();
}

template <typename KernelsT>
Status Qwen35EngineImpl<KernelsT>::step_prefill_chunk(
    int32_t slot_id, int32_t max_chunks, bool &done_out,
    int32_t &first_token_out, Qwen35PrefillMetrics *metrics) {
  done_out = false;
  if (!initialized_)
    return Status::error(-1, "Qwen35Engine not initialized");
  if (slot_id < 0 || slot_id >= max_batch_slots_)
    return Status::error(-1, "Invalid slot_id in step_prefill_chunk");
  auto &slot = slots_[static_cast<size_t>(slot_id)];
  auto &pp = slot.pending_prefill;
  if (!pp.active) {
    return Status::error(-1,
                         "step_prefill_chunk called without active prefill");
  }

  const auto t0 = std::chrono::steady_clock::now();
  const int32_t H = cfg_.hidden_size;
  const int32_t num_tokens = static_cast<int32_t>(pp.token_ids.size());
  const int32_t chunks_limit = (max_chunks > 0) ? max_chunks : INT_MAX;

  std::vector<cudaStream_t> rank_streams(static_cast<size_t>(world_size_));
  for (int32_t r = 0; r < world_size_; ++r) {
    rank_streams[static_cast<size_t>(r)] =
        ranks_[static_cast<size_t>(r)].stream.get();
  }

  int32_t chunks_done = 0;
  while (pp.rel_off < pp.suffix_len && chunks_done < chunks_limit) {
    const int32_t abs_off = pp.cached_tokens + pp.rel_off;
    int32_t chunk = std::min(max_chunk_tokens_, pp.suffix_len - pp.rel_off);
    bool hit_cp = false;
    if (pp.cp_idx < pp.cp_abs.size()) {
      const int32_t to_cp = pp.cp_abs[pp.cp_idx] - abs_off;
      if (to_cp > 0 && to_cp <= chunk) {
        chunk = to_cp;
        hit_cp = true;
      }
    }
    const bool is_last = (pp.rel_off + chunk == pp.suffix_len);

    auto st = workers_.run_all([&](int rank, int dev_id) -> Status {
      CudaDeviceGuard guard(dev_id);
      auto &rs = ranks_[static_cast<size_t>(rank)];
      auto &sl = rs.slots[static_cast<size_t>(slot_id)];
      cudaStream_t stream = rs.stream.get();

      std::memcpy(rs.h_token_ids.data(), pp.token_ids.data() + abs_off,
                  static_cast<size_t>(chunk) * sizeof(int32_t));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rs.d_token_ids, rs.h_token_ids.data(),
                          static_cast<size_t>(chunk) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));

      const int32_t *d_pos_ptr = nullptr;
      if (pp.has_suffix_vision) {
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(
            rs.d_hidden,
            pp.suffix_embeds.data() + static_cast<size_t>(pp.rel_off) * H,
            static_cast<size_t>(chunk) * H * sizeof(uint16_t),
            cudaMemcpyHostToDevice, stream));
        for (int32_t ax = 0; ax < 3; ++ax) {
          std::memcpy(rs.h_pos_ids.data() + static_cast<size_t>(ax) * chunk,
                      pp.pos_3xT.data() +
                          static_cast<size_t>(ax) * pp.suffix_len + pp.rel_off,
                      static_cast<size_t>(chunk) * sizeof(int32_t));
        }
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rs.d_pos_ids, rs.h_pos_ids.data(),
                            static_cast<size_t>(3 * chunk) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream));
        d_pos_ptr = rs.d_pos_ids;
      } else {
        EDGENG_TRY(launch_embed_lookup_uva(rs.d_embed_uva, rs.d_token_ids,
                                           rs.d_hidden, chunk, H,
                                           cfg_.vocab_size, stream));
      }

      const Qwen35LayerRestoreEvents *lw_evts =
          (pp.rel_off == 0 &&
           static_cast<size_t>(rank) < pp.restore_evts.size() &&
           pp.restore_evts[static_cast<size_t>(rank)].active)
              ? &pp.restore_evts[static_cast<size_t>(rank)]
              : nullptr;

      const int32_t pos_base = abs_off + slot.mrope_pos_delta;
      EDGENG_TRY(forward_layers_prefill_rank(
          rank, slot_id, abs_off, pos_base, d_pos_ptr, chunk, stream, lw_evts));

      // Populate 1L MTP KV cache across pairs (emb(t_{i+1}), h_i) so
      // mtp_kv_len == main_kv_len - 1 holds across chunk & prefix boundaries.
      if (has_mtp_) {
        if (lw_evts != nullptr) {
          if (lw_evts->last_hidden_ready != nullptr) {
            EDGENG_CUDA_CHECK(
                cudaStreamWaitEvent(stream, lw_evts->last_hidden_ready, 0));
          }
          if (lw_evts->mtp_ready != nullptr) {
            EDGENG_CUDA_CHECK(
                cudaStreamWaitEvent(stream, lw_evts->mtp_ready, 0));
          }
        }
        if (abs_off > 0) {
          EDGENG_TRY(forward_mtp_kv_only_rank(
              rank, slot_id, rs.d_token_ids, sl.d_last_hidden, abs_off - 1,
              nullptr, pos_base - 1, nullptr, 1, nullptr, stream));
        }
        if (chunk > 1) {
          EDGENG_TRY(forward_mtp_kv_only_rank(
              rank, slot_id, rs.d_token_ids + 1, rs.d_hidden, abs_off, nullptr,
              pos_base, nullptr, chunk - 1, nullptr, stream));
        }
      }

      if (lw_evts != nullptr && lw_evts->all_done != nullptr) {
        EDGENG_CUDA_CHECK(cudaStreamWaitEvent(stream, lw_evts->all_done, 0));
      }

      const __nv_bfloat16 *last_h =
          rs.d_hidden + static_cast<size_t>(chunk - 1) * H;
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(sl.d_last_hidden, last_h,
                          static_cast<size_t>(H) * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToDevice, stream));

      if (is_last) {
        rs.h_temperatures[0] = pp.temperature;
        rs.h_top_ps[0] = pp.top_p;
        rs.h_top_ks[0] = pp.top_k;
        rs.h_rand_u[0] = pp.u_samp;
        rs.h_rand_u_resample[0] = pp.u_res;
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rs.d_temperatures, rs.h_temperatures.data(),
                            sizeof(float), cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rs.d_top_ps, rs.h_top_ps.data(),
                                          sizeof(float), cudaMemcpyHostToDevice,
                                          stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rs.d_top_ks, rs.h_top_ks.data(),
                                          sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rs.d_rand_u, rs.h_rand_u.data(),
                                          sizeof(float), cudaMemcpyHostToDevice,
                                          stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rs.d_rand_u_resample, rs.h_rand_u_resample.data(),
                            sizeof(float), cudaMemcpyHostToDevice, stream));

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
    if (!st.is_ok()) {
      pp = PendingPrefill{};
      return st;
    }
    if (!pp.restore_evts.empty()) {
      pp.restore_evts.clear();
    }

    if (hit_cp) {
      const int32_t cp_len = pp.cp_abs[pp.cp_idx++];
      const int32_t cp_delta =
          pp.has_suffix_vision ? (pp.pos_3xT[0 * pp.suffix_len +
                                             (cp_len - pp.cached_tokens - 1)] +
                                  1 - cp_len)
                               : slot.mrope_pos_delta;
      Status sst = prefix_cache_.save_snapshot(
          slot_id, pp.token_ids.data(), cp_len, has_mtp_ ? (cp_len - 1) : 0,
          cp_delta, pp.img_sigs, slot.page_table_host, rank_streams);
      if (!sst.is_ok()) {
        pp = PendingPrefill{};
        return sst;
      }
      for (int32_t r = 0; r < world_size_; ++r) {
        CudaDeviceGuard guard(ranks_[static_cast<size_t>(r)].device_id);
        EDGENG_CUDA_CHECK(cudaStreamSynchronize(rank_streams[r]));
      }
    }
    pp.rel_off += chunk;
    chunks_done++;
  }

  const auto t1 = std::chrono::steady_clock::now();
  pp.elapsed_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

  done_out = (pp.rel_off >= pp.suffix_len);
  const int32_t cached_toks = pp.cached_tokens;
  const double total_ms = pp.elapsed_ms;
  if (done_out) {
    first_token_out = ranks_[0].h_accepted_tokens[0];
    slot.seq_len = num_tokens;
    slot.mtp_kv_len = has_mtp_ ? (num_tokens - 1) : 0;
    slot.mrope_pos_delta = pp.new_mrope_delta;
    slot.last_token = first_token_out;
    slot.token_history.push_back(first_token_out);
    pp = PendingPrefill{};
  }
  if (metrics != nullptr) {
    metrics->prompt_tokens = num_tokens;
    metrics->cached_tokens = cached_toks;
    metrics->prefill_ms = total_ms;
  }
  return Status::ok();
}

#define EDGENG_INST_QWEN3_5_PREFILL(KernelsT)                                  \
  template Status Qwen35EngineImpl<KernelsT>::prefill_multimodal(              \
      int32_t, const int32_t *, int32_t, const std::vector<OwnedImageInput> &, \
      int32_t &, Qwen35PrefillMetrics *, float, float, int32_t);               \
  template Status Qwen35EngineImpl<KernelsT>::begin_prefill_multimodal(        \
      int32_t, const int32_t *, int32_t, const std::vector<OwnedImageInput> &, \
      float, float, int32_t);                                                  \
  template Status Qwen35EngineImpl<KernelsT>::step_prefill_chunk(              \
      int32_t, int32_t, bool &, int32_t &, Qwen35PrefillMetrics *);

EDGENG_FOR_EACH_QWEN3_5_ARCH(EDGENG_INST_QWEN3_5_PREFILL)
#undef EDGENG_INST_QWEN3_5_PREFILL

} // namespace edgeng::models::qwen3_5
