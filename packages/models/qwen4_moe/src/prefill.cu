#include "edgeng/models/qwen4_moe/arch_dispatch.h"
#include "runner_internal.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstring>
#include <vector>

namespace edgeng::models::qwen4_moe {

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::prefill(const int32_t *token_ids,
                                                  int32_t num_tokens,
                                                  float temperature,
                                                  int32_t &first_token_out,
                                                  Qwen4StepStats *stats_out,
                                                  float top_p, int32_t top_k) {
  static const std::vector<OwnedImageInput> kEmptyImages;
  return prefill_multimodal(token_ids, num_tokens, kEmptyImages, temperature,
                            first_token_out, stats_out, 0, top_p, top_k);
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::prefill_multimodal(
    const int32_t *token_ids, int32_t num_tokens,
    const std::vector<OwnedImageInput> &images, float temperature,
    int32_t &first_token_out, Qwen4StepStats *stats_out, int32_t slot_id,
    float top_p, int32_t top_k) {
  auto st = begin_prefill_multimodal(token_ids, num_tokens, images, temperature,
                                     slot_id, top_p, top_k);
  if (!st.is_ok())
    return st;
  bool done = false;
  return step_prefill_chunk(slot_id, INT_MAX, done, first_token_out, stats_out);
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::begin_prefill_multimodal(
    const int32_t *token_ids, int32_t num_tokens,
    const std::vector<OwnedImageInput> &images, float temperature,
    int32_t slot_id, float top_p, int32_t top_k) {
  if (num_tokens <= 0) {
    return Status::error(-1, "prefill_multimodal requires num_tokens > 0");
  }
  if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) {
    return Status::error(-1, "Invalid slot_id in prefill_multimodal");
  }
  if (!images.empty() && !has_vision_) {
    return Status::error(-1, "Multimodal input provided but vision encoder is "
                             "disabled or unavailable");
  }
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  sl.pending_prefill.clear();

  // Sort images by token_offset and construct prefix image signatures.
  std::vector<const OwnedImageInput *> sorted_imgs;
  sorted_imgs.reserve(images.size());
  for (const auto &img : images)
    sorted_imgs.push_back(&img);
  std::sort(sorted_imgs.begin(), sorted_imgs.end(),
            [](const OwnedImageInput *a, const OwnedImageInput *b) {
              return a->token_offset < b->token_offset;
            });

  std::vector<PrefixImageSig> img_sigs;
  img_sigs.reserve(sorted_imgs.size());
  for (const OwnedImageInput *img : sorted_imgs) {
    if (img->token_offset < 0 ||
        img->token_offset + img->num_tokens > num_tokens) {
      return Status::error(-1, "Image token_offset/num_tokens out of bounds");
    }
    img_sigs.push_back(
        PrefixImageSig{img->image_hash, img->token_offset, img->num_tokens});
  }

  // 1. Zero-copy prefix cache lookup when starting a new request.
  int32_t cached_tokens = 0;
  double restore_ms = 0.0;
  const bool fresh_request = (sl.main_kv_len == 0 || sl.lazy_reset_pending);
  if (fresh_request && has_prefix_cache_ && num_tokens > 1) {
    (void)poll_and_commit_pending_promote(/*force_wait=*/false);
    cancel_pending_promote_for_slot(-1);
    cancel_pending_offload_for_slot(slot_id);
    if (!sl.page_table.empty()) {
      prefix_cache.release_pages(sl.page_table);
      sl.page_table.clear();
    }
    const auto tr0 = std::chrono::steady_clock::now();
    std::vector<int32_t> pinned_full;
    int32_t tail_phys = -1;
    PrefixLookupOptions lopts;
    lopts.defer_host_h2d = true;
    lopts.force_direct_uva = eng_cfg_.prefer_direct_uva_prefix_hit;
    lopts.enable_adaptive_direct_uva =
        eng_cfg_.enable_adaptive_direct_uva_prefix;
    lopts.keep_sink_pages = eng_cfg_.sink_gpu_kv_pages;
    lopts.keep_hot_tail_pages = eng_cfg_.hot_gpu_kv_window_pages;
    lopts.max_promote_pool_fraction = eng_cfg_.prefix_promote_max_pool_fraction;
    lopts.min_suffix_for_full_promote =
        eng_cfg_.prefix_promote_min_suffix_tokens;
    PrefixMatchResult match = prefix_cache.lookup_and_pin(
        token_ids, num_tokens, img_sigs, pinned_full, tail_phys, lopts);
    if (match.hit && match.matched_tokens > 0 &&
        match.matched_tokens < num_tokens) {
      const int32_t L = match.matched_tokens;
      std::vector<PrefixImageSig> prefix_imgs;
      for (const auto &s : img_sigs) {
        if (s.token_offset < L)
          prefix_imgs.push_back(s);
      }

      // Bind zero-copy full pages (GPU or Direct-UVA Host) + COW private tail!
      sl.page_table = std::move(pinned_full);
      sl.page_table.push_back(tail_phys);
      sl.page_hotness.assign(sl.page_table.size(), 0);
      sl.decode_steps_since_hot_sync = 0;
      int32_t host_cnt = 0;
      for (int32_t p : sl.page_table) {
        if (p < 0)
          ++host_cnt;
      }
      sl.has_host_pages = (host_cnt > 0);
      sl.num_host_pages = host_cnt;
      auto ust = upload_slot_page_table_range(
          slot_id, 0, static_cast<int32_t>(sl.page_table.size()));
      if (!ust.is_ok())
        return ust;

      // For GPU hits, unpacks directly on `rt.stream.get()` (~50 us); for
      // Tier-2 Host hits, streams Meta -> GDN 0..2 -> FullAttn 0 -> ... -> MTP
      // on `h2d_stream` asynchronously with ZERO host sync!
      auto rst = workers.run_all([&](int rank, int dev_id) -> Status {
        CudaDeviceGuard guard(dev_id);
        auto &rt = *ranks[static_cast<size_t>(rank)];
        if (rank == 0 &&
            rt.slots[static_cast<size_t>(slot_id)].d_page_hit_counts !=
                nullptr &&
            rt.max_logical_pages > 0) {
          EDGENG_CUDA_CHECK(cudaMemsetAsync(
              rt.slots[static_cast<size_t>(slot_id)].d_page_hit_counts, 0,
              static_cast<size_t>(rt.max_logical_pages) * sizeof(uint32_t),
              rt.stream.get()));
        }
        return prefix_cache.restore_rank_async(rank, match.entry_id, tail_phys,
                                               rt.stream.get(), slot_id,
                                               rt.async_restore_evts);
      });
      if (!rst.is_ok())
        return rst;

      sl.main_kv_len = L;
      sl.mtp_kv_len = has_builtin_mtp_ ? (L - 1) : 0;
      sl.next_text_pos = match.next_text_pos;
      sl.mrope_pos_delta = match.mrope_pos_delta;
      sl.ple_ctx = match.ple_ctx;
      sl.pending_tok = -1;
      sl.lazy_reset_pending = false;
      sl.active_tokens.assign(token_ids, token_ids + L);
      sl.active_img_sigs = std::move(prefix_imgs);
      cached_tokens = L;
      const auto tr1 = std::chrono::steady_clock::now();
      restore_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
    } else if (sl.lazy_reset_pending) {
      auto st = reset_sequence(slot_id);
      if (!st.is_ok())
        return st;
    }
  } else if (sl.lazy_reset_pending) {
    auto st = reset_sequence(slot_id);
    if (!st.is_ok())
      return st;
  }

  // 2. Plan smart prefix-cache checkpoints inside the suffix (L .. num_tokens].
  std::vector<int32_t> rel_checkpoints;
  if (has_prefix_cache_) {
    auto inside_image = [&](int32_t pos) -> bool {
      for (const auto &s : img_sigs) {
        if (pos > s.token_offset && pos < s.token_offset + s.num_tokens)
          return true;
      }
      return false;
    };
    int32_t last_bp = cached_tokens;
    constexpr int32_t kImEndId = 248046;
    constexpr int32_t kNewlineId = 198;
    for (int32_t i = cached_tokens; i < num_tokens; ++i) {
      int32_t bp = -1;
      if (token_ids[i] == kImEndId) {
        bp = i + 1;
        if (bp < num_tokens && token_ids[bp] == kNewlineId)
          ++bp;
        if (bp - last_bp < 128)
          bp = -1;
      } else if ((i + 1 - last_bp) >= 2048) {
        bp = i + 1;
      }
      if (bp > last_bp && bp < num_tokens && !inside_image(bp)) {
        rel_checkpoints.push_back(bp - cached_tokens);
        last_bp = bp;
      }
    }
    if (num_tokens >= 32 &&
        (rel_checkpoints.empty() || num_tokens - last_bp >= 64)) {
      rel_checkpoints.push_back(num_tokens - cached_tokens);
    }
  }

  // 3. Collect only images belonging to the uncached suffix [cached_tokens..N).
  std::vector<const OwnedImageInput *> suffix_imgs;
  for (const OwnedImageInput *img : sorted_imgs) {
    if (img->token_offset >= cached_tokens) {
      suffix_imgs.push_back(img);
      sl.active_img_sigs.push_back(
          PrefixImageSig{img->image_hash, img->token_offset, img->num_tokens});
    }
  }

  const int32_t suffix_len = num_tokens - cached_tokens;
  const int32_t *suffix_toks = token_ids + cached_tokens;

  auto &pp = sl.pending_prefill;
  pp.suffix_tokens.assign(suffix_toks, suffix_toks + suffix_len);
  pp.rel_checkpoints =
      has_prefix_cache_ ? std::move(rel_checkpoints) : std::vector<int32_t>{};
  pp.cursor = 0;
  pp.cp_idx = 0;
  pp.temperature = temperature;
  pp.top_p = top_p;
  pp.top_k = top_k;
  pp.cached_tokens = cached_tokens;
  pp.restore_ms = restore_ms;

  if (!suffix_imgs.empty()) {
    const int32_t H = model_cfg_.hidden_size;
    const int32_t merge = vision_cfg_.spatial_merge_size;

    pp.suffix_embeds.resize(static_cast<size_t>(suffix_len) * H);
    host_tables.lookup_embed(suffix_toks, suffix_len, pp.suffix_embeds.data());

    std::vector<uint16_t> vis_emb;
    for (const OwnedImageInput *img : suffix_imgs) {
      const int32_t expected_patches =
          img->grid_thw[0] * img->grid_thw[1] * img->grid_thw[2];
      const size_t expected_elems =
          static_cast<size_t>(expected_patches) * vision_cfg_.patch_input_dim();
      if (img->pixels_bf16.size() != expected_elems) {
        pp.clear();
        return Status::error(-1,
                             "Image pixels_bf16 size does not match grid_thw");
      }
      Status vst = vision_encoder.encode_image(
          img->pixels_bf16.data(), img->grid_thw, img->image_hash, vis_emb);
      if (!vst.is_ok()) {
        pp.clear();
        return vst;
      }
      if (static_cast<int32_t>(vis_emb.size()) != img->num_tokens * H) {
        pp.clear();
        return Status::error(
            -1, "Vision encoder output length != image num_tokens");
      }
      const int32_t rel_off = img->token_offset - cached_tokens;
      std::memcpy(pp.suffix_embeds.data() + static_cast<size_t>(rel_off) * H,
                  vis_emb.data(), vis_emb.size() * sizeof(uint16_t));
    }

    // Exact 3D MRoPE positions [3, suffix_len] starting from
    // `sl.next_text_pos`.
    pp.pos_3xT.assign(static_cast<size_t>(suffix_len) * 3, 0);
    int32_t cur_pos = sl.next_text_pos;
    int32_t cursor = 0;
    for (const OwnedImageInput *img : suffix_imgs) {
      const int32_t rel_off = img->token_offset - cached_tokens;
      if (rel_off < cursor) {
        pp.clear();
        return Status::error(-1, "Overlapping image spans in prompt");
      }
      for (int32_t i = cursor; i < rel_off; ++i) {
        pp.pos_3xT[0 * suffix_len + i] = cur_pos;
        pp.pos_3xT[1 * suffix_len + i] = cur_pos;
        pp.pos_3xT[2 * suffix_len + i] = cur_pos;
        ++cur_pos;
      }
      const int32_t llm_t = img->grid_thw[0];
      const int32_t llm_h = img->grid_thw[1] / merge;
      const int32_t llm_w = img->grid_thw[2] / merge;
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
      cursor = rel_off + img->num_tokens;
    }
    for (int32_t i = cursor; i < suffix_len; ++i) {
      pp.pos_3xT[0 * suffix_len + i] = cur_pos;
      pp.pos_3xT[1 * suffix_len + i] = cur_pos;
      pp.pos_3xT[2 * suffix_len + i] = cur_pos;
      ++cur_pos;
    }
  }

  pp.active = true;
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::step_prefill_chunk(
    int32_t slot_id, int32_t max_chunks, bool &done_out,
    int32_t &first_token_out, Qwen4StepStats *stats_out) {
  done_out = false;
  if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) {
    return Status::error(-1, "Invalid slot_id in step_prefill_chunk");
  }
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  auto &pp = sl.pending_prefill;
  if (!pp.active) {
    return Status::error(-1,
                         "step_prefill_chunk called without active prefill");
  }

  const bool is_first_call = (pp.cursor == 0);
  const int32_t suffix_len = static_cast<int32_t>(pp.suffix_tokens.size());
  const uint16_t *emb_ptr =
      pp.suffix_embeds.empty() ? nullptr : pp.suffix_embeds.data();
  const int32_t *pos_ptr = pp.pos_3xT.empty() ? nullptr : pp.pos_3xT.data();
  const std::vector<int32_t> *cp_ptr =
      pp.rel_checkpoints.empty() ? nullptr : &pp.rel_checkpoints;

  auto st = prefill_chunks_impl(pp.suffix_tokens.data(), emb_ptr, pos_ptr,
                                suffix_len, pp.temperature, pp.top_p, pp.top_k,
                                first_token_out, stats_out, cp_ptr, slot_id,
                                pp.cursor, pp.cp_idx, max_chunks, done_out);
  if (!st.is_ok()) {
    pp.clear();
    return st;
  }

  if (stats_out) {
    stats_out->cached_tokens = pp.cached_tokens;
    if (is_first_call) {
      stats_out->prefix_restore_ms = pp.restore_ms;
      stats_out->elapsed_ms += pp.restore_ms;
    }
  }
  if (done_out) {
    pp.clear();
  }
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::force_tokens(
    std::span<const int32_t> tokens, float temperature, int32_t &next_token_out,
    int32_t slot_id, float top_p, int32_t top_k) {
  if (tokens.empty()) {
    return Status::error(-1, "force_tokens requires non-empty tokens");
  }
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  std::vector<int32_t> seq;
  seq.reserve(tokens.size() + 1);
  if (sl.pending_tok >= 0) {
    seq.push_back(sl.pending_tok);
  }
  seq.insert(seq.end(), tokens.begin(), tokens.end());
  return prefill_with_embeds(
      seq.data(), nullptr, nullptr, static_cast<int32_t>(seq.size()),
      temperature, next_token_out, nullptr, nullptr, slot_id, top_p, top_k);
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::prefill_with_embeds(
    const int32_t *token_ids, const uint16_t *override_embeds_bf16,
    const int32_t *pos_ids_3xT, int32_t num_tokens, float temperature,
    int32_t &first_token_out, Qwen4StepStats *stats_out,
    const std::vector<int32_t> *checkpoint_ends, int32_t slot_id, float top_p,
    int32_t top_k) {
  int32_t cursor = 0;
  size_t cp_idx = 0;
  bool done = false;
  return prefill_chunks_impl(token_ids, override_embeds_bf16, pos_ids_3xT,
                             num_tokens, temperature, top_p, top_k,
                             first_token_out, stats_out, checkpoint_ends,
                             slot_id, cursor, cp_idx, INT_MAX, done);
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::prefill_chunks_impl(
    const int32_t *token_ids, const uint16_t *override_embeds_bf16,
    const int32_t *pos_ids_3xT, int32_t num_tokens, float temperature,
    float top_p, int32_t top_k, int32_t &first_token_out,
    Qwen4StepStats *stats_out, const std::vector<int32_t> *checkpoint_ends,
    int32_t slot_id, int32_t &cursor_inout, size_t &cp_idx_inout,
    int32_t max_chunks, bool &done_out) {
  done_out = false;
  if (num_tokens <= 0) {
    return Status::error(-1, "prefill requires num_tokens > 0");
  }
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  if (sl.main_kv_len + (num_tokens - cursor_inout) > eng_cfg_.max_seq_len) {
    return Status::error(-1, "Prompt exceeds configured max_seq_len");
  }

  const auto t0 = std::chrono::steady_clock::now();
  const int32_t H = model_cfg_.hidden_size;
  const int32_t chunk_cap = eng_cfg_.max_chunk_tokens;
  int32_t chunks_done = 0;

  for (int32_t c0 = cursor_inout;
       c0 < num_tokens && chunks_done < max_chunks;) {
    int32_t c_end = std::min(c0 + chunk_cap, num_tokens);
    bool hit_checkpoint = false;
    if (checkpoint_ends != nullptr) {
      while (cp_idx_inout < checkpoint_ends->size() &&
             (*checkpoint_ends)[cp_idx_inout] <= c0) {
        ++cp_idx_inout;
      }
      if (cp_idx_inout < checkpoint_ends->size() &&
          (*checkpoint_ends)[cp_idx_inout] <= c_end) {
        c_end = (*checkpoint_ends)[cp_idx_inout];
        hit_checkpoint = true;
        ++cp_idx_inout;
      }
    }
    const int32_t c_len = c_end - c0;
    const bool is_last_chunk = (c_end == num_tokens);
    const int32_t kv_before = sl.main_kv_len;
    const int32_t pos_before = sl.next_text_pos;
    const bool mtp_synced =
        has_builtin_mtp_ && (kv_before == 0 || sl.mtp_kv_len == kv_before - 1);
    const float u_rand = Impl::next_uniform(rng_state_);

    auto page_st = ensure_slot_pages(
        slot_id, (kv_before + c_len + kKvPageSize - 1) / kKvPageSize);
    if (!page_st.is_ok())
      return page_st;

    auto &r0 = *ranks[0];
    if (override_embeds_bf16 != nullptr) {
      std::memcpy(r0.h_embed_pin.data(),
                  override_embeds_bf16 + static_cast<size_t>(c0) * H,
                  static_cast<size_t>(c_len) * H * sizeof(uint16_t));
    } else {
      host_tables.lookup_embed(token_ids + c0, c_len, r0.h_embed_pin.data());
    }
    if (host_tables.has_ple()) {
      host_tables.lookup_ple_ngram(token_ids + c0, c_len, sl.ple_ctx,
                                   r0.h_ple_pin.data());
    }
    int32_t chunk_max_pos = pos_before - 1;
    for (int32_t i = 0; i < c_len; ++i) {
      const int32_t lpos = kv_before + i;
      r0.h_slot_pin[i] =
          sl.page_table[static_cast<size_t>(lpos >> 4)] * kKvPageSize +
          (lpos & 15);
      if (pos_ids_3xT != nullptr) {
        const int32_t p0 = pos_ids_3xT[0 * num_tokens + c0 + i];
        const int32_t p1 = pos_ids_3xT[1 * num_tokens + c0 + i];
        const int32_t p2 = pos_ids_3xT[2 * num_tokens + c0 + i];
        r0.h_pos_pin[0 * c_len + i] = p0;
        r0.h_pos_pin[1 * c_len + i] = p1;
        r0.h_pos_pin[2 * c_len + i] = p2;
        chunk_max_pos = std::max({chunk_max_pos, p0, p1, p2});
      } else {
        const int32_t p = pos_before + i;
        r0.h_pos_pin[0 * c_len + i] = p;
        r0.h_pos_pin[1 * c_len + i] = p;
        r0.h_pos_pin[2 * c_len + i] = p;
        chunk_max_pos = std::max(chunk_max_pos, p);
      }
    }
    r0.h_rand_u_pin[0] = u_rand;
    r0.h_rand_u_res_pin[0] = Impl::next_uniform(rng_state_);
    r0.h_temps_pin[0] = temperature;
    r0.h_top_p_pin[0] = top_p;
    r0.h_top_k_pin[0] = top_k;

    auto st = workers.run_all([&](int rank, int dev_id) -> Status {
      CudaDeviceGuard guard(dev_id);
      auto &rt = *ranks[static_cast<size_t>(rank)];
      rt.bind_slot(slot_id);
      cudaStream_t stream = rt.stream.get();

      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.embed_dev, r0.h_embed_pin.data(),
                          static_cast<size_t>(c_len) * H * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, stream));
      if (host_tables.has_ple()) {
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.ple_emb_dev, r0.h_ple_pin.data(),
                            static_cast<size_t>(c_len) * H * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, stream));
      }
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.d_pos_ids, r0.h_pos_pin.data(),
                          static_cast<size_t>(c_len) * 3 * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(rt.d_slot_mapping, r0.h_slot_pin.data(),
                          static_cast<size_t>(c_len) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));

      const LayerRestoreEvents *lw_evts =
          rt.async_restore_evts.active ? &rt.async_restore_evts : nullptr;
      auto r_st = run_main_40_layers(rt, c_len, kv_before,
                                     /*update_state=*/true, eng_cfg_,
                                     model_cfg_, lw_evts);
      if (!r_st.is_ok())
        return r_st;

      if (rt.dflash2.active) {
        if (lw_evts != nullptr && lw_evts->all_done != nullptr) {
          EDGENG_CUDA_CHECK(cudaStreamWaitEvent(stream, lw_evts->all_done, 0));
        }
        r_st = rt.dflash2.materialize_context_kv_single(
            slot_id, c_len, kv_before, nullptr, nullptr, &rt.lin_ws, stream);
        if (!r_st.is_ok())
          return r_st;
      }

      if (mtp_synced) {
        if (lw_evts != nullptr) {
          if (lw_evts->meta_ready) {
            EDGENG_CUDA_CHECK(
                cudaStreamWaitEvent(stream, lw_evts->meta_ready, 0));
          }
          if (lw_evts->num_attn_layers > 0 &&
              lw_evts->attn_ready[lw_evts->num_attn_layers - 1]) {
            EDGENG_CUDA_CHECK(cudaStreamWaitEvent(
                stream, lw_evts->attn_ready[lw_evts->num_attn_layers - 1], 0));
          }
        }
        if (kv_before > 0) {
          const int32_t b_slot = sl.mtp_kv_len;
          rt.h_mtp_slot_pin[0] =
              sl.page_table[static_cast<size_t>(b_slot >> 4)] * kKvPageSize +
              (b_slot & 15);
          if (pos_ids_3xT != nullptr && c0 > 0) {
            rt.h_mtp_pos_pin[0] =
                pos_ids_3xT[0 * num_tokens + c0 - 1] + eng_cfg_.mtp_pos_offset;
            rt.h_mtp_pos_pin[1] =
                pos_ids_3xT[1 * num_tokens + c0 - 1] + eng_cfg_.mtp_pos_offset;
            rt.h_mtp_pos_pin[2] =
                pos_ids_3xT[2 * num_tokens + c0 - 1] + eng_cfg_.mtp_pos_offset;
          } else {
            const int32_t b_pos = pos_before - 1 + eng_cfg_.mtp_pos_offset;
            rt.h_mtp_pos_pin[0] = b_pos;
            rt.h_mtp_pos_pin[1] = b_pos;
            rt.h_mtp_pos_pin[2] = b_pos;
          }
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(
              rt.d_pos_ids, rt.h_mtp_pos_pin.data(), 3 * sizeof(int32_t),
              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_slot_mapping, rt.h_mtp_slot_pin.data(),
                              sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          r_st = run_mtp_kv_only(rt, rt.embed_dev, rt.last_hc, b_slot, 1,
                                 model_cfg_, stream);
          if (!r_st.is_ok())
            return r_st;
        }
        if (c_len > 1) {
          const int32_t m_len = c_len - 1;
          const int32_t m_before = sl.mtp_kv_len + ((kv_before > 0) ? 1 : 0);
          int32_t *slot_dst = rt.h_mtp_slot_pin.data() + 1;
          int32_t *pos_dst = rt.h_mtp_pos_pin.data() + 3;
          for (int32_t i = 0; i < m_len; ++i) {
            const int32_t mpos_l = m_before + i;
            slot_dst[i] =
                sl.page_table[static_cast<size_t>(mpos_l >> 4)] * kKvPageSize +
                (mpos_l & 15);
            if (pos_ids_3xT != nullptr) {
              pos_dst[0 * m_len + i] = pos_ids_3xT[0 * num_tokens + c0 + i] +
                                       eng_cfg_.mtp_pos_offset;
              pos_dst[1 * m_len + i] = pos_ids_3xT[1 * num_tokens + c0 + i] +
                                       eng_cfg_.mtp_pos_offset;
              pos_dst[2 * m_len + i] = pos_ids_3xT[2 * num_tokens + c0 + i] +
                                       eng_cfg_.mtp_pos_offset;
            } else {
              const int32_t p = pos_before + i + eng_cfg_.mtp_pos_offset;
              pos_dst[0 * m_len + i] = p;
              pos_dst[1 * m_len + i] = p;
              pos_dst[2 * m_len + i] = p;
            }
          }
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_pos_ids, pos_dst,
                              static_cast<size_t>(m_len) * 3 * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.d_slot_mapping, slot_dst,
                              static_cast<size_t>(m_len) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
          r_st = run_mtp_kv_only(rt, rt.embed_dev + H, rt.x_hc, m_before, m_len,
                                 model_cfg_, stream);
          if (!r_st.is_ok())
            return r_st;
        }
      }

      r_st = launch_qwen4_select_row(rt.x_hc, rt.last_hc, nullptr, c_len - 1,
                                     model_cfg_.hc_hidden_size(), stream);
      if (!r_st.is_ok())
        return r_st;

      if (is_last_chunk) {
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_rand_u, r0.h_rand_u_pin.data(),
                                          sizeof(float), cudaMemcpyHostToDevice,
                                          stream));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rt.d_rand_u_res, r0.h_rand_u_res_pin.data(),
                            sizeof(float), cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_temperatures,
                                          r0.h_temps_pin.data(), sizeof(float),
                                          cudaMemcpyHostToDevice, stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_p, r0.h_top_p_pin.data(),
                                          sizeof(float), cudaMemcpyHostToDevice,
                                          stream));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.d_top_k, r0.h_top_k_pin.data(),
                                          sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream));
        r_st =
            run_lm_head_and_sample(rt, rt.weights.final_mixer, rt.last_hc, 1, 0,
                                   temperature, false, model_cfg_, stream);
        if (!r_st.is_ok())
          return r_st;
        if (rank == 0) {
          EDGENG_CUDA_CHECK(
              cudaMemcpyAsync(rt.h_sample_out_pin.data(), rt.d_accepted_tokens,
                              sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.h_sample_out_pin.data() + 1,
                                            rt.d_stop_flag, sizeof(uint32_t),
                                            cudaMemcpyDeviceToHost, stream));
        }
      }
      EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
      rt.async_restore_evts = LayerRestoreEvents{};
      return Status::ok();
    });
    if (!st.is_ok())
      return st;
    if (c0 == 0) {
      auto fst = prefix_cache.finalize_async_restore(-1);
      if (!fst.is_ok())
        return fst;
    }

    Qwen4HostTables::advance_ctx(sl.ple_ctx, token_ids + c0, c_len);
    sl.active_tokens.insert(sl.active_tokens.end(), token_ids + c0,
                            token_ids + c0 + c_len);
    sl.main_kv_len += c_len;
    sl.next_text_pos = (pos_ids_3xT != nullptr)
                           ? std::max(sl.next_text_pos, chunk_max_pos + 1)
                           : (pos_before + c_len);
    sl.mrope_pos_delta = sl.next_text_pos - sl.main_kv_len;
    if (mtp_synced) {
      sl.mtp_kv_len += ((kv_before > 0) ? 1 : 0) + (c_len - 1);
    }
    if (hit_checkpoint) {
      auto cst = save_prefix_checkpoint(slot_id);
      if (!cst.is_ok())
        return cst;
    }
    c0 = c_end;
    cursor_inout = c0;
    ++chunks_done;
  }

  done_out = (cursor_inout >= num_tokens);
  if (done_out) {
    first_token_out = ranks[0]->h_sample_out_pin[0];
    sl.pending_tok = first_token_out;
    const bool hit_eos = (ranks[0]->h_sample_out_pin[1] != 0);
    if (stats_out) {
      const auto t1 = std::chrono::steady_clock::now();
      stats_out->tokens_emitted = 1;
      stats_out->draft_tokens_proposed = 0;
      stats_out->draft_tokens_accepted = 0;
      stats_out->hit_eos = hit_eos;
      stats_out->elapsed_ms =
          std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
  } else if (stats_out) {
    const auto t1 = std::chrono::steady_clock::now();
    stats_out->tokens_emitted = 0;
    stats_out->elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
  return Status::ok();
}

#define EDGENG_INST_QWEN4_PREFILL(KernelsT, Qwen4T)                            \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::prefill(                  \
      const int32_t *, int32_t, float, int32_t &, Qwen4StepStats *, float,     \
      int32_t);                                                                \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::prefill_multimodal(       \
      const int32_t *, int32_t, const std::vector<OwnedImageInput> &, float,   \
      int32_t &, Qwen4StepStats *, int32_t, float, int32_t);                   \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::begin_prefill_multimodal( \
      const int32_t *, int32_t, const std::vector<OwnedImageInput> &, float,   \
      int32_t, float, int32_t);                                                \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::step_prefill_chunk(       \
      int32_t, int32_t, bool &, int32_t &, Qwen4StepStats *);                  \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::prefill_with_embeds(      \
      const int32_t *, const uint16_t *, const int32_t *, int32_t, float,      \
      int32_t &, Qwen4StepStats *, const std::vector<int32_t> *, int32_t,      \
      float, int32_t);                                                         \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::force_tokens(             \
      std::span<const int32_t>, float, int32_t &, int32_t, float, int32_t);    \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::prefill_chunks_impl(      \
      const int32_t *, const uint16_t *, const int32_t *, int32_t, float,      \
      float, int32_t, int32_t &, Qwen4StepStats *,                             \
      const std::vector<int32_t> *, int32_t, int32_t &, size_t &, int32_t,     \
      bool &);

EDGENG_FOR_EACH_QWEN4_ARCH(EDGENG_INST_QWEN4_PREFILL)
#undef EDGENG_INST_QWEN4_PREFILL

} // namespace edgeng::models::qwen4_moe
