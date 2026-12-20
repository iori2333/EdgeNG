#include "edgeng/runtime/scheduler.h"

#include <algorithm>

namespace edgeng {

MtpController::MtpController(const MtpControllerConfig &cfg)
    : cfg_(cfg), current_k_(std::clamp(cfg.initial_k, cfg.min_k, cfg.max_k)) {}

int32_t MtpController::select_k(int32_t active_batch_size) const {
  if (cfg_.max_k <= 0 || active_batch_size <= 0)
    return 0;
  if (active_batch_size > cfg_.disable_above_batch)
    return 0;
  if (ewma_accept_rate_ < cfg_.disable_accept_rate)
    return 0;
  return std::clamp(current_k_, cfg_.min_k, cfg_.max_k);
}

void MtpController::record_verify_result(int32_t drafted_k,
                                         int32_t accepted_draft_tokens) {
  if (drafted_k <= 0)
    return;
  const int32_t clamped = std::clamp(accepted_draft_tokens, 0, drafted_k);
  total_drafted_ += static_cast<uint64_t>(drafted_k);
  total_accepted_drafts_ += static_cast<uint64_t>(clamped);

  const float sample_rate =
      static_cast<float>(clamped) / static_cast<float>(drafted_k);
  ewma_accept_rate_ = cfg_.ewma_alpha * sample_rate +
                      (1.0f - cfg_.ewma_alpha) * ewma_accept_rate_;

  if (ewma_accept_rate_ >= cfg_.step_up_accept_rate &&
      current_k_ < cfg_.max_k) {
    ++current_k_;
  } else if (ewma_accept_rate_ <= cfg_.step_down_accept_rate &&
             current_k_ > cfg_.min_k) {
    --current_k_;
  }
}

SpeculativeScheduler::SpeculativeScheduler(const SchedulerConfig &cfg)
    : cfg_(cfg), mtp_(cfg.mtp) {}

Status SpeculativeScheduler::enqueue(SequenceRequest req) {
  if (req.prompt_tokens.empty()) {
    return Status::error(-1, "Cannot enqueue sequence with empty prompt");
  }
  if (seqs_.find(req.req_id) != seqs_.end()) {
    return Status::error(-1, "Duplicate req_id in SpeculativeScheduler");
  }
  const uint64_t id = req.req_id;
  SequenceState st{};
  st.request = std::move(req);
  st.status = SequenceStatus::Waiting;
  seqs_.emplace(id, std::move(st));
  waiting_.push_back(id);
  return Status::ok();
}

void SpeculativeScheduler::release_sequence_resources(
    SequenceState &seq, UnifiedStatePool *state_pool) {
  if (state_pool == nullptr)
    return;
  for (int32_t p : seq.gpu_page_table) {
    if (p >= 0)
      state_pool->release_gpu_page(p);
  }
  seq.gpu_page_table.clear();
  if (seq.recurrent_slot >= 0) {
    state_pool->free_recurrent_slot(seq.recurrent_slot);
    seq.recurrent_slot = -1;
  }
}

Status SpeculativeScheduler::abort(uint64_t req_id) {
  auto it = seqs_.find(req_id);
  if (it == seqs_.end()) {
    return Status::error(-1, "Unknown req_id in abort");
  }
  it->second.status = SequenceStatus::Aborted;
  waiting_.erase(std::remove(waiting_.begin(), waiting_.end(), req_id),
                 waiting_.end());
  running_.erase(std::remove(running_.begin(), running_.end(), req_id),
                 running_.end());
  return Status::ok();
}

Status SpeculativeScheduler::admit_one(UnifiedStatePool *state_pool,
                                       cudaStream_t dma_stream) {
  if (waiting_.empty())
    return Status::ok();
  const uint64_t id = waiting_.front();
  SequenceState &seq = seqs_.at(id);

  // Compute full-page BlockKeys for Radix Prefix Cache matching.
  const int32_t ps = cfg_.page_size;
  const int32_t prompt_len =
      static_cast<int32_t>(seq.request.prompt_tokens.size());
  const int32_t full_pages = prompt_len / ps;
  const bool has_img =
      (seq.request.image_hashes.size() == seq.request.prompt_tokens.size());
  const bool has_poff =
      (seq.request.patch_offsets.size() == seq.request.prompt_tokens.size());

  seq.page_keys.clear();
  seq.page_keys.reserve(static_cast<size_t>(full_pages));
  uint64_t parent_h = 0ULL;
  for (int32_t p = 0; p < full_pages; ++p) {
    const int32_t off = p * ps;
    const BlockKey key = compute_block_key(
        parent_h, seq.request.prompt_tokens.data() + off, ps,
        has_img ? (seq.request.image_hashes.data() + off) : nullptr,
        has_poff ? (seq.request.patch_offsets.data() + off) : nullptr);
    seq.page_keys.push_back(key);
    parent_h = key.prefix_hash;
  }

  if (state_pool != nullptr) {
    if (state_pool->config().max_recurrent_slots > 0) {
      int32_t slot = -1;
      auto st = state_pool->alloc_recurrent_slot(slot);
      if (!st.is_ok())
        return st;
      seq.recurrent_slot = slot;
    }

    // Never skip the very last token so Prefill always produces first logits.
    std::vector<BlockKey> matchable_keys = seq.page_keys;
    if (!matchable_keys.empty() && full_pages * ps == prompt_len) {
      matchable_keys.pop_back();
    }

    PrefixMatchResult pm = state_pool->match_prefix(matchable_keys);
    // For hybrid recurrent models, prefix reuse is valid only up to a prefix
    // that also has a cached recurrent snapshot (if recurrent slots are
    // enabled).
    int32_t usable_pages = pm.matched_pages;
    if (state_pool->config().max_recurrent_slots > 0 && usable_pages > 0) {
      while (usable_pages > 0 &&
             !state_pool->has_recurrent_snapshot(
                 matchable_keys[static_cast<size_t>(usable_pages - 1)]
                     .prefix_hash)) {
        if (pm.gpu_pages[static_cast<size_t>(usable_pages - 1)] >= 0) {
          state_pool->release_gpu_page(
              pm.gpu_pages[static_cast<size_t>(usable_pages - 1)]);
        }
        --usable_pages;
      }
      if (usable_pages > 0) {
        const uint64_t snap_h =
            matchable_keys[static_cast<size_t>(usable_pages - 1)].prefix_hash;
        auto rst = state_pool->restore_recurrent_snapshot(
            snap_h, seq.recurrent_slot, dma_stream);
        if (!rst.is_ok()) {
          for (int32_t i = 0; i < usable_pages; ++i) {
            if (pm.gpu_pages[static_cast<size_t>(i)] >= 0)
              state_pool->release_gpu_page(
                  pm.gpu_pages[static_cast<size_t>(i)]);
          }
          usable_pages = 0;
        }
      }
    }

    seq.gpu_page_table.reserve(static_cast<size_t>((prompt_len + ps - 1) / ps));
    for (int32_t i = 0; i < usable_pages; ++i) {
      if (pm.gpu_pages[static_cast<size_t>(i)] >= 0) {
        seq.gpu_page_table.push_back(pm.gpu_pages[static_cast<size_t>(i)]);
      } else {
        int32_t restored_gpu = -1;
        auto mst = state_pool->materialize_host_page(
            matchable_keys[static_cast<size_t>(i)], restored_gpu, dma_stream,
            dma_stream);
        if (!mst.is_ok()) {
          release_sequence_resources(seq, state_pool);
          return mst;
        }
        seq.gpu_page_table.push_back(restored_gpu);
      }
    }
    seq.prefix_cached_tokens = usable_pages * ps;
    seq.prompt_processed = seq.prefix_cached_tokens;

    const int32_t total_pages = (prompt_len + ps - 1) / ps;
    while (static_cast<int32_t>(seq.gpu_page_table.size()) < total_pages) {
      int32_t gp = -1;
      auto ast = state_pool->alloc_gpu_page(gp, dma_stream);
      if (!ast.is_ok()) {
        release_sequence_resources(seq, state_pool);
        return ast;
      }
      seq.gpu_page_table.push_back(gp);
    }
  }

  waiting_.pop_front();
  seq.status = SequenceStatus::Prefilling;
  running_.push_back(id);
  return Status::ok();
}

bool SpeculativeScheduler::schedule_next(ScheduledBatch &out,
                                         UnifiedStatePool *state_pool,
                                         cudaStream_t dma_stream) {
  out = ScheduledBatch{};

  // Admit waiting requests up to max_batch_size.
  while (!waiting_.empty() &&
         static_cast<int32_t>(running_.size()) < cfg_.max_batch_size) {
    if (!admit_one(state_pool, dma_stream).is_ok()) {
      break;
    }
  }
  if (running_.empty())
    return false;

  // Priority 1: Chunked Prefill for any sequence still in Prefilling state.
  int32_t chunk_budget = cfg_.max_prefill_chunk;
  for (uint64_t id : running_) {
    SequenceState &seq = seqs_.at(id);
    if (seq.status != SequenceStatus::Prefilling)
      continue;
    const int32_t remaining =
        static_cast<int32_t>(seq.request.prompt_tokens.size()) -
        seq.prompt_processed;
    if (remaining <= 0)
      continue;
    const int32_t take = std::min(remaining, chunk_budget);
    out.req_ids.push_back(id);
    out.token_starts.push_back(seq.prompt_processed);
    out.token_counts.push_back(take);
    chunk_budget -= take;
    if (chunk_budget <= 0)
      break;
  }

  if (!out.req_ids.empty()) {
    int32_t total_toks = 0;
    for (int32_t c : out.token_counts)
      total_toks += c;
    out.plan.step_id = next_step_id_++;
    out.plan.kind = StepKind::Prefill;
    out.plan.num_seqs = static_cast<int32_t>(out.req_ids.size());
    out.plan.total_tokens = total_toks;
    out.plan.mtp_steps = 0;
    out.plan.use_cuda_graph = false;
    return true;
  }

  // Priority 2: Batched Decode / MTP Verify for Decoding sequences.
  for (uint64_t id : running_) {
    SequenceState &seq = seqs_.at(id);
    if (seq.status != SequenceStatus::Decoding)
      continue;
    out.req_ids.push_back(id);
    out.token_starts.push_back(
        static_cast<int32_t>(seq.request.prompt_tokens.size()) +
        seq.generated_tokens - 1);
    out.token_counts.push_back(1);
  }
  if (out.req_ids.empty())
    return false;

  const int32_t bsz = static_cast<int32_t>(out.req_ids.size());
  const int32_t k = mtp_.select_k(bsz);
  out.draft_k = k;
  out.plan.step_id = next_step_id_++;
  out.plan.kind = StepKind::DecodeVerify;
  out.plan.num_seqs = bsz;
  out.plan.total_tokens = bsz * (k + 1);
  out.plan.mtp_steps = k;
  out.plan.use_cuda_graph = true;

  // Ensure every active decode sequence has GPU KV page capacity for k+1 toks.
  if (state_pool != nullptr) {
    const int32_t ps = cfg_.page_size;
    for (uint64_t id : out.req_ids) {
      SequenceState &seq = seqs_.at(id);
      const int32_t needed_len =
          static_cast<int32_t>(seq.request.prompt_tokens.size()) +
          seq.generated_tokens + k + 1;
      const int32_t needed_pages = (needed_len + ps - 1) / ps;
      while (static_cast<int32_t>(seq.gpu_page_table.size()) < needed_pages) {
        int32_t gp = -1;
        if (!state_pool->alloc_gpu_page(gp, dma_stream).is_ok()) {
          break;
        }
        seq.gpu_page_table.push_back(gp);
      }
    }
  }
  return true;
}

Status SpeculativeScheduler::commit_prefill(uint64_t req_id,
                                            int32_t tokens_processed,
                                            int32_t first_sampled_token,
                                            UnifiedStatePool *state_pool) {
  auto it = seqs_.find(req_id);
  if (it == seqs_.end())
    return Status::error(-1, "Unknown req_id in commit_prefill");
  SequenceState &seq = it->second;
  const int32_t prev = seq.prompt_processed;
  seq.prompt_processed += tokens_processed;

  // Register newly completed full prompt pages into the Radix Prefix Cache.
  if (state_pool != nullptr) {
    const int32_t ps = cfg_.page_size;
    const int32_t old_full = prev / ps;
    const int32_t new_full = std::min(
        static_cast<int32_t>(seq.page_keys.size()), seq.prompt_processed / ps);
    for (int32_t p = old_full; p < new_full; ++p) {
      if (p < static_cast<int32_t>(seq.gpu_page_table.size())) {
        int32_t canon = -1;
        state_pool->insert_prefix_page(
            seq.page_keys[static_cast<size_t>(p)],
            seq.gpu_page_table[static_cast<size_t>(p)], canon);
        if (canon >= 0 && canon != seq.gpu_page_table[static_cast<size_t>(p)]) {
          state_pool->release_gpu_page(
              seq.gpu_page_table[static_cast<size_t>(p)]);
          seq.gpu_page_table[static_cast<size_t>(p)] = canon;
        }
      }
    }
  }

  if (seq.prompt_processed >=
      static_cast<int32_t>(seq.request.prompt_tokens.size())) {
    seq.output_tokens.push_back(first_sampled_token);
    seq.generated_tokens = 1;
    seq.last_token_id = first_sampled_token;

    const bool hit_stop =
        std::find(seq.request.stop_token_ids.begin(),
                  seq.request.stop_token_ids.end(),
                  first_sampled_token) != seq.request.stop_token_ids.end();
    if (hit_stop) {
      seq.status = SequenceStatus::FinishedStop;
    } else if (seq.generated_tokens >= seq.request.max_new_tokens) {
      seq.status = SequenceStatus::FinishedLength;
    } else {
      seq.status = SequenceStatus::Decoding;
    }
    if (seq.status != SequenceStatus::Decoding) {
      running_.erase(std::remove(running_.begin(), running_.end(), req_id),
                     running_.end());
      release_sequence_resources(seq, state_pool);
    }
  }
  return Status::ok();
}

Status SpeculativeScheduler::commit_decode(
    uint64_t req_id, const std::vector<int32_t> &accepted_tokens,
    int32_t drafted_k, UnifiedStatePool *state_pool) {
  auto it = seqs_.find(req_id);
  if (it == seqs_.end())
    return Status::error(-1, "Unknown req_id in commit_decode");
  SequenceState &seq = it->second;
  if (accepted_tokens.empty())
    return Status::error(-1, "commit_decode requires at least 1 token");

  if (drafted_k > 0) {
    const int32_t accepted_drafts =
        std::max<int32_t>(0, static_cast<int32_t>(accepted_tokens.size()) - 1);
    mtp_.record_verify_result(drafted_k, accepted_drafts);
  }

  for (int32_t tok : accepted_tokens) {
    seq.output_tokens.push_back(tok);
    ++seq.generated_tokens;
    seq.last_token_id = tok;

    const bool hit_stop = std::find(seq.request.stop_token_ids.begin(),
                                    seq.request.stop_token_ids.end(),
                                    tok) != seq.request.stop_token_ids.end();
    if (hit_stop) {
      seq.status = SequenceStatus::FinishedStop;
      break;
    }
    if (seq.generated_tokens >= seq.request.max_new_tokens) {
      seq.status = SequenceStatus::FinishedLength;
      break;
    }
  }

  // O(1) MTP KV page rollback if speculative over-allocation is unused.
  if (state_pool != nullptr && seq.status == SequenceStatus::Decoding) {
    const int32_t ps = cfg_.page_size;
    const int32_t cur_len =
        static_cast<int32_t>(seq.request.prompt_tokens.size()) +
        seq.generated_tokens;
    const int32_t cur_pages = (cur_len + ps - 1) / ps;
    while (static_cast<int32_t>(seq.gpu_page_table.size()) > cur_pages) {
      state_pool->release_gpu_page(seq.gpu_page_table.back());
      seq.gpu_page_table.pop_back();
    }
  }

  if (seq.status != SequenceStatus::Decoding) {
    running_.erase(std::remove(running_.begin(), running_.end(), req_id),
                   running_.end());
    release_sequence_resources(seq, state_pool);
  }
  return Status::ok();
}

const SequenceState *SpeculativeScheduler::get_sequence(uint64_t req_id) const {
  auto it = seqs_.find(req_id);
  return (it == seqs_.end()) ? nullptr : &it->second;
}

} // namespace edgeng
