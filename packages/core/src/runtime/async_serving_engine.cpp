#include "edgeng/runtime/async_serving_engine.h"

#include <dlfcn.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstring>
#include <optional>
#include <unordered_map>

namespace edgeng {

namespace {

std::mutex &serving_reg_mutex() {
  static std::mutex mu;
  return mu;
}

std::unordered_map<std::string, ServingBackendFactoryFn> &serving_reg_map() {
  static std::unordered_map<std::string, ServingBackendFactoryFn> map;
  return map;
}

bool contains_token(const std::vector<int32_t> &vec, int32_t tok) {
  return std::find(vec.begin(), vec.end(), tok) != vec.end();
}

} // namespace

ServingBackendRegistry &ServingBackendRegistry::instance() {
  static ServingBackendRegistry inst;
  return inst;
}

void ServingBackendRegistry::register_backend(const std::string &model_type,
                                              ServingBackendFactoryFn factory) {
  std::lock_guard<std::mutex> lock(serving_reg_mutex());
  serving_reg_map()[model_type] = std::move(factory);
}

Status
ServingBackendRegistry::create(const std::string &model_type,
                               std::unique_ptr<IServingBackend> &out) const {
  ServingBackendFactoryFn fn;
  {
    std::lock_guard<std::mutex> lock(serving_reg_mutex());
    auto it = serving_reg_map().find(model_type);
    if (it == serving_reg_map().end()) {
      return Status::error(-1,
                           "Unknown serving backend model_type: " + model_type);
    }
    fn = it->second;
  }
  return fn(out);
}

std::vector<std::string> ServingBackendRegistry::list_backends() const {
  std::lock_guard<std::mutex> lock(serving_reg_mutex());
  std::vector<std::string> out;
  out.reserve(serving_reg_map().size());
  for (const auto &kv : serving_reg_map()) {
    out.push_back(kv.first);
  }
  std::sort(out.begin(), out.end());
  return out;
}

AsyncServingEngine::~AsyncServingEngine() { stop(); }

Status AsyncServingEngine::start(const ServingEngineConfig &cfg,
                                 const std::string &plugin_so_path) {
  stop();
  cfg_ = cfg;

  if (!plugin_so_path.empty()) {
    plugin_handle_ = ::dlopen(plugin_so_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!plugin_handle_) {
      return Status::error(-1,
                           std::string("dlopen plugin failed: ") + ::dlerror());
    }
  }

  auto st =
      ServingBackendRegistry::instance().create(cfg_.model_type, backend_);
  if (!st.is_ok()) {
    return st;
  }
  st = backend_->init(cfg_);
  if (!st.is_ok()) {
    backend_.reset();
    return st;
  }
  if (cfg_.enable_warmup) {
    st = backend_->warmup();
    if (!st.is_ok()) {
      backend_.reset();
      return st;
    }
  }

  event_fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  if (event_fd_ < 0) {
    backend_.reset();
    return Status::error(errno, "Failed to create Linux eventfd");
  }

  {
    std::lock_guard<std::mutex> lock(metrics_mu_);
    metrics_ = ServingMetrics{};
    metrics_.weight_bytes_gpu0 = backend_->weight_bytes(0);
    metrics_.weight_bytes_gpu1 = backend_->weight_bytes(1);
    metrics_.effective_max_seq_len = backend_->effective_max_seq_len();
    metrics_.max_batch_size = std::max(1, backend_->max_batch_size());
    metrics_.kv_pool_gpu_bytes = backend_->kv_pool_gpu_bytes();
    metrics_.kv_pool_gpu_pages = backend_->kv_pool_gpu_pages();
    metrics_.kv_pool_gpu_tokens = backend_->kv_pool_gpu_tokens();
    metrics_.kv_pool_host_bytes = backend_->kv_pool_host_bytes();
    metrics_.kv_pool_host_entries = backend_->kv_pool_host_entries();
    metrics_.kv_pool_host_pages = backend_->kv_pool_host_pages();
    metrics_.mtp_enabled = backend_->has_mtp();
    metrics_.vision_enabled = backend_->has_vision();
    metrics_.prefix_cache_enabled = backend_->has_prefix_cache();
    metrics_.parallel_plan_summary = backend_->parallel_plan_summary();
    total_decode_ms_ = 0.0;
  }

  cancel_all_watermark_.store(0, std::memory_order_release);
  stopping_.store(false, std::memory_order_release);
  worker_ = std::thread(&AsyncServingEngine::worker_main, this);
  return Status::ok();
}

void AsyncServingEngine::stop() {
  {
    std::lock_guard<std::mutex> lock(req_mu_);
    stopping_.store(true, std::memory_order_release);
  }
  req_cv_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }
  if (event_fd_ >= 0) {
    ::close(event_fd_);
    event_fd_ = -1;
  }
  backend_.reset();
  // Note: keep plugin_handle_ loaded for process lifetime so CUDA static
  // destructors do not race with dlclose.
}

uint64_t AsyncServingEngine::submit(std::vector<int32_t> prompt_ids,
                                    std::vector<OwnedImageInput> images,
                                    SamplingParams params) {
  const uint64_t id = next_req_id_.fetch_add(1, std::memory_order_relaxed);
  {
    std::lock_guard<std::mutex> lock(req_mu_);
    req_queue_.push_back(PendingRequest{id, std::move(prompt_ids),
                                        std::move(images), std::move(params)});
  }
  req_cv_.notify_one();
  return id;
}

void AsyncServingEngine::cancel(uint64_t req_id) {
  std::lock_guard<std::mutex> lock(req_mu_);
  cancelled_ids_.insert(req_id);
}

void AsyncServingEngine::cancel_all() noexcept {
  const uint64_t wm = next_req_id_.load(std::memory_order_acquire);
  uint64_t cur = cancel_all_watermark_.load(std::memory_order_relaxed);
  while (cur < wm &&
         !cancel_all_watermark_.compare_exchange_weak(
             cur, wm, std::memory_order_release, std::memory_order_relaxed)) {
  }
}

bool AsyncServingEngine::is_cancelled(uint64_t req_id) {
  if (req_id < cancel_all_watermark_.load(std::memory_order_acquire)) {
    return true;
  }
  std::lock_guard<std::mutex> lock(req_mu_);
  return cancelled_ids_.count(req_id) > 0;
}

void AsyncServingEngine::push_event(TokenEvent ev) {
  {
    std::lock_guard<std::mutex> lock(ev_mu_);
    ev_queue_.push_back(std::move(ev));
  }
  if (event_fd_ >= 0) {
    const uint64_t one = 1;
    ssize_t wr = ::write(event_fd_, &one, sizeof(one));
    (void)wr;
  }
}

std::vector<TokenEvent> AsyncServingEngine::drain_events() {
  if (event_fd_ >= 0) {
    uint64_t cnt = 0;
    while (::read(event_fd_, &cnt, sizeof(cnt)) > 0) {
    }
  }
  std::vector<TokenEvent> out;
  std::lock_guard<std::mutex> lock(ev_mu_);
  out.swap(ev_queue_);
  return out;
}

ServingMetrics AsyncServingEngine::metrics() const {
  std::lock_guard<std::mutex> lock(metrics_mu_);
  return metrics_;
}

void AsyncServingEngine::worker_main() {
  const int32_t max_batch = std::max(1, backend_->max_batch_size());
  const int32_t eos_id = backend_->eos_token_id();
  const int32_t think_open = backend_->think_open_token_id();
  const int32_t think_close = backend_->think_close_token_id();

  struct ActiveRequest {
    PendingRequest req;
    int32_t slot_id = -1;
    std::vector<int32_t> stops;
    int32_t max_tokens = 1;
    int32_t mtp_k = 0;
    int32_t prompt_len = 0;
    int32_t cached_tokens = 0;
    int32_t generated = 0;
    bool in_thinking = false;
    int32_t thinking_tokens = 0;
    bool thinking_closed_by_budget = false;
    bool finished = false;
    bool finalized = false;
    double decode_ms = 0.0;
    uint64_t draft_prop = 0;
    uint64_t draft_acc = 0;
  };

  auto emit_error = [&](uint64_t req_id, int32_t prompt_len,
                        int32_t cached_tokens, int32_t gen_so_far,
                        const std::string &msg) {
    TokenEvent ev;
    ev.req_id = req_id;
    ev.finish_reason = FinishReason::Error;
    ev.prompt_tokens = prompt_len;
    ev.cached_tokens = cached_tokens;
    ev.completion_tokens = gen_so_far;
    ev.error_message = msg;
    push_event(std::move(ev));
  };

  auto finalize_request = [&](ActiveRequest &ar) {
    if (ar.finalized)
      return;
    ar.finalized = true;
    if (ar.slot_id >= 0) {
      backend_->release_slot(ar.slot_id);
      ar.slot_id = -1;
    }
    {
      std::lock_guard<std::mutex> lock(req_mu_);
      cancelled_ids_.erase(ar.req.req_id);
    }
    {
      std::lock_guard<std::mutex> lock(metrics_mu_);
      metrics_.requests_completed += 1;
      metrics_.total_prompt_tokens += static_cast<uint64_t>(ar.prompt_len);
      metrics_.total_cached_tokens += static_cast<uint64_t>(ar.cached_tokens);
      if (ar.cached_tokens > 0)
        metrics_.prefix_cache_hits += 1;
      metrics_.total_generated_tokens += static_cast<uint64_t>(ar.generated);
      metrics_.total_draft_proposed += ar.draft_prop;
      metrics_.total_draft_accepted += ar.draft_acc;
      if (ar.decode_ms > 0.0 && ar.generated > 1) {
        metrics_.last_decode_tps =
            static_cast<double>(ar.generated - 1) * 1000.0 / ar.decode_ms;
      }
      if (total_decode_ms_ > 0.0) {
        metrics_.avg_decode_tps =
            static_cast<double>(metrics_.total_generated_tokens) * 1000.0 /
            total_decode_ms_;
      }
    }
  };

  auto process_emitted = [&](ActiveRequest &ar,
                             const std::vector<int32_t> &raw_tokens) {
    std::vector<int32_t> emit;
    emit.reserve(raw_tokens.size());
    FinishReason fr = FinishReason::None;

    for (int32_t t : raw_tokens) {
      if (contains_token(ar.stops, t)) {
        fr = FinishReason::StopToken;
        ar.finished = true;
        break;
      }
      emit.push_back(t);
      ++ar.generated;
      if (think_open >= 0 && t == think_open) {
        ar.in_thinking = true;
      } else if (think_close >= 0 && t == think_close) {
        ar.in_thinking = false;
      } else if (ar.in_thinking) {
        ++ar.thinking_tokens;
      }
      if (ar.generated >= ar.max_tokens) {
        fr = FinishReason::Length;
        ar.finished = true;
        break;
      }
    }

    if (ar.finished) {
      // Finalize slot & metrics BEFORE signaling terminal TokenEvent via
      // eventfd.
      finalize_request(ar);
    }

    if (!emit.empty() || fr != FinishReason::None) {
      TokenEvent ev;
      ev.req_id = ar.req.req_id;
      ev.token_ids = std::move(emit);
      ev.finish_reason = fr;
      ev.prompt_tokens = ar.prompt_len;
      ev.cached_tokens = ar.cached_tokens;
      ev.completion_tokens = ar.generated;
      push_event(std::move(ev));
    }
  };

  std::vector<ActiveRequest> active;
  active.reserve(static_cast<size_t>(max_batch));
  std::optional<ActiveRequest> prefilling;
  const bool use_chunked_prefill = backend_->supports_chunked_prefill();

  while (true) {
    // 1. Wait if nothing is active/prefilling and queue is empty.
    if (active.empty() && !prefilling.has_value()) {
      std::unique_lock<std::mutex> lock(req_mu_);
      req_cv_.wait(lock, [&]() {
        return stopping_.load(std::memory_order_acquire) || !req_queue_.empty();
      });
      if (stopping_.load(std::memory_order_acquire) && req_queue_.empty()) {
        break;
      }
    }

    // 2. Admit queued requests & advance chunked prefill interleaved with
    //    active decode batches (prevents multi-second HoL stalls while keeping
    //    single-request cold prefills and warm prefix-cached waves full speed).
    double admitted_prefill_ms = 0.0;
    while (true) {
      if (prefilling.has_value()) {
        auto &pr = *prefilling;
        if (stopping_.load(std::memory_order_acquire) ||
            is_cancelled(pr.req.req_id)) {
          TokenEvent ev;
          ev.req_id = pr.req.req_id;
          ev.finish_reason = FinishReason::Aborted;
          ev.prompt_tokens = pr.prompt_len;
          push_event(std::move(ev));
          pr.finished = true;
          finalize_request(pr);
          prefilling.reset();
          continue;
        }
        bool done = false;
        BackendStepOutput p_out;
        auto st = backend_->step_prefill_slot(pr.slot_id, 1, done, p_out);
        if (!st.is_ok()) {
          backend_->release_slot(pr.slot_id);
          pr.slot_id = -1;
          emit_error(pr.req.req_id, pr.prompt_len, 0, 0, st.message);
          prefilling.reset();
          continue;
        }
        admitted_prefill_ms += p_out.elapsed_ms;
        if (done) {
          pr.cached_tokens = p_out.cached_tokens;
          process_emitted(pr, p_out.token_ids);
          if (pr.finished) {
            finalize_request(pr);
          } else {
            active.push_back(std::move(pr));
          }
          prefilling.reset();
          if (!active.empty() && admitted_prefill_ms >= 200.0)
            break;
          continue;
        }
        // Multi-chunk cold prefill: when decoders are active, yield after one
        // chunk so active requests keep streaming (~70 ms max ITL); when idle,
        // continue immediately while checking cancellation between chunks.
        if (!active.empty())
          break;
        continue;
      }

      if (static_cast<int32_t>(active.size()) >= max_batch)
        break;
      if (!active.empty() && admitted_prefill_ms >= 200.0)
        break;

      PendingRequest req;
      {
        std::lock_guard<std::mutex> lock(req_mu_);
        if (req_queue_.empty())
          break;
        const int32_t front_len =
            static_cast<int32_t>(req_queue_.front().prompt_ids.size());
        const int32_t est_pages = (front_len + 15) / 16 + 16;
        const bool front_cancelled =
            stopping_.load(std::memory_order_acquire) ||
            req_queue_.front().req_id <
                cancel_all_watermark_.load(std::memory_order_acquire) ||
            cancelled_ids_.count(req_queue_.front().req_id) > 0;
        if (!front_cancelled && !active.empty() &&
            backend_->available_kv_pages() < est_pages) {
          break;
        }
        req = std::move(req_queue_.front());
        req_queue_.pop_front();
      }

      const int32_t prompt_len = static_cast<int32_t>(req.prompt_ids.size());
      if (stopping_.load(std::memory_order_acquire) ||
          is_cancelled(req.req_id)) {
        TokenEvent ev;
        ev.req_id = req.req_id;
        ev.finish_reason = FinishReason::Aborted;
        ev.prompt_tokens = prompt_len;
        push_event(std::move(ev));
        std::lock_guard<std::mutex> lock(req_mu_);
        cancelled_ids_.erase(req.req_id);
        continue;
      }

      ActiveRequest ar;
      ar.req = std::move(req);
      ar.prompt_len = prompt_len;
      const int32_t max_ctx = backend_->effective_max_seq_len();
      if (max_ctx > 0 && prompt_len >= max_ctx) {
        emit_error(ar.req.req_id, prompt_len, 0, 0,
                   "Prompt length (" + std::to_string(prompt_len) +
                       ") exceeds engine effective max_seq_len (" +
                       std::to_string(max_ctx) + ")");
        continue;
      }
      ar.stops = ar.req.params.stop_token_ids;
      if (eos_id >= 0 && !contains_token(ar.stops, eos_id)) {
        ar.stops.push_back(eos_id);
      }
      ar.max_tokens = std::max(1, ar.req.params.max_tokens);
      if (max_ctx > 0) {
        ar.max_tokens = std::min(ar.max_tokens, max_ctx - prompt_len);
      }
      ar.mtp_k = (ar.req.params.mtp_k >= 0) ? ar.req.params.mtp_k
                                            : backend_->default_mtp_k();
      for (int32_t tid : ar.req.prompt_ids) {
        if (think_open >= 0 && tid == think_open)
          ar.in_thinking = true;
        else if (think_close >= 0 && tid == think_close)
          ar.in_thinking = false;
      }

      auto st = backend_->acquire_slot(ar.slot_id);
      if (!st.is_ok()) {
        emit_error(ar.req.req_id, prompt_len, 0, 0, st.message);
        continue;
      }

      if (use_chunked_prefill) {
        st = backend_->begin_prefill_slot(
            ar.slot_id, ar.req.prompt_ids, ar.req.images,
            ar.req.params.temperature, ar.req.params.seed, ar.req.params.top_p,
            ar.req.params.top_k);
        if (!st.is_ok()) {
          backend_->release_slot(ar.slot_id);
          emit_error(ar.req.req_id, prompt_len, 0, 0, st.message);
          continue;
        }
        // Release raw prompt/image copies once handed to backend's chunk state.
        ar.req.prompt_ids.clear();
        ar.req.images.clear();
        prefilling = std::move(ar);
        continue;
      }

      BackendStepOutput p_out;
      st = backend_->prefill_slot(ar.slot_id, ar.req.prompt_ids, ar.req.images,
                                  ar.req.params.temperature, ar.req.params.seed,
                                  p_out, ar.req.params.top_p,
                                  ar.req.params.top_k);
      if (!st.is_ok()) {
        backend_->release_slot(ar.slot_id);
        emit_error(ar.req.req_id, prompt_len, 0, 0, st.message);
        continue;
      }

      ar.cached_tokens = p_out.cached_tokens;
      admitted_prefill_ms += p_out.elapsed_ms;
      // Release prompt/image payload memory once prefilled.
      ar.req.prompt_ids.clear();
      ar.req.images.clear();

      process_emitted(ar, p_out.token_ids);
      if (ar.finished) {
        finalize_request(ar);
      } else {
        active.push_back(std::move(ar));
      }
    }

    if (active.empty()) {
      if (stopping_.load(std::memory_order_acquire) && !prefilling.has_value())
        break;
      continue;
    }

    // 3. Handle cancellations & engine-side thinking_budget per active slot.
    for (size_t i = 0; i < active.size();) {
      auto &ar = active[i];
      if (stopping_.load(std::memory_order_acquire) ||
          is_cancelled(ar.req.req_id)) {
        TokenEvent ev;
        ev.req_id = ar.req.req_id;
        ev.finish_reason = FinishReason::Aborted;
        ev.prompt_tokens = ar.prompt_len;
        ev.cached_tokens = ar.cached_tokens;
        ev.completion_tokens = ar.generated;
        push_event(std::move(ev));
        ar.finished = true;
        finalize_request(ar);
        active.erase(active.begin() + static_cast<ptrdiff_t>(i));
        continue;
      }

      if (ar.req.params.thinking_budget > 0 && ar.in_thinking &&
          !ar.thinking_closed_by_budget && think_close >= 0 &&
          ar.thinking_tokens >= ar.req.params.thinking_budget) {
        ar.thinking_closed_by_budget = true;
        ar.in_thinking = false;
        BackendStepOutput f_out;
        auto st = backend_->force_tokens_slot(
            ar.slot_id, {think_close}, ar.req.params.temperature, f_out,
            ar.req.params.top_p, ar.req.params.top_k);
        if (!st.is_ok()) {
          emit_error(ar.req.req_id, ar.prompt_len, ar.cached_tokens,
                     ar.generated, st.message);
          ar.finished = true;
          finalize_request(ar);
          active.erase(active.begin() + static_cast<ptrdiff_t>(i));
          continue;
        }
        std::vector<int32_t> forced;
        forced.push_back(think_close);
        for (int32_t nt : f_out.token_ids)
          forced.push_back(nt);
        process_emitted(ar, forced);
        if (ar.finished) {
          finalize_request(ar);
          active.erase(active.begin() + static_cast<ptrdiff_t>(i));
          continue;
        }
      }
      ++i;
    }

    if (active.empty())
      continue;

    // 4. Execute ONE batched decode/MTP step across all active sequences!
    //    Adaptive speculative depth is delegated to the backend SPI so each
    //    speculative drafter chooses its optimal per-batch verify width.
    const int32_t B = static_cast<int32_t>(active.size());
    const int32_t max_k_for_b = backend_->max_mtp_k_for_batch(B);
    int32_t batch_k = max_k_for_b;
    for (const auto &ar : active) {
      int32_t k_i = std::min(ar.mtp_k, max_k_for_b);
      if (B == 1) {
        const int32_t rem = ar.max_tokens - ar.generated;
        k_i = (rem <= 1) ? 0 : std::min(k_i, rem - 1);
      }
      batch_k = std::min(batch_k, k_i);
    }

    std::vector<BatchedStepItem> items;
    items.reserve(static_cast<size_t>(B));
    for (const auto &ar : active) {
      items.push_back(BatchedStepItem{ar.slot_id, ar.req.params.temperature,
                                      batch_k, ar.req.params.top_p,
                                      ar.req.params.top_k});
    }

    std::vector<BackendStepOutput> outs;
    auto st = backend_->step_batch(items, outs);
    if (!st.is_ok()) {
      for (auto &ar : active) {
        emit_error(ar.req.req_id, ar.prompt_len, ar.cached_tokens, ar.generated,
                   st.message);
        finalize_request(ar);
      }
      active.clear();
      continue;
    }

    // Track true wall-clock GPU decode time once per batched step.
    const double step_wall_ms = (!outs.empty()) ? outs[0].elapsed_ms : 0.0;
    {
      std::lock_guard<std::mutex> lock(metrics_mu_);
      total_decode_ms_ += step_wall_ms;
    }

    for (size_t i = 0; i < active.size(); ++i) {
      auto &ar = active[i];
      const auto &o = outs[i];
      ar.decode_ms += step_wall_ms;
      ar.draft_prop += static_cast<uint64_t>(o.draft_proposed);
      ar.draft_acc += static_cast<uint64_t>(o.draft_accepted);
      process_emitted(ar, o.token_ids);
    }

    for (size_t i = 0; i < active.size();) {
      if (active[i].finished) {
        finalize_request(active[i]);
        active.erase(active.begin() + static_cast<ptrdiff_t>(i));
      } else {
        ++i;
      }
    }
  }
}

} // namespace edgeng
