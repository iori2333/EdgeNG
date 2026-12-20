#include "edgeng/runtime/async_serving_engine.h"

#include <dlfcn.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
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
    metrics_.mtp_enabled = backend_->has_mtp();
    metrics_.vision_enabled = backend_->has_vision();
    total_decode_ms_ = 0.0;
  }

  stopping_.store(false, std::memory_order_release);
  worker_ = std::thread(&AsyncServingEngine::worker_main, this);
  return Status::ok();
}

void AsyncServingEngine::stop() {
  stopping_.store(true, std::memory_order_release);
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

bool AsyncServingEngine::is_cancelled(uint64_t req_id) {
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
  while (true) {
    PendingRequest req;
    {
      std::unique_lock<std::mutex> lock(req_mu_);
      req_cv_.wait(lock, [&]() {
        return stopping_.load(std::memory_order_acquire) || !req_queue_.empty();
      });
      if (stopping_.load(std::memory_order_acquire) && req_queue_.empty()) {
        break;
      }
      req = std::move(req_queue_.front());
      req_queue_.pop_front();
    }

    const int32_t prompt_len = static_cast<int32_t>(req.prompt_ids.size());
    if (is_cancelled(req.req_id)) {
      TokenEvent ev;
      ev.req_id = req.req_id;
      ev.finish_reason = FinishReason::Aborted;
      ev.prompt_tokens = prompt_len;
      push_event(std::move(ev));
      std::lock_guard<std::mutex> lock(req_mu_);
      cancelled_ids_.erase(req.req_id);
      continue;
    }

    // Build stop token list (always include backend EOS).
    std::vector<int32_t> stops = req.params.stop_token_ids;
    const int32_t eos_id = backend_->eos_token_id();
    if (eos_id >= 0 && !contains_token(stops, eos_id)) {
      stops.push_back(eos_id);
    }
    const int32_t max_tokens = std::max(1, req.params.max_tokens);
    const int32_t mtp_k =
        (req.params.mtp_k >= 0) ? req.params.mtp_k : backend_->default_mtp_k();
    const int32_t think_open = backend_->think_open_token_id();
    const int32_t think_close = backend_->think_close_token_id();

    auto emit_error = [&](const std::string &msg, int32_t gen_so_far) {
      TokenEvent ev;
      ev.req_id = req.req_id;
      ev.finish_reason = FinishReason::Error;
      ev.prompt_tokens = prompt_len;
      ev.completion_tokens = gen_so_far;
      ev.error_message = msg;
      push_event(std::move(ev));
    };

    auto st = backend_->reset_sequence();
    if (!st.is_ok()) {
      emit_error(st.message, 0);
      continue;
    }

    BackendStepOutput p_out;
    st = backend_->prefill(req.prompt_ids, req.images, req.params.temperature,
                           req.params.seed, p_out);
    if (!st.is_ok()) {
      emit_error(st.message, 0);
      continue;
    }

    int32_t generated = 0;
    bool in_thinking = false;
    int32_t thinking_tokens = 0;
    bool thinking_closed_by_budget = false;
    bool finished = false;
    double req_decode_ms = 0.0;
    uint64_t req_draft_prop = 0;
    uint64_t req_draft_acc = 0;

    // Check if prompt already ended inside `<think>` (e.g. assistant prefill).
    for (int32_t tid : req.prompt_ids) {
      if (think_open >= 0 && tid == think_open)
        in_thinking = true;
      else if (think_close >= 0 && tid == think_close)
        in_thinking = false;
    }

    auto process_emitted = [&](const std::vector<int32_t> &raw_tokens) {
      std::vector<int32_t> emit;
      emit.reserve(raw_tokens.size());
      FinishReason fr = FinishReason::None;

      for (int32_t t : raw_tokens) {
        if (contains_token(stops, t)) {
          // Emit the stop token too? Keep stop token out of visible text,
          // just signal StopToken cleanly (caller knows stop_reason).
          fr = FinishReason::StopToken;
          finished = true;
          break;
        }
        emit.push_back(t);
        ++generated;
        if (think_open >= 0 && t == think_open) {
          in_thinking = true;
        } else if (think_close >= 0 && t == think_close) {
          in_thinking = false;
        } else if (in_thinking) {
          ++thinking_tokens;
        }
        if (generated >= max_tokens) {
          fr = FinishReason::Length;
          finished = true;
          break;
        }
      }

      if (!emit.empty() || fr != FinishReason::None) {
        TokenEvent ev;
        ev.req_id = req.req_id;
        ev.token_ids = std::move(emit);
        ev.finish_reason = fr;
        ev.prompt_tokens = prompt_len;
        ev.cached_tokens = 0;
        ev.completion_tokens = generated;
        push_event(std::move(ev));
      }
    };

    process_emitted(p_out.token_ids);

    while (!finished) {
      if (stopping_.load(std::memory_order_acquire) ||
          is_cancelled(req.req_id)) {
        TokenEvent ev;
        ev.req_id = req.req_id;
        ev.finish_reason = FinishReason::Aborted;
        ev.prompt_tokens = prompt_len;
        ev.completion_tokens = generated;
        push_event(std::move(ev));
        finished = true;
        break;
      }

      // Engine-side hard thinking_budget enforcement: inject `</think>`!
      if (req.params.thinking_budget > 0 && in_thinking &&
          !thinking_closed_by_budget && think_close >= 0 &&
          thinking_tokens >= req.params.thinking_budget) {
        thinking_closed_by_budget = true;
        in_thinking = false;
        BackendStepOutput f_out;
        st = backend_->force_tokens({think_close}, req.params.temperature,
                                    f_out);
        if (!st.is_ok()) {
          emit_error(st.message, generated);
          finished = true;
          break;
        }
        std::vector<int32_t> forced;
        forced.push_back(think_close);
        for (int32_t nt : f_out.token_ids)
          forced.push_back(nt);
        process_emitted(forced);
        continue;
      }

      // Cap MTP K when close to max_tokens to avoid wasted drafts.
      const int32_t rem = max_tokens - generated;
      const int32_t eff_k = (rem <= 1) ? 0 : std::min(mtp_k, rem - 1);

      BackendStepOutput s_out;
      st = backend_->step(eff_k, req.params.temperature, s_out);
      if (!st.is_ok()) {
        emit_error(st.message, generated);
        finished = true;
        break;
      }
      req_decode_ms += s_out.elapsed_ms;
      req_draft_prop += static_cast<uint64_t>(s_out.draft_proposed);
      req_draft_acc += static_cast<uint64_t>(s_out.draft_accepted);
      process_emitted(s_out.token_ids);
    }

    {
      std::lock_guard<std::mutex> lock(req_mu_);
      cancelled_ids_.erase(req.req_id);
    }
    {
      std::lock_guard<std::mutex> lock(metrics_mu_);
      metrics_.requests_completed += 1;
      metrics_.total_prompt_tokens += static_cast<uint64_t>(prompt_len);
      metrics_.total_generated_tokens += static_cast<uint64_t>(generated);
      metrics_.total_draft_proposed += req_draft_prop;
      metrics_.total_draft_accepted += req_draft_acc;
      total_decode_ms_ += req_decode_ms;
      if (req_decode_ms > 0.0 && generated > 1) {
        metrics_.last_decode_tps =
            static_cast<double>(generated - 1) * 1000.0 / req_decode_ms;
      }
      if (total_decode_ms_ > 0.0) {
        metrics_.avg_decode_tps =
            static_cast<double>(metrics_.total_generated_tokens) * 1000.0 /
            total_decode_ms_;
      }
    }
  }
}

} // namespace edgeng
