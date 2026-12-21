#include "edgeng-core-ffi/src/lib.rs.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "edgeng/spi/parallel.h"
#include "edgeng/spi/serving_engine.h"

namespace edgeng::ffi {

namespace {

void throw_if_err(const Status &st) {
  if (!st.is_ok()) {
    throw std::runtime_error(st.message.empty() ? "EdgeNG runtime error"
                                                : st.message);
  }
}

FfiFinishReason to_ffi_finish_reason(FinishReason r) {
  switch (r) {
  case FinishReason::None:
    return FfiFinishReason::None;
  case FinishReason::StopToken:
    return FfiFinishReason::StopToken;
  case FinishReason::Length:
    return FfiFinishReason::Length;
  case FinishReason::Aborted:
    return FfiFinishReason::Aborted;
  case FinishReason::Error:
    return FfiFinishReason::Error;
  default:
    return FfiFinishReason::None;
  }
}

ServingEngineConfig to_cpp_config(const FfiEngineConfig &cfg) {
  ServingEngineConfig out;
  out.model_type = std::string(cfg.model_type.data(), cfg.model_type.size());
  out.model_dir = std::string(cfg.model_dir.data(), cfg.model_dir.size());
  out.device_ids.assign(cfg.device_ids.begin(), cfg.device_ids.end());
  out.max_seq_len = cfg.max_seq_len;
  out.max_batch_size = cfg.max_batch_size;
  out.max_mtp_k = cfg.max_mtp_k;
  out.max_vram_bytes = cfg.max_vram_bytes;
  out.max_vram_bytes_per_gpu.assign(cfg.max_vram_bytes_per_gpu.begin(),
                                    cfg.max_vram_bytes_per_gpu.end());
  out.gpu_memory_utilization = cfg.gpu_memory_utilization;
  out.host_kv_cache_bytes = cfg.host_kv_cache_bytes;
  out.use_cuda_graph = cfg.use_cuda_graph;
  out.enable_mtp = cfg.enable_mtp;
  out.enable_vision = cfg.enable_vision;
  out.enable_prefix_cache = cfg.enable_prefix_cache;
  out.enable_warmup = cfg.enable_warmup;

  if (!cfg.parallel_plan_json.empty()) {
    std::string plan_json(cfg.parallel_plan_json.data(),
                          cfg.parallel_plan_json.size());
    throw_if_err(parse_parallel_plan_json(plan_json, out.parallel_plan));
  }
  for (const auto &ov : cfg.parallel_overrides) {
    std::string ov_str(ov.data(), ov.size());
    throw_if_err(apply_parallel_override(out.parallel_plan, ov_str));
  }
  for (const auto &kv : cfg.model_options) {
    out.model_options.emplace(std::string(kv.key.data(), kv.key.size()),
                              std::string(kv.value.data(), kv.value.size()));
  }
  return out;
}

} // namespace

void EngineHandle::start(const FfiEngineConfig &cfg, rust::Str plugin_so_path) {
  ServingEngineConfig cpp_cfg = to_cpp_config(cfg);
  std::string plugin_path(plugin_so_path.data(), plugin_so_path.size());
  throw_if_err(engine_.start(cpp_cfg, plugin_path));
}

void EngineHandle::stop() const { engine_.stop(); }

int32_t EngineHandle::event_fd() const {
  return static_cast<int32_t>(engine_.event_fd());
}

uint64_t EngineHandle::submit(rust::Slice<const int32_t> prompt_ids,
                              rust::Slice<const FfiImageInput> images,
                              const FfiSamplingParams &params) const {
  std::vector<int32_t> cpp_prompt(prompt_ids.begin(), prompt_ids.end());

  std::vector<OwnedImageInput> cpp_images;
  cpp_images.reserve(images.size());
  for (const auto &img : images) {
    OwnedImageInput oi;
    oi.image_hash = img.image_hash;
    oi.grid_thw = img.grid_thw;
    oi.token_offset = img.token_offset;
    oi.num_tokens = img.num_tokens;
    oi.pixels_bf16.assign(img.pixels_bf16.begin(), img.pixels_bf16.end());
    cpp_images.push_back(std::move(oi));
  }

  SamplingParams cpp_params;
  cpp_params.temperature = params.temperature;
  cpp_params.top_p = params.top_p;
  cpp_params.top_k = params.top_k;
  cpp_params.max_tokens = params.max_tokens;
  cpp_params.thinking_budget = params.thinking_budget;
  cpp_params.mtp_k = params.mtp_k;
  cpp_params.seed = params.seed;
  cpp_params.stop_token_ids.assign(params.stop_token_ids.begin(),
                                   params.stop_token_ids.end());

  return engine_.submit(std::move(cpp_prompt), std::move(cpp_images),
                        std::move(cpp_params));
}

void EngineHandle::cancel(uint64_t req_id) const { engine_.cancel(req_id); }

void EngineHandle::cancel_all() const noexcept { engine_.cancel_all(); }

rust::Vec<FfiTokenEvent> EngineHandle::drain_events() const {
  std::vector<TokenEvent> raw = engine_.drain_events();
  rust::Vec<FfiTokenEvent> out;
  out.reserve(raw.size());
  for (const auto &ev : raw) {
    FfiTokenEvent fe;
    fe.req_id = ev.req_id;
    fe.token_ids.reserve(ev.token_ids.size());
    for (int32_t tid : ev.token_ids) {
      fe.token_ids.push_back(tid);
    }
    fe.finish_reason = to_ffi_finish_reason(ev.finish_reason);
    fe.prompt_tokens = ev.prompt_tokens;
    fe.cached_tokens = ev.cached_tokens;
    fe.completion_tokens = ev.completion_tokens;
    fe.error_message = rust::String::lossy(ev.error_message);
    out.push_back(std::move(fe));
  }
  return out;
}

FfiServingMetrics EngineHandle::metrics() const {
  ServingMetrics m = engine_.metrics();
  FfiServingMetrics out;
  out.requests_completed = m.requests_completed;
  out.total_prompt_tokens = m.total_prompt_tokens;
  out.total_cached_tokens = m.total_cached_tokens;
  out.prefix_cache_hits = m.prefix_cache_hits;
  out.total_generated_tokens = m.total_generated_tokens;
  out.total_draft_proposed = m.total_draft_proposed;
  out.total_draft_accepted = m.total_draft_accepted;
  out.last_decode_tps = m.last_decode_tps;
  out.avg_decode_tps = m.avg_decode_tps;
  out.weight_bytes_gpu0 = m.weight_bytes_gpu0;
  out.weight_bytes_gpu1 = m.weight_bytes_gpu1;
  out.effective_max_seq_len = m.effective_max_seq_len;
  out.max_batch_size = m.max_batch_size;
  out.kv_pool_gpu_bytes = m.kv_pool_gpu_bytes;
  out.kv_pool_gpu_pages = m.kv_pool_gpu_pages;
  out.kv_pool_gpu_tokens = m.kv_pool_gpu_tokens;
  out.kv_pool_host_bytes = m.kv_pool_host_bytes;
  out.kv_pool_host_entries = m.kv_pool_host_entries;
  out.kv_pool_host_pages = m.kv_pool_host_pages;
  out.mtp_enabled = m.mtp_enabled;
  out.vision_enabled = m.vision_enabled;
  out.prefix_cache_enabled = m.prefix_cache_enabled;
  out.parallel_plan_summary = rust::String::lossy(m.parallel_plan_summary);
  return out;
}

std::unique_ptr<EngineHandle> new_engine() {
  return std::make_unique<EngineHandle>();
}

rust::Vec<rust::String> list_backends() {
  std::vector<std::string> raw =
      ServingBackendRegistry::instance().list_backends();
  rust::Vec<rust::String> out;
  out.reserve(raw.size());
  for (const auto &s : raw) {
    out.push_back(rust::String::lossy(s));
  }
  return out;
}

void validate_parallel_plan(rust::Str json_text,
                            rust::Slice<const rust::String> overrides) {
  ParallelPlan plan;
  if (!json_text.empty()) {
    std::string js(json_text.data(), json_text.size());
    throw_if_err(parse_parallel_plan_json(js, plan));
  }
  for (const auto &ov : overrides) {
    std::string ov_str(ov.data(), ov.size());
    throw_if_err(apply_parallel_override(plan, ov_str));
  }
}

} // namespace edgeng::ffi
