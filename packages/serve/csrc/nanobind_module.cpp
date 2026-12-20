#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "edgeng/runtime/async_serving_engine.h"
#include "edgeng/spi/serving_engine.h"

namespace nb = nanobind;

namespace {

void throw_if_err(const edgeng::Status &st) {
  if (!st.is_ok()) {
    throw std::runtime_error(st.message.empty() ? "EdgeNG runtime error"
                                                : st.message);
  }
}

void set_image_pixels_bf16(
    edgeng::OwnedImageInput &self,
    nb::ndarray<nb::numpy, const uint16_t, nb::c_contig> arr) {
  const size_t n = arr.size();
  self.pixels_bf16.resize(n);
  if (n > 0) {
    std::memcpy(self.pixels_bf16.data(), arr.data(), n * sizeof(uint16_t));
  }
}

} // namespace

NB_MODULE(_edgeng_ext, m) {
  m.doc() = "EdgeNG model-agnostic nanobind + eventfd async serving bridge";

  nb::enum_<edgeng::FinishReason>(m, "FinishReason")
      .value("None_", edgeng::FinishReason::None)
      .value("StopToken", edgeng::FinishReason::StopToken)
      .value("Length", edgeng::FinishReason::Length)
      .value("Aborted", edgeng::FinishReason::Aborted)
      .value("Error", edgeng::FinishReason::Error);

  nb::class_<edgeng::SamplingParams>(m, "SamplingParams")
      .def(nb::init<>())
      .def_rw("temperature", &edgeng::SamplingParams::temperature)
      .def_rw("top_p", &edgeng::SamplingParams::top_p)
      .def_rw("top_k", &edgeng::SamplingParams::top_k)
      .def_rw("max_tokens", &edgeng::SamplingParams::max_tokens)
      .def_rw("thinking_budget", &edgeng::SamplingParams::thinking_budget)
      .def_rw("mtp_k", &edgeng::SamplingParams::mtp_k)
      .def_rw("seed", &edgeng::SamplingParams::seed)
      .def_rw("stop_token_ids", &edgeng::SamplingParams::stop_token_ids);

  nb::class_<edgeng::OwnedImageInput>(m, "OwnedImageInput")
      .def(nb::init<>())
      .def_rw("image_hash", &edgeng::OwnedImageInput::image_hash)
      .def_rw("grid_thw", &edgeng::OwnedImageInput::grid_thw)
      .def_rw("token_offset", &edgeng::OwnedImageInput::token_offset)
      .def_rw("num_tokens", &edgeng::OwnedImageInput::num_tokens)
      .def("set_pixels_bf16", &set_image_pixels_bf16, nb::arg("pixels_u16"),
           "Copy contiguous uint16 BF16 patch tensor into OwnedImageInput");

  nb::class_<edgeng::TokenEvent>(m, "TokenEvent")
      .def(nb::init<>())
      .def_ro("req_id", &edgeng::TokenEvent::req_id)
      .def_ro("token_ids", &edgeng::TokenEvent::token_ids)
      .def_ro("finish_reason", &edgeng::TokenEvent::finish_reason)
      .def_ro("prompt_tokens", &edgeng::TokenEvent::prompt_tokens)
      .def_ro("cached_tokens", &edgeng::TokenEvent::cached_tokens)
      .def_ro("completion_tokens", &edgeng::TokenEvent::completion_tokens)
      .def_ro("error_message", &edgeng::TokenEvent::error_message);

  nb::class_<edgeng::ServingEngineConfig>(m, "ServingEngineConfig")
      .def(nb::init<>())
      .def_rw("model_type", &edgeng::ServingEngineConfig::model_type)
      .def_rw("model_dir", &edgeng::ServingEngineConfig::model_dir)
      .def_rw("device_ids", &edgeng::ServingEngineConfig::device_ids)
      .def_rw("max_seq_len", &edgeng::ServingEngineConfig::max_seq_len)
      .def_rw("max_batch_size", &edgeng::ServingEngineConfig::max_batch_size)
      .def_rw("max_mtp_k", &edgeng::ServingEngineConfig::max_mtp_k)
      .def_rw("max_vram_bytes", &edgeng::ServingEngineConfig::max_vram_bytes)
      .def_rw("max_vram_bytes_per_gpu",
              &edgeng::ServingEngineConfig::max_vram_bytes_per_gpu)
      .def_rw("gpu_memory_utilization",
              &edgeng::ServingEngineConfig::gpu_memory_utilization)
      .def_rw("host_kv_cache_bytes",
              &edgeng::ServingEngineConfig::host_kv_cache_bytes)
      .def_rw("use_cuda_graph", &edgeng::ServingEngineConfig::use_cuda_graph)
      .def_rw("enable_mtp", &edgeng::ServingEngineConfig::enable_mtp)
      .def_rw("enable_vision", &edgeng::ServingEngineConfig::enable_vision)
      .def_rw("enable_prefix_cache",
              &edgeng::ServingEngineConfig::enable_prefix_cache)
      .def_rw("enable_warmup", &edgeng::ServingEngineConfig::enable_warmup)
      .def_rw("model_options", &edgeng::ServingEngineConfig::model_options)
      .def(
          "load_parallel_plan_json",
          [](edgeng::ServingEngineConfig &self, const std::string &json_text) {
            throw_if_err(edgeng::parse_parallel_plan_json(json_text,
                                                          self.parallel_plan));
          },
          nb::arg("json_text"))
      .def(
          "apply_parallel_override",
          [](edgeng::ServingEngineConfig &self,
             const std::string &component_eq_spec) {
            throw_if_err(edgeng::apply_parallel_override(self.parallel_plan,
                                                         component_eq_spec));
          },
          nb::arg("component_eq_spec"));

  nb::class_<edgeng::ServingMetrics>(m, "ServingMetrics")
      .def(nb::init<>())
      .def_ro("requests_completed", &edgeng::ServingMetrics::requests_completed)
      .def_ro("total_prompt_tokens",
              &edgeng::ServingMetrics::total_prompt_tokens)
      .def_ro("total_cached_tokens",
              &edgeng::ServingMetrics::total_cached_tokens)
      .def_ro("prefix_cache_hits", &edgeng::ServingMetrics::prefix_cache_hits)
      .def_ro("total_generated_tokens",
              &edgeng::ServingMetrics::total_generated_tokens)
      .def_ro("total_draft_proposed",
              &edgeng::ServingMetrics::total_draft_proposed)
      .def_ro("total_draft_accepted",
              &edgeng::ServingMetrics::total_draft_accepted)
      .def_ro("last_decode_tps", &edgeng::ServingMetrics::last_decode_tps)
      .def_ro("avg_decode_tps", &edgeng::ServingMetrics::avg_decode_tps)
      .def_ro("weight_bytes_gpu0", &edgeng::ServingMetrics::weight_bytes_gpu0)
      .def_ro("weight_bytes_gpu1", &edgeng::ServingMetrics::weight_bytes_gpu1)
      .def_ro("effective_max_seq_len",
              &edgeng::ServingMetrics::effective_max_seq_len)
      .def_ro("max_batch_size", &edgeng::ServingMetrics::max_batch_size)
      .def_ro("kv_pool_gpu_bytes", &edgeng::ServingMetrics::kv_pool_gpu_bytes)
      .def_ro("kv_pool_gpu_pages", &edgeng::ServingMetrics::kv_pool_gpu_pages)
      .def_ro("kv_pool_gpu_tokens", &edgeng::ServingMetrics::kv_pool_gpu_tokens)
      .def_ro("kv_pool_host_bytes", &edgeng::ServingMetrics::kv_pool_host_bytes)
      .def_ro("kv_pool_host_entries",
              &edgeng::ServingMetrics::kv_pool_host_entries)
      .def_ro("kv_pool_host_pages", &edgeng::ServingMetrics::kv_pool_host_pages)
      .def_ro("mtp_enabled", &edgeng::ServingMetrics::mtp_enabled)
      .def_ro("vision_enabled", &edgeng::ServingMetrics::vision_enabled)
      .def_ro("prefix_cache_enabled",
              &edgeng::ServingMetrics::prefix_cache_enabled)
      .def_ro("parallel_plan_summary",
              &edgeng::ServingMetrics::parallel_plan_summary);

  nb::class_<edgeng::AsyncServingEngine>(m, "Engine")
      .def(nb::init<>())
      .def(
          "start",
          [](edgeng::AsyncServingEngine &self,
             const edgeng::ServingEngineConfig &cfg,
             const std::string &plugin_so_path) {
            throw_if_err(self.start(cfg, plugin_so_path));
          },
          nb::arg("config"), nb::arg("plugin_so_path") = "",
          nb::call_guard<nb::gil_scoped_release>())
      .def("stop", &edgeng::AsyncServingEngine::stop,
           nb::call_guard<nb::gil_scoped_release>())
      .def("event_fd", &edgeng::AsyncServingEngine::event_fd)
      .def(
          "submit",
          [](edgeng::AsyncServingEngine &self, std::vector<int32_t> prompt_ids,
             std::vector<edgeng::OwnedImageInput> images,
             edgeng::SamplingParams params) {
            return self.submit(std::move(prompt_ids), std::move(images),
                               std::move(params));
          },
          nb::arg("prompt_ids"),
          nb::arg("images") = std::vector<edgeng::OwnedImageInput>{},
          nb::arg("params") = edgeng::SamplingParams{},
          nb::call_guard<nb::gil_scoped_release>())
      .def("cancel", &edgeng::AsyncServingEngine::cancel, nb::arg("req_id"),
           nb::call_guard<nb::gil_scoped_release>())
      .def("cancel_all", &edgeng::AsyncServingEngine::cancel_all)
      .def("drain_events",
           [](edgeng::AsyncServingEngine &self) {
             std::vector<edgeng::TokenEvent> evs;
             {
               nb::gil_scoped_release rel;
               evs = self.drain_events();
             }
             return evs;
           })
      .def("metrics", &edgeng::AsyncServingEngine::metrics);

  m.def("list_backends", []() {
    return edgeng::ServingBackendRegistry::instance().list_backends();
  });
}
