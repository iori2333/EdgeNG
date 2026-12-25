//! Safe Rust `cxx` bindings for EdgeNG's model-agnostic C++20 `AsyncServingEngine`.

use cxx::UniquePtr;

#[cxx::bridge(namespace = "edgeng::ffi")]
pub mod ffi {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(u8)]
    pub enum FfiFinishReason {
        None = 0,
        StopToken = 1,
        Length = 2,
        Aborted = 3,
        Error = 4,
    }

    #[derive(Debug, Clone)]
    pub struct FfiKeyValue {
        pub key: String,
        pub value: String,
    }

    #[derive(Debug, Clone)]
    pub struct FfiEngineConfig {
        pub model_type: String,
        pub model_dir: String,
        pub device_ids: Vec<i32>,
        pub max_seq_len: i32,
        pub max_batch_size: i32,
        pub max_mtp_k: i32,
        pub max_vram_bytes: usize,
        pub max_vram_bytes_per_gpu: Vec<usize>,
        pub gpu_memory_utilization: f32,
        pub host_kv_cache_bytes: i64,
        pub use_cuda_graph: bool,
        pub enable_mtp: bool,
        pub enable_vision: bool,
        pub enable_prefix_cache: bool,
        pub enable_warmup: bool,
        pub parallel_plan_json: String,
        pub parallel_overrides: Vec<String>,
        pub model_options: Vec<FfiKeyValue>,
    }

    #[derive(Debug, Clone)]
    pub struct FfiSamplingParams {
        pub temperature: f32,
        pub top_p: f32,
        pub top_k: i32,
        pub max_tokens: i32,
        pub thinking_budget: i32,
        pub mtp_k: i32,
        pub seed: u64,
        pub stop_token_ids: Vec<i32>,
    }

    #[derive(Debug, Clone)]
    pub struct FfiImageInput {
        pub image_hash: u64,
        pub grid_thw: [i32; 3],
        pub token_offset: i32,
        pub num_tokens: i32,
        pub pixels_bf16: Vec<u16>,
    }

    #[derive(Debug, Clone)]
    pub struct FfiTokenEvent {
        pub req_id: u64,
        pub token_ids: Vec<i32>,
        pub finish_reason: FfiFinishReason,
        pub prompt_tokens: i32,
        pub cached_tokens: i32,
        pub completion_tokens: i32,
        pub error_message: String,
    }

    #[derive(Debug, Clone)]
    pub struct FfiServingMetrics {
        pub requests_completed: u64,
        pub total_prompt_tokens: u64,
        pub total_cached_tokens: u64,
        pub prefix_cache_hits: u64,
        pub total_generated_tokens: u64,
        pub total_draft_proposed: u64,
        pub total_draft_accepted: u64,
        pub last_decode_tps: f64,
        pub avg_decode_tps: f64,
        pub weight_bytes_gpu0: usize,
        pub weight_bytes_gpu1: usize,
        pub effective_max_seq_len: i32,
        pub max_batch_size: i32,
        pub kv_pool_gpu_bytes: usize,
        pub kv_pool_gpu_pages: i32,
        pub kv_pool_gpu_tokens: i32,
        pub kv_pool_host_bytes: usize,
        pub kv_pool_host_entries: i32,
        pub kv_pool_host_pages: i32,
        pub mtp_enabled: bool,
        pub vision_enabled: bool,
        pub prefix_cache_enabled: bool,
        pub parallel_plan_summary: String,
    }

    unsafe extern "C++" {
        include!("csrc/bridge.h");

        type EngineHandle;

        fn new_engine() -> UniquePtr<EngineHandle>;
        fn start(
            self: Pin<&mut EngineHandle>,
            cfg: &FfiEngineConfig,
            plugin_so_path: &str,
        ) -> Result<()>;
        fn stop(self: &EngineHandle);
        fn event_fd(self: &EngineHandle) -> i32;
        fn submit(
            self: &EngineHandle,
            prompt_ids: &[i32],
            images: &[FfiImageInput],
            params: &FfiSamplingParams,
        ) -> u64;
        fn cancel(self: &EngineHandle, req_id: u64);
        fn cancel_all(self: &EngineHandle);
        fn drain_events(self: &EngineHandle) -> Vec<FfiTokenEvent>;
        fn metrics(self: &EngineHandle) -> FfiServingMetrics;

        fn list_backends() -> Vec<String>;
        fn validate_parallel_plan(json_text: &str, overrides: &[String]) -> Result<()>;
    }
}

pub use ffi::{
    FfiEngineConfig, FfiFinishReason, FfiImageInput, FfiKeyValue, FfiSamplingParams,
    FfiServingMetrics, FfiTokenEvent,
};

impl FfiFinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            FfiFinishReason::None => "none",
            FfiFinishReason::StopToken => "stop",
            FfiFinishReason::Length => "length",
            FfiFinishReason::Aborted => "aborted",
            FfiFinishReason::Error => "error",
            _ => "none",
        }
    }
}

/// Thread-safe Rust wrapper owning an `edgeng::ffi::EngineHandle`.
pub struct CppEngine {
    inner: UniquePtr<ffi::EngineHandle>,
}

// SAFETY: Once started, all `&self` methods on `EngineHandle` (`submit`,
// `cancel`, `cancel_all`, `drain_events`, `metrics`, `event_fd`, `stop`)
// delegate to internally synchronized or lock-free methods on
// `edgeng::AsyncServingEngine`. `start()` requires `&mut self`.
unsafe impl Send for CppEngine {}
unsafe impl Sync for CppEngine {}

impl CppEngine {
    pub fn new() -> Self {
        Self {
            inner: ffi::new_engine(),
        }
    }

    pub fn start(
        &mut self,
        cfg: &FfiEngineConfig,
        plugin_so_path: &str,
    ) -> Result<(), cxx::Exception> {
        self.inner.pin_mut().start(cfg, plugin_so_path)
    }

    pub fn stop(&self) {
        self.inner.stop();
    }

    pub fn event_fd(&self) -> i32 {
        self.inner.event_fd()
    }

    pub fn submit(
        &self,
        prompt_ids: &[i32],
        images: &[FfiImageInput],
        params: &FfiSamplingParams,
    ) -> u64 {
        self.inner.submit(prompt_ids, images, params)
    }

    pub fn cancel(&self, req_id: u64) {
        self.inner.cancel(req_id);
    }

    pub fn cancel_all(&self) {
        self.inner.cancel_all();
    }

    pub fn drain_events(&self) -> Vec<FfiTokenEvent> {
        self.inner.drain_events()
    }

    pub fn metrics(&self) -> FfiServingMetrics {
        self.inner.metrics()
    }
}

impl Default for CppEngine {
    fn default() -> Self {
        Self::new()
    }
}

pub fn list_backends() -> Vec<String> {
    ffi::list_backends()
}

pub fn compiled_cuda_archs() -> &'static str {
    env!("EDGENG_COMPILED_CUDA_ARCHS")
}

pub fn validate_parallel_plan(
    json_text: &str,
    overrides: &[String],
) -> Result<(), cxx::Exception> {
    ffi::validate_parallel_plan(json_text, overrides)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_list_backends_and_parallel_plan_validation() {
        let _backends = list_backends();

        let valid_json = r#"{
            "devices": [0, 1],
            "components": {
                "vision": { "mode": "pp", "stages": [[0], [1]], "stage_layers": [14, 13] },
                "moe_routed": { "mode": "ep", "size": 2 }
            }
        }"#;
        let overrides = vec![
            "vision=pp:20+7".to_string(),
            "moe_routed=ep:152,104".to_string(),
        ];
        validate_parallel_plan(valid_json, &overrides).expect("valid plan should pass");

        let bad = vec!["vision=badmode:9".to_string()];
        assert!(
            validate_parallel_plan(valid_json, &bad).is_err(),
            "invalid override mode must fail"
        );
    }
}
