//! Model codec SPI and plugin registry for `packages/serve`.
//!
//! `packages/serve` NEVER depends on model-specific crates. Model plugins live
//! under `packages/models/<model>/rust/` and register themselves through
//! `register_codec_plugin`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};

use anyhow::{bail, Context, Result};
use clap::{ArgMatches, Command};
use serde_json::Value;

use crate::hf::{HfResolveMode, HfResolveOptions};
use crate::ir::{CanonicalDelta, CanonicalRequest, CanonicalTool, EncodedPrompt};

/// Stateful incremental token-ID parser emitting `CanonicalDelta`s.
pub trait StreamParser: Send {
    fn feed(&mut self, token_ids: &[i32]) -> Vec<CanonicalDelta>;
    fn finish(&mut self) -> Vec<CanonicalDelta>;
    fn has_tool_calls(&self) -> bool;
}

/// Loaded model codec (tokenizer, chat encoder, vision preprocessor, stream parser).
pub trait ModelCodec: Send + Sync {
    fn model_type(&self) -> &str;

    fn encode_request(&self, req: &CanonicalRequest) -> Result<EncodedPrompt>;

    fn create_stream_parser(
        &self,
        tools: &[CanonicalTool],
        initial_in_thinking: bool,
    ) -> Box<dyn StreamParser>;

    fn count_tokens(&self, req: &CanonicalRequest) -> Result<usize> {
        Ok(self.encode_request(req)?.prompt_tokens())
    }

    /// Model-recommended default `(top_p, top_k)` for stochastic decoding.
    fn default_sampling_params(&self) -> (f32, i32) {
        (1.0, 0)
    }

    /// Resolve effective `(top_p, top_k)` for a request.
    ///
    /// Greedy requests (`temperature <= 0`) resolve to `(1.0, 0)`. For
    /// stochastic requests (`temperature > 0`), omitted fields fall back to
    /// `default_sampling_params()` while explicit client values take precedence.
    fn resolve_sampling_params(&self, req: &CanonicalRequest) -> (f32, i32) {
        if req.temperature <= 0.0 {
            return (1.0, 0);
        }
        let (def_top_p, def_top_k) = self.default_sampling_params();
        let eff_top_p = req.top_p.unwrap_or(def_top_p);
        let eff_top_k = req.top_k.unwrap_or(def_top_k);
        (eff_top_p, eff_top_k)
    }
}

/// Parameters passed to a model plugin's static analytical memory estimator.
#[derive(Debug, Clone)]
pub struct MemoryPlanRequest {
    pub model_dir: PathBuf,
    pub gpu_total_bytes: Vec<u64>,
    pub max_vram_bytes: u64,
    pub max_vram_bytes_per_gpu: Vec<u64>,
    pub gpu_memory_utilization: f32,
    pub host_avail_bytes: u64,
    pub host_kv_cache_bytes: i64,
    pub max_seq_len: i32,
    pub max_batch_size: i32,
    pub enable_mtp: bool,
    pub enable_vision: bool,
    pub enable_prefix_cache: bool,
    pub use_cuda_graph: bool,
    pub model_options: HashMap<String, String>,
    pub parallel_plan: Option<Value>,
    pub parallel_overrides: Vec<String>,
}

/// Static model codec plugin descriptor (usable without loading tokenizer/weights).
pub trait ModelCodecPlugin: Send + Sync {
    fn model_type(&self) -> &'static str;

    /// Attach model-specific CLI options under the given `help_heading`.
    fn register_cli_args(&self, cmd: Command, _help_heading: String) -> Command {
        cmd
    }

    /// Extract C++ `ServingEngineConfig.model_options` from parsed CLI matches.
    fn extract_model_options(&self, _matches: &ArgMatches) -> Result<HashMap<String, String>> {
        Ok(HashMap::new())
    }

    /// Resolve any model-specific path/HF repo options (e.g. draft model repos)
    /// according to the active `HfResolveMode` (`ConfigOnly` for `inspect`,
    /// `FullWeights` for `serve`).
    fn resolve_model_options(
        &self,
        _model_options: &mut HashMap<String, String>,
        _mode: HfResolveMode,
        _hf_opts: &HfResolveOptions,
    ) -> Result<()> {
        Ok(())
    }

    /// Return model-preferred default speculative horizon `K`.
    fn default_mtp_k(&self, _model_options: &HashMap<String, String>) -> i32 {
        3
    }

    /// Analytical GPU/Host KV Pool estimator for `edgeng inspect`.
    fn estimate_memory_plan(&self, _req: &MemoryPlanRequest) -> Option<Value> {
        None
    }

    /// Instantiate the runtime `ModelCodec` (loads tokenizer / preprocessor configs).
    fn load_codec(&self, model_dir: &Path) -> Result<Arc<dyn ModelCodec>>;
}

fn registry() -> &'static RwLock<HashMap<String, Arc<dyn ModelCodecPlugin>>> {
    static REG: OnceLock<RwLock<HashMap<String, Arc<dyn ModelCodecPlugin>>>> = OnceLock::new();
    REG.get_or_init(|| RwLock::new(HashMap::new()))
}

pub fn register_codec_plugin(plugin: Arc<dyn ModelCodecPlugin>) {
    let key = plugin.model_type().to_string();
    let mut guard = registry().write().expect("codec registry poisoned");
    guard.insert(key, plugin);
}

pub fn get_codec_plugin(model_type: &str) -> Option<Arc<dyn ModelCodecPlugin>> {
    let guard = registry().read().expect("codec registry poisoned");
    guard.get(model_type).cloned()
}

pub fn list_codec_plugins() -> Vec<String> {
    let guard = registry().read().expect("codec registry poisoned");
    let mut keys: Vec<String> = guard.keys().cloned().collect();
    keys.sort();
    keys
}

/// Infer EdgeNG `model_type` from a model directory's `config.json`.
pub fn detect_model_type(model_dir: &Path) -> Result<String> {
    let cfg_path = model_dir.join("config.json");
    if !cfg_path.is_file() {
        bail!("config.json not found in {}", model_dir.display());
    }
    let text = std::fs::read_to_string(&cfg_path)
        .with_context(|| format!("Failed to read {}", cfg_path.display()))?;
    let data: Value = serde_json::from_str(&text)
        .with_context(|| format!("Invalid JSON in {}", cfg_path.display()))?;

    if let Some(raw) = data.get("model_type").and_then(Value::as_str) {
        let lower = raw.trim().to_lowercase();
        if !lower.is_empty() {
            return Ok(lower);
        }
    }
    if let Some(arch) = data
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(Value::as_str)
    {
        let lower = arch.trim().to_lowercase();
        if !lower.is_empty() {
            return Ok(lower);
        }
    }
    bail!("Cannot infer model_type from {}", cfg_path.display());
}

/// Load and initialize the codec plugin registered for `model_type`.
pub fn load_codec(model_type: &str, model_dir: &Path) -> Result<Arc<dyn ModelCodec>> {
    let plugin = get_codec_plugin(model_type).with_context(|| {
        format!(
            "No EdgeNG model codec registered for model_type={model_type:?}. Available: {:?}",
            list_codec_plugins()
        )
    })?;
    plugin.load_codec(model_dir)
}
