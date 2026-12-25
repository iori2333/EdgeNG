//! Tokio `AsyncFd(eventfd)` bridge wrapping `edgeng-core-ffi::CppEngine`.

use std::collections::HashMap;
use std::env;
use std::os::fd::{FromRawFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use anyhow::{anyhow, Result};
use edgeng_core_ffi::{
    CppEngine, FfiEngineConfig, FfiFinishReason, FfiImageInput, FfiKeyValue, FfiSamplingParams,
};
use futures_core::Stream;
use serde_json::{json, Value};
use tokio::io::unix::AsyncFd;
use tokio::io::Interest;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;

use crate::ir::EncodedPrompt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineFinishReason {
    None,
    Stop,
    Length,
    Aborted,
    Error,
}

impl From<FfiFinishReason> for EngineFinishReason {
    fn from(value: FfiFinishReason) -> Self {
        match value {
            FfiFinishReason::None => EngineFinishReason::None,
            FfiFinishReason::StopToken => EngineFinishReason::Stop,
            FfiFinishReason::Length => EngineFinishReason::Length,
            FfiFinishReason::Aborted => EngineFinishReason::Aborted,
            FfiFinishReason::Error => EngineFinishReason::Error,
            _ => EngineFinishReason::None,
        }
    }
}

/// Lightweight event yielded by `AsyncEngine` (C++ or test mock).
#[derive(Debug, Clone)]
pub struct EngineEvent {
    pub req_id: u64,
    pub token_ids: Vec<i32>,
    pub finish_reason: EngineFinishReason,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub error_message: String,
}

#[derive(Debug, Clone)]
pub struct EngineSamplingConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub max_tokens: i32,
    pub thinking_budget: i32,
    pub mtp_k: i32,
    pub seed: u64,
    pub stop_token_ids: Vec<i32>,
}

impl Default for EngineSamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 2048,
            thinking_budget: 0,
            mtp_k: -1,
            seed: 0,
            stop_token_ids: Vec::new(),
        }
    }
}

pub type EngineEventStream = Pin<Box<dyn Stream<Item = EngineEvent> + Send>>;

/// Trait implemented by both `NativeAsyncEngine` and deterministic test mocks.
pub trait AsyncEngine: Send + Sync {
    fn stream_generate(
        &self,
        encoded: EncodedPrompt,
        sampling: EngineSamplingConfig,
    ) -> EngineEventStream;

    fn get_metrics(&self) -> Value;

    fn is_ready(&self) -> bool;

    fn cancel_all(&self) {}

    fn stop(&self) {}
}

/// Locate `libedgeng_model_<model_type>.so` across env vars, build dir, and exe/cwd paths.
pub fn find_model_plugin_so(model_type: &str) -> String {
    if let Ok(so) = env::var("EDGENG_MODEL_PLUGIN_SO") {
        if Path::new(&so).is_file() {
            return so;
        }
    }
    let so_name = format!("libedgeng_model_{model_type}.so");
    let rel_from_packages = Path::new("models").join(model_type).join(&so_name);
    let rel_from_build = Path::new("packages").join(&rel_from_packages);

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = env::var("EDGENG_BUILD_DIR") {
        candidates.push(PathBuf::from(dir).join(&rel_from_build));
    }
    if let Ok(exe) = env::current_exe() {
        // Case 1: <build_dir>/packages/serve/edgeng
        if let Some(pkgs_dir) = exe.parent().and_then(Path::parent) {
            candidates.push(pkgs_dir.join(&rel_from_packages));
        }
        // Case 2: <repo>/target/{release,debug}/edgeng
        if let Some(repo) = exe.parent().and_then(Path::parent).and_then(Path::parent) {
            for rel in ["build/p0-sm86", "build/debug-sm86", "build"] {
                candidates.push(repo.join(rel).join(&rel_from_build));
            }
        }
    }
    if let Ok(cwd) = env::current_dir() {
        for rel in ["build/p0-sm86", "build/debug-sm86", "build"] {
            candidates.push(cwd.join(rel).join(&rel_from_build));
        }
    }

    for cand in candidates {
        if cand.is_file() {
            return cand.to_string_lossy().into_owned();
        }
    }
    String::new()
}

#[derive(Debug, Clone)]
pub struct NativeEngineConfig {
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
    pub model_options: HashMap<String, String>,
    pub plugin_so_path: String,
}

impl NativeEngineConfig {
    fn to_ffi(&self) -> FfiEngineConfig {
        let mut opts: Vec<FfiKeyValue> = self
            .model_options
            .iter()
            .map(|(k, v)| FfiKeyValue {
                key: k.clone(),
                value: v.clone(),
            })
            .collect();
        opts.sort_by(|a, b| a.key.cmp(&b.key));
        FfiEngineConfig {
            model_type: self.model_type.clone(),
            model_dir: self.model_dir.clone(),
            device_ids: self.device_ids.clone(),
            max_seq_len: self.max_seq_len,
            max_batch_size: self.max_batch_size,
            max_mtp_k: self.max_mtp_k,
            max_vram_bytes: self.max_vram_bytes,
            max_vram_bytes_per_gpu: self.max_vram_bytes_per_gpu.clone(),
            gpu_memory_utilization: self.gpu_memory_utilization,
            host_kv_cache_bytes: self.host_kv_cache_bytes,
            use_cuda_graph: self.use_cuda_graph,
            enable_mtp: self.enable_mtp,
            enable_vision: self.enable_vision,
            enable_prefix_cache: self.enable_prefix_cache,
            enable_warmup: self.enable_warmup,
            parallel_plan_json: self.parallel_plan_json.clone(),
            parallel_overrides: self.parallel_overrides.clone(),
            model_options: opts,
        }
    }
}

struct DispatcherState {
    shutdown_tx: watch::Sender<bool>,
    task: JoinHandle<()>,
}

/// Production Tokio bridge backed by `CppEngine` + Linux `eventfd`.
pub struct NativeAsyncEngine {
    engine: Arc<CppEngine>,
    senders: Arc<Mutex<HashMap<u64, mpsc::UnboundedSender<EngineEvent>>>>,
    started: AtomicBool,
    shutting_down: AtomicBool,
    dispatcher: Mutex<Option<DispatcherState>>,
}

impl NativeAsyncEngine {
    /// Start the C++ GPU engine synchronously (before binding the Tokio loop).
    pub fn start_sync(cfg: &NativeEngineConfig) -> Result<Self> {
        let ffi_cfg = cfg.to_ffi();
        // Prefer statically linked C++ backends already registered in
        // `ServingBackendRegistry` (single-binary deployment); fall back to
        // dynamic `.so` discovery only when `--plugin-so` is specified or the
        // backend is not statically linked into this binary.
        let mut registered = edgeng_core_ffi::list_backends();
        registered.sort();
        let plugin_so = if !cfg.plugin_so_path.is_empty() {
            cfg.plugin_so_path.clone()
        } else if registered.iter().any(|b| b == &cfg.model_type) {
            String::new()
        } else {
            let found = find_model_plugin_so(&cfg.model_type);
            if found.is_empty() {
                let archs = edgeng_core_ffi::compiled_cuda_archs()
                    .split(';')
                    .filter(|s| !s.is_empty())
                    .map(|s| format!("sm_{s}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                let avail = if registered.is_empty() {
                    "none".to_string()
                } else {
                    registered.join(", ")
                };
                return Err(anyhow!(
                    "Model backend '{}' is not compiled for this binary's target GPU architectures ({}) \
                     (compiled backends: [{}]). Rebuild for a supported SM feature or pass --plugin-so.",
                    cfg.model_type,
                    archs,
                    avail
                ));
            }
            found
        };

        let mut cpp = CppEngine::new();
        cpp.start(&ffi_cfg, &plugin_so)
            .map_err(|e| anyhow!("EdgeNG C++ engine start failed: {e}"))?;

        Ok(Self {
            engine: Arc::new(cpp),
            senders: Arc::new(Mutex::new(HashMap::new())),
            started: AtomicBool::new(true),
            shutting_down: AtomicBool::new(false),
            dispatcher: Mutex::new(None),
        })
    }

    /// Spawn the Tokio `AsyncFd(eventfd)` dispatcher task if not already running.
    pub fn ensure_dispatcher(&self) -> Result<()> {
        if !self.started.load(Ordering::Acquire) {
            return Err(anyhow!("Engine is not started"));
        }
        let mut guard = self.dispatcher.lock().expect("dispatcher mutex poisoned");
        if guard.is_some() {
            return Ok(());
        }

        let raw_fd = self.engine.event_fd();
        if raw_fd < 0 {
            return Err(anyhow!("Invalid C++ eventfd: {raw_fd}"));
        }
        // Duplicate the eventfd so Rust owns an independent descriptor while
        // sharing the underlying kernel eventfd counter with C++.
        let dup_fd = unsafe { libc::fcntl(raw_fd, libc::F_DUPFD_CLOEXEC, 0) };
        if dup_fd < 0 {
            return Err(anyhow!(
                "Failed to dup C++ eventfd: {}",
                std::io::Error::last_os_error()
            ));
        }
        let owned_fd = unsafe { OwnedFd::from_raw_fd(dup_fd) };
        // SAFETY: `owned_fd` is an exclusively owned dup of the C++ Linux eventfd
        // (`F_DUPFD_CLOEXEC`), valid for the entire lifetime of `AsyncFd`.
        let async_fd = unsafe { AsyncFd::register_with_interest(owned_fd, Interest::READABLE)? };

        let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
        let engine = Arc::clone(&self.engine);
        let senders = Arc::clone(&self.senders);

        let task = tokio::spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    readable = async_fd.readable() => {
                        match readable {
                            Ok(mut readiness) => {
                                // Clear EPOLLET readiness BEFORE draining so any C++
                                // write(event_fd, 1) racing after drain triggers a fresh edge.
                                readiness.clear_ready();
                                dispatch_drained_events(&engine, &senders);
                            }
                            Err(_) => break,
                        }
                    }
                }
            }
        });

        *guard = Some(DispatcherState { shutdown_tx, task });
        Ok(())
    }

    /// Abort all in-flight C++ GPU requests and immediately wake awaiting handlers.
    pub fn cancel_all_requests(&self) {
        self.shutting_down.store(true, Ordering::Release);
        if self.started.load(Ordering::Acquire) {
            self.engine.cancel_all();
        }
        let pending: Vec<(u64, mpsc::UnboundedSender<EngineEvent>)> = {
            let mut map = self.senders.lock().expect("senders mutex poisoned");
            map.drain().collect()
        };
        for (req_id, tx) in pending {
            let _ = tx.send(EngineEvent {
                req_id,
                token_ids: Vec::new(),
                finish_reason: EngineFinishReason::Aborted,
                prompt_tokens: 0,
                cached_tokens: 0,
                completion_tokens: 0,
                error_message: String::new(),
            });
        }
    }

    /// Stop the dispatcher task and shut down the C++ GPU worker thread cleanly.
    pub fn stop_engine(&self) {
        self.cancel_all_requests();
        if let Some(disp) = self.dispatcher.lock().expect("dispatcher mutex poisoned").take() {
            let _ = disp.shutdown_tx.send(true);
            disp.task.abort();
        }
        if self.started.swap(false, Ordering::AcqRel) {
            self.engine.stop();
        }
    }
}

impl Drop for NativeAsyncEngine {
    fn drop(&mut self) {
        self.stop_engine();
    }
}

fn dispatch_drained_events(
    engine: &CppEngine,
    senders: &Mutex<HashMap<u64, mpsc::UnboundedSender<EngineEvent>>>,
) {
    let raw_events = engine.drain_events();
    if raw_events.is_empty() {
        return;
    }
    let mut map = senders.lock().expect("senders mutex poisoned");
    for raw in raw_events {
        let fr = EngineFinishReason::from(raw.finish_reason);
        let ev = EngineEvent {
            req_id: raw.req_id,
            token_ids: raw.token_ids,
            finish_reason: fr,
            prompt_tokens: raw.prompt_tokens.max(0) as usize,
            cached_tokens: raw.cached_tokens.max(0) as usize,
            completion_tokens: raw.completion_tokens.max(0) as usize,
            error_message: raw.error_message,
        };
        if let Some(tx) = map.get(&ev.req_id) {
            let _ = tx.send(ev);
        }
        if fr != EngineFinishReason::None {
            map.remove(&raw.req_id);
        }
    }
}

struct NativeEventStream {
    engine: Arc<CppEngine>,
    senders: Arc<Mutex<HashMap<u64, mpsc::UnboundedSender<EngineEvent>>>>,
    req_id: u64,
    rx: mpsc::UnboundedReceiver<EngineEvent>,
    finished: bool,
}

impl Stream for NativeEventStream {
    type Item = EngineEvent;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.finished {
            return Poll::Ready(None);
        }
        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(ev)) => {
                if ev.finish_reason != EngineFinishReason::None {
                    self.finished = true;
                }
                Poll::Ready(Some(ev))
            }
            Poll::Ready(None) => {
                self.finished = true;
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for NativeEventStream {
    fn drop(&mut self) {
        if let Ok(mut map) = self.senders.lock() {
            map.remove(&self.req_id);
        }
        if !self.finished {
            self.engine.cancel(self.req_id);
        }
    }
}

impl AsyncEngine for NativeAsyncEngine {
    fn stream_generate(
        &self,
        encoded: EncodedPrompt,
        sampling: EngineSamplingConfig,
    ) -> EngineEventStream {
        if self.shutting_down.load(Ordering::Acquire) {
            let aborted = EngineEvent {
                req_id: 0,
                token_ids: Vec::new(),
                finish_reason: EngineFinishReason::Aborted,
                prompt_tokens: 0,
                cached_tokens: 0,
                completion_tokens: 0,
                error_message: String::new(),
            };
            return Box::pin(futures_util::stream::once(async move { aborted }));
        }

        if let Err(err) = self.ensure_dispatcher() {
            let err_ev = EngineEvent {
                req_id: 0,
                token_ids: Vec::new(),
                finish_reason: EngineFinishReason::Error,
                prompt_tokens: encoded.prompt_tokens(),
                cached_tokens: 0,
                completion_tokens: 0,
                error_message: err.to_string(),
            };
            return Box::pin(futures_util::stream::once(async move { err_ev }));
        }

        let mut stops = encoded.stop_token_ids;
        for sid in sampling.stop_token_ids {
            if !stops.contains(&sid) {
                stops.push(sid);
            }
        }
        let ffi_params = FfiSamplingParams {
            temperature: sampling.temperature,
            top_p: sampling.top_p,
            top_k: sampling.top_k,
            max_tokens: sampling.max_tokens,
            thinking_budget: sampling.thinking_budget,
            mtp_k: sampling.mtp_k,
            seed: sampling.seed,
            stop_token_ids: stops,
        };

        let ffi_images: Vec<FfiImageInput> = encoded
            .images
            .into_iter()
            .map(|img| FfiImageInput {
                image_hash: img.image_hash,
                grid_thw: img.grid_thw,
                token_offset: img.token_offset,
                num_tokens: img.num_tokens,
                pixels_bf16: img.pixels_bf16,
            })
            .collect();

        let (tx, rx) = mpsc::unbounded_channel();
        // Hold `senders` lock across submit + insert so no fast event can beat registration.
        let req_id = {
            let mut map = self.senders.lock().expect("senders mutex poisoned");
            let id = self.engine.submit(&encoded.token_ids, &ffi_images, &ffi_params);
            map.insert(id, tx);
            id
        };

        Box::pin(NativeEventStream {
            engine: Arc::clone(&self.engine),
            senders: Arc::clone(&self.senders),
            req_id,
            rx,
            finished: false,
        })
    }

    fn get_metrics(&self) -> Value {
        if !self.started.load(Ordering::Acquire) {
            return json!({ "ready": false });
        }
        let m = self.engine.metrics();
        let prop = m.total_draft_proposed;
        let acc = m.total_draft_accepted;
        let ptoks = m.total_prompt_tokens;
        let ctoks = m.total_cached_tokens;
        let cache_rate = if ptoks > 0 {
            ((ctoks as f64 / ptoks as f64) * 10_000.0).round() / 10_000.0
        } else {
            0.0
        };
        let mtp_rate = if prop > 0 {
            acc as f64 / prop as f64
        } else {
            0.0
        };
        let last_tps = (m.last_decode_tps * 100.0).round() / 100.0;
        let avg_tps = (m.avg_decode_tps * 100.0).round() / 100.0;

        json!({
            "ready": true,
            "requests_completed": m.requests_completed,
            "total_prompt_tokens": ptoks,
            "total_cached_tokens": ctoks,
            "prefix_cache_hits": m.prefix_cache_hits,
            "prefix_cache_token_rate": cache_rate,
            "total_generated_tokens": m.total_generated_tokens,
            "total_draft_proposed": prop,
            "total_draft_accepted": acc,
            "mtp_accept_rate": mtp_rate,
            "last_decode_tps": last_tps,
            "avg_decode_tps": avg_tps,
            "weight_bytes_gpu0": m.weight_bytes_gpu0,
            "weight_bytes_gpu1": m.weight_bytes_gpu1,
            "effective_max_seq_len": m.effective_max_seq_len,
            "max_batch_size": m.max_batch_size,
            "kv_pool_gpu_bytes": m.kv_pool_gpu_bytes,
            "kv_pool_gpu_pages": m.kv_pool_gpu_pages,
            "kv_pool_gpu_tokens": m.kv_pool_gpu_tokens,
            "kv_pool_host_bytes": m.kv_pool_host_bytes,
            "kv_pool_host_entries": m.kv_pool_host_entries,
            "kv_pool_host_pages": m.kv_pool_host_pages,
            "mtp_enabled": m.mtp_enabled,
            "vision_enabled": m.vision_enabled,
            "prefix_cache_enabled": m.prefix_cache_enabled,
            "parallel_plan_summary": m.parallel_plan_summary,
        })
    }

    fn is_ready(&self) -> bool {
        self.started.load(Ordering::Acquire)
    }

    fn cancel_all(&self) {
        self.cancel_all_requests();
    }

    fn stop(&self) {
        self.stop_engine();
    }
}
