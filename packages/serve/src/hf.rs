//! Hugging Face Hub model reference parser and snapshot downloader.
//!
//! Resolves a user-supplied model string as either:
//!   - A local filesystem path (returned directly without network access), or
//!   - A Hugging Face Hub repository ID (`org/repo`, `org/repo@rev`, or
//!     `hf://org/repo[@rev]`), reusing or populating the standard Hugging Face
//!     Hub cache layout (`models--<org>--<repo>/{blobs,refs,snapshots}`).

use std::collections::HashSet;
use std::env;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use futures_util::StreamExt;
use reqwest::header::{AUTHORIZATION, ETAG, RANGE};
use serde::Deserialize;
use tokio::io::AsyncWriteExt;
use tokio::sync::Semaphore;

const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";
const MAX_CONCURRENT_DOWNLOADS: usize = 4;

const CONFIG_ONLY_FILES: &[&str] = &[
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfModelSpec {
    pub repo_id: String,
    pub revision: Option<String>,
}

impl HfModelSpec {
    pub fn effective_revision<'a>(&'a self, override_rev: Option<&'a str>) -> &'a str {
        override_rev
            .filter(|s| !s.trim().is_empty())
            .or(self.revision.as_deref())
            .unwrap_or("main")
    }

    pub fn repo_basename(&self) -> &str {
        self.repo_id
            .rsplit('/')
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.repo_id)
    }

    pub fn cache_folder_name(&self) -> String {
        format!("models--{}", self.repo_id.replace('/', "--"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelSource {
    Local(PathBuf),
    HuggingFace(HfModelSpec),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HfResolveMode {
    /// Only check existing local path or local HF cache (zero network I/O).
    CacheOnly,
    /// Download only small JSON config files if not already cached (for `edgeng inspect`).
    ConfigOnly,
    /// Ensure all model weights, tokenizer, and config files are downloaded (for `edgeng serve`).
    FullWeights,
}

#[derive(Debug, Clone, Default)]
pub struct HfResolveOptions {
    pub revision: Option<String>,
    pub token: Option<String>,
    pub endpoint: Option<String>,
    pub cache_dir: Option<PathBuf>,
}

fn expand_tilde(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/") {
        if let Ok(home) = env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    } else if raw == "~" {
        if let Ok(home) = env::var("HOME") {
            return PathBuf::from(home);
        }
    }
    PathBuf::from(raw)
}

fn is_valid_hf_segment(seg: &str) -> bool {
    !seg.is_empty()
        && seg != "."
        && seg != ".."
        && !seg.starts_with('.')
        && seg
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

fn parse_hf_repo_and_rev(raw: &str) -> Option<HfModelSpec> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (repo_part, rev_part) = match trimmed.split_once('@') {
        Some((r, rev)) => {
            let rev = rev.trim();
            if rev.is_empty() || rev.contains('/') || rev.contains("..") {
                return None;
            }
            (r.trim(), Some(rev.to_string()))
        }
        None => (trimmed, None),
    };

    let mut parts = repo_part.split('/');
    let org = parts.next()?;
    let name = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    if !is_valid_hf_segment(org) || !is_valid_hf_segment(name) {
        return None;
    }
    Some(HfModelSpec {
        repo_id: format!("{org}/{name}"),
        revision: rev_part,
    })
}

/// Parse a user-provided model input string into either a local path or a
/// Hugging Face Hub repository specification.
///
/// Resolution order:
/// 1. Explicit `hf://org/repo[@rev]` prefix -> `HuggingFace`
/// 2. Existing local filesystem path -> `Local`
/// 3. Explicit path syntax (`/`, `./`, `../`, `~`, trailing `/`) -> `Local`
/// 4. Valid `org/repo[@rev]` identifier -> `HuggingFace`
/// 5. Fallback -> `Local`
pub fn parse_model_source(raw: &str) -> ModelSource {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("hf://") {
        if let Some(spec) = parse_hf_repo_and_rev(rest) {
            return ModelSource::HuggingFace(spec);
        }
    }

    let expanded = expand_tilde(trimmed);
    if expanded.exists() {
        return ModelSource::Local(expanded);
    }

    let looks_like_explicit_path = trimmed.starts_with('/')
        || trimmed.starts_with("./")
        || trimmed.starts_with("../")
        || trimmed.starts_with('~')
        || trimmed.ends_with('/')
        || trimmed.contains('\\');
    if looks_like_explicit_path {
        return ModelSource::Local(expanded);
    }

    if let Some(spec) = parse_hf_repo_and_rev(trimmed) {
        return ModelSource::HuggingFace(spec);
    }

    ModelSource::Local(expanded)
}

/// Derive a clean default public model name from a raw `--model-dir` input.
pub fn default_model_name_from_input(raw_input: &str, resolved_dir: &Path) -> String {
    match parse_model_source(raw_input) {
        ModelSource::HuggingFace(spec) => spec.repo_basename().to_string(),
        ModelSource::Local(_) => resolved_dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "edgeng-model".to_string()),
    }
}

/// Resolve the Hugging Face Hub cache directory matching `huggingface_hub` conventions.
pub fn resolve_hf_hub_cache_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(dir) = explicit {
        return dir.to_path_buf();
    }
    if let Ok(v) = env::var("HF_HUB_CACHE") {
        if !v.trim().is_empty() {
            return expand_tilde(v.trim());
        }
    }
    if let Ok(v) = env::var("HUGGINGFACE_HUB_CACHE") {
        if !v.trim().is_empty() {
            return expand_tilde(v.trim());
        }
    }
    if let Ok(v) = env::var("HF_HOME") {
        if !v.trim().is_empty() {
            return expand_tilde(v.trim()).join("hub");
        }
    }
    if let Ok(v) = env::var("XDG_CACHE_HOME") {
        if !v.trim().is_empty() {
            return expand_tilde(v.trim()).join("huggingface/hub");
        }
    }
    if let Ok(home) = env::var("HOME") {
        return PathBuf::from(home).join(".cache/huggingface/hub");
    }
    PathBuf::from(".cache/huggingface/hub")
}

fn resolve_hf_endpoint(explicit: Option<&str>) -> String {
    if let Some(ep) = explicit.filter(|s| !s.trim().is_empty()) {
        return ep.trim().trim_end_matches('/').to_string();
    }
    if let Ok(ep) = env::var("HF_ENDPOINT") {
        if !ep.trim().is_empty() {
            return ep.trim().trim_end_matches('/').to_string();
        }
    }
    DEFAULT_HF_ENDPOINT.to_string()
}

fn resolve_hf_token(explicit: Option<&str>) -> Option<String> {
    if let Some(t) = explicit.filter(|s| !s.trim().is_empty()) {
        return Some(t.trim().to_string());
    }
    for var in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(t) = env::var(var) {
            let trimmed = t.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    let token_path = env::var("HF_HOME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|h| expand_tilde(h.trim()).join("token"))
        .or_else(|| {
            env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join(".cache/huggingface/token"))
        });
    if let Some(path) = token_path {
        if let Ok(content) = std::fs::read_to_string(path) {
            let t = content.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    None
}

fn is_offline_mode() -> bool {
    env::var("HF_HUB_OFFLINE")
        .map(|v| matches!(v.trim().to_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

fn is_commit_sha(rev: &str) -> bool {
    rev.len() == 40 && rev.chars().all(|c| c.is_ascii_hexdigit())
}

/// Check if a Hugging Face snapshot is already present in the local hub cache.
pub fn find_cached_snapshot(
    spec: &HfModelSpec,
    opts: &HfResolveOptions,
) -> Option<PathBuf> {
    let hub_cache = resolve_hf_hub_cache_dir(opts.cache_dir.as_deref());
    let repo_dir = hub_cache.join(spec.cache_folder_name());
    if !repo_dir.is_dir() {
        return None;
    }

    let rev = spec.effective_revision(opts.revision.as_deref());
    let snapshots_dir = repo_dir.join("snapshots");

    // 1. Direct commit SHA snapshot.
    if is_commit_sha(rev) {
        let cand = snapshots_dir.join(rev);
        if cand.join("config.json").is_file() {
            return Some(cand);
        }
    }

    // 2. Named ref under refs/<rev>.
    let ref_path = repo_dir.join("refs").join(rev);
    if let Ok(sha) = std::fs::read_to_string(&ref_path) {
        let sha = sha.trim();
        if !sha.is_empty() {
            let cand = snapshots_dir.join(sha);
            if cand.join("config.json").is_file() {
                return Some(cand);
            }
        }
    }

    // 3. Fallback when default revision "main" has a cached snapshot directory without refs/main.
    if rev == "main" && snapshots_dir.is_dir() {
        if let Ok(entries) = std::fs::read_dir(&snapshots_dir) {
            let mut dirs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_dir() && p.join("config.json").is_file())
                .collect();
            dirs.sort();
            if let Some(last) = dirs.pop() {
                return Some(last);
            }
        }
    }

    None
}

/// Verify whether a cached snapshot directory already contains complete model weights.
fn snapshot_has_complete_weights(snapshot_dir: &Path) -> bool {
    if !snapshot_dir.join("config.json").is_file() {
        return false;
    }
    let index_path = snapshot_dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        if let Ok(text) = std::fs::read_to_string(&index_path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) {
                if let Some(wmap) = val.get("weight_map").and_then(|v| v.as_object()) {
                    let shards: HashSet<&str> = wmap
                        .values()
                        .filter_map(|v| v.as_str())
                        .collect();
                    if !shards.is_empty() {
                        return shards.iter().all(|s| snapshot_dir.join(s).is_file());
                    }
                }
            }
        }
    }
    if snapshot_dir.join("model.safetensors").is_file() {
        return true;
    }
    // Check if any `.safetensors` file is present in the snapshot root.
    if let Ok(entries) = std::fs::read_dir(snapshot_dir) {
        for e in entries.flatten() {
            if let Some(ext) = e.path().extension().and_then(|s| s.to_str()) {
                if ext == "safetensors" && e.path().is_file() {
                    return true;
                }
            }
        }
    }
    false
}

/// Resolve a model string (`local path` or `org/repo[@rev]` / `hf://org/repo[@rev]`)
/// into a local directory path, downloading from Hugging Face Hub if required.
pub fn resolve_model_source(
    raw: &str,
    mode: HfResolveMode,
    opts: &HfResolveOptions,
) -> Result<PathBuf> {
    match parse_model_source(raw) {
        ModelSource::Local(path) => {
            if !path.is_dir() {
                bail!(
                    "Local model directory not found: {} (pass a valid local path or a Hugging Face repo ID like 'org/model-name')",
                    path.display()
                );
            }
            Ok(std::fs::canonicalize(&path).unwrap_or(path))
        }
        ModelSource::HuggingFace(spec) => resolve_hf_model(&spec, mode, opts),
    }
}

fn resolve_hf_model(
    spec: &HfModelSpec,
    mode: HfResolveMode,
    opts: &HfResolveOptions,
) -> Result<PathBuf> {
    if let Some(cached) = find_cached_snapshot(spec, opts) {
        match mode {
            HfResolveMode::CacheOnly | HfResolveMode::ConfigOnly => {
                return Ok(std::fs::canonicalize(&cached).unwrap_or(cached));
            }
            HfResolveMode::FullWeights => {
                if snapshot_has_complete_weights(&cached) || is_offline_mode() {
                    return Ok(std::fs::canonicalize(&cached).unwrap_or(cached));
                }
            }
        }
    }

    if mode == HfResolveMode::CacheOnly {
        bail!("Hugging Face model {} is not present in local cache", spec.repo_id);
    }
    if is_offline_mode() {
        bail!(
            "HF_HUB_OFFLINE is enabled and model {} is not cached in {}",
            spec.repo_id,
            resolve_hf_hub_cache_dir(opts.cache_dir.as_deref()).display()
        );
    }

    // Run async download in an isolated runtime (works cleanly whether called from
    // sync CLI startup or inside an existing Tokio runtime in tests).
    let spec_owned = spec.clone();
    let opts_owned = opts.clone();
    if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::spawn(move || run_download_sync(&spec_owned, mode, &opts_owned))
            .join()
            .map_err(|_| anyhow!("Hugging Face download thread panicked"))?
    } else {
        run_download_sync(&spec_owned, mode, &opts_owned)
    }
}

fn run_download_sync(
    spec: &HfModelSpec,
    mode: HfResolveMode,
    opts: &HfResolveOptions,
) -> Result<PathBuf> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .context("Failed to start Tokio runtime for Hugging Face download")?;
    rt.block_on(download_hf_snapshot(spec, mode, opts))
}

#[derive(Debug, Deserialize)]
struct HfRepoInfo {
    sha: Option<String>,
    #[serde(default)]
    siblings: Vec<HfSibling>,
}

#[derive(Debug, Deserialize)]
struct HfSibling {
    rfilename: String,
}

fn should_download_file(rfilename: &str, mode: HfResolveMode, has_safetensors: bool) -> bool {
    if rfilename.is_empty() || rfilename.starts_with('.') {
        return false;
    }
    // Reject path traversal segments defensively.
    for comp in Path::new(rfilename).components() {
        if !matches!(comp, Component::Normal(_)) {
            return false;
        }
    }
    if mode == HfResolveMode::ConfigOnly {
        return CONFIG_ONLY_FILES.contains(&rfilename);
    }

    let lower = rfilename.to_lowercase();
    if lower.ends_with(".gitattributes")
        || lower.ends_with(".gitignore")
        || lower.ends_with(".md")
        || lower.ends_with(".png")
        || lower.ends_with(".jpg")
        || lower.ends_with(".jpeg")
        || lower.ends_with(".webp")
        || lower.ends_with(".gif")
        || lower.ends_with(".svg")
        || lower.ends_with(".msgpack")
        || lower.ends_with(".h5")
        || lower.ends_with(".ot")
    {
        return false;
    }
    // Skip legacy PyTorch checkpoints when safetensors shards are present.
    if has_safetensors && (lower.ends_with(".bin") || lower.ends_with(".pt") || lower.ends_with(".pth"))
    {
        return false;
    }
    true
}

fn sanitize_etag(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .trim_start_matches("W/")
        .trim_matches('"');
    let cleaned: String = trimmed
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
        .collect();
    if cleaned.is_empty() {
        "blob".to_string()
    } else {
        cleaned
    }
}

fn create_relative_symlink(blob_path: &Path, snapshot_file: &Path, rfilename: &str) -> Result<()> {
    if let Some(parent) = snapshot_file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if snapshot_file.exists() || snapshot_file.symlink_metadata().is_ok() {
        let _ = std::fs::remove_file(snapshot_file);
    }

    let depth = Path::new(rfilename)
        .components()
        .filter(|c| matches!(c, Component::Normal(_)))
        .count();
    let mut rel = PathBuf::new();
    // From snapshots/<sha>/<sub...>/<file> up to models--org--repo/: (depth + 1) levels up.
    for _ in 0..=depth {
        rel.push("..");
    }
    rel.push("blobs");
    if let Some(fname) = blob_path.file_name() {
        rel.push(fname);
    }

    #[cfg(unix)]
    std::os::unix::fs::symlink(&rel, snapshot_file).with_context(|| {
        format!(
            "Failed to symlink {} -> {}",
            snapshot_file.display(),
            rel.display()
        )
    })?;

    #[cfg(not(unix))]
    std::fs::copy(blob_path, snapshot_file)?;

    Ok(())
}

async fn download_hf_snapshot(
    spec: &HfModelSpec,
    mode: HfResolveMode,
    opts: &HfResolveOptions,
) -> Result<PathBuf> {
    let endpoint = resolve_hf_endpoint(opts.endpoint.as_deref());
    let token = resolve_hf_token(opts.token.as_deref());
    let rev = spec.effective_revision(opts.revision.as_deref()).to_string();
    let hub_cache = resolve_hf_hub_cache_dir(opts.cache_dir.as_deref());

    let client = reqwest::Client::builder()
        .user_agent("edgeng/0.1.0")
        .connect_timeout(Duration::from_secs(30))
        .build()
        .context("Failed to create HTTP client for Hugging Face Hub")?;

    let api_url = format!("{endpoint}/api/models/{}/revision/{rev}", spec.repo_id);
    let mut req = client.get(&api_url);
    if let Some(tok) = &token {
        req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
    }

    eprintln!(
        "[EdgeNG HF] Resolving {} (rev={rev}) from {endpoint}...",
        spec.repo_id
    );
    let resp = req
        .send()
        .await
        .with_context(|| format!("Failed to query Hugging Face API {api_url}"))?;
    if !resp.status().is_success() {
        let st = resp.status();
        let body = resp.text().await.unwrap_or_default();
        bail!(
            "Hugging Face API request failed for {} (rev={rev}): HTTP {st} — {body}",
            spec.repo_id
        );
    }

    let info: HfRepoInfo = resp
        .json()
        .await
        .with_context(|| format!("Failed to parse Hugging Face API response for {}", spec.repo_id))?;

    let sha = info
        .sha
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| rev.clone());

    let repo_dir = hub_cache.join(spec.cache_folder_name());
    let blobs_dir = repo_dir.join("blobs");
    let refs_dir = repo_dir.join("refs");
    let snapshot_dir = repo_dir.join("snapshots").join(&sha);
    std::fs::create_dir_all(&blobs_dir)?;
    std::fs::create_dir_all(&refs_dir)?;
    std::fs::create_dir_all(&snapshot_dir)?;

    let has_safetensors = info
        .siblings
        .iter()
        .any(|s| s.rfilename.to_lowercase().ends_with(".safetensors"));

    let files: Vec<String> = info
        .siblings
        .into_iter()
        .map(|s| s.rfilename)
        .filter(|f| should_download_file(f, mode, has_safetensors))
        .collect();

    if files.is_empty() {
        bail!(
            "No downloadable files matched in Hugging Face repo {} (rev={rev})",
            spec.repo_id
        );
    }

    let sem = Arc::new(Semaphore::new(MAX_CONCURRENT_DOWNLOADS));
    let mut handles = Vec::with_capacity(files.len());

    for rfilename in files {
        let snapshot_file = snapshot_dir.join(&rfilename);
        if snapshot_file.is_file() {
            continue;
        }
        let sem_c = Arc::clone(&sem);
        let client_c = client.clone();
        let endpoint_c = endpoint.clone();
        let repo_id_c = spec.repo_id.clone();
        let sha_c = sha.clone();
        let token_c = token.clone();
        let blobs_c = blobs_dir.clone();
        let snap_c = snapshot_dir.clone();

        handles.push(tokio::spawn(async move {
            let _permit = sem_c.acquire_owned().await?;
            download_single_file(
                &client_c,
                &endpoint_c,
                &repo_id_c,
                &sha_c,
                &rfilename,
                token_c.as_deref(),
                &blobs_c,
                &snap_c,
            )
            .await
        }));
    }

    for h in handles {
        h.await.context("Download worker panicked")??;
    }

    if !is_commit_sha(&rev) {
        let ref_file = refs_dir.join(&rev);
        if let Some(parent) = ref_file.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&ref_file, &sha)?;
    }

    eprintln!(
        "[EdgeNG HF] Ready: {} -> {}",
        spec.repo_id,
        snapshot_dir.display()
    );
    Ok(std::fs::canonicalize(&snapshot_dir).unwrap_or(snapshot_dir))
}

#[allow(clippy::too_many_arguments)]
async fn download_single_file(
    client: &reqwest::Client,
    endpoint: &str,
    repo_id: &str,
    sha: &str,
    rfilename: &str,
    token: Option<&str>,
    blobs_dir: &Path,
    snapshot_dir: &Path,
) -> Result<()> {
    let url = format!("{endpoint}/{repo_id}/resolve/{sha}/{rfilename}");

    // Probe metadata via HEAD first to get ETag / x-linked-etag & total size
    // without re-downloading blobs already present in cache.
    let no_redirect_client = reqwest::Client::builder()
        .user_agent("edgeng/0.1.0")
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(30))
        .build()?;

    let mut head_req = no_redirect_client.head(&url);
    if let Some(tok) = token {
        head_req = head_req.header(AUTHORIZATION, format!("Bearer {tok}"));
    }

    let mut etag_opt: Option<String> = None;
    let mut expected_size: Option<u64> = None;
    if let Ok(head_resp) = head_req.send().await {
        if head_resp.status().is_success() || head_resp.status().is_redirection() {
            let hdrs = head_resp.headers();
            etag_opt = hdrs
                .get("x-linked-etag")
                .or_else(|| hdrs.get(ETAG))
                .and_then(|v| v.to_str().ok())
                .map(sanitize_etag);
            expected_size = hdrs
                .get("x-linked-size")
                .or_else(|| hdrs.get(reqwest::header::CONTENT_LENGTH))
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok());
        }
    }

    let snapshot_file = snapshot_dir.join(rfilename);
    if let Some(etag) = &etag_opt {
        let blob_path = blobs_dir.join(etag);
        if blob_path.is_file() {
            let size_ok = expected_size
                .and_then(|exp| std::fs::metadata(&blob_path).ok().map(|m| m.len() == exp))
                .unwrap_or(true);
            if size_ok {
                create_relative_symlink(&blob_path, &snapshot_file, rfilename)?;
                return Ok(());
            }
        }
    }

    let blob_name = etag_opt.unwrap_or_else(|| {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(format!("{repo_id}/{sha}/{rfilename}").as_bytes());
        let d = h.finalize();
        d.iter().map(|b| format!("{b:02x}")).collect::<String>()
    });
    let blob_path = blobs_dir.join(&blob_name);
    let incomplete_path = blobs_dir.join(format!("{blob_name}.incomplete"));

    let existing_len = std::fs::metadata(&incomplete_path)
        .map(|m| m.len())
        .unwrap_or(0);

    let mut get_req = client.get(&url);
    if let Some(tok) = token {
        get_req = get_req.header(AUTHORIZATION, format!("Bearer {tok}"));
    }
    if existing_len > 0 {
        get_req = get_req.header(RANGE, format!("bytes={existing_len}-"));
    }

    let resp = get_req
        .send()
        .await
        .with_context(|| format!("Failed to download {url}"))?;

    let (resumed, total_bytes) = if resp.status() == reqwest::StatusCode::PARTIAL_CONTENT {
        let rem = resp.content_length().unwrap_or(0);
        (true, expected_size.unwrap_or(existing_len + rem))
    } else if resp.status().is_success() {
        let len = resp.content_length().or(expected_size).unwrap_or(0);
        (false, len)
    } else if resp.status() == reqwest::StatusCode::RANGE_NOT_SATISFIABLE && existing_len > 0 {
        // Already downloaded completely in `.incomplete`.
        std::fs::rename(&incomplete_path, &blob_path)?;
        create_relative_symlink(&blob_path, &snapshot_file, rfilename)?;
        return Ok(());
    } else {
        let st = resp.status();
        bail!("Failed to download {rfilename} from {repo_id}: HTTP {st}");
    };

    let mut file = if resumed {
        tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&incomplete_path)
            .await?
    } else {
        tokio::fs::File::create(&incomplete_path).await?
    };

    let mut downloaded: u64 = if resumed { existing_len } else { 0 };
    let mut last_report_mb: u64 = downloaded / (64 * 1024 * 1024);
    let show_progress = total_bytes >= 16 * 1024 * 1024;
    if show_progress {
        eprintln!(
            "[EdgeNG HF] Downloading {rfilename} ({:.1} MiB)...",
            total_bytes as f64 / (1024.0 * 1024.0)
        );
    }

    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.with_context(|| format!("Stream error while downloading {rfilename}"))?;
        file.write_all(&chunk).await?;
        downloaded += chunk.len() as u64;
        if show_progress {
            let cur_bucket = downloaded / (64 * 1024 * 1024);
            if cur_bucket > last_report_mb {
                last_report_mb = cur_bucket;
                eprintln!(
                    "[EdgeNG HF]   {rfilename}: {:.1} / {:.1} MiB ({:.0}%)",
                    downloaded as f64 / (1024.0 * 1024.0),
                    total_bytes as f64 / (1024.0 * 1024.0),
                    if total_bytes > 0 {
                        100.0 * downloaded as f64 / total_bytes as f64
                    } else {
                        0.0
                    }
                );
            }
        }
    }
    file.flush().await?;
    drop(file);

    std::fs::rename(&incomplete_path, &blob_path)?;
    create_relative_symlink(&blob_path, &snapshot_file, rfilename)?;
    if show_progress {
        eprintln!(
            "[EdgeNG HF] Completed {rfilename} ({:.1} MiB)",
            downloaded as f64 / (1024.0 * 1024.0)
        );
    }
    Ok(())
}
