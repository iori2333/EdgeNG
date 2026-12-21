//! `edgeng serve` argument parsing, server startup, and graceful signal handling.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::{Arg, ArgAction, ArgMatches, Command};

use crate::app::create_app;
use crate::cli::sizes::{
    fmt_commas, load_parallel_plan_inputs, parse_byte_size, parse_kv_options, parse_max_seq_len,
    parse_max_vram,
};
use crate::codec::{detect_model_type, get_codec_plugin, load_codec, ModelCodecPlugin};
use crate::engine::{AsyncEngine, NativeAsyncEngine, NativeEngineConfig};
use crate::hf::{
    default_model_name_from_input, resolve_model_source, HfResolveMode, HfResolveOptions,
};

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Pre-scan `argv` for `--model-dir` / `--model` / `--model-type` so plugin flags appear even in `--help`.
pub fn resolve_model_plugin_hint(
    argv: &[String],
) -> (Option<String>, Option<Arc<dyn ModelCodecPlugin>>) {
    let mut model_dir = String::new();
    let mut model_type = String::new();
    let mut hf_revision = String::new();
    let mut hf_token = String::new();

    let mut i = 0;
    while i < argv.len() {
        let a = &argv[i];
        if a == "--model-dir" || a == "--model" {
            if let Some(v) = argv.get(i + 1) {
                model_dir = v.clone();
                i += 2;
                continue;
            }
        } else if let Some(v) = a
            .strip_prefix("--model-dir=")
            .or_else(|| a.strip_prefix("--model="))
        {
            model_dir = v.to_string();
        } else if a == "--model-type" {
            if let Some(v) = argv.get(i + 1) {
                model_type = v.clone();
                i += 2;
                continue;
            }
        } else if let Some(v) = a.strip_prefix("--model-type=") {
            model_type = v.to_string();
        } else if a == "--hf-revision" {
            if let Some(v) = argv.get(i + 1) {
                hf_revision = v.clone();
                i += 2;
                continue;
            }
        } else if let Some(v) = a.strip_prefix("--hf-revision=") {
            hf_revision = v.to_string();
        } else if a == "--hf-token" {
            if let Some(v) = argv.get(i + 1) {
                hf_token = v.clone();
                i += 2;
                continue;
            }
        } else if let Some(v) = a.strip_prefix("--hf-token=") {
            hf_token = v.to_string();
        }
        i += 1;
    }

    let mut mt = model_type.trim().to_string();
    if mt.is_empty() && !model_dir.is_empty() {
        let hf_opts = HfResolveOptions {
            revision: (!hf_revision.trim().is_empty()).then_some(hf_revision),
            token: (!hf_token.trim().is_empty()).then_some(hf_token),
            ..Default::default()
        };
        if let Ok(resolved) = resolve_model_source(&model_dir, HfResolveMode::ConfigOnly, &hf_opts) {
            if let Ok(detected) = detect_model_type(&resolved) {
                mt = detected;
            }
        }
    }
    if mt.is_empty() {
        return (None, None);
    }
    let plugin = get_codec_plugin(&mt);
    (Some(mt), plugin)
}

pub(crate) fn add_shared_engine_groups(
    mut cmd: Command,
    include_server_group: bool,
    model_type_hint: Option<&str>,
    plugin: Option<&Arc<dyn ModelCodecPlugin>>,
) -> Command {
    cmd = cmd.arg(
        Arg::new("model_dir")
            .long("model-dir")
            .visible_alias("model")
            .required(true)
            .value_name("PATH_OR_HF_REPO")
            .help_heading("Model & Plugin")
            .help(
                "Local checkpoint directory or Hugging Face repo ID \
                 (e.g. '/path/to/model', 'org/model-name', or 'org/model-name@rev')",
            ),
    );
    if include_server_group {
        cmd = cmd.arg(
            Arg::new("model_name")
                .long("model-name")
                .default_value("")
                .value_name("NAME")
                .help_heading("Model & Plugin")
                .help("Public model ID served on /v1/models (defaults to directory or repo name)"),
        );
    }
    cmd = cmd
        .arg(
            Arg::new("model_type")
                .long("model-type")
                .default_value("")
                .value_name("TYPE")
                .help_heading("Model & Plugin")
                .help("Override model plugin name (default: auto-detected from config.json)"),
        )
        .arg(
            Arg::new("hf_revision")
                .long("hf-revision")
                .default_value("")
                .value_name("REV")
                .help_heading("Model & Plugin")
                .help("Hugging Face Hub revision (branch, tag, or commit SHA; default: main)"),
        )
        .arg(
            Arg::new("hf_token")
                .long("hf-token")
                .default_value("")
                .value_name("TOKEN")
                .help_heading("Model & Plugin")
                .help("Optional Hugging Face auth token (defaults to HF_TOKEN or cached token)"),
        );
    if include_server_group {
        cmd = cmd.arg(
            Arg::new("plugin_so")
                .long("plugin-so")
                .default_value("")
                .value_name("PATH")
                .help_heading("Model & Plugin")
                .help("Optional explicit path to libedgeng_model_<type>.so"),
        );
    }
    cmd = cmd.arg(
        Arg::new("model_opt")
            .long("model-opt")
            .action(ArgAction::Append)
            .value_name("KEY=VAL")
            .help_heading("Model & Plugin")
            .help("Generic model-specific option override (repeatable, e.g. --model-opt key=value)"),
    );

    if include_server_group {
        cmd = cmd
            .arg(
                Arg::new("host")
                    .long("host")
                    .default_value("127.0.0.1")
                    .help_heading("Server")
                    .help("HTTP bind address (default: 127.0.0.1)"),
            )
            .arg(
                Arg::new("port")
                    .long("port")
                    .default_value("8000")
                    .value_parser(clap::value_parser!(u16))
                    .help_heading("Server")
                    .help("HTTP listen port (default: 8000)"),
            );
    }

    cmd = cmd
        .arg(
            Arg::new("devices")
                .long("devices")
                .default_value("")
                .help_heading("Device & Memory Budget")
                .help("Comma-separated CUDA device IDs (defaults to plan.json devices or '0,1')"),
        )
        .arg(
            Arg::new("parallel_plan")
                .long("parallel-plan")
                .default_value("")
                .value_name("PATH.json")
                .help_heading("Device & Memory Budget")
                .help("Optional declarative component-level ParallelPlan JSON file"),
        )
        .arg(
            Arg::new("parallel")
                .long("parallel")
                .action(ArgAction::Append)
                .value_name("COMP=SPEC")
                .help_heading("Device & Memory Budget")
                .help(
                    "Override one component parallel spec (repeatable, e.g. \
                     --parallel vision=single:0 --parallel moe_routed=ep:152,104)",
                ),
        )
        .arg(
            Arg::new("max_vram")
                .long("max-vram")
                .default_value("")
                .value_name("SIZE[,SIZE...]")
                .help_heading("Device & Memory Budget")
                .help(
                    "Explicit max GPU VRAM budget per GPU to pre-allocate KV Cache Pool \
                     (e.g. '18G', '17.5GiB', or per-GPU '18G,18G'). Overrides --gpu-memory-utilization.",
                ),
        )
        .arg(
            Arg::new("gpu_memory_utilization")
                .long("gpu-memory-utilization")
                .default_value("0.90")
                .value_parser(clap::value_parser!(f32))
                .help_heading("Device & Memory Budget")
                .help("Fraction of GPU VRAM targeted when --max-vram is unset (0.10-0.98, default: 0.90)"),
        )
        .arg(
            Arg::new("host_kv_cache_size")
                .long("host-kv-cache-size")
                .default_value("auto")
                .value_name("SIZE|auto|0")
                .help_heading("Device & Memory Budget")
                .help(
                    "Pinned Host RAM Tier-2 KV Cache Pool budget (e.g. '8G', '16GiB', '0' to disable, \
                     or 'auto' to size safely from MemAvailable; default: auto)",
                ),
        )
        .arg(
            Arg::new("max_seq_len")
                .long("max-seq-len")
                .default_value("auto")
                .value_name("TOKENS|auto")
                .help_heading("Device & Memory Budget")
                .help(
                    "Maximum sequence length per slot ('auto' derives the max context that fits the \
                     GPU KV Pool budget; or explicit count e.g. '65536', '128k'; default: auto)",
                ),
        );

    cmd = cmd
        .arg(
            Arg::new("max_batch_size")
                .long("max-batch-size")
                .default_value("4")
                .value_parser(clap::value_parser!(i32))
                .help_heading("Runtime & Scheduling")
                .help("Maximum concurrent continuous-batching slots (default: 4)"),
        )
        .arg(
            Arg::new("mtp_k")
                .long("mtp-k")
                .value_parser(clap::value_parser!(i32))
                .help_heading("Runtime & Scheduling")
                .help("Default speculative draft horizon K (default: model plugin preference)"),
        )
        .arg(
            Arg::new("no_mtp")
                .long("no-mtp")
                .action(ArgAction::SetTrue)
                .help_heading("Runtime & Scheduling")
                .help("Disable speculative MTP decoding"),
        )
        .arg(
            Arg::new("no_vision")
                .long("no-vision")
                .action(ArgAction::SetTrue)
                .help_heading("Runtime & Scheduling")
                .help("Disable multimodal vision encoder"),
        )
        .arg(
            Arg::new("no_prefix_cache")
                .long("no-prefix-cache")
                .action(ArgAction::SetTrue)
                .help_heading("Runtime & Scheduling")
                .help("Disable two-tier GPU + Host prefix cache"),
        )
        .arg(
            Arg::new("no_cuda_graph")
                .long("no-cuda-graph")
                .action(ArgAction::SetTrue)
                .help_heading("Runtime & Scheduling")
                .help("Disable whole-step CUDA Graph capture"),
        );

    if include_server_group {
        cmd = cmd.arg(
            Arg::new("no_warmup")
                .long("no-warmup")
                .action(ArgAction::SetTrue)
                .help_heading("Runtime & Scheduling")
                .help("Skip startup prefill, CUDA Graph, and vision warmup"),
        );
    }

    if let (Some(mt), Some(plug)) = (model_type_hint, plugin) {
        let heading = format!("Model Options ({mt})");
        cmd = plug.register_cli_args(cmd, heading);
    }

    cmd
}

pub fn build_serve_command(
    model_type_hint: Option<&str>,
    plugin: Option<&Arc<dyn ModelCodecPlugin>>,
) -> Command {
    let mut cmd = Command::new("edgeng serve")
        .about("Launch the EdgeNG OpenAI/Anthropic-compatible inference server.")
        .disable_version_flag(true);
    if plugin.is_none() {
        cmd = cmd.after_help(
            "Tip: pass --model-dir <PATH> --help or --model-type <TYPE> --help to \
             display model-specific plugin options.",
        );
    }
    add_shared_engine_groups(cmd, true, model_type_hint, plugin)
}

pub(crate) fn collect_model_options(
    matches: &ArgMatches,
    plugin: Option<&Arc<dyn ModelCodecPlugin>>,
) -> Result<HashMap<String, String>> {
    let mut opts = HashMap::new();
    if let Some(p) = plugin {
        opts.extend(p.extract_model_options(matches)?);
    }
    let raw_opts: Vec<String> = matches
        .get_many::<String>("model_opt")
        .map(|vals| vals.cloned().collect())
        .unwrap_or_default();
    opts.extend(parse_kv_options(&raw_opts)?);
    Ok(opts)
}

#[derive(Debug, Clone)]
pub struct ParsedServeArgs {
    pub model_dir: PathBuf,
    pub model_name: String,
    pub model_type: String,
    pub plugin_so: String,
    pub host: String,
    pub port: u16,
    pub devices: String,
    pub parallel_plan: String,
    pub parallel: Vec<String>,
    pub max_vram: String,
    pub gpu_memory_utilization: f32,
    pub host_kv_cache_size: String,
    pub max_seq_len: String,
    pub max_batch_size: i32,
    pub mtp_k: i32,
    pub no_mtp: bool,
    pub no_vision: bool,
    pub no_prefix_cache: bool,
    pub no_cuda_graph: bool,
    pub no_warmup: bool,
    pub model_options: HashMap<String, String>,
}

pub(crate) fn extract_hf_options(matches: &ArgMatches) -> HfResolveOptions {
    let revision = matches
        .get_one::<String>("hf_revision")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let token = matches
        .get_one::<String>("hf_token")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    HfResolveOptions {
        revision,
        token,
        ..Default::default()
    }
}

/// Parse `edgeng serve` arguments with two-phase dynamic model plugin discovery.
/// Uses `HfResolveMode::ConfigOnly` so argument parsing does not trigger multi-GB downloads.
pub fn parse_serve_args(argv: &[String]) -> Result<ParsedServeArgs> {
    parse_serve_args_with_mode(argv, HfResolveMode::ConfigOnly)
}

/// Parse `edgeng serve` arguments and resolve local or Hugging Face model inputs
/// using the specified `HfResolveMode`.
pub fn parse_serve_args_with_mode(argv: &[String], mode: HfResolveMode) -> Result<ParsedServeArgs> {
    let (mt_hint, mut plugin) = resolve_model_plugin_hint(argv);
    let cmd = build_serve_command(mt_hint.as_deref(), plugin.as_ref());
    let mut full_argv = Vec::with_capacity(argv.len() + 1);
    full_argv.push("edgeng serve".to_string());
    full_argv.extend_from_slice(argv);

    let matches = cmd.try_get_matches_from(&full_argv)?;
    let hf_opts = extract_hf_options(&matches);

    let raw_dir = matches
        .get_one::<String>("model_dir")
        .expect("required")
        .clone();
    let model_dir = resolve_model_source(&raw_dir, mode, &hf_opts)?;
    let explicit_mt = matches
        .get_one::<String>("model_type")
        .map(String::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let model_type = if !explicit_mt.is_empty() {
        explicit_mt
    } else {
        detect_model_type(&model_dir)?
    };
    if plugin.is_none() {
        plugin = get_codec_plugin(&model_type);
    }

    let mut model_options = collect_model_options(&matches, plugin.as_ref())?;
    if let Some(p) = plugin.as_ref() {
        p.resolve_model_options(&mut model_options, mode, &hf_opts)?;
    }
    let mtp_k = match matches.get_one::<i32>("mtp_k").copied() {
        Some(k) => k,
        None => plugin
            .as_ref()
            .map(|p| p.default_mtp_k(&model_options))
            .unwrap_or(3),
    };

    let raw_name = matches
        .get_one::<String>("model_name")
        .map(String::as_str)
        .unwrap_or("")
        .trim();
    let model_name = if !raw_name.is_empty() {
        raw_name.to_string()
    } else {
        default_model_name_from_input(&raw_dir, &model_dir)
    };

    let parallel: Vec<String> = matches
        .get_many::<String>("parallel")
        .map(|vals| vals.cloned().collect())
        .unwrap_or_default();

    Ok(ParsedServeArgs {
        model_dir,
        model_name,
        model_type,
        plugin_so: matches
            .get_one::<String>("plugin_so")
            .cloned()
            .unwrap_or_default(),
        host: matches
            .get_one::<String>("host")
            .cloned()
            .unwrap_or_else(|| "127.0.0.1".to_string()),
        port: *matches.get_one::<u16>("port").unwrap_or(&8000),
        devices: matches
            .get_one::<String>("devices")
            .cloned()
            .unwrap_or_default(),
        parallel_plan: matches
            .get_one::<String>("parallel_plan")
            .cloned()
            .unwrap_or_default(),
        parallel,
        max_vram: matches
            .get_one::<String>("max_vram")
            .cloned()
            .unwrap_or_default(),
        gpu_memory_utilization: *matches
            .get_one::<f32>("gpu_memory_utilization")
            .unwrap_or(&0.90),
        host_kv_cache_size: matches
            .get_one::<String>("host_kv_cache_size")
            .cloned()
            .unwrap_or_else(|| "auto".to_string()),
        max_seq_len: matches
            .get_one::<String>("max_seq_len")
            .cloned()
            .unwrap_or_else(|| "auto".to_string()),
        max_batch_size: *matches.get_one::<i32>("max_batch_size").unwrap_or(&4),
        mtp_k,
        no_mtp: matches.get_flag("no_mtp"),
        no_vision: matches.get_flag("no_vision"),
        no_prefix_cache: matches.get_flag("no_prefix_cache"),
        no_cuda_graph: matches.get_flag("no_cuda_graph"),
        no_warmup: matches.get_flag("no_warmup"),
        model_options,
    })
}

pub fn run_serve(argv: &[String]) -> i32 {
    let args = match parse_serve_args_with_mode(argv, HfResolveMode::FullWeights) {
        Ok(a) => a,
        Err(err) => {
            if let Some(clap_err) = err.downcast_ref::<clap::Error>() {
                let _ = clap_err.print();
                return clap_err.exit_code();
            }
            eprintln!("error: {err}");
            return 2;
        }
    };

    match run_serve_inner(args) {
        Ok(()) => 0,
        Err(err) => {
            eprintln!("error: {err:#}");
            1
        }
    }
}

fn run_serve_inner(args: ParsedServeArgs) -> Result<()> {
    let (parallel_json, _, device_ids) =
        load_parallel_plan_inputs(&args.parallel_plan, &args.devices)?;
    let (max_vram_bytes, max_vram_per_gpu) = parse_max_vram(&args.max_vram)?;
    let host_kv_cache_bytes = parse_byte_size(&args.host_kv_cache_size, true)?;
    let max_seq_len = parse_max_seq_len(&args.max_seq_len)?;

    if !max_vram_per_gpu.is_empty() && max_vram_per_gpu.len() != device_ids.len() {
        bail!(
            "--max-vram provided {} values for {} devices ({:?})",
            max_vram_per_gpu.len(),
            device_ids.len(),
            device_ids
        );
    }

    println!(
        "[EdgeNG] Loading codec plugin for model_type={:?}...",
        args.model_type
    );
    let codec = load_codec(&args.model_type, Path::new(&args.model_dir))?;

    let seq_disp = if max_seq_len == 0 {
        "auto".to_string()
    } else {
        max_seq_len.to_string()
    };
    println!(
        "[EdgeNG] Starting C++ GPU engine on devices={:?} (max_seq_len={}, batch={}, mtp_k={}, vision={})...",
        device_ids,
        seq_disp,
        args.max_batch_size,
        if args.no_mtp { 0 } else { args.mtp_k },
        !args.no_vision
    );

    let cfg = NativeEngineConfig {
        model_type: args.model_type.clone(),
        model_dir: args.model_dir.to_string_lossy().into_owned(),
        device_ids,
        max_seq_len,
        max_batch_size: args.max_batch_size,
        max_mtp_k: args.mtp_k,
        max_vram_bytes: max_vram_bytes as usize,
        max_vram_bytes_per_gpu: max_vram_per_gpu.into_iter().map(|v| v as usize).collect(),
        gpu_memory_utilization: args.gpu_memory_utilization,
        host_kv_cache_bytes,
        use_cuda_graph: !args.no_cuda_graph,
        enable_mtp: !args.no_mtp,
        enable_vision: !args.no_vision,
        enable_prefix_cache: !args.no_prefix_cache,
        enable_warmup: !args.no_warmup,
        parallel_plan_json: parallel_json,
        parallel_overrides: args.parallel.clone(),
        model_options: args.model_options.clone(),
        plugin_so_path: args.plugin_so.clone(),
    };

    let engine = Arc::new(NativeAsyncEngine::start_sync(&cfg)?);
    let m = engine.get_metrics();
    let gpu0_gib = m["weight_bytes_gpu0"].as_u64().unwrap_or(0) as f64 / GIB;
    let gpu1_gib = m["weight_bytes_gpu1"].as_u64().unwrap_or(0) as f64 / GIB;
    let eff_seq = m["effective_max_seq_len"].as_i64().unwrap_or(0);
    let batch = m["max_batch_size"].as_i64().unwrap_or(1);
    let gpu_kv_gib = m["kv_pool_gpu_bytes"].as_u64().unwrap_or(0) as f64 / GIB;
    let gpu_pages = m["kv_pool_gpu_pages"].as_u64().unwrap_or(0);
    let gpu_toks = m["kv_pool_gpu_tokens"].as_u64().unwrap_or(0);
    let host_kv_gib = m["kv_pool_host_bytes"].as_u64().unwrap_or(0) as f64 / GIB;
    let host_snaps = m["kv_pool_host_entries"].as_u64().unwrap_or(0);
    let host_pages = m["kv_pool_host_pages"].as_u64().unwrap_or(0);
    let mtp_on = m["mtp_enabled"].as_bool().unwrap_or(false);
    let vis_on = m["vision_enabled"].as_bool().unwrap_or(false);
    let pp_summary = m["parallel_plan_summary"].as_str().unwrap_or("");

    let pp_suffix = if pp_summary.is_empty() {
        String::new()
    } else {
        format!(" | Plan: {pp_summary}")
    };
    println!(
        "[EdgeNG] Engine ready! GPU0={gpu0_gib:.2} GiB GPU1={gpu1_gib:.2} GiB | \
         effective_max_seq_len={eff_seq} | batch={batch} | \
         Unified_GPU_KV={gpu_kv_gib:.2} GiB/GPU ({} shared pages / {} tok) | \
         Host_KV={host_kv_gib:.2} GiB ({host_snaps} snaps, {host_pages} pages) | \
         MTP={mtp_on} Vision={vis_on}{pp_suffix}",
        fmt_commas(gpu_pages),
        fmt_commas(gpu_toks),
    );

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("Failed to initialize Tokio runtime")?;

    let serve_result = rt.block_on(async {
        engine.ensure_dispatcher()?;
        let addr: SocketAddr = format!("{}:{}", args.host, args.port)
            .parse()
            .with_context(|| format!("Invalid bind address {}:{}", args.host, args.port))?;
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .with_context(|| format!("Failed to bind {addr}"))?;
        println!("[EdgeNG] Serving HTTP/SSE on http://{addr}");

        let app = create_app(
            Arc::clone(&engine) as Arc<dyn AsyncEngine>,
            codec,
            args.model_name.clone(),
        );

        let engine_for_sig = Arc::clone(&engine);
        let (graceful_tx, graceful_rx) = tokio::sync::oneshot::channel::<()>();
        let (timeout_tx, timeout_rx) = tokio::sync::oneshot::channel::<()>();

        let sig_task = tokio::spawn(async move {
            wait_for_shutdown_signal().await;
            println!("[EdgeNG] Shutdown signal received; aborting in-flight requests...");
            engine_for_sig.cancel_all_requests();
            let _ = graceful_tx.send(());
            let _ = timeout_tx.send(());
        });

        let server_fut = axum::serve(listener, app).with_graceful_shutdown(async move {
            let _ = graceful_rx.await;
        });

        // Drive server; if graceful shutdown hangs past 3s after signal, exit cleanly.
        tokio::select! {
            res = server_fut => {
                sig_task.abort();
                res.context("Axum server exited with error")?;
            }
            _ = async {
                let _ = timeout_rx.await;
                tokio::time::sleep(Duration::from_secs(3)).await;
            } => {
                eprintln!("[EdgeNG] Graceful shutdown timeout (3s) reached; forcing stop.");
            }
        }
        sig_task.abort();
        Ok::<(), anyhow::Error>(())
    });

    engine.stop_engine();
    serve_result
}

async fn wait_for_shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}
