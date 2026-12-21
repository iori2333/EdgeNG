//! `edgeng inspect` dry-run GPU/Host KV Pool and auto `max_seq_len` estimator.

use std::io::Write;
use std::sync::Arc;

use anyhow::{bail, Result};
use clap::{Arg, ArgAction, Command};
use serde_json::{json, Value};

use crate::cli::probe::{probe_gpus, probe_host_mem};
use crate::cli::serve::{
    add_shared_engine_groups, collect_model_options, extract_hf_options, resolve_model_plugin_hint,
};
use crate::cli::sizes::{
    fmt_commas, load_parallel_plan_inputs, parse_byte_size, parse_max_seq_len, parse_max_vram,
};
use crate::codec::{detect_model_type, get_codec_plugin, MemoryPlanRequest, ModelCodecPlugin};
use crate::hf::{resolve_model_source, HfResolveMode};

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const MIB: f64 = 1024.0 * 1024.0;

pub fn build_inspect_command(
    model_type_hint: Option<&str>,
    plugin: Option<&Arc<dyn ModelCodecPlugin>>,
) -> Command {
    let mut cmd = Command::new("edgeng inspect")
        .about(
            "Inspect GPUs, Host RAM, and estimated KV Cache Pool / auto max_seq_len without loading weights.",
        )
        .disable_version_flag(true);
    if plugin.is_none() {
        cmd = cmd.after_help(
            "Tip: pass --model-dir <PATH> --help or --model-type <TYPE> --help to \
             display model-specific plugin options.",
        );
    }
    cmd = add_shared_engine_groups(cmd, false, model_type_hint, plugin);
    cmd.arg(
        Arg::new("json")
            .long("json")
            .action(ArgAction::SetTrue)
            .help_heading("Output")
            .help("Print machine-readable JSON memory plan report"),
    )
}

pub fn run_inspect(argv: &[String]) -> i32 {
    let mut stdout = std::io::stdout().lock();
    run_inspect_to_writer(argv, &mut stdout)
}

pub fn run_inspect_to_writer<W: Write>(argv: &[String], out: &mut W) -> i32 {
    let (mt_hint, mut plugin) = resolve_model_plugin_hint(argv);
    let cmd = build_inspect_command(mt_hint.as_deref(), plugin.as_ref());
    let mut full_argv = Vec::with_capacity(argv.len() + 1);
    full_argv.push("edgeng inspect".to_string());
    full_argv.extend_from_slice(argv);

    let matches = match cmd.try_get_matches_from(&full_argv) {
        Ok(m) => m,
        Err(e) => {
            let _ = e.print();
            return e.exit_code();
        }
    };

    match run_inspect_inner(&matches, &mut plugin, out) {
        Ok(rc) => rc,
        Err(err) => {
            eprintln!("error: {err}");
            2
        }
    }
}

fn run_inspect_inner<W: Write>(
    matches: &clap::ArgMatches,
    plugin: &mut Option<Arc<dyn ModelCodecPlugin>>,
    out: &mut W,
) -> Result<i32> {
    let hf_opts = extract_hf_options(matches);
    let raw_dir = matches.get_one::<String>("model_dir").expect("required");
    let model_dir = resolve_model_source(raw_dir, HfResolveMode::ConfigOnly, &hf_opts)?;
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
        *plugin = get_codec_plugin(&model_type);
    }
    let mut model_options = collect_model_options(matches, plugin.as_ref())?;
    if let Some(plug) = plugin.as_ref() {
        plug.resolve_model_options(&mut model_options, HfResolveMode::ConfigOnly, &hf_opts)?;
    }

    let plan_path = matches
        .get_one::<String>("parallel_plan")
        .map(String::as_str)
        .unwrap_or("");
    let devices_arg = matches
        .get_one::<String>("devices")
        .map(String::as_str)
        .unwrap_or("");
    let (_, parallel_plan_val, device_ids) = load_parallel_plan_inputs(plan_path, devices_arg)?;

    let max_vram_raw = matches
        .get_one::<String>("max_vram")
        .map(String::as_str)
        .unwrap_or("");
    let (max_vram_bytes, max_vram_per_gpu) = parse_max_vram(max_vram_raw)?;
    let host_kv_raw = matches
        .get_one::<String>("host_kv_cache_size")
        .map(String::as_str)
        .unwrap_or("auto");
    let host_kv_cache_bytes = parse_byte_size(host_kv_raw, true)?;
    let max_seq_raw = matches
        .get_one::<String>("max_seq_len")
        .map(String::as_str)
        .unwrap_or("auto");
    let max_seq_len = parse_max_seq_len(max_seq_raw)?;

    if !max_vram_per_gpu.is_empty() && max_vram_per_gpu.len() != device_ids.len() {
        bail!(
            "--max-vram provided {} values for {} devices ({:?})",
            max_vram_per_gpu.len(),
            device_ids.len(),
            device_ids
        );
    }

    let gpus = probe_gpus(&device_ids);
    let (host_total, host_avail) = probe_host_mem();
    let gpu_totals: Vec<u64> = gpus.iter().map(|g| g.total_bytes).collect();

    let parallel_overrides: Vec<String> = matches
        .get_many::<String>("parallel")
        .map(|vals| vals.cloned().collect())
        .unwrap_or_default();

    let plan: Option<Value> = if let (Some(plug), false) = (plugin.as_ref(), gpu_totals.is_empty()) {
        let req = MemoryPlanRequest {
            model_dir: model_dir.clone(),
            gpu_total_bytes: gpu_totals,
            max_vram_bytes,
            max_vram_bytes_per_gpu: max_vram_per_gpu,
            gpu_memory_utilization: *matches
                .get_one::<f32>("gpu_memory_utilization")
                .unwrap_or(&0.90),
            host_avail_bytes: host_avail,
            host_kv_cache_bytes,
            max_seq_len,
            max_batch_size: *matches.get_one::<i32>("max_batch_size").unwrap_or(&4),
            enable_mtp: !matches.get_flag("no_mtp"),
            enable_vision: !matches.get_flag("no_vision"),
            enable_prefix_cache: !matches.get_flag("no_prefix_cache"),
            use_cuda_graph: !matches.get_flag("no_cuda_graph"),
            model_options: model_options.clone(),
            parallel_plan: parallel_plan_val,
            parallel_overrides,
        };
        plug.estimate_memory_plan(&req)
    } else {
        None
    };

    let report = json!({
        "model_dir": model_dir.to_string_lossy(),
        "model_type": model_type,
        "model_options": model_options,
        "gpus": gpus,
        "host_mem_total_bytes": host_total,
        "host_mem_avail_bytes": host_avail,
        "plan": plan,
    });

    if matches.get_flag("json") {
        writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
        let ok = plan
            .as_ref()
            .and_then(|p| p.get("ok").and_then(Value::as_bool))
            .unwrap_or(true);
        return Ok(if ok { 0 } else { 2 });
    }

    writeln!(out, "EdgeNG Hardware & Memory Plan Inspection")?;
    writeln!(out, "  Model Dir     : {}", model_dir.display())?;
    writeln!(out, "  Model Plugin  : {model_type}")?;
    if !model_options.is_empty() {
        writeln!(out, "  Model Options : {model_options:?}")?;
    }
    if !gpus.is_empty() {
        for g in &gpus {
            writeln!(
                out,
                "  GPU {}         : {} ({:.2} GiB total, {:.2} GiB free)",
                g.index,
                g.name,
                g.total_bytes as f64 / GIB,
                g.free_bytes as f64 / GIB,
            )?;
        }
    } else {
        writeln!(
            out,
            "  GPUs          : (nvidia-smi unavailable for devices={device_ids:?})"
        )?;
    }
    writeln!(
        out,
        "  Host RAM      : {:.2} GiB total, {:.2} GiB available",
        host_total as f64 / GIB,
        host_avail as f64 / GIB,
    )?;

    let Some(plan) = plan else {
        writeln!(
            out,
            "  Plan Estimate : unavailable (plugin does not expose static estimator or no GPUs detected)"
        )?;
        return Ok(0);
    };

    if !plan.get("ok").and_then(Value::as_bool).unwrap_or(false) {
        let err = plan
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("unknown error");
        writeln!(out, "  Plan Status   : INFEASIBLE — {err}")?;
        return Ok(2);
    }

    let mode_str = if plan
        .get("max_seq_len_auto")
        .and_then(Value::as_bool)
        .unwrap_or(true)
    {
        "auto"
    } else {
        "explicit"
    };
    if let Some(pp) = plan
        .get("parallel_plan_summary")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        writeln!(out, "  Parallel Plan : {pp}")?;
    }

    let target_min = plan["gpu_target_bytes_min"].as_u64().unwrap_or(0) as f64 / GIB;
    let total_min = plan["gpu_total_bytes_min"].as_u64().unwrap_or(0) as f64 / GIB;
    let headroom_mib = plan["runtime_headroom_bytes"].as_u64().unwrap_or(0) as f64 / MIB;
    let fixed_max = plan["gpu_fixed_est_max"].as_u64().unwrap_or(0) as f64 / GIB;

    writeln!(out)?;
    writeln!(out, "  Estimated Memory Allocation:")?;
    writeln!(out, "    VRAM Target/GPU     : {target_min:.2} / {total_min:.2} GiB")?;

    let per_gpu_vals: Vec<u64> = plan
        .get("per_gpu_fixed_est_bytes")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_u64).collect())
        .unwrap_or_default();
    let has_asym = per_gpu_vals.len() > 1
        && per_gpu_vals.iter().any(|&v| v != per_gpu_vals[0]);
    if has_asym {
        let parts: Vec<String> = per_gpu_vals
            .iter()
            .enumerate()
            .map(|(i, b)| format!("GPU{i}={:.2} GiB", *b as f64 / GIB))
            .collect();
        writeln!(
            out,
            "    Fixed (W+ViT+Scr)   : {} (+{headroom_mib:.0} MiB graph/runtime headroom)",
            parts.join(", ")
        )?;
    } else {
        writeln!(
            out,
            "    Fixed (W+ViT+Scr)   : ~{fixed_max:.2} GiB (+{headroom_mib:.0} MiB graph/runtime headroom)"
        )?;
    }

    let eff_seq = plan["effective_max_seq_len"].as_u64().unwrap_or(0);
    let max_b = plan["max_batch_size"].as_u64().unwrap_or(1);
    let gpu_kv = plan["gpu_kv_pool_bytes_per_rank"].as_u64().unwrap_or(0) as f64 / GIB;
    let gpu_pages = plan["gpu_total_kv_pages"].as_u64().unwrap_or(0);
    let gpu_toks = plan["gpu_total_kv_tokens"].as_u64().unwrap_or(0);
    let gpu_snaps = plan["gpu_prefix_snapshots"].as_u64().unwrap_or(0);
    let host_kv = plan["host_kv_pool_bytes_total"].as_u64().unwrap_or(0) as f64 / GIB;
    let host_snaps = plan["host_prefix_snapshots"].as_u64().unwrap_or(0);
    let host_pages = plan["host_prefix_kv_pages"].as_u64().unwrap_or(0);
    let host_toks = plan["host_prefix_kv_tokens"].as_u64().unwrap_or(0);

    writeln!(
        out,
        "    Effective Context   : {} tokens ({mode_str}) | max_batch_size={max_b}",
        fmt_commas(eff_seq)
    )?;
    writeln!(
        out,
        "    Unified GPU KV Pool : {gpu_kv:.2} GiB/GPU ({} shared pages / {} tok, {gpu_snaps} GDN snapshots)",
        fmt_commas(gpu_pages),
        fmt_commas(gpu_toks),
    )?;
    writeln!(
        out,
        "    Host KV Pool (Tier2): {host_kv:.2} GiB pinned ({host_snaps} snapshots, {} pages / {} tok)",
        fmt_commas(host_pages),
        fmt_commas(host_toks),
    )?;
    Ok(0)
}
