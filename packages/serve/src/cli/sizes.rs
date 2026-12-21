//! Human-readable byte/token size parsers and ParallelPlan input loaders.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde_json::Value;

const KIB: u64 = 1024;
const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;
const TIB: u64 = 1024 * 1024 * 1024 * 1024;

/// Parse a human-readable byte size (e.g. `'18G'`, `'17.5GiB'`, `'4096M'`, `'0'`, `'auto'`).
///
/// Binary units (`K/M/G/T`, `KiB/MiB/GiB/TiB`) use powers of 1024; SI units
/// (`KB/MB/GB/TB`) use powers of 1000. Returns `-1` for `'auto'` when `allow_auto=true`.
pub fn parse_byte_size(raw: &str, allow_auto: bool) -> Result<i64> {
    let s = raw.trim().to_lowercase();
    if allow_auto && (s == "auto" || s == "-1") {
        return Ok(-1);
    }
    if matches!(s.as_str(), "0" | "off" | "none" | "disabled") {
        return Ok(0);
    }

    let split_idx = s
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(s.len());
    let num_part = s[..split_idx].trim();
    let unit_part = s[split_idx..].trim();

    if num_part.is_empty() || num_part.matches('.').count() > 1 || num_part == "." {
        bail!(
            "Invalid byte size {raw:?} (expected e.g. '18G', '17.5GiB', '4096M', '0'{})",
            if allow_auto { ", or 'auto'" } else { "" }
        );
    }
    if !unit_part.chars().all(|c| c.is_ascii_alphabetic()) {
        bail!(
            "Invalid byte size {raw:?} (expected e.g. '18G', '17.5GiB', '4096M', '0'{})",
            if allow_auto { ", or 'auto'" } else { "" }
        );
    }

    let val: f64 = num_part.parse().with_context(|| format!("Invalid number in {raw:?}"))?;
    let mult: u64 = match unit_part {
        "" | "b" => 1,
        "k" | "ki" | "kib" => KIB,
        "kb" => 1_000,
        "m" | "mi" | "mib" => MIB,
        "mb" => 1_000_000,
        "g" | "gi" | "gib" => GIB,
        "gb" => 1_000_000_000,
        "t" | "ti" | "tib" => TIB,
        "tb" => 1_000_000_000_000,
        other => bail!("Unsupported size unit {other:?} in {raw:?}"),
    };
    let out = (val * (mult as f64)) as i64;
    if out < 0 {
        bail!("Byte size must be non-negative: {raw:?}");
    }
    Ok(out)
}

/// Parse `--max-vram` as auto `(0, [])`, uniform size `(bytes, [])`, or per-GPU CSV `(0, vec)`.
pub fn parse_max_vram(raw: &str) -> Result<(u64, Vec<u64>)> {
    let s = raw.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("auto") {
        return Ok((0, Vec::new()));
    }
    let parts: Vec<&str> = s
        .split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    if parts.is_empty() {
        return Ok((0, Vec::new()));
    }
    if parts.len() == 1 {
        let b = parse_byte_size(parts[0], true)?;
        return Ok((if b <= 0 { 0 } else { b as u64 }, Vec::new()));
    }
    let mut per_gpu = Vec::with_capacity(parts.len());
    for p in parts {
        let b = parse_byte_size(p, true)?;
        per_gpu.push(if b <= 0 { 0 } else { b as u64 });
    }
    Ok((0, per_gpu))
}

/// Parse `--max-seq-len` as `'auto'`/`'0'` (0 = auto-derive) or a token count (e.g. `'65536'`, `'128k'`).
pub fn parse_max_seq_len(raw: &str) -> Result<i32> {
    let s = raw.trim().to_lowercase();
    if s.is_empty() || s == "auto" || s == "0" {
        return Ok(0);
    }
    let val: i32 = if let Some(prefix) = s.strip_suffix('k') {
        if !prefix.is_empty() && prefix.chars().all(|c| c.is_ascii_digit()) {
            let n: i32 = prefix.parse()?;
            n.checked_mul(1024)
                .ok_or_else(|| anyhow::anyhow!("--max-seq-len overflow: {raw:?}"))?
        } else {
            bail!(
                "Invalid --max-seq-len {raw:?} (expected 'auto', a positive integer, or e.g. '64k')"
            );
        }
    } else if s.chars().all(|c| c.is_ascii_digit()) {
        s.parse()?
    } else {
        bail!("Invalid --max-seq-len {raw:?} (expected 'auto', a positive integer, or e.g. '64k')");
    };

    if val < 256 {
        bail!("--max-seq-len must be 'auto' or >= 256, got {val}");
    }
    Ok(val)
}

/// Parse repeatable `--model-opt KEY=VALUE` flags into a string map.
pub fn parse_kv_options(items: &[String]) -> Result<HashMap<String, String>> {
    let mut opts = HashMap::new();
    for item in items {
        let Some((k, v)) = item.split_once('=') else {
            bail!("Invalid --model-opt {item:?}: expected KEY=VALUE");
        };
        let key = k.trim();
        if key.is_empty() {
            bail!("Empty key in --model-opt {item:?}");
        }
        opts.insert(key.to_string(), v.trim().to_string());
    }
    Ok(opts)
}

/// Load optional ParallelPlan JSON file and resolve effective CUDA device IDs.
pub fn load_parallel_plan_inputs(
    plan_path: &str,
    devices_arg: &str,
) -> Result<(String, Option<Value>, Vec<i32>)> {
    let mut raw_json = String::new();
    let mut parsed: Option<Value> = None;

    if !plan_path.is_empty() {
        let p = Path::new(plan_path);
        if !p.is_file() {
            bail!("--parallel-plan file not found: {plan_path}");
        }
        raw_json = std::fs::read_to_string(p)
            .with_context(|| format!("Failed to read --parallel-plan {plan_path}"))?;
        let obj: Value = serde_json::from_str(&raw_json)
            .with_context(|| format!("Invalid JSON in --parallel-plan {plan_path}"))?;
        if !obj.is_object() {
            bail!("--parallel-plan root must be a JSON object: {plan_path}");
        }
        parsed = Some(obj);
    }

    let device_ids = if !devices_arg.trim().is_empty() {
        let mut devs = Vec::new();
        for tok in devices_arg.split(',') {
            let t = tok.trim();
            if !t.is_empty() {
                devs.push(t.parse::<i32>().with_context(|| format!("Invalid device ID {t:?}"))?);
            }
        }
        devs
    } else if let Some(arr) = parsed
        .as_ref()
        .and_then(|v| v.get("devices"))
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
    {
        arr.iter()
            .filter_map(|v| v.as_i64().map(|n| n as i32))
            .collect()
    } else {
        vec![0, 1]
    };

    Ok((raw_json, parsed, device_ids))
}

pub fn fmt_commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    let len = s.len();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (len - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}
