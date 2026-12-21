//! Lightweight GPU (`nvidia-smi`) and Host RAM (`/proc/meminfo`) probing for `edgeng inspect`.

use std::collections::HashMap;
use std::process::Command;

use serde::Serialize;

const MIB: u64 = 1024 * 1024;

#[derive(Debug, Clone, Serialize)]
pub struct GpuProbeInfo {
    pub index: i32,
    pub name: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
}

/// Query GPU names and total/free VRAM via `nvidia-smi`.
pub fn probe_gpus(device_ids: &[i32]) -> Vec<GpuProbeInfo> {
    let Ok(output) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut by_idx: HashMap<i32, GpuProbeInfo> = HashMap::new();
    for line in stdout.lines() {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() < 4 {
            continue;
        }
        let Ok(idx) = parts[0].parse::<i32>() else {
            continue;
        };
        let Ok(total_mib) = parts[2].parse::<u64>() else {
            continue;
        };
        let Ok(free_mib) = parts[3].parse::<u64>() else {
            continue;
        };
        by_idx.insert(
            idx,
            GpuProbeInfo {
                index: idx,
                name: parts[1].to_string(),
                total_bytes: total_mib * MIB,
                free_bytes: free_mib * MIB,
            },
        );
    }
    device_ids
        .iter()
        .filter_map(|d| by_idx.get(d).cloned())
        .collect()
}

/// Read `(MemTotal, MemAvailable)` in bytes from `/proc/meminfo`.
pub fn probe_host_mem() -> (u64, u64) {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return (0, 0);
    };
    let mut total = 0u64;
    let mut avail = 0u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                total = kb * 1024;
            }
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                avail = kb * 1024;
            }
        }
    }
    (total, avail)
}
