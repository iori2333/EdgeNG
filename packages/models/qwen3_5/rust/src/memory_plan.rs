//! Analytical Qwen3.5 dense memory & KV pool planner matching `Qwen35EngineImpl::init()`.

use edgeng_serve::codec::MemoryPlanRequest;
use serde_json::{json, Value};

const KV_PAGE_SIZE: u64 = 16;
const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

fn err_plan(msg: impl Into<String>) -> Value {
    json!({
        "ok": false,
        "error": msg.into(),
    })
}

pub fn estimate_memory_plan(req: &MemoryPlanRequest) -> Option<Value> {
    let cfg_path = req.model_dir.join("config.json");
    if !cfg_path.is_file() || req.gpu_total_bytes.is_empty() {
        return None;
    }
    let text = std::fs::read_to_string(&cfg_path).ok()?;
    let raw: Value = serde_json::from_str(&text).ok()?;
    let tc = raw.get("text_config").unwrap_or(&raw);
    let vc = raw.get("vision_config").and_then(Value::as_object);

    let world = req.gpu_total_bytes.len() as u64;
    let num_slots = req.max_batch_size.clamp(1, 4) as u64;

    let hidden_size = tc.get("hidden_size").and_then(Value::as_u64).unwrap_or(5120);
    let inter_size = tc
        .get("intermediate_size")
        .and_then(Value::as_u64)
        .unwrap_or(17408);
    let vocab_size = tc
        .get("vocab_size")
        .and_then(Value::as_u64)
        .unwrap_or(248320);
    let max_pos = tc
        .get("max_position_embeddings")
        .and_then(Value::as_u64)
        .unwrap_or(262_144);
    let num_layers = tc
        .get("num_hidden_layers")
        .and_then(Value::as_u64)
        .unwrap_or(64);
    let attn_hq = tc
        .get("num_attention_heads")
        .and_then(Value::as_u64)
        .unwrap_or(24);
    let attn_hkv = tc
        .get("num_key_value_heads")
        .and_then(Value::as_u64)
        .unwrap_or(4);
    let head_dim = tc.get("head_dim").and_then(Value::as_u64).unwrap_or(256);
    let attn_gate = tc
        .get("attn_output_gate")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let linear_hk = tc
        .get("linear_num_key_heads")
        .and_then(Value::as_u64)
        .unwrap_or(16);
    let linear_hv = tc
        .get("linear_num_value_heads")
        .and_then(Value::as_u64)
        .unwrap_or(48);
    let kd = tc
        .get("linear_key_head_dim")
        .and_then(Value::as_u64)
        .unwrap_or(128);

    if (linear_hk % world) != 0
        || (linear_hv % world) != 0
        || (attn_hq % world) != 0
        || (attn_hkv % world) != 0
        || (inter_size % world) != 0
        || (vocab_size % world) != 0
    {
        return Some(err_plan(format!(
            "Qwen3.5 dimensions are not evenly divisible by TP={world}."
        )));
    }

    let layer_types = tc
        .get("layer_types")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut num_gdn = layer_types
        .iter()
        .filter(|lt| lt.as_str() == Some("linear_attention"))
        .count() as u64;
    let mut num_attn = layer_types
        .iter()
        .filter(|lt| lt.as_str() == Some("full_attention"))
        .count() as u64;
    if num_gdn == 0 && num_attn == 0 {
        num_attn = num_layers / 4;
        num_gdn = num_layers - num_attn;
    }

    let mtp_layers = tc
        .get("mtp_num_hidden_layers")
        .and_then(Value::as_u64)
        .unwrap_or(1);
    let has_mtp = req.enable_mtp && mtp_layers > 0;
    let total_kv_layers = num_attn + u64::from(has_mtp);
    let has_vis = req.enable_vision && vc.map_or(false, |m| !m.is_empty());

    let hk_l = linear_hk / world;
    let hv_l = linear_hv / world;
    let dk_l = hk_l * kd;
    let dv_l = hv_l * kd;
    let dqkv_l = 2 * dk_l + dv_l;
    let hq_l = attn_hq / world;
    let hkv_l = attn_hkv / world;
    let inter_l = inter_size / world;
    let vocab_l = vocab_size / world;
    let q_mult = if attn_gate { 2u64 } else { 1u64 };

    // Per-GPU quantized weight footprint (INT8 for FP8/BF16 linear, NVFP4 for
    // 64L Dense MLP & LMHead).
    let gdn_w = num_gdn * ((2 * dk_l + 2 * dv_l + 2 * hv_l) * hidden_size + hidden_size * dv_l);
    let attn_w =
        num_attn * ((q_mult * hq_l + 2 * hkv_l) * head_dim * hidden_size + hidden_size * hq_l * head_dim);
    // NVFP4: 0.5 B/elem data + 1/16 B/elem FP8 scale = 9/16 B/elem
    let mlp_nvfp4 = num_layers * 3 * inter_l * hidden_size * 9 / 16;
    let lm_nvfp4 = vocab_l * hidden_size * 9 / 16;
    let mtp_w = if has_mtp {
        hidden_size * 2 * hidden_size
            + (q_mult * hq_l + 2 * hkv_l) * head_dim * hidden_size
            + hidden_size * hq_l * head_dim
            + 3 * inter_l * hidden_size
    } else {
        0
    };
    let weight_per_gpu = gdn_w + attn_w + mlp_nvfp4 + lm_nvfp4 + mtp_w + 128 * MIB;

    // Shared 27L ViT footprint (PP2 when world >= 2, else single GPU)
    let vit_d = vc
        .and_then(|m| m.get("hidden_size"))
        .and_then(Value::as_u64)
        .unwrap_or(1152);
    let vit_i = vc
        .and_then(|m| m.get("intermediate_size"))
        .and_then(Value::as_u64)
        .unwrap_or(4304);
    let vit_depth = vc
        .and_then(|m| m.get("depth"))
        .and_then(Value::as_u64)
        .unwrap_or(27);
    let vit_block_b = (4 * vit_d * vit_d + 2 * vit_d * vit_i) * 2;
    let vit_patch_b = (vit_d * 1536 + 2304 * vit_d) * 2;
    let vit_merger_b = (4608 * 4608 + hidden_size * 4608) * 2;
    let vit_scratch_b = 180 * MIB;

    // Per-slot GDN recurrent states + fixed compute scratch
    let per_slot_gdn = num_gdn
        * (hv_l * 128 * 128 * 4
            + dqkv_l * 3 * 2
            + 5 * (dqkv_l * 2 + (2 * dk_l + 2 * dv_l + 2 * hv_l) * 4));
    let fixed_scratch = num_slots * (per_slot_gdn + 4 * MIB) + 192 * MIB;
    let cuda_ctx_comm = 320 * MIB;
    let runtime_headroom = if req.use_cuda_graph {
        384 * MIB
    } else {
        192 * MIB
    };

    let mut min_target = u64::MAX;
    let mut max_fixed = 0u64;
    let mut gpu_kv_budget: i64 = i64::MAX;
    let mut per_gpu_fixed = Vec::with_capacity(world as usize);

    for (r, &total_b) in req.gpu_total_bytes.iter().enumerate() {
        let target_b = if r < req.max_vram_bytes_per_gpu.len() && req.max_vram_bytes_per_gpu[r] > 0 {
            total_b.min(req.max_vram_bytes_per_gpu[r])
        } else if req.max_vram_bytes > 0 {
            total_b.min(req.max_vram_bytes)
        } else {
            let util = (req.gpu_memory_utilization as f64).clamp(0.10, 0.98);
            (total_b as f64 * util) as u64
        };
        let vit_r = if has_vis {
            if world >= 2 {
                let half0 = (vit_depth + 1) / 2;
                let half1 = vit_depth - half0;
                if r == 0 {
                    half0 * vit_block_b + vit_patch_b + vit_scratch_b
                } else if r == 1 {
                    half1 * vit_block_b + vit_merger_b + vit_scratch_b
                } else {
                    0
                }
            } else if r == 0 {
                vit_depth * vit_block_b + vit_patch_b + vit_merger_b + vit_scratch_b
            } else {
                0
            }
        } else {
            0
        };
        let fixed_r = weight_per_gpu + fixed_scratch + cuda_ctx_comm + vit_r;
        per_gpu_fixed.push(fixed_r);
        min_target = min_target.min(target_b);
        max_fixed = max_fixed.max(fixed_r);
        let avail = (target_b as i64) - (fixed_r as i64) - (runtime_headroom as i64);
        gpu_kv_budget = gpu_kv_budget.min(avail);
    }

    if gpu_kv_budget <= 64 * MIB as i64 {
        return Some(err_plan(format!(
            "Target VRAM ({:.2} GiB) is too small for Qwen3.5 weights/ViT/scratch (~{:.2} GiB + {:.2} GiB headroom).",
            min_target as f64 / GIB as f64,
            max_fixed as f64 / GIB as f64,
            runtime_headroom as f64 / GIB as f64,
        )));
    }
    let gpu_kv_budget = gpu_kv_budget as u64;

    let bytes_per_kv_page = total_kv_layers * hkv_l * KV_PAGE_SIZE * (2 * head_dim + 8);
    let rec_snap_bytes =
        num_gdn * (hv_l * 128 * 128 * 4 + dqkv_l * 3 * 2) + hidden_size * 2 + bytes_per_kv_page;

    let gpu_snaps_override = req
        .model_options
        .get("gpu_snapshots")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    let mut gpu_snaps = 0u64;
    let mut snap_reserve = 0u64;
    if req.enable_prefix_cache {
        let req_s = if gpu_snaps_override > 0 {
            gpu_snaps_override
        } else {
            4
        };
        let max_fit = (gpu_kv_budget / 5) / rec_snap_bytes.max(1);
        gpu_snaps = req_s.min(max_fit);
        if gpu_snaps > 0 {
            snap_reserve = gpu_snaps * rec_snap_bytes + 24 * MIB;
        }
    }

    let kv_pool_avail = gpu_kv_budget.saturating_sub(snap_reserve);
    let total_gpu_kv_pages = (kv_pool_avail * 96 / 100) / bytes_per_kv_page.max(1);
    let max_supported_tokens = max_pos.min(total_gpu_kv_pages * KV_PAGE_SIZE);

    let auto_mode = req.max_seq_len <= 0;
    let eff_seq = if !auto_mode {
        let requested = req.max_seq_len as u64;
        if requested > max_pos {
            return Some(err_plan(format!(
                "Requested max_seq_len={requested} exceeds model limit {max_pos}."
            )));
        }
        let req_pages = (requested + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
        if req_pages > total_gpu_kv_pages {
            return Some(err_plan(format!(
                "Requested max_seq_len={requested} requires {req_pages} KV pages, exceeding GPU KV pool ({total_gpu_kv_pages} pages / {max_supported_tokens} tokens)."
            )));
        }
        requested
    } else {
        max_supported_tokens
    };

    let mut host_snaps = 0u64;
    let mut host_kv_pages = 0u64;
    let mut host_kv_pool_bytes = 0u64;
    if req.enable_prefix_cache && gpu_snaps > 0 && req.host_kv_cache_bytes != 0 {
        let host_budget = if req.host_kv_cache_bytes > 0 {
            req.host_kv_cache_bytes as u64
        } else {
            2 * GIB
        };
        let snap_all = world * (rec_snap_bytes - bytes_per_kv_page);
        let page_all = world * bytes_per_kv_page;
        if host_budget >= snap_all + 64 * page_all {
            host_snaps = ((host_budget / 3) / snap_all.max(1)).clamp(1, 16);
            let rem = host_budget - host_snaps * snap_all;
            host_kv_pages = rem / page_all.max(1);
            host_kv_pool_bytes = host_snaps * snap_all + host_kv_pages * page_all;
        }
    }

    let tp_tag = if world > 1 {
        format!("tp{world}")
    } else {
        "single".to_string()
    };
    let vis_tag = if !has_vis {
        "off"
    } else if world >= 2 {
        "pp2(14+13)"
    } else {
        "single:0"
    };
    let parallel_summary = format!(
        "embed=host_uva vision={vis_tag} gdn={tp_tag} attn={tp_tag} mlp={tp_tag} lm_head={tp_tag}{}",
        if has_mtp { " mtp=builtin" } else { "" }
    );
    let min_total = *req.gpu_total_bytes.iter().min().unwrap_or(&0);
    let host_embed_bytes = vocab_size * hidden_size * 2;

    Some(json!({
        "ok": true,
        "model_type": "qwen3_5",
        "world_size": world,
        "parallel_plan_summary": parallel_summary,
        "per_gpu_fixed_est_bytes": per_gpu_fixed,
        "gpu_total_bytes_min": min_total,
        "gpu_target_bytes_min": min_target,
        "gpu_fixed_est_max": max_fixed,
        "runtime_headroom_bytes": runtime_headroom,
        "effective_max_seq_len": eff_seq,
        "max_seq_len_auto": auto_mode,
        "max_batch_size": num_slots,
        "gpu_kv_pool_bytes_per_rank": total_gpu_kv_pages * bytes_per_kv_page,
        "gpu_total_kv_pages": total_gpu_kv_pages,
        "gpu_total_kv_tokens": total_gpu_kv_pages * KV_PAGE_SIZE,
        "gpu_prefix_snapshots": gpu_snaps,
        "host_avail_bytes": req.host_avail_bytes,
        "host_embed_uva_bytes": host_embed_bytes,
        "host_kv_pool_bytes_total": host_kv_pool_bytes,
        "host_prefix_snapshots": host_snaps,
        "host_prefix_kv_pages": host_kv_pages,
        "host_prefix_kv_tokens": host_kv_pages * KV_PAGE_SIZE,
        "bytes_per_kv_page": bytes_per_kv_page,
        "bytes_per_prefix_snapshot": rec_snap_bytes,
    }))
}
