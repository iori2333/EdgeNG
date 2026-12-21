//! Analytical Qwen4-MoE unified paged KV memory plan matching `Qwen4DualGpuEngine::init()`.

use std::collections::HashMap;
use std::path::Path;

use edgeng_serve::codec::MemoryPlanRequest;
use serde_json::{json, Value};

const KV_PAGE_SIZE: u64 = 16;
const MAX_EXCHANGE_TOKENS: u64 = 8;
const RAW_INDEXER_RING: u64 = 1024;
const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

#[derive(Debug, Default)]
struct ParsedCompSpec {
    mode: String,
    size: Option<usize>,
    tp: Option<usize>,
    ep: Option<usize>,
    ranks: Vec<usize>,
    stages: Vec<usize>,
    stage_layers: Vec<usize>,
    experts_per_rank: Vec<usize>,
}

fn err_plan(msg: impl Into<String>) -> Value {
    json!({
        "ok": false,
        "error": msg.into(),
    })
}

fn parse_spec_value(raw: &Value) -> Result<ParsedCompSpec, String> {
    if let Some(obj) = raw.as_object() {
        let mut mode = obj
            .get("mode")
            .and_then(Value::as_str)
            .unwrap_or("auto")
            .trim()
            .to_lowercase();
        if mode == "rep" {
            mode = "replicated".to_string();
        }
        let size = obj.get("size").and_then(Value::as_u64).map(|v| v as usize);
        let tp = obj.get("tp").and_then(Value::as_u64).map(|v| v as usize);
        let ep = obj.get("ep").and_then(Value::as_u64).map(|v| v as usize);
        let ranks = obj
            .get("ranks")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|v| v as usize)).collect())
            .unwrap_or_default();
        let stages = obj
            .get("stages")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|s| {
                        if let Some(sub) = s.as_array() {
                            sub.first().and_then(Value::as_u64).map(|v| v as usize)
                        } else {
                            s.as_u64().map(|v| v as usize)
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();
        let stage_layers = obj
            .get("stage_layers")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|v| v as usize)).collect())
            .unwrap_or_default();
        let experts_per_rank = obj
            .get("experts_per_rank")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|v| v as usize)).collect())
            .unwrap_or_default();
        return Ok(ParsedCompSpec {
            mode,
            size,
            tp,
            ep,
            ranks,
            stages,
            stage_layers,
            experts_per_rank,
        });
    }

    let s = raw.as_str().unwrap_or("auto").trim();
    let (mode_part, arg_part) = match s.split_once(':') {
        Some((m, a)) => (m.trim(), a.trim()),
        None => (s, ""),
    };
    let mut mode = mode_part.to_lowercase();
    if mode == "rep" {
        mode = "replicated".to_string();
    }
    let mut spec = ParsedCompSpec {
        mode: mode.clone(),
        ..Default::default()
    };
    if arg_part.is_empty() {
        return Ok(spec);
    }

    let parse_usize = |t: &str| -> Result<usize, String> {
        t.trim()
            .parse::<usize>()
            .map_err(|_| format!("Invalid integer {t:?} in spec {s:?}"))
    };

    match mode.as_str() {
        "single" => spec.ranks = vec![parse_usize(arg_part)?],
        "tp" | "dp" => spec.size = Some(parse_usize(arg_part)?),
        "ep" => {
            if arg_part.contains(',') || arg_part.contains('+') {
                let sep = if arg_part.contains(',') { ',' } else { '+' };
                let mut vals = Vec::new();
                for p in arg_part.split(sep) {
                    vals.push(parse_usize(p)?);
                }
                spec.experts_per_rank = vals;
            } else {
                spec.size = Some(parse_usize(arg_part)?);
            }
        }
        "pp" => {
            if arg_part.contains('+') {
                let mut sl = Vec::new();
                for p in arg_part.split('+') {
                    sl.push(parse_usize(p)?);
                }
                spec.stages = (0..sl.len()).collect();
                spec.stage_layers = sl;
            } else if arg_part.contains(',') {
                let mut st = Vec::new();
                for p in arg_part.split(',') {
                    st.push(parse_usize(p)?);
                }
                spec.stages = st;
            } else {
                spec.size = Some(parse_usize(arg_part)?);
            }
        }
        _ => {}
    }
    Ok(spec)
}

fn align64m(b: u64) -> u64 {
    let unit = 64 * MIB;
    ((b + unit - 1) / unit) * unit
}

fn fmt_tp(mode: &str, sz: usize) -> String {
    if mode == "tp" {
        format!("tp{sz}")
    } else if mode == "replicated" {
        "rep".to_string()
    } else {
        "single".to_string()
    }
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

    let world = req.gpu_total_bytes.len();
    if world == 0 || world > 2 {
        return Some(err_plan(format!(
            "Qwen4-MoE currently supports 1 or 2 GPUs (requested {world})."
        )));
    }
    let num_slots = req.max_batch_size.clamp(1, 4) as u64;
    let hidden_size = tc.get("hidden_size").and_then(Value::as_u64).unwrap_or(2048);
    let hc_streams = tc.get("hc_num_streams").and_then(Value::as_u64).unwrap_or(4);
    let hc_dim = hidden_size * hc_streams;
    let hc_lowrank = tc.get("hc_lowrank").and_then(Value::as_u64).unwrap_or(256);
    let num_experts = tc.get("num_experts").and_then(Value::as_u64).unwrap_or(256) as usize;
    let moe_inter = tc
        .get("moe_intermediate_size")
        .and_then(Value::as_u64)
        .unwrap_or(512);
    let shared_inter = tc
        .get("shared_expert_intermediate_size")
        .and_then(Value::as_u64)
        .unwrap_or(512);
    let vocab_size = tc.get("vocab_size").and_then(Value::as_u64).unwrap_or(248320);
    let ple_k = tc
        .get("ple_conv_kernel_size")
        .and_then(Value::as_u64)
        .unwrap_or(4);
    let ple_d = tc
        .get("ple_conv_dilation")
        .and_then(Value::as_u64)
        .unwrap_or(3);
    let ple_conv_len = ple_k * ple_d - ple_d;
    let max_pos = tc
        .get("max_position_embeddings")
        .and_then(Value::as_u64)
        .unwrap_or(1_048_576);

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
        .filter(|lt| lt.as_str() != Some("linear_attention"))
        .count() as u64;
    if num_gdn == 0 && num_attn == 0 {
        num_gdn = 30;
        num_attn = 10;
    }
    let num_layers = num_gdn + num_attn;

    let draft_dir = req
        .model_options
        .get("draft_model_dir")
        .map(|s| s.trim())
        .unwrap_or("");
    let use_dflash2 = req.enable_mtp && !draft_dir.is_empty();
    let dflash_bf16 = req
        .model_options
        .get("dflash_bf16")
        .map(|s| matches!(s.to_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false);
    let mtp_hidden_layers = tc
        .get("mtp_num_hidden_layers")
        .and_then(Value::as_u64)
        .unwrap_or(1);
    let has_builtin_mtp = !use_dflash2 && req.enable_mtp && mtp_hidden_layers > 0;
    let total_kv_layers = num_attn + u64::from(has_builtin_mtp);
    let has_vis = req.enable_vision && vc.map_or(false, |m| !m.is_empty());
    let vit_depth = if has_vis {
        vc.and_then(|m| m.get("depth"))
            .and_then(Value::as_u64)
            .unwrap_or(27) as usize
    } else {
        0
    };

    // Parse & merge ParallelPlan JSON + CLI overrides.
    let known_comps = [
        "embed",
        "ple",
        "vision",
        "linear_attn",
        "full_attn",
        "moe_routed",
        "moe_shared",
        "lm_head",
        "mtp",
        "dflash2",
    ];
    let mut comps: HashMap<String, Value> = HashMap::new();
    if let Some(raw_comps) = req
        .parallel_plan
        .as_ref()
        .and_then(|p| p.get("components"))
        .and_then(Value::as_object)
    {
        for (k, v) in raw_comps {
            comps.insert(k.clone(), v.clone());
        }
    }
    for ov in &req.parallel_overrides {
        let Some((ck, cv)) = ov.split_once('=') else {
            return Some(err_plan(format!("Invalid --parallel override {ov:?}")));
        };
        comps.insert(ck.trim().to_string(), Value::String(cv.trim().to_string()));
    }
    for ck in comps.keys() {
        if !known_comps.contains(&ck.as_str()) {
            return Some(err_plan(format!(
                "Unknown component {ck:?} in ParallelPlan."
            )));
        }
    }

    let get_spec = |name: &str| -> Result<ParsedCompSpec, String> {
        match comps.get(name) {
            Some(v) => parse_spec_value(v),
            None => Ok(ParsedCompSpec {
                mode: "auto".to_string(),
                ..Default::default()
            }),
        }
    };

    let resolve_tp = |name: &str, div_a: usize, div_b: usize| -> Result<(String, usize), Value> {
        let spec = get_spec(name).map_err(err_plan)?;
        let (m, req_tp) = if spec.mode == "auto" {
            (
                if world > 1 { "tp" } else { "single" }.to_string(),
                world,
            )
        } else {
            (spec.mode.clone(), spec.tp.or(spec.size).unwrap_or(0))
        };
        match m.as_str() {
            "single" => {
                if world > 1 {
                    return Err(err_plan(format!("{name}=single is only valid on 1 GPU.")));
                }
                Ok(("single".to_string(), 1))
            }
            "replicated" => Ok(("replicated".to_string(), 1)),
            "tp" => {
                let tp = if req_tp > 0 { req_tp } else { world };
                if tp == 1 {
                    return Ok((
                        if world > 1 { "replicated" } else { "single" }.to_string(),
                        1,
                    ));
                }
                if tp != world {
                    return Err(err_plan(format!(
                        "{name} requested tp={tp} on {world} GPU(s)."
                    )));
                }
                if (div_a % tp) != 0 || (div_b % tp) != 0 {
                    return Err(err_plan(format!(
                        "{name} dimensions not divisible by tp={tp}."
                    )));
                }
                Ok(("tp".to_string(), tp))
            }
            other => Err(err_plan(format!("{name}: unsupported mode {other:?}."))),
        }
    };

    // 1. embed / ple
    let embed_spec = match get_spec("embed") {
        Ok(s) => s,
        Err(e) => return Some(err_plan(e)),
    };
    let embed_mode = if embed_spec.mode == "auto" {
        "host_uva".to_string()
    } else {
        embed_spec.mode
    };
    if embed_mode != "host_uva" && embed_mode != "host_mmap" {
        return Some(err_plan(format!(
            "embed supports host_uva/host_mmap (got {embed_mode:?})."
        )));
    }
    if use_dflash2 && embed_mode != "host_uva" {
        return Some(err_plan("DFlash2 draft requires embed=host_uva."));
    }

    // 2. vision stages
    let mut vit_layers_per_rank = vec![0usize; world];
    let mut vit_has_patch = vec![false; world];
    let mut vit_has_merger = vec![false; world];
    let mut vis_summary = "off".to_string();
    if has_vis {
        let vspec = match get_spec("vision") {
            Ok(s) => s,
            Err(e) => return Some(err_plan(e)),
        };
        let vm = if vspec.mode == "auto" {
            if world >= 2 && vit_depth >= 2 {
                "pp".to_string()
            } else {
                "single".to_string()
            }
        } else {
            vspec.mode
        };
        if vm == "single" {
            let owner = vspec.ranks.first().copied().unwrap_or(0);
            if owner >= world {
                return Some(err_plan(format!("vision single rank {owner} out of range.")));
            }
            vit_layers_per_rank[owner] = vit_depth;
            vit_has_patch[owner] = true;
            vit_has_merger[owner] = true;
            vis_summary = format!("single:{owner}");
        } else if vm == "pp" {
            let sranks: Vec<usize> = if !vspec.stages.is_empty() {
                vspec.stages
            } else {
                let nstg = vspec.size.unwrap_or(world);
                (0..nstg).collect()
            };
            if sranks.is_empty() || sranks.iter().any(|&r| r >= world) {
                return Some(err_plan("Invalid vision PP stage ranks."));
            }
            let slayers: Vec<usize> = if !vspec.stage_layers.is_empty() {
                let sum: usize = vspec.stage_layers.iter().sum();
                if vspec.stage_layers.len() != sranks.len()
                    || sum != vit_depth
                    || vspec.stage_layers.iter().any(|&x| x == 0)
                {
                    return Some(err_plan(format!(
                        "vision stage_layers {:?} must sum to {vit_depth}.",
                        vspec.stage_layers
                    )));
                }
                vspec.stage_layers
            } else {
                let base = vit_depth / sranks.len();
                let rem = vit_depth % sranks.len();
                (0..sranks.len())
                    .map(|i| base + usize::from(i < rem))
                    .collect()
            };
            for (i, (&rk, &lc)) in sranks.iter().zip(slayers.iter()).enumerate() {
                vit_layers_per_rank[rk] += lc;
                if i == 0 {
                    vit_has_patch[rk] = true;
                }
                if i + 1 == sranks.len() {
                    vit_has_merger[rk] = true;
                }
            }
            vis_summary = if sranks.len() > 1 {
                let joined: Vec<String> = slayers.iter().map(ToString::to_string).collect();
                format!("pp{}({})", sranks.len(), joined.join("+"))
            } else {
                format!("single:{}", sranks[0])
            };
        } else {
            return Some(err_plan(format!(
                "vision supports single/pp (got {vm:?})."
            )));
        }
    }

    // 3. linear_attn, full_attn, lm_head
    let linear_kh = tc
        .get("linear_num_key_heads")
        .and_then(Value::as_u64)
        .unwrap_or(16) as usize;
    let linear_vh = tc
        .get("linear_num_value_heads")
        .and_then(Value::as_u64)
        .unwrap_or(32) as usize;
    let (gdn_mode, gdn_tp) = match resolve_tp("linear_attn", linear_kh, linear_vh) {
        Ok(v) => v,
        Err(e) => return Some(e),
    };

    let attn_hq = tc
        .get("num_attention_heads")
        .and_then(Value::as_u64)
        .unwrap_or(16) as usize;
    let attn_hkv = tc
        .get("num_key_value_heads")
        .and_then(Value::as_u64)
        .unwrap_or(2) as usize;
    let (attn_mode, attn_tp) = match resolve_tp("full_attn", attn_hq, attn_hkv) {
        Ok(v) => v,
        Err(e) => return Some(e),
    };

    let (lm_mode, lm_tp) = match resolve_tp("lm_head", vocab_size as usize, vocab_size as usize) {
        Ok(v) => v,
        Err(e) => return Some(e),
    };

    // 4. moe_routed
    let mspec = match get_spec("moe_routed") {
        Ok(s) => s,
        Err(e) => return Some(err_plan(e)),
    };
    let mm = if mspec.mode == "auto" {
        if world > 1 { "ep" } else { "single" }.to_string()
    } else {
        mspec.mode
    };
    let (experts_per_rank, moe_summary) = match mm.as_str() {
        "single" => {
            if world > 1 {
                return Some(err_plan("moe_routed=single is only valid on 1 GPU."));
            }
            (vec![num_experts], "single".to_string())
        }
        "replicated" => (vec![num_experts; world], "rep".to_string()),
        "ep" => {
            let epr = if !mspec.experts_per_rank.is_empty() {
                let sum: usize = mspec.experts_per_rank.iter().sum();
                if mspec.experts_per_rank.len() != world
                    || sum != num_experts
                    || mspec.experts_per_rank.iter().any(|&x| x == 0)
                {
                    return Some(err_plan(format!(
                        "moe_routed experts_per_rank {:?} must have {world} positive entries summing to {num_experts}.",
                        mspec.experts_per_rank
                    )));
                }
                mspec.experts_per_rank
            } else {
                let ep = mspec.ep.or(mspec.size).unwrap_or(world);
                if ep == 1 {
                    vec![num_experts; world]
                } else if ep != world || (num_experts % ep) != 0 {
                    return Some(err_plan(format!(
                        "Invalid moe_routed ep={ep} on {world} GPU(s)."
                    )));
                } else {
                    vec![num_experts / ep; world]
                }
            };
            let summary = if world > 1 && epr.iter().any(|&x| x < num_experts) {
                let joined: Vec<String> = epr.iter().map(ToString::to_string).collect();
                format!("ep{world}({})", joined.join("+"))
            } else if world > 1 {
                "rep".to_string()
            } else {
                "single".to_string()
            };
            (epr, summary)
        }
        other => {
            return Some(err_plan(format!(
                "moe_routed supports ep/replicated/single (got {other:?})."
            )));
        }
    };

    // 5. DFlash2 draft config & sharding
    let mut dflash2_ring_bytes: u64 = 0;
    let (mut df_layers, mut df_win, mut df_hq, mut df_hkv, mut df_hd, mut df_inter) =
        (5u64, 2048u64, 16usize, 2usize, 128u64, 6144usize);
    let mut df_mode = "single".to_string();
    let mut df_tp = 1usize;
    if use_dflash2 {
        let df_cfg_path = Path::new(draft_dir).join("config.json");
        if df_cfg_path.is_file() {
            if let Ok(t) = std::fs::read_to_string(&df_cfg_path) {
                if let Ok(dc) = serde_json::from_str::<Value>(&t) {
                    if let Some(v) = dc.get("num_hidden_layers").and_then(Value::as_u64) {
                        df_layers = v;
                    }
                    if let Some(v) = dc.get("sliding_window").and_then(Value::as_u64) {
                        df_win = v;
                    }
                    if let Some(v) = dc.get("num_attention_heads").and_then(Value::as_u64) {
                        df_hq = v as usize;
                    }
                    if let Some(v) = dc.get("num_key_value_heads").and_then(Value::as_u64) {
                        df_hkv = v as usize;
                    }
                    if let Some(v) = dc.get("head_dim").and_then(Value::as_u64) {
                        df_hd = v;
                    }
                    if let Some(v) = dc.get("intermediate_size").and_then(Value::as_u64) {
                        df_inter = v as usize;
                    }
                }
            }
        }
        match resolve_tp("dflash2", df_hkv, df_inter) {
            Ok((m, t)) => {
                df_mode = m;
                df_tp = t;
            }
            Err(e) => return Some(e),
        }
        let df_hkv_l = (df_hkv / df_tp).max(1) as u64;
        dflash2_ring_bytes = df_layers * 2 * df_win * df_hkv_l * df_hd * 2;
    }

    let draft_suffix = if use_dflash2 {
        format!(" dflash2={}", fmt_tp(&df_mode, df_tp))
    } else if has_builtin_mtp {
        " mtp=builtin".to_string()
    } else {
        String::new()
    };
    let parallel_summary = format!(
        "embed={embed_mode} ple=host_mmap vision={vis_summary} gdn={} attn={} moe={moe_summary} \
         shared=rep lm_head={}{draft_suffix}",
        fmt_tp(&gdn_mode, gdn_tp),
        fmt_tp(&attn_mode, attn_tp),
        fmt_tp(&lm_mode, lm_tp),
    );

    let hk_l = (linear_kh / gdn_tp) as u64;
    let hv_l = (linear_vh / gdn_tp) as u64;
    let kd = tc
        .get("linear_key_head_dim")
        .and_then(Value::as_u64)
        .unwrap_or(128);
    let dqkv_l = (2 * hk_l + hv_l) * kd;
    let hq_l = (attn_hq / attn_tp) as u64;
    let hkv_l = (attn_hkv / attn_tp) as u64;
    let head_dim = tc.get("head_dim").and_then(Value::as_u64).unwrap_or(256);
    let vocab_l = vocab_size / (lm_tp as u64);

    let common_w = (hc_dim * hidden_size + hidden_size * hidden_size)
        + num_layers * 2 * (hc_lowrank * hc_dim * 2)
        + num_gdn
            * ((2 * hk_l * kd + 2 * hv_l * kd + 2 * hv_l) * hidden_size
                + hidden_size * hv_l * kd)
        + num_attn
            * ((2 * hq_l + 2 * hkv_l) * head_dim * hidden_size
                + hidden_size * hq_l * head_dim
                + 640 * hidden_size)
        + num_layers * ((num_experts as u64) * hidden_size * 2 + 3 * shared_inter * hidden_size)
        + (vocab_l * hidden_size + vocab_l * (64 * 16 + 32 * 2));

    let nvfp4_per_exp_all_layers = num_layers
        * (2 * moe_inter * (hidden_size / 2 + hidden_size / 16)
            + hidden_size * (moe_inter / 2 + moe_inter / 16));
    let mtp_per_exp = if has_builtin_mtp {
        2 * moe_inter * hidden_size + hidden_size * moe_inter
    } else {
        0
    };
    let df_bytes = if use_dflash2 {
        let df_bpe = if dflash_bf16 { 2u64 } else { 1u64 };
        let df_ql = ((df_hq / df_tp) as u64) * df_hd;
        let df_kvl = ((df_hkv / df_tp) as u64) * df_hd;
        let df_il = (df_inter / df_tp) as u64;
        df_bpe
            * (hidden_size * 5 * hidden_size
                + df_layers
                    * ((df_ql + 2 * df_kvl) * hidden_size
                        + hidden_size * df_ql
                        + 3 * df_il * hidden_size))
    } else {
        0
    };

    let vit_d = vc
        .and_then(|m| m.get("hidden_size"))
        .and_then(Value::as_u64)
        .unwrap_or(1152);
    let vit_i = vc
        .and_then(|m| m.get("intermediate_size"))
        .and_then(Value::as_u64)
        .unwrap_or(4304);
    let vit_block_b = (4 * vit_d * vit_d + 2 * vit_d * vit_i) * 2;
    let vit_patch_b = (vit_d * 1536 + 2304 * vit_d) * 2;
    let vit_merger_b = (4608 * 4608 + hidden_size * 4608) * 2;
    let vit_scratch_b = 180 * MIB;

    let lm_extra_scr = if lm_tp == 1 && world > 1 { 64 * MIB } else { 0 };
    let fixed_scratch = (if use_dflash2 { 432 * MIB } else { 384 * MIB }) + lm_extra_scr;
    let cuda_ctx_comm = 360 * MIB;
    let runtime_headroom = if req.use_cuda_graph {
        512 * MIB
    } else {
        192 * MIB
    };

    let mut gpu_kv_budget: i64 = i64::MAX;
    let min_total = *req.gpu_total_bytes.iter().min().unwrap_or(&0);
    let mut min_target: u64 = u64::MAX;
    let mut max_fixed: u64 = 0;
    let mut per_gpu_fixed: Vec<u64> = Vec::with_capacity(world);

    for (r, &total_b) in req.gpu_total_bytes.iter().enumerate() {
        let target_b = if r < req.max_vram_bytes_per_gpu.len() && req.max_vram_bytes_per_gpu[r] > 0 {
            total_b.min(req.max_vram_bytes_per_gpu[r])
        } else if req.max_vram_bytes > 0 {
            total_b.min(req.max_vram_bytes)
        } else {
            let util = (req.gpu_memory_utilization as f64).clamp(0.10, 0.98);
            (total_b as f64 * util) as u64
        };

        let e_r = experts_per_rank[r] as u64;
        let weight_r = align64m(
            common_w + e_r * (nvfp4_per_exp_all_layers + mtp_per_exp) + df_bytes + 320 * MIB,
        );
        let vit_r = if vit_layers_per_rank[r] > 0 {
            (vit_layers_per_rank[r] as u64) * vit_block_b
                + if vit_has_patch[r] { vit_patch_b } else { 0 }
                + if vit_has_merger[r] { vit_merger_b } else { 0 }
                + vit_scratch_b
        } else {
            0
        };
        let fixed_r = weight_r + fixed_scratch + cuda_ctx_comm + vit_r;
        per_gpu_fixed.push(fixed_r);
        min_target = min_target.min(target_b);
        max_fixed = max_fixed.max(fixed_r);
        let avail_r = (target_b as i64) - (fixed_r as i64) - (runtime_headroom as i64);
        gpu_kv_budget = gpu_kv_budget.min(avail_r);
    }

    if gpu_kv_budget <= 0 {
        return Some(err_plan(format!(
            "Target VRAM ({:.2} GiB) is too small for fixed weights/ViT/scratch (~{:.2} GiB + {:.2} GiB headroom).",
            min_target as f64 / GIB as f64,
            max_fixed as f64 / GIB as f64,
            runtime_headroom as f64 / GIB as f64,
        )));
    }
    let gpu_kv_budget = gpu_kv_budget as u64;

    let gdn_per_slot = num_gdn
        * (hv_l * 128 * 128 * 4
            + dqkv_l * 3 * 2
            + MAX_EXCHANGE_TOKENS * dqkv_l * 2
            + MAX_EXCHANGE_TOKENS * (2 * hk_l + hv_l) * 128 * 4
            + MAX_EXCHANGE_TOKENS * 2 * hv_l * 4
            + 4096)
        + hc_dim * (ple_conv_len + 2) * 2;
    let fixed_ring_per_slot = total_kv_layers * (RAW_INDEXER_RING * (128 * 4 + 3 * 4) + 1024);
    let shared_kv_bytes_per_page =
        total_kv_layers * (hkv_l * KV_PAGE_SIZE * (2 * head_dim + 8) + 4 * (128 + 4));
    let raw_layer_page = hkv_l * KV_PAGE_SIZE * (2 * head_dim + 8) + 4 * (128 + 4);
    let prefix_kv_page_bytes = total_kv_layers * ((raw_layer_page + 63) & !63);
    let raw_rec_snap = num_gdn * (hv_l * 128 * 128 * 4 + dqkv_l * 3 * 2)
        + (2 * 4 * 2048 * 2)
        + (4 * 2048 * 2)
        + total_kv_layers * 3 * (128 * 4 + 3 * 4)
        + prefix_kv_page_bytes;
    let rec_dflash2_off = (raw_rec_snap + 255) & !255;
    let prefix_rec_snap_bytes = (rec_dflash2_off + dflash2_ring_bytes + 255) & !255;

    // Tier-2 Pinned Host KV Pool sizing.
    let mut host_snaps = 0u64;
    let mut host_kv_pages = 0u64;
    if req.enable_prefix_cache {
        let host_budget_total: u64 = if req.host_kv_cache_bytes == 0 {
            0
        } else if req.host_kv_cache_bytes > 0 {
            req.host_kv_cache_bytes as u64
        } else {
            let host_reserve = 30 * GIB;
            if req.host_avail_bytes > host_reserve + 512 * MIB {
                ((req.host_avail_bytes - host_reserve) / 4).min(8 * GIB)
            } else {
                0
            }
        };
        let host_per_rank = host_budget_total / (world as u64);
        if host_per_rank >= prefix_rec_snap_bytes {
            let max_h_snaps = host_per_rank / prefix_rec_snap_bytes;
            host_snaps = 1u64.max(
                128u64
                    .min(max_h_snaps)
                    .min((host_per_rank / 4) / prefix_rec_snap_bytes),
            );
            let rem_h = host_per_rank - host_snaps * prefix_rec_snap_bytes;
            host_kv_pages = rem_h / prefix_kv_page_bytes;
        }
    }

    let max_logical_pages = (max_pos + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
    let active_fixed = num_slots * (gdn_per_slot + fixed_ring_per_slot + max_logical_pages * 4 + 4096)
        + MAX_EXCHANGE_TOKENS * max_logical_pages * 4 * 4
        + total_kv_layers * 4096
        + 8 * MIB;

    let gpu_snaps_override = req
        .model_options
        .get("gpu_snapshots")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    let host_stage_gpu_bytes = if host_kv_pages > 0 {
        64 * prefix_kv_page_bytes + 4096
    } else {
        0
    };
    let mut gpu_snaps = 0u64;
    let mut gpu_snap_reserved = 0u64;
    if req.enable_prefix_cache
        && gpu_kv_budget > (active_fixed + host_stage_gpu_bytes + prefix_rec_snap_bytes + 2 * MIB)
    {
        let spare_for_snaps = gpu_kv_budget - active_fixed - host_stage_gpu_bytes - 2 * MIB;
        let max_fit_snaps = spare_for_snaps / prefix_rec_snap_bytes;
        gpu_snaps = if gpu_snaps_override > 0 {
            gpu_snaps_override.min(max_fit_snaps)
        } else {
            1u64.max(
                8u64.min(max_fit_snaps)
                    .min((spare_for_snaps / 16) / prefix_rec_snap_bytes),
            )
        };
        gpu_snap_reserved = gpu_snaps * prefix_rec_snap_bytes + host_stage_gpu_bytes + 2 * MIB;
    }

    if gpu_kv_budget <= active_fixed + gpu_snap_reserved + 16 * shared_kv_bytes_per_page {
        return Some(err_plan(format!(
            "Available GPU KV budget ({:.2} GiB/GPU) cannot hold per-slot GDN states for \
             max_batch_size={num_slots} ({:.2} GiB) + minimum 256-token KV pool.",
            gpu_kv_budget as f64 / GIB as f64,
            (active_fixed + gpu_snap_reserved) as f64 / GIB as f64,
        )));
    }

    let avail_for_kv_pages = gpu_kv_budget - active_fixed - gpu_snap_reserved;
    let total_gpu_kv_pages = avail_for_kv_pages / shared_kv_bytes_per_page;
    let max_supported_tokens = max_pos.min(((total_gpu_kv_pages * KV_PAGE_SIZE) / 256) * 256);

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
            let req_kv_bytes = req_pages * shared_kv_bytes_per_page;
            let needed_gib = (max_fixed
                + runtime_headroom
                + active_fixed
                + gpu_snap_reserved
                + req_kv_bytes) as f64
                / GIB as f64;
            return Some(err_plan(format!(
                "Requested max_seq_len={requested} requires {req_pages} KV pages ({:.2} GiB/GPU), \
                 exceeding unified GPU KV pool ({total_gpu_kv_pages} pages / {:.2} GiB/GPU). \
                 Max supported: {max_supported_tokens} tokens (or raise --max-vram >= {needed_gib:.2} GiB).",
                req_kv_bytes as f64 / GIB as f64,
                avail_for_kv_pages as f64 / GIB as f64,
            )));
        }
        requested
    } else {
        max_supported_tokens
    };

    let gpu_kv_pool_bytes =
        active_fixed + total_gpu_kv_pages * shared_kv_bytes_per_page + gpu_snap_reserved;
    let host_kv_pool_bytes = (world as u64)
        * (host_snaps * prefix_rec_snap_bytes + host_kv_pages * prefix_kv_page_bytes);

    Some(json!({
        "ok": true,
        "model_type": "qwen4_moe",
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
        "gpu_kv_pool_bytes_per_rank": gpu_kv_pool_bytes,
        "gpu_total_kv_pages": total_gpu_kv_pages,
        "gpu_total_kv_tokens": total_gpu_kv_pages * KV_PAGE_SIZE,
        "gpu_prefix_snapshots": gpu_snaps,
        "host_avail_bytes": req.host_avail_bytes,
        "host_kv_pool_bytes_total": host_kv_pool_bytes,
        "host_prefix_snapshots": host_snaps,
        "host_prefix_kv_pages": host_kv_pages,
        "host_prefix_kv_tokens": host_kv_pages * KV_PAGE_SIZE,
        "host_ple_table_bytes": (20.48 * GIB as f64) as u64,
        "bytes_per_kv_page": shared_kv_bytes_per_page,
        "bytes_per_prefix_snapshot": prefix_rec_snap_bytes,
    }))
}
