//! `Qwen4ModelCodec` and `Qwen4ModelPlugin` implementing EdgeNG's Codec SPI.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use clap::{Arg, ArgAction, ArgMatches, Command};
use edgeng_serve::codec::{MemoryPlanRequest, ModelCodec, ModelCodecPlugin, StreamParser};
use edgeng_serve::hf::{resolve_model_source, HfResolveMode, HfResolveOptions};
use edgeng_serve::ir::{CanonicalRequest, CanonicalTool, EncodedPrompt};
use serde_json::Value;

use crate::chat_encoder::Qwen4ChatEncoder;
use crate::image_processor::Qwen4ImageProcessor;
use crate::memory_plan;
use crate::stream_parser::Qwen4StreamParser;
use crate::tokenizer::Qwen4Tokenizer;

/// Complete Qwen4-MoE codec plugin (tiktoken + 27L ViT preprocessing + XML tools).
pub struct Qwen4ModelCodec {
    tokenizer: Arc<Qwen4Tokenizer>,
    image_processor: Arc<Qwen4ImageProcessor>,
    encoder: Qwen4ChatEncoder,
    default_top_p: f32,
    default_top_k: i32,
}

impl Qwen4ModelCodec {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let tokenizer = Arc::new(Qwen4Tokenizer::load(model_dir)?);
        let image_processor = Arc::new(Qwen4ImageProcessor::load(model_dir, 6400)?);
        let encoder = Qwen4ChatEncoder::new(
            Arc::clone(&tokenizer),
            Some(Arc::clone(&image_processor)),
            256,
        );

        let mut default_top_p = 1.0f32;
        let mut default_top_k = 0i32;
        let gen_cfg_path = model_dir.join("generation_config.json");
        if gen_cfg_path.is_file() {
            if let Ok(text) = std::fs::read_to_string(&gen_cfg_path) {
                if let Ok(gcfg) = serde_json::from_str::<Value>(&text) {
                    if let Some(p) = gcfg.get("top_p").and_then(Value::as_f64) {
                        default_top_p = p as f32;
                    }
                    if let Some(k) = gcfg.get("top_k").and_then(Value::as_i64) {
                        default_top_k = k as i32;
                    }
                }
            }
        }

        Ok(Self {
            tokenizer,
            image_processor,
            encoder,
            default_top_p,
            default_top_k,
        })
    }

    pub fn tokenizer(&self) -> &Qwen4Tokenizer {
        &self.tokenizer
    }

    pub fn image_processor(&self) -> &Qwen4ImageProcessor {
        &self.image_processor
    }

    pub fn encoder(&self) -> &Qwen4ChatEncoder {
        &self.encoder
    }
}

impl ModelCodec for Qwen4ModelCodec {
    fn model_type(&self) -> &str {
        "qwen4_moe"
    }

    fn encode_request(&self, req: &CanonicalRequest) -> Result<EncodedPrompt> {
        self.encoder.encode(req)
    }

    fn create_stream_parser(
        &self,
        tools: &[CanonicalTool],
        initial_in_thinking: bool,
    ) -> Box<dyn StreamParser> {
        Box::new(Qwen4StreamParser::new(
            Arc::clone(&self.tokenizer),
            tools,
            initial_in_thinking,
        ))
    }

    fn default_sampling_params(&self) -> (f32, i32) {
        (self.default_top_p, self.default_top_k)
    }
}

/// Static plugin descriptor for `qwen4_moe`.
pub struct Qwen4ModelPlugin;

impl ModelCodecPlugin for Qwen4ModelPlugin {
    fn model_type(&self) -> &'static str {
        "qwen4_moe"
    }

    fn register_cli_args(&self, cmd: Command, help_heading: String) -> Command {
        cmd.arg(
            Arg::new("qwen4_no_prefault")
                .long("qwen4-no-prefault")
                .action(ArgAction::SetTrue)
                .help_heading(help_heading.clone())
                .help("Skip prefaulting the 20.5 GiB Host PLE table into RAM at startup"),
        )
        .arg(
            Arg::new("qwen4_fp32_gdn_verify")
                .long("qwen4-fp32-gdn-verify")
                .action(ArgAction::SetTrue)
                .help_heading(help_heading.clone())
                .help("Force FP32 GDN recurrence during MTP verification steps"),
        )
        .arg(
            Arg::new("qwen4_force_host_shm")
                .long("qwen4-force-host-shm")
                .action(ArgAction::SetTrue)
                .help_heading(help_heading.clone())
                .help("Force Host SHM fallback instead of PCIe P2P communicator"),
        )
        .arg(
            Arg::new("qwen4_mtp_pos_offset")
                .long("qwen4-mtp-pos-offset")
                .default_value("0")
                .value_parser(clap::value_parser!(i32))
                .help_heading(help_heading.clone())
                .help("RoPE position offset applied to the MTP speculative layer (default: 0)"),
        )
        .arg(
            Arg::new("qwen4_gpu_snapshots")
                .long("qwen4-gpu-snapshots")
                .default_value("0")
                .value_parser(clap::value_parser!(i32))
                .help_heading(help_heading.clone())
                .help("Override GPU prefix GDN snapshot count (0 = auto-size, default up to 8)"),
        )
        .arg(
            Arg::new("draft_model_dir")
                .long("draft-model-dir")
                .default_value("")
                .help_heading(help_heading.clone())
                .help(
                    "Local directory or Hugging Face repo ID for DFlash2 draft model \
                     (enables block-diffusion drafting)",
                ),
        )
        .arg(
            Arg::new("qwen4_dflash_bf16")
                .long("qwen4-dflash-bf16")
                .action(ArgAction::SetTrue)
                .help_heading(help_heading.clone())
                .help("Use BF16 cuBLAS instead of W8A8 INT8 for DFlash2 draft backbone"),
        )
        .arg(
            Arg::new("qwen4_dflash_w8a8_head")
                .long("qwen4-dflash-w8a8-head")
                .action(ArgAction::SetTrue)
                .help_heading(help_heading)
                .help("Use W8A8 instead of INT4-G64 LMHead for DFlash2 draft logits"),
        )
    }

    fn extract_model_options(&self, matches: &ArgMatches) -> Result<HashMap<String, String>> {
        let mut opts = HashMap::new();
        if matches.try_get_one::<bool>("qwen4_no_prefault").ok().flatten().copied().unwrap_or(false) {
            opts.insert("prefault_host_tables".to_string(), "false".to_string());
        }
        if matches.try_get_one::<bool>("qwen4_fp32_gdn_verify").ok().flatten().copied().unwrap_or(false) {
            opts.insert("force_fp32_gdn_verify".to_string(), "true".to_string());
        }
        if matches.try_get_one::<bool>("qwen4_force_host_shm").ok().flatten().copied().unwrap_or(false) {
            opts.insert("force_host_shm".to_string(), "true".to_string());
        }
        let mtp_pos_offset = matches
            .try_get_one::<i32>("qwen4_mtp_pos_offset")
            .ok()
            .flatten()
            .copied()
            .unwrap_or(0);
        if mtp_pos_offset != 0 {
            opts.insert("mtp_pos_offset".to_string(), mtp_pos_offset.to_string());
        }
        let gpu_snapshots = matches
            .try_get_one::<i32>("qwen4_gpu_snapshots")
            .ok()
            .flatten()
            .copied()
            .unwrap_or(0);
        if gpu_snapshots > 0 {
            opts.insert("gpu_snapshots".to_string(), gpu_snapshots.to_string());
        }
        let draft_dir = matches
            .try_get_one::<String>("draft_model_dir")
            .ok()
            .flatten()
            .map(|s| s.trim())
            .unwrap_or("");
        if !draft_dir.is_empty() {
            let val = if Path::new(draft_dir).exists() {
                std::fs::canonicalize(draft_dir)
                    .unwrap_or_else(|_| PathBuf::from(draft_dir))
                    .to_string_lossy()
                    .into_owned()
            } else {
                draft_dir.to_string()
            };
            opts.insert("draft_model_dir".to_string(), val);
        }
        if matches.try_get_one::<bool>("qwen4_dflash_bf16").ok().flatten().copied().unwrap_or(false) {
            opts.insert("dflash_bf16".to_string(), "true".to_string());
        }
        if matches.try_get_one::<bool>("qwen4_dflash_w8a8_head").ok().flatten().copied().unwrap_or(false) {
            opts.insert("dflash_w8a8_head".to_string(), "true".to_string());
        }
        Ok(opts)
    }

    fn resolve_model_options(
        &self,
        model_options: &mut HashMap<String, String>,
        mode: HfResolveMode,
        hf_opts: &HfResolveOptions,
    ) -> Result<()> {
        if let Some(raw_draft) = model_options
            .get("draft_model_dir")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            let resolved = resolve_model_source(&raw_draft, mode, hf_opts)?;
            model_options.insert(
                "draft_model_dir".to_string(),
                resolved.to_string_lossy().into_owned(),
            );
        }
        Ok(())
    }

    fn default_mtp_k(&self, model_options: &HashMap<String, String>) -> i32 {
        let has_draft = model_options
            .get("draft_model_dir")
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false);
        if has_draft { 7 } else { 3 }
    }

    fn estimate_memory_plan(&self, req: &MemoryPlanRequest) -> Option<Value> {
        memory_plan::estimate_memory_plan(req)
    }

    fn load_codec(&self, model_dir: &Path) -> Result<Arc<dyn ModelCodec>> {
        Ok(Arc::new(Qwen4ModelCodec::load(model_dir)?))
    }
}
