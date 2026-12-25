//! `Qwen35ModelCodec` and `Qwen35ModelPlugin` implementing EdgeNG's Codec SPI.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use clap::{Arg, ArgAction, ArgMatches, Command};
use edgeng_serve::codec::{MemoryPlanRequest, ModelCodec, ModelCodecPlugin, StreamParser};
use edgeng_serve::ir::{CanonicalRequest, CanonicalTool, EncodedPrompt};
use serde_json::Value;

use crate::chat_encoder::Qwen35ChatEncoder;
use crate::image_processor::QwenImageProcessor;
use crate::memory_plan;
use crate::stream_parser::QwenStreamParser;
use crate::tokenizer::QwenTokenizer;

/// Complete Qwen3.5 dense codec plugin (HF/tiktoken BPE + 27L ViT preprocessing + XML tools).
pub struct Qwen35ModelCodec {
    tokenizer: Arc<QwenTokenizer>,
    image_processor: Arc<QwenImageProcessor>,
    encoder: Qwen35ChatEncoder,
    default_top_p: f32,
    default_top_k: i32,
}

impl Qwen35ModelCodec {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let tokenizer = Arc::new(QwenTokenizer::load(model_dir)?);
        let image_processor = Arc::new(QwenImageProcessor::load(model_dir, 6400)?);
        let encoder = Qwen35ChatEncoder::new(
            Arc::clone(&tokenizer),
            Some(Arc::clone(&image_processor)),
            256,
        );

        let mut default_top_p = 0.95f32;
        let mut default_top_k = 20i32;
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

    pub fn tokenizer(&self) -> &QwenTokenizer {
        &self.tokenizer
    }

    pub fn image_processor(&self) -> &QwenImageProcessor {
        &self.image_processor
    }

    pub fn encoder(&self) -> &Qwen35ChatEncoder {
        &self.encoder
    }
}

impl ModelCodec for Qwen35ModelCodec {
    fn model_type(&self) -> &str {
        "qwen3_5"
    }

    fn encode_request(&self, req: &CanonicalRequest) -> Result<EncodedPrompt> {
        self.encoder.encode(req)
    }

    fn create_stream_parser(
        &self,
        tools: &[CanonicalTool],
        initial_in_thinking: bool,
    ) -> Box<dyn StreamParser> {
        Box::new(QwenStreamParser::new(
            Arc::clone(&self.tokenizer),
            tools,
            initial_in_thinking,
        ))
    }

    fn default_sampling_params(&self) -> (f32, i32) {
        (self.default_top_p, self.default_top_k)
    }
}

/// Static plugin descriptor for `qwen3_5`.
pub struct Qwen35ModelPlugin;

impl ModelCodecPlugin for Qwen35ModelPlugin {
    fn model_type(&self) -> &'static str {
        "qwen3_5"
    }

    fn register_cli_args(&self, cmd: Command, help_heading: String) -> Command {
        cmd.arg(
            Arg::new("qwen3_5_fp32_gdn_verify")
                .long("qwen3-5-fp32-gdn-verify")
                .action(ArgAction::SetTrue)
                .help_heading(help_heading.clone())
                .help("Force FP32 GDN recurrence during MTP verification steps"),
        )
        .arg(
            Arg::new("qwen3_5_force_host_shm")
                .long("qwen3-5-force-host-shm")
                .action(ArgAction::SetTrue)
                .help_heading(help_heading.clone())
                .help("Force Host SHM fallback instead of PCIe P2P communicator"),
        )
        .arg(
            Arg::new("qwen3_5_gpu_snapshots")
                .long("qwen3-5-gpu-snapshots")
                .default_value("0")
                .value_parser(clap::value_parser!(i32))
                .help_heading(help_heading)
                .help("Override GPU prefix GDN snapshot count (0 = auto-size, default up to 4)"),
        )
    }

    fn extract_model_options(&self, matches: &ArgMatches) -> Result<HashMap<String, String>> {
        let mut opts = HashMap::new();
        if matches
            .try_get_one::<bool>("qwen3_5_fp32_gdn_verify")
            .ok()
            .flatten()
            .copied()
            .unwrap_or(false)
        {
            opts.insert("force_fp32_gdn_verify".to_string(), "true".to_string());
        }
        if matches
            .try_get_one::<bool>("qwen3_5_force_host_shm")
            .ok()
            .flatten()
            .copied()
            .unwrap_or(false)
        {
            opts.insert("force_host_shm".to_string(), "true".to_string());
        }
        let gpu_snapshots = matches
            .try_get_one::<i32>("qwen3_5_gpu_snapshots")
            .ok()
            .flatten()
            .copied()
            .unwrap_or(0);
        if gpu_snapshots > 0 {
            opts.insert("gpu_snapshots".to_string(), gpu_snapshots.to_string());
        }
        Ok(opts)
    }

    fn default_mtp_k(&self, _model_options: &HashMap<String, String>) -> i32 {
        3
    }

    fn estimate_memory_plan(&self, req: &MemoryPlanRequest) -> Option<Value> {
        memory_plan::estimate_memory_plan(req)
    }

    fn load_codec(&self, model_dir: &Path) -> Result<Arc<dyn ModelCodec>> {
        Ok(Arc::new(Qwen35ModelCodec::load(model_dir)?))
    }
}
