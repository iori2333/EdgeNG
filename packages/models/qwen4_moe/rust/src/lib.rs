//! Qwen4-MoE codec plugin crate for EdgeNG serving.

pub mod chat_encoder;
pub mod codec;
pub mod image_processor;
pub mod memory_plan;
pub mod stream_parser;
pub mod tokenizer;

use std::sync::Arc;

pub use codec::{Qwen4ModelCodec, Qwen4ModelPlugin};

/// Register the `qwen4_moe` codec plugin with `edgeng-serve`'s global registry.
pub fn register() {
    edgeng_serve::codec::register_codec_plugin(Arc::new(Qwen4ModelPlugin));
}
