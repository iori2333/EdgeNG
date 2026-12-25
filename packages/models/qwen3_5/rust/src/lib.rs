//! Qwen3.5 dense codec plugin crate for EdgeNG serving.
//!
//! Also hosts the single canonical Qwen-family `tokenizer`, `stream_parser`,
//! and `image_processor` modules imported one-way by `edgeng-model-qwen4`.

pub mod chat_encoder;
pub mod codec;
pub mod image_processor;
pub mod memory_plan;
pub mod stream_parser;
pub mod tokenizer;

use std::sync::Arc;

pub use codec::{Qwen35ModelCodec, Qwen35ModelPlugin};

/// Register the `qwen3_5` codec plugin with `edgeng-serve`'s global registry.
pub fn register() {
    edgeng_serve::codec::register_codec_plugin(Arc::new(Qwen35ModelPlugin));
}
