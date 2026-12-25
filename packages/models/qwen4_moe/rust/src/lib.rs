//! Qwen4-MoE codec plugin crate for EdgeNG serving.
//!
//! Imports the canonical Qwen-family `tokenizer`, `stream_parser`, and
//! `image_processor` one-way from `edgeng-model-qwen3_5` (pure Rust, zero
//! C++/CUDA coupling).

pub mod chat_encoder;
pub mod codec;
pub mod memory_plan;

pub mod tokenizer {
    pub use edgeng_model_qwen3_5::tokenizer::{
        IncrementalUtf8Decoder, QwenTokenizer as Qwen4Tokenizer, QWEN_PAT_STR as QWEN4_PAT_STR,
        ENDOFTEXT_ID, IMAGE_PAD_ID, IM_END_ID, IM_START_ID, THINK_CLOSE_ID, THINK_OPEN_ID,
        TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID, VIDEO_PAD_ID, VISION_END_ID, VISION_START_ID,
    };
}

pub mod stream_parser {
    pub use edgeng_model_qwen3_5::stream_parser::QwenStreamParser as Qwen4StreamParser;
}

pub mod image_processor {
    pub use edgeng_model_qwen3_5::image_processor::{
        float32_to_bf16_u16, smart_resize, QwenImageProcessor as Qwen4ImageProcessor,
    };
}

use std::sync::Arc;

pub use codec::{Qwen4ModelCodec, Qwen4ModelPlugin};

/// Register the `qwen4_moe` codec plugin with `edgeng-serve`'s global registry.
pub fn register() {
    edgeng_serve::codec::register_codec_plugin(Arc::new(Qwen4ModelPlugin));
}
