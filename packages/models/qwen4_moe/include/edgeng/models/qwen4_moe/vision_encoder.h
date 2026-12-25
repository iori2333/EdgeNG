#pragma once

// One-way Qwen-family sharing: `qwen4_moe` imports the single canonical 27L
// Qwen Vision Transformer implementation from `packages/models/qwen3_5/`.
#include "edgeng/models/qwen3_5/vision_encoder.h"

namespace edgeng::models::qwen4_moe {

using Qwen4VisionConfig = edgeng::models::qwen3_5::QwenVisionConfig;
using Qwen4VisionStageSpec = edgeng::models::qwen3_5::QwenVisionStageSpec;
using Qwen4VisionEncoder = edgeng::models::qwen3_5::QwenVisionEncoder;

inline Status load_qwen4_vision_config(const std::string &model_dir,
                                       Qwen4VisionConfig &out) {
  out.out_hidden_size = 2048;
  return edgeng::models::qwen3_5::load_qwen_vision_config(model_dir, out);
}

} // namespace edgeng::models::qwen4_moe
