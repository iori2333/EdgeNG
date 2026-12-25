#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "edgeng/spi/types.h"

namespace edgeng::models::qwen3_5 {

enum class LayerType : uint8_t {
  LinearAttention = 0, // Gated DeltaNet (GDN)
  FullAttention = 1,   // Dense GQA + optional sigmoid output gate + MRoPE
};

struct Qwen35Config {
  int32_t vocab_size = 248320;
  int32_t hidden_size = 5120;
  int32_t intermediate_size = 17408;
  int32_t num_hidden_layers = 64;
  int32_t full_attention_interval = 4;
  int32_t max_position_embeddings = 262144;

  // Full Attention (Dense GQA)
  int32_t num_attention_heads = 24;
  int32_t num_key_value_heads = 4;
  int32_t head_dim = 256;
  bool attn_output_gate = true;
  float partial_rotary_factor = 0.25f;
  float rope_theta = 10000000.0f;
  std::array<int32_t, 3> mrope_section = {11, 11, 10};
  bool mrope_interleaved = true;

  // Linear Attention (GDN)
  int32_t linear_conv_kernel_dim = 4;
  int32_t linear_key_head_dim = 128;
  int32_t linear_value_head_dim = 128;
  int32_t linear_num_key_heads = 16;
  int32_t linear_num_value_heads = 48;
  bool output_gate_sigmoid = false; // "swish" (SiLU) default in Qwen3.5

  // Norms & Special Tokens
  float rms_norm_eps = 1e-6f;
  float rms_weight_offset = 1.0f; // 0-centered (1 + w) RMSNorm
  int32_t bos_token_id = 248044;
  int32_t eos_token_id = 248044;
  int32_t image_token_id = 248056;
  int32_t vision_start_token_id = 248053;
  int32_t vision_end_token_id = 248054;
  bool tie_word_embeddings = false;

  // Built-in MTP
  int32_t mtp_num_hidden_layers = 1;

  // Per-layer types
  std::vector<LayerType> layer_types;

  int32_t rotary_dim() const {
    return static_cast<int32_t>(head_dim * partial_rotary_factor);
  }

  int32_t num_gdn_layers() const {
    int32_t c = 0;
    for (auto t : layer_types) {
      if (t == LayerType::LinearAttention)
        ++c;
    }
    return c;
  }

  int32_t num_full_attn_layers() const {
    int32_t c = 0;
    for (auto t : layer_types) {
      if (t == LayerType::FullAttention)
        ++c;
    }
    return c;
  }
};

// Loads Qwen35Config from `<model_dir>/config.json`.
Status load_qwen3_5_config(const std::string &model_dir, Qwen35Config &out);

} // namespace edgeng::models::qwen3_5
