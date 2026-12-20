#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "edgeng/spi/types.h"

namespace edgeng::models::qwen4_moe {

enum class LayerType : uint8_t {
  LinearAttention = 0, // Gated DeltaNet (GDN)
  FullAttention = 1,   // GQA + Sparse Indexer + Sigmoid Gate
};

struct Qwen4Config {
  // Core text transformer dimensions.
  int32_t vocab_size = 248320;
  int32_t hidden_size = 2048;
  int32_t num_hidden_layers = 40;
  int32_t hc_count = 4;
  int32_t hc_lowrank = 256;
  float rms_norm_eps = 1e-6f;
  int32_t bos_token_id = 248044;
  int32_t eos_token_id = 248044;
  int32_t image_token_id = 248056;
  int32_t vision_start_token_id = 248053;
  int32_t vision_end_token_id = 248054;
  int32_t max_position_embeddings = 1048576;

  // Per-layer schedule.
  std::vector<LayerType> layer_types;
  std::vector<int32_t> ple_layer_ids = {2}; // 1-based in config -> layer_idx=1

  // Full Attention (QSA) parameters.
  int32_t num_attention_heads = 16;
  int32_t num_key_value_heads = 2;
  int32_t head_dim = 256;
  float partial_rotary_factor = 0.25f;
  float rope_theta = 10000000.0f;
  std::array<int32_t, 3> mrope_section = {11, 11, 10};
  int32_t indexer_n_heads = 4;
  int32_t indexer_kv_heads = 1;
  int32_t indexer_head_dim = 128;
  int32_t indexer_compress_ratio = 4;
  int32_t indexer_budget = 2048;

  // Linear Attention (GDN) parameters.
  int32_t linear_num_key_heads = 16;
  int32_t linear_num_value_heads = 32;
  int32_t linear_key_head_dim = 128;
  int32_t linear_value_head_dim = 128;
  int32_t linear_conv_kernel_dim = 4;
  bool output_gate_sigmoid = true; // Qwen4 output_gate_type == "sigmoid"

  // MoE parameters.
  int32_t num_experts = 256;
  int32_t num_experts_per_tok = 8;
  int32_t moe_intermediate_size = 512;
  int32_t shared_expert_intermediate_size = 512;
  bool norm_topk_prob = true;

  // PLE (N-gram Per-Layer Embedding) parameters.
  int32_t ple_embed_dim = 2048;
  int32_t ple_conv_kernel_size = 4;
  int32_t ngram_size = 3;
  int32_t heads_per_ngram = 8;
  int32_t split_ngram_parts = 128;

  // MTP parameters.
  int32_t mtp_num_hidden_layers = 1;

  bool is_ple_layer(int32_t layer_idx) const {
    for (int32_t id1 : ple_layer_ids) {
      if (id1 - 1 == layer_idx)
        return true;
    }
    return false;
  }

  int32_t rotary_dim() const {
    return static_cast<int32_t>(head_dim * partial_rotary_factor);
  }
  int32_t hc_hidden_size() const { return hc_count * hidden_size; }
  int32_t ple_conv_state_len() const {
    return (ple_conv_kernel_size - 1) * ngram_size; // (4 - 1) * 3 = 9
  }
};

Status load_qwen4_config(const std::string &model_dir, Qwen4Config &out);

} // namespace edgeng::models::qwen4_moe
