#include "edgeng/models/qwen3_5/config.h"

#include <filesystem>

#include "edgeng/io/safetensors.h"

namespace edgeng::models::qwen3_5 {

Status load_qwen3_5_config(const std::string &model_dir, Qwen35Config &out) {
  namespace fs = std::filesystem;
  const fs::path cfg_path = fs::path(model_dir) / "config.json";
  JsonValue root;
  EDGENG_TRY(parse_json_file(cfg_path.string(), root));

  out = Qwen35Config{};
  if (const JsonValue *v = root.get("image_token_id")) {
    out.image_token_id = static_cast<int32_t>(v->as_int(out.image_token_id));
  }
  if (const JsonValue *v = root.get("vision_start_token_id")) {
    out.vision_start_token_id =
        static_cast<int32_t>(v->as_int(out.vision_start_token_id));
  }
  if (const JsonValue *v = root.get("vision_end_token_id")) {
    out.vision_end_token_id =
        static_cast<int32_t>(v->as_int(out.vision_end_token_id));
  }
  if (const JsonValue *v = root.get("tie_word_embeddings")) {
    out.tie_word_embeddings = v->as_bool(out.tie_word_embeddings);
  }

  const JsonValue *tc = root.get("text_config");
  if (!tc || !tc->is_object()) {
    tc = &root;
  }

  auto get_i32 = [&](const char *k, int32_t def) {
    const JsonValue *v = tc->get(k);
    return (v && v->is_number()) ? static_cast<int32_t>(v->as_int(def)) : def;
  };
  auto get_f32 = [&](const char *k, float def) {
    const JsonValue *v = tc->get(k);
    return (v && v->is_number()) ? static_cast<float>(v->as_double(def)) : def;
  };
  auto get_bool = [&](const char *k, bool def) {
    const JsonValue *v = tc->get(k);
    return (v && v->is_bool()) ? v->as_bool(def) : def;
  };

  out.vocab_size = get_i32("vocab_size", out.vocab_size);
  out.hidden_size = get_i32("hidden_size", out.hidden_size);
  out.intermediate_size = get_i32("intermediate_size", out.intermediate_size);
  out.num_hidden_layers = get_i32("num_hidden_layers", out.num_hidden_layers);
  out.full_attention_interval =
      get_i32("full_attention_interval", out.full_attention_interval);
  out.max_position_embeddings =
      get_i32("max_position_embeddings", out.max_position_embeddings);

  out.num_attention_heads =
      get_i32("num_attention_heads", out.num_attention_heads);
  out.num_key_value_heads =
      get_i32("num_key_value_heads", out.num_key_value_heads);
  out.head_dim = get_i32("head_dim", out.head_dim);
  out.attn_output_gate = get_bool("attn_output_gate", out.attn_output_gate);
  out.partial_rotary_factor =
      get_f32("partial_rotary_factor", out.partial_rotary_factor);
  out.rope_theta = get_f32("rope_theta", out.rope_theta);

  if (const JsonValue *rp = tc->get("rope_parameters"); rp && rp->is_object()) {
    if (const JsonValue *v = rp->get("rope_theta"); v && v->is_number()) {
      out.rope_theta = static_cast<float>(v->as_double(out.rope_theta));
    }
    if (const JsonValue *v = rp->get("partial_rotary_factor");
        v && v->is_number()) {
      out.partial_rotary_factor =
          static_cast<float>(v->as_double(out.partial_rotary_factor));
    }
    if (const JsonValue *v = rp->get("mrope_interleaved"); v && v->is_bool()) {
      out.mrope_interleaved = v->as_bool(out.mrope_interleaved);
    }
    if (const JsonValue *ms = rp->get("mrope_section");
        ms && ms->is_array() && ms->arr_val.size() == 3) {
      for (int i = 0; i < 3; ++i) {
        out.mrope_section[i] = static_cast<int32_t>(ms->arr_val[i].as_int(10));
      }
    }
  }

  out.linear_conv_kernel_dim =
      get_i32("linear_conv_kernel_dim", out.linear_conv_kernel_dim);
  out.linear_key_head_dim =
      get_i32("linear_key_head_dim", out.linear_key_head_dim);
  out.linear_value_head_dim =
      get_i32("linear_value_head_dim", out.linear_value_head_dim);
  out.linear_num_key_heads =
      get_i32("linear_num_key_heads", out.linear_num_key_heads);
  out.linear_num_value_heads =
      get_i32("linear_num_value_heads", out.linear_num_value_heads);

  if (const JsonValue *og = tc->get("output_gate_type");
      og && og->is_string()) {
    out.output_gate_sigmoid = (og->str_val == "sigmoid");
  }

  out.rms_norm_eps = get_f32("rms_norm_eps", out.rms_norm_eps);
  out.bos_token_id = get_i32("bos_token_id", out.bos_token_id);
  out.eos_token_id = get_i32("eos_token_id", out.eos_token_id);
  out.tie_word_embeddings =
      get_bool("tie_word_embeddings", out.tie_word_embeddings);
  out.mtp_num_hidden_layers =
      get_i32("mtp_num_hidden_layers", out.mtp_num_hidden_layers);

  out.layer_types.clear();
  if (const JsonValue *lt = tc->get("layer_types");
      lt && lt->is_array() && !lt->arr_val.empty()) {
    out.layer_types.reserve(lt->arr_val.size());
    for (const auto &item : lt->arr_val) {
      if (item.str_val == "full_attention") {
        out.layer_types.push_back(LayerType::FullAttention);
      } else {
        out.layer_types.push_back(LayerType::LinearAttention);
      }
    }
  } else {
    out.layer_types.resize(static_cast<size_t>(out.num_hidden_layers));
    for (int32_t l = 0; l < out.num_hidden_layers; ++l) {
      const bool is_full = (out.full_attention_interval > 0) &&
                           (((l + 1) % out.full_attention_interval) == 0);
      out.layer_types[static_cast<size_t>(l)] =
          is_full ? LayerType::FullAttention : LayerType::LinearAttention;
    }
  }

  if (static_cast<int32_t>(out.layer_types.size()) != out.num_hidden_layers) {
    return Status::error(-1, "layer_types length != num_hidden_layers");
  }
  return Status::ok();
}

} // namespace edgeng::models::qwen3_5
