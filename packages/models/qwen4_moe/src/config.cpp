#include "edgeng/models/qwen4_moe/config.h"

#include <filesystem>

#include "edgeng/io/safetensors.h"

namespace edgeng::models::qwen4_moe {

Status load_qwen4_config(const std::string &model_dir, Qwen4Config &out) {
  namespace fs = std::filesystem;
  const fs::path cfg_path = fs::path(model_dir) / "config.json";
  JsonValue root;
  auto st = parse_json_file(cfg_path.string(), root);
  if (!st.is_ok()) {
    return st;
  }

  out = Qwen4Config{};
  if (const JsonValue *v = root.get("image_token_id"))
    out.image_token_id = static_cast<int32_t>(v->as_int(out.image_token_id));
  if (const JsonValue *v = root.get("vision_start_token_id"))
    out.vision_start_token_id =
        static_cast<int32_t>(v->as_int(out.vision_start_token_id));
  if (const JsonValue *v = root.get("vision_end_token_id"))
    out.vision_end_token_id =
        static_cast<int32_t>(v->as_int(out.vision_end_token_id));

  const JsonValue *tc = root.get("text_config");
  if (!tc || !tc->is_object()) {
    tc = &root;
  }

  auto get_i32 = [&](const char *key, int32_t &dst) {
    if (const JsonValue *v = tc->get(key)) {
      if (v->is_number())
        dst = static_cast<int32_t>(v->as_int(dst));
    }
  };
  auto get_f32 = [&](const char *key, float &dst) {
    if (const JsonValue *v = tc->get(key)) {
      if (v->is_number())
        dst = static_cast<float>(v->as_double(dst));
    }
  };

  get_i32("vocab_size", out.vocab_size);
  get_i32("hidden_size", out.hidden_size);
  get_i32("num_hidden_layers", out.num_hidden_layers);
  get_i32("hc_count", out.hc_count);
  get_i32("hc_lowrank", out.hc_lowrank);
  get_f32("rms_norm_eps", out.rms_norm_eps);
  get_i32("bos_token_id", out.bos_token_id);
  get_i32("eos_token_id", out.eos_token_id);
  get_i32("max_position_embeddings", out.max_position_embeddings);

  get_i32("num_attention_heads", out.num_attention_heads);
  get_i32("num_key_value_heads", out.num_key_value_heads);
  get_i32("head_dim", out.head_dim);
  get_f32("partial_rotary_factor", out.partial_rotary_factor);
  get_i32("indexer_n_heads", out.indexer_n_heads);
  get_i32("indexer_kv_heads", out.indexer_kv_heads);
  get_i32("indexer_head_dim", out.indexer_head_dim);
  get_i32("indexer_compress_ratio", out.indexer_compress_ratio);
  get_i32("indexer_budget", out.indexer_budget);

  get_i32("linear_num_key_heads", out.linear_num_key_heads);
  get_i32("linear_num_value_heads", out.linear_num_value_heads);
  get_i32("linear_key_head_dim", out.linear_key_head_dim);
  get_i32("linear_value_head_dim", out.linear_value_head_dim);
  get_i32("linear_conv_kernel_dim", out.linear_conv_kernel_dim);

  get_i32("num_experts", out.num_experts);
  get_i32("num_experts_per_tok", out.num_experts_per_tok);
  get_i32("moe_intermediate_size", out.moe_intermediate_size);
  get_i32("shared_expert_intermediate_size",
          out.shared_expert_intermediate_size);

  get_i32("ple_embed_dim", out.ple_embed_dim);
  get_i32("ple_conv_kernel_size", out.ple_conv_kernel_size);
  get_i32("ngram_size", out.ngram_size);
  get_i32("heads_per_ngram", out.heads_per_ngram);
  get_i32("split_ngram_parts", out.split_ngram_parts);
  get_i32("mtp_num_hidden_layers", out.mtp_num_hidden_layers);

  if (const JsonValue *v = tc->get("norm_topk_prob")) {
    if (v->is_bool())
      out.norm_topk_prob = v->as_bool();
  }
  if (const JsonValue *v = tc->get("output_gate_type")) {
    if (v->is_string())
      out.output_gate_sigmoid = (v->as_string() == "sigmoid");
  }

  if (const JsonValue *rp = tc->get("rope_parameters")) {
    if (const JsonValue *th = rp->get("rope_theta"))
      out.rope_theta = static_cast<float>(th->as_double(out.rope_theta));
    if (const JsonValue *pf = rp->get("partial_rotary_factor"))
      out.partial_rotary_factor =
          static_cast<float>(pf->as_double(out.partial_rotary_factor));
    if (const JsonValue *ms = rp->get("mrope_section")) {
      if (ms->is_array() && ms->arr_val.size() == 3) {
        for (int i = 0; i < 3; ++i) {
          out.mrope_section[static_cast<size_t>(i)] = static_cast<int32_t>(
              ms->arr_val[static_cast<size_t>(i)].as_int());
        }
      }
    }
  }

  out.layer_types.clear();
  if (const JsonValue *lt = tc->get("layer_types")) {
    if (lt->is_array()) {
      out.layer_types.reserve(lt->arr_val.size());
      for (const auto &e : lt->arr_val) {
        const std::string &s = e.as_string();
        if (s == "full_attention" || s == "indexed_attention") {
          out.layer_types.push_back(LayerType::FullAttention);
        } else {
          out.layer_types.push_back(LayerType::LinearAttention);
        }
      }
    }
  }
  if (static_cast<int32_t>(out.layer_types.size()) != out.num_hidden_layers) {
    out.layer_types.resize(static_cast<size_t>(out.num_hidden_layers));
    for (int32_t l = 0; l < out.num_hidden_layers; ++l) {
      out.layer_types[static_cast<size_t>(l)] =
          ((l + 1) % 4 == 0) ? LayerType::FullAttention
                             : LayerType::LinearAttention;
    }
  }

  if (const JsonValue *pl = tc->get("ple_layer_ids")) {
    if (pl->is_array()) {
      out.ple_layer_ids.clear();
      for (const auto &e : pl->arr_val) {
        out.ple_layer_ids.push_back(static_cast<int32_t>(e.as_int()));
      }
    }
  }

  return Status::ok();
}

} // namespace edgeng::models::qwen4_moe
