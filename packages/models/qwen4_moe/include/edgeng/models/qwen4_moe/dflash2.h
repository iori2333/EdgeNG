#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "edgeng/common/cublas_utils.h"
#include "edgeng/common/cuda_utils.h"
#include "edgeng/io/safetensors.h"
#include "edgeng/kernels/sampling.h"
#include "edgeng/memory/arena.h"
#include "edgeng/models/qwen4_moe/arch_ops.h"
#include "edgeng/models/qwen4_moe/qwen4_ops.h"
#include "edgeng/spi/comm.h"
#include "edgeng/spi/types.h"

namespace edgeng::models::qwen4_moe {

struct DFlash2Config {
  int32_t hidden_size = 2048;
  int32_t vocab_size = 248320;
  int32_t num_hidden_layers = 5;
  int32_t intermediate_size = 6144;
  int32_t num_attention_heads = 16;
  int32_t num_key_value_heads = 2;
  int32_t head_dim = 128;
  int32_t sliding_window = 2048;
  int32_t max_position_embeddings = 1048576;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 10000000.0f;

  int32_t block_size = 8;
  int32_t mask_token_id = 248077;
  std::vector<int32_t> target_layer_ids = {19, 23, 27, 31, 35};
  int32_t conv_kernel_size = 2;
  int32_t conv_group_size = 16;
  int32_t selector_rank = 256;
  int32_t selector_top_k = 16;
  float output_multiplier = 1.0f;

  int32_t num_taps() const {
    return static_cast<int32_t>(target_layer_ids.size());
  }

  int32_t tap_index_for_layer(int32_t layer_idx) const {
    for (size_t i = 0; i < target_layer_ids.size(); ++i) {
      if (target_layer_ids[i] + 1 == layer_idx) {
        return static_cast<int32_t>(i);
      }
    }
    return -1;
  }
};

Status load_dflash2_config(const std::string &draft_model_dir,
                           DFlash2Config &out);

// Zero-VRAM pinned Host UVA storage for the two [vocab_size, selector_rank]
// candidate selector codebooks (242.5 MiB Host RAM, shared across both GPUs).
class DFlash2HostCodebooks {
public:
  DFlash2HostCodebooks() = default;
  ~DFlash2HostCodebooks() { release(); }

  DFlash2HostCodebooks(const DFlash2HostCodebooks &) = delete;
  DFlash2HostCodebooks &operator=(const DFlash2HostCodebooks &) = delete;

  Status load(const SafetensorsArchive &archive, const DFlash2Config &cfg);
  void release();

  const __nv_bfloat16 *pred_device_ptr() const { return pred_.device_data(); }
  const __nv_bfloat16 *succ_device_ptr() const { return succ_.device_data(); }
  bool is_loaded() const { return static_cast<bool>(pred_); }

private:
  UvaBuffer<__nv_bfloat16> pred_;
  UvaBuffer<__nv_bfloat16> succ_;
};

template <typename KernelsT> struct DFlash2LinearWeight {
  using LinearWeight = typename KernelsT::LinearWeight;

  int32_t out_features = 0;
  int32_t in_features = 0;
  // Exactly one of `bf16` or `quant` is populated depending on
  // `use_bf16_backbone`.
  __nv_bfloat16 *bf16 = nullptr;
  LinearWeight quant{};
};

template <typename KernelsT> struct DFlash2LayerWeights {
  __nv_bfloat16 *input_layernorm_w = nullptr;          // [H]
  __nv_bfloat16 *post_attention_layernorm_w = nullptr; // [H]
  __nv_bfloat16 *q_norm_w = nullptr;                   // [D]
  __nv_bfloat16 *k_norm_w = nullptr;                   // [D]

  __nv_bfloat16 *attn_conv_base = nullptr; // [2, taps, H]
  DFlash2LinearWeight<KernelsT> attn_conv_proj;
  __nv_bfloat16 *mlp_conv_base = nullptr; // [2, taps, H]
  DFlash2LinearWeight<KernelsT> mlp_conv_proj;

  // TP2-sharded QKV: [q_size_l + 2 * kv_size_l, H]; `kv_proj` is a zero-copy
  // row slice pointing to the trailing `2 * kv_size_l` rows of `qkv_proj`.
  DFlash2LinearWeight<KernelsT> qkv_proj;
  DFlash2LinearWeight<KernelsT> kv_proj;
  DFlash2LinearWeight<KernelsT> o_proj;

  // TP2-sharded SwiGLU MLP: gate_up [2 * I_l, H], down [H, I_l].
  DFlash2LinearWeight<KernelsT> gate_up_proj;
  DFlash2LinearWeight<KernelsT> down_proj;
};

template <typename KernelsT> struct DFlash2RankWeights {
  bool loaded = false;
  bool use_bf16_backbone = false;
  int32_t rank = 0;
  int32_t world_size = 2;
  int32_t h_q_l = 0;
  int32_t h_kv_l = 0;
  int32_t intermediate_l = 0;

  DFlash2LinearWeight<KernelsT> fc;
  __nv_bfloat16 *hidden_norm_w = nullptr;
  __nv_bfloat16 *norm_w = nullptr;
  DFlash2LinearWeight<KernelsT> selector_hidden_proj;
  std::vector<DFlash2LayerWeights<KernelsT>> layers;
};

template <typename KernelsT>
Status load_dflash2_rank_weights(
    const KernelsT &kops, const SafetensorsArchive &archive,
    const DFlash2Config &cfg, int32_t rank, int32_t world_size,
    int32_t device_id, bool use_bf16_backbone, StaticArena &weight_arena,
    DFlash2RankWeights<KernelsT> &out, cudaStream_t stream);

// Returns exact per-slot BF16 ring-buffer KV bytes on one GPU rank.
size_t dflash2_slot_kv_bytes(const DFlash2Config &cfg, int32_t world_size);

// Complete per-GPU runtime state & execution engine for DFlash2.
template <typename KernelsT, typename Qwen4T> struct DFlash2RankRuntime {
  using LinearWeight = typename KernelsT::LinearWeight;
  using QuantAct = typename KernelsT::QuantAct;
  using DraftLmHeadWeights = typename Qwen4T::DraftLmHeadWeights;

  static constexpr int32_t kMaxSlots = 4;
  static constexpr int32_t kMaxDraftTokens = 8;

  KernelsT kops{};
  Qwen4T qops{};

  bool active = false;
  bool use_bf16_backbone = false;
  bool use_lowbit_draft_lm_head = true;
  int32_t device_id = 0;
  int32_t rank = 0;
  int32_t world_size = 2;
  int32_t max_slots = 1;
  int32_t max_chunk_tokens = 512;
  int32_t ring_cap = 2048;

  DFlash2Config cfg;
  DFlash2RankWeights<KernelsT> weights;
  CublasHandle cublas;

  std::vector<__nv_bfloat16 *> slot_kv_rings;
  size_t slot_kv_bytes = 0;
  size_t layer_half_elems = 0;

  __nv_bfloat16 **d_k_ring_ptrs = nullptr;
  __nv_bfloat16 **d_v_ring_ptrs = nullptr;
  PinnedHostBuffer<__nv_bfloat16 *> h_k_ring_ptrs_pin;
  PinnedHostBuffer<__nv_bfloat16 *> h_v_ring_ptrs_pin;
  int32_t bound_batch_size = 0;
  int32_t bound_slot_ids[kMaxSlots] = {-1, -1, -1, -1};
  int32_t *d_anchor_tokens = nullptr;
  int32_t *d_prefix_lens = nullptr;

  // Context tap & materialization buffers:
  __nv_bfloat16 *aux_hidden = nullptr;
  QuantAct aux_quant{};
  __nv_bfloat16 *ctx_hidden = nullptr;
  QuantAct ctx_quant{};
  __nv_bfloat16 *kv_buf = nullptr;

  // Draft block scratch buffers:
  __nv_bfloat16 *blk_h = nullptr;
  __nv_bfloat16 *blk_res = nullptr;
  __nv_bfloat16 *blk_conv = nullptr;
  __nv_bfloat16 *blk_delta = nullptr;
  __nv_bfloat16 *blk_qkv = nullptr;
  __nv_bfloat16 *blk_q = nullptr;
  __nv_bfloat16 *blk_k = nullptr;
  __nv_bfloat16 *blk_v = nullptr;
  __nv_bfloat16 *blk_attn_out = nullptr;
  __nv_bfloat16 *blk_gate_up = nullptr;
  __nv_bfloat16 *blk_swiglu = nullptr;
  __nv_bfloat16 *blk_sub_local = nullptr;
  __nv_bfloat16 *blk_sub_reduced = nullptr;
  __nv_bfloat16 *blk_pred_h = nullptr;
  __nv_bfloat16 *blk_h_sel = nullptr;
  QuantAct blk_quant{};

  DFlash2Workspace ws;

  Status init_runtime(const DFlash2Config &dcfg, int32_t dev_id, int32_t rk,
                      int32_t ws_size, int32_t num_slots, int32_t max_chunk,
                      bool bf16_backbone, bool lowbit_draft_head,
                      StaticArena &scratch_arena, cudaStream_t stream);

  void destroy();

  __nv_bfloat16 *k_ring_ptr(int32_t slot, int32_t layer) const {
    return slot_kv_rings[static_cast<size_t>(slot)] +
           static_cast<size_t>(layer) * 2 * layer_half_elems;
  }
  __nv_bfloat16 *v_ring_ptr(int32_t slot, int32_t layer) const {
    return slot_kv_rings[static_cast<size_t>(slot)] +
           (static_cast<size_t>(layer) * 2 + 1) * layer_half_elems;
  }

  Status clear_slot(int32_t slot, cudaStream_t stream);

  Status bind_slots(std::span<const int32_t> slot_ids, cudaStream_t stream);

  Status materialize_context_kv_single(int32_t slot, int32_t num_tokens,
                                       int32_t pos_start_host,
                                       const int32_t *d_pos_start,
                                       const int32_t *d_num_valid,
                                       const kernels::LinearWorkspace *lin_ws,
                                       cudaStream_t stream);

  Status materialize_context_kv_batch(int32_t batch_size, int32_t stride_tokens,
                                      const int32_t *d_pos_starts,
                                      const int32_t *d_num_valid,
                                      const kernels::LinearWorkspace *lin_ws,
                                      cudaStream_t stream);

  Status draft_step(
      int32_t batch_size, int32_t block_size,
      const __nv_bfloat16 *embed_table_uva,
      const DFlash2HostCodebooks &codebooks, const LinearWeight &target_lm_head,
      const DraftLmHeadWeights &target_lm_head_draft, int32_t vocab_start,
      int32_t vocab_local, __nv_bfloat16 *lm_logits_buf,
      kernels::LocalTopKWorkspace *topk_ws,
      kernels::LocalTopKPacket *local_pkts, kernels::LocalTopKPacket *pkt_all,
      int32_t pkt_rank_stride, ICommunicator *lm_comm, int32_t lm_rank,
      int32_t lm_world_size, ICommunicator *comm,
      const kernels::LinearWorkspace *lin_ws, const float *d_rand_u,
      float temperature, int32_t *d_draft_tokens_out, float *d_draft_probs_out,
      cudaStream_t stream, const float *d_temperatures = nullptr);
};

} // namespace edgeng::models::qwen4_moe
