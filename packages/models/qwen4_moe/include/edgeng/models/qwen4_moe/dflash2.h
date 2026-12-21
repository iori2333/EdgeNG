#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "edgeng/common/cublas_utils.h"
#include "edgeng/common/cuda_utils.h"
#include "edgeng/io/safetensors.h"
#include "edgeng/kernels/sm86/dflash2.h"
#include "edgeng/kernels/sm86/int8_linear.h"
#include "edgeng/kernels/sm86/mhc_router_sample.h"
#include "edgeng/memory/arena.h"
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

  // HF/DFlash `target_layer_ids` are 0-based post-layer indices, whereas
  // Qwen4 captures pre-attention `attn_hyper_connection.mix` entering layer
  // `target_layer_id + 1` (matching SGLang `Qwen3VLForConditionalGeneration::
  // set_dflash_layers_to_capture([val + 1 for val in layer_ids])`).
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

  const __nv_bfloat16 *pred_device_ptr() const { return d_pred_uva_; }
  const __nv_bfloat16 *succ_device_ptr() const { return d_succ_uva_; }
  bool is_loaded() const { return d_pred_uva_ != nullptr; }

private:
  PinnedHostBuffer<__nv_bfloat16> h_pred_;
  PinnedHostBuffer<__nv_bfloat16> h_succ_;
  __nv_bfloat16 *d_pred_uva_ = nullptr;
  __nv_bfloat16 *d_succ_uva_ = nullptr;
};

struct DFlash2LinearWeight {
  int32_t out_features = 0;
  int32_t in_features = 0;
  // Exactly one of `bf16` or `i8` is populated depending on
  // `use_bf16_backbone`.
  __nv_bfloat16 *bf16 = nullptr;
  kernels::sm86::Sm86Int8LinearWeights i8;
};

struct DFlash2LayerWeights {
  __nv_bfloat16 *input_layernorm_w = nullptr;          // [H]
  __nv_bfloat16 *post_attention_layernorm_w = nullptr; // [H]
  __nv_bfloat16 *q_norm_w = nullptr;                   // [D]
  __nv_bfloat16 *k_norm_w = nullptr;                   // [D]

  __nv_bfloat16 *attn_conv_base = nullptr; // [2, taps, H]
  DFlash2LinearWeight attn_conv_proj;      // [2 * taps * groups, H]
  __nv_bfloat16 *mlp_conv_base = nullptr;  // [2, taps, H]
  DFlash2LinearWeight mlp_conv_proj;       // [2 * taps * groups, H]

  // TP2-sharded QKV: [q_size_l + 2 * kv_size_l, H]; `kv_proj` is a zero-copy
  // row slice pointing to the trailing `2 * kv_size_l` rows of `qkv_proj`.
  DFlash2LinearWeight qkv_proj;
  DFlash2LinearWeight kv_proj;
  DFlash2LinearWeight o_proj; // [H, q_size_l] (column-sharded, AllReduce)

  // TP2-sharded SwiGLU MLP: gate_up [2 * I_l, H], down [H, I_l].
  DFlash2LinearWeight gate_up_proj;
  DFlash2LinearWeight down_proj;
};

struct DFlash2RankWeights {
  bool loaded = false;
  bool use_bf16_backbone = false;
  int32_t rank = 0;
  int32_t world_size = 2;
  int32_t h_q_l = 0;
  int32_t h_kv_l = 0;
  int32_t intermediate_l = 0;

  DFlash2LinearWeight fc;                   // [H, num_taps * H] (replicated)
  __nv_bfloat16 *hidden_norm_w = nullptr;   // [H]
  __nv_bfloat16 *norm_w = nullptr;          // [H]
  DFlash2LinearWeight selector_hidden_proj; // [rank, H] (replicated)
  std::vector<DFlash2LayerWeights> layers;  // num_hidden_layers (5)
};

Status load_dflash2_rank_weights(const SafetensorsArchive &archive,
                                 const DFlash2Config &cfg, int32_t rank,
                                 int32_t world_size, int32_t device_id,
                                 bool use_bf16_backbone,
                                 StaticArena &weight_arena,
                                 DFlash2RankWeights &out, cudaStream_t stream);

// Returns exact per-slot BF16 ring-buffer KV bytes on one GPU rank
// (e.g., 5 layers * 2 (K+V) * 2048 * 1 * 128 * 2 B = 5,242,880 B = 5.0 MiB).
size_t dflash2_slot_kv_bytes(const DFlash2Config &cfg, int32_t world_size);

// Typed interface for TP2 LocalTopKPacket exchange across GPUs.
class IDFlash2PacketExchanger {
public:
  virtual ~IDFlash2PacketExchanger() = default;
  virtual Status exchange(const kernels::sm86::LocalTopKPacket *local_pkts,
                          kernels::sm86::LocalTopKPacket *out_rank0,
                          kernels::sm86::LocalTopKPacket *out_rank1,
                          int32_t num_tokens, int32_t rank,
                          cudaStream_t stream) const = 0;
};

struct DFlash2PacketExchanger {
  const IDFlash2PacketExchanger *exchanger = nullptr;
  int32_t lm_rank = -1; // >=0 overrides draft backbone rank for LMHead exchange
};

// Complete per-GPU runtime state & execution engine for DFlash2.
struct DFlash2RankRuntime {
  static constexpr int32_t kMaxSlots = 4;
  static constexpr int32_t kMaxDraftTokens = 8;

  bool active = false;
  bool use_bf16_backbone = false;
  bool use_int4_draft_lm_head = true;
  int32_t device_id = 0;
  int32_t rank = 0;
  int32_t world_size = 2;
  int32_t max_slots = 1;
  int32_t max_chunk_tokens = 512;
  int32_t ring_cap = 2048;

  DFlash2Config cfg;
  DFlash2RankWeights weights;
  CublasHandle cublas;

  // Per-slot contiguous BF16 ring KV buffer:
  // layout: [layer (0..L-1)][0=K, 1=V][ring_cap][h_kv_l][head_dim]
  std::vector<__nv_bfloat16 *> slot_kv_rings; // size = max_slots
  size_t slot_kv_bytes = 0;
  size_t layer_half_elems = 0; // ring_cap * h_kv_l * head_dim

  // Device pointer tables for batched multi-slot ops:
  // [num_layers][kMaxSlots]
  __nv_bfloat16 **d_k_ring_ptrs = nullptr;
  __nv_bfloat16 **d_v_ring_ptrs = nullptr;
  PinnedHostBuffer<__nv_bfloat16 *> h_k_ring_ptrs_pin;
  PinnedHostBuffer<__nv_bfloat16 *> h_v_ring_ptrs_pin;
  int32_t bound_batch_size = 0;
  int32_t bound_slot_ids[kMaxSlots] = {-1, -1, -1, -1};
  int32_t *d_anchor_tokens = nullptr; // [kMaxSlots]
  int32_t *d_prefix_lens = nullptr;   // [kMaxSlots]

  // Context tap & materialization buffers (sized for max_chunk_tokens):
  __nv_bfloat16 *aux_hidden = nullptr; // [max_chunk, num_taps * H]
  int8_t *aux_i8 = nullptr;            // [max_chunk, num_taps * H]
  float *aux_sc = nullptr;             // [max_chunk]
  __nv_bfloat16 *ctx_hidden = nullptr; // [max_chunk, H]
  int8_t *ctx_i8 = nullptr;            // [max_chunk, H]
  float *ctx_sc = nullptr;             // [max_chunk]
  __nv_bfloat16 *kv_buf = nullptr;     // [max_chunk, 2 * h_kv_l * D]

  // Draft block scratch buffers (sized for kMaxDraftTokens = 8):
  __nv_bfloat16 *blk_h = nullptr;           // [8, H]
  __nv_bfloat16 *blk_res = nullptr;         // [8, H]
  __nv_bfloat16 *blk_conv = nullptr;        // [8, H]
  __nv_bfloat16 *blk_delta = nullptr;       // [8, 512]
  __nv_bfloat16 *blk_qkv = nullptr;         // [8, (h_q_l + 2*h_kv_l)*D]
  __nv_bfloat16 *blk_q = nullptr;           // [8, h_q_l * D]
  __nv_bfloat16 *blk_k = nullptr;           // [8, h_kv_l * D]
  __nv_bfloat16 *blk_v = nullptr;           // [8, h_kv_l * D]
  __nv_bfloat16 *blk_attn_out = nullptr;    // [8, h_q_l * D]
  __nv_bfloat16 *blk_gate_up = nullptr;     // [8, 2 * I_l]
  __nv_bfloat16 *blk_swiglu = nullptr;      // [8, I_l]
  __nv_bfloat16 *blk_sub_local = nullptr;   // [8, H]
  __nv_bfloat16 *blk_sub_reduced = nullptr; // [8, H]
  __nv_bfloat16 *blk_pred_h = nullptr;      // [8, H]
  __nv_bfloat16 *blk_h_sel = nullptr;       // [8, rank]
  int8_t *blk_i8 = nullptr;                 // [8, max(H, I_l)]
  float *blk_sc = nullptr;                  // [8]

  kernels::sm86::DFlash2Workspace ws;

  Status init_runtime(const DFlash2Config &dcfg, int32_t dev_id, int32_t rk,
                      int32_t ws_size, int32_t num_slots, int32_t max_chunk,
                      bool bf16_backbone, bool int4_draft_head,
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

  // Updates `d_k_ring_ptrs` / `d_v_ring_ptrs` on GPU for active slots
  // `slot_ids[0..B-1]`.
  Status bind_slots(const int32_t *slot_ids, int32_t batch_size,
                    cudaStream_t stream);

  // Materializes `aux_hidden[0..num_tokens-1]` into `slot`'s 5-layer sliding
  // ring KV cache (supports both prefill chunks and Graph-captured verify
  // commit gated by `d_num_valid`).
  Status materialize_context_kv_single(
      int32_t slot, int32_t num_tokens, int32_t pos_start_host,
      const int32_t *d_pos_start, const int32_t *d_num_valid,
      const kernels::sm86::Int8LinearWorkspace *lin_ws, cudaStream_t stream);

  // Batched context KV materialization after multi-slot verify (`B` slots,
  // each `stride_tokens` rows in `aux_hidden`, gated by `d_num_valid[b]`).
  Status materialize_context_kv_batch(
      int32_t batch_size, int32_t stride_tokens, const int32_t *d_pos_starts,
      const int32_t *d_num_valid,
      const kernels::sm86::Int8LinearWorkspace *lin_ws, cudaStream_t stream);

  // Executes one complete parallel DFlash2 draft pass (`B * block_size` tokens)
  // and writes `B * (block_size - 1)` proposed draft tokens + probabilities
  // (plus full sparse `ws.cand_ids` / `ws.q_rows` for unbiased verify
  // rejection sampling). 100% CUDA Graph capturable (reads `d_anchor_tokens`,
  // `d_prefix_lens`, and optional `d_temperatures` on device).
  Status
  draft_step(int32_t batch_size, int32_t block_size,
             const __nv_bfloat16 *embed_table_uva,
             const DFlash2HostCodebooks &codebooks,
             const kernels::sm86::Sm86Int8LinearWeights &target_lm_head_i8,
             const Qwen4Int4G64Weights &target_lm_head_i4, int32_t vocab_start,
             int32_t vocab_local, __nv_bfloat16 *lm_logits_buf,
             kernels::sm86::LocalTopKWorkspace *topk_ws,
             kernels::sm86::LocalTopKPacket *local_pkts,
             kernels::sm86::LocalTopKPacket *pkt_rank0,
             kernels::sm86::LocalTopKPacket *pkt_rank1,
             const DFlash2PacketExchanger &pkt_exchanger, ICommunicator *comm,
             const kernels::sm86::Int8LinearWorkspace *lin_ws,
             const float *d_rand_u, float temperature,
             int32_t *d_draft_tokens_out, float *d_draft_probs_out,
             cudaStream_t stream, const float *d_temperatures = nullptr);
};

} // namespace edgeng::models::qwen4_moe
