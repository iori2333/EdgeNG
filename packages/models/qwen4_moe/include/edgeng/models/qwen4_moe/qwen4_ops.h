#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "edgeng/kernels/sm86/int8_linear.h"
#include "edgeng/kernels/sm86/mhc_router_sample.h"
#include "edgeng/spi/types.h"

namespace edgeng::models::qwen4_moe {

// Reusable scratch workspace for Qwen4 GatedResidual (mHC) blocks.
struct Qwen4GatedResidualWorkspace {
  __nv_bfloat16 *x_norm_bf16 = nullptr; // [max_T, 8192]
  int8_t *x_norm_int8 = nullptr;        // [max_T, 8192]
  float *x_norm_scales = nullptr;       // [max_T]
  __nv_bfloat16 *down_bf16 = nullptr;   // [max_T, 256]
  int8_t *down_int8 = nullptr;          // [max_T, 256]
  float *down_scales = nullptr;         // [max_T]
  __nv_bfloat16 *up_bf16 = nullptr;     // [max_T, 8192]
};

// Reusable scratch workspace for Layer 1 PLE (Per-Layer Embedding).
struct Qwen4PleWorkspace {
  int8_t *emb_int8 = nullptr;         // [max_T, 2048]
  float *emb_scales = nullptr;        // [max_T]
  __nv_bfloat16 *k_bf16 = nullptr;    // [max_T, 8192]
  __nv_bfloat16 *v_bf16 = nullptr;    // [max_T, 2048]
  __nv_bfloat16 *gv_bf16 = nullptr;   // [max_T, 8192]
  __nv_bfloat16 *gv_normed = nullptr; // [max_T, 8192]
};

// Reusable scratch workspace for Shared Expert MLP.
struct Qwen4SharedMlpWorkspace {
  __nv_bfloat16 *gate_up_bf16 = nullptr; // [max_T, 1024]
  int8_t *act_int8 = nullptr;            // [max_T, 512]
  float *act_scales = nullptr;           // [max_T]
};

// Reusable scratch workspace for MTP input fusion.
struct Qwen4MtpFuseWorkspace {
  int8_t *emb_int8 = nullptr;      // [max_T, 2048]
  float *emb_scales = nullptr;     // [max_T]
  __nv_bfloat16 *e_proj = nullptr; // [max_T, 2048]
  int8_t *h_int8 = nullptr;        // [max_T * 4, 2048]
  float *h_scales = nullptr;       // [max_T * 4]
};

// Repeats token embeddings [T, H] into 4 identical hyper-connection streams
// [T, 4 * H].
Status launch_qwen4_init_hc(const __nv_bfloat16 *embed_bf16,
                            __nv_bfloat16 *x_hc, int32_t num_tokens,
                            int32_t hidden_size, cudaStream_t stream);

// Exact Qwen4MoeTextGatedResidual with optional fused previous-sublayer
// PostInject (eliminating redundant x_hc DRAM roundtrips between sublayers):
//   1. If prev_sub_out != nullptr:
//        x_hc[t, s*2048+d] += prev_alpha[t, s] *
//            (prev_sub_out + peer_out + sigmoid(shared_gate_logit) *
//            shared_out)
//   2. x_norm = GroupRMSNorm(x_hc, group_size=2048, weight_offset=1.0)
//   3. If block_inject_w != nullptr:
//        alpha_inj[t, s] = 2 * sigmoid((x_norm @ block_inject_w[s]^T) / 4)
//   4. w_down = SiLU((x_norm @ down^T) / 4)
//   5. w_up   = Sigmoid(w_down @ up^T)
//   6. mixed[t, d] = 0.25 * sum_{s=0..3} w_up[t, s*2048+d] * x_norm[t,
//   s*2048+d]
//   7. Writes out_bf16 [T, 2048] and optional per-token INT8 (out_int8/scales).
struct Qwen4GatedResidualArgs {
  __nv_bfloat16 *x_hc = nullptr;
  const __nv_bfloat16 *prev_sub_out = nullptr;
  const __nv_bfloat16 *prev_peer_out = nullptr;
  const __nv_bfloat16 *prev_shared_out = nullptr;
  const float *prev_shared_gate_logit = nullptr;
  const float *prev_alpha_inj = nullptr;
  const __nv_bfloat16 *hc_norm_w = nullptr;
  const __nv_bfloat16 *block_inject_w = nullptr;
  const kernels::sm86::Sm86Int8LinearWeights *down_w = nullptr;
  const kernels::sm86::Sm86Int8LinearWeights *up_w = nullptr;
  __nv_bfloat16 *out_bf16 = nullptr;
  int8_t *out_int8 = nullptr;
  float *out_scales = nullptr;
  float *next_alpha_inj = nullptr;
  int32_t num_tokens = 0;
  float eps = 1e-6f;
  const Qwen4GatedResidualWorkspace *ws = nullptr;
  const kernels::sm86::Int8LinearWorkspace *lin_ws = nullptr;
};

Status launch_qwen4_gated_residual(const Qwen4GatedResidualArgs &args,
                                   cudaStream_t stream);

// Exact Layer 1 Qwen4MoeTextPLELayer:
//   x_hc += gv + SiLU(DilatedCausalConv1d(norm_conv(gv), k=4, dilation=3))
// Supports read-only MTP Verify (`update_conv_state = false`) + explicit
// `launch_qwen4_ple_commit_conv_state` after rejection sampling.
struct Qwen4PleLayerArgs {
  __nv_bfloat16 *x_hc = nullptr;
  const __nv_bfloat16 *ple_emb_bf16 = nullptr;
  const kernels::sm86::Sm86Int8LinearWeights *key_proj = nullptr;
  const kernels::sm86::Sm86Int8LinearWeights *value_proj = nullptr;
  const __nv_bfloat16 *norm_key_w = nullptr;
  const __nv_bfloat16 *norm_query_w = nullptr;
  const __nv_bfloat16 *norm_conv_w = nullptr;
  const __nv_bfloat16 *conv1d_w = nullptr;
  __nv_bfloat16 *ple_conv_state = nullptr;
  int32_t num_tokens = 0;
  float eps = 1e-6f;
  bool update_conv_state = true;
  const Qwen4PleWorkspace *ws = nullptr;
  const kernels::sm86::Int8LinearWorkspace *lin_ws = nullptr;
};

Status launch_qwen4_ple_layer(const Qwen4PleLayerArgs &args,
                              cudaStream_t stream);

// Shifts `ple_conv_state [8192, 9]` forward by `*d_num_accept` tokens from
// `ws.gv_normed [max_W, 8192]` (Graph-safe MTP commit).
Status launch_qwen4_ple_commit_conv_state(const __nv_bfloat16 *gv_normed,
                                          __nv_bfloat16 *ple_conv_state,
                                          const int32_t *d_num_accept,
                                          int32_t static_steps,
                                          cudaStream_t stream);

// Shared Expert SwiGLU MLP + Sigmoid Gate Logit dot product:
//   shared_out [T, 2048] = down(SiLU(gate(x)) * up(x))
//   shared_gate_logit [T] = x_bf16 @ shared_gate_w^T
Status launch_qwen4_shared_mlp(
    const int8_t *x_int8, const float *x_scales, const __nv_bfloat16 *x_bf16,
    const kernels::sm86::Sm86Int8LinearWeights &gate_up_w,
    const kernels::sm86::Sm86Int8LinearWeights &down_w,
    const __nv_bfloat16 *shared_gate_w, __nv_bfloat16 *shared_out,
    float *shared_gate_logit, int32_t num_tokens,
    const Qwen4SharedMlpWorkspace &ws,
    const kernels::sm86::Int8LinearWorkspace *lin_ws, cudaStream_t stream);

// QSA Sparse Indexer Q/K preparation & 4-token key compression (consumes
// pre-projected `qk_proj_bf16 [num_tokens, 640]`).
struct Qwen4IndexerPrepFromProjArgs {
  const __nv_bfloat16 *qk_proj_bf16 = nullptr;
  const __nv_bfloat16 *q_ln_w = nullptr;
  const __nv_bfloat16 *k_ln_w = nullptr;
  const int32_t *pos_ids = nullptr;
  int32_t kv_len_before = 0;
  int32_t num_tokens = 0;
  float eps = 1e-6f;
  float rope_theta = 10000000.0f;
  int32_t mrope_sec0 = 11;
  int32_t mrope_sec1 = 11;
  int32_t mrope_sec2 = 10;
  int8_t *q_idx_i8 = nullptr;
  float *q_idx_scales = nullptr;
  float *k_raw_cache = nullptr;
  int32_t *k_pos_cache = nullptr;
  int8_t *k_comp_i8 = nullptr;
  float *k_comp_scale = nullptr;
  const int32_t *d_kv_len_before = nullptr;
  const int32_t *page_table = nullptr;
  bool kv_only = false;
  const int32_t *d_valid_accept = nullptr;
  int32_t pos_stride = 0;
  int32_t pos_offset = 0;
};

struct Qwen4IndexerPrepArgs {
  const int8_t *x_int8 = nullptr;
  const float *x_scales = nullptr;
  const kernels::sm86::Sm86Int8LinearWeights *index_qk_proj = nullptr;
  __nv_bfloat16 *qk_scratch = nullptr;
  const kernels::sm86::Int8LinearWorkspace *lin_ws = nullptr;
  Qwen4IndexerPrepFromProjArgs prep{};
};

Status launch_qwen4_indexer_prep(const Qwen4IndexerPrepArgs &args,
                                 cudaStream_t stream);

Status
launch_qwen4_indexer_prep_from_proj(const Qwen4IndexerPrepFromProjArgs &args,
                                    cudaStream_t stream);

// Exact Qwen4 MTP input fusion (_fuse_residual_linear_shared):
//   e_proj = fc_embedding(RMSNorm(emb, pre_fc_norm_embedding, 1+w))
//   h_norm = RMSNorm(hc_last, pre_fc_norm_hidden, 1+w)  (full 8192 width)
//   out_hc[t, s] = e_proj[t] + fc_hidden(h_norm[t, s])  for s = 0..3
Status launch_qwen4_mtp_input_fuse(
    const __nv_bfloat16 *embed_bf16, const __nv_bfloat16 *hc_last_bf16,
    const __nv_bfloat16 *pre_fc_norm_emb_w,
    const __nv_bfloat16 *pre_fc_norm_hid_w,
    const kernels::sm86::Sm86Int8LinearWeights &fc_embedding,
    const kernels::sm86::Sm86Int8LinearWeights &fc_hidden,
    __nv_bfloat16 *out_mtp_hc, int32_t num_tokens, float eps,
    const Qwen4MtpFuseWorkspace &ws,
    const kernels::sm86::Int8LinearWorkspace *lin_ws, cudaStream_t stream);

// Reusable scratch workspace for MTP EP2 W8A8 routed MoE.
struct Qwen4MtpMoeWorkspace {
  float *inter_f32 = nullptr;        // [max_T * 8, 512]
  int8_t *inter_i8 = nullptr;        // [max_T * 8, 512]
  float *inter_scales = nullptr;     // [max_T * 8]
  int32_t *pair_to_expert = nullptr; // [max_T * 8]
  float *out_f32 = nullptr;          // [max_T, 2048]
};

// EP2 W8A8 INT8 routed MoE kernel for the 1-layer MTP module (128 local
// experts quantized from BF16 at load time -> 0.40 GB/GPU).
struct Qwen4MtpW8A8ExpertsArgs {
  const int8_t *x_int8 = nullptr;
  const float *x_scales = nullptr;
  const int8_t *gate_up_i8 = nullptr;
  const float *gate_up_scales = nullptr;
  const int8_t *down_i8 = nullptr;
  const float *down_scales = nullptr;
  const int32_t *expert_offsets = nullptr;
  const int32_t *permuted_tok_ids = nullptr;
  const float *permuted_weights = nullptr;
  const int32_t *d_total_local_assignments = nullptr;
  __nv_bfloat16 *out_bf16 = nullptr;
  const Qwen4MtpMoeWorkspace *ws = nullptr;
  int32_t num_tokens = 0;
  int32_t num_local_experts = 0;
};

Status launch_qwen4_mtp_w8a8_experts(const Qwen4MtpW8A8ExpertsArgs &args,
                                     cudaStream_t stream);

// Quantizes BF16 [T, H] rows to symmetric per-token INT8 [T, H] + scales [T].
Status launch_quantize_bf16_rows_int8(const __nv_bfloat16 *src_bf16,
                                      int8_t *dst_int8, float *dst_scales,
                                      int32_t num_tokens, int32_t hidden_size,
                                      cudaStream_t stream);

// Copies row `(*d_num_accept - 1)` (or `static_row` if `d_num_accept == null`)
// from `src [max_T, row_elems]` into `dst [1, row_elems]` (Graph-safe!).
Status launch_qwen4_select_row(const __nv_bfloat16 *src, __nv_bfloat16 *dst,
                               const int32_t *d_num_accept, int32_t static_row,
                               int32_t row_elems, cudaStream_t stream);

// Per-64-group symmetric INT4 weight view (used exclusively for fast Draft
// lm_head while Main 40L Verify retains exact W8A8 lm_head).
// Tensor-Core mma.sync.m16n8k32.s32.u8.s8.s32 layout for K=2048 (32 groups):
//   w_q4:     [N/16, 32, 32] uint4 (512B-coalesced/warp; biased +8 nibbles)
//   w_scales: [N/16, 32, 16] BF16  (per-group dequant scale = max(|g|) / 7.0f)
struct Qwen4Int4G64Weights {
  int32_t out_features = 0; // N (multiple of 16)
  int32_t in_features = 0;  // K = 2048
  uint4 *w_q4 = nullptr;
  __nv_bfloat16 *w_scales = nullptr;
};

Status quantize_bf16_weights_int4_g64(const __nv_bfloat16 *w_bf16,
                                      uint4 *w_q4_out,
                                      __nv_bfloat16 *w_scales_out, int32_t N,
                                      int32_t K, cudaStream_t stream);

// Small-batch (M=1..8) Roofline-bound INT8 TC INT4-G64 GEMV for Draft lm_head.
Status launch_qwen4_int4_g64_gemv(const int8_t *x_int8, const float *x_scales,
                                  __nv_bfloat16 *out_bf16,
                                  const Qwen4Int4G64Weights &w,
                                  cudaStream_t stream, int32_t M = 1);

// Per-slot page table pointers for graph-captured UVA draft rollout (B=1..4).
struct Qwen4DraftUvaSlots {
  const int32_t *page_tables[4] = {nullptr, nullptr, nullptr, nullptr};
  int32_t batch_size = 1;
};

// Zero-host-sync GPU-side UVA embed lookup + draft state advance for fusing
// all K MTP draft steps into one Whole-Draft CUDA Graph.
struct Qwen4UvaDraftPrepArgs {
  const uint16_t *d_embed_uva = nullptr;
  int32_t vocab_size = 0;
  int32_t hidden_size = 2048;
  const int32_t *d_sampled_tokens = nullptr;
  int32_t *d_draft_tokens = nullptr;
  __nv_bfloat16 *draft_embed_dev = nullptr;
  __nv_bfloat16 *verify_embed_dev = nullptr;
  int32_t *d_kv_lens = nullptr;
  int32_t *d_pos_ids = nullptr;
  int32_t *d_slot_mapping = nullptr;
  Qwen4DraftUvaSlots slots{};
  int32_t draft_step = 0;
  int32_t K = 0;
  int32_t W = 0;
  bool advance_state = false;
};

Status launch_qwen4_uva_draft_prep(const Qwen4UvaDraftPrepArgs &args,
                                   cudaStream_t stream);

// Packs B*K (embed, hc_verify) rows from strided [B, W, ...] verify buffers
// into contiguous [B*K, ...] buffers for fused Phase-2 KV-only MTP catch-up.
Status launch_qwen4_pack_mtp_catchup(const __nv_bfloat16 *embed_verify,
                                     const __nv_bfloat16 *hc_verify,
                                     __nv_bfloat16 *embed_packed,
                                     __nv_bfloat16 *hc_packed, int32_t B,
                                     int32_t K, int32_t W, int32_t H,
                                     int32_t hc_dim, cudaStream_t stream);

} // namespace edgeng::models::qwen4_moe
