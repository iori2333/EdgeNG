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
Status launch_qwen4_gated_residual(
    __nv_bfloat16 *x_hc, const __nv_bfloat16 *prev_sub_out,
    const __nv_bfloat16 *prev_peer_out, const __nv_bfloat16 *prev_shared_out,
    const float *prev_shared_gate_logit, const float *prev_alpha_inj,
    const __nv_bfloat16 *hc_norm_w, const __nv_bfloat16 *block_inject_w,
    const kernels::sm86::Sm86Int8LinearWeights &down_w,
    const kernels::sm86::Sm86Int8LinearWeights &up_w, __nv_bfloat16 *out_bf16,
    int8_t *out_int8, float *out_scales, float *next_alpha_inj,
    int32_t num_tokens, float eps, const Qwen4GatedResidualWorkspace &ws,
    const kernels::sm86::Int8LinearWorkspace *lin_ws, cudaStream_t stream);

// Exact Layer 1 Qwen4MoeTextPLELayer:
//   x_hc += gv + SiLU(DilatedCausalConv1d(norm_conv(gv), k=4, dilation=3))
// Supports read-only MTP Verify (`update_conv_state = false`) + explicit
// `launch_qwen4_ple_commit_conv_state` after rejection sampling.
Status launch_qwen4_ple_layer(
    __nv_bfloat16 *x_hc, const __nv_bfloat16 *ple_emb_bf16,
    const kernels::sm86::Sm86Int8LinearWeights &key_proj,
    const kernels::sm86::Sm86Int8LinearWeights &value_proj,
    const __nv_bfloat16 *norm_key_w, const __nv_bfloat16 *norm_query_w,
    const __nv_bfloat16 *norm_conv_w, const __nv_bfloat16 *conv1d_w,
    __nv_bfloat16 *ple_conv_state, int32_t num_tokens, float eps,
    bool update_conv_state, const Qwen4PleWorkspace &ws,
    const kernels::sm86::Int8LinearWorkspace *lin_ws, cudaStream_t stream);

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

// QSA Sparse Indexer Q/K preparation & 4-token key compression:
//   1. Runs index_qk_proj [640, 2048] -> [T, 640] (Q: 4x128, K: 1x128).
//   2. Applies (1+w) q_layernorm + 25% MRoPE + per-head INT8 quant -> q_idx_i8.
//   3. Appends K to raw ring/tail buffer [max_kv_len, 128] & pos_buf, and for
//      every newly completed 4-token block computes mean4 -> (1+w) k_layernorm
//      -> MRoPE(group_start_pos) -> INT8 quant into k_comp_i8 / k_comp_scale!
Status launch_qwen4_indexer_prep(
    const int8_t *x_int8, const float *x_scales,
    const kernels::sm86::Sm86Int8LinearWeights &index_qk_proj,
    const __nv_bfloat16 *q_ln_w, const __nv_bfloat16 *k_ln_w,
    const int32_t *pos_ids, int32_t kv_len_before, int32_t num_tokens,
    float eps, float rope_theta, int32_t mrope_sec0, int32_t mrope_sec1,
    int32_t mrope_sec2, __nv_bfloat16 *qk_scratch, int8_t *q_idx_i8,
    float *q_idx_scales, float *k_raw_cache, int32_t *k_pos_cache,
    int8_t *k_comp_i8, float *k_comp_scale,
    const kernels::sm86::Int8LinearWorkspace *lin_ws, cudaStream_t stream,
    const int32_t *d_kv_len_before = nullptr,
    const int32_t *page_table = nullptr, bool kv_only = false,
    const int32_t *d_valid_accept = nullptr, int32_t pos_stride = 0,
    int32_t pos_offset = 0);

// Same as above, but consumes pre-projected `qk_proj_bf16 [num_tokens, 640]`
// from a batched `index_qk_proj` linear call across B slots.
Status launch_qwen4_indexer_prep_from_proj(
    const __nv_bfloat16 *qk_proj_bf16, const __nv_bfloat16 *q_ln_w,
    const __nv_bfloat16 *k_ln_w, const int32_t *pos_ids, int32_t kv_len_before,
    int32_t num_tokens, float eps, float rope_theta, int32_t mrope_sec0,
    int32_t mrope_sec1, int32_t mrope_sec2, int8_t *q_idx_i8,
    float *q_idx_scales, float *k_raw_cache, int32_t *k_pos_cache,
    int8_t *k_comp_i8, float *k_comp_scale, cudaStream_t stream,
    const int32_t *d_kv_len_before = nullptr,
    const int32_t *page_table = nullptr, bool kv_only = false,
    const int32_t *d_valid_accept = nullptr, int32_t pos_stride = 0,
    int32_t pos_offset = 0);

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
//   gate_up_w: [num_local_experts, 1024, 2048] INT8 + scales [E, 1024]
//   down_w:    [num_local_experts, 2048, 512]  INT8 + scales [E, 2048]
Status launch_qwen4_mtp_w8a8_experts(
    const int8_t *x_int8, const float *x_scales, const int8_t *gate_up_i8,
    const float *gate_up_scales, const int8_t *down_i8,
    const float *down_scales, const int32_t *expert_offsets,
    const int32_t *permuted_tok_ids, const float *permuted_weights,
    const int32_t *d_total_local_assignments, __nv_bfloat16 *out_bf16,
    const Qwen4MtpMoeWorkspace &ws, int32_t num_tokens,
    int32_t num_local_experts, cudaStream_t stream);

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
//   - Reads `tok = d_sampled_tokens[b]` for b = 0..B-1
//   - Stores `d_draft_tokens[b * K + draft_step] = tok`
//   - Streams `d_embed_uva[tok]` over PCIe UVA into `verify_embed_dev[(b*W +
//     draft_step + 1)*H]` (and optionally `draft_embed_dev[b*H]` if non-null)
//   - When `advance_state` is true, increments `d_kv_lens[b]`, `d_pos_ids`, and
//     updates `d_slot_mapping[b]` from `slots.page_tables[b]`.
Status launch_qwen4_uva_draft_prep(
    const uint16_t *d_embed_uva, int32_t vocab_size, int32_t hidden_size,
    const int32_t *d_sampled_tokens, int32_t *d_draft_tokens,
    __nv_bfloat16 *draft_embed_dev, __nv_bfloat16 *verify_embed_dev,
    int32_t *d_kv_lens, int32_t *d_pos_ids, int32_t *d_slot_mapping,
    const Qwen4DraftUvaSlots &slots, int32_t draft_step, int32_t K, int32_t W,
    bool advance_state, cudaStream_t stream);

// Packs B*K (embed, hc_verify) rows from strided [B, W, ...] verify buffers
// into contiguous [B*K, ...] buffers for fused Phase-2 KV-only MTP catch-up.
Status launch_qwen4_pack_mtp_catchup(const __nv_bfloat16 *embed_verify,
                                     const __nv_bfloat16 *hc_verify,
                                     __nv_bfloat16 *embed_packed,
                                     __nv_bfloat16 *hc_packed, int32_t B,
                                     int32_t K, int32_t W, int32_t H,
                                     int32_t hc_dim, cudaStream_t stream);

} // namespace edgeng::models::qwen4_moe
