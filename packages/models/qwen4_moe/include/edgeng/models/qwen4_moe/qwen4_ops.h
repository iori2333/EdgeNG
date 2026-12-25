#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "edgeng/models/qwen4_moe/arch_ops.h"
#include "edgeng/spi/types.h"

namespace edgeng::models::qwen4_moe {

// Architecture-agnostic Qwen4 model kernels (pure BF16/FP32 or composed via
// `KernelsT` dense linear primitives). Zero SM-specific types or PTX here.

// Repeats token embeddings [T, H] into 4 identical hyper-connection streams
// [T, 4 * H].
Status launch_qwen4_init_hc(const __nv_bfloat16 *embed_bf16,
                            __nv_bfloat16 *x_hc, int32_t num_tokens,
                            int32_t hidden_size, cudaStream_t stream);

// Standalone BF16 mHC 4-stream Pre-Mix & Post-Inject.
Status launch_mhc_pre_mix(__nv_bfloat16 *x_hc_inout,
                          const __nv_bfloat16 *mix_up,
                          const __nv_bfloat16 *hc_normed,
                          const __nv_bfloat16 *block_inject_w,
                          __nv_bfloat16 *sub_in_out, float *alpha_inj_out,
                          int32_t num_tokens, int32_t hidden_size,
                          cudaStream_t stream);

Status launch_mhc_post_inject(__nv_bfloat16 *x_hc_inout,
                              const __nv_bfloat16 *sub_out,
                              const __nv_bfloat16 *peer_out,
                              const __nv_bfloat16 *shared_out,
                              const float *shared_gate_logit,
                              const float *alpha_inj, int32_t num_tokens,
                              int32_t hidden_size, cudaStream_t stream);

// Reusable scratch workspace for Layer 1 PLE (Per-Layer Embedding).
template <typename KernelsT> struct Qwen4PleWorkspace {
  typename KernelsT::QuantAct emb_quant{};
  __nv_bfloat16 *k_bf16 = nullptr;    // [max_T, 8192]
  __nv_bfloat16 *v_bf16 = nullptr;    // [max_T, 2048]
  __nv_bfloat16 *gv_bf16 = nullptr;   // [max_T, 8192]
  __nv_bfloat16 *gv_normed = nullptr; // [max_T, 8192]
};

template <typename KernelsT> struct Qwen4PleLayerArgs {
  __nv_bfloat16 *x_hc = nullptr;
  const __nv_bfloat16 *ple_emb_bf16 = nullptr;
  const typename KernelsT::LinearWeight *key_proj = nullptr;
  const typename KernelsT::LinearWeight *value_proj = nullptr;
  const __nv_bfloat16 *norm_key_w = nullptr;
  const __nv_bfloat16 *norm_query_w = nullptr;
  const __nv_bfloat16 *norm_conv_w = nullptr;
  const __nv_bfloat16 *conv1d_w = nullptr;
  __nv_bfloat16 *ple_conv_state = nullptr;
  int32_t num_tokens = 0;
  float eps = 1e-6f;
  bool update_conv_state = true;
  const Qwen4PleWorkspace<KernelsT> *ws = nullptr;
  const kernels::LinearWorkspace *lin_ws = nullptr;
};

// Pure BF16 gate + norm + dilated causal conv1d tail of Layer 1 PLE.
Status launch_qwen4_ple_gate_conv_bf16(
    __nv_bfloat16 *x_hc, const __nv_bfloat16 *k_bf16,
    const __nv_bfloat16 *v_bf16, const __nv_bfloat16 *norm_key_w,
    const __nv_bfloat16 *norm_query_w, const __nv_bfloat16 *norm_conv_w,
    const __nv_bfloat16 *conv1d_w, __nv_bfloat16 *gv_bf16,
    __nv_bfloat16 *gv_normed, __nv_bfloat16 *ple_conv_state, int32_t num_tokens,
    float eps, bool update_conv_state, cudaStream_t stream);

// Exact Layer 1 Qwen4MoeTextPLELayer composed generically over `KernelsT`.
template <typename KernelsT>
inline Status launch_qwen4_ple_layer(const KernelsT &kops,
                                     const Qwen4PleLayerArgs<KernelsT> &a,
                                     cudaStream_t stream) {
  if (a.num_tokens <= 0)
    return Status::ok();
  if (a.ws == nullptr || a.key_proj == nullptr || a.value_proj == nullptr) {
    return Status::invalid_arg("Qwen4PleLayerArgs missing ws/weights");
  }
  const auto &ws = *a.ws;
  auto st = kops.quantize_act(a.ple_emb_bf16, ws.emb_quant, a.num_tokens, 2048,
                              stream);
  if (!st.is_ok())
    return st;
  st = kops.launch_linear(ws.emb_quant, ws.k_bf16, nullptr, a.num_tokens,
                          *a.key_proj, a.lin_ws, stream);
  if (!st.is_ok())
    return st;
  st = kops.launch_linear(ws.emb_quant, ws.v_bf16, nullptr, a.num_tokens,
                          *a.value_proj, a.lin_ws, stream);
  if (!st.is_ok())
    return st;
  return launch_qwen4_ple_gate_conv_bf16(
      a.x_hc, ws.k_bf16, ws.v_bf16, a.norm_key_w, a.norm_query_w, a.norm_conv_w,
      a.conv1d_w, ws.gv_bf16, ws.gv_normed, a.ple_conv_state, a.num_tokens,
      a.eps, a.update_conv_state, stream);
}

// Shifts `ple_conv_state [8192, 9]` forward by `*d_num_accept` tokens from
// `ws.gv_normed [max_W, 8192]` (Graph-safe MTP commit).
Status launch_qwen4_ple_commit_conv_state(const __nv_bfloat16 *gv_normed,
                                          __nv_bfloat16 *ple_conv_state,
                                          const int32_t *d_num_accept,
                                          int32_t static_steps,
                                          cudaStream_t stream);

// Copies row `(*d_num_accept - 1)` (or `static_row` if `d_num_accept == null`)
// from `src [max_T, row_elems]` into `dst [1, row_elems]` (Graph-safe!).
Status launch_qwen4_select_row(const __nv_bfloat16 *src, __nv_bfloat16 *dst,
                               const int32_t *d_num_accept, int32_t static_row,
                               int32_t row_elems, cudaStream_t stream);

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

// --- Architecture-Agnostic DFlash2 Draft BF16/FP32 Kernels ---
Status launch_dflash2_pack_aux_tap(const __nv_bfloat16 *src,
                                   __nv_bfloat16 *dst_concat,
                                   int32_t num_tokens, int32_t tap_idx,
                                   int32_t num_taps, int32_t hidden_size,
                                   cudaStream_t stream);

Status launch_dflash2_prepare_block_embeds(
    const __nv_bfloat16 *embed_table_uva, const int32_t *d_anchor_tokens,
    int32_t mask_token_id, int32_t batch_size, int32_t block_size,
    int32_t hidden_size, __nv_bfloat16 *out_embeds, cudaStream_t stream);

Status launch_dflash2_context_kv_write(const DFlash2ContextKvWriteArgs &args,
                                       cudaStream_t stream);

Status launch_dflash2_context_kv_write_batch(
    const DFlash2ContextKvWriteBatchArgs &args, cudaStream_t stream);

Status launch_dflash2_qk_norm_rope(const DFlash2QkNormRopeArgs &args,
                                   cudaStream_t stream);

Status launch_dflash2_selector_merge_score_walk(const DFlash2SelectorArgs &args,
                                                cudaStream_t stream);

} // namespace edgeng::models::qwen4_moe
