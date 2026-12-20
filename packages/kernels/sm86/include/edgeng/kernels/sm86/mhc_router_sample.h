#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "edgeng/spi/types.h"

namespace edgeng::kernels::sm86 {

constexpr int32_t kHcStreams = 4;
constexpr int32_t kRouterTopK = 8;
constexpr int32_t kTp2TopK = 32;

// ============================================================================
// 1. Fused mHC 4-Stream Hyper-Connection Kernels (hc=4, H=2048 -> 8192)
// ============================================================================
// Pre-sublayer fusion:
//   x_hc[t, s, d] += mix_up[t, s, d]   (in-place residual mix across 4 streams)
//   sub_in[t, d]   = x_hc[t, 0, d]     (extract primary stream input)
//   alpha_inj[t,s] = dot(hc_normed[t, :], block_inject_w[s, :])  (FP32, s=0..3)
Status launch_mhc_pre_mix(__nv_bfloat16 *x_hc_inout,
                          const __nv_bfloat16 *mix_up,
                          const __nv_bfloat16 *hc_normed,
                          const __nv_bfloat16 *block_inject_w,
                          __nv_bfloat16 *sub_in_out, float *alpha_inj_out,
                          int32_t num_tokens, int32_t hidden_size,
                          cudaStream_t stream);

// Post-sublayer 3-way fusion (EP2 Peer Reduce + Shared Expert Gate + mHC
// Inject):
//   y[t, d] = sub_out[t, d]
//           + (peer_out ? peer_out[t, d] : 0)
//           + (shared_out ? sigmoid(shared_gate[t]) * shared_out[t, d] : 0)
//   x_hc_inout[t, s, d] += alpha_inj[t, s] * y[t, d]   for s = 0..3
Status launch_mhc_post_inject(__nv_bfloat16 *x_hc_inout,
                              const __nv_bfloat16 *sub_out,
                              const __nv_bfloat16 *peer_out,
                              const __nv_bfloat16 *shared_out,
                              const float *shared_gate_logit,
                              const float *alpha_inj, int32_t num_tokens,
                              int32_t hidden_size, cudaStream_t stream);

// ============================================================================
// 2. Fused FP32 MoE Top-8 Router + EP2 Local Filter + Permute Builder
//    100% GPU-side, zero host sync, directly feeds launch_nvfp4_moe_ffn!
// ============================================================================
struct RouterPermuteWorkspace {
  float *router_logits = nullptr; // optional [16, 256] FP32 scratch for T <= 16
  int32_t *top8_ids = nullptr;    // [max_tokens, 8]
  float *top8_weights = nullptr;  // [max_tokens, 8]
  int32_t *expert_counts = nullptr;  // [num_local_experts]
  int32_t *expert_cursors = nullptr; // [num_local_experts]
};

// Computes FP32 logits (x @ router_w^T) -> Softmax -> Top-8 -> Renormalize,
// filters experts in [expert_begin, expert_begin + expert_count), and builds
// `expert_offsets[expert_count + 1]`, `permuted_tok_ids`, `permuted_weights`,
// and optional `*d_total_local_assignments`.
Status launch_moe_router_slice_permute(
    const __nv_bfloat16 *x_bf16, const __nv_bfloat16 *router_w,
    int32_t num_tokens, int32_t hidden_size, int32_t num_total_experts,
    int32_t expert_begin, int32_t expert_count, bool renormalize_topk,
    int32_t *expert_offsets_out, int32_t *permuted_tok_ids_out,
    float *permuted_weights_out, int32_t *d_total_local_assignments,
    RouterPermuteWorkspace &ws, cudaStream_t stream);

// Convenience uniform-EP wrapper delegating to
// `launch_moe_router_slice_permute`.
Status launch_moe_router_ep2_permute(
    const __nv_bfloat16 *x_bf16, const __nv_bfloat16 *router_w,
    int32_t num_tokens, int32_t hidden_size, int32_t num_total_experts,
    int32_t ep_rank, int32_t ep_size, bool renormalize_topk,
    int32_t *expert_offsets_out, int32_t *permuted_tok_ids_out,
    float *permuted_weights_out, int32_t *d_total_local_assignments,
    RouterPermuteWorkspace &ws, cudaStream_t stream);

// ============================================================================
// 3. TP2 Local Top-K + LogSumExp & Device-Side MTP Rejection Sampling
// ============================================================================
struct LocalTopKPacket {
  float log_sum_exp;
  float max_logit;
  float topk_logits[kTp2TopK];
  int32_t topk_ids[kTp2TopK];
};

// Reduces local TP2 vocab logits [T, V_local] (BF16) -> LocalTopKPacket[T]
// (264 bytes/token). Ties favor smaller local indices before remapping.
// `perm_to_orig`: optional [V_local] vocab permutation table (nullable ->
// identity + vocab_offset).
Status launch_tp2_local_topk(const __nv_bfloat16 *logits_bf16,
                             const int32_t *perm_to_orig, int32_t vocab_offset,
                             int32_t num_tokens, int32_t vocab_local,
                             LocalTopKPacket *out_packets, cudaStream_t stream);

// Optional caller-owned scratch, one entry per token. Large shards
// (16384..131072 logits) use up to 32 CTAs per token when provided.
struct LocalTopKWorkspace {
  uint32_t keys[32][kTp2TopK];
  float maxima[32];
  float sums[32];
};

Status launch_tp2_local_topk(const __nv_bfloat16 *logits_bf16,
                             const int32_t *perm_to_orig, int32_t vocab_offset,
                             int32_t num_tokens, int32_t vocab_local,
                             LocalTopKPacket *out_packets,
                             LocalTopKWorkspace *workspace,
                             cudaStream_t stream);

// Optional CUDA-Graph-safe device overrides, top_k/top_p filtering, and sparse
// proposal distribution (`draft_cand_ids`, `draft_q_rows`) for unbiased
// DFlash2 speculative rejection sampling.
struct Tp2MtpSampleOptions {
  const float *d_temperature = nullptr;   // optional device scalar override
  const float *d_top_p = nullptr;         // optional device scalar override
  const int32_t *d_top_k = nullptr;       // optional device scalar override
  float top_p = 1.0f;                     // host fallback when d_top_p==nullptr
  int32_t top_k = 0;                      // host fallback (<=0: disabled)
  const float *rand_u_resample = nullptr; // optional independent Uniform(0,1)
                                          // [K] for residual draw on rejection
  const int32_t *draft_cand_ids = nullptr; // optional [K, draft_top_k]
  const float *draft_q_rows = nullptr;     // optional [K, draft_top_k]
  int32_t draft_top_k = 0;                 // candidates per draft row (e.g. 16)
};

// Merges GPU 0 + GPU 1 LocalTopKPackets into exact global greedy/softmax
// probabilities (with optional top_k / top_p truncation) and executes
// Device-Side MTP Speculative Rejection Sampling:
//   - Verify window has W = K + 1 positions (0..K):
//       positions 0..K-1 verify `draft_tokens[0..K-1]`
//       position  K      samples bonus token if all K drafts are accepted!
//   - temperature <= 0.0f: exact deterministic greedy verification.
//   - temperature >  0.0f: exact unbiased stochastic rejection sampling using
//     `rand_u` (accept/bonus) and `opts.rand_u_resample` (residual draw).
//   - Writes `accepted_tokens[0..*d_num_accept-1]`, `*d_num_accept` in
//     [1..K+1], and `*d_stop_flag` (1 if any accepted token == eos_token_id).
Status launch_tp2_merge_and_mtp_sample(
    const LocalTopKPacket *pkt_rank0, const LocalTopKPacket *pkt_rank1,
    const int32_t *draft_tokens, const float *draft_probs, const float *rand_u,
    int32_t num_draft_k, float temperature, int32_t eos_token_id,
    int32_t *accepted_tokens_out, int32_t *d_num_accept_out,
    uint32_t *d_stop_flag_out, const Tp2MtpSampleOptions &opts,
    cudaStream_t stream);

Status launch_tp2_merge_and_mtp_sample(
    const LocalTopKPacket *pkt_rank0, const LocalTopKPacket *pkt_rank1,
    const int32_t *draft_tokens, const float *draft_probs, const float *rand_u,
    int32_t num_draft_k, float temperature, int32_t eos_token_id,
    int32_t *accepted_tokens_out, int32_t *d_num_accept_out,
    uint32_t *d_stop_flag_out, cudaStream_t stream);

} // namespace edgeng::kernels::sm86
