#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "edgeng/spi/types.h"

namespace edgeng::kernels {

constexpr int32_t kTp2TopK = 32;
constexpr int32_t kTp2MergedTopK = 2 * kTp2TopK;

// Compact TP2 per-token Top-32 + LogSumExp packet (264 bytes/token).
struct LocalTopKPacket {
  float log_sum_exp;
  float max_logit;
  float topk_logits[kTp2TopK];
  int32_t topk_ids[kTp2TopK];
};

// Optional caller-owned scratch, one entry per token, enabling multi-CTA
// parallel Top-K reduction on large vocab shards.
struct LocalTopKWorkspace {
  uint32_t keys[32][kTp2TopK];
  float maxima[32];
  float sums[32];
};

// Optional CUDA-Graph-safe device overrides, top_k/top_p filtering, and sparse
// proposal distribution for unbiased speculative rejection sampling.
struct Tp2MtpSampleOptions {
  const float *d_temperature = nullptr;
  const float *d_top_p = nullptr;
  const int32_t *d_top_k = nullptr;
  float top_p = 1.0f;
  int32_t top_k = 0;
  const float *rand_u_resample = nullptr;
  const int32_t *draft_cand_ids = nullptr;
  const float *draft_q_rows = nullptr;
  int32_t draft_top_k = 0;

  // Optional draft-mode outputs (written when num_draft_k == 0):
  //   - d_sampled_prob_out: exact normalized draft probability q(sampled_tok)
  //   - d_out_cand_ids / d_out_q_rows: sorted top-`out_top_k` candidate IDs and
  //     normalized draft probabilities for unbiased residual resampling
  //     norm(max(0, p - q)) during verification.
  float *d_sampled_prob_out = nullptr;
  int32_t *d_out_cand_ids = nullptr;
  float *d_out_q_rows = nullptr;
  int32_t out_top_k = 0;
};

// Architecture-agnostic TP2 local Top-32 + LogSumExp reduction (shared across
// sm_86 / sm_89 / sm_120).
Status tp2_local_topk(const __nv_bfloat16 *logits_bf16,
                      const int32_t *perm_to_orig, int32_t vocab_offset,
                      int32_t num_tokens, int32_t vocab_local,
                      LocalTopKPacket *out_packets,
                      LocalTopKWorkspace *workspace, cudaStream_t stream);

// Architecture-agnostic TP2 merge + device-side MTP/DFlash2 rejection sampling.
Status tp2_merge_and_mtp_sample(
    const LocalTopKPacket *pkt_rank0, const LocalTopKPacket *pkt_rank1,
    const int32_t *draft_tokens, const float *draft_probs, const float *rand_u,
    int32_t num_draft_k, float temperature, int32_t eos_token_id,
    int32_t *accepted_tokens_out, int32_t *d_num_accept_out,
    uint32_t *d_stop_flag_out, const Tp2MtpSampleOptions &opts,
    cudaStream_t stream);

} // namespace edgeng::kernels
