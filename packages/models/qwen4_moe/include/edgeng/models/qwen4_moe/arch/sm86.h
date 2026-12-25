#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "edgeng/kernels/arch/sm86.h"
#include "edgeng/models/qwen4_moe/arch_ops.h"

namespace edgeng::models::qwen4_moe {

// sm_86 strongly-typed Qwen4 KV / Indexer / Draft LMHead representations.
struct Sm86Qwen4Traits {
  static constexpr int32_t kSm = 86;
  static constexpr const char *kName = "sm86";

  using KvElem = int8_t;
  using KvScale = float;
  using IdxElem = int8_t;
  using IdxScale = float;

  struct PagedKvCache {
    int8_t *k_cache = nullptr;
    float *k_scales = nullptr;
    int8_t *v_cache = nullptr;
    float *v_scales = nullptr;
    int32_t num_pages = 0;
    const uint8_t *host_kv_uva = nullptr;
    size_t host_page_stride = 0;
  };

  struct DraftLmHeadWeights {
    int32_t out_features = 0;
    int32_t in_features = 0;
    uint4 *w_q4 = nullptr;
    __nv_bfloat16 *w_scales = nullptr;
    bool is_valid() const { return w_q4 != nullptr && w_scales != nullptr; }
  };
};
static_assert(Qwen4Traits<Sm86Qwen4Traits>);

// Concrete `final` sm_86 Qwen4 model-specific kernel backend.
class Sm86Qwen4Backend final
    : public Qwen4BackendBase<kernels::Sm86KernelBackend, Sm86Qwen4Traits> {
public:
  Qwen4DraftLmHeadFootprint draft_lm_head_footprint(int32_t N,
                                                    int32_t K) const override;
  DraftLmHeadWeights bind_draft_lm_head(int32_t N, int32_t K, void *data,
                                        void *scales) const override {
    return DraftLmHeadWeights{N, K, static_cast<uint4 *>(data),
                              static_cast<__nv_bfloat16 *>(scales)};
  }

  // --- Full Attention & QSA Sparse Indexer ---
  Status launch_qknorm_mrope_kv_append(const AppendArgs &args,
                                       cudaStream_t stream) const override;
  Status launch_indexer_prep_from_proj(const IndexerPrepProjArgs &args,
                                       cudaStream_t stream) const override;
  Status launch_indexer_prep(const IndexerPrepArgs &args,
                             cudaStream_t stream) const override;
  Status launch_indexer_topk_blocks(const IdxTopKArgs &args,
                                    cudaStream_t stream) const override;
  Status launch_indexer_topk_blocks_batch(const IdxTopKBatchArgs &args,
                                          cudaStream_t stream) const override;
  Status launch_kv_flash_decode(const FlashDecodeArgs &args,
                                cudaStream_t stream) const override;
  Status launch_kv_flash_decode_batch(const FlashDecodeBatchArgs &args,
                                      cudaStream_t stream) const override;
  Status
  launch_kv_prefill_attn(const KvElem *q_quant, const KvScale *q_scales,
                         const __nv_bfloat16 *q_gate, const PagedKvCache &kv,
                         const int32_t *page_table, int32_t kv_len,
                         int32_t num_tokens, __nv_bfloat16 *out_bf16,
                         const QuantAct *out_quant, const SparseAttnConfig &cfg,
                         cudaStream_t stream,
                         const SparseAttnWs *ws = nullptr) const override;

  // --- Qwen4 Quantized mHC & GatedResidual ---
  Status launch_mhc_quant_pre_mix(
      __nv_bfloat16 *x_hc, const __nv_bfloat16 *norm_weight,
      const __nv_bfloat16 *block_inject_w, const LinearWeight &down,
      const LinearWeight &up, __nv_bfloat16 *sub_in, float *alpha_inj,
      int32_t num_tokens, float eps, float weight_offset, const MhcWs &ws,
      cudaStream_t stream) const override;
  Status launch_mhc_post_inject_and_pre_mix(
      const __nv_bfloat16 *x_hc_in, __nv_bfloat16 *x_hc_out,
      const __nv_bfloat16 *sub_out, const __nv_bfloat16 *peer_out,
      const __nv_bfloat16 *shared_out, const float *shared_gate_logit,
      const float *prev_alpha_inj, const __nv_bfloat16 *next_norm_weight,
      const __nv_bfloat16 *next_block_inject_w, const LinearWeight &next_down,
      const LinearWeight &next_up, __nv_bfloat16 *next_sub_in,
      float *next_alpha_inj, int32_t num_tokens, float eps, float weight_offset,
      const MhcWs &ws, cudaStream_t stream) const override;
  Status launch_shortk_silu_linear(const __nv_bfloat16 *x_bf16, float pre_scale,
                                   __nv_bfloat16 *out_bf16, int32_t M,
                                   const LinearWeight &weights,
                                   cudaStream_t stream) const override;
  Status launch_gated_residual(const GatedResArgs &args,
                               cudaStream_t stream) const override;

  // --- Qwen4 Shared Expert MLP, MTP & Draft LMHead ---
  Status launch_shared_mlp(const QuantAct &x, const __nv_bfloat16 *x_bf16,
                           const LinearWeight &gate_up_w,
                           const LinearWeight &down_w,
                           const __nv_bfloat16 *shared_gate_w,
                           __nv_bfloat16 *shared_out, float *shared_gate_logit,
                           int32_t num_tokens, const SharedMlpWs &ws,
                           const kernels::LinearWorkspace *lin_ws,
                           cudaStream_t stream) const override;
  Status launch_mtp_input_fuse(const __nv_bfloat16 *embed_bf16,
                               const __nv_bfloat16 *hc_last_bf16,
                               const __nv_bfloat16 *pre_fc_norm_emb_w,
                               const __nv_bfloat16 *pre_fc_norm_hid_w,
                               const LinearWeight &fc_embedding,
                               const LinearWeight &fc_hidden,
                               __nv_bfloat16 *out_mtp_hc, int32_t num_tokens,
                               float eps, const MtpFuseWs &ws,
                               const kernels::LinearWorkspace *lin_ws,
                               cudaStream_t stream) const override;
  Status launch_mtp_experts(const MtpExpertsArgs &args,
                            cudaStream_t stream) const override;
  Status quantize_draft_lm_head_bf16_rows(const __nv_bfloat16 *w_bf16,
                                          DraftLmHeadWeights &dst,
                                          int32_t row_offset, int32_t chunk_n,
                                          cudaStream_t stream) const override;
  Status launch_draft_lm_head_gemv(const QuantAct &x, __nv_bfloat16 *out_bf16,
                                   const DraftLmHeadWeights &w,
                                   cudaStream_t stream,
                                   int32_t M = 1) const override;

  // --- Qwen4 DFlash2 Quantized & Tensor-Core Kernels ---
  Status launch_dflash2_rmsnorm(const __nv_bfloat16 *x,
                                __nv_bfloat16 *residual_inout,
                                const __nv_bfloat16 *weight,
                                __nv_bfloat16 *out_bf16,
                                const QuantAct *out_quant, int32_t num_tokens,
                                int32_t hidden_size, float eps,
                                cudaStream_t stream) const override;
  Status launch_dflash2_swiglu(const __nv_bfloat16 *gate_up,
                               __nv_bfloat16 *out_bf16,
                               const QuantAct *out_quant, int32_t num_tokens,
                               int32_t intermediate_size,
                               cudaStream_t stream) const override;
  Status launch_dflash2_grouped_conv(const GroupedConvArgs &args,
                                     cudaStream_t stream) const override;
  Status launch_dflash2_sliding_attn(const DFlash2SlidingAttnArgs &args,
                                     cudaStream_t stream) const override;
};

} // namespace edgeng::models::qwen4_moe
