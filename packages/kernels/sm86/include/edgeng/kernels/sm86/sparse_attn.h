#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "edgeng/spi/types.h"

namespace edgeng::kernels::sm86 {

constexpr int32_t kKvPageSize = 16; // 16 tokens/page (4x compress_ratio=4)

// Full Attention + Sparse Indexer configuration (Qwen4-35B-A3B TP2 defaults).
struct SparseAttnConfig {
  int32_t num_q_heads = 8;  // 16 global / 2 TP2
  int32_t num_kv_heads = 1; //  2 global / 2 TP2 (GQA 8:1)
  int32_t head_dim = 256;
  int32_t rotary_dim = 64;                 // 25% of 256
  int32_t mrope_section[3] = {11, 11, 10}; // 11+11+10 = 32 pairs = 64 dims
  float rope_theta = 10000000.0f;
  float rms_norm_eps = 1e-6f;
  float rms_weight_offset = 1.0f; // Qwen4 (1 + weight) RMSNorm
  float softmax_scale = 0.0625f;  // 1.0f / sqrt(256.0f)

  // Sparse Indexer parameters (active when seq_len > indexer_budget).
  int32_t indexer_n_heads = 4;
  int32_t indexer_head_dim = 128;
  int32_t indexer_compress_ratio = 4;
  int32_t indexer_budget = 2048; // 512 compressed 4-token blocks

  // Optional row strides (in elements) when Q/Gate/K/V live inside one fused
  // projection buffer (e.g. [T, 4608]); 0 -> tightly packed default stride.
  int32_t q_row_stride = 0;
  int32_t kv_row_stride = 0;
  int32_t gate_row_stride = 0;
};

// Paged Symmetric INT8 KV Cache view (per layer, per GPU).
// Layout: [num_pages, H_kv, kKvPageSize(16), D(256)]
// Optional UVA Host Cold-Page Fusion: when `host_kv_uva != nullptr` and
// `host_page_stride > 0`, negative `page_table` entries `p < 0` address cold
// Host Pinned UVA page `hp = -(p + 1)` packed as
// `[k_i8(H_kv*16*D), v_i8(H_kv*16*D), k_sc(H_kv*16), v_sc(H_kv*16), ...]`,
// fused directly into Tensor Core FlashDecoding with zero VRAM staging copy.
struct PagedInt8KvCache {
  int8_t *k_cache = nullptr;
  float *k_scales = nullptr; // [num_pages, H_kv, kKvPageSize]
  int8_t *v_cache = nullptr;
  float *v_scales = nullptr; // [num_pages, H_kv, kKvPageSize]
  int32_t num_pages = 0;
  const uint8_t *host_kv_uva = nullptr;
  size_t host_page_stride = 0;
};

// Scratch workspace for Split-KV FlashDecoding & Sparse Indexer (Graph-safe).
struct SparseAttnWorkspace {
  // Split-KV partial accumulators: [max_T, H_q, max_splits, D] & [max_T, H_q,
  // max_splits]
  float *split_o = nullptr;
  float *split_m = nullptr;
  float *split_l = nullptr;
  __nv_bfloat16 *combine_bf16 =
      nullptr; // [max_T, H_q * D] scratch if out_bf16==nullptr
  uint32_t *combine_sync =
      nullptr; // Optional [max_T * 2] zero-init sync for fused multi-SM quant
  int32_t max_splits = 64;

  // Sparse Indexer scratch: scores [max_T, max_comp_blocks] & selected [max_T,
  // 512]
  float *idx_scores = nullptr;
  int32_t *selected_blocks = nullptr;
  uint32_t *idx_scratch =
      nullptr; // Optional [max_T * 272] zero-init scratch for multi-SM Top-K
  int32_t max_comp_blocks = 0;
};

// Stage 1: Fused Q/K Per-Head RMSNorm + 25% Interleaved MRoPE + Per-Token/Head
// INT8 Quantization (writes Q_i8 + Q_scales and appends K_i8/V_i8 to Paged KV).
//   q_in:         [T, H_q, D] BF16
//   k_in:         [T, H_kv, D] BF16
//   v_in:         [T, H_kv, D] BF16
//   q_norm_w:     [D] BF16
//   k_norm_w:     [D] BF16
//   pos_ids:      [3, T] int32 (T, H, W positions for MRoPE; identical for
//   text) slot_mapping: [T] int32 (physical token slot = page_id * 16 + offset)
//   q_i8_out:     [T, H_q, D] INT8
//   q_scales_out: [T, H_q] FP32
Status launch_qknorm_mrope_int8_kv_append(
    const __nv_bfloat16 *q_in, const __nv_bfloat16 *k_in,
    const __nv_bfloat16 *v_in, const __nv_bfloat16 *q_norm_w,
    const __nv_bfloat16 *k_norm_w, const int32_t *pos_ids,
    const int32_t *slot_mapping, int8_t *q_i8_out, float *q_scales_out,
    PagedInt8KvCache &kv, int32_t num_tokens, const SparseAttnConfig &cfg,
    cudaStream_t stream, bool kv_only = false,
    const int32_t *d_valid_accept = nullptr, int32_t pos_stride = 0,
    int32_t pos_offset = 0);

// Stage 2 (Long Context > 2048): Sparse Indexer INT8 Scoring + Top-K Block
// Selection. Always includes the most recent `local_keep_blocks` (e.g. 32 = 128
// tokens) + highest-scoring historical blocks up to `top_k_blocks` (512).
// When `shared_across_tokens` is true (MTP Verify T=2..8), pools max score
// across tokens and outputs a single shared block list [1, top_k_blocks] in
// ws.selected_blocks for batched shared-block FlashDecoding!
//   q_idx_i8:     [T, 4, 128] INT8
//   q_idx_scales: [T, 4] FP32
//   q_idx_w:      [T, 4] FP32 (per-head indexer weights, nullable -> 1.0)
//   k_comp_i8:    [num_comp_blocks, 128] INT8 (4-token compressed keys)
//   k_comp_scale: [num_comp_blocks] FP32
//   selected_out: [T (or 1 if shared_across_tokens), top_k_blocks] int32
Status launch_indexer_topk_blocks(
    const int8_t *q_idx_i8, const float *q_idx_scales, const float *q_idx_w,
    const int8_t *k_comp_i8, const float *k_comp_scale, int32_t num_tokens,
    int32_t num_comp_blocks, int32_t top_k_blocks, int32_t local_keep_blocks,
    SparseAttnWorkspace &ws, const SparseAttnConfig &cfg, cudaStream_t stream,
    bool shared_across_tokens = false, const int32_t *d_kv_len_before = nullptr,
    const int32_t *page_table = nullptr);

// Descriptor for uniform-W multi-slot batched Indexer + FlashDecode (B=2..4).
struct SparseAttnBatchDesc {
  const int32_t *page_tables[4] = {nullptr, nullptr, nullptr, nullptr};
  int32_t kv_lens[4] = {0, 0, 0, 0};
  int32_t num_comp_blocks[4] = {0, 0, 0, 0};
  int32_t batch_size = 1;
  int32_t score_row_stride = 0; // ws.max_comp_blocks
};

// Batched Sparse Indexer (1 scoring launch + 1 Top-K hist launch across all B
// slots in parallel on the unified physical KV pool!).
Status launch_indexer_topk_blocks_batch(
    const int8_t *q_idx_i8, const float *q_idx_scales, const float *q_idx_w,
    const int8_t *k_comp_i8, const float *k_comp_scale, int32_t tokens_per_slot,
    int32_t max_comp_blocks_bucket, int32_t top_k_blocks,
    int32_t local_keep_blocks, const SparseAttnBatchDesc &batch,
    SparseAttnWorkspace &ws, const SparseAttnConfig &cfg, cudaStream_t stream,
    const int32_t *d_kv_lens_before = nullptr);

// Batched Split-KV FlashDecode + single-launch Combine across all B slots
// (B * W <= 8, uniform dense or uniform sparse across slots).
Status launch_int8_kv_flash_decode_batch(
    const int8_t *q_i8, const float *q_scales, const __nv_bfloat16 *q_gate,
    const PagedInt8KvCache &kv, const SparseAttnBatchDesc &batch,
    int32_t kv_len_bucket, const int32_t *selected_blocks,
    int32_t num_selected_blocks, int32_t tokens_per_slot,
    __nv_bfloat16 *out_bf16, int8_t *out_int8, float *out_scales,
    SparseAttnWorkspace &ws, const SparseAttnConfig &cfg, cudaStream_t stream,
    const int32_t *d_kv_lens_before = nullptr);

// Stage 3A (Decode T=1 & MTP Verify T=2..8): Split-KV Dual-INT8 TC
// FlashDecoding with GQA 8:1 KV-share + Fused Sigmoid Output Gate + Optional
// Dynamic INT8 Quantization for W8A8 o_proj!
//   page_table:             [max_pages] int32 (logical page -> physical page)
//   kv_len:                 total valid KV tokens (including current T tokens)
//   selected_blocks:        nullable [T (or 1 if shared_selected_blocks),
//                           num_selected_blocks] int32; when non-null, attends
//                           sparsely ONLY to those 4-token compressed blocks!
//   shared_selected_blocks: when true (and T <= 8), shares selected_blocks[0..]
//                           across all T verify tokens to load KV cache ONCE!
//   q_gate:                 [T, H_q, D] BF16 (Sigmoid output gate, nullable)
//   out_bf16:               [T, H_q * D] BF16 (nullable)
//   out_int8:               [T, H_q * D] INT8 (nullable)
//   out_scales:             [T] FP32 (required when out_int8 != nullptr)
Status launch_int8_kv_flash_decode(
    const int8_t *q_i8, const float *q_scales, const __nv_bfloat16 *q_gate,
    const PagedInt8KvCache &kv, const int32_t *page_table, int32_t kv_len,
    const int32_t *selected_blocks, int32_t num_selected_blocks,
    int32_t num_tokens, __nv_bfloat16 *out_bf16, int8_t *out_int8,
    float *out_scales, SparseAttnWorkspace &ws, const SparseAttnConfig &cfg,
    cudaStream_t stream, bool shared_selected_blocks = false,
    const int32_t *d_kv_len_before = nullptr);

// Stage 3B (Prefill T >= 16): Causal FlashAttention-2 with sm_86 INT8 Tensor
// Core QK^T (mma.m16n8k32.s32.s8, 238 TOPS!) + BF16 TC PV + Fused Sigmoid Gate.
//   q_i8:       [T, H_q, D] INT8
//   q_scales:   [T, H_q] FP32
//   q_gate:     [T, H_q, D] BF16 (nullable)
//   kv_len:     total KV length (for prefix-cached prefill, kv_len >= T;
//               token t attends to [0 .. kv_len - T + t])
Status launch_int8_kv_prefill_attn(
    const int8_t *q_i8, const float *q_scales, const __nv_bfloat16 *q_gate,
    const PagedInt8KvCache &kv, const int32_t *page_table, int32_t kv_len,
    int32_t num_tokens, __nv_bfloat16 *out_bf16, int8_t *out_int8,
    float *out_scales, const SparseAttnConfig &cfg, cudaStream_t stream);

} // namespace edgeng::kernels::sm86
