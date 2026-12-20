#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "edgeng/kernels/sm86/sparse_attn.h"
#include "edgeng/spi/types.h"

namespace edgeng::models::qwen4_moe {

struct Qwen4PrefixCacheConfig {
  bool enabled = true;
  int32_t max_gpu_entries = 16;    // ~31 MiB/entry/GPU (~498 MiB/GPU)
  int32_t max_host_entries = 64;   // Pinned Host RAM recurrent snapshot slots
  int32_t max_gpu_kv_pages = 4096; // 4096 x 16 = 65,536 unique GPU KV tokens
  int32_t max_host_kv_pages = 0;   // Pinned Host RAM Tier-2 KV page pool
  int32_t min_prefix_tokens = 32;
};

struct Qwen4PrefixCacheStats {
  uint64_t lookups = 0;
  uint64_t gpu_hits = 0;
  uint64_t host_hits = 0;
  uint64_t zero_copy_kv_hits = 0;
  uint64_t saves = 0;
  uint64_t evictions = 0;
  uint64_t total_matched_tokens = 0;
  int32_t active_entries = 0;
  int32_t used_kv_pages = 0;
  int32_t used_host_kv_pages = 0;
  int32_t max_gpu_kv_pages = 0;
  int32_t max_host_kv_pages = 0;
  int32_t max_host_entries = 0;
  size_t gpu_bytes_per_rank = 0;
  size_t host_bytes_total = 0;
};

// Lightweight per-rank device pointer view bound once during engine init.
struct RankStatePointers {
  int rank = 0;
  int device_id = 0;
  int32_t num_gdn_layers = 0;
  int32_t gdn_hv_local = 0;
  int32_t gdn_dqkv_local = 0;
  int32_t num_attn_layers = 0; // 10 main + (1 MTP if present)
  int32_t attn_hkv_local = 1;
  int32_t attn_head_dim = 256;
  int32_t max_seq_pages = 0;
  bool has_mtp = false;

  std::vector<float *> gdn_states;
  std::vector<__nv_bfloat16 *> gdn_convs;
  __nv_bfloat16 *ple_conv_state = nullptr;
  __nv_bfloat16 *last_hc = nullptr;

  std::vector<int8_t *> k_cache;
  std::vector<int8_t *> v_cache;
  std::vector<float *> k_scales;
  std::vector<float *> v_scales;
  std::vector<int8_t *> k_comp_i8;
  std::vector<float *> k_comp_scale;
  std::vector<float *> k_raw_ring;
  std::vector<int32_t *> k_pos_ring;
};

// Image alignment signature included in prefix cache keys so different images
// occupying identical `<|image_pad|>` positions never collide.
struct PrefixImageSig {
  uint64_t image_hash = 0;
  int32_t token_offset = 0;
  int32_t num_tokens = 0;

  bool operator==(const PrefixImageSig &o) const {
    return image_hash == o.image_hash && token_offset == o.token_offset &&
           num_tokens == o.num_tokens;
  }
};

struct PrefixMatchResult {
  bool hit = false;
  bool from_host_tier = false;
  int32_t entry_id = -1;
  int32_t matched_tokens = 0;
  int32_t next_text_pos = 0;
  int32_t mrope_pos_delta = 0;
  std::array<int32_t, 2> ple_ctx = {248044, 248044};
};

// Two-tier GPU + Pinned Host RAM Prefix Cache for hybrid Qwen4-MoE:
//   - Deduplicated 16-token Paged GPU KV Pool shared across all 10 Main + 1 MTP
//     Full-Attention layers (radix prefix-hashed + refcounted, zero
//     duplication)
//   - Fixed-slab GPU Recurrent Snapshot Pool (30L GDN states/convs + PLE conv +
//     last_hc + boundary tail pages + indexer ring tails) with LRU demotion to
//     Pinned Host RAM
//   - Single-launch vectorized CUDA save/restore kernels (<0.1 ms GPU restore)
class Qwen4PrefixCache {
public:
  Qwen4PrefixCache();
  ~Qwen4PrefixCache();

  Qwen4PrefixCache(const Qwen4PrefixCache &) = delete;
  Qwen4PrefixCache &operator=(const Qwen4PrefixCache &) = delete;

  Status init(const Qwen4PrefixCacheConfig &cfg,
              const std::vector<RankStatePointers> &rank_ptrs);

  // Multi-slot initializer: `rank_slot_ptrs[rank][slot_id]` binds all
  // concurrent active sequence slots (`0..max_batch_slots-1`) on each GPU.
  Status init_multi_slot(
      const Qwen4PrefixCacheConfig &cfg,
      const std::vector<std::vector<RankStatePointers>> &rank_slot_ptrs);

  void clear();

  // Finds the longest cached prefix of `tokens[0..num_tokens-1]` strictly
  // shorter than `num_tokens` (so at least 1 suffix token executes LMHead).
  PrefixMatchResult lookup(const int32_t *tokens, int32_t num_tokens,
                           const std::vector<PrefixImageSig> &img_sigs);

  // Restores a previously matched entry onto `(rank, slot_id)` on `stream`.
  // Set `skip_full_kv_copy = true` when the active KV slots [0..matched-1]
  // already hold the exact same prefix (zero-copy active-KV fast path).
  Status restore_rank(int rank, int32_t entry_id, bool skip_full_kv_copy,
                      cudaStream_t stream, int32_t slot_id = 0);

  // Prepares metadata and allocates KV/recurrent slots for saving a checkpoint
  // at `tokens[0..num_tokens-1]`. Returns `entry_id` (>=0) to pass to
  // `save_rank(...)`, or -1 if already cached / skipped.
  int32_t begin_save(const int32_t *tokens, int32_t num_tokens,
                     const std::vector<PrefixImageSig> &img_sigs,
                     int32_t next_text_pos, int32_t mrope_pos_delta,
                     const std::array<int32_t, 2> &ple_ctx);

  // Copies `(rank, slot_id)`'s active recurrent state and any newly allocated
  // KV pages into the prefix cache on `stream`.
  Status save_rank(int rank, int32_t entry_id, cudaStream_t stream,
                   int32_t slot_id = 0);

  // Commits visibility of `entry_id` after all ranks finish `save_rank`.
  void commit_save(int32_t entry_id);

  bool enabled() const { return cfg_.enabled && initialized_; }
  Qwen4PrefixCacheStats stats() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  Qwen4PrefixCacheConfig cfg_;
  bool initialized_ = false;
};

} // namespace edgeng::models::qwen4_moe
