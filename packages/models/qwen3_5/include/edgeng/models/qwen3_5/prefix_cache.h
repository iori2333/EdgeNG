#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <vector>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/memory/arena.h"
#include "edgeng/spi/types.h"

namespace edgeng::models::qwen3_5 {

struct PrefixImageSig {
  uint64_t image_hash = 0;
  int32_t token_offset = 0;
  int32_t num_tokens = 0;

  bool operator==(const PrefixImageSig &o) const = default;
};

struct Qwen35PrefixCacheConfig {
  bool enabled = true;
  int32_t total_gpu_kv_pages = 0;
  int32_t max_gpu_entries = 4;
  int32_t max_host_entries = 0;
  int32_t max_host_kv_pages = 0;
  int32_t min_prefix_tokens = 32;
  int32_t page_size = 16;
};

// Architecture-agnostic per-rank pointer view into KV pool & per-slot
// recurrent states, bound once at engine init().
struct Qwen35PrefixRankDesc {
  int32_t rank = 0;
  int32_t device_id = 0;
  int32_t num_gdn_layers = 0;
  int32_t gdn_hv_local = 0;
  int32_t gdn_dqkv_local = 0;
  int32_t hidden_size = 5120;
  int32_t num_kv_layers = 0; // 16 main + (1 MTP if present)
  int32_t attn_hkv_local = 2;
  int32_t attn_head_dim = 256;
  size_t kv_elem_bytes = 1;
  size_t kv_scale_bytes = 4;

  // Unified physical KV page pool slabs (indexed by layer)
  std::vector<uint8_t *> k_cache;
  std::vector<uint8_t *> v_cache;
  std::vector<uint8_t *> k_scales;
  std::vector<uint8_t *> v_scales;

  // Per-slot recurrent state pointers ([slot_id][layer])
  std::vector<std::vector<float *>> slot_gdn_s;
  std::vector<std::vector<__nv_bfloat16 *>> slot_gdn_conv;
  std::vector<__nv_bfloat16 *> slot_last_hidden;
};

struct Qwen35PrefixMatch {
  bool hit = false;
  bool from_host = false;
  int32_t matched_tokens = 0;
  int32_t mtp_kv_len = 0;
  int32_t mrope_pos_delta = 0;
};

struct Qwen35PrefixCacheStats {
  uint64_t lookups = 0;
  uint64_t gpu_hits = 0;
  uint64_t host_hits = 0;
  uint64_t saves = 0;
  uint64_t evictions = 0;
  uint64_t total_matched_tokens = 0;
  int32_t active_gpu_entries = 0;
  int32_t active_host_entries = 0;
  int32_t free_gpu_pages = 0;
  size_t gpu_snapshot_bytes_per_rank = 0;
  size_t host_bytes_total = 0;
};

// Two-tier (GPU zero-copy page-sharing + Pinned Host spill/restore) Prefix
// Cache and unified physical GPU KV page allocator for Qwen3.5.
class Qwen35PrefixCache {
public:
  Qwen35PrefixCache();
  ~Qwen35PrefixCache();

  Qwen35PrefixCache(const Qwen35PrefixCache &) = delete;
  Qwen35PrefixCache &operator=(const Qwen35PrefixCache &) = delete;

  Status init(const Qwen35PrefixCacheConfig &cfg,
              const std::vector<Qwen35PrefixRankDesc> &ranks);

  // Unified physical page pool operations (refcounted; evicts LRU cached
  // prefixes automatically when free pages run dry).
  Status allocate_pages(int32_t count, std::vector<int32_t> &out_pages);
  void release_pages(const std::vector<int32_t> &pages);
  int32_t available_pages() const;

  // Looks up the longest exact prefix match (strict prefix < num_tokens) and
  // restores its shared interior pages (zero-copy refcount++), COW tail page,
  // 48L GDN recurrent/conv states, and d_last_hidden into `slot_id`.
  Status lookup_and_restore(int32_t slot_id, const int32_t *token_ids,
                            int32_t num_tokens,
                            const std::vector<PrefixImageSig> &images,
                            std::vector<int32_t> &slot_page_table_out,
                            const std::vector<cudaStream_t> &rank_streams,
                            Qwen35PrefixMatch &match_out);

  // Saves a snapshot of `slot_id` at prefix `[0 .. prefix_tokens - 1]`:
  // pins interior full pages (`0 .. (prefix_tokens - 1)/16 - 1`) via refcount++
  // and snapshots the COW tail page + 48L GDN states + d_last_hidden.
  Status save_snapshot(int32_t slot_id, const int32_t *token_ids,
                       int32_t prefix_tokens, int32_t mtp_kv_len,
                       int32_t mrope_pos_delta,
                       const std::vector<PrefixImageSig> &images,
                       const std::vector<int32_t> &slot_page_table,
                       const std::vector<cudaStream_t> &rank_streams);

  void clear();
  bool is_enabled() const { return cfg_.enabled; }
  const Qwen35PrefixCacheStats &stats() const { return stats_; }

  static size_t estimate_gpu_snapshot_bytes(const Qwen35PrefixRankDesc &r,
                                            int32_t page_size);
  static size_t estimate_page_bytes_per_rank(const Qwen35PrefixRankDesc &r,
                                             int32_t page_size);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  Qwen35PrefixCacheConfig cfg_;
  Qwen35PrefixCacheStats stats_;
};

} // namespace edgeng::models::qwen3_5
