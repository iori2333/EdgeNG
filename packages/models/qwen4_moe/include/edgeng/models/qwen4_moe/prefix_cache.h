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
  bool prefix_caching_enabled = true; // false -> physical page pool only
  int32_t total_gpu_kv_pages = 0;     // Unified physical GPU KV page pool size
  int32_t max_gpu_entries = 8;        // Tier-1 GPU GDN recurrent snapshots
  int32_t max_host_entries = 0;       // Tier-2 Pinned Host recurrent snapshots
  int32_t max_host_kv_pages = 0;      // Tier-2 Pinned Host spilled KV pages
  int32_t min_prefix_tokens = 32;
};

struct Qwen4PrefixCacheStats {
  uint64_t lookups = 0;
  uint64_t gpu_hits = 0;
  uint64_t host_hits = 0;
  uint64_t saves = 0;
  uint64_t evictions = 0;
  uint64_t total_matched_tokens = 0;
  int32_t active_entries = 0;
  int32_t total_gpu_kv_pages = 0;
  int32_t active_gpu_kv_pages = 0;
  int32_t cached_gpu_kv_pages = 0;
  int32_t free_gpu_kv_pages = 0;
  int32_t used_host_kv_pages = 0;
  int32_t max_host_kv_pages = 0;
  int32_t max_host_entries = 0;
  size_t gpu_snapshot_bytes_per_rank = 0;
  size_t host_bytes_total = 0;
};

// Lightweight per-rank, per-slot device pointer view bound once during init.
// All slots on a rank share the same unified physical KV page pool pointers
// (`k_cache`, `v_cache`, `k_scales`, `v_scales`, `k_comp_i8`, `k_comp_scale`),
// while recurrent states and indexer raw rings remain per-slot.
struct RankStatePointers {
  int rank = 0;
  int device_id = 0;
  int32_t num_gdn_layers = 0;
  int32_t gdn_hv_local = 0;
  int32_t gdn_dqkv_local = 0;
  int32_t num_attn_layers = 0; // 10 main + (1 MTP if present)
  int32_t attn_hkv_local = 1;
  int32_t attn_head_dim = 256;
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

// Unified Physical Paged KV Pool + Zero-Copy Two-Tier Prefix Cache:
//   - Manages ONE shared GPU physical 16-token KV page pool across all active
//     batch slots and cached prefixes (zero separate prefix KV arena, zero D2D
//     KV copy on save or GPU hit).
//   - Unreferenced cached pages (`active_ref == 0`) remain hot in GPU VRAM and
//     are evicted LRU (spilling D2H to Tier-2 Pinned Host RAM when configured)
//     whenever active requests require physical pages.
//   - Stores 30L GDN recurrent state + 1 partial boundary tail page in a small
//     Tier-1 GPU / Tier-2 Pinned Host snapshot pool.
class Qwen4PrefixCache {
public:
  Qwen4PrefixCache();
  ~Qwen4PrefixCache();

  Qwen4PrefixCache(const Qwen4PrefixCache &) = delete;
  Qwen4PrefixCache &operator=(const Qwen4PrefixCache &) = delete;

  // Initializes single-slot state pointers (one entry per GPU rank).
  Status init(const Qwen4PrefixCacheConfig &cfg,
              const std::vector<RankStatePointers> &rank_ptrs);

  // Initializes multi-slot state pointers (`rank_slot_ptrs[rank][slot_id]`).
  Status init_multi_slot(
      const Qwen4PrefixCacheConfig &cfg,
      const std::vector<std::vector<RankStatePointers>> &rank_slot_ptrs);

  bool initialized() const { return initialized_; }
  bool prefix_caching_enabled() const {
    return initialized_ && cfg_.prefix_caching_enabled &&
           cfg_.max_gpu_entries > 0;
  }

  int32_t total_gpu_pages() const { return cfg_.total_gpu_kv_pages; }
  int32_t available_gpu_pages() const;

  // Allocates `count` private physical GPU pages (`active_ref = 1`), evicting
  // LRU `active_ref == 0` cached pages (spilling D2H to Tier-2 Host RAM if
  // configured) as needed. Atomic: fails cleanly if `< count` pages available.
  Status allocate_pages(int32_t count, std::vector<int32_t> &phys_out);

  // Releases physical GPU pages held by a slot (`active_ref--`). Pages still
  // indexed in the prefix cache move to the evictable LRU list; private pages
  // return immediately to the free list.
  void release_pages(const std::vector<int32_t> &phys_pages);

  // Looks up the longest strictly-shorter cached prefix (< num_tokens), pins
  // all GPU-resident full pages zero-copy, promotes any Host-spilled pages and
  // Host snapshots H2D, and allocates 1 fresh COW private page for the partial
  // boundary tail. On hit, `pinned_full_pages_out` holds full page physical IDs
  // `[0 .. full_pages-1]` and `tail_phys_page_out` holds the COW tail page ID.
  PrefixMatchResult lookup_and_pin(const int32_t *tokens, int32_t num_tokens,
                                   const std::vector<PrefixImageSig> &img_sigs,
                                   std::vector<int32_t> &pinned_full_pages_out,
                                   int32_t &tail_phys_page_out);

  // Restores GDN recurrent states, conv states, PLE conv, last_hc, ring tails,
  // and the 1 boundary tail page into `tail_phys_page` on `rank` / `slot_id`
  // (zero full-page KV copies!).
  Status restore_rank(int rank, int32_t entry_id, int32_t tail_phys_page,
                      cudaStream_t stream, int32_t slot_id = 0);

  // Registers full immutable physical pages `slot_page_table[0..full_pages-1]`
  // in-place in the prefix index (zero D2D copy!) and reserves a GPU snapshot
  // slot for the GDN recurrent state + 1 boundary tail page. Returns entry_id
  // >= 0 if `save_rank()` + `commit_save()` should run, or -1 if already cached
  // or skipped.
  int32_t begin_save_paged(const int32_t *tokens, int32_t num_tokens,
                           const std::vector<PrefixImageSig> &img_sigs,
                           const std::vector<int32_t> &slot_page_table,
                           int32_t next_text_pos, int32_t mrope_pos_delta,
                           const std::array<int32_t, 2> &ple_ctx);

  // Saves GDN recurrent states, conv states, PLE conv, last_hc, ring tails, and
  // the 1 boundary tail page for `entry_id` on `rank` / `slot_id`.
  Status save_rank(int rank, int32_t entry_id, cudaStream_t stream,
                   int32_t slot_id = 0);

  void commit_save(int32_t entry_id);

  // Clears all cached prefix metadata and returns all unreferenced (`active_ref
  // == 0`) GPU pages to the free list (active running slots remain untouched).
  void clear();

  Qwen4PrefixCacheStats stats() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  Qwen4PrefixCacheConfig cfg_;
  bool initialized_ = false;
};

} // namespace edgeng::models::qwen4_moe
