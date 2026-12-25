#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "edgeng/models/qwen4_moe/arch_ops.h"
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
  uint64_t zombie_entries_reclaimed = 0;
  uint64_t proactive_d2h_pages = 0;
  uint64_t lazy_d2h_pages = 0;
  uint64_t active_offload_pages = 0;
  uint64_t sparse_promote_pages = 0;
  uint64_t total_matched_tokens = 0;
  int32_t active_entries = 0;
  int32_t total_gpu_kv_pages = 0;
  int32_t active_gpu_kv_pages = 0;
  int32_t cached_gpu_kv_pages = 0;
  int32_t free_gpu_kv_pages = 0;
  int32_t active_host_kv_pages = 0;
  int32_t used_host_kv_pages = 0;
  int32_t max_host_kv_pages = 0;
  int32_t max_host_entries = 0;
  size_t gpu_snapshot_bytes_per_rank = 0;
  size_t host_bytes_total = 0;
};

// Lightweight per-rank, per-slot device pointer view bound once during init.
// All slots on a rank share the same unified physical KV page pool pointers
// (`k_cache`, `v_cache`, `k_scales`, `v_scales`, `k_comp`, `k_comp_scale`)
// stored as architecture-agnostic byte slabs, while recurrent states and
// indexer raw rings remain per-slot.
struct RankStatePointers {
  int rank = 0;
  int device_id = 0;
  int32_t num_gdn_layers = 0;
  int32_t gdn_hv_local = 0;
  int32_t gdn_dqkv_local = 0;
  int32_t num_attn_layers = 0; // 10 main + (1 MTP if present)
  int32_t attn_hkv_local = 1;
  int32_t attn_head_dim = 256;
  size_t kv_elem_bytes = 1;
  size_t kv_scale_bytes = 4;
  size_t idx_elem_bytes = 1;
  size_t idx_scale_bytes = 4;
  // Total page capacity of `k_comp` / `k_comp_scale` in GPU VRAM. When
  // >= `total_gpu_kv_pages + max_host_kv_pages`, every D2H page offload also
  // mirrors its compressed indexer key into GPU slot `total_gpu_kv_pages +
  // host_page_id` so Indexer Top-K stays 100% HBM-resident.
  int32_t k_comp_capacity_pages = 0;
  bool has_mtp = false;

  std::vector<float *> gdn_states;
  std::vector<__nv_bfloat16 *> gdn_convs;
  __nv_bfloat16 *ple_conv_state = nullptr;
  __nv_bfloat16 *last_hc = nullptr;

  std::vector<uint8_t *> k_cache;
  std::vector<uint8_t *> v_cache;
  std::vector<uint8_t *> k_scales;
  std::vector<uint8_t *> v_scales;
  std::vector<uint8_t *> k_comp;
  std::vector<uint8_t *> k_comp_scale;
  std::vector<float *> k_raw_ring;
  std::vector<int32_t *> k_pos_ring;

  // Optional per-slot DFlash2 sliding-window KV ring buffer (fixed size,
  // independent of sequence length).
  void *dflash2_kv_ring = nullptr;
  size_t dflash2_kv_bytes = 0;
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
  bool async_pending = false;   // True when H2D layer-wise restore is deferred
  int32_t direct_uva_pages = 0; // Pages bound directly as Host UVA (`-(hp+1)`)
  int32_t promoted_host_pages = 0; // Host pages promoted H2D back to GPU HBM
  int32_t entry_id = -1;
  int32_t matched_tokens = 0;
  int32_t next_text_pos = 0;
  int32_t mrope_pos_delta = 0;
  std::array<int32_t, 2> ple_ctx = {248044, 248044};
};

// Controls Tier-2 Host prefix hit promotion vs Direct-UVA binding.
struct PrefixLookupOptions {
  bool defer_host_h2d = false;
  bool force_direct_uva = false;
  // When true (and GPU k_comp mirror slots are provisioned), automatically
  // keeps cold middle Host-only pages in Host UVA and promotes only sink +
  // trailing local window pages back to GPU HBM whenever full promotion would
  // consume > `max_promote_pool_fraction` of the GPU KV pool or when a long
  // Host prefix (> 256 pages) has a short suffix (<
  // `min_suffix_for_full_promote`).
  bool enable_adaptive_direct_uva = false;
  int32_t keep_sink_pages = 8;
  int32_t keep_hot_tail_pages = 32;
  float max_promote_pool_fraction = 0.50f;
  int32_t min_suffix_for_full_promote = 128;
};

// Per-rank hardware event handles recorded on `h2d_stream` during an
// asynchronous layer-wise Tier-2 Host restore so `compute_stream` waits on each
// layer via `cudaStreamWaitEvent` with zero host stalls.
struct LayerRestoreEvents {
  bool active = false;
  int32_t num_gdn_groups = 0;
  int32_t num_attn_layers = 0;
  cudaEvent_t meta_ready = nullptr;
  cudaEvent_t gdn_grp_ready[12] = {}; // Triplets of 3 GDN layers (0..9)
  cudaEvent_t attn_ready[12] = {};    // FullAttn 0..9 + MTP (10)
  cudaEvent_t all_done = nullptr;
};

// Unified Physical Paged KV Pool + Zero-Copy Two-Tier Prefix Cache with
// Asynchronous Dual-Stream Offload/Load & Layer-Wise H2D Prefetch:
//   - Manages ONE shared GPU physical 16-token KV page pool across all active
//     batch slots and cached prefixes (zero separate prefix KV arena, zero D2D
//     KV copy on save or GPU hit).
//   - Proactive background D2H write-back on per-rank `d2h_stream` shadows full
//     immutable pages and GDN snapshots into layer-major (`[layer][host_page]`)
//     mapped pinned Host RAM (`cudaHostAllocMapped`) while compute runs,
//     turning future GPU page/snapshot evictions into O(1) zero-copy reclaims.
//   - On Tier-2 Host hits, `restore_rank_async()` interleaves H2D transfers on
//     per-rank high-priority `h2d_stream` in forward execution order (Meta ->
//     GDN 0..2 -> FullAttn 0 -> GDN 3..5 -> FullAttn 1 -> ... -> MTP) and
//     exposes per-layer `cudaEvent_t` handles so compute overlaps >95% of H2D.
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
  int32_t max_host_kv_pages() const { return cfg_.max_host_kv_pages; }
  int32_t available_host_kv_pages() const;

  // Exposes the per-rank, per-layer mapped UVA Host KV slab pointer and
  // per-page byte stride (`layer_page_size`) for fused UVA Sparse Attention.
  const uint8_t *host_kv_uva_layer_ptr(int rank, int32_t attn_layer) const;
  size_t host_layer_page_bytes(int rank) const;

  // Allocates `count` private physical GPU pages (`active_ref = 1`), evicting
  // LRU `active_ref == 0` cached pages (reclaiming proactively backed pages in
  // O(1) or spilling unbacked pages D2H in parallel across ranks) as needed.
  Status allocate_pages(int32_t count, std::vector<int32_t> &phys_out);

  // Offloads active sealed GPU physical pages `gpu_phys_in` to pinned Host UVA
  // pages (mirroring their compressed indexer keys into GPU HBM when mirror
  // slots are provisioned), orders GPU compute streams via hardware events,
  // releases the offloaded GPU pages back to the pool, and returns negative
  // UVA page table entries `-(hp + 1)` in `host_neg_pages_out`.
  Status
  offload_active_pages(const std::vector<int32_t> &gpu_phys_in,
                       const std::vector<cudaStream_t> &rank_compute_streams,
                       std::vector<int32_t> &host_neg_pages_out);

  // Non-blocking proactive active offload primitives:
  //   1. `begin_offload_active_pages_async` pins Host UVA destinations and
  //      enqueues D2H + GPU k_comp mirroring on `d2h_stream` AFTER
  //      `rank_compute_streams` without stalling compute or releasing GPU
  //      pages.
  //   2. `is_offload_epoch_ready` polls completion with zero host blocking.
  //   3. `wait_offload_epoch` either orders `rank_compute_streams` behind the
  //      D2H event in hardware (non-null streams) or waits on host (nullptr).
  //   4. `complete_offload_active_pages` releases the GPU pages once page
  //      tables have flipped to `host_neg_pages_out`.
  //   5. `cancel_offload_active_pages` waits for D2H to drain and releases the
  //      pinned Host UVA pages without releasing GPU pages (used on slot
  //      reset).
  Status begin_offload_active_pages_async(
      const std::vector<int32_t> &gpu_phys_in,
      const std::vector<cudaStream_t> &rank_compute_streams,
      std::vector<int32_t> &host_neg_pages_out, uint64_t &offload_epoch_out);
  bool is_offload_epoch_ready(uint64_t epoch) const;
  Status wait_offload_epoch(
      uint64_t epoch,
      const std::vector<cudaStream_t> *rank_compute_streams = nullptr);
  void complete_offload_active_pages(const std::vector<int32_t> &gpu_phys_in);
  void cancel_offload_active_pages(uint64_t epoch,
                                   const std::vector<int32_t> &host_neg_pages);

  // Non-blocking Copy-Engine background H2D promotion primitives for hot sparse
  // Host UVA pages:
  //   1. `begin_promote_host_pages_async` allocates destination GPU pages and
  //      enqueues async H2D copies on `h2d_stream` (leaving Host pages pinned
  //      and readable by compute until completion).
  //   2. `is_promote_ready` polls `h2d_all_done_evt` without blocking.
  //   3. `wait_promote_done` orders compute streams or waits on host.
  //   4. `complete_promote_host_pages` unpins the promoted Host pages once
  //      slot page tables have flipped to `gpu_phys_out`.
  //   5. `cancel_promote_host_pages` drains H2D and releases `gpu_phys_in`.
  Status
  begin_promote_host_pages_async(const std::vector<int32_t> &host_neg_pages_in,
                                 std::vector<int32_t> &gpu_phys_out);
  bool is_promote_ready() const;
  Status wait_promote_done(
      const std::vector<cudaStream_t> *rank_compute_streams = nullptr);
  void
  complete_promote_host_pages(const std::vector<int32_t> &host_neg_pages_in);
  void cancel_promote_host_pages(const std::vector<int32_t> &gpu_phys_in);

  // Releases physical pages held by a slot (`>= 0` GPU pages or `< 0` pinned
  // Host UVA pages).
  void release_pages(const std::vector<int32_t> &phys_pages);

  // Looks up the longest strictly-shorter cached prefix (< num_tokens) using
  // explicit `PrefixLookupOptions` (including adaptive partial Direct-UVA).
  PrefixMatchResult lookup_and_pin(const int32_t *tokens, int32_t num_tokens,
                                   const std::vector<PrefixImageSig> &img_sigs,
                                   std::vector<int32_t> &pinned_full_pages_out,
                                   int32_t &tail_phys_page_out,
                                   const PrefixLookupOptions &opts);

  // Convenience overload with explicit defer / force_direct_uva flags.
  PrefixMatchResult lookup_and_pin(const int32_t *tokens, int32_t num_tokens,
                                   const std::vector<PrefixImageSig> &img_sigs,
                                   std::vector<int32_t> &pinned_full_pages_out,
                                   int32_t &tail_phys_page_out,
                                   bool defer_host_h2d = false,
                                   bool force_direct_uva = false) {
    PrefixLookupOptions opts;
    opts.defer_host_h2d = defer_host_h2d;
    opts.force_direct_uva = force_direct_uva;
    opts.enable_adaptive_direct_uva = false;
    return lookup_and_pin(tokens, num_tokens, img_sigs, pinned_full_pages_out,
                          tail_phys_page_out, opts);
  }

  // Synchronous / GPU-resident restore on `stream` (zero full-page KV copies!).
  Status restore_rank(int rank, int32_t entry_id, int32_t tail_phys_page,
                      cudaStream_t stream, int32_t slot_id = 0);

  // Asynchronous layer-wise restore on `rank`:
  //   - For GPU-resident hits: launches fast VRAM unpack directly on
  //     `compute_stream` (`evts_out.active = false`).
  //   - For Tier-2 Host hits (`defer_host_h2d == true`): streams Meta/Tail,
  //     GDN triplets, and FullAttn/MTP KV layers interleaved on `h2d_stream`
  //     and populates `evts_out` for zero-host-sync `cudaStreamWaitEvent`.
  Status restore_rank_async(int rank, int32_t entry_id, int32_t tail_phys_page,
                            cudaStream_t compute_stream, int32_t slot_id,
                            LayerRestoreEvents &evts_out);

  // Completes an async Host restore once all ranks' `all_done` events have
  // elapsed (or waits for them if still in flight) and releases temporary Host
  // page pins.
  Status finalize_async_restore(int32_t entry_id);

  // Registers full immutable physical pages `slot_page_table[0..full_pages-1]`
  // in-place in the prefix index (zero D2D copy!) and reserves a GPU snapshot
  // slot for the GDN recurrent state + 1 boundary tail page.
  int32_t begin_save_paged(const int32_t *tokens, int32_t num_tokens,
                           const std::vector<PrefixImageSig> &img_sigs,
                           const std::vector<int32_t> &slot_page_table,
                           int32_t next_text_pos, int32_t mrope_pos_delta,
                           const std::array<int32_t, 2> &ple_ctx);

  // Saves GDN recurrent states, conv states, PLE conv, last_hc, ring tails, and
  // the 1 boundary tail page for `entry_id` on `rank` / `slot_id`, and records
  // a stream event so proactive D2H write-back waits cleanly on `stream`.
  Status save_rank(int rank, int32_t entry_id, cudaStream_t stream,
                   int32_t slot_id = 0);

  // Commits `entry_id` into the prefix index and asynchronously kicks off
  // proactive D2H write-back on all ranks' `d2h_stream` (non-blocking!).
  void commit_save(int32_t entry_id);

  // Waits for all in-flight asynchronous D2H/H2D copy streams to drain.
  void synchronize_async_transfers();

  // Clears all cached prefix metadata and returns all unreferenced GPU pages.
  void clear();

  Qwen4PrefixCacheStats stats() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  Qwen4PrefixCacheConfig cfg_;
  bool initialized_ = false;
};

} // namespace edgeng::models::qwen4_moe
