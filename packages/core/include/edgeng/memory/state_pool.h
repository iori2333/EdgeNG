#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>

#include "edgeng/memory/arena.h"
#include "edgeng/spi/types.h"

namespace edgeng {

// Multimodal-safe prefix key for one fixed-size KV page (e.g. 16 tokens).
// Chains the parent block hash with current token IDs and optional per-token
// multimodal image hashes + patch offsets so <|image_pad|> tokens from distinct
// images never collide in the Radix prefix tree.
struct BlockKey {
  uint64_t prefix_hash = 0;

  bool operator==(const BlockKey &other) const {
    return prefix_hash == other.prefix_hash;
  }
};

struct BlockKeyHash {
  size_t operator()(const BlockKey &k) const noexcept {
    return static_cast<size_t>(k.prefix_hash);
  }
};

// Computes a chained 64-bit BlockKey from parent hash, page tokens, and
// optional per-token multimodal salt arrays (nullable for text-only pages).
BlockKey compute_block_key(uint64_t parent_hash, const int32_t *token_ids,
                           int32_t count,
                           const uint64_t *image_hashes = nullptr,
                           const int32_t *patch_offsets = nullptr);

enum class BlockTier : uint8_t {
  Unallocated = 0,
  GpuVram = 1,
  HostPinned = 2,
};

struct StatePoolConfig {
  int device_id = 0;
  int32_t page_size = 16;          // Tokens per KV page.
  int32_t num_kv_layers = 0;       // Full-attention KV layers.
  size_t page_bytes_per_layer = 0; // Bytes per (layer, page) (K+V+scales).
  int32_t num_gpu_pages = 0;       // Tier-0 VRAM page capacity.
  int32_t num_host_pages = 0;      // Tier-1 Pinned Host RAM page capacity.

  // Recurrent state pool (e.g. linear attention / conv states).
  size_t recurrent_bytes_per_seq = 0;
  int32_t max_recurrent_slots = 0; // Active GPU recurrent slots.
  int32_t max_host_snapshots = 0;  // Pinned Host breakpoint snapshots.
};

struct PrefixMatchResult {
  int32_t matched_pages = 0;
  int32_t gpu_hit_pages = 0;
  int32_t host_hit_pages = 0;
  // Physical GPU page IDs for each matched page (-1 if currently on Host).
  std::vector<int32_t> gpu_pages;
  // Physical Host page IDs for pages requiring H2D restore (-1 if on GPU).
  std::vector<int32_t> host_pages;
  // Prefix hash of the last matched page (0 if matched_pages == 0).
  uint64_t last_prefix_hash = 0;
};

// Model- and architecture-agnostic hybrid state manager:
//  - Tier-0 GPU Paged KV allocator (ref-counted, O(1) rollback)
//  - Multimodal Radix Prefix Cache with LRU eviction
//  - Tier-1 Pinned Host RAM KV Offload (async D2H eviction / H2D restore)
//  - Active GPU Recurrent State Slots + Host Pinned Breakpoint Snapshots
class UnifiedStatePool {
public:
  UnifiedStatePool() = default;
  ~UnifiedStatePool();

  UnifiedStatePool(const UnifiedStatePool &) = delete;
  UnifiedStatePool &operator=(const UnifiedStatePool &) = delete;

  // Initializes GPU backing buffers (from `gpu_arena` if non-null, otherwise
  // dedicated cudaMalloc) and optional Tier-1 Pinned Host RAM buffers.
  Status init(const StatePoolConfig &cfg, StaticArena *gpu_arena = nullptr);
  void release();

  // --- Physical Pointer Views ---
  // Layout per layer: contiguous [num_gpu_pages, page_bytes_per_layer].
  uint8_t *gpu_kv_layer_ptr(int32_t layer) const;
  uint8_t *gpu_kv_page_ptr(int32_t layer, int32_t gpu_page_id) const;
  uint8_t *host_kv_page_ptr(int32_t layer, int32_t host_page_id) const;

  uint8_t *gpu_recurrent_slot_ptr(int32_t slot_id) const;
  uint8_t *host_snapshot_ptr(int32_t snap_id) const;

  // --- Tier-0 Paged KV & Radix Prefix Tree ---
  // Allocates a free GPU page (evicting LRU unreferenced Radix page -> Tier-1
  // Host RAM via `evict_stream` when GPU pool is full). Starts with
  // ref_count=1.
  Status alloc_gpu_page(int32_t &out_gpu_page,
                        cudaStream_t evict_stream = nullptr);

  void retain_gpu_page(int32_t gpu_page_id);
  void release_gpu_page(int32_t gpu_page_id);

  // Registers a finalized full page into the Radix Prefix Cache under `key`.
  // If `key` already exists on GPU, returns the existing page ID in
  // `canonical_gpu_page` (and increments its ref count).
  Status insert_prefix_page(const BlockKey &key, int32_t gpu_page_id,
                            int32_t &canonical_gpu_page);

  // Longest prefix match over chained page keys. Retains GPU-hit pages
  // automatically; caller must materialize any Host-hit pages via
  // `materialize_host_page()`.
  PrefixMatchResult match_prefix(const std::vector<BlockKey> &page_keys);

  // Brings a Host-resident Radix page back into GPU VRAM asynchronously via
  // `prefetch_stream` and updates the Radix entry to Tier-0 (ref_count = 1).
  Status materialize_host_page(const BlockKey &key, int32_t &out_gpu_page,
                               cudaStream_t prefetch_stream,
                               cudaStream_t evict_stream = nullptr);

  // --- Recurrent State Slots & Breakpoint Snapshots ---
  Status alloc_recurrent_slot(int32_t &out_slot_id);
  void free_recurrent_slot(int32_t slot_id);

  bool has_recurrent_snapshot(uint64_t prefix_hash) const;
  Status save_recurrent_snapshot(uint64_t prefix_hash, int32_t slot_id,
                                 cudaStream_t d2h_stream);
  Status restore_recurrent_snapshot(uint64_t prefix_hash, int32_t slot_id,
                                    cudaStream_t h2d_stream);

  // --- Telemetry ---
  const StatePoolConfig &config() const { return cfg_; }
  int32_t num_free_gpu_pages() const {
    return static_cast<int32_t>(free_gpu_pages_.size());
  }
  int32_t num_evictable_gpu_pages() const {
    return static_cast<int32_t>(gpu_lru_.size());
  }
  int32_t num_cached_prefix_pages() const {
    return static_cast<int32_t>(radix_map_.size());
  }
  int32_t num_host_cached_pages() const {
    return static_cast<int32_t>(host_lru_.size());
  }
  int32_t num_free_recurrent_slots() const {
    return static_cast<int32_t>(free_recurrent_slots_.size());
  }
  int32_t num_saved_snapshots() const {
    return static_cast<int32_t>(snapshot_map_.size());
  }

private:
  struct PageMeta {
    int32_t ref_count = 0;
    bool in_radix = false;
    BlockKey key{};
    std::list<int32_t>::iterator lru_it;
    bool in_lru = false;
  };

  struct RadixEntry {
    BlockTier tier = BlockTier::Unallocated;
    int32_t gpu_page_id = -1;
    int32_t host_page_id = -1;
    std::list<BlockKey>::iterator host_lru_it;
    bool in_host_lru = false;
  };

  struct SnapshotEntry {
    int32_t host_snap_id = -1;
    std::list<uint64_t>::iterator lru_it;
  };

  Status evict_one_gpu_page(int32_t &out_gpu_page, cudaStream_t evict_stream);
  int32_t alloc_or_evict_host_page();
  Status copy_kv_page_d2h(int32_t gpu_page_id, int32_t host_page_id,
                          cudaStream_t stream);
  Status copy_kv_page_h2d(int32_t host_page_id, int32_t gpu_page_id,
                          cudaStream_t stream);

  StatePoolConfig cfg_{};
  bool initialized_ = false;
  bool owns_gpu_mem_ = false;

  uint8_t *gpu_kv_base_ = nullptr;
  uint8_t *gpu_rec_base_ = nullptr;
  uint8_t *host_kv_base_ = nullptr;
  uint8_t *host_snap_base_ = nullptr;

  std::vector<PageMeta> gpu_meta_;
  std::vector<int32_t> free_gpu_pages_;
  std::list<int32_t> gpu_lru_; // Front = MRU, Back = LRU (ref_count == 0).

  std::vector<int32_t> free_host_pages_;
  std::list<BlockKey> host_lru_; // Front = MRU, Back = LRU.

  std::unordered_map<BlockKey, RadixEntry, BlockKeyHash> radix_map_;

  std::vector<int32_t> free_recurrent_slots_;
  std::vector<bool> recurrent_in_use_;

  std::vector<int32_t> free_host_snapshots_;
  std::list<uint64_t> snapshot_lru_;
  std::unordered_map<uint64_t, SnapshotEntry> snapshot_map_;
};

} // namespace edgeng
