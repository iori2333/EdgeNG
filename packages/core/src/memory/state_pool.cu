#include "edgeng/memory/state_pool.h"

#include <cstring>

#include "edgeng/common/cuda_utils.h"

namespace edgeng {

namespace {

inline uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

inline uint64_t hash_combine64(uint64_t h, uint64_t v) {
  return splitmix64(h ^ (v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2)));
}

} // namespace

BlockKey compute_block_key(uint64_t parent_hash, const int32_t *token_ids,
                           int32_t count, const uint64_t *image_hashes,
                           const int32_t *patch_offsets) {
  uint64_t h = hash_combine64(parent_hash, static_cast<uint64_t>(count));
  for (int32_t i = 0; i < count; ++i) {
    const uint64_t tok =
        static_cast<uint64_t>(static_cast<uint32_t>(token_ids[i]));
    h = hash_combine64(h, tok);
    if (image_hashes != nullptr && image_hashes[i] != 0ULL) {
      const uint64_t off =
          (patch_offsets != nullptr)
              ? static_cast<uint64_t>(static_cast<uint32_t>(patch_offsets[i]))
              : 0ULL;
      // Distinct domain tag for multimodal tokens prevents text/image
      // collisions.
      h = hash_combine64(h, 0xA5A5A5A55A5A5A5AULL ^ image_hashes[i]);
      h = hash_combine64(h, off);
    }
  }
  return BlockKey{h};
}

UnifiedStatePool::~UnifiedStatePool() { release(); }

void UnifiedStatePool::release() {
  if (!initialized_)
    return;
  CudaDeviceGuard guard(cfg_.device_id);
  if (owns_gpu_mem_) {
    if (gpu_kv_base_ != nullptr) {
      cudaFree(gpu_kv_base_);
    }
    if (gpu_rec_base_ != nullptr) {
      cudaFree(gpu_rec_base_);
    }
  }
  if (host_kv_base_ != nullptr) {
    cudaFreeHost(host_kv_base_);
  }
  if (host_snap_base_ != nullptr) {
    cudaFreeHost(host_snap_base_);
  }
  gpu_kv_base_ = nullptr;
  gpu_rec_base_ = nullptr;
  host_kv_base_ = nullptr;
  host_snap_base_ = nullptr;
  owns_gpu_mem_ = false;
  initialized_ = false;

  gpu_meta_.clear();
  free_gpu_pages_.clear();
  gpu_lru_.clear();
  free_host_pages_.clear();
  host_lru_.clear();
  radix_map_.clear();
  free_recurrent_slots_.clear();
  recurrent_in_use_.clear();
  free_host_snapshots_.clear();
  snapshot_lru_.clear();
  snapshot_map_.clear();
}

Status UnifiedStatePool::init(const StatePoolConfig &cfg,
                              StaticArena *gpu_arena) {
  release();
  if (cfg.page_size <= 0) {
    return Status::error(-1, "StatePoolConfig::page_size must be positive");
  }
  cfg_ = cfg;
  CudaDeviceGuard guard(cfg_.device_id);

  const size_t gpu_kv_bytes = static_cast<size_t>(cfg_.num_kv_layers) *
                              static_cast<size_t>(cfg_.num_gpu_pages) *
                              cfg_.page_bytes_per_layer;
  const size_t gpu_rec_bytes = static_cast<size_t>(cfg_.max_recurrent_slots) *
                               cfg_.recurrent_bytes_per_seq;
  const size_t host_kv_bytes = static_cast<size_t>(cfg_.num_kv_layers) *
                               static_cast<size_t>(cfg_.num_host_pages) *
                               cfg_.page_bytes_per_layer;
  const size_t host_snap_bytes = static_cast<size_t>(cfg_.max_host_snapshots) *
                                 cfg_.recurrent_bytes_per_seq;

  if (gpu_arena != nullptr) {
    owns_gpu_mem_ = false;
    if (gpu_kv_bytes > 0) {
      gpu_kv_base_ = static_cast<uint8_t *>(gpu_arena->allocate(gpu_kv_bytes));
      if (!gpu_kv_base_) {
        release();
        return Status::error(-1, "StaticArena OOM for GPU KV cache pool");
      }
    }
    if (gpu_rec_bytes > 0) {
      gpu_rec_base_ =
          static_cast<uint8_t *>(gpu_arena->allocate(gpu_rec_bytes));
      if (!gpu_rec_base_) {
        release();
        return Status::error(-1, "StaticArena OOM for GPU recurrent pool");
      }
    }
  } else {
    owns_gpu_mem_ = true;
    if (gpu_kv_bytes > 0) {
      EDGENG_CUDA_CHECK(cudaMalloc(&gpu_kv_base_, gpu_kv_bytes));
    }
    if (gpu_rec_bytes > 0) {
      EDGENG_CUDA_CHECK(cudaMalloc(&gpu_rec_base_, gpu_rec_bytes));
    }
  }

  if (host_kv_bytes > 0) {
    EDGENG_CUDA_CHECK(
        cudaHostAlloc(&host_kv_base_, host_kv_bytes, cudaHostAllocPortable));
  }
  if (host_snap_bytes > 0) {
    EDGENG_CUDA_CHECK(cudaHostAlloc(&host_snap_base_, host_snap_bytes,
                                    cudaHostAllocPortable));
  }

  gpu_meta_.resize(static_cast<size_t>(cfg_.num_gpu_pages));
  free_gpu_pages_.reserve(static_cast<size_t>(cfg_.num_gpu_pages));
  for (int32_t i = cfg_.num_gpu_pages - 1; i >= 0; --i) {
    free_gpu_pages_.push_back(i);
  }

  free_host_pages_.reserve(static_cast<size_t>(cfg_.num_host_pages));
  for (int32_t i = cfg_.num_host_pages - 1; i >= 0; --i) {
    free_host_pages_.push_back(i);
  }

  recurrent_in_use_.assign(static_cast<size_t>(cfg_.max_recurrent_slots),
                           false);
  free_recurrent_slots_.reserve(static_cast<size_t>(cfg_.max_recurrent_slots));
  for (int32_t i = cfg_.max_recurrent_slots - 1; i >= 0; --i) {
    free_recurrent_slots_.push_back(i);
  }

  free_host_snapshots_.reserve(static_cast<size_t>(cfg_.max_host_snapshots));
  for (int32_t i = cfg_.max_host_snapshots - 1; i >= 0; --i) {
    free_host_snapshots_.push_back(i);
  }

  initialized_ = true;
  return Status::ok();
}

uint8_t *UnifiedStatePool::gpu_kv_layer_ptr(int32_t layer) const {
  if (!gpu_kv_base_ || layer < 0 || layer >= cfg_.num_kv_layers)
    return nullptr;
  const size_t layer_stride =
      static_cast<size_t>(cfg_.num_gpu_pages) * cfg_.page_bytes_per_layer;
  return gpu_kv_base_ + static_cast<size_t>(layer) * layer_stride;
}

uint8_t *UnifiedStatePool::gpu_kv_page_ptr(int32_t layer,
                                           int32_t gpu_page_id) const {
  uint8_t *base = gpu_kv_layer_ptr(layer);
  if (!base || gpu_page_id < 0 || gpu_page_id >= cfg_.num_gpu_pages)
    return nullptr;
  return base + static_cast<size_t>(gpu_page_id) * cfg_.page_bytes_per_layer;
}

uint8_t *UnifiedStatePool::host_kv_page_ptr(int32_t layer,
                                            int32_t host_page_id) const {
  if (!host_kv_base_ || layer < 0 || layer >= cfg_.num_kv_layers ||
      host_page_id < 0 || host_page_id >= cfg_.num_host_pages)
    return nullptr;
  const size_t layer_stride =
      static_cast<size_t>(cfg_.num_host_pages) * cfg_.page_bytes_per_layer;
  return host_kv_base_ + static_cast<size_t>(layer) * layer_stride +
         static_cast<size_t>(host_page_id) * cfg_.page_bytes_per_layer;
}

uint8_t *UnifiedStatePool::gpu_recurrent_slot_ptr(int32_t slot_id) const {
  if (!gpu_rec_base_ || slot_id < 0 || slot_id >= cfg_.max_recurrent_slots)
    return nullptr;
  return gpu_rec_base_ +
         static_cast<size_t>(slot_id) * cfg_.recurrent_bytes_per_seq;
}

uint8_t *UnifiedStatePool::host_snapshot_ptr(int32_t snap_id) const {
  if (!host_snap_base_ || snap_id < 0 || snap_id >= cfg_.max_host_snapshots)
    return nullptr;
  return host_snap_base_ +
         static_cast<size_t>(snap_id) * cfg_.recurrent_bytes_per_seq;
}

Status UnifiedStatePool::copy_kv_page_d2h(int32_t gpu_page_id,
                                          int32_t host_page_id,
                                          cudaStream_t stream) {
  CudaDeviceGuard guard(cfg_.device_id);
  for (int32_t l = 0; l < cfg_.num_kv_layers; ++l) {
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(
        host_kv_page_ptr(l, host_page_id), gpu_kv_page_ptr(l, gpu_page_id),
        cfg_.page_bytes_per_layer, cudaMemcpyDeviceToHost, stream));
  }
  return Status::ok();
}

Status UnifiedStatePool::copy_kv_page_h2d(int32_t host_page_id,
                                          int32_t gpu_page_id,
                                          cudaStream_t stream) {
  CudaDeviceGuard guard(cfg_.device_id);
  for (int32_t l = 0; l < cfg_.num_kv_layers; ++l) {
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(
        gpu_kv_page_ptr(l, gpu_page_id), host_kv_page_ptr(l, host_page_id),
        cfg_.page_bytes_per_layer, cudaMemcpyHostToDevice, stream));
  }
  return Status::ok();
}

int32_t UnifiedStatePool::alloc_or_evict_host_page() {
  if (cfg_.num_host_pages <= 0)
    return -1;
  if (!free_host_pages_.empty()) {
    const int32_t id = free_host_pages_.back();
    free_host_pages_.pop_back();
    return id;
  }
  if (host_lru_.empty())
    return -1;
  const BlockKey victim_key = host_lru_.back();
  host_lru_.pop_back();
  auto it = radix_map_.find(victim_key);
  if (it == radix_map_.end())
    return -1;
  const int32_t freed_id = it->second.host_page_id;
  radix_map_.erase(it);
  return freed_id;
}

Status UnifiedStatePool::evict_one_gpu_page(int32_t &out_gpu_page,
                                            cudaStream_t evict_stream) {
  if (gpu_lru_.empty()) {
    return Status::error(-1, "GPU KV pool exhausted (no evictable pages)");
  }
  const int32_t victim_gpu = gpu_lru_.back();
  gpu_lru_.pop_back();
  PageMeta &pm = gpu_meta_[static_cast<size_t>(victim_gpu)];
  pm.in_lru = false;

  if (pm.in_radix) {
    auto it = radix_map_.find(pm.key);
    if (it != radix_map_.end()) {
      const int32_t host_id = alloc_or_evict_host_page();
      if (host_id >= 0) {
        auto st = copy_kv_page_d2h(victim_gpu, host_id, evict_stream);
        if (!st.is_ok()) {
          free_host_pages_.push_back(host_id);
          return st;
        }
        it->second.tier = BlockTier::HostPinned;
        it->second.gpu_page_id = -1;
        it->second.host_page_id = host_id;
        host_lru_.push_front(pm.key);
        it->second.host_lru_it = host_lru_.begin();
        it->second.in_host_lru = true;
      } else {
        radix_map_.erase(it);
      }
    }
    pm.in_radix = false;
    pm.key = BlockKey{};
  }

  pm.ref_count = 1;
  out_gpu_page = victim_gpu;
  return Status::ok();
}

Status UnifiedStatePool::alloc_gpu_page(int32_t &out_gpu_page,
                                        cudaStream_t evict_stream) {
  if (!free_gpu_pages_.empty()) {
    const int32_t id = free_gpu_pages_.back();
    free_gpu_pages_.pop_back();
    PageMeta &pm = gpu_meta_[static_cast<size_t>(id)];
    pm.ref_count = 1;
    pm.in_radix = false;
    pm.in_lru = false;
    out_gpu_page = id;
    return Status::ok();
  }
  return evict_one_gpu_page(out_gpu_page, evict_stream);
}

void UnifiedStatePool::retain_gpu_page(int32_t gpu_page_id) {
  if (gpu_page_id < 0 || gpu_page_id >= cfg_.num_gpu_pages)
    return;
  PageMeta &pm = gpu_meta_[static_cast<size_t>(gpu_page_id)];
  if (pm.in_lru) {
    gpu_lru_.erase(pm.lru_it);
    pm.in_lru = false;
  }
  ++pm.ref_count;
}

void UnifiedStatePool::release_gpu_page(int32_t gpu_page_id) {
  if (gpu_page_id < 0 || gpu_page_id >= cfg_.num_gpu_pages)
    return;
  PageMeta &pm = gpu_meta_[static_cast<size_t>(gpu_page_id)];
  if (pm.ref_count <= 0)
    return;
  --pm.ref_count;
  if (pm.ref_count == 0) {
    if (pm.in_radix) {
      gpu_lru_.push_front(gpu_page_id);
      pm.lru_it = gpu_lru_.begin();
      pm.in_lru = true;
    } else {
      free_gpu_pages_.push_back(gpu_page_id);
    }
  }
}

Status UnifiedStatePool::insert_prefix_page(const BlockKey &key,
                                            int32_t gpu_page_id,
                                            int32_t &canonical_gpu_page) {
  if (gpu_page_id < 0 || gpu_page_id >= cfg_.num_gpu_pages) {
    return Status::error(-1, "Invalid gpu_page_id in insert_prefix_page");
  }
  auto it = radix_map_.find(key);
  if (it != radix_map_.end()) {
    if (it->second.tier == BlockTier::GpuVram) {
      canonical_gpu_page = it->second.gpu_page_id;
      if (canonical_gpu_page != gpu_page_id) {
        retain_gpu_page(canonical_gpu_page);
      }
      return Status::ok();
    }
    // Overwrite HostPinned entry with newly computed GPU copy and free Host.
    if (it->second.in_host_lru) {
      host_lru_.erase(it->second.host_lru_it);
      it->second.in_host_lru = false;
    }
    if (it->second.host_page_id >= 0) {
      free_host_pages_.push_back(it->second.host_page_id);
    }
    radix_map_.erase(it);
  }

  PageMeta &pm = gpu_meta_[static_cast<size_t>(gpu_page_id)];
  pm.in_radix = true;
  pm.key = key;

  RadixEntry entry{};
  entry.tier = BlockTier::GpuVram;
  entry.gpu_page_id = gpu_page_id;
  entry.host_page_id = -1;
  radix_map_.emplace(key, entry);
  canonical_gpu_page = gpu_page_id;
  return Status::ok();
}

PrefixMatchResult
UnifiedStatePool::match_prefix(const std::vector<BlockKey> &page_keys) {
  PrefixMatchResult res{};
  for (const BlockKey &key : page_keys) {
    auto it = radix_map_.find(key);
    if (it == radix_map_.end())
      break;
    const RadixEntry &e = it->second;
    if (e.tier == BlockTier::GpuVram) {
      retain_gpu_page(e.gpu_page_id);
      res.gpu_pages.push_back(e.gpu_page_id);
      res.host_pages.push_back(-1);
      ++res.gpu_hit_pages;
    } else if (e.tier == BlockTier::HostPinned) {
      res.gpu_pages.push_back(-1);
      res.host_pages.push_back(e.host_page_id);
      ++res.host_hit_pages;
    } else {
      break;
    }
    ++res.matched_pages;
    res.last_prefix_hash = key.prefix_hash;
  }
  return res;
}

Status UnifiedStatePool::materialize_host_page(const BlockKey &key,
                                               int32_t &out_gpu_page,
                                               cudaStream_t prefetch_stream,
                                               cudaStream_t evict_stream) {
  auto it = radix_map_.find(key);
  if (it == radix_map_.end()) {
    return Status::error(-1, "Prefix key not found in Radix cache");
  }
  if (it->second.tier == BlockTier::GpuVram) {
    retain_gpu_page(it->second.gpu_page_id);
    out_gpu_page = it->second.gpu_page_id;
    return Status::ok();
  }
  const int32_t host_id = it->second.host_page_id;
  if (host_id < 0) {
    return Status::error(-1, "Radix entry has invalid host_page_id");
  }
  // Remove from host LRU before allocating GPU page so evict_one_gpu_page
  // cannot evict this very host_id while we are copying it back!
  if (it->second.in_host_lru) {
    host_lru_.erase(it->second.host_lru_it);
    it->second.in_host_lru = false;
  }

  int32_t dst_gpu = -1;
  auto st = alloc_gpu_page(dst_gpu, evict_stream);
  if (!st.is_ok()) {
    host_lru_.push_front(key);
    it->second.host_lru_it = host_lru_.begin();
    it->second.in_host_lru = true;
    return st;
  }

  st = copy_kv_page_h2d(host_id, dst_gpu, prefetch_stream);
  if (!st.is_ok()) {
    release_gpu_page(dst_gpu);
    host_lru_.push_front(key);
    it->second.host_lru_it = host_lru_.begin();
    it->second.in_host_lru = true;
    return st;
  }

  // Re-lookup iterator (evict_one_gpu_page may have modified radix_map_).
  auto it2 = radix_map_.find(key);
  it2->second.tier = BlockTier::GpuVram;
  it2->second.gpu_page_id = dst_gpu;
  it2->second.host_page_id = -1;
  free_host_pages_.push_back(host_id);

  PageMeta &pm = gpu_meta_[static_cast<size_t>(dst_gpu)];
  pm.in_radix = true;
  pm.key = key;

  out_gpu_page = dst_gpu;
  return Status::ok();
}

Status UnifiedStatePool::alloc_recurrent_slot(int32_t &out_slot_id) {
  if (free_recurrent_slots_.empty()) {
    return Status::error(-1, "No free GPU recurrent state slots");
  }
  const int32_t slot = free_recurrent_slots_.back();
  free_recurrent_slots_.pop_back();
  recurrent_in_use_[static_cast<size_t>(slot)] = true;
  out_slot_id = slot;
  return Status::ok();
}

void UnifiedStatePool::free_recurrent_slot(int32_t slot_id) {
  if (slot_id < 0 || slot_id >= cfg_.max_recurrent_slots)
    return;
  if (!recurrent_in_use_[static_cast<size_t>(slot_id)])
    return;
  recurrent_in_use_[static_cast<size_t>(slot_id)] = false;
  free_recurrent_slots_.push_back(slot_id);
}

bool UnifiedStatePool::has_recurrent_snapshot(uint64_t prefix_hash) const {
  return snapshot_map_.find(prefix_hash) != snapshot_map_.end();
}

Status UnifiedStatePool::save_recurrent_snapshot(uint64_t prefix_hash,
                                                 int32_t slot_id,
                                                 cudaStream_t d2h_stream) {
  if (cfg_.max_host_snapshots <= 0 || cfg_.recurrent_bytes_per_seq == 0) {
    return Status::error(-1, "Host recurrent snapshot pool is disabled");
  }
  if (slot_id < 0 || slot_id >= cfg_.max_recurrent_slots) {
    return Status::error(-1, "Invalid recurrent slot_id");
  }

  int32_t snap_id = -1;
  auto it = snapshot_map_.find(prefix_hash);
  if (it != snapshot_map_.end()) {
    snap_id = it->second.host_snap_id;
    snapshot_lru_.splice(snapshot_lru_.begin(), snapshot_lru_,
                         it->second.lru_it);
    it->second.lru_it = snapshot_lru_.begin();
  } else {
    if (!free_host_snapshots_.empty()) {
      snap_id = free_host_snapshots_.back();
      free_host_snapshots_.pop_back();
    } else {
      const uint64_t victim_hash = snapshot_lru_.back();
      snapshot_lru_.pop_back();
      auto vit = snapshot_map_.find(victim_hash);
      snap_id = vit->second.host_snap_id;
      snapshot_map_.erase(vit);
    }
    snapshot_lru_.push_front(prefix_hash);
    snapshot_map_.emplace(prefix_hash,
                          SnapshotEntry{snap_id, snapshot_lru_.begin()});
  }

  CudaDeviceGuard guard(cfg_.device_id);
  EDGENG_CUDA_CHECK(cudaMemcpyAsync(
      host_snapshot_ptr(snap_id), gpu_recurrent_slot_ptr(slot_id),
      cfg_.recurrent_bytes_per_seq, cudaMemcpyDeviceToHost, d2h_stream));
  return Status::ok();
}

Status UnifiedStatePool::restore_recurrent_snapshot(uint64_t prefix_hash,
                                                    int32_t slot_id,
                                                    cudaStream_t h2d_stream) {
  auto it = snapshot_map_.find(prefix_hash);
  if (it == snapshot_map_.end()) {
    return Status::error(-1, "Recurrent snapshot not found");
  }
  if (slot_id < 0 || slot_id >= cfg_.max_recurrent_slots) {
    return Status::error(-1, "Invalid recurrent slot_id");
  }
  snapshot_lru_.splice(snapshot_lru_.begin(), snapshot_lru_, it->second.lru_it);
  it->second.lru_it = snapshot_lru_.begin();

  CudaDeviceGuard guard(cfg_.device_id);
  EDGENG_CUDA_CHECK(cudaMemcpyAsync(gpu_recurrent_slot_ptr(slot_id),
                                    host_snapshot_ptr(it->second.host_snap_id),
                                    cfg_.recurrent_bytes_per_seq,
                                    cudaMemcpyHostToDevice, h2d_stream));
  return Status::ok();
}

} // namespace edgeng
