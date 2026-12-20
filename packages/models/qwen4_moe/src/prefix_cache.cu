#include "edgeng/models/qwen4_moe/prefix_cache.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <list>
#include <set>
#include <unordered_map>
#include <vector>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/memory/arena.h"

namespace edgeng::models::qwen4_moe {

namespace {

constexpr int32_t kPageTokens = edgeng::kernels::sm86::kKvPageSize; // 16
constexpr int32_t kMaxLayers = 12;    // 10 main + 1 MTP <= 12
constexpr int32_t kMaxGdnLayers = 32; // 30 GDN <= 32
constexpr int32_t kMaxRingRem = 3;
constexpr int32_t kRingMask = 1023;
constexpr size_t kPleConvBytes = 8192ULL * 9 * sizeof(__nv_bfloat16);
constexpr size_t kLastHcBytes = 8192ULL * sizeof(__nv_bfloat16);
// 128 * sizeof(float) + 3 * sizeof(int32_t) = 524, aligned to 16B -> 528 bytes.
constexpr size_t kRingRowStride = 528ULL;

inline uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

inline uint64_t hash_step(uint64_t h, uint64_t v) {
  return splitmix64(h ^ splitmix64(v));
}

// Compute rolling 64-bit prefix hashes for tokens[0..N-1], mixing in image
// signatures at every visual placeholder token so different images never clash.
void compute_prefix_hashes(const int32_t *tokens, int32_t num_tokens,
                           const std::vector<PrefixImageSig> &img_sigs,
                           std::vector<uint64_t> &out_hashes) {
  out_hashes.resize(static_cast<size_t>(num_tokens));
  uint64_t h = 0x243F6A8885A308D3ULL;
  size_t img_i = 0;
  for (int32_t t = 0; t < num_tokens; ++t) {
    while (img_i < img_sigs.size() &&
           img_sigs[img_i].token_offset + img_sigs[img_i].num_tokens <= t) {
      ++img_i;
    }
    uint64_t tok_val = static_cast<uint64_t>(static_cast<uint32_t>(tokens[t]));
    if (img_i < img_sigs.size() && t >= img_sigs[img_i].token_offset &&
        t < img_sigs[img_i].token_offset + img_sigs[img_i].num_tokens) {
      const uint64_t rel =
          static_cast<uint64_t>(t - img_sigs[img_i].token_offset);
      tok_val ^= splitmix64(img_sigs[img_i].image_hash ^ (rel << 32));
    }
    h = hash_step(h, tok_val);
    out_hashes[static_cast<size_t>(t)] = h;
  }
}

struct DeviceLayerTable {
  int8_t *k_cache[kMaxLayers];
  int8_t *v_cache[kMaxLayers];
  float *k_scales[kMaxLayers];
  float *v_scales[kMaxLayers];
  int8_t *k_comp_i8[kMaxLayers];
  float *k_comp_scale[kMaxLayers];
  float *k_raw_ring[kMaxLayers];
  int32_t *k_pos_ring[kMaxLayers];

  float *gdn_states[kMaxGdnLayers];
  __nv_bfloat16 *gdn_convs[kMaxGdnLayers];
  __nv_bfloat16 *ple_conv;
  __nv_bfloat16 *last_hc;

  int32_t num_attn_layers;
  int32_t num_gdn_layers;
  size_t kv_page_bytes;   // h_kv_l * 16 * head_dim (4096 or 8192)
  size_t sc_page_bytes;   // h_kv_l * 16 * 4 (64 or 128)
  size_t comp_i8_bytes;   // 4 * 128 = 512
  size_t comp_sc_bytes;   // 4 * 4 = 16
  size_t layer_page_size; // 2*kv + 2*sc + 512 + 16 (multiple of 16B)
  size_t gdn_state_bytes; // H_v_l * 128 * 128 * 4
  size_t gdn_conv_bytes;  // D_qkv_l * 3 * 2
};

__device__ __forceinline__ void copy_16b(uint8_t *dst, const uint8_t *src,
                                         size_t nbytes) {
  const size_t nvec = nbytes >> 4;
  auto *d16 = reinterpret_cast<uint4 *>(dst);
  const auto *s16 = reinterpret_cast<const uint4 *>(src);
  for (size_t i = static_cast<size_t>(threadIdx.x); i < nvec;
       i += static_cast<size_t>(blockDim.x)) {
    d16[i] = s16[i];
  }
}

// Single-launch batched KV page gather/scatter across all layers & pages!
// Grid = (num_pages, num_attn_layers), Block = 256.
template <bool kSave>
__global__ void prefix_kv_pages_copy_kernel(
    DeviceLayerTable tbl, uint8_t *__restrict__ pool_base,
    const int32_t *__restrict__ page_map, int32_t num_pages) {
  const int32_t lp = static_cast<int32_t>(blockIdx.x);
  const int32_t layer = static_cast<int32_t>(blockIdx.y);
  if (lp >= num_pages || layer >= tbl.num_attn_layers)
    return;
  const int32_t pool_id = page_map[lp];
  if (pool_id < 0)
    return;

  uint8_t *slot =
      pool_base + (static_cast<size_t>(pool_id) * tbl.num_attn_layers + layer) *
                      tbl.layer_page_size;

  uint8_t *act_k =
      reinterpret_cast<uint8_t *>(tbl.k_cache[layer]) + lp * tbl.kv_page_bytes;
  uint8_t *act_v =
      reinterpret_cast<uint8_t *>(tbl.v_cache[layer]) + lp * tbl.kv_page_bytes;
  uint8_t *act_ks =
      reinterpret_cast<uint8_t *>(tbl.k_scales[layer]) + lp * tbl.sc_page_bytes;
  uint8_t *act_vs =
      reinterpret_cast<uint8_t *>(tbl.v_scales[layer]) + lp * tbl.sc_page_bytes;
  uint8_t *act_kc = reinterpret_cast<uint8_t *>(tbl.k_comp_i8[layer]) +
                    lp * tbl.comp_i8_bytes;
  uint8_t *act_kcs = reinterpret_cast<uint8_t *>(tbl.k_comp_scale[layer]) +
                     lp * tbl.comp_sc_bytes;

  size_t off = 0;
  if constexpr (kSave) {
    copy_16b(slot + off, act_k, tbl.kv_page_bytes);
    off += tbl.kv_page_bytes;
    copy_16b(slot + off, act_v, tbl.kv_page_bytes);
    off += tbl.kv_page_bytes;
    copy_16b(slot + off, act_ks, tbl.sc_page_bytes);
    off += tbl.sc_page_bytes;
    copy_16b(slot + off, act_vs, tbl.sc_page_bytes);
    off += tbl.sc_page_bytes;
    copy_16b(slot + off, act_kc, tbl.comp_i8_bytes);
    off += tbl.comp_i8_bytes;
    copy_16b(slot + off, act_kcs, tbl.comp_sc_bytes);
  } else {
    copy_16b(act_k, slot + off, tbl.kv_page_bytes);
    off += tbl.kv_page_bytes;
    copy_16b(act_v, slot + off, tbl.kv_page_bytes);
    off += tbl.kv_page_bytes;
    copy_16b(act_ks, slot + off, tbl.sc_page_bytes);
    off += tbl.sc_page_bytes;
    copy_16b(act_vs, slot + off, tbl.sc_page_bytes);
    off += tbl.sc_page_bytes;
    copy_16b(act_kc, slot + off, tbl.comp_i8_bytes);
    off += tbl.comp_i8_bytes;
    copy_16b(act_kcs, slot + off, tbl.comp_sc_bytes);
  }
}

// Single-launch recurrent + conv + PLE + last_hc + boundary tail pages +
// indexer ring tails pack/unpack!
// Grid = num_gdn_layers + 2 (e.g. 32 blocks), Block = 256 threads.
template <bool kSave>
__global__ void prefix_recurrent_pack_unpack_kernel(
    DeviceLayerTable tbl, uint8_t *__restrict__ rec_slot, int32_t seq_len,
    int32_t mtp_len, int32_t tail_page_base, int32_t num_tail_pages,
    bool has_mtp, bool copy_tails) {
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const size_t gdn_per_layer = tbl.gdn_state_bytes + tbl.gdn_conv_bytes;

  if (bid < tbl.num_gdn_layers) {
    uint8_t *dst_gdn = rec_slot + static_cast<size_t>(bid) * gdn_per_layer;
    uint8_t *act_st = reinterpret_cast<uint8_t *>(tbl.gdn_states[bid]);
    uint8_t *act_cv = reinterpret_cast<uint8_t *>(tbl.gdn_convs[bid]);
    if constexpr (kSave) {
      copy_16b(dst_gdn, act_st, tbl.gdn_state_bytes);
      copy_16b(dst_gdn + tbl.gdn_state_bytes, act_cv, tbl.gdn_conv_bytes);
    } else {
      copy_16b(act_st, dst_gdn, tbl.gdn_state_bytes);
      copy_16b(act_cv, dst_gdn + tbl.gdn_state_bytes, tbl.gdn_conv_bytes);
    }
    return;
  }

  const size_t meta_off =
      static_cast<size_t>(tbl.num_gdn_layers) * gdn_per_layer;
  if (bid == tbl.num_gdn_layers) {
    // PLE conv + last_hc + trailing k_raw_ring / k_pos_ring rows for all layers
    uint8_t *ple_slot = rec_slot + meta_off;
    uint8_t *hc_slot = ple_slot + kPleConvBytes;
    uint8_t *ring_slot = hc_slot + kLastHcBytes;

    if constexpr (kSave) {
      copy_16b(ple_slot, reinterpret_cast<uint8_t *>(tbl.ple_conv),
               kPleConvBytes);
      copy_16b(hc_slot, reinterpret_cast<uint8_t *>(tbl.last_hc), kLastHcBytes);
    } else {
      copy_16b(reinterpret_cast<uint8_t *>(tbl.ple_conv), ple_slot,
               kPleConvBytes);
      copy_16b(reinterpret_cast<uint8_t *>(tbl.last_hc), hc_slot, kLastHcBytes);
    }

    if (copy_tails) {
      const int32_t tid = static_cast<int32_t>(threadIdx.x);
      for (int32_t layer = 0; layer < tbl.num_attn_layers; ++layer) {
        const bool is_mtp_layer = has_mtp && (layer == tbl.num_attn_layers - 1);
        const int32_t len = is_mtp_layer ? mtp_len : seq_len;
        const int32_t rem = len & 3;
        const int32_t base_pos = len - rem;
        for (int32_t r = 0; r < rem; ++r) {
          const int32_t ring_idx = (base_pos + r) & kRingMask;
          uint8_t *r_buf =
              ring_slot +
              (static_cast<size_t>(layer) * kMaxRingRem + r) * kRingRowStride;
          float *r_raw = reinterpret_cast<float *>(r_buf);
          int32_t *r_pos =
              reinterpret_cast<int32_t *>(r_buf + 128 * sizeof(float));
          float *act_raw =
              tbl.k_raw_ring[layer] + static_cast<size_t>(ring_idx) * 128;
          int32_t *act_pos =
              tbl.k_pos_ring[layer] + static_cast<size_t>(ring_idx) * 3;
          if (tid < 128) {
            if constexpr (kSave)
              r_raw[tid] = act_raw[tid];
            else
              act_raw[tid] = r_raw[tid];
          }
          if (tid < 3) {
            if constexpr (kSave)
              r_pos[tid] = act_pos[tid];
            else
              act_pos[tid] = r_pos[tid];
          }
        }
      }
    }
    return;
  }

  // Final block: copy <=2 boundary tail pages across all attention layers!
  if (bid == tbl.num_gdn_layers + 1 && copy_tails && num_tail_pages > 0) {
    const size_t tail_pages_off =
        meta_off + kPleConvBytes + kLastHcBytes +
        static_cast<size_t>(tbl.num_attn_layers) * kMaxRingRem * kRingRowStride;
    uint8_t *tbase = rec_slot + tail_pages_off;
    for (int32_t tp = 0; tp < num_tail_pages; ++tp) {
      const int32_t lp = tail_page_base + tp;
      for (int32_t layer = 0; layer < tbl.num_attn_layers; ++layer) {
        uint8_t *slot =
            tbase + (static_cast<size_t>(tp) * tbl.num_attn_layers + layer) *
                        tbl.layer_page_size;
        uint8_t *act_k = reinterpret_cast<uint8_t *>(tbl.k_cache[layer]) +
                         lp * tbl.kv_page_bytes;
        uint8_t *act_v = reinterpret_cast<uint8_t *>(tbl.v_cache[layer]) +
                         lp * tbl.kv_page_bytes;
        uint8_t *act_ks = reinterpret_cast<uint8_t *>(tbl.k_scales[layer]) +
                          lp * tbl.sc_page_bytes;
        uint8_t *act_vs = reinterpret_cast<uint8_t *>(tbl.v_scales[layer]) +
                          lp * tbl.sc_page_bytes;
        uint8_t *act_kc = reinterpret_cast<uint8_t *>(tbl.k_comp_i8[layer]) +
                          lp * tbl.comp_i8_bytes;
        uint8_t *act_kcs =
            reinterpret_cast<uint8_t *>(tbl.k_comp_scale[layer]) +
            lp * tbl.comp_sc_bytes;

        size_t off = 0;
        if constexpr (kSave) {
          copy_16b(slot + off, act_k, tbl.kv_page_bytes);
          off += tbl.kv_page_bytes;
          copy_16b(slot + off, act_v, tbl.kv_page_bytes);
          off += tbl.kv_page_bytes;
          copy_16b(slot + off, act_ks, tbl.sc_page_bytes);
          off += tbl.sc_page_bytes;
          copy_16b(slot + off, act_vs, tbl.sc_page_bytes);
          off += tbl.sc_page_bytes;
          copy_16b(slot + off, act_kc, tbl.comp_i8_bytes);
          off += tbl.comp_i8_bytes;
          copy_16b(slot + off, act_kcs, tbl.comp_sc_bytes);
        } else {
          copy_16b(act_k, slot + off, tbl.kv_page_bytes);
          off += tbl.kv_page_bytes;
          copy_16b(act_v, slot + off, tbl.kv_page_bytes);
          off += tbl.kv_page_bytes;
          copy_16b(act_ks, slot + off, tbl.sc_page_bytes);
          off += tbl.sc_page_bytes;
          copy_16b(act_vs, slot + off, tbl.sc_page_bytes);
          off += tbl.sc_page_bytes;
          copy_16b(act_kc, slot + off, tbl.comp_i8_bytes);
          off += tbl.comp_i8_bytes;
          copy_16b(act_kcs, slot + off, tbl.comp_sc_bytes);
        }
      }
    }
  }
}

struct KvPageRecord {
  uint64_t page_hash = 0;
  int32_t ref_count = 0;
  bool valid = false;
};

struct PrefixEntry {
  int32_t id = -1;
  bool committed = false;
  uint64_t key_hash = 0;
  int32_t num_tokens = 0;
  int32_t mtp_len = 0;
  int32_t next_text_pos = 0;
  int32_t mrope_pos_delta = 0;
  std::array<int32_t, 2> ple_ctx = {248044, 248044};

  std::vector<int32_t> tokens;
  std::vector<PrefixImageSig> img_sigs;

  // Deduplicated complete 16-token KV pages (0 .. num_full_pages-1).
  int32_t num_full_pages = 0;
  int32_t tail_page_base = 0;
  int32_t num_tail_pages = 0;
  std::vector<int32_t> pool_page_ids;
  // Tier-2 Pinned Host KV page IDs when KV pages have been demoted to Host RAM.
  std::vector<int32_t> host_page_ids;
  bool kv_on_host = false;
  // Subset of `pool_page_ids` that need writing during save (-1 = already in
  // pool).
  std::vector<int32_t> save_page_map;

  // Recurrent slot location: either GPU slot >= 0, or host_slot >= 0 (Tier-2).
  int32_t gpu_rec_slot = -1;
  int32_t host_rec_slot = -1;
  std::list<int32_t>::iterator lru_it;
  bool in_lru = false;
};

struct RankCacheStorage {
  int rank = 0;
  int device_id = 0;
  std::vector<DeviceLayerTable> slot_tbls;
  StaticArena kv_pool_arena;
  StaticArena rec_pool_arena;
  uint8_t *kv_pool_base = nullptr;
  uint8_t *rec_pool_base = nullptr;
  int32_t *d_page_map = nullptr;
  int32_t *h_page_map_pin = nullptr;
  size_t full_kv_page_bytes = 0;
  size_t rec_slot_bytes = 0;
  size_t total_gpu_bytes = 0;
  size_t total_host_bytes = 0;

  // Pre-allocated Tier-2 pinned Host slabs (zero runtime cudaHostAlloc!).
  uint8_t *host_rec_pool_base = nullptr;
  uint8_t *host_kv_pool_base = nullptr;

  ~RankCacheStorage() { release(); }

  void release() {
    if (host_rec_pool_base) {
      cudaFreeHost(host_rec_pool_base);
      host_rec_pool_base = nullptr;
    }
    if (host_kv_pool_base) {
      cudaFreeHost(host_kv_pool_base);
      host_kv_pool_base = nullptr;
    }
    if (h_page_map_pin) {
      cudaFreeHost(h_page_map_pin);
      h_page_map_pin = nullptr;
    }
    if (d_page_map) {
      CudaDeviceGuard guard(device_id);
      cudaFree(d_page_map);
      d_page_map = nullptr;
    }
    rec_pool_arena.release();
    kv_pool_arena.release();
    kv_pool_base = nullptr;
    rec_pool_base = nullptr;
  }
};

} // namespace

struct Qwen4PrefixCache::Impl {
  Qwen4PrefixCacheConfig cfg;
  int world_size = 0;
  int32_t max_seq_pages = 0;
  bool has_mtp = false;
  std::vector<std::unique_ptr<RankCacheStorage>> ranks;

  // Tier-1 GPU KV page pool allocator (refcounted + hash-deduplicated).
  std::vector<KvPageRecord> kv_pages;
  std::vector<int32_t> free_kv_pages;
  std::unordered_map<uint64_t, int32_t> page_hash_to_id;

  // Tier-2 Pinned Host KV page pool allocator (refcounted + hash-deduplicated).
  std::vector<KvPageRecord> host_kv_pages;
  std::vector<int32_t> free_host_kv_pages;
  std::unordered_map<uint64_t, int32_t> host_page_hash_to_id;

  // Recurrent GPU / Host slot free lists.
  std::vector<int32_t> free_gpu_rec_slots;
  std::vector<int32_t> free_host_rec_slots;

  // Entries & LRU ordering (front = MRU, back = LRU).
  std::vector<std::unique_ptr<PrefixEntry>> entries;
  std::list<int32_t> lru_order;
  std::unordered_map<uint64_t, int32_t> key_to_entry;
  std::set<int32_t> active_lengths;

  Qwen4PrefixCacheStats stats;

  void touch_lru(PrefixEntry &e) {
    if (e.in_lru) {
      lru_order.erase(e.lru_it);
    }
    lru_order.push_front(e.id);
    e.lru_it = lru_order.begin();
    e.in_lru = true;
  }

  void release_entry_gpu_kv_pages(PrefixEntry &e) {
    for (int32_t pid : e.pool_page_ids) {
      if (pid < 0 || pid >= static_cast<int32_t>(kv_pages.size()))
        continue;
      auto &rec = kv_pages[static_cast<size_t>(pid)];
      if (rec.ref_count > 0) {
        --rec.ref_count;
      }
      if (rec.ref_count == 0 && rec.valid) {
        page_hash_to_id.erase(rec.page_hash);
        rec.valid = false;
        rec.page_hash = 0;
        free_kv_pages.push_back(pid);
      }
    }
    e.pool_page_ids.clear();
  }

  void release_entry_host_kv_pages(PrefixEntry &e) {
    for (int32_t hpid : e.host_page_ids) {
      if (hpid < 0 || hpid >= static_cast<int32_t>(host_kv_pages.size()))
        continue;
      auto &rec = host_kv_pages[static_cast<size_t>(hpid)];
      if (rec.ref_count > 0) {
        --rec.ref_count;
      }
      if (rec.ref_count == 0 && rec.valid) {
        host_page_hash_to_id.erase(rec.page_hash);
        rec.valid = false;
        rec.page_hash = 0;
        free_host_kv_pages.push_back(hpid);
      }
    }
    e.host_page_ids.clear();
    e.kv_on_host = false;
  }

  void release_entry_kv_pages(PrefixEntry &e) {
    release_entry_gpu_kv_pages(e);
    release_entry_host_kv_pages(e);
  }

  void rebuild_active_lengths() {
    active_lengths.clear();
    for (const auto &kv : key_to_entry) {
      const auto &e = entries[static_cast<size_t>(kv.second)];
      if (e && e->committed)
        active_lengths.insert(e->num_tokens);
    }
  }

  // Completely evicts the LRU entry (skipping `protected_id` if >= 0).
  bool evict_one_entry(int32_t protected_id = -1) {
    for (auto it = lru_order.rbegin(); it != lru_order.rend(); ++it) {
      if (*it == protected_id)
        continue;
      const int32_t victim_id = *it;
      auto &v = *entries[static_cast<size_t>(victim_id)];
      lru_order.erase(v.lru_it);
      v.in_lru = false;
      key_to_entry.erase(v.key_hash);
      release_entry_kv_pages(v);
      if (v.gpu_rec_slot >= 0) {
        free_gpu_rec_slots.push_back(v.gpu_rec_slot);
        v.gpu_rec_slot = -1;
      }
      if (v.host_rec_slot >= 0) {
        free_host_rec_slots.push_back(v.host_rec_slot);
        v.host_rec_slot = -1;
      }
      v.committed = false;
      v.tokens.clear();
      v.img_sigs.clear();
      stats.evictions += 1;
      rebuild_active_lengths();
      return true;
    }
    return false;
  }

  // Evicts the LRU entry that currently holds Host KV pages (skipping both
  // `protected_a` and `protected_b` so an entry being demoted or promoted is
  // never evicted).
  bool evict_one_host_kv_entry(int32_t protected_a, int32_t protected_b = -1) {
    for (auto it = lru_order.rbegin(); it != lru_order.rend(); ++it) {
      if (*it == protected_a || *it == protected_b)
        continue;
      auto &v = *entries[static_cast<size_t>(*it)];
      if (!v.kv_on_host || v.host_page_ids.empty())
        continue;
      lru_order.erase(v.lru_it);
      v.in_lru = false;
      key_to_entry.erase(v.key_hash);
      release_entry_kv_pages(v);
      if (v.gpu_rec_slot >= 0) {
        free_gpu_rec_slots.push_back(v.gpu_rec_slot);
        v.gpu_rec_slot = -1;
      }
      if (v.host_rec_slot >= 0) {
        free_host_rec_slots.push_back(v.host_rec_slot);
        v.host_rec_slot = -1;
      }
      v.committed = false;
      v.tokens.clear();
      v.img_sigs.clear();
      stats.evictions += 1;
      rebuild_active_lengths();
      return true;
    }
    return false;
  }

  // Evicts the LRU entry that currently owns a Tier-2 Host recurrent slot.
  bool evict_one_host_rec_entry(int32_t protected_a, int32_t protected_b = -1) {
    for (auto it = lru_order.rbegin(); it != lru_order.rend(); ++it) {
      if (*it == protected_a || *it == protected_b)
        continue;
      auto &v = *entries[static_cast<size_t>(*it)];
      if (v.host_rec_slot < 0)
        continue;
      lru_order.erase(v.lru_it);
      v.in_lru = false;
      key_to_entry.erase(v.key_hash);
      release_entry_kv_pages(v);
      if (v.gpu_rec_slot >= 0) {
        free_gpu_rec_slots.push_back(v.gpu_rec_slot);
        v.gpu_rec_slot = -1;
      }
      free_host_rec_slots.push_back(v.host_rec_slot);
      v.host_rec_slot = -1;
      v.committed = false;
      v.tokens.clear();
      v.img_sigs.clear();
      stats.evictions += 1;
      rebuild_active_lengths();
      return true;
    }
    return false;
  }

  // Demotes the LRU GPU-KV-resident entry's KV pages into Tier-2 Pinned Host
  // RAM (returning true if at least one GPU KV entry was demoted or evicted).
  bool reclaim_gpu_kv_pages(int32_t protected_id = -1) {
    if (cfg.max_host_kv_pages > 0) {
      for (auto it = lru_order.rbegin(); it != lru_order.rend(); ++it) {
        if (*it == protected_id)
          continue;
        auto &v = *entries[static_cast<size_t>(*it)];
        if (v.kv_on_host || v.pool_page_ids.empty())
          continue;
        if (static_cast<int32_t>(v.pool_page_ids.size()) >
            cfg.max_host_kv_pages) {
          break;
        }
        auto needed_host = [&]() -> int32_t {
          int32_t n = 0;
          for (int32_t pid : v.pool_page_ids) {
            const uint64_t ph = kv_pages[static_cast<size_t>(pid)].page_hash;
            if (host_page_hash_to_id.find(ph) == host_page_hash_to_id.end())
              ++n;
          }
          return n;
        };
        while (static_cast<int32_t>(free_host_kv_pages.size()) <
               needed_host()) {
          if (!evict_one_host_kv_entry(v.id, protected_id))
            break;
        }
        if (static_cast<int32_t>(free_host_kv_pages.size()) >= needed_host()) {
          std::vector<int32_t> new_hpids;
          new_hpids.reserve(v.pool_page_ids.size());
          bool ok = true;
          for (int32_t pid : v.pool_page_ids) {
            const uint64_t ph = kv_pages[static_cast<size_t>(pid)].page_hash;
            auto hit = host_page_hash_to_id.find(ph);
            if (hit != host_page_hash_to_id.end()) {
              host_kv_pages[static_cast<size_t>(hit->second)].ref_count += 1;
              new_hpids.push_back(hit->second);
            } else {
              const int32_t hpid = free_host_kv_pages.back();
              free_host_kv_pages.pop_back();
              for (int r = 0; r < world_size; ++r) {
                auto &rs = *ranks[static_cast<size_t>(r)];
                CudaDeviceGuard guard(rs.device_id);
                const uint8_t *src =
                    rs.kv_pool_base +
                    static_cast<size_t>(pid) * rs.full_kv_page_bytes;
                uint8_t *dst =
                    rs.host_kv_pool_base +
                    static_cast<size_t>(hpid) * rs.full_kv_page_bytes;
                if (cudaMemcpy(dst, src, rs.full_kv_page_bytes,
                               cudaMemcpyDeviceToHost) != cudaSuccess) {
                  ok = false;
                  break;
                }
              }
              if (!ok) {
                free_host_kv_pages.push_back(hpid);
                break;
              }
              auto &hrec = host_kv_pages[static_cast<size_t>(hpid)];
              hrec.page_hash = ph;
              hrec.ref_count = 1;
              hrec.valid = true;
              host_page_hash_to_id[ph] = hpid;
              new_hpids.push_back(hpid);
            }
          }
          if (ok) {
            v.host_page_ids = std::move(new_hpids);
            v.kv_on_host = true;
            release_entry_gpu_kv_pages(v);
            return true;
          }
          // Roll back partially allocated host pages on copy error.
          v.host_page_ids = std::move(new_hpids);
          release_entry_host_kv_pages(v);
        }
        break;
      }
    }
    return evict_one_entry(protected_id);
  }

  // Promotes an entry's Tier-2 Host KV pages back into Tier-1 GPU KV Pool.
  bool promote_entry_kv_to_gpu(PrefixEntry &e) {
    if (!e.kv_on_host)
      return true;
    if (static_cast<int32_t>(e.host_page_ids.size()) > cfg.max_gpu_kv_pages)
      return false;

    auto needed_gpu = [&]() -> int32_t {
      int32_t n = 0;
      for (int32_t hpid : e.host_page_ids) {
        const uint64_t ph = host_kv_pages[static_cast<size_t>(hpid)].page_hash;
        if (page_hash_to_id.find(ph) == page_hash_to_id.end())
          ++n;
      }
      return n;
    };
    while (static_cast<int32_t>(free_kv_pages.size()) < needed_gpu()) {
      if (!reclaim_gpu_kv_pages(e.id))
        return false;
    }

    std::vector<int32_t> new_gpids;
    new_gpids.reserve(e.host_page_ids.size());
    for (int32_t hpid : e.host_page_ids) {
      const uint64_t ph = host_kv_pages[static_cast<size_t>(hpid)].page_hash;
      auto pit = page_hash_to_id.find(ph);
      if (pit != page_hash_to_id.end()) {
        kv_pages[static_cast<size_t>(pit->second)].ref_count += 1;
        new_gpids.push_back(pit->second);
      } else {
        const int32_t pid = free_kv_pages.back();
        free_kv_pages.pop_back();
        for (int r = 0; r < world_size; ++r) {
          auto &rs = *ranks[static_cast<size_t>(r)];
          CudaDeviceGuard guard(rs.device_id);
          const uint8_t *src =
              rs.host_kv_pool_base +
              static_cast<size_t>(hpid) * rs.full_kv_page_bytes;
          uint8_t *dst = rs.kv_pool_base +
                         static_cast<size_t>(pid) * rs.full_kv_page_bytes;
          if (cudaMemcpy(dst, src, rs.full_kv_page_bytes,
                         cudaMemcpyHostToDevice) != cudaSuccess) {
            free_kv_pages.push_back(pid);
            e.pool_page_ids = std::move(new_gpids);
            release_entry_gpu_kv_pages(e);
            return false;
          }
        }
        auto &grec = kv_pages[static_cast<size_t>(pid)];
        grec.page_hash = ph;
        grec.ref_count = 1;
        grec.valid = true;
        page_hash_to_id[ph] = pid;
        new_gpids.push_back(pid);
      }
    }
    e.pool_page_ids = std::move(new_gpids);
    release_entry_host_kv_pages(e);
    return true;
  }

  // Demotes the LRU GPU-resident recurrent slot to Tier-2 Pinned Host RAM
  // (or evicts it entirely if Host tier is disabled/full).
  int32_t acquire_gpu_rec_slot(int32_t protected_id = -1) {
    if (!free_gpu_rec_slots.empty()) {
      int32_t s = free_gpu_rec_slots.back();
      free_gpu_rec_slots.pop_back();
      return s;
    }
    // Find least-recently-used entry that currently owns a GPU recurrent slot.
    for (auto it = lru_order.rbegin(); it != lru_order.rend(); ++it) {
      if (*it == protected_id)
        continue;
      auto &victim = *entries[static_cast<size_t>(*it)];
      if (victim.gpu_rec_slot < 0)
        continue;
      const int32_t gpu_slot = victim.gpu_rec_slot;
      if (cfg.max_host_entries > 0) {
        if (free_host_rec_slots.empty()) {
          evict_one_host_rec_entry(victim.id, protected_id);
        }
        if (!free_host_rec_slots.empty()) {
          const int32_t hslot = free_host_rec_slots.back();
          free_host_rec_slots.pop_back();
          bool host_ok = true;
          for (int r = 0; r < world_size; ++r) {
            auto &rs = *ranks[static_cast<size_t>(r)];
            CudaDeviceGuard guard(rs.device_id);
            const uint8_t *src =
                rs.rec_pool_base +
                static_cast<size_t>(gpu_slot) * rs.rec_slot_bytes;
            uint8_t *dst = rs.host_rec_pool_base +
                           static_cast<size_t>(hslot) * rs.rec_slot_bytes;
            if (cudaMemcpy(dst, src, rs.rec_slot_bytes,
                           cudaMemcpyDeviceToHost) != cudaSuccess) {
              host_ok = false;
              break;
            }
          }
          if (host_ok) {
            victim.gpu_rec_slot = -1;
            victim.host_rec_slot = hslot;
            return gpu_slot;
          }
          free_host_rec_slots.push_back(hslot);
        }
      }
      // Fallback: evict entry completely if host demotion unavailable.
      lru_order.erase(victim.lru_it);
      victim.in_lru = false;
      key_to_entry.erase(victim.key_hash);
      release_entry_kv_pages(victim);
      victim.gpu_rec_slot = -1;
      victim.committed = false;
      victim.tokens.clear();
      victim.img_sigs.clear();
      stats.evictions += 1;
      rebuild_active_lengths();
      return gpu_slot;
    }
    return -1;
  }
};

Qwen4PrefixCache::Qwen4PrefixCache() = default;
Qwen4PrefixCache::~Qwen4PrefixCache() = default;

Status Qwen4PrefixCache::init(const Qwen4PrefixCacheConfig &cfg,
                              const std::vector<RankStatePointers> &rank_ptrs) {
  std::vector<std::vector<RankStatePointers>> multi;
  multi.reserve(rank_ptrs.size());
  for (const auto &rp : rank_ptrs) {
    multi.push_back({rp});
  }
  return init_multi_slot(cfg, multi);
}

Status Qwen4PrefixCache::init_multi_slot(
    const Qwen4PrefixCacheConfig &cfg,
    const std::vector<std::vector<RankStatePointers>> &rank_slot_ptrs) {
  cfg_ = cfg;
  initialized_ = false;
  impl_.reset();
  if (!cfg_.enabled || rank_slot_ptrs.empty() || rank_slot_ptrs[0].empty()) {
    return Status::ok();
  }

  auto build_table = [](const RankStatePointers &rp,
                        DeviceLayerTable &tbl) -> Status {
    if (rp.num_attn_layers > kMaxLayers || rp.num_gdn_layers > kMaxGdnLayers) {
      return Status::error(-1, "PrefixCache layer count exceeds limit");
    }
    tbl = DeviceLayerTable{};
    tbl.num_attn_layers = rp.num_attn_layers;
    tbl.num_gdn_layers = rp.num_gdn_layers;
    tbl.kv_page_bytes =
        static_cast<size_t>(rp.attn_hkv_local) * kPageTokens * rp.attn_head_dim;
    tbl.sc_page_bytes =
        static_cast<size_t>(rp.attn_hkv_local) * kPageTokens * sizeof(float);
    tbl.comp_i8_bytes = 4ULL * 128;
    tbl.comp_sc_bytes = 4ULL * sizeof(float);
    tbl.layer_page_size = 2 * tbl.kv_page_bytes + 2 * tbl.sc_page_bytes +
                          tbl.comp_i8_bytes + tbl.comp_sc_bytes;
    tbl.gdn_state_bytes =
        static_cast<size_t>(rp.gdn_hv_local) * 128 * 128 * sizeof(float);
    tbl.gdn_conv_bytes =
        static_cast<size_t>(rp.gdn_dqkv_local) * 3 * sizeof(__nv_bfloat16);
    tbl.ple_conv = rp.ple_conv_state;
    tbl.last_hc = rp.last_hc;

    for (int32_t i = 0; i < rp.num_gdn_layers; ++i) {
      tbl.gdn_states[i] = rp.gdn_states[static_cast<size_t>(i)];
      tbl.gdn_convs[i] = rp.gdn_convs[static_cast<size_t>(i)];
    }
    for (int32_t i = 0; i < rp.num_attn_layers; ++i) {
      tbl.k_cache[i] = rp.k_cache[static_cast<size_t>(i)];
      tbl.v_cache[i] = rp.v_cache[static_cast<size_t>(i)];
      tbl.k_scales[i] = rp.k_scales[static_cast<size_t>(i)];
      tbl.v_scales[i] = rp.v_scales[static_cast<size_t>(i)];
      tbl.k_comp_i8[i] = rp.k_comp_i8[static_cast<size_t>(i)];
      tbl.k_comp_scale[i] = rp.k_comp_scale[static_cast<size_t>(i)];
      tbl.k_raw_ring[i] = rp.k_raw_ring[static_cast<size_t>(i)];
      tbl.k_pos_ring[i] = rp.k_pos_ring[static_cast<size_t>(i)];
    }
    return Status::ok();
  };

  impl_ = std::make_unique<Impl>();
  impl_->cfg = cfg_;
  impl_->world_size = static_cast<int>(rank_slot_ptrs.size());
  impl_->max_seq_pages = rank_slot_ptrs[0][0].max_seq_pages;
  impl_->has_mtp = rank_slot_ptrs[0][0].has_mtp;

  impl_->ranks.resize(static_cast<size_t>(impl_->world_size));
  for (int r = 0; r < impl_->world_size; ++r) {
    const auto &slots = rank_slot_ptrs[static_cast<size_t>(r)];
    const auto &rp = slots[0];
    CudaDeviceGuard guard(rp.device_id);
    auto stg = std::make_unique<RankCacheStorage>();
    stg->rank = r;
    stg->device_id = rp.device_id;
    stg->slot_tbls.resize(slots.size());
    for (size_t s = 0; s < slots.size(); ++s) {
      auto st = build_table(slots[s], stg->slot_tbls[s]);
      if (!st.is_ok())
        return st;
    }
    const auto &tbl = stg->slot_tbls[0];

    const size_t full_kv_page_bytes =
        static_cast<size_t>(tbl.num_attn_layers) * tbl.layer_page_size;
    stg->full_kv_page_bytes = full_kv_page_bytes;
    const size_t kv_pool_bytes =
        static_cast<size_t>(std::max(0, cfg_.max_gpu_kv_pages)) *
        full_kv_page_bytes;
    if (kv_pool_bytes > 0) {
      auto st =
          stg->kv_pool_arena.init(rp.device_id, kv_pool_bytes + 1024 * 1024);
      if (!st.is_ok())
        return st;
      stg->kv_pool_base =
          static_cast<uint8_t *>(stg->kv_pool_arena.allocate(kv_pool_bytes));
      if (!stg->kv_pool_base)
        return Status::error(-1, "PrefixCache GPU KV pool OOM");
    }

    // Per-slot recurrent bytes: 30L GDN + 30L conv + PLE conv + last_hc +
    // indexer ring tails + 2 boundary tail pages across all attention layers.
    const size_t raw_rec_slot =
        static_cast<size_t>(tbl.num_gdn_layers) *
            (tbl.gdn_state_bytes + tbl.gdn_conv_bytes) +
        kPleConvBytes + kLastHcBytes +
        static_cast<size_t>(tbl.num_attn_layers) * kMaxRingRem *
            kRingRowStride +
        2ULL * tbl.num_attn_layers * tbl.layer_page_size;
    stg->rec_slot_bytes = (raw_rec_slot + 255ULL) & ~255ULL;

    const size_t rec_pool_bytes =
        static_cast<size_t>(std::max(1, cfg_.max_gpu_entries)) *
        stg->rec_slot_bytes;
    auto st =
        stg->rec_pool_arena.init(rp.device_id, rec_pool_bytes + 1024 * 1024);
    if (!st.is_ok())
      return st;
    stg->rec_pool_base =
        static_cast<uint8_t *>(stg->rec_pool_arena.allocate(rec_pool_bytes));
    if (!stg->rec_pool_base)
      return Status::error(-1, "PrefixCache GPU recurrent pool OOM");

    EDGENG_CUDA_CHECK(
        cudaMalloc(&stg->d_page_map,
                   static_cast<size_t>(rp.max_seq_pages) * sizeof(int32_t)));
    EDGENG_CUDA_CHECK(
        cudaHostAlloc(&stg->h_page_map_pin,
                      static_cast<size_t>(rp.max_seq_pages) * sizeof(int32_t),
                      cudaHostAllocDefault));

    // Eagerly pre-allocate Tier-2 Pinned Host RAM slabs (snapshots + KV pages).
    size_t host_bytes = 0;
    if (cfg_.max_host_entries > 0) {
      const size_t hrec_bytes =
          static_cast<size_t>(cfg_.max_host_entries) * stg->rec_slot_bytes;
      EDGENG_CUDA_CHECK(cudaHostAlloc(&stg->host_rec_pool_base, hrec_bytes,
                                      cudaHostAllocDefault));
      host_bytes += hrec_bytes;
    }
    if (cfg_.max_host_kv_pages > 0) {
      const size_t hkv_bytes =
          static_cast<size_t>(cfg_.max_host_kv_pages) * full_kv_page_bytes;
      EDGENG_CUDA_CHECK(cudaHostAlloc(&stg->host_kv_pool_base, hkv_bytes,
                                      cudaHostAllocDefault));
      host_bytes += hkv_bytes;
    }

    stg->total_gpu_bytes = kv_pool_bytes + rec_pool_bytes;
    stg->total_host_bytes = host_bytes;
    impl_->ranks[static_cast<size_t>(r)] = std::move(stg);
  }

  impl_->kv_pages.resize(
      static_cast<size_t>(std::max(0, cfg_.max_gpu_kv_pages)));
  impl_->free_kv_pages.reserve(
      static_cast<size_t>(std::max(0, cfg_.max_gpu_kv_pages)));
  for (int32_t p = cfg_.max_gpu_kv_pages - 1; p >= 0; --p) {
    impl_->free_kv_pages.push_back(p);
  }
  impl_->host_kv_pages.resize(
      static_cast<size_t>(std::max(0, cfg_.max_host_kv_pages)));
  impl_->free_host_kv_pages.reserve(
      static_cast<size_t>(std::max(0, cfg_.max_host_kv_pages)));
  for (int32_t p = cfg_.max_host_kv_pages - 1; p >= 0; --p) {
    impl_->free_host_kv_pages.push_back(p);
  }
  for (int32_t s = cfg_.max_gpu_entries - 1; s >= 0; --s) {
    impl_->free_gpu_rec_slots.push_back(s);
  }
  for (int32_t s = cfg_.max_host_entries - 1; s >= 0; --s) {
    impl_->free_host_rec_slots.push_back(s);
  }

  impl_->stats.gpu_bytes_per_rank = impl_->ranks[0]->total_gpu_bytes;
  size_t sum_host = 0;
  for (const auto &rs : impl_->ranks)
    sum_host += rs->total_host_bytes;
  impl_->stats.host_bytes_total = sum_host;
  impl_->stats.max_gpu_kv_pages = cfg_.max_gpu_kv_pages;
  impl_->stats.max_host_kv_pages = cfg_.max_host_kv_pages;
  impl_->stats.max_host_entries = cfg_.max_host_entries;
  initialized_ = true;
  return Status::ok();
}

void Qwen4PrefixCache::clear() {
  if (!initialized_ || !impl_)
    return;
  while (impl_->evict_one_entry()) {
  }
  impl_->entries.clear();
  impl_->key_to_entry.clear();
  impl_->active_lengths.clear();
}

PrefixMatchResult
Qwen4PrefixCache::lookup(const int32_t *tokens, int32_t num_tokens,
                         const std::vector<PrefixImageSig> &img_sigs) {
  PrefixMatchResult res;
  if (!initialized_ || !impl_ || !cfg_.enabled || num_tokens <= 1) {
    return res;
  }
  impl_->stats.lookups += 1;
  if (impl_->active_lengths.empty()) {
    return res;
  }

  std::vector<uint64_t> hashes;
  compute_prefix_hashes(tokens, num_tokens, img_sigs, hashes);

  // Check cached prefix lengths strictly < num_tokens from longest to shortest!
  for (auto it = impl_->active_lengths.rbegin();
       it != impl_->active_lengths.rend(); ++it) {
    const int32_t len = *it;
    if (len >= num_tokens || len < cfg_.min_prefix_tokens)
      continue;
    const uint64_t kh = hashes[static_cast<size_t>(len - 1)];
    auto mit = impl_->key_to_entry.find(kh);
    if (mit == impl_->key_to_entry.end())
      continue;

    auto &entry = *impl_->entries[static_cast<size_t>(mit->second)];
    if (!entry.committed || entry.num_tokens != len)
      continue;
    // Exact collision-free token & image verification!
    if (std::memcmp(entry.tokens.data(), tokens,
                    static_cast<size_t>(len) * sizeof(int32_t)) != 0) {
      continue;
    }
    std::vector<PrefixImageSig> prefix_imgs;
    for (const auto &isig : img_sigs) {
      if (isig.token_offset < len) {
        prefix_imgs.push_back(isig);
      }
    }
    if (prefix_imgs != entry.img_sigs) {
      continue;
    }

    impl_->touch_lru(entry);
    const bool rec_on_host =
        (entry.gpu_rec_slot < 0 && entry.host_rec_slot >= 0);
    const bool kv_on_host = entry.kv_on_host;
    res.from_host_tier = (rec_on_host || kv_on_host);
    if (rec_on_host) {
      const int32_t gpu_slot = impl_->acquire_gpu_rec_slot(entry.id);
      if (gpu_slot < 0)
        return PrefixMatchResult{};
      const int32_t hslot = entry.host_rec_slot;
      bool promote_ok = true;
      for (int r = 0; r < impl_->world_size; ++r) {
        auto &rs = *impl_->ranks[static_cast<size_t>(r)];
        CudaDeviceGuard guard(rs.device_id);
        uint8_t *dst = rs.rec_pool_base +
                       static_cast<size_t>(gpu_slot) * rs.rec_slot_bytes;
        const uint8_t *src = rs.host_rec_pool_base +
                             static_cast<size_t>(hslot) * rs.rec_slot_bytes;
        if (cudaMemcpy(dst, src, rs.rec_slot_bytes, cudaMemcpyHostToDevice) !=
            cudaSuccess) {
          promote_ok = false;
          break;
        }
      }
      if (!promote_ok) {
        impl_->free_gpu_rec_slots.push_back(gpu_slot);
        return PrefixMatchResult{};
      }
      entry.gpu_rec_slot = gpu_slot;
      entry.host_rec_slot = -1;
      impl_->free_host_rec_slots.push_back(hslot);
    }
    if (kv_on_host) {
      if (!impl_->promote_entry_kv_to_gpu(entry))
        return PrefixMatchResult{};
    }

    res.hit = true;
    res.entry_id = entry.id;
    res.matched_tokens = len;
    res.next_text_pos = entry.next_text_pos;
    res.mrope_pos_delta = entry.mrope_pos_delta;
    res.ple_ctx = entry.ple_ctx;

    if (res.from_host_tier)
      impl_->stats.host_hits += 1;
    else
      impl_->stats.gpu_hits += 1;
    impl_->stats.total_matched_tokens += static_cast<uint64_t>(len);
    return res;
  }
  return res;
}

Status Qwen4PrefixCache::restore_rank(int rank, int32_t entry_id,
                                      bool skip_full_kv_copy,
                                      cudaStream_t stream, int32_t slot_id) {
  if (!initialized_ || !impl_ || entry_id < 0 ||
      entry_id >= static_cast<int32_t>(impl_->entries.size())) {
    return Status::error(-1, "Invalid PrefixCache restore entry_id");
  }
  auto &entry = *impl_->entries[static_cast<size_t>(entry_id)];
  auto &rs = *impl_->ranks[static_cast<size_t>(rank)];
  if (slot_id < 0 || slot_id >= static_cast<int32_t>(rs.slot_tbls.size())) {
    return Status::error(-1, "Invalid PrefixCache slot_id");
  }
  const auto &tbl = rs.slot_tbls[static_cast<size_t>(slot_id)];
  CudaDeviceGuard guard(rs.device_id);

  uint8_t *rec_src_dev = nullptr;
  if (entry.gpu_rec_slot >= 0) {
    rec_src_dev = rs.rec_pool_base +
                  static_cast<size_t>(entry.gpu_rec_slot) * rs.rec_slot_bytes;
  } else {
    return Status::error(-1, "PrefixCache entry has no backing GPU slot");
  }

  if (skip_full_kv_copy) {
    if (rank == 0)
      impl_->stats.zero_copy_kv_hits += 1;
  } else if (entry.num_full_pages > 0) {
    std::memcpy(rs.h_page_map_pin, entry.pool_page_ids.data(),
                static_cast<size_t>(entry.num_full_pages) * sizeof(int32_t));
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(
        rs.d_page_map, rs.h_page_map_pin,
        static_cast<size_t>(entry.num_full_pages) * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream));
    dim3 grid(static_cast<unsigned int>(entry.num_full_pages),
              static_cast<unsigned int>(tbl.num_attn_layers));
    prefix_kv_pages_copy_kernel<false><<<grid, 256, 0, stream>>>(
        tbl, rs.kv_pool_base, rs.d_page_map, entry.num_full_pages);
    EDGENG_CUDA_CHECK(cudaGetLastError());
  }

  // Always restore recurrent GDN/conv/PLE/last_hc + boundary tail pages & ring!
  const int32_t rec_blocks = tbl.num_gdn_layers + 2;
  prefix_recurrent_pack_unpack_kernel<false><<<rec_blocks, 256, 0, stream>>>(
      tbl, rec_src_dev, entry.num_tokens, entry.mtp_len, entry.tail_page_base,
      entry.num_tail_pages, impl_->has_mtp,
      /*copy_tails=*/true);
  EDGENG_CUDA_CHECK(cudaGetLastError());

  // Zero trailing compressed indexer blocks >= (len / 4) so no stale keys from
  // a previous longer sequence ever contaminate incomplete trailing blocks!
  const int32_t max_comp_blocks = impl_->max_seq_pages * 4;
  for (int32_t layer = 0; layer < tbl.num_attn_layers; ++layer) {
    const bool is_mtp = impl_->has_mtp && (layer == tbl.num_attn_layers - 1);
    const int32_t len = is_mtp ? entry.mtp_len : entry.num_tokens;
    const int32_t valid_blks = len / 4;
    if (valid_blks < max_comp_blocks) {
      const size_t tail_blks =
          static_cast<size_t>(max_comp_blocks - valid_blks);
      EDGENG_CUDA_CHECK(cudaMemsetAsync(
          tbl.k_comp_i8[layer] + static_cast<size_t>(valid_blks) * 128, 0,
          tail_blks * 128, stream));
      EDGENG_CUDA_CHECK(cudaMemsetAsync(tbl.k_comp_scale[layer] +
                                            static_cast<size_t>(valid_blks),
                                        0, tail_blks * sizeof(float), stream));
    }
  }
  return Status::ok();
}

int32_t
Qwen4PrefixCache::begin_save(const int32_t *tokens, int32_t num_tokens,
                             const std::vector<PrefixImageSig> &img_sigs,
                             int32_t next_text_pos, int32_t mrope_pos_delta,
                             const std::array<int32_t, 2> &ple_ctx) {
  if (!initialized_ || !impl_ || !cfg_.enabled ||
      num_tokens < cfg_.min_prefix_tokens) {
    return -1;
  }

  std::vector<uint64_t> hashes;
  compute_prefix_hashes(tokens, num_tokens, img_sigs, hashes);
  const uint64_t key_hash = hashes[static_cast<size_t>(num_tokens - 1)];

  // Already cached? Just refresh LRU!
  auto it = impl_->key_to_entry.find(key_hash);
  if (it != impl_->key_to_entry.end()) {
    auto &existing = *impl_->entries[static_cast<size_t>(it->second)];
    if (existing.committed && existing.num_tokens == num_tokens &&
        std::memcmp(existing.tokens.data(), tokens,
                    static_cast<size_t>(num_tokens) * sizeof(int32_t)) == 0) {
      impl_->touch_lru(existing);
      return -1;
    }
  }

  // Complete pages shared by BOTH Main (num_tokens) and MTP (num_tokens - 1).
  const int32_t mtp_len = impl_->has_mtp ? (num_tokens - 1) : num_tokens;
  const int32_t min_len = std::min(num_tokens, mtp_len);
  const int32_t num_full_pages = min_len / kPageTokens;
  const int32_t total_pages = (num_tokens + kPageTokens - 1) / kPageTokens;
  const int32_t tail_page_base = num_full_pages;
  const int32_t num_tail_pages =
      std::min(2, std::max(0, total_pages - num_full_pages));

  // Recompute needed new KV pages after every eviction so we never underflow.
  auto count_needed_pages = [&]() -> int32_t {
    int32_t n = 0;
    for (int32_t p = 0; p < num_full_pages; ++p) {
      const uint64_t ph =
          hashes[static_cast<size_t>((p + 1) * kPageTokens - 1)];
      if (impl_->page_hash_to_id.find(ph) == impl_->page_hash_to_id.end()) {
        ++n;
      }
    }
    return n;
  };
  if (num_full_pages > cfg_.max_gpu_kv_pages) {
    return -1; // Single sequence exceeds total KV cache pool capacity.
  }
  while (static_cast<int32_t>(impl_->free_kv_pages.size()) <
         count_needed_pages()) {
    if (!impl_->reclaim_gpu_kv_pages())
      return -1;
  }

  const int32_t gpu_rec_slot = impl_->acquire_gpu_rec_slot();
  if (gpu_rec_slot < 0)
    return -1;

  // Allocate or reuse PrefixEntry container.
  int32_t eid = -1;
  for (size_t i = 0; i < impl_->entries.size(); ++i) {
    if (impl_->entries[i] && !impl_->entries[i]->committed &&
        impl_->entries[i]->gpu_rec_slot < 0 &&
        impl_->entries[i]->host_rec_slot < 0) {
      eid = static_cast<int32_t>(i);
      break;
    }
  }
  if (eid < 0) {
    eid = static_cast<int32_t>(impl_->entries.size());
    impl_->entries.push_back(std::make_unique<PrefixEntry>());
  }

  auto &e = *impl_->entries[static_cast<size_t>(eid)];
  e.id = eid;
  e.committed = false;
  e.key_hash = key_hash;
  e.num_tokens = num_tokens;
  e.mtp_len = mtp_len;
  e.next_text_pos = next_text_pos;
  e.mrope_pos_delta = mrope_pos_delta;
  e.ple_ctx = ple_ctx;
  e.tokens.assign(tokens, tokens + num_tokens);
  e.img_sigs.clear();
  for (const auto &isig : img_sigs) {
    if (isig.token_offset < num_tokens) {
      e.img_sigs.push_back(isig);
    }
  }
  e.num_full_pages = num_full_pages;
  e.tail_page_base = tail_page_base;
  e.num_tail_pages = num_tail_pages;
  e.gpu_rec_slot = gpu_rec_slot;
  e.host_rec_slot = -1;
  e.pool_page_ids.resize(static_cast<size_t>(num_full_pages));
  e.save_page_map.resize(static_cast<size_t>(num_full_pages));

  for (int32_t p = 0; p < num_full_pages; ++p) {
    const uint64_t ph = hashes[static_cast<size_t>((p + 1) * kPageTokens - 1)];
    auto pit = impl_->page_hash_to_id.find(ph);
    if (pit != impl_->page_hash_to_id.end()) {
      const int32_t pid = pit->second;
      impl_->kv_pages[static_cast<size_t>(pid)].ref_count += 1;
      e.pool_page_ids[static_cast<size_t>(p)] = pid;
      e.save_page_map[static_cast<size_t>(p)] = -1; // Already stored!
    } else {
      const int32_t pid = impl_->free_kv_pages.back();
      impl_->free_kv_pages.pop_back();
      auto &rec = impl_->kv_pages[static_cast<size_t>(pid)];
      rec.page_hash = ph;
      rec.ref_count = 1;
      rec.valid = true;
      impl_->page_hash_to_id[ph] = pid;
      e.pool_page_ids[static_cast<size_t>(p)] = pid;
      e.save_page_map[static_cast<size_t>(p)] = pid; // Copy this new page!
    }
  }
  return eid;
}

Status Qwen4PrefixCache::save_rank(int rank, int32_t entry_id,
                                   cudaStream_t stream, int32_t slot_id) {
  if (!initialized_ || !impl_ || entry_id < 0 ||
      entry_id >= static_cast<int32_t>(impl_->entries.size())) {
    return Status::ok();
  }
  auto &entry = *impl_->entries[static_cast<size_t>(entry_id)];
  auto &rs = *impl_->ranks[static_cast<size_t>(rank)];
  if (slot_id < 0 || slot_id >= static_cast<int32_t>(rs.slot_tbls.size())) {
    return Status::error(-1, "Invalid PrefixCache save slot_id");
  }
  const auto &tbl = rs.slot_tbls[static_cast<size_t>(slot_id)];
  CudaDeviceGuard guard(rs.device_id);

  // 1. Copy ONLY newly allocated KV pages into the deduplicated GPU pool!
  if (entry.num_full_pages > 0) {
    bool any_new = false;
    for (int32_t pid : entry.save_page_map) {
      if (pid >= 0) {
        any_new = true;
        break;
      }
    }
    if (any_new) {
      std::memcpy(rs.h_page_map_pin, entry.save_page_map.data(),
                  static_cast<size_t>(entry.num_full_pages) * sizeof(int32_t));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(
          rs.d_page_map, rs.h_page_map_pin,
          static_cast<size_t>(entry.num_full_pages) * sizeof(int32_t),
          cudaMemcpyHostToDevice, stream));
      dim3 grid(static_cast<unsigned int>(entry.num_full_pages),
                static_cast<unsigned int>(tbl.num_attn_layers));
      prefix_kv_pages_copy_kernel<true><<<grid, 256, 0, stream>>>(
          tbl, rs.kv_pool_base, rs.d_page_map, entry.num_full_pages);
      EDGENG_CUDA_CHECK(cudaGetLastError());
    }
  }

  // 2. Pack recurrent GDN/conv/PLE/last_hc + boundary tail pages + ring tails.
  uint8_t *rec_dst =
      rs.rec_pool_base +
      static_cast<size_t>(entry.gpu_rec_slot) * rs.rec_slot_bytes;
  const int32_t rec_blocks = tbl.num_gdn_layers + 2;
  prefix_recurrent_pack_unpack_kernel<true><<<rec_blocks, 256, 0, stream>>>(
      tbl, rec_dst, entry.num_tokens, entry.mtp_len, entry.tail_page_base,
      entry.num_tail_pages, impl_->has_mtp, /*copy_tails=*/true);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

void Qwen4PrefixCache::commit_save(int32_t entry_id) {
  if (!initialized_ || !impl_ || entry_id < 0 ||
      entry_id >= static_cast<int32_t>(impl_->entries.size())) {
    return;
  }
  auto &e = *impl_->entries[static_cast<size_t>(entry_id)];
  e.committed = true;
  e.save_page_map.clear();
  impl_->key_to_entry[e.key_hash] = e.id;
  impl_->active_lengths.insert(e.num_tokens);
  impl_->touch_lru(e);
  impl_->stats.saves += 1;
}

Qwen4PrefixCacheStats Qwen4PrefixCache::stats() const {
  if (!initialized_ || !impl_)
    return {};
  Qwen4PrefixCacheStats out = impl_->stats;
  out.active_entries = static_cast<int32_t>(impl_->key_to_entry.size());
  out.used_kv_pages =
      cfg_.max_gpu_kv_pages - static_cast<int32_t>(impl_->free_kv_pages.size());
  out.used_host_kv_pages =
      cfg_.max_host_kv_pages -
      static_cast<int32_t>(impl_->free_host_kv_pages.size());
  return out;
}

} // namespace edgeng::models::qwen4_moe
