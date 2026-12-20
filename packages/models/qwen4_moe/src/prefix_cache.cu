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
constexpr int32_t kStageBatch = 64; // ~6 MiB batched Host spill/promote slab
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
  size_t kv_page_bytes;   // h_kv_l * 16 * head_dim
  size_t sc_page_bytes;   // h_kv_l * 16 * 4
  size_t comp_i8_bytes;   // 4 * 128 = 512
  size_t comp_sc_bytes;   // 4 * 4 = 16
  size_t layer_page_size; // aligned to 64B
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

// Batched pack/unpack between unified physical GPU KV pool pages and a compact
// device staging buffer (used exclusively for Tier-2 Pinned Host D2H spill and
// H2D promotion). Grid = (num_pages, num_attn_layers), Block = 256.
template <bool kPack>
__global__ void prefix_phys_pages_stage_kernel(
    DeviceLayerTable tbl, uint8_t *__restrict__ stage_base,
    const int32_t *__restrict__ phys_page_ids, int32_t num_pages) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x);
  const int32_t layer = static_cast<int32_t>(blockIdx.y);
  if (idx >= num_pages || layer >= tbl.num_attn_layers)
    return;
  const int32_t phys = phys_page_ids[idx];
  if (phys < 0)
    return;

  const size_t p_sz = static_cast<size_t>(phys);
  uint8_t *slot =
      stage_base + (static_cast<size_t>(idx) * tbl.num_attn_layers + layer) *
                       tbl.layer_page_size;

  uint8_t *act_k = reinterpret_cast<uint8_t *>(tbl.k_cache[layer]) +
                   p_sz * tbl.kv_page_bytes;
  uint8_t *act_v = reinterpret_cast<uint8_t *>(tbl.v_cache[layer]) +
                   p_sz * tbl.kv_page_bytes;
  uint8_t *act_ks = reinterpret_cast<uint8_t *>(tbl.k_scales[layer]) +
                    p_sz * tbl.sc_page_bytes;
  uint8_t *act_vs = reinterpret_cast<uint8_t *>(tbl.v_scales[layer]) +
                    p_sz * tbl.sc_page_bytes;
  uint8_t *act_kc = reinterpret_cast<uint8_t *>(tbl.k_comp_i8[layer]) +
                    p_sz * tbl.comp_i8_bytes;
  uint8_t *act_kcs = reinterpret_cast<uint8_t *>(tbl.k_comp_scale[layer]) +
                     p_sz * tbl.comp_sc_bytes;

  size_t off = 0;
  if constexpr (kPack) {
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

// Single-launch recurrent + conv + PLE + last_hc + ring tails + 1 boundary tail
// page pack/unpack! On restore (`kSave == false`), also zeroes unwritten
// trailing `k_comp_scale` sub-blocks in the COW tail page.
// Grid = num_gdn_layers + 2, Block = 256.
template <bool kSave>
__global__ void prefix_recurrent_pack_unpack_kernel(
    DeviceLayerTable tbl, uint8_t *__restrict__ rec_slot, int32_t seq_len,
    int32_t mtp_len, int32_t tail_logical_page, int32_t tail_phys_page,
    bool has_mtp) {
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
    return;
  }

  // Final block: copy the 1 boundary tail page across all attention layers.
  if (bid == tbl.num_gdn_layers + 1 && tail_phys_page >= 0) {
    const size_t tail_pages_off =
        meta_off + kPleConvBytes + kLastHcBytes +
        static_cast<size_t>(tbl.num_attn_layers) * kMaxRingRem * kRingRowStride;
    uint8_t *tbase = rec_slot + tail_pages_off;
    const size_t p_sz = static_cast<size_t>(tail_phys_page);
    for (int32_t layer = 0; layer < tbl.num_attn_layers; ++layer) {
      uint8_t *slot = tbase + static_cast<size_t>(layer) * tbl.layer_page_size;
      uint8_t *act_k = reinterpret_cast<uint8_t *>(tbl.k_cache[layer]) +
                       p_sz * tbl.kv_page_bytes;
      uint8_t *act_v = reinterpret_cast<uint8_t *>(tbl.v_cache[layer]) +
                       p_sz * tbl.kv_page_bytes;
      uint8_t *act_ks = reinterpret_cast<uint8_t *>(tbl.k_scales[layer]) +
                        p_sz * tbl.sc_page_bytes;
      uint8_t *act_vs = reinterpret_cast<uint8_t *>(tbl.v_scales[layer]) +
                        p_sz * tbl.sc_page_bytes;
      uint8_t *act_kc = reinterpret_cast<uint8_t *>(tbl.k_comp_i8[layer]) +
                        p_sz * tbl.comp_i8_bytes;
      uint8_t *act_kcs = reinterpret_cast<uint8_t *>(tbl.k_comp_scale[layer]) +
                         p_sz * tbl.comp_sc_bytes;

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

        __syncthreads();
        if (threadIdx.x == 0) {
          const bool is_mtp_layer =
              has_mtp && (layer == tbl.num_attn_layers - 1);
          const int32_t len = is_mtp_layer ? mtp_len : seq_len;
          const int32_t tail_toks =
              max(0, len - tail_logical_page * kPageTokens);
          const int32_t valid_sub = min(4, tail_toks / 4);
          float *kcs = tbl.k_comp_scale[layer] + p_sz * 4;
          for (int32_t sub = valid_sub; sub < 4; ++sub) {
            kcs[sub] = 0.0f;
          }
        }
        __syncthreads();
      }
    }
  }
}

struct GpuPhysPage {
  int32_t active_ref = 0;
  bool in_hash = false;
  uint64_t page_hash = 0;
  bool in_evict_lru = false;
  std::list<int32_t>::iterator evict_lru_it;
};

struct HostPhysPage {
  bool valid = false;
  uint64_t page_hash = 0;
  int32_t pin_count = 0;
  bool in_lru = false;
  std::list<int32_t>::iterator lru_it;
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
  std::vector<uint64_t> page_hashes; // Immutable full pages [0..full_pages-1]

  int32_t tail_phys_page_on_save = -1; // Used only during save_rank
  int32_t gpu_rec_slot = -1;
  int32_t host_rec_slot = -1;

  bool in_lru = false;
  std::list<int32_t>::iterator lru_it;
};

struct RankCacheStorage {
  int rank = 0;
  int device_id = 0;
  bool has_mtp = false;
  std::vector<DeviceLayerTable> slot_tbls;

  // Tier-1 GPU GDN recurrent snapshot pool (only when prefix caching enabled).
  StaticArena rec_pool_arena;
  uint8_t *rec_pool_base = nullptr;
  size_t rec_slot_bytes = 0;
  size_t full_kv_page_bytes = 0;

  // Staging slab for batched Tier-2 Host KV spill/promote (only if host KV >
  // 0).
  uint8_t *d_stage_buf = nullptr;
  int32_t *d_stage_phys = nullptr;
  int32_t *h_stage_phys_pin = nullptr;

  // Tier-2 Pinned Host RAM slabs (eagerly pre-allocated at init).
  uint8_t *host_rec_pool_base = nullptr;
  uint8_t *host_kv_pool_base = nullptr;

  size_t total_gpu_snapshot_bytes = 0;
  size_t total_host_bytes = 0;

  ~RankCacheStorage() {
    CudaDeviceGuard guard(device_id);
    if (d_stage_buf)
      cudaFree(d_stage_buf);
    if (d_stage_phys)
      cudaFree(d_stage_phys);
    if (h_stage_phys_pin)
      cudaFreeHost(h_stage_phys_pin);
    if (host_rec_pool_base)
      cudaFreeHost(host_rec_pool_base);
    if (host_kv_pool_base)
      cudaFreeHost(host_kv_pool_base);
  }
};

} // namespace

struct Qwen4PrefixCache::Impl {
  Qwen4PrefixCacheConfig cfg;
  int world_size = 0;
  std::vector<std::unique_ptr<RankCacheStorage>> ranks;

  // Unified physical GPU KV page manager.
  std::vector<GpuPhysPage> gpu_pages;
  std::vector<int32_t> free_gpu_pages;
  std::unordered_map<uint64_t, int32_t> gpu_hash_to_page;
  std::list<int32_t> gpu_evict_lru; // front = MRU, back = LRU (active_ref==0)
  int32_t active_gpu_pages_count = 0;

  // Tier-2 Pinned Host KV page pool.
  std::vector<HostPhysPage> host_pages;
  std::vector<int32_t> free_host_pages;
  std::unordered_map<uint64_t, int32_t> host_hash_to_page;
  std::list<int32_t> host_lru; // front = MRU, back = LRU

  // Prefix breakpoint snapshot entries (GDN + conv + PLE + 1 boundary tail).
  std::vector<std::unique_ptr<PrefixEntry>> entries;
  std::unordered_map<uint64_t, int32_t> key_to_entry;
  std::list<int32_t> entry_lru; // front = MRU, back = LRU
  std::set<int32_t, std::greater<int32_t>> active_lengths;
  std::vector<int32_t> free_gpu_rec_slots;
  std::vector<int32_t> free_host_rec_slots;

  Qwen4PrefixCacheStats stats;

  void touch_entry_lru(PrefixEntry &e) {
    if (e.in_lru)
      entry_lru.erase(e.lru_it);
    entry_lru.push_front(e.id);
    e.lru_it = entry_lru.begin();
    e.in_lru = true;
  }

  void touch_host_page_lru(int32_t hp) {
    auto &h = host_pages[static_cast<size_t>(hp)];
    if (h.in_lru)
      host_lru.erase(h.lru_it);
    host_lru.push_front(hp);
    h.lru_it = host_lru.begin();
    h.in_lru = true;
  }

  void rebuild_active_lengths() {
    active_lengths.clear();
    for (const auto &e : entries) {
      if (e && e->committed)
        active_lengths.insert(e->num_tokens);
    }
  }

  void destroy_entry(PrefixEntry &v) {
    if (v.in_lru) {
      entry_lru.erase(v.lru_it);
      v.in_lru = false;
    }
    key_to_entry.erase(v.key_hash);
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
    v.page_hashes.clear();
    stats.evictions += 1;
    rebuild_active_lengths();
  }

  bool evict_one_host_rec_entry(int32_t protected_a, int32_t protected_b = -1) {
    for (auto it = entry_lru.rbegin(); it != entry_lru.rend(); ++it) {
      if (*it == protected_a || *it == protected_b)
        continue;
      auto &v = *entries[static_cast<size_t>(*it)];
      if (v.host_rec_slot < 0)
        continue;
      destroy_entry(v);
      return true;
    }
    return false;
  }

  int32_t acquire_gpu_rec_slot(int32_t protected_id = -1) {
    if (!free_gpu_rec_slots.empty()) {
      int32_t s = free_gpu_rec_slots.back();
      free_gpu_rec_slots.pop_back();
      return s;
    }
    for (auto it = entry_lru.rbegin(); it != entry_lru.rend(); ++it) {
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
          bool ok = true;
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
              ok = false;
              break;
            }
          }
          if (ok) {
            victim.gpu_rec_slot = -1;
            victim.host_rec_slot = hslot;
            return gpu_slot;
          }
          free_host_rec_slots.push_back(hslot);
        }
      }
      // Fallback: evict victim snapshot if host demotion unavailable.
      destroy_entry(victim);
      if (!free_gpu_rec_slots.empty()) {
        int32_t s = free_gpu_rec_slots.back();
        free_gpu_rec_slots.pop_back();
        return s;
      }
      return -1;
    }
    return -1;
  }

  int32_t acquire_host_kv_slot() {
    if (!free_host_pages.empty()) {
      int32_t hp = free_host_pages.back();
      free_host_pages.pop_back();
      return hp;
    }
    for (auto it = host_lru.rbegin(); it != host_lru.rend(); ++it) {
      const int32_t hp = *it;
      auto &h = host_pages[static_cast<size_t>(hp)];
      if (h.pin_count > 0)
        continue;
      host_lru.erase(h.lru_it);
      h.in_lru = false;
      if (h.valid) {
        host_hash_to_page.erase(h.page_hash);
        h.valid = false;
      }
      return hp;
    }
    return -1;
  }

  // Spills a batch of <= kStageBatch evicted GPU physical pages D2H into Tier-2
  // Pinned Host KV Pool (skipping any page_hash already cached on Host).
  void spill_gpu_pages_to_host(const std::vector<int32_t> &evicted_phys,
                               const std::vector<uint64_t> &evicted_hashes) {
    if (cfg.max_host_kv_pages <= 0 || evicted_phys.empty())
      return;

    std::vector<int32_t> spill_phys;
    std::vector<uint64_t> spill_hashes;
    std::vector<int32_t> spill_hpids;
    spill_phys.reserve(evicted_phys.size());
    spill_hashes.reserve(evicted_phys.size());
    spill_hpids.reserve(evicted_phys.size());

    for (size_t i = 0; i < evicted_phys.size(); ++i) {
      const uint64_t ph = evicted_hashes[i];
      auto hit = host_hash_to_page.find(ph);
      if (hit != host_hash_to_page.end()) {
        touch_host_page_lru(hit->second);
        continue;
      }
      const int32_t hp = acquire_host_kv_slot();
      if (hp < 0)
        break;
      spill_phys.push_back(evicted_phys[i]);
      spill_hashes.push_back(ph);
      spill_hpids.push_back(hp);
    }
    if (spill_phys.empty())
      return;

    const int32_t n = static_cast<int32_t>(spill_phys.size());
    bool ok = true;
    for (int r = 0; r < world_size && ok; ++r) {
      auto &rs = *ranks[static_cast<size_t>(r)];
      CudaDeviceGuard guard(rs.device_id);
      std::memcpy(rs.h_stage_phys_pin, spill_phys.data(),
                  static_cast<size_t>(n) * sizeof(int32_t));
      if (cudaMemcpy(rs.d_stage_phys, rs.h_stage_phys_pin,
                     static_cast<size_t>(n) * sizeof(int32_t),
                     cudaMemcpyHostToDevice) != cudaSuccess) {
        ok = false;
        break;
      }
      const auto &tbl = rs.slot_tbls[0];
      dim3 grid(static_cast<unsigned int>(n),
                static_cast<unsigned int>(tbl.num_attn_layers));
      prefix_phys_pages_stage_kernel<true>
          <<<grid, 256>>>(tbl, rs.d_stage_buf, rs.d_stage_phys, n);
      if (cudaGetLastError() != cudaSuccess) {
        ok = false;
        break;
      }
      for (int32_t i = 0; i < n; ++i) {
        const uint8_t *src =
            rs.d_stage_buf + static_cast<size_t>(i) * rs.full_kv_page_bytes;
        uint8_t *dst =
            rs.host_kv_pool_base +
            static_cast<size_t>(spill_hpids[static_cast<size_t>(i)]) *
                rs.full_kv_page_bytes;
        if (cudaMemcpy(dst, src, rs.full_kv_page_bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
          ok = false;
          break;
        }
      }
    }

    if (ok) {
      for (int32_t i = 0; i < n; ++i) {
        const int32_t hp = spill_hpids[static_cast<size_t>(i)];
        auto &h = host_pages[static_cast<size_t>(hp)];
        h.valid = true;
        h.page_hash = spill_hashes[static_cast<size_t>(i)];
        host_hash_to_page[h.page_hash] = hp;
        touch_host_page_lru(hp);
      }
    } else {
      for (int32_t hp : spill_hpids) {
        free_host_pages.push_back(hp);
      }
    }
  }

  // Promotes a batch of <= kStageBatch Host KV pages H2D into pre-allocated
  // GPU physical pages `gpu_dest_ids`.
  bool promote_host_pages_to_gpu(const std::vector<int32_t> &host_src_ids,
                                 const std::vector<int32_t> &gpu_dest_ids) {
    const int32_t n = static_cast<int32_t>(host_src_ids.size());
    if (n <= 0)
      return true;
    for (int r = 0; r < world_size; ++r) {
      auto &rs = *ranks[static_cast<size_t>(r)];
      CudaDeviceGuard guard(rs.device_id);
      for (int32_t i = 0; i < n; ++i) {
        const uint8_t *src =
            rs.host_kv_pool_base +
            static_cast<size_t>(host_src_ids[static_cast<size_t>(i)]) *
                rs.full_kv_page_bytes;
        uint8_t *dst =
            rs.d_stage_buf + static_cast<size_t>(i) * rs.full_kv_page_bytes;
        if (cudaMemcpy(dst, src, rs.full_kv_page_bytes,
                       cudaMemcpyHostToDevice) != cudaSuccess) {
          return false;
        }
      }
      std::memcpy(rs.h_stage_phys_pin, gpu_dest_ids.data(),
                  static_cast<size_t>(n) * sizeof(int32_t));
      if (cudaMemcpy(rs.d_stage_phys, rs.h_stage_phys_pin,
                     static_cast<size_t>(n) * sizeof(int32_t),
                     cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
      }
      const auto &tbl = rs.slot_tbls[0];
      dim3 grid(static_cast<unsigned int>(n),
                static_cast<unsigned int>(tbl.num_attn_layers));
      prefix_phys_pages_stage_kernel<false>
          <<<grid, 256>>>(tbl, rs.d_stage_buf, rs.d_stage_phys, n);
      if (cudaGetLastError() != cudaSuccess ||
          cudaDeviceSynchronize() != cudaSuccess) {
        return false;
      }
    }
    return true;
  }

  Status allocate_pages_internal(int32_t count,
                                 std::vector<int32_t> &phys_out) {
    if (count <= 0)
      return Status::ok();
    const int32_t avail = static_cast<int32_t>(free_gpu_pages.size()) +
                          static_cast<int32_t>(gpu_evict_lru.size());
    if (avail < count) {
      return Status::error(-1, "Unified GPU KV page pool exhausted");
    }

    phys_out.reserve(phys_out.size() + static_cast<size_t>(count));
    int32_t remaining = count;

    // 1. Pop from completely free pages first.
    while (remaining > 0 && !free_gpu_pages.empty()) {
      const int32_t p = free_gpu_pages.back();
      free_gpu_pages.pop_back();
      auto &rec = gpu_pages[static_cast<size_t>(p)];
      rec.active_ref = 1;
      rec.in_hash = false;
      rec.in_evict_lru = false;
      ++active_gpu_pages_count;
      phys_out.push_back(p);
      --remaining;
    }

    // 2. Evict unreferenced cached GPU pages in batches of kStageBatch (with
    // batched D2H spill to Tier-2 Host RAM if configured).
    std::vector<int32_t> batch_phys;
    std::vector<uint64_t> batch_hashes;
    batch_phys.reserve(kStageBatch);
    batch_hashes.reserve(kStageBatch);

    while (remaining > 0 && !gpu_evict_lru.empty()) {
      batch_phys.clear();
      batch_hashes.clear();
      const int32_t take = std::min(
          remaining,
          std::min(kStageBatch, static_cast<int32_t>(gpu_evict_lru.size())));
      for (int32_t i = 0; i < take; ++i) {
        const int32_t p = gpu_evict_lru.back();
        gpu_evict_lru.pop_back();
        auto &rec = gpu_pages[static_cast<size_t>(p)];
        rec.in_evict_lru = false;
        batch_phys.push_back(p);
        batch_hashes.push_back(rec.page_hash);
      }

      spill_gpu_pages_to_host(batch_phys, batch_hashes);

      for (size_t i = 0; i < batch_phys.size(); ++i) {
        const int32_t p = batch_phys[i];
        auto &rec = gpu_pages[static_cast<size_t>(p)];
        if (rec.in_hash) {
          gpu_hash_to_page.erase(rec.page_hash);
          rec.in_hash = false;
        }
        rec.page_hash = 0;
        rec.active_ref = 1;
        ++active_gpu_pages_count;
        phys_out.push_back(p);
        --remaining;
      }
    }
    return Status::ok();
  }

  void release_pages_internal(const std::vector<int32_t> &phys_pages) {
    for (int32_t p : phys_pages) {
      if (p < 0 || p >= static_cast<int32_t>(gpu_pages.size()))
        continue;
      auto &rec = gpu_pages[static_cast<size_t>(p)];
      if (rec.active_ref <= 0)
        continue;
      --rec.active_ref;
      if (rec.active_ref == 0) {
        --active_gpu_pages_count;
        if (rec.in_hash) {
          gpu_evict_lru.push_front(p);
          rec.evict_lru_it = gpu_evict_lru.begin();
          rec.in_evict_lru = true;
        } else {
          free_gpu_pages.push_back(p);
        }
      }
    }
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
  if (rank_slot_ptrs.empty() || rank_slot_ptrs[0].empty() ||
      cfg_.total_gpu_kv_pages <= 0) {
    return Status::error(-1, "Unified KV pool requires total_gpu_kv_pages > 0");
  }
  if (!cfg_.prefix_caching_enabled) {
    cfg_.max_gpu_entries = 0;
    cfg_.max_host_entries = 0;
    cfg_.max_host_kv_pages = 0;
  }

  impl_ = std::make_unique<Impl>();
  impl_->cfg = cfg_;
  impl_->world_size = static_cast<int>(rank_slot_ptrs.size());
  impl_->ranks.resize(rank_slot_ptrs.size());

  auto build_table = [](const RankStatePointers &rp,
                        DeviceLayerTable &tbl) -> Status {
    if (rp.num_attn_layers > kMaxLayers || rp.num_gdn_layers > kMaxGdnLayers) {
      return Status::error(-1, "PrefixCache layer count exceeds limit");
    }
    std::memset(&tbl, 0, sizeof(tbl));
    tbl.num_attn_layers = rp.num_attn_layers;
    tbl.num_gdn_layers = rp.num_gdn_layers;
    tbl.kv_page_bytes = static_cast<size_t>(rp.attn_hkv_local) * kPageTokens *
                        static_cast<size_t>(rp.attn_head_dim);
    tbl.sc_page_bytes =
        static_cast<size_t>(rp.attn_hkv_local) * kPageTokens * sizeof(float);
    tbl.comp_i8_bytes = 4ULL * 128ULL;
    tbl.comp_sc_bytes = 4ULL * sizeof(float);
    const size_t raw_lp = 2ULL * tbl.kv_page_bytes + 2ULL * tbl.sc_page_bytes +
                          tbl.comp_i8_bytes + tbl.comp_sc_bytes;
    tbl.layer_page_size = (raw_lp + 63ULL) & ~63ULL;
    tbl.gdn_state_bytes =
        static_cast<size_t>(rp.gdn_hv_local) * 128ULL * 128ULL * sizeof(float);
    tbl.gdn_conv_bytes =
        static_cast<size_t>(rp.gdn_dqkv_local) * 3ULL * sizeof(__nv_bfloat16);

    for (int i = 0; i < rp.num_attn_layers; ++i) {
      tbl.k_cache[i] = rp.k_cache[static_cast<size_t>(i)];
      tbl.v_cache[i] = rp.v_cache[static_cast<size_t>(i)];
      tbl.k_scales[i] = rp.k_scales[static_cast<size_t>(i)];
      tbl.v_scales[i] = rp.v_scales[static_cast<size_t>(i)];
      tbl.k_comp_i8[i] = rp.k_comp_i8[static_cast<size_t>(i)];
      tbl.k_comp_scale[i] = rp.k_comp_scale[static_cast<size_t>(i)];
      tbl.k_raw_ring[i] = rp.k_raw_ring[static_cast<size_t>(i)];
      tbl.k_pos_ring[i] = rp.k_pos_ring[static_cast<size_t>(i)];
    }
    for (int i = 0; i < rp.num_gdn_layers; ++i) {
      tbl.gdn_states[i] = rp.gdn_states[static_cast<size_t>(i)];
      tbl.gdn_convs[i] = rp.gdn_convs[static_cast<size_t>(i)];
    }
    tbl.ple_conv = rp.ple_conv_state;
    tbl.last_hc = rp.last_hc;
    return Status::ok();
  };

  for (size_t r = 0; r < rank_slot_ptrs.size(); ++r) {
    const auto &slots = rank_slot_ptrs[r];
    if (slots.empty())
      return Status::error(-1, "Empty slot list in PrefixCache init");
    const auto &rp = slots[0];
    CudaDeviceGuard guard(rp.device_id);
    auto stg = std::make_unique<RankCacheStorage>();
    stg->rank = rp.rank;
    stg->device_id = rp.device_id;
    stg->has_mtp = rp.has_mtp;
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

    // Recurrent snapshot size: 30L GDN + 30L conv + PLE conv + last_hc +
    // indexer ring tails + 1 boundary tail page across all attention layers.
    const size_t raw_rec_slot = static_cast<size_t>(tbl.num_gdn_layers) *
                                    (tbl.gdn_state_bytes + tbl.gdn_conv_bytes) +
                                kPleConvBytes + kLastHcBytes +
                                static_cast<size_t>(tbl.num_attn_layers) *
                                    kMaxRingRem * kRingRowStride +
                                full_kv_page_bytes;
    stg->rec_slot_bytes = (raw_rec_slot + 255ULL) & ~255ULL;

    size_t gpu_snap_bytes = 0;
    if (cfg_.max_gpu_entries > 0) {
      const size_t rec_pool_bytes =
          static_cast<size_t>(cfg_.max_gpu_entries) * stg->rec_slot_bytes;
      auto st =
          stg->rec_pool_arena.init(rp.device_id, rec_pool_bytes + 1024 * 1024);
      if (!st.is_ok())
        return st;
      stg->rec_pool_base =
          static_cast<uint8_t *>(stg->rec_pool_arena.allocate(rec_pool_bytes));
      if (!stg->rec_pool_base)
        return Status::error(-1, "PrefixCache GPU recurrent pool OOM");
      gpu_snap_bytes += rec_pool_bytes;
    }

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

      const size_t stage_bytes =
          static_cast<size_t>(kStageBatch) * full_kv_page_bytes;
      EDGENG_CUDA_CHECK(cudaMalloc(&stg->d_stage_buf, stage_bytes));
      EDGENG_CUDA_CHECK(
          cudaMalloc(&stg->d_stage_phys,
                     static_cast<size_t>(kStageBatch) * sizeof(int32_t)));
      EDGENG_CUDA_CHECK(
          cudaHostAlloc(&stg->h_stage_phys_pin,
                        static_cast<size_t>(kStageBatch) * sizeof(int32_t),
                        cudaHostAllocDefault));
      gpu_snap_bytes += stage_bytes;
    }

    stg->total_gpu_snapshot_bytes = gpu_snap_bytes;
    stg->total_host_bytes = host_bytes;
    impl_->ranks[r] = std::move(stg);
  }

  // Initialize unified GPU physical page free stack.
  impl_->gpu_pages.resize(static_cast<size_t>(cfg_.total_gpu_kv_pages));
  impl_->free_gpu_pages.reserve(static_cast<size_t>(cfg_.total_gpu_kv_pages));
  for (int32_t p = cfg_.total_gpu_kv_pages - 1; p >= 0; --p) {
    impl_->free_gpu_pages.push_back(p);
  }

  // Initialize Tier-2 Host KV page free stack.
  impl_->host_pages.resize(
      static_cast<size_t>(std::max(0, cfg_.max_host_kv_pages)));
  impl_->free_host_pages.reserve(
      static_cast<size_t>(std::max(0, cfg_.max_host_kv_pages)));
  for (int32_t p = cfg_.max_host_kv_pages - 1; p >= 0; --p) {
    impl_->free_host_pages.push_back(p);
  }

  for (int32_t s = cfg_.max_gpu_entries - 1; s >= 0; --s) {
    impl_->free_gpu_rec_slots.push_back(s);
  }
  for (int32_t s = cfg_.max_host_entries - 1; s >= 0; --s) {
    impl_->free_host_rec_slots.push_back(s);
  }

  impl_->stats.total_gpu_kv_pages = cfg_.total_gpu_kv_pages;
  impl_->stats.max_host_kv_pages = cfg_.max_host_kv_pages;
  impl_->stats.max_host_entries = cfg_.max_host_entries;
  impl_->stats.gpu_snapshot_bytes_per_rank =
      impl_->ranks[0]->total_gpu_snapshot_bytes;
  size_t sum_host = 0;
  for (const auto &rs : impl_->ranks)
    sum_host += rs->total_host_bytes;
  impl_->stats.host_bytes_total = sum_host;
  initialized_ = true;
  return Status::ok();
}

int32_t Qwen4PrefixCache::available_gpu_pages() const {
  if (!initialized_)
    return 0;
  return static_cast<int32_t>(impl_->free_gpu_pages.size()) +
         static_cast<int32_t>(impl_->gpu_evict_lru.size());
}

Status Qwen4PrefixCache::allocate_pages(int32_t count,
                                        std::vector<int32_t> &phys_out) {
  if (!initialized_)
    return Status::error(-1, "Unified KV pool not initialized");
  return impl_->allocate_pages_internal(count, phys_out);
}

void Qwen4PrefixCache::release_pages(const std::vector<int32_t> &phys_pages) {
  if (!initialized_)
    return;
  impl_->release_pages_internal(phys_pages);
}

PrefixMatchResult
Qwen4PrefixCache::lookup_and_pin(const int32_t *tokens, int32_t num_tokens,
                                 const std::vector<PrefixImageSig> &img_sigs,
                                 std::vector<int32_t> &pinned_full_pages_out,
                                 int32_t &tail_phys_page_out) {
  PrefixMatchResult res;
  pinned_full_pages_out.clear();
  tail_phys_page_out = -1;
  if (!prefix_caching_enabled() || num_tokens <= cfg_.min_prefix_tokens ||
      impl_->active_lengths.empty()) {
    return res;
  }
  impl_->stats.lookups += 1;

  std::vector<uint64_t> hashes;
  compute_prefix_hashes(tokens, num_tokens, img_sigs, hashes);

  // Snapshot lengths since dead entries may be pruned during scan.
  std::vector<int32_t> cand_lens(impl_->active_lengths.begin(),
                                 impl_->active_lengths.end());
  for (int32_t len : cand_lens) {
    if (len >= num_tokens || len < cfg_.min_prefix_tokens)
      continue;
    const uint64_t key_h = hashes[static_cast<size_t>(len - 1)];
    auto it = impl_->key_to_entry.find(key_h);
    if (it == impl_->key_to_entry.end())
      continue;

    auto &entry = *impl_->entries[static_cast<size_t>(it->second)];
    if (!entry.committed || entry.num_tokens != len)
      continue;
    if (std::memcmp(entry.tokens.data(), tokens,
                    static_cast<size_t>(len) * sizeof(int32_t)) != 0) {
      continue;
    }
    std::vector<PrefixImageSig> prefix_imgs;
    for (const auto &isig : img_sigs) {
      if (isig.token_offset < len)
        prefix_imgs.push_back(isig);
    }
    if (prefix_imgs != entry.img_sigs)
      continue;

    // Verify snapshot + EVERY full page exists in GPU or Tier-2 Host RAM.
    if (entry.gpu_rec_slot < 0 && entry.host_rec_slot < 0) {
      impl_->destroy_entry(entry);
      continue;
    }
    bool all_present = true;
    int32_t host_only_count = 0;
    int32_t gpu_evict_overlap = 0;
    for (uint64_t ph : entry.page_hashes) {
      auto git = impl_->gpu_hash_to_page.find(ph);
      if (git != impl_->gpu_hash_to_page.end()) {
        if (impl_->gpu_pages[static_cast<size_t>(git->second)].in_evict_lru) {
          ++gpu_evict_overlap;
        }
      } else if (impl_->host_hash_to_page.find(ph) !=
                 impl_->host_hash_to_page.end()) {
        ++host_only_count;
      } else {
        all_present = false;
        break;
      }
    }
    if (!all_present) {
      impl_->destroy_entry(entry);
      continue;
    }

    // Check GPU physical page capacity for Host promotions + 1 COW tail page.
    const int32_t non_overlap_avail = available_gpu_pages() - gpu_evict_overlap;
    if (non_overlap_avail < host_only_count + 1) {
      continue;
    }

    // Phase A: Pin all GPU-resident pages & Host-resident pages FIRST so
    // promoting Host pages cannot evict anything belonging to this hit!
    const size_t n_full = entry.page_hashes.size();
    std::vector<int32_t> resolved_phys(n_full, -1);
    std::vector<size_t> missing_indices;
    std::vector<int32_t> pinned_host_ids;
    std::vector<int32_t> pinned_gpu_so_far;
    missing_indices.reserve(static_cast<size_t>(host_only_count));
    pinned_host_ids.reserve(static_cast<size_t>(host_only_count));
    pinned_gpu_so_far.reserve(n_full + 1);

    for (size_t i = 0; i < n_full; ++i) {
      const uint64_t ph = entry.page_hashes[i];
      auto git = impl_->gpu_hash_to_page.find(ph);
      if (git != impl_->gpu_hash_to_page.end()) {
        const int32_t p = git->second;
        auto &rec = impl_->gpu_pages[static_cast<size_t>(p)];
        if (rec.in_evict_lru) {
          impl_->gpu_evict_lru.erase(rec.evict_lru_it);
          rec.in_evict_lru = false;
        }
        if (rec.active_ref == 0)
          ++impl_->active_gpu_pages_count;
        ++rec.active_ref;
        resolved_phys[i] = p;
        pinned_gpu_so_far.push_back(p);
      } else {
        const int32_t hp = impl_->host_hash_to_page[ph];
        impl_->host_pages[static_cast<size_t>(hp)].pin_count += 1;
        impl_->touch_host_page_lru(hp);
        missing_indices.push_back(i);
        pinned_host_ids.push_back(hp);
      }
    }

    auto rollback_pins = [&]() {
      for (int32_t hp : pinned_host_ids) {
        impl_->host_pages[static_cast<size_t>(hp)].pin_count -= 1;
      }
      impl_->release_pages_internal(pinned_gpu_so_far);
    };

    // Phase B: Promote GDN recurrent snapshot from Host -> GPU if needed.
    const bool rec_on_host =
        (entry.gpu_rec_slot < 0 && entry.host_rec_slot >= 0);
    if (rec_on_host) {
      const int32_t gpu_slot = impl_->acquire_gpu_rec_slot(entry.id);
      if (gpu_slot < 0) {
        rollback_pins();
        return PrefixMatchResult{};
      }
      const int32_t hslot = entry.host_rec_slot;
      bool prom_ok = true;
      for (int r = 0; r < impl_->world_size; ++r) {
        auto &rs = *impl_->ranks[static_cast<size_t>(r)];
        CudaDeviceGuard guard(rs.device_id);
        uint8_t *dst = rs.rec_pool_base +
                       static_cast<size_t>(gpu_slot) * rs.rec_slot_bytes;
        const uint8_t *src = rs.host_rec_pool_base +
                             static_cast<size_t>(hslot) * rs.rec_slot_bytes;
        if (cudaMemcpy(dst, src, rs.rec_slot_bytes, cudaMemcpyHostToDevice) !=
            cudaSuccess) {
          prom_ok = false;
          break;
        }
      }
      if (!prom_ok) {
        impl_->free_gpu_rec_slots.push_back(gpu_slot);
        rollback_pins();
        return PrefixMatchResult{};
      }
      entry.gpu_rec_slot = gpu_slot;
      entry.host_rec_slot = -1;
      impl_->free_host_rec_slots.push_back(hslot);
    }

    // Phase C: Allocate GPU pages & batched H2D promote Host-only pages.
    if (!missing_indices.empty()) {
      std::vector<int32_t> alloc_phys;
      auto ast = impl_->allocate_pages_internal(
          static_cast<int32_t>(missing_indices.size()), alloc_phys);
      if (!ast.is_ok()) {
        rollback_pins();
        return PrefixMatchResult{};
      }
      pinned_gpu_so_far.insert(pinned_gpu_so_far.end(), alloc_phys.begin(),
                               alloc_phys.end());

      for (size_t off = 0; off < missing_indices.size(); off += kStageBatch) {
        const size_t chunk =
            std::min<size_t>(kStageBatch, missing_indices.size() - off);
        std::vector<int32_t> h_sub(pinned_host_ids.begin() + off,
                                   pinned_host_ids.begin() + off + chunk);
        std::vector<int32_t> g_sub(alloc_phys.begin() + off,
                                   alloc_phys.begin() + off + chunk);
        if (!impl_->promote_host_pages_to_gpu(h_sub, g_sub)) {
          rollback_pins();
          return PrefixMatchResult{};
        }
      }

      for (size_t k = 0; k < missing_indices.size(); ++k) {
        const size_t idx = missing_indices[k];
        const int32_t p = alloc_phys[k];
        const uint64_t ph = entry.page_hashes[idx];
        auto &rec = impl_->gpu_pages[static_cast<size_t>(p)];
        rec.in_hash = true;
        rec.page_hash = ph;
        impl_->gpu_hash_to_page[ph] = p;
        resolved_phys[idx] = p;
      }
    }

    // Release temporary Host page pins.
    for (int32_t hp : pinned_host_ids) {
      impl_->host_pages[static_cast<size_t>(hp)].pin_count -= 1;
    }

    // Phase D: Allocate 1 fresh private COW page for the boundary tail.
    std::vector<int32_t> tail_vec;
    if (!impl_->allocate_pages_internal(1, tail_vec).is_ok()) {
      impl_->release_pages_internal(pinned_gpu_so_far);
      return PrefixMatchResult{};
    }

    impl_->touch_entry_lru(entry);
    pinned_full_pages_out = std::move(resolved_phys);
    tail_phys_page_out = tail_vec[0];

    res.hit = true;
    res.from_host_tier = rec_on_host || (host_only_count > 0);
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
                                      int32_t tail_phys_page,
                                      cudaStream_t stream, int32_t slot_id) {
  if (!prefix_caching_enabled() || entry_id < 0 ||
      entry_id >= static_cast<int32_t>(impl_->entries.size())) {
    return Status::error(-1, "Invalid entry_id in restore_rank");
  }
  const auto &e = *impl_->entries[static_cast<size_t>(entry_id)];
  if (e.gpu_rec_slot < 0)
    return Status::error(-1, "Entry not resident on GPU in restore_rank");

  auto &rs = *impl_->ranks[static_cast<size_t>(rank)];
  const auto &tbl = rs.slot_tbls[static_cast<size_t>(slot_id)];
  const int32_t tail_logical_page =
      static_cast<int32_t>(e.page_hashes.size()); // == (num_tokens - 1) / 16
  uint8_t *rec_slot = rs.rec_pool_base +
                      static_cast<size_t>(e.gpu_rec_slot) * rs.rec_slot_bytes;

  prefix_recurrent_pack_unpack_kernel<false>
      <<<tbl.num_gdn_layers + 2, 256, 0, stream>>>(tbl, rec_slot, e.num_tokens,
                                                   e.mtp_len, tail_logical_page,
                                                   tail_phys_page, rs.has_mtp);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

int32_t Qwen4PrefixCache::begin_save_paged(
    const int32_t *tokens, int32_t num_tokens,
    const std::vector<PrefixImageSig> &img_sigs,
    const std::vector<int32_t> &slot_page_table, int32_t next_text_pos,
    int32_t mrope_pos_delta, const std::array<int32_t, 2> &ple_ctx) {
  if (!prefix_caching_enabled() || num_tokens < cfg_.min_prefix_tokens) {
    return -1;
  }
  const int32_t full_pages = (num_tokens - 1) / kPageTokens;
  if (static_cast<int32_t>(slot_page_table.size()) <= full_pages) {
    return -1;
  }

  std::vector<uint64_t> hashes;
  compute_prefix_hashes(tokens, num_tokens, img_sigs, hashes);
  const uint64_t key_h = hashes[static_cast<size_t>(num_tokens - 1)];

  // Skip if an identical committed entry already exists with all pages live.
  auto existing = impl_->key_to_entry.find(key_h);
  if (existing != impl_->key_to_entry.end()) {
    auto &e = *impl_->entries[static_cast<size_t>(existing->second)];
    if (e.committed && e.num_tokens == num_tokens &&
        std::memcmp(e.tokens.data(), tokens,
                    static_cast<size_t>(num_tokens) * sizeof(int32_t)) == 0 &&
        e.img_sigs == img_sigs) {
      bool still_live = (e.gpu_rec_slot >= 0 || e.host_rec_slot >= 0);
      for (uint64_t ph : e.page_hashes) {
        if (impl_->gpu_hash_to_page.find(ph) == impl_->gpu_hash_to_page.end() &&
            impl_->host_hash_to_page.find(ph) ==
                impl_->host_hash_to_page.end()) {
          still_live = false;
          break;
        }
      }
      if (still_live) {
        impl_->touch_entry_lru(e);
        return -1;
      }
      impl_->destroy_entry(e);
    }
  }

  const int32_t gpu_rec_slot = impl_->acquire_gpu_rec_slot();
  if (gpu_rec_slot < 0)
    return -1;

  // Register full immutable physical pages [0..full_pages-1] IN-PLACE!
  // Zero D2D KV copy: pages already live in the unified physical GPU pool.
  std::vector<uint64_t> page_hashes(static_cast<size_t>(full_pages));
  for (int32_t lp = 0; lp < full_pages; ++lp) {
    const uint64_t ph = hashes[static_cast<size_t>((lp + 1) * kPageTokens - 1)];
    page_hashes[static_cast<size_t>(lp)] = ph;
    const int32_t phys = slot_page_table[static_cast<size_t>(lp)];
    if (phys >= 0 && phys < static_cast<int32_t>(impl_->gpu_pages.size())) {
      auto git = impl_->gpu_hash_to_page.find(ph);
      if (git == impl_->gpu_hash_to_page.end()) {
        auto &rec = impl_->gpu_pages[static_cast<size_t>(phys)];
        rec.in_hash = true;
        rec.page_hash = ph;
        impl_->gpu_hash_to_page[ph] = phys;
      }
    }
  }

  // Allocate or reuse an uncommitted entry record.
  int32_t eid = -1;
  for (size_t i = 0; i < impl_->entries.size(); ++i) {
    if (!impl_->entries[i]->committed) {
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
  e.key_hash = key_h;
  e.num_tokens = num_tokens;
  e.mtp_len = impl_->ranks[0]->has_mtp ? (num_tokens - 1) : 0;
  e.next_text_pos = next_text_pos;
  e.mrope_pos_delta = mrope_pos_delta;
  e.ple_ctx = ple_ctx;
  e.tokens.assign(tokens, tokens + num_tokens);
  e.img_sigs = img_sigs;
  e.page_hashes = std::move(page_hashes);
  e.tail_phys_page_on_save = slot_page_table[static_cast<size_t>(full_pages)];
  e.gpu_rec_slot = gpu_rec_slot;
  e.host_rec_slot = -1;
  e.in_lru = false;
  return eid;
}

Status Qwen4PrefixCache::save_rank(int rank, int32_t entry_id,
                                   cudaStream_t stream, int32_t slot_id) {
  if (!prefix_caching_enabled() || entry_id < 0 ||
      entry_id >= static_cast<int32_t>(impl_->entries.size())) {
    return Status::error(-1, "Invalid entry_id in save_rank");
  }
  const auto &e = *impl_->entries[static_cast<size_t>(entry_id)];
  auto &rs = *impl_->ranks[static_cast<size_t>(rank)];
  const auto &tbl = rs.slot_tbls[static_cast<size_t>(slot_id)];
  const int32_t tail_logical_page = static_cast<int32_t>(e.page_hashes.size());
  uint8_t *rec_slot = rs.rec_pool_base +
                      static_cast<size_t>(e.gpu_rec_slot) * rs.rec_slot_bytes;

  prefix_recurrent_pack_unpack_kernel<true>
      <<<tbl.num_gdn_layers + 2, 256, 0, stream>>>(
          tbl, rec_slot, e.num_tokens, e.mtp_len, tail_logical_page,
          e.tail_phys_page_on_save, rs.has_mtp);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

void Qwen4PrefixCache::commit_save(int32_t entry_id) {
  if (!prefix_caching_enabled() || entry_id < 0 ||
      entry_id >= static_cast<int32_t>(impl_->entries.size())) {
    return;
  }
  auto &e = *impl_->entries[static_cast<size_t>(entry_id)];
  e.committed = true;
  e.tail_phys_page_on_save = -1;
  impl_->key_to_entry[e.key_hash] = entry_id;
  impl_->touch_entry_lru(e);
  impl_->active_lengths.insert(e.num_tokens);
  impl_->stats.saves += 1;
}

void Qwen4PrefixCache::clear() {
  if (!initialized_)
    return;
  impl_->key_to_entry.clear();
  impl_->entry_lru.clear();
  impl_->active_lengths.clear();
  impl_->entries.clear();
  impl_->gpu_hash_to_page.clear();

  // Un-index all GPU pages; return unreferenced cached pages to free list.
  for (int32_t p : impl_->gpu_evict_lru) {
    auto &rec = impl_->gpu_pages[static_cast<size_t>(p)];
    rec.in_evict_lru = false;
    rec.in_hash = false;
    rec.page_hash = 0;
    impl_->free_gpu_pages.push_back(p);
  }
  impl_->gpu_evict_lru.clear();
  for (auto &rec : impl_->gpu_pages) {
    rec.in_hash = false;
    rec.page_hash = 0;
  }

  // Clear Tier-2 Host KV & snapshot pools.
  impl_->host_hash_to_page.clear();
  impl_->host_lru.clear();
  impl_->free_host_pages.clear();
  for (int32_t p = cfg_.max_host_kv_pages - 1; p >= 0; --p) {
    impl_->host_pages[static_cast<size_t>(p)] = HostPhysPage{};
    impl_->free_host_pages.push_back(p);
  }
  impl_->free_gpu_rec_slots.clear();
  for (int32_t s = cfg_.max_gpu_entries - 1; s >= 0; --s) {
    impl_->free_gpu_rec_slots.push_back(s);
  }
  impl_->free_host_rec_slots.clear();
  for (int32_t s = cfg_.max_host_entries - 1; s >= 0; --s) {
    impl_->free_host_rec_slots.push_back(s);
  }
}

Qwen4PrefixCacheStats Qwen4PrefixCache::stats() const {
  if (!initialized_)
    return Qwen4PrefixCacheStats{};
  Qwen4PrefixCacheStats s = impl_->stats;
  s.active_entries = static_cast<int32_t>(impl_->key_to_entry.size());
  s.total_gpu_kv_pages = cfg_.total_gpu_kv_pages;
  s.active_gpu_kv_pages = impl_->active_gpu_pages_count;
  s.cached_gpu_kv_pages = static_cast<int32_t>(impl_->gpu_evict_lru.size());
  s.free_gpu_kv_pages = static_cast<int32_t>(impl_->free_gpu_pages.size());
  s.used_host_kv_pages = static_cast<int32_t>(impl_->host_hash_to_page.size());
  s.max_host_kv_pages = cfg_.max_host_kv_pages;
  s.max_host_entries = cfg_.max_host_entries;
  return s;
}

} // namespace edgeng::models::qwen4_moe
