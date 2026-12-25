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
#include "edgeng/common/host_utils.h"
#include "edgeng/memory/arena.h"

namespace edgeng::models::qwen4_moe {

namespace {

constexpr int32_t kPageTokens = kKvPageSize; // 16
constexpr int32_t kMaxLayers = 12;           // 10 main + 1 MTP <= 12
constexpr int32_t kMaxGdnLayers = 32;        // 30 GDN <= 32
constexpr int32_t kMaxGdnGroups = 12;        // ceil(30 / 3) = 10 <= 12
constexpr int32_t kMaxRingRem = 3;
constexpr int32_t kRingMask = 1023;

// Per-layer Hardware Copy Engine staging chunk: 256 pages * ~9 KiB = ~2.22 MiB.
// Contiguous Host runs >= kMinDmaRunPages use Copy Engine `cudaMemcpyAsync`
// (0% SM contention even during 93 KB SMEM prefill); scattered runs < 16 pages
// use the 8-CTA persistent SM-UVA direct scatter/gather kernel (0 staging!).
constexpr int32_t kLayerStagePages = 256;
constexpr int32_t kMinDmaRunPages = 16;
constexpr int32_t kUvaXferCtas = 8;
constexpr int32_t kD2hEvtRing = 16;
constexpr int32_t kMaxD2hDescPages = 2048;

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
  uint8_t *k_cache[kMaxLayers];
  uint8_t *v_cache[kMaxLayers];
  uint8_t *k_scales[kMaxLayers];
  uint8_t *v_scales[kMaxLayers];
  uint8_t *k_comp[kMaxLayers];
  uint8_t *k_comp_scale[kMaxLayers];
  float *k_raw_ring[kMaxLayers];
  int32_t *k_pos_ring[kMaxLayers];

  float *gdn_states[kMaxGdnLayers];
  __nv_bfloat16 *gdn_convs[kMaxGdnLayers];
  __nv_bfloat16 *ple_conv;
  __nv_bfloat16 *last_hc;

  int32_t num_attn_layers;
  int32_t num_gdn_layers;
  int32_t gpu_num_pages;   // Base GPU KV page count
  int32_t host_comp_pages; // Mirrored GPU k_comp slots for Host UVA pages
  size_t kv_page_bytes;    // h_kv_l * 16 * head_dim * kv_elem_bytes
  size_t sc_page_bytes;    // h_kv_l * 16 * kv_scale_bytes
  size_t comp_bytes;       // 4 * 128 * idx_elem_bytes
  size_t comp_sc_bytes;    // 4 * idx_scale_bytes
  size_t layer_page_size;  // aligned to 64B
  size_t gdn_state_bytes;  // H_v_l * 128 * 128 * 4
  size_t gdn_conv_bytes;   // D_qkv_l * 3 * 2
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

__device__ __forceinline__ void
copy_16b_cs_src(uint8_t *dst, const uint8_t *src, size_t nbytes) {
  const size_t nvec = nbytes >> 4;
  auto *d16 = reinterpret_cast<uint4 *>(dst);
  const auto *s16 = reinterpret_cast<const uint4 *>(src);
  for (size_t i = static_cast<size_t>(threadIdx.x); i < nvec;
       i += static_cast<size_t>(blockDim.x)) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(s16 + i));
    d16[i] = v;
  }
}

// Single-layer VRAM pack/unpack between unified GPU physical KV pages and a
// contiguous staging buffer (used with Hardware Copy Engine DMA on contiguous
// Host runs). Grid = num_pages, Block = 256.
template <bool kPack>
__global__ void
prefix_layer_stage_kernel(DeviceLayerTable tbl, int32_t layer,
                          uint8_t *__restrict__ stage_base,
                          const int32_t *__restrict__ gpu_phys_ids,
                          int32_t num_pages, int32_t host_start = -1) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x);
  if (idx >= num_pages)
    return;
  const int32_t phys = gpu_phys_ids[idx];
  if (phys < 0)
    return;

  const size_t p_sz = static_cast<size_t>(phys);
  uint8_t *slot = stage_base + static_cast<size_t>(idx) * tbl.layer_page_size;

  uint8_t *act_k = reinterpret_cast<uint8_t *>(tbl.k_cache[layer]) +
                   p_sz * tbl.kv_page_bytes;
  uint8_t *act_v = reinterpret_cast<uint8_t *>(tbl.v_cache[layer]) +
                   p_sz * tbl.kv_page_bytes;
  uint8_t *act_ks = reinterpret_cast<uint8_t *>(tbl.k_scales[layer]) +
                    p_sz * tbl.sc_page_bytes;
  uint8_t *act_vs = reinterpret_cast<uint8_t *>(tbl.v_scales[layer]) +
                    p_sz * tbl.sc_page_bytes;
  uint8_t *act_kc =
      reinterpret_cast<uint8_t *>(tbl.k_comp[layer]) + p_sz * tbl.comp_bytes;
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
    copy_16b(slot + off, act_kc, tbl.comp_bytes);
    off += tbl.comp_bytes;
    copy_16b(slot + off, act_kcs, tbl.comp_sc_bytes);
    // Mirror compressed indexer keys into GPU HBM slot `gpu_num_pages + hp`
    // so Indexer Top-K never crosses PCIe.
    const int32_t hp = host_start + idx;
    if (host_start >= 0 && hp < tbl.host_comp_pages) {
      const size_t dst_p = static_cast<size_t>(tbl.gpu_num_pages + hp);
      uint8_t *dst_kc = reinterpret_cast<uint8_t *>(tbl.k_comp[layer]) +
                        dst_p * tbl.comp_bytes;
      uint8_t *dst_kcs = reinterpret_cast<uint8_t *>(tbl.k_comp_scale[layer]) +
                         dst_p * tbl.comp_sc_bytes;
      copy_16b(dst_kc, act_kc, tbl.comp_bytes);
      copy_16b(dst_kcs, act_kcs, tbl.comp_sc_bytes);
    }
  } else {
    copy_16b(act_k, slot + off, tbl.kv_page_bytes);
    off += tbl.kv_page_bytes;
    copy_16b(act_v, slot + off, tbl.kv_page_bytes);
    off += tbl.kv_page_bytes;
    copy_16b(act_ks, slot + off, tbl.sc_page_bytes);
    off += tbl.sc_page_bytes;
    copy_16b(act_vs, slot + off, tbl.sc_page_bytes);
    off += tbl.sc_page_bytes;
    copy_16b(act_kc, slot + off, tbl.comp_bytes);
    off += tbl.comp_bytes;
    copy_16b(act_kcs, slot + off, tbl.comp_sc_bytes);
  }
}

// Persistent low-CTA zero-staging UVA direct scatter/gather kernel for
// scattered Host KV pages (0 bytes SMEM, <= 8 CTAs, hits ~12-13 GB/s PCIe 4.0
// x8 with ~99% compute overlap!).
template <bool kD2H>
__global__ void prefix_layer_uva_xfer_kernel(
    DeviceLayerTable tbl, int32_t layer, uint8_t *__restrict__ host_layer_uva,
    const int32_t *__restrict__ host_ids, const int32_t *__restrict__ gpu_ids,
    int32_t num_pages) {
  for (int32_t idx = static_cast<int32_t>(blockIdx.x); idx < num_pages;
       idx += static_cast<int32_t>(gridDim.x)) {
    const int32_t hp = host_ids[idx];
    const int32_t gp = gpu_ids[idx];
    if (hp < 0 || gp < 0)
      continue;

    const size_t p_sz = static_cast<size_t>(gp);
    uint8_t *hslot =
        host_layer_uva + static_cast<size_t>(hp) * tbl.layer_page_size;

    uint8_t *act_k = reinterpret_cast<uint8_t *>(tbl.k_cache[layer]) +
                     p_sz * tbl.kv_page_bytes;
    uint8_t *act_v = reinterpret_cast<uint8_t *>(tbl.v_cache[layer]) +
                     p_sz * tbl.kv_page_bytes;
    uint8_t *act_ks = reinterpret_cast<uint8_t *>(tbl.k_scales[layer]) +
                      p_sz * tbl.sc_page_bytes;
    uint8_t *act_vs = reinterpret_cast<uint8_t *>(tbl.v_scales[layer]) +
                      p_sz * tbl.sc_page_bytes;
    uint8_t *act_kc =
        reinterpret_cast<uint8_t *>(tbl.k_comp[layer]) + p_sz * tbl.comp_bytes;
    uint8_t *act_kcs = reinterpret_cast<uint8_t *>(tbl.k_comp_scale[layer]) +
                       p_sz * tbl.comp_sc_bytes;

    size_t off = 0;
    if constexpr (kD2H) {
      copy_16b(hslot + off, act_k, tbl.kv_page_bytes);
      off += tbl.kv_page_bytes;
      copy_16b(hslot + off, act_v, tbl.kv_page_bytes);
      off += tbl.kv_page_bytes;
      copy_16b(hslot + off, act_ks, tbl.sc_page_bytes);
      off += tbl.sc_page_bytes;
      copy_16b(hslot + off, act_vs, tbl.sc_page_bytes);
      off += tbl.sc_page_bytes;
      copy_16b(hslot + off, act_kc, tbl.comp_bytes);
      off += tbl.comp_bytes;
      copy_16b(hslot + off, act_kcs, tbl.comp_sc_bytes);
      if (hp < tbl.host_comp_pages) {
        const size_t dst_p = static_cast<size_t>(tbl.gpu_num_pages + hp);
        uint8_t *dst_kc = reinterpret_cast<uint8_t *>(tbl.k_comp[layer]) +
                          dst_p * tbl.comp_bytes;
        uint8_t *dst_kcs =
            reinterpret_cast<uint8_t *>(tbl.k_comp_scale[layer]) +
            dst_p * tbl.comp_sc_bytes;
        copy_16b(dst_kc, act_kc, tbl.comp_bytes);
        copy_16b(dst_kcs, act_kcs, tbl.comp_sc_bytes);
      }
    } else {
      copy_16b_cs_src(act_k, hslot + off, tbl.kv_page_bytes);
      off += tbl.kv_page_bytes;
      copy_16b_cs_src(act_v, hslot + off, tbl.kv_page_bytes);
      off += tbl.kv_page_bytes;
      copy_16b_cs_src(act_ks, hslot + off, tbl.sc_page_bytes);
      off += tbl.sc_page_bytes;
      copy_16b_cs_src(act_vs, hslot + off, tbl.sc_page_bytes);
      off += tbl.sc_page_bytes;
      copy_16b_cs_src(act_kc, hslot + off, tbl.comp_bytes);
      off += tbl.comp_bytes;
      copy_16b_cs_src(act_kcs, hslot + off, tbl.comp_sc_bytes);
    }
  }
}

// Single-launch recurrent + conv + PLE + last_hc + ring tails + 1 boundary tail
// page pack/unpack. On restore (`kSave == false`), also zeroes unwritten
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
      uint8_t *act_kc = reinterpret_cast<uint8_t *>(tbl.k_comp[layer]) +
                        p_sz * tbl.comp_bytes;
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
        copy_16b(slot + off, act_kc, tbl.comp_bytes);
        off += tbl.comp_bytes;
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
        copy_16b(act_kc, slot + off, tbl.comp_bytes);
        off += tbl.comp_bytes;
        copy_16b(act_kcs, slot + off, tbl.comp_sc_bytes);

        __syncthreads();
        if (threadIdx.x == 0) {
          const bool is_mtp_layer =
              has_mtp && (layer == tbl.num_attn_layers - 1);
          const int32_t len = is_mtp_layer ? mtp_len : seq_len;
          const int32_t tail_toks =
              max(0, len - tail_logical_page * kPageTokens);
          const int32_t valid_sub = min(4, tail_toks / 4);
          const size_t sub_stride = tbl.comp_sc_bytes / 4;
          for (size_t b = static_cast<size_t>(valid_sub) * sub_stride;
               b < tbl.comp_sc_bytes; ++b) {
            act_kcs[b] = 0;
          }
        }
        __syncthreads();
      }
    }
  }
}

// Layer-wise restore helper 1: unpacks ONLY PLE conv + last_hc + ring tails +
// 1 COW boundary tail page (275 KiB -> 22 us H2D!). Grid = 2, Block = 256.
__global__ void prefix_recurrent_meta_tail_unpack_kernel(
    DeviceLayerTable tbl, const uint8_t *__restrict__ rec_slot, int32_t seq_len,
    int32_t mtp_len, int32_t tail_logical_page, int32_t tail_phys_page,
    bool has_mtp) {
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const size_t gdn_per_layer = tbl.gdn_state_bytes + tbl.gdn_conv_bytes;
  const size_t meta_off =
      static_cast<size_t>(tbl.num_gdn_layers) * gdn_per_layer;

  if (bid == 0) {
    const uint8_t *ple_slot = rec_slot + meta_off;
    const uint8_t *hc_slot = ple_slot + kPleConvBytes;
    const uint8_t *ring_slot = hc_slot + kLastHcBytes;

    copy_16b(reinterpret_cast<uint8_t *>(tbl.ple_conv), ple_slot,
             kPleConvBytes);
    copy_16b(reinterpret_cast<uint8_t *>(tbl.last_hc), hc_slot, kLastHcBytes);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    for (int32_t layer = 0; layer < tbl.num_attn_layers; ++layer) {
      const bool is_mtp_layer = has_mtp && (layer == tbl.num_attn_layers - 1);
      const int32_t len = is_mtp_layer ? mtp_len : seq_len;
      const int32_t rem = len & 3;
      const int32_t base_pos = len - rem;
      for (int32_t r = 0; r < rem; ++r) {
        const int32_t ring_idx = (base_pos + r) & kRingMask;
        const uint8_t *r_buf =
            ring_slot +
            (static_cast<size_t>(layer) * kMaxRingRem + r) * kRingRowStride;
        const float *r_raw = reinterpret_cast<const float *>(r_buf);
        const int32_t *r_pos =
            reinterpret_cast<const int32_t *>(r_buf + 128 * sizeof(float));
        float *act_raw =
            tbl.k_raw_ring[layer] + static_cast<size_t>(ring_idx) * 128;
        int32_t *act_pos =
            tbl.k_pos_ring[layer] + static_cast<size_t>(ring_idx) * 3;
        if (tid < 128)
          act_raw[tid] = r_raw[tid];
        if (tid < 3)
          act_pos[tid] = r_pos[tid];
      }
    }
    return;
  }

  if (bid == 1 && tail_phys_page >= 0) {
    const size_t tail_pages_off =
        meta_off + kPleConvBytes + kLastHcBytes +
        static_cast<size_t>(tbl.num_attn_layers) * kMaxRingRem * kRingRowStride;
    const uint8_t *tbase = rec_slot + tail_pages_off;
    const size_t p_sz = static_cast<size_t>(tail_phys_page);
    for (int32_t layer = 0; layer < tbl.num_attn_layers; ++layer) {
      const uint8_t *slot =
          tbase + static_cast<size_t>(layer) * tbl.layer_page_size;
      uint8_t *act_k = reinterpret_cast<uint8_t *>(tbl.k_cache[layer]) +
                       p_sz * tbl.kv_page_bytes;
      uint8_t *act_v = reinterpret_cast<uint8_t *>(tbl.v_cache[layer]) +
                       p_sz * tbl.kv_page_bytes;
      uint8_t *act_ks = reinterpret_cast<uint8_t *>(tbl.k_scales[layer]) +
                        p_sz * tbl.sc_page_bytes;
      uint8_t *act_vs = reinterpret_cast<uint8_t *>(tbl.v_scales[layer]) +
                        p_sz * tbl.sc_page_bytes;
      uint8_t *act_kc = reinterpret_cast<uint8_t *>(tbl.k_comp[layer]) +
                        p_sz * tbl.comp_bytes;
      uint8_t *act_kcs = reinterpret_cast<uint8_t *>(tbl.k_comp_scale[layer]) +
                         p_sz * tbl.comp_sc_bytes;

      size_t off = 0;
      copy_16b(act_k, slot + off, tbl.kv_page_bytes);
      off += tbl.kv_page_bytes;
      copy_16b(act_v, slot + off, tbl.kv_page_bytes);
      off += tbl.kv_page_bytes;
      copy_16b(act_ks, slot + off, tbl.sc_page_bytes);
      off += tbl.sc_page_bytes;
      copy_16b(act_vs, slot + off, tbl.sc_page_bytes);
      off += tbl.sc_page_bytes;
      copy_16b(act_kc, slot + off, tbl.comp_bytes);
      off += tbl.comp_bytes;
      copy_16b(act_kcs, slot + off, tbl.comp_sc_bytes);

      __syncthreads();
      if (threadIdx.x == 0) {
        const bool is_mtp_layer = has_mtp && (layer == tbl.num_attn_layers - 1);
        const int32_t len = is_mtp_layer ? mtp_len : seq_len;
        const int32_t tail_toks = max(0, len - tail_logical_page * kPageTokens);
        const int32_t valid_sub = min(4, tail_toks / 4);
        const size_t sub_stride = tbl.comp_sc_bytes / 4;
        for (size_t b = static_cast<size_t>(valid_sub) * sub_stride;
             b < tbl.comp_sc_bytes; ++b) {
          act_kcs[b] = 0;
        }
      }
      __syncthreads();
    }
  }
}

// Layer-wise restore helper 2: unpacks GDN layers [gdn_begin .. gdn_begin +
// count) across `gridDim.x` stripes per layer (e.g. 16x3 = 48 CTAs -> ~680 GB/s
// VRAM bandwidth!). Grid = (16, count), Block = 256.
__global__ void
prefix_gdn_range_unpack_kernel(DeviceLayerTable tbl,
                               const uint8_t *__restrict__ rec_slot,
                               int32_t gdn_begin, int32_t count) {
  const int32_t idx = static_cast<int32_t>(blockIdx.y);
  if (idx >= count)
    return;
  const int32_t g = gdn_begin + idx;
  if (g >= tbl.num_gdn_layers)
    return;
  const int32_t stripe = static_cast<int32_t>(blockIdx.x);
  const int32_t num_stripes = static_cast<int32_t>(gridDim.x);
  const size_t gdn_per_layer = tbl.gdn_state_bytes + tbl.gdn_conv_bytes;
  const uint8_t *src = rec_slot + static_cast<size_t>(g) * gdn_per_layer;

  // Split 1 MiB gdn_state across `num_stripes` CTAs for full-GPU copy BW.
  const size_t nvec_st = tbl.gdn_state_bytes >> 4;
  auto *d_st = reinterpret_cast<uint4 *>(tbl.gdn_states[g]);
  const auto *s_st = reinterpret_cast<const uint4 *>(src);
  const size_t step = static_cast<size_t>(num_stripes) * blockDim.x;
  for (size_t i = static_cast<size_t>(stripe) * blockDim.x + threadIdx.x;
       i < nvec_st; i += step) {
    d_st[i] = s_st[i];
  }
  if (stripe == 0) {
    copy_16b(reinterpret_cast<uint8_t *>(tbl.gdn_convs[g]),
             src + tbl.gdn_state_bytes, tbl.gdn_conv_bytes);
  }
}

struct GpuPhysPage {
  int32_t active_ref = 0;
  bool in_hash = false;
  uint64_t page_hash = 0;
  uint64_t d2h_epoch = 0; // Non-zero when D2H write-back was issued
  bool in_evict_lru = false;
  std::list<int32_t>::iterator evict_lru_it;
};

struct HostPhysPage {
  bool valid = false;
  uint64_t page_hash = 0;
  uint64_t d2h_epoch = 0; // Epoch that populated this Host page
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
  int32_t host_rec_slot = -1; // Also kept as clean shadow copy after promote!
  uint64_t rec_d2h_epoch = 0;

  bool in_lru = false;
  std::list<int32_t>::iterator lru_it;
};

// Describes a maximal contiguous Host page run or scattered subset for
// Copy-Engine DMA vs SM-UVA dispatch.
struct XferRun {
  int32_t offset = 0;   // Offset into sorted host_ids / gpu_ids arrays
  int32_t count = 0;    // Number of pages in this run
  int32_t h_start = -1; // Starting Host page ID when contiguous (>= 16)
  bool is_dma_run = false;
};

struct PendingAsyncRestore {
  bool active = false;
  int32_t entry_id = -1;
  bool rec_from_host = false;
  int32_t gpu_rec_slot = -1;
  int32_t host_rec_slot = -1;
  uint64_t wait_d2h_epoch = 0;
  std::vector<int32_t> host_src_ids;
  std::vector<int32_t> gpu_dst_ids;
  std::vector<XferRun> runs;
  std::vector<int32_t> pinned_host_ids; // Unpinned in finalize_async_restore()
};

struct RankCacheStorage {
  int rank = 0;
  int device_id = 0;
  bool has_mtp = false;
  std::vector<DeviceLayerTable> slot_tbls;

  // Tier-1 GPU GDN recurrent snapshot pool (RAII buffers declared before
  // streams/events so streams/events destroy first after syncing in dtor).
  StaticArena rec_pool_arena;
  uint8_t *rec_pool_base = nullptr;
  size_t rec_slot_bytes = 0;
  size_t rec_meta_off = 0;
  size_t rec_dflash2_off = 0;
  size_t dflash2_kv_bytes = 0;
  std::vector<uint8_t *> slot_dflash2_rings;
  size_t full_kv_page_bytes = 0;
  size_t layer_page_size = 0;
  int32_t max_host_kv_pages = 0;

  // Single-layer Copy Engine staging buffers (2.22 MiB each = 4.44 MiB total).
  DeviceBuffer<uint8_t> d_stage_d2h;
  DeviceBuffer<uint8_t> d_stage_h2d;

  // Tier-2 Mapped Pinned Host RAM slabs (UVA accessible by GPU kernels!).
  PinnedHostBuffer<uint8_t> host_rec_pool_base;
  UvaBuffer<uint8_t> host_kv_pool; // Layer-major [layer][host_page]

  // Ring of D2H descriptor buffers (zero host overwrite races!).
  std::array<uint64_t, kD2hEvtRing> d2h_evt_epochs = {};
  std::array<DeviceBuffer<int32_t>, kD2hEvtRing> d_d2h_gpu_ids;
  std::array<DeviceBuffer<int32_t>, kD2hEvtRing> d_d2h_host_ids;
  std::array<PinnedHostBuffer<int32_t>, kD2hEvtRing> h_d2h_gpu_ids;
  std::array<PinnedHostBuffer<int32_t>, kD2hEvtRing> h_d2h_host_ids;

  // H2D descriptor buffers.
  int32_t h2d_desc_cap = 0;
  DeviceBuffer<int32_t> d_h2d_gpu_ids;
  DeviceBuffer<int32_t> d_h2d_host_ids;
  PinnedHostBuffer<int32_t> h_h2d_gpu_ids;
  PinnedHostBuffer<int32_t> h_h2d_host_ids;

  // Dedicated full-duplex async Copy Streams & completion events.
  CudaStream d2h_stream;
  CudaStream h2d_stream;
  CudaEvent save_ready_evt;
  std::array<CudaEvent, kD2hEvtRing> d2h_evts;
  CudaEvent h2d_meta_evt;
  std::array<CudaEvent, kMaxGdnGroups> h2d_gdn_evts;
  std::array<CudaEvent, kMaxLayers> h2d_attn_evts;
  CudaEvent h2d_all_done_evt;

  size_t total_gpu_snapshot_bytes = 0;
  size_t total_host_bytes = 0;

  ~RankCacheStorage() {
    (void)d2h_stream.synchronize();
    (void)h2d_stream.synchronize();
  }
};

// Sorts (host_id, gpu_id) pairs by host_id and partitions into maximal
// contiguous DMA runs (>= kMinDmaRunPages) plus scattered UVA batches.
void build_xfer_runs(std::vector<int32_t> &host_ids,
                     std::vector<int32_t> &gpu_ids,
                     std::vector<XferRun> &runs_out) {
  runs_out.clear();
  const int32_t n = static_cast<int32_t>(host_ids.size());
  if (n <= 0)
    return;

  std::vector<std::pair<int32_t, int32_t>> pairs(static_cast<size_t>(n));
  for (int32_t i = 0; i < n; ++i) {
    pairs[static_cast<size_t>(i)] = {host_ids[static_cast<size_t>(i)],
                                     gpu_ids[static_cast<size_t>(i)]};
  }
  std::sort(pairs.begin(), pairs.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });

  std::vector<int32_t> re_h, re_g;
  re_h.reserve(static_cast<size_t>(n));
  re_g.reserve(static_cast<size_t>(n));
  std::vector<int32_t> scat_h, scat_g;

  int32_t i = 0;
  while (i < n) {
    int32_t j = i + 1;
    while (j < n && pairs[static_cast<size_t>(j)].first ==
                        pairs[static_cast<size_t>(j - 1)].first + 1) {
      ++j;
    }
    const int32_t run_len = j - i;
    if (run_len >= kMinDmaRunPages) {
      XferRun r;
      r.offset = static_cast<int32_t>(re_h.size());
      r.count = run_len;
      r.h_start = pairs[static_cast<size_t>(i)].first;
      r.is_dma_run = true;
      runs_out.push_back(r);
      for (int32_t k = i; k < j; ++k) {
        re_h.push_back(pairs[static_cast<size_t>(k)].first);
        re_g.push_back(pairs[static_cast<size_t>(k)].second);
      }
    } else {
      for (int32_t k = i; k < j; ++k) {
        scat_h.push_back(pairs[static_cast<size_t>(k)].first);
        scat_g.push_back(pairs[static_cast<size_t>(k)].second);
      }
    }
    i = j;
  }

  if (!scat_h.empty()) {
    XferRun r;
    r.offset = static_cast<int32_t>(re_h.size());
    r.count = static_cast<int32_t>(scat_h.size());
    r.h_start = -1;
    r.is_dma_run = false;
    runs_out.push_back(r);
    re_h.insert(re_h.end(), scat_h.begin(), scat_h.end());
    re_g.insert(re_g.end(), scat_g.begin(), scat_g.end());
  }

  host_ids = std::move(re_h);
  gpu_ids = std::move(re_g);
}

// Enqueues a single-layer D2H or H2D transfer onto `stream` using Hardware Copy
// Engine DMA for contiguous Host runs and 8-CTA SM-UVA for scattered pages.
template <bool kD2H>
Status enqueue_layer_xfer(RankCacheStorage &rs, int32_t layer,
                          const std::vector<XferRun> &runs,
                          const int32_t *d_host_ids, const int32_t *d_gpu_ids,
                          cudaStream_t stream) {
  const auto &tbl = rs.slot_tbls[0];
  const size_t lps = rs.layer_page_size;
  const size_t layer_off = static_cast<size_t>(layer) *
                           static_cast<size_t>(rs.max_host_kv_pages) * lps;
  uint8_t *host_layer_cpu = rs.host_kv_pool.host_data() + layer_off;
  uint8_t *host_layer_uva = rs.host_kv_pool.device_data() + layer_off;
  uint8_t *stage_buf = kD2H ? rs.d_stage_d2h.data() : rs.d_stage_h2d.data();

  for (const auto &run : runs) {
    if (run.count <= 0)
      continue;
    if (run.is_dma_run) {
      for (int32_t off = 0; off < run.count; off += kLayerStagePages) {
        const int32_t chunk = std::min(kLayerStagePages, run.count - off);
        const size_t cbytes = static_cast<size_t>(chunk) * lps;
        uint8_t *hptr =
            host_layer_cpu + static_cast<size_t>(run.h_start + off) * lps;
        const int32_t *gptr = d_gpu_ids + run.offset + off;
        if constexpr (kD2H) {
          prefix_layer_stage_kernel<true>
              <<<static_cast<unsigned int>(chunk), 256, 0, stream>>>(
                  tbl, layer, stage_buf, gptr, chunk, run.h_start + off);
          EDGENG_CUDA_CHECK(cudaGetLastError());
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(hptr, stage_buf, cbytes,
                                            cudaMemcpyDeviceToHost, stream));
        } else {
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(stage_buf, hptr, cbytes,
                                            cudaMemcpyHostToDevice, stream));
          prefix_layer_stage_kernel<false>
              <<<static_cast<unsigned int>(chunk), 256, 0, stream>>>(
                  tbl, layer, stage_buf, gptr, chunk);
          EDGENG_CUDA_CHECK(cudaGetLastError());
        }
      }
    } else {
      const int32_t ctas = std::min(kUvaXferCtas, run.count);
      prefix_layer_uva_xfer_kernel<kD2H>
          <<<static_cast<unsigned int>(ctas), 256, 0, stream>>>(
              tbl, layer, host_layer_uva, d_host_ids + run.offset,
              d_gpu_ids + run.offset, run.count);
      EDGENG_CUDA_CHECK(cudaGetLastError());
    }
  }
  return Status::ok();
}

} // namespace

struct Qwen4PrefixCache::Impl {
  Qwen4PrefixCacheConfig cfg;
  int world_size = 0;
  std::vector<std::unique_ptr<RankCacheStorage>> ranks;

  // Monotonic D2H epoch counter protecting GPU/Host pages in flight on
  // `d2h_stream`.
  uint64_t next_d2h_epoch = 1;
  uint64_t completed_d2h_epoch = 0;
  std::vector<uint64_t> gpu_rec_d2h_epoch;

  // Unified physical GPU KV page manager.
  std::vector<GpuPhysPage> gpu_pages;
  std::vector<int32_t> free_gpu_pages;
  std::unordered_map<uint64_t, int32_t> gpu_hash_to_page;
  std::list<int32_t> gpu_evict_lru; // front = MRU, back = LRU (active_ref==0)
  int32_t active_gpu_pages_count = 0;

  // Tier-2 Pinned Host KV page pool (layer-major [layer][host_page]).
  std::vector<HostPhysPage> host_pages;
  std::vector<int32_t> free_host_pages;
  std::unordered_map<uint64_t, int32_t> host_hash_to_page;
  std::list<int32_t> host_lru; // front = MRU, back = LRU
  int32_t active_host_pages_count = 0;
  bool has_gpu_k_comp_mirror = false;

  // Prefix breakpoint snapshot entries (GDN + conv + PLE + 1 boundary tail).
  std::vector<std::unique_ptr<PrefixEntry>> entries;
  std::unordered_map<uint64_t, int32_t> key_to_entry;
  // Reverse index from page hash -> committed PrefixEntry IDs referencing it,
  // enabling O(1) amortized cascade cleanup when an unbacked KV page is
  // evicted.
  std::unordered_map<uint64_t, std::vector<int32_t>> page_hash_to_entries;
  std::list<int32_t> entry_lru; // front = MRU, back = LRU
  std::set<int32_t, std::greater<int32_t>> active_lengths;
  std::vector<int32_t> free_gpu_rec_slots;
  std::vector<int32_t> free_host_rec_slots;

  PendingAsyncRestore pending_restore;
  bool active_bg_promote = false;
  Qwen4PrefixCacheStats stats;

  // Ensures D2H epoch `target_epoch` has finished on all ranks (fast no-op when
  // already elapsed or completed via `cudaEventQuery`).
  void wait_d2h_epoch_host(uint64_t target_epoch) {
    if (target_epoch == 0 || target_epoch <= completed_d2h_epoch)
      return;
    const int32_t slot = static_cast<int32_t>(target_epoch % kD2hEvtRing);
    for (int r = 0; r < world_size; ++r) {
      auto &rs = *ranks[static_cast<size_t>(r)];
      if (rs.d2h_evt_epochs[slot] >= target_epoch) {
        CudaDeviceGuard guard(rs.device_id);
        if (cudaEventQuery(rs.d2h_evts[slot].get()) == cudaErrorNotReady) {
          (void)cudaEventSynchronize(rs.d2h_evts[slot].get());
        }
      }
    }
    if (target_epoch > completed_d2h_epoch)
      completed_d2h_epoch = target_epoch;
  }

  // Reserves the next D2H ring slot & epoch, ensuring its prior use has
  // drained.
  uint64_t acquire_d2h_ring_epoch(int32_t &slot_out) {
    const uint64_t ep = next_d2h_epoch++;
    slot_out = static_cast<int32_t>(ep % kD2hEvtRing);
    const uint64_t prev_ep = ranks[0]->d2h_evt_epochs[slot_out];
    if (prev_ep > completed_d2h_epoch) {
      wait_d2h_epoch_host(prev_ep);
    }
    return ep;
  }

  // Issues GPU-side `cudaStreamWaitEvent(h2d_stream, d2h_evt)` without blocking
  // the host CPU whenever `h2d_stream` needs data produced by an in-flight D2H.
  void wait_d2h_epoch_on_h2d_stream(RankCacheStorage &rs,
                                    uint64_t target_epoch) {
    if (target_epoch == 0 || target_epoch <= completed_d2h_epoch)
      return;
    const int32_t slot = static_cast<int32_t>(target_epoch % kD2hEvtRing);
    if (rs.d2h_evt_epochs[slot] >= target_epoch) {
      (void)cudaStreamWaitEvent(rs.h2d_stream.get(), rs.d2h_evts[slot].get(),
                                0);
    }
  }

  void sync_all_streams() {
    for (int r = 0; r < world_size; ++r) {
      auto &rs = *ranks[static_cast<size_t>(r)];
      (void)rs.d2h_stream.synchronize();
      (void)rs.h2d_stream.synchronize();
    }
    if (next_d2h_epoch > 1)
      completed_d2h_epoch = next_d2h_epoch - 1;
  }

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
    if (v.rec_d2h_epoch > completed_d2h_epoch) {
      wait_d2h_epoch_host(v.rec_d2h_epoch);
    }
    if (v.in_lru) {
      entry_lru.erase(v.lru_it);
      v.in_lru = false;
    }
    key_to_entry.erase(v.key_hash);
    for (uint64_t ph : v.page_hashes) {
      auto pit = page_hash_to_entries.find(ph);
      if (pit != page_hash_to_entries.end()) {
        auto &vec = pit->second;
        vec.erase(std::remove(vec.begin(), vec.end(), v.id), vec.end());
        if (vec.empty())
          page_hash_to_entries.erase(pit);
      }
    }
    if (v.gpu_rec_slot >= 0) {
      free_gpu_rec_slots.push_back(v.gpu_rec_slot);
      v.gpu_rec_slot = -1;
    }
    if (v.host_rec_slot >= 0) {
      free_host_rec_slots.push_back(v.host_rec_slot);
      v.host_rec_slot = -1;
    }
    v.rec_d2h_epoch = 0;
    v.committed = false;
    v.tokens.clear();
    v.img_sigs.clear();
    v.page_hashes.clear();
    stats.evictions += 1;
    rebuild_active_lengths();
  }

  // Cascade-reclaims committed PrefixEntries orphaned by eviction of `ph`
  // when `ph` is absent from both GPU and Host page maps.
  void reclaim_orphaned_entries_for_page(uint64_t ph) {
    if (gpu_hash_to_page.find(ph) != gpu_hash_to_page.end() ||
        host_hash_to_page.find(ph) != host_hash_to_page.end()) {
      return;
    }
    auto pit = page_hash_to_entries.find(ph);
    if (pit == page_hash_to_entries.end())
      return;
    std::vector<int32_t> doomed = pit->second;
    for (int32_t eid : doomed) {
      if (eid >= 0 && eid < static_cast<int32_t>(entries.size()) &&
          entries[static_cast<size_t>(eid)]->committed) {
        destroy_entry(*entries[static_cast<size_t>(eid)]);
        stats.zombie_entries_reclaimed += 1;
      }
    }
  }

  bool evict_one_host_rec_slot(int32_t protected_a, int32_t protected_b = -1) {
    // Prefer evicting an LRU Host-only entry; if none, strip shadow copy from
    // a GPU-resident LRU entry.
    for (auto it = entry_lru.rbegin(); it != entry_lru.rend(); ++it) {
      if (*it == protected_a || *it == protected_b)
        continue;
      auto &v = *entries[static_cast<size_t>(*it)];
      if (v.host_rec_slot >= 0 && v.gpu_rec_slot < 0) {
        destroy_entry(v);
        return true;
      }
    }
    for (auto it = entry_lru.rbegin(); it != entry_lru.rend(); ++it) {
      if (*it == protected_a || *it == protected_b)
        continue;
      auto &v = *entries[static_cast<size_t>(*it)];
      if (v.host_rec_slot >= 0) {
        if (v.rec_d2h_epoch > completed_d2h_epoch) {
          wait_d2h_epoch_host(v.rec_d2h_epoch);
        }
        free_host_rec_slots.push_back(v.host_rec_slot);
        v.host_rec_slot = -1;
        v.rec_d2h_epoch = 0;
        return true;
      }
    }
    return false;
  }

  int32_t acquire_host_rec_slot(int32_t protected_a, int32_t protected_b = -1) {
    if (cfg.max_host_entries <= 0)
      return -1;
    if (free_host_rec_slots.empty()) {
      evict_one_host_rec_slot(protected_a, protected_b);
    }
    if (free_host_rec_slots.empty())
      return -1;
    const int32_t hs = free_host_rec_slots.back();
    free_host_rec_slots.pop_back();
    return hs;
  }

  int32_t acquire_gpu_rec_slot(int32_t protected_id = -1) {
    if (!free_gpu_rec_slots.empty()) {
      int32_t s = free_gpu_rec_slots.back();
      free_gpu_rec_slots.pop_back();
      wait_d2h_epoch_host(gpu_rec_d2h_epoch[static_cast<size_t>(s)]);
      return s;
    }
    for (auto it = entry_lru.rbegin(); it != entry_lru.rend(); ++it) {
      if (*it == protected_id)
        continue;
      auto &victim = *entries[static_cast<size_t>(*it)];
      if (victim.gpu_rec_slot < 0)
        continue;
      const int32_t gpu_slot = victim.gpu_rec_slot;

      // Fast O(1) demotion when proactive background D2H already shadowed the
      // snapshot to Host RAM!
      if (victim.host_rec_slot >= 0) {
        wait_d2h_epoch_host(victim.rec_d2h_epoch);
        wait_d2h_epoch_host(gpu_rec_d2h_epoch[static_cast<size_t>(gpu_slot)]);
        victim.gpu_rec_slot = -1;
        return gpu_slot;
      }

      // Lazy parallel dual-GPU async D2H fallback if not yet shadowed.
      if (cfg.max_host_entries > 0) {
        const int32_t hslot = acquire_host_rec_slot(victim.id, protected_id);
        if (hslot >= 0) {
          int32_t rslot = 0;
          const uint64_t ep = acquire_d2h_ring_epoch(rslot);
          bool ok = true;
          for (int r = 0; r < world_size; ++r) {
            auto &rs = *ranks[static_cast<size_t>(r)];
            CudaDeviceGuard guard(rs.device_id);
            const uint8_t *src =
                rs.rec_pool_base +
                static_cast<size_t>(gpu_slot) * rs.rec_slot_bytes;
            uint8_t *dst = rs.host_rec_pool_base.data() +
                           static_cast<size_t>(hslot) * rs.rec_slot_bytes;
            if (cudaMemcpyAsync(dst, src, rs.rec_slot_bytes,
                                cudaMemcpyDeviceToHost,
                                rs.d2h_stream.get()) != cudaSuccess ||
                cudaEventRecord(rs.d2h_evts[rslot].get(),
                                rs.d2h_stream.get()) != cudaSuccess) {
              ok = false;
              break;
            }
            rs.d2h_evt_epochs[rslot] = ep;
          }
          if (ok) {
            wait_d2h_epoch_host(ep);
            victim.gpu_rec_slot = -1;
            victim.host_rec_slot = hslot;
            victim.rec_d2h_epoch = ep;
            gpu_rec_d2h_epoch[static_cast<size_t>(gpu_slot)] = ep;
            return gpu_slot;
          }
          free_host_rec_slots.push_back(hslot);
        }
      }

      destroy_entry(victim);
      if (!free_gpu_rec_slots.empty()) {
        int32_t s = free_gpu_rec_slots.back();
        free_gpu_rec_slots.pop_back();
        wait_d2h_epoch_host(gpu_rec_d2h_epoch[static_cast<size_t>(s)]);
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
      if (h.d2h_epoch > completed_d2h_epoch) {
        wait_d2h_epoch_host(h.d2h_epoch);
      }
      host_lru.erase(h.lru_it);
      h.in_lru = false;
      if (h.valid) {
        const uint64_t evicted_ph = h.page_hash;
        host_hash_to_page.erase(evicted_ph);
        h.valid = false;
        h.page_hash = 0;
        reclaim_orphaned_entries_for_page(evicted_ph);
      }
      return hp;
    }
    return -1;
  }

  // Enqueues parallel dual-GPU async D2H write-back on all ranks' `d2h_stream`
  // for `gpu_phys_in` / `hashes_in` (not yet in `host_hash_to_page`).
  // When `wait_save_evt == true`, `d2h_stream` first waits in hardware on
  // `rs.save_ready_evt` so compute does not block!
  // When `sync_after == true`, blocks until all enqueued D2H completes (used
  // only for unbacked lazy eviction fallback).
  void launch_d2h_pages_async(const std::vector<int32_t> &gpu_phys_in,
                              const std::vector<uint64_t> &hashes_in,
                              bool wait_save_evt, bool sync_after,
                              bool is_proactive) {
    if (cfg.max_host_kv_pages <= 0 || gpu_phys_in.empty())
      return;

    std::vector<int32_t> to_gpu;
    std::vector<uint64_t> to_hash;
    std::vector<int32_t> to_host;
    to_gpu.reserve(gpu_phys_in.size());
    to_hash.reserve(gpu_phys_in.size());
    to_host.reserve(gpu_phys_in.size());

    for (size_t i = 0; i < gpu_phys_in.size(); ++i) {
      const uint64_t ph = hashes_in[i];
      auto hit = host_hash_to_page.find(ph);
      if (hit != host_hash_to_page.end()) {
        touch_host_page_lru(hit->second);
        continue;
      }
      const int32_t hp = acquire_host_kv_slot();
      if (hp < 0)
        break;
      to_gpu.push_back(gpu_phys_in[i]);
      to_hash.push_back(ph);
      to_host.push_back(hp);
    }
    if (to_gpu.empty())
      return;

    // Register Host pages immediately in hash map so concurrent lookups know
    // their Host location + protective `d2h_epoch`.
    for (size_t i = 0; i < to_gpu.size(); ++i) {
      const int32_t hp = to_host[i];
      auto &h = host_pages[static_cast<size_t>(hp)];
      h.valid = true;
      h.page_hash = to_hash[i];
      host_hash_to_page[h.page_hash] = hp;
      touch_host_page_lru(hp);
    }

    // Dispatch in descriptor-ring batches of <= kMaxD2hDescPages across ALL
    // ranks concurrently on `d2h_stream`!
    uint64_t last_ep = 0;
    for (size_t base = 0; base < to_gpu.size(); base += kMaxD2hDescPages) {
      const size_t cnt =
          std::min<size_t>(kMaxD2hDescPages, to_gpu.size() - base);
      std::vector<int32_t> batch_h(to_host.begin() + base,
                                   to_host.begin() + base + cnt);
      std::vector<int32_t> batch_g(to_gpu.begin() + base,
                                   to_gpu.begin() + base + cnt);
      std::vector<XferRun> runs;
      build_xfer_runs(batch_h, batch_g, runs);

      int32_t rslot = 0;
      const uint64_t ep = acquire_d2h_ring_epoch(rslot);
      last_ep = ep;
      const size_t desc_bytes = cnt * sizeof(int32_t);

      // Enqueue on ALL ranks without syncing in between -> ~99% dual-GPU DMA
      // concurrency!
      for (int r = 0; r < world_size; ++r) {
        auto &rs = *ranks[static_cast<size_t>(r)];
        CudaDeviceGuard guard(rs.device_id);
        if (wait_save_evt && base == 0 && rs.save_ready_evt) {
          (void)cudaStreamWaitEvent(rs.d2h_stream.get(),
                                    rs.save_ready_evt.get(), 0);
        }
        std::memcpy(rs.h_d2h_host_ids[rslot].data(), batch_h.data(),
                    desc_bytes);
        std::memcpy(rs.h_d2h_gpu_ids[rslot].data(), batch_g.data(), desc_bytes);
        (void)cudaMemcpyAsync(rs.d_d2h_host_ids[rslot].data(),
                              rs.h_d2h_host_ids[rslot].data(), desc_bytes,
                              cudaMemcpyHostToDevice, rs.d2h_stream.get());
        (void)cudaMemcpyAsync(rs.d_d2h_gpu_ids[rslot].data(),
                              rs.h_d2h_gpu_ids[rslot].data(), desc_bytes,
                              cudaMemcpyHostToDevice, rs.d2h_stream.get());

        const int32_t n_layers = rs.slot_tbls[0].num_attn_layers;
        for (int32_t l = 0; l < n_layers; ++l) {
          (void)enqueue_layer_xfer<true>(
              rs, l, runs, rs.d_d2h_host_ids[rslot].data(),
              rs.d_d2h_gpu_ids[rslot].data(), rs.d2h_stream.get());
        }
        (void)cudaEventRecord(rs.d2h_evts[rslot].get(), rs.d2h_stream.get());
        rs.d2h_evt_epochs[rslot] = ep;
      }

      for (size_t k = 0; k < cnt; ++k) {
        gpu_pages[static_cast<size_t>(batch_g[k])].d2h_epoch = ep;
        host_pages[static_cast<size_t>(batch_h[k])].d2h_epoch = ep;
      }
    }

    if (is_proactive)
      stats.proactive_d2h_pages += to_gpu.size();
    else
      stats.lazy_d2h_pages += to_gpu.size();

    if (sync_after && last_ep > 0) {
      wait_d2h_epoch_host(last_ep);
    }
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
      rec.d2h_epoch = 0;
      ++active_gpu_pages_count;
      phys_out.push_back(p);
      --remaining;
    }

    if (remaining <= 0)
      return Status::ok();

    // 2. Evict unreferenced cached GPU pages from LRU tail.
    //    Pages already proactively backed in Tier-2 Host RAM reclaim in O(1)
    //    with ZERO D2H transfer! Only unbacked pages trigger parallel lazy D2H.
    std::vector<int32_t> evicted_all;
    std::vector<int32_t> need_lazy_phys;
    std::vector<uint64_t> need_lazy_hash;
    evicted_all.reserve(static_cast<size_t>(remaining));
    uint64_t max_inflight_ep = 0;

    while (remaining > 0 && !gpu_evict_lru.empty()) {
      const int32_t p = gpu_evict_lru.back();
      gpu_evict_lru.pop_back();
      auto &rec = gpu_pages[static_cast<size_t>(p)];
      rec.in_evict_lru = false;
      evicted_all.push_back(p);

      if (cfg.max_host_kv_pages > 0 && rec.in_hash) {
        auto hit = host_hash_to_page.find(rec.page_hash);
        if (hit != host_hash_to_page.end()) {
          touch_host_page_lru(hit->second);
          if (rec.d2h_epoch > max_inflight_ep)
            max_inflight_ep = rec.d2h_epoch;
        } else {
          need_lazy_phys.push_back(p);
          need_lazy_hash.push_back(rec.page_hash);
        }
      }
      --remaining;
    }

    // Ensure any in-flight proactive D2H reading these evicted GPU pages has
    // completed before new kernels overwrite them (typically 0 us!).
    if (max_inflight_ep > completed_d2h_epoch) {
      wait_d2h_epoch_host(max_inflight_ep);
    }
    if (!need_lazy_phys.empty()) {
      launch_d2h_pages_async(need_lazy_phys, need_lazy_hash,
                             /*wait_save_evt=*/false, /*sync_after=*/true,
                             /*is_proactive=*/false);
    }

    for (int32_t p : evicted_all) {
      auto &rec = gpu_pages[static_cast<size_t>(p)];
      if (rec.in_hash) {
        const uint64_t evicted_ph = rec.page_hash;
        gpu_hash_to_page.erase(evicted_ph);
        rec.in_hash = false;
        reclaim_orphaned_entries_for_page(evicted_ph);
      }
      rec.page_hash = 0;
      rec.d2h_epoch = 0;
      rec.active_ref = 1;
      ++active_gpu_pages_count;
      phys_out.push_back(p);
    }
    return Status::ok();
  }

  void release_pages_internal(const std::vector<int32_t> &phys_pages) {
    for (int32_t p : phys_pages) {
      if (p < 0) {
        const int32_t hp = -(p + 1);
        if (hp < 0 || hp >= static_cast<int32_t>(host_pages.size()))
          continue;
        auto &h = host_pages[static_cast<size_t>(hp)];
        if (h.pin_count <= 0)
          continue;
        --h.pin_count;
        if (active_host_pages_count > 0)
          --active_host_pages_count;
        if (h.pin_count == 0 && !h.valid) {
          if (h.in_lru) {
            host_lru.erase(h.lru_it);
            h.in_lru = false;
          }
          free_host_pages.push_back(hp);
        }
        continue;
      }
      if (p >= static_cast<int32_t>(gpu_pages.size()))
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

  // Enqueues interleaved layer-wise H2D promotion on `rank`'s `h2d_stream` for
  // the active `pending_restore`, recording `LayerRestoreEvents`.
  Status enqueue_pending_restore_rank(int rank, int32_t tail_phys_page,
                                      int32_t slot_id,
                                      LayerRestoreEvents &evts_out) {
    const auto &pr = pending_restore;
    auto &rs = *ranks[static_cast<size_t>(rank)];
    CudaDeviceGuard guard(rs.device_id);
    const auto &e = *entries[static_cast<size_t>(pr.entry_id)];
    const auto &tbl = rs.slot_tbls[static_cast<size_t>(slot_id)];
    const int32_t tail_logical_page =
        static_cast<int32_t>(e.page_hashes.size());
    const int32_t num_gdn = tbl.num_gdn_layers;
    const int32_t num_attn = tbl.num_attn_layers;
    const int32_t num_gdn_groups = (num_gdn + 2) / 3;
    cudaStream_t hs = rs.h2d_stream.get();

    // Wait in hardware for any in-flight D2H that wrote our source Host pages
    // or snapshot!
    wait_d2h_epoch_on_h2d_stream(rs, pr.wait_d2h_epoch);

    // Upload H2D page descriptor arrays ONCE per restore onto `h2d_stream`.
    const int32_t n_miss = static_cast<int32_t>(pr.host_src_ids.size());
    if (n_miss > 0) {
      if (n_miss > rs.h2d_desc_cap) {
        return Status::error(-1, "H2D descriptor capacity exceeded");
      }
      const size_t dbytes = static_cast<size_t>(n_miss) * sizeof(int32_t);
      std::memcpy(rs.h_h2d_host_ids.data(), pr.host_src_ids.data(), dbytes);
      std::memcpy(rs.h_h2d_gpu_ids.data(), pr.gpu_dst_ids.data(), dbytes);
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rs.d_h2d_host_ids.data(),
                                        rs.h_h2d_host_ids.data(), dbytes,
                                        cudaMemcpyHostToDevice, hs));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rs.d_h2d_gpu_ids.data(),
                                        rs.h_h2d_gpu_ids.data(), dbytes,
                                        cudaMemcpyHostToDevice, hs));
    }

    uint8_t *gpu_rec = rs.rec_pool_base +
                       static_cast<size_t>(pr.gpu_rec_slot) * rs.rec_slot_bytes;
    const size_t gdn_per_layer = tbl.gdn_state_bytes + tbl.gdn_conv_bytes;

    if (pr.rec_from_host) {
      const uint8_t *host_rec =
          rs.host_rec_pool_base.data() +
          static_cast<size_t>(pr.host_rec_slot) * rs.rec_slot_bytes;

      // Stage 0: Copy ONLY Meta + 1 COW tail page (~275 KiB -> 22 us H2D!) so
      // compute can begin Layer 0 after < 0.3 ms!
      const size_t tail_bytes = rs.rec_dflash2_off - rs.rec_meta_off;
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(gpu_rec + rs.rec_meta_off,
                                        host_rec + rs.rec_meta_off, tail_bytes,
                                        cudaMemcpyHostToDevice, hs));
      prefix_recurrent_meta_tail_unpack_kernel<<<2, 256, 0, hs>>>(
          tbl, gpu_rec, e.num_tokens, e.mtp_len, tail_logical_page,
          tail_phys_page, rs.has_mtp);
      EDGENG_CUDA_CHECK(cudaGetLastError());
      EDGENG_CUDA_CHECK(cudaEventRecord(rs.h2d_meta_evt.get(), hs));

      // Interleaved forward schedule:
      //   GDN triplet 0 (L0..2) -> FullAttn 0 (L3) -> GDN triplet 1 -> FullAttn
      //   1 -> ... -> MTP!
      const int32_t max_stages = std::max(num_gdn_groups, num_attn);
      for (int32_t stg = 0; stg < max_stages; ++stg) {
        if (stg < num_gdn_groups) {
          const int32_t g0 = stg * 3;
          const int32_t g_cnt = std::min(3, num_gdn - g0);
          const size_t g_off = static_cast<size_t>(g0) * gdn_per_layer;
          const size_t g_bytes = static_cast<size_t>(g_cnt) * gdn_per_layer;
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(gpu_rec + g_off, host_rec + g_off,
                                            g_bytes, cudaMemcpyHostToDevice,
                                            hs));
          dim3 g_grid(16u, static_cast<unsigned int>(g_cnt));
          prefix_gdn_range_unpack_kernel<<<g_grid, 256, 0, hs>>>(tbl, gpu_rec,
                                                                 g0, g_cnt);
          EDGENG_CUDA_CHECK(cudaGetLastError());
          EDGENG_CUDA_CHECK(cudaEventRecord(rs.h2d_gdn_evts[stg].get(), hs));
        }
        if (stg < num_attn) {
          if (n_miss > 0) {
            EDGENG_TRY(enqueue_layer_xfer<false>(rs, stg, pr.runs,
                                                 rs.d_h2d_host_ids.data(),
                                                 rs.d_h2d_gpu_ids.data(), hs));
          }
          EDGENG_CUDA_CHECK(cudaEventRecord(rs.h2d_attn_evts[stg].get(), hs));
        }
      }
      if (rs.dflash2_kv_bytes > 0 &&
          rs.slot_dflash2_rings[static_cast<size_t>(slot_id)] != nullptr) {
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(
            gpu_rec + rs.rec_dflash2_off, host_rec + rs.rec_dflash2_off,
            rs.dflash2_kv_bytes, cudaMemcpyHostToDevice, hs));
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rs.slot_dflash2_rings[static_cast<size_t>(slot_id)],
                            gpu_rec + rs.rec_dflash2_off, rs.dflash2_kv_bytes,
                            cudaMemcpyDeviceToDevice, hs));
      }
    } else {
      // GDN snapshot is already GPU-resident (~50 us VRAM unpack), only missing
      // KV pages need H2D streaming!
      prefix_recurrent_pack_unpack_kernel<false>
          <<<tbl.num_gdn_layers + 2, 256, 0, hs>>>(tbl, gpu_rec, e.num_tokens,
                                                   e.mtp_len, tail_logical_page,
                                                   tail_phys_page, rs.has_mtp);
      EDGENG_CUDA_CHECK(cudaGetLastError());
      EDGENG_CUDA_CHECK(cudaEventRecord(rs.h2d_meta_evt.get(), hs));
      for (int32_t g = 0; g < num_gdn_groups; ++g) {
        EDGENG_CUDA_CHECK(cudaEventRecord(rs.h2d_gdn_evts[g].get(), hs));
      }
      for (int32_t l = 0; l < num_attn; ++l) {
        if (n_miss > 0) {
          EDGENG_TRY(enqueue_layer_xfer<false>(rs, l, pr.runs,
                                               rs.d_h2d_host_ids.data(),
                                               rs.d_h2d_gpu_ids.data(), hs));
        }
        EDGENG_CUDA_CHECK(cudaEventRecord(rs.h2d_attn_evts[l].get(), hs));
      }
      if (rs.dflash2_kv_bytes > 0 &&
          rs.slot_dflash2_rings[static_cast<size_t>(slot_id)] != nullptr) {
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rs.slot_dflash2_rings[static_cast<size_t>(slot_id)],
                            gpu_rec + rs.rec_dflash2_off, rs.dflash2_kv_bytes,
                            cudaMemcpyDeviceToDevice, hs));
      }
    }

    EDGENG_CUDA_CHECK(cudaEventRecord(rs.h2d_all_done_evt.get(), hs));

    evts_out.active = true;
    evts_out.num_gdn_groups = num_gdn_groups;
    evts_out.num_attn_layers = num_attn;
    evts_out.meta_ready = rs.h2d_meta_evt.get();
    for (int32_t g = 0; g < num_gdn_groups; ++g)
      evts_out.gdn_grp_ready[g] = rs.h2d_gdn_evts[g].get();
    for (int32_t l = 0; l < num_attn; ++l)
      evts_out.attn_ready[l] = rs.h2d_attn_evts[l].get();
    evts_out.all_done = rs.h2d_all_done_evt.get();
    return Status::ok();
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
  }

  impl_ = std::make_unique<Impl>();
  impl_->cfg = cfg_;
  impl_->world_size = static_cast<int>(rank_slot_ptrs.size());
  impl_->ranks.resize(rank_slot_ptrs.size());
  impl_->gpu_rec_d2h_epoch.assign(
      static_cast<size_t>(std::max(0, cfg_.max_gpu_entries)), 0);

  auto build_table = [&](const RankStatePointers &rp,
                         DeviceLayerTable &tbl) -> Status {
    if (rp.num_attn_layers > kMaxLayers || rp.num_gdn_layers > kMaxGdnLayers) {
      return Status::error(-1, "PrefixCache layer count exceeds limit");
    }
    std::memset(&tbl, 0, sizeof(tbl));
    tbl.num_attn_layers = rp.num_attn_layers;
    tbl.num_gdn_layers = rp.num_gdn_layers;
    tbl.gpu_num_pages = cfg_.total_gpu_kv_pages;
    tbl.host_comp_pages =
        (rp.k_comp_capacity_pages > cfg_.total_gpu_kv_pages)
            ? std::min(cfg_.max_host_kv_pages,
                       rp.k_comp_capacity_pages - cfg_.total_gpu_kv_pages)
            : 0;
    tbl.kv_page_bytes = static_cast<size_t>(rp.attn_hkv_local) * kPageTokens *
                        static_cast<size_t>(rp.attn_head_dim) *
                        rp.kv_elem_bytes;
    tbl.sc_page_bytes = static_cast<size_t>(rp.attn_hkv_local) * kPageTokens *
                        rp.kv_scale_bytes;
    tbl.comp_bytes = 4ULL * 128ULL * rp.idx_elem_bytes;
    tbl.comp_sc_bytes = 4ULL * rp.idx_scale_bytes;
    const size_t raw_lp = 2ULL * tbl.kv_page_bytes + 2ULL * tbl.sc_page_bytes +
                          tbl.comp_bytes + tbl.comp_sc_bytes;
    tbl.layer_page_size = align_up(raw_lp, 64ULL);
    tbl.gdn_state_bytes =
        static_cast<size_t>(rp.gdn_hv_local) * 128ULL * 128ULL * sizeof(float);
    tbl.gdn_conv_bytes =
        static_cast<size_t>(rp.gdn_dqkv_local) * 3ULL * sizeof(__nv_bfloat16);

    for (int i = 0; i < rp.num_attn_layers; ++i) {
      tbl.k_cache[i] = rp.k_cache[static_cast<size_t>(i)];
      tbl.v_cache[i] = rp.v_cache[static_cast<size_t>(i)];
      tbl.k_scales[i] = rp.k_scales[static_cast<size_t>(i)];
      tbl.v_scales[i] = rp.v_scales[static_cast<size_t>(i)];
      tbl.k_comp[i] = rp.k_comp[static_cast<size_t>(i)];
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
    stg->max_host_kv_pages = cfg_.max_host_kv_pages;
    stg->dflash2_kv_bytes = rp.dflash2_kv_bytes;
    stg->slot_tbls.resize(slots.size());
    stg->slot_dflash2_rings.resize(slots.size(), nullptr);
    for (size_t s = 0; s < slots.size(); ++s) {
      auto st = build_table(slots[s], stg->slot_tbls[s]);
      if (!st.is_ok())
        return st;
      if (stg->dflash2_kv_bytes > 0) {
        if (slots[s].dflash2_kv_ring == nullptr ||
            slots[s].dflash2_kv_bytes != stg->dflash2_kv_bytes) {
          return Status::error(-1,
                               "Inconsistent DFlash2 KV ring pointer/size in "
                               "PrefixCache init");
        }
        stg->slot_dflash2_rings[s] =
            reinterpret_cast<uint8_t *>(slots[s].dflash2_kv_ring);
      }
    }
    const auto &tbl = stg->slot_tbls[0];

    int low_prio = 0, high_prio = 0;
    EDGENG_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio));
    EDGENG_TRY(stg->d2h_stream.create_with_priority(rp.device_id, low_prio));
    EDGENG_TRY(stg->h2d_stream.create_with_priority(rp.device_id, high_prio));
    EDGENG_TRY(
        stg->save_ready_evt.create(rp.device_id, cudaEventDisableTiming));
    EDGENG_TRY(stg->h2d_meta_evt.create(rp.device_id, cudaEventDisableTiming));
    EDGENG_TRY(
        stg->h2d_all_done_evt.create(rp.device_id, cudaEventDisableTiming));
    for (int i = 0; i < kD2hEvtRing; ++i) {
      EDGENG_TRY(stg->d2h_evts[i].create(rp.device_id, cudaEventDisableTiming));
    }
    for (int i = 0; i < kMaxGdnGroups; ++i) {
      EDGENG_TRY(
          stg->h2d_gdn_evts[i].create(rp.device_id, cudaEventDisableTiming));
    }
    for (int i = 0; i < kMaxLayers; ++i) {
      EDGENG_TRY(
          stg->h2d_attn_evts[i].create(rp.device_id, cudaEventDisableTiming));
    }

    const size_t full_kv_page_bytes =
        static_cast<size_t>(tbl.num_attn_layers) * tbl.layer_page_size;
    stg->full_kv_page_bytes = full_kv_page_bytes;
    stg->layer_page_size = tbl.layer_page_size;
    stg->rec_meta_off = static_cast<size_t>(tbl.num_gdn_layers) *
                        (tbl.gdn_state_bytes + tbl.gdn_conv_bytes);

    const size_t raw_rec_slot = stg->rec_meta_off + kPleConvBytes +
                                kLastHcBytes +
                                static_cast<size_t>(tbl.num_attn_layers) *
                                    kMaxRingRem * kRingRowStride +
                                full_kv_page_bytes;
    stg->rec_dflash2_off = align_up(raw_rec_slot, 256ULL);
    stg->rec_slot_bytes =
        align_up(stg->rec_dflash2_off + stg->dflash2_kv_bytes, 256ULL);

    size_t gpu_snap_bytes = 0;
    if (cfg_.max_gpu_entries > 0) {
      const size_t rec_pool_bytes =
          static_cast<size_t>(cfg_.max_gpu_entries) * stg->rec_slot_bytes;
      EDGENG_TRY(
          stg->rec_pool_arena.init(rp.device_id, rec_pool_bytes + 1024 * 1024));
      stg->rec_pool_base = stg->rec_pool_arena.alloc<uint8_t>(rec_pool_bytes);
      if (!stg->rec_pool_base)
        return Status::oom("PrefixCache GPU recurrent pool OOM");
      gpu_snap_bytes += rec_pool_bytes;
    }

    size_t host_bytes = 0;
    if (cfg_.max_host_entries > 0) {
      const size_t hrec_bytes =
          static_cast<size_t>(cfg_.max_host_entries) * stg->rec_slot_bytes;
      EDGENG_TRY(
          stg->host_rec_pool_base.allocate(hrec_bytes, cudaHostAllocDefault));
      host_bytes += hrec_bytes;
    }
    if (cfg_.max_host_kv_pages > 0) {
      // Layer-major mapped UVA Host KV Pool: `[layer][host_page]`.
      const size_t hkv_bytes =
          static_cast<size_t>(cfg_.max_host_kv_pages) * full_kv_page_bytes;
      EDGENG_TRY(
          stg->host_kv_pool.allocate_for_device(rp.device_id, hkv_bytes));
      host_bytes += hkv_bytes;

      const size_t stage_bytes =
          static_cast<size_t>(kLayerStagePages) * tbl.layer_page_size;
      EDGENG_TRY(stg->d_stage_d2h.allocate(rp.device_id, stage_bytes));
      EDGENG_TRY(stg->d_stage_h2d.allocate(rp.device_id, stage_bytes));
      gpu_snap_bytes += 2 * stage_bytes;

      const size_t d2h_desc_bytes =
          static_cast<size_t>(kMaxD2hDescPages) * sizeof(int32_t);
      for (int i = 0; i < kD2hEvtRing; ++i) {
        EDGENG_TRY(
            stg->d_d2h_gpu_ids[i].allocate(rp.device_id, kMaxD2hDescPages));
        EDGENG_TRY(
            stg->d_d2h_host_ids[i].allocate(rp.device_id, kMaxD2hDescPages));
        EDGENG_TRY(stg->h_d2h_gpu_ids[i].allocate(kMaxD2hDescPages,
                                                  cudaHostAllocDefault));
        EDGENG_TRY(stg->h_d2h_host_ids[i].allocate(kMaxD2hDescPages,
                                                   cudaHostAllocDefault));
      }

      stg->h2d_desc_cap = std::max(cfg_.total_gpu_kv_pages, 4096);
      const size_t h2d_desc_bytes =
          static_cast<size_t>(stg->h2d_desc_cap) * sizeof(int32_t);
      EDGENG_TRY(stg->d_h2d_gpu_ids.allocate(
          rp.device_id, static_cast<size_t>(stg->h2d_desc_cap)));
      EDGENG_TRY(stg->d_h2d_host_ids.allocate(
          rp.device_id, static_cast<size_t>(stg->h2d_desc_cap)));
      EDGENG_TRY(stg->h_h2d_gpu_ids.allocate(
          static_cast<size_t>(stg->h2d_desc_cap), cudaHostAllocDefault));
      EDGENG_TRY(stg->h_h2d_host_ids.allocate(
          static_cast<size_t>(stg->h2d_desc_cap), cudaHostAllocDefault));
      gpu_snap_bytes += 2 * kD2hEvtRing * d2h_desc_bytes + 2 * h2d_desc_bytes;
    }

    stg->total_gpu_snapshot_bytes = gpu_snap_bytes;
    stg->total_host_bytes = host_bytes;
    impl_->ranks[r] = std::move(stg);
  }

  impl_->has_gpu_k_comp_mirror =
      (cfg_.max_host_kv_pages > 0 && !impl_->ranks.empty() &&
       impl_->ranks[0]->slot_tbls[0].host_comp_pages >= cfg_.max_host_kv_pages);

  // Initialize unified GPU physical page free stack (ascending pop: 0, 1, ...).
  impl_->gpu_pages.resize(static_cast<size_t>(cfg_.total_gpu_kv_pages));
  impl_->free_gpu_pages.reserve(static_cast<size_t>(cfg_.total_gpu_kv_pages));
  for (int32_t p = cfg_.total_gpu_kv_pages - 1; p >= 0; --p) {
    impl_->free_gpu_pages.push_back(p);
  }

  // Initialize Tier-2 Host KV page free stack (ascending pop -> contiguous DMA
  // runs!).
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

int32_t Qwen4PrefixCache::available_host_kv_pages() const {
  if (!initialized_ || cfg_.max_host_kv_pages <= 0)
    return 0;
  int32_t evictable = 0;
  for (int32_t hp : impl_->host_lru) {
    if (impl_->host_pages[static_cast<size_t>(hp)].pin_count == 0)
      ++evictable;
  }
  return static_cast<int32_t>(impl_->free_host_pages.size()) + evictable;
}

const uint8_t *
Qwen4PrefixCache::host_kv_uva_layer_ptr(int rank, int32_t attn_layer) const {
  if (!initialized_ || rank < 0 || rank >= impl_->world_size)
    return nullptr;
  const auto &rs = *impl_->ranks[static_cast<size_t>(rank)];
  if (!rs.host_kv_pool || attn_layer < 0 ||
      attn_layer >= rs.slot_tbls[0].num_attn_layers) {
    return nullptr;
  }
  const size_t layer_off = static_cast<size_t>(attn_layer) *
                           static_cast<size_t>(rs.max_host_kv_pages) *
                           rs.layer_page_size;
  return rs.host_kv_pool.device_data() + layer_off;
}

size_t Qwen4PrefixCache::host_layer_page_bytes(int rank) const {
  if (!initialized_ || rank < 0 || rank >= impl_->world_size)
    return 0;
  return impl_->ranks[static_cast<size_t>(rank)]->layer_page_size;
}

Status Qwen4PrefixCache::allocate_pages(int32_t count,
                                        std::vector<int32_t> &phys_out) {
  if (!initialized_)
    return Status::error(-1, "Unified KV pool not initialized");
  return impl_->allocate_pages_internal(count, phys_out);
}

Status Qwen4PrefixCache::begin_offload_active_pages_async(
    const std::vector<int32_t> &gpu_phys_in,
    const std::vector<cudaStream_t> &rank_compute_streams,
    std::vector<int32_t> &host_neg_pages_out, uint64_t &offload_epoch_out) {
  host_neg_pages_out.clear();
  offload_epoch_out = 0;
  if (!initialized_)
    return Status::error(-1, "Unified KV pool not initialized");
  if (gpu_phys_in.empty())
    return Status::ok();
  if (cfg_.max_host_kv_pages <= 0) {
    return Status::oom("Host KV pool disabled; cannot offload active pages");
  }
  if (static_cast<int>(rank_compute_streams.size()) < impl_->world_size) {
    return Status::invalid_arg(
        "begin_offload_active_pages_async requires one compute stream per "
        "rank");
  }

  const size_t N = gpu_phys_in.size();
  std::vector<int32_t> assigned_hp(N, -1);
  std::vector<int32_t> newly_allocated_hp;
  std::vector<int32_t> reused_hp;
  std::vector<int32_t> to_gpu;
  std::vector<int32_t> to_host;
  newly_allocated_hp.reserve(N);
  to_gpu.reserve(N);
  to_host.reserve(N);
  uint64_t reuse_wait_ep = 0;

  auto rollback = [&]() {
    for (int32_t hp : reused_hp) {
      auto &h = impl_->host_pages[static_cast<size_t>(hp)];
      if (h.pin_count > 0)
        --h.pin_count;
    }
    for (int32_t hp : newly_allocated_hp) {
      auto &h = impl_->host_pages[static_cast<size_t>(hp)];
      if (h.valid) {
        impl_->host_hash_to_page.erase(h.page_hash);
        h.valid = false;
      }
      if (h.in_lru) {
        impl_->host_lru.erase(h.lru_it);
        h.in_lru = false;
      }
      h.pin_count = 0;
      h.page_hash = 0;
      impl_->free_host_pages.push_back(hp);
    }
  };

  for (size_t i = 0; i < N; ++i) {
    const int32_t gp = gpu_phys_in[i];
    if (gp < 0 || gp >= static_cast<int32_t>(impl_->gpu_pages.size())) {
      rollback();
      return Status::invalid_arg("Invalid GPU physical page in offload");
    }
    const auto &grec = impl_->gpu_pages[static_cast<size_t>(gp)];
    if (grec.in_hash) {
      auto hit = impl_->host_hash_to_page.find(grec.page_hash);
      if (hit != impl_->host_hash_to_page.end()) {
        const int32_t hp = hit->second;
        auto &h = impl_->host_pages[static_cast<size_t>(hp)];
        ++h.pin_count;
        if (h.d2h_epoch > reuse_wait_ep)
          reuse_wait_ep = h.d2h_epoch;
        impl_->touch_host_page_lru(hp);
        assigned_hp[i] = hp;
        reused_hp.push_back(hp);
        continue;
      }
    }
    const int32_t hp = impl_->acquire_host_kv_slot();
    if (hp < 0) {
      rollback();
      return Status::oom("Host KV pool exhausted during active page offload");
    }
    auto &h = impl_->host_pages[static_cast<size_t>(hp)];
    h.pin_count = 1;
    if (grec.in_hash) {
      // Preserve prefix-cache identity so reclaiming `gp` from gpu_evict_lru is
      // an O(1) zero-copy eviction instead of a duplicate D2H spill.
      h.valid = true;
      h.page_hash = grec.page_hash;
      impl_->host_hash_to_page[h.page_hash] = hp;
      impl_->touch_host_page_lru(hp);
    } else {
      h.valid = false;
      h.in_lru = false;
      h.page_hash = 0;
    }
    assigned_hp[i] = hp;
    newly_allocated_hp.push_back(hp);
    to_gpu.push_back(gp);
    to_host.push_back(hp);
  }

  uint64_t final_ep = reuse_wait_ep;

  // Parallel dual-GPU D2H copy + GPU k_comp mirroring on `d2h_stream`, ordered
  // after `rank_compute_streams` via hardware event (0 compute stall!).
  if (!to_gpu.empty()) {
    for (int r = 0; r < impl_->world_size; ++r) {
      auto &rs = *impl_->ranks[static_cast<size_t>(r)];
      CudaDeviceGuard guard(rs.device_id);
      EDGENG_CUDA_CHECK(
          cudaEventRecord(rs.save_ready_evt.get(), rank_compute_streams[r]));
      EDGENG_CUDA_CHECK(
          cudaStreamWaitEvent(rs.d2h_stream.get(), rs.save_ready_evt.get(), 0));
    }

    for (size_t base = 0; base < to_gpu.size(); base += kMaxD2hDescPages) {
      const size_t cnt =
          std::min<size_t>(kMaxD2hDescPages, to_gpu.size() - base);
      std::vector<int32_t> batch_h(to_host.begin() + base,
                                   to_host.begin() + base + cnt);
      std::vector<int32_t> batch_g(to_gpu.begin() + base,
                                   to_gpu.begin() + base + cnt);
      std::vector<XferRun> runs;
      build_xfer_runs(batch_h, batch_g, runs);

      int32_t rslot = 0;
      const uint64_t ep = impl_->acquire_d2h_ring_epoch(rslot);
      final_ep = std::max(final_ep, ep);
      const size_t desc_bytes = cnt * sizeof(int32_t);

      for (int r = 0; r < impl_->world_size; ++r) {
        auto &rs = *impl_->ranks[static_cast<size_t>(r)];
        CudaDeviceGuard guard(rs.device_id);
        std::memcpy(rs.h_d2h_host_ids[rslot].data(), batch_h.data(),
                    desc_bytes);
        std::memcpy(rs.h_d2h_gpu_ids[rslot].data(), batch_g.data(), desc_bytes);
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(
            rs.d_d2h_host_ids[rslot].data(), rs.h_d2h_host_ids[rslot].data(),
            desc_bytes, cudaMemcpyHostToDevice, rs.d2h_stream.get()));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(
            rs.d_d2h_gpu_ids[rslot].data(), rs.h_d2h_gpu_ids[rslot].data(),
            desc_bytes, cudaMemcpyHostToDevice, rs.d2h_stream.get()));
        const int32_t n_layers = rs.slot_tbls[0].num_attn_layers;
        for (int32_t l = 0; l < n_layers; ++l) {
          EDGENG_TRY(enqueue_layer_xfer<true>(
              rs, l, runs, rs.d_d2h_host_ids[rslot].data(),
              rs.d_d2h_gpu_ids[rslot].data(), rs.d2h_stream.get()));
        }
        EDGENG_CUDA_CHECK(
            cudaEventRecord(rs.d2h_evts[rslot].get(), rs.d2h_stream.get()));
        rs.d2h_evt_epochs[rslot] = ep;
      }
      for (size_t k = 0; k < cnt; ++k) {
        impl_->host_pages[static_cast<size_t>(batch_h[k])].d2h_epoch = ep;
        impl_->gpu_pages[static_cast<size_t>(batch_g[k])].d2h_epoch = ep;
      }
    }
    impl_->stats.active_offload_pages += to_gpu.size();
  }

  impl_->active_host_pages_count += static_cast<int32_t>(N);
  offload_epoch_out = final_ep;
  host_neg_pages_out.resize(N);
  for (size_t i = 0; i < N; ++i) {
    host_neg_pages_out[i] = -(assigned_hp[i] + 1);
  }
  return Status::ok();
}

bool Qwen4PrefixCache::is_offload_epoch_ready(uint64_t epoch) const {
  if (!initialized_ || epoch == 0 || epoch <= impl_->completed_d2h_epoch)
    return true;
  const int32_t rslot = static_cast<int32_t>(epoch % kD2hEvtRing);
  for (int r = 0; r < impl_->world_size; ++r) {
    const auto &rs = *impl_->ranks[static_cast<size_t>(r)];
    if (rs.d2h_evt_epochs[rslot] >= epoch) {
      CudaDeviceGuard guard(rs.device_id);
      const cudaError_t err = cudaEventQuery(rs.d2h_evts[rslot].get());
      if (err == cudaErrorNotReady)
        return false;
    }
  }
  if (epoch > impl_->completed_d2h_epoch)
    impl_->completed_d2h_epoch = epoch;
  return true;
}

Status Qwen4PrefixCache::wait_offload_epoch(
    uint64_t epoch, const std::vector<cudaStream_t> *rank_compute_streams) {
  if (!initialized_ || epoch == 0 || epoch <= impl_->completed_d2h_epoch)
    return Status::ok();
  if (rank_compute_streams != nullptr) {
    if (static_cast<int>(rank_compute_streams->size()) < impl_->world_size) {
      return Status::invalid_arg(
          "wait_offload_epoch requires one compute stream per rank");
    }
    const int32_t rslot = static_cast<int32_t>(epoch % kD2hEvtRing);
    for (int r = 0; r < impl_->world_size; ++r) {
      auto &rs = *impl_->ranks[static_cast<size_t>(r)];
      if (rs.d2h_evt_epochs[rslot] >= epoch) {
        CudaDeviceGuard guard(rs.device_id);
        EDGENG_CUDA_CHECK(
            cudaStreamWaitEvent((*rank_compute_streams)[static_cast<size_t>(r)],
                                rs.d2h_evts[rslot].get(), 0));
      }
    }
  } else {
    impl_->wait_d2h_epoch_host(epoch);
  }
  return Status::ok();
}

void Qwen4PrefixCache::complete_offload_active_pages(
    const std::vector<int32_t> &gpu_phys_in) {
  if (!initialized_ || gpu_phys_in.empty())
    return;
  impl_->release_pages_internal(gpu_phys_in);
}

void Qwen4PrefixCache::cancel_offload_active_pages(
    uint64_t epoch, const std::vector<int32_t> &host_neg_pages) {
  if (!initialized_)
    return;
  if (epoch > 0) {
    impl_->wait_d2h_epoch_host(epoch);
  }
  if (!host_neg_pages.empty()) {
    impl_->release_pages_internal(host_neg_pages);
  }
}

Status Qwen4PrefixCache::offload_active_pages(
    const std::vector<int32_t> &gpu_phys_in,
    const std::vector<cudaStream_t> &rank_compute_streams,
    std::vector<int32_t> &host_neg_pages_out) {
  uint64_t ep = 0;
  EDGENG_TRY(begin_offload_active_pages_async(gpu_phys_in, rank_compute_streams,
                                              host_neg_pages_out, ep));
  if (ep > 0) {
    EDGENG_TRY(wait_offload_epoch(ep, &rank_compute_streams));
  }
  complete_offload_active_pages(gpu_phys_in);
  return Status::ok();
}

Status Qwen4PrefixCache::begin_promote_host_pages_async(
    const std::vector<int32_t> &host_neg_pages_in,
    std::vector<int32_t> &gpu_phys_out) {
  gpu_phys_out.clear();
  if (!initialized_)
    return Status::error(-1, "Unified KV pool not initialized");
  if (host_neg_pages_in.empty())
    return Status::ok();
  if (impl_->pending_restore.active || impl_->active_bg_promote) {
    return Status::error(-1, "h2d_stream busy with active transfer");
  }

  const size_t N = host_neg_pages_in.size();
  gpu_phys_out.assign(N, -1);
  std::vector<int32_t> pinned_reuse_gpu;
  std::vector<size_t> need_h2d_idx;
  std::vector<int32_t> need_h2d_hp;
  std::unordered_map<int32_t, size_t> unique_hp_to_batch;
  std::vector<std::pair<size_t, size_t>> dup_out_to_batch;
  need_h2d_idx.reserve(N);
  need_h2d_hp.reserve(N);
  uint64_t wait_d2h_ep = 0;

  for (size_t i = 0; i < N; ++i) {
    const int32_t neg = host_neg_pages_in[i];
    if (neg >= 0) {
      impl_->release_pages_internal(pinned_reuse_gpu);
      gpu_phys_out.clear();
      return Status::invalid_arg(
          "begin_promote_host_pages_async expects negative host page IDs");
    }
    const int32_t hp = -(neg + 1);
    if (hp < 0 || hp >= static_cast<int32_t>(impl_->host_pages.size())) {
      impl_->release_pages_internal(pinned_reuse_gpu);
      gpu_phys_out.clear();
      return Status::invalid_arg("Out-of-range host page ID in promote");
    }
    const auto &h = impl_->host_pages[static_cast<size_t>(hp)];
    if (h.valid) {
      auto git = impl_->gpu_hash_to_page.find(h.page_hash);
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
        gpu_phys_out[i] = p;
        pinned_reuse_gpu.push_back(p);
        continue;
      }
    }
    auto dit = unique_hp_to_batch.find(hp);
    if (dit != unique_hp_to_batch.end()) {
      dup_out_to_batch.emplace_back(i, dit->second);
      continue;
    }
    if (h.d2h_epoch > wait_d2h_ep)
      wait_d2h_ep = h.d2h_epoch;
    unique_hp_to_batch.emplace(hp, need_h2d_hp.size());
    need_h2d_idx.push_back(i);
    need_h2d_hp.push_back(hp);
  }

  if (!need_h2d_hp.empty()) {
    if (static_cast<int32_t>(need_h2d_hp.size()) >
        impl_->ranks[0]->h2d_desc_cap) {
      impl_->release_pages_internal(pinned_reuse_gpu);
      gpu_phys_out.clear();
      return Status::invalid_arg("Promote batch exceeds h2d_desc_cap");
    }
    std::vector<int32_t> alloc_phys;
    auto ast = impl_->allocate_pages_internal(
        static_cast<int32_t>(need_h2d_hp.size()), alloc_phys);
    if (!ast.is_ok()) {
      impl_->release_pages_internal(pinned_reuse_gpu);
      gpu_phys_out.clear();
      return ast;
    }
    for (size_t k = 0; k < need_h2d_hp.size(); ++k) {
      const int32_t hp = need_h2d_hp[k];
      const int32_t gp = alloc_phys[k];
      const auto &h = impl_->host_pages[static_cast<size_t>(hp)];
      if (h.valid && impl_->gpu_hash_to_page.find(h.page_hash) ==
                         impl_->gpu_hash_to_page.end()) {
        auto &rec = impl_->gpu_pages[static_cast<size_t>(gp)];
        rec.in_hash = true;
        rec.page_hash = h.page_hash;
        impl_->gpu_hash_to_page[h.page_hash] = gp;
      }
      gpu_phys_out[need_h2d_idx[k]] = gp;
    }
    for (const auto &dup : dup_out_to_batch) {
      const int32_t gp = alloc_phys[dup.second];
      auto &rec = impl_->gpu_pages[static_cast<size_t>(gp)];
      ++rec.active_ref;
      gpu_phys_out[dup.first] = gp;
    }

    std::vector<int32_t> sorted_h = need_h2d_hp;
    std::vector<int32_t> sorted_g = alloc_phys;
    std::vector<XferRun> runs;
    build_xfer_runs(sorted_h, sorted_g, runs);
    const size_t dbytes = sorted_h.size() * sizeof(int32_t);

    for (int r = 0; r < impl_->world_size; ++r) {
      auto &rs = *impl_->ranks[static_cast<size_t>(r)];
      CudaDeviceGuard guard(rs.device_id);
      cudaStream_t hs = rs.h2d_stream.get();
      impl_->wait_d2h_epoch_on_h2d_stream(rs, wait_d2h_ep);
      std::memcpy(rs.h_h2d_host_ids.data(), sorted_h.data(), dbytes);
      std::memcpy(rs.h_h2d_gpu_ids.data(), sorted_g.data(), dbytes);
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rs.d_h2d_host_ids.data(),
                                        rs.h_h2d_host_ids.data(), dbytes,
                                        cudaMemcpyHostToDevice, hs));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rs.d_h2d_gpu_ids.data(),
                                        rs.h_h2d_gpu_ids.data(), dbytes,
                                        cudaMemcpyHostToDevice, hs));
      const int32_t n_layers = rs.slot_tbls[0].num_attn_layers;
      for (int32_t l = 0; l < n_layers; ++l) {
        EDGENG_TRY(enqueue_layer_xfer<false>(rs, l, runs,
                                             rs.d_h2d_host_ids.data(),
                                             rs.d_h2d_gpu_ids.data(), hs));
      }
      EDGENG_CUDA_CHECK(cudaEventRecord(rs.h2d_all_done_evt.get(), hs));
    }
    impl_->active_bg_promote = true;
    impl_->stats.sparse_promote_pages += need_h2d_hp.size();
  }
  return Status::ok();
}

bool Qwen4PrefixCache::is_promote_ready() const {
  if (!initialized_ || !impl_->active_bg_promote)
    return true;
  for (int r = 0; r < impl_->world_size; ++r) {
    const auto &rs = *impl_->ranks[static_cast<size_t>(r)];
    CudaDeviceGuard guard(rs.device_id);
    if (cudaEventQuery(rs.h2d_all_done_evt.get()) == cudaErrorNotReady)
      return false;
  }
  return true;
}

Status Qwen4PrefixCache::wait_promote_done(
    const std::vector<cudaStream_t> *rank_compute_streams) {
  if (!initialized_ || !impl_->active_bg_promote)
    return Status::ok();
  if (rank_compute_streams != nullptr) {
    if (static_cast<int>(rank_compute_streams->size()) < impl_->world_size) {
      return Status::invalid_arg(
          "wait_promote_done requires one compute stream per rank");
    }
    for (int r = 0; r < impl_->world_size; ++r) {
      auto &rs = *impl_->ranks[static_cast<size_t>(r)];
      CudaDeviceGuard guard(rs.device_id);
      EDGENG_CUDA_CHECK(
          cudaStreamWaitEvent((*rank_compute_streams)[static_cast<size_t>(r)],
                              rs.h2d_all_done_evt.get(), 0));
    }
  } else {
    for (int r = 0; r < impl_->world_size; ++r) {
      auto &rs = *impl_->ranks[static_cast<size_t>(r)];
      CudaDeviceGuard guard(rs.device_id);
      if (cudaEventQuery(rs.h2d_all_done_evt.get()) == cudaErrorNotReady) {
        EDGENG_CUDA_CHECK(cudaEventSynchronize(rs.h2d_all_done_evt.get()));
      }
    }
  }
  return Status::ok();
}

void Qwen4PrefixCache::complete_promote_host_pages(
    const std::vector<int32_t> &host_neg_pages_in) {
  if (!initialized_)
    return;
  impl_->active_bg_promote = false;
  if (!host_neg_pages_in.empty()) {
    impl_->release_pages_internal(host_neg_pages_in);
  }
}

void Qwen4PrefixCache::cancel_promote_host_pages(
    const std::vector<int32_t> &gpu_phys_in) {
  if (!initialized_)
    return;
  (void)wait_promote_done(nullptr);
  impl_->active_bg_promote = false;
  if (!gpu_phys_in.empty()) {
    impl_->release_pages_internal(gpu_phys_in);
  }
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
                                 int32_t &tail_phys_page_out,
                                 const PrefixLookupOptions &opts) {
  PrefixMatchResult res;
  pinned_full_pages_out.clear();
  tail_phys_page_out = -1;
  if (!prefix_caching_enabled() || num_tokens <= cfg_.min_prefix_tokens ||
      impl_->active_lengths.empty()) {
    return res;
  }
  // Ensure any prior deferred async restore has finalized before overwriting
  // pending_restore descriptor state.
  if (impl_->pending_restore.active) {
    (void)finalize_async_restore(impl_->pending_restore.entry_id);
  }
  impl_->stats.lookups += 1;

  std::vector<uint64_t> hashes;
  compute_prefix_hashes(tokens, num_tokens, img_sigs, hashes);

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

    const int32_t non_overlap_avail = available_gpu_pages() - gpu_evict_overlap;
    const int32_t suffix_tokens = num_tokens - len;
    const int32_t max_full_promote_pages = static_cast<int32_t>(
        static_cast<float>(cfg_.total_gpu_kv_pages) *
        std::clamp(opts.max_promote_pool_fraction, 0.0f, 1.0f));
    const bool adaptive_direct_trigger =
        opts.enable_adaptive_direct_uva && host_only_count > 0 &&
        impl_->has_gpu_k_comp_mirror &&
        (host_only_count > max_full_promote_pages ||
         (host_only_count > 256 &&
          suffix_tokens < opts.min_suffix_for_full_promote));
    const bool use_direct_uva_mode =
        (host_only_count > 0 && impl_->has_gpu_k_comp_mirror &&
         (opts.force_direct_uva || non_overlap_avail < host_only_count + 1 ||
          adaptive_direct_trigger));
    if (use_direct_uva_mode) {
      if (non_overlap_avail < 1)
        continue;
    } else if (non_overlap_avail < host_only_count + 1) {
      continue;
    }

    // Phase A: Pin all GPU-resident pages & Host-resident pages FIRST so
    // allocating GPU pages cannot evict anything belonging to this hit!
    const size_t n_full = entry.page_hashes.size();
    std::vector<int32_t> resolved_phys(n_full, -1);
    std::vector<size_t> missing_indices;
    std::vector<int32_t> pinned_host_ids;
    std::vector<int32_t> pinned_gpu_so_far;
    missing_indices.reserve(static_cast<size_t>(host_only_count));
    pinned_host_ids.reserve(static_cast<size_t>(host_only_count));
    pinned_gpu_so_far.reserve(n_full + 1);
    uint64_t wait_d2h_ep = 0;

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
        auto &hrec = impl_->host_pages[static_cast<size_t>(hp)];
        hrec.pin_count += 1;
        if (hrec.d2h_epoch > wait_d2h_ep)
          wait_d2h_ep = hrec.d2h_epoch;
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

    // Phase B: Reserve GPU GDN snapshot slot if recurrent state is on Host.
    const bool rec_on_host =
        (entry.gpu_rec_slot < 0 && entry.host_rec_slot >= 0);
    int32_t acquired_gpu_rec = -1;
    const int32_t src_host_rec = entry.host_rec_slot;
    if (rec_on_host) {
      acquired_gpu_rec = impl_->acquire_gpu_rec_slot(entry.id);
      if (acquired_gpu_rec < 0) {
        rollback_pins();
        return PrefixMatchResult{};
      }
      if (entry.rec_d2h_epoch > wait_d2h_ep)
        wait_d2h_ep = entry.rec_d2h_epoch;
      // Keep `entry.host_rec_slot` intact as a clean immutable Host shadow copy
      // so future GPU demotions require 0 D2H transfer!
      entry.gpu_rec_slot = acquired_gpu_rec;
    }

    // Phase C: Partition Host-only pages into:
    //   - `promote_indices` / `promote_host_ids`: promoted H2D to GPU HBM
    //   - `direct_indices` / `direct_host_ids`: bound directly as `-(hp + 1)`
    // Under adaptive Direct-UVA, promote trailing local window + leading sink
    // pages up to available headroom and keep cold middle pages in Host UVA.
    std::vector<size_t> promote_indices;
    std::vector<int32_t> promote_host_ids;
    std::vector<size_t> direct_indices;
    std::vector<int32_t> direct_host_ids;
    if (!missing_indices.empty()) {
      if (!use_direct_uva_mode) {
        promote_indices = missing_indices;
        promote_host_ids = pinned_host_ids;
      } else if (opts.force_direct_uva) {
        direct_indices = missing_indices;
        direct_host_ids = pinned_host_ids;
      } else {
        const int32_t keep_sink = std::max(0, opts.keep_sink_pages);
        const int32_t keep_tail = std::max(0, opts.keep_hot_tail_pages);
        const int32_t promote_cap =
            std::min(std::max(0, non_overlap_avail - 1), keep_sink + keep_tail);
        std::vector<uint8_t> want_promote(missing_indices.size(), 0);
        int32_t picked = 0;
        // Priority 1: trailing local hot window (newest context).
        for (size_t rk = missing_indices.size(); rk > 0 && picked < promote_cap;
             --rk) {
          const size_t k = rk - 1;
          const size_t idx = missing_indices[k];
          if (keep_tail > 0 && idx + static_cast<size_t>(keep_tail) >= n_full) {
            want_promote[k] = 1;
            ++picked;
          }
        }
        // Priority 2: leading sink pages (attention sinks / system prompt).
        for (size_t k = 0; k < missing_indices.size() && picked < promote_cap;
             ++k) {
          if (want_promote[k])
            continue;
          const size_t idx = missing_indices[k];
          if (keep_sink > 0 && idx < static_cast<size_t>(keep_sink)) {
            want_promote[k] = 1;
            ++picked;
          }
        }
        for (size_t k = 0; k < missing_indices.size(); ++k) {
          if (want_promote[k]) {
            promote_indices.push_back(missing_indices[k]);
            promote_host_ids.push_back(pinned_host_ids[k]);
          } else {
            direct_indices.push_back(missing_indices[k]);
            direct_host_ids.push_back(pinned_host_ids[k]);
          }
        }
      }
    }

    std::vector<int32_t> alloc_phys;
    if (!promote_indices.empty()) {
      auto ast = impl_->allocate_pages_internal(
          static_cast<int32_t>(promote_indices.size()), alloc_phys);
      if (!ast.is_ok()) {
        if (rec_on_host) {
          impl_->free_gpu_rec_slots.push_back(acquired_gpu_rec);
          entry.gpu_rec_slot = -1;
        }
        rollback_pins();
        return PrefixMatchResult{};
      }
      pinned_gpu_so_far.insert(pinned_gpu_so_far.end(), alloc_phys.begin(),
                               alloc_phys.end());
      for (size_t k = 0; k < promote_indices.size(); ++k) {
        const size_t idx = promote_indices[k];
        const int32_t p = alloc_phys[k];
        const uint64_t ph = entry.page_hashes[idx];
        auto &rec = impl_->gpu_pages[static_cast<size_t>(p)];
        rec.in_hash = true;
        rec.page_hash = ph;
        impl_->gpu_hash_to_page[ph] = p;
        resolved_phys[idx] = p;
      }
    }
    if (!direct_indices.empty()) {
      for (size_t k = 0; k < direct_indices.size(); ++k) {
        resolved_phys[direct_indices[k]] = -(direct_host_ids[k] + 1);
      }
      impl_->active_host_pages_count +=
          static_cast<int32_t>(direct_host_ids.size());
    }

    // Phase D: Allocate 1 fresh private COW page for the boundary tail.
    std::vector<int32_t> tail_vec;
    if (!impl_->allocate_pages_internal(1, tail_vec).is_ok()) {
      if (!direct_host_ids.empty()) {
        impl_->active_host_pages_count =
            std::max(0, impl_->active_host_pages_count -
                            static_cast<int32_t>(direct_host_ids.size()));
      }
      if (rec_on_host) {
        impl_->free_gpu_rec_slots.push_back(acquired_gpu_rec);
        entry.gpu_rec_slot = -1;
      }
      rollback_pins();
      return PrefixMatchResult{};
    }

    const bool need_kv_h2d = !promote_host_ids.empty();
    const bool need_host_xfer = rec_on_host || need_kv_h2d;

    if (need_host_xfer && opts.defer_host_h2d) {
      // Async layer-wise path: save the H2D plan and return IMMEDIATELY!
      // `restore_rank_async()` will enqueue interleaved H2D on `h2d_stream`!
      auto &pr = impl_->pending_restore;
      pr.active = true;
      pr.entry_id = entry.id;
      pr.rec_from_host = rec_on_host;
      pr.gpu_rec_slot = entry.gpu_rec_slot;
      pr.host_rec_slot = src_host_rec;
      pr.wait_d2h_epoch = wait_d2h_ep;
      if (need_kv_h2d) {
        pr.host_src_ids = promote_host_ids;
        pr.gpu_dst_ids = alloc_phys;
        pr.pinned_host_ids = promote_host_ids;
        build_xfer_runs(pr.host_src_ids, pr.gpu_dst_ids, pr.runs);
      } else {
        pr.host_src_ids.clear();
        pr.gpu_dst_ids.clear();
        pr.pinned_host_ids.clear();
        pr.runs.clear();
      }
    } else if (need_host_xfer) {
      // Synchronous compatibility path (parallel dual-GPU async H2D + 1 wait!).
      std::vector<int32_t> sorted_h;
      std::vector<int32_t> sorted_g;
      std::vector<XferRun> runs;
      if (need_kv_h2d) {
        sorted_h = promote_host_ids;
        sorted_g = alloc_phys;
        build_xfer_runs(sorted_h, sorted_g, runs);
      }
      const int32_t n_miss = static_cast<int32_t>(sorted_h.size());
      const size_t dbytes = static_cast<size_t>(n_miss) * sizeof(int32_t);

      for (int r = 0; r < impl_->world_size; ++r) {
        auto &rs = *impl_->ranks[static_cast<size_t>(r)];
        CudaDeviceGuard guard(rs.device_id);
        impl_->wait_d2h_epoch_on_h2d_stream(rs, wait_d2h_ep);
        if (rec_on_host) {
          uint8_t *dst =
              rs.rec_pool_base +
              static_cast<size_t>(entry.gpu_rec_slot) * rs.rec_slot_bytes;
          const uint8_t *src =
              rs.host_rec_pool_base.data() +
              static_cast<size_t>(src_host_rec) * rs.rec_slot_bytes;
          (void)cudaMemcpyAsync(dst, src, rs.rec_slot_bytes,
                                cudaMemcpyHostToDevice, rs.h2d_stream.get());
        }
        if (n_miss > 0) {
          std::memcpy(rs.h_h2d_host_ids.data(), sorted_h.data(), dbytes);
          std::memcpy(rs.h_h2d_gpu_ids.data(), sorted_g.data(), dbytes);
          (void)cudaMemcpyAsync(rs.d_h2d_host_ids.data(),
                                rs.h_h2d_host_ids.data(), dbytes,
                                cudaMemcpyHostToDevice, rs.h2d_stream.get());
          (void)cudaMemcpyAsync(rs.d_h2d_gpu_ids.data(),
                                rs.h_h2d_gpu_ids.data(), dbytes,
                                cudaMemcpyHostToDevice, rs.h2d_stream.get());
          const int32_t n_layers = rs.slot_tbls[0].num_attn_layers;
          for (int32_t l = 0; l < n_layers; ++l) {
            (void)enqueue_layer_xfer<false>(
                rs, l, runs, rs.d_h2d_host_ids.data(), rs.d_h2d_gpu_ids.data(),
                rs.h2d_stream.get());
          }
        }
        (void)cudaEventRecord(rs.h2d_all_done_evt.get(), rs.h2d_stream.get());
      }
      for (int r = 0; r < impl_->world_size; ++r) {
        auto &rs = *impl_->ranks[static_cast<size_t>(r)];
        CudaDeviceGuard guard(rs.device_id);
        (void)cudaEventSynchronize(rs.h2d_all_done_evt.get());
      }
      for (int32_t hp : promote_host_ids) {
        impl_->host_pages[static_cast<size_t>(hp)].pin_count -= 1;
      }
    } else if (!direct_host_ids.empty() &&
               wait_d2h_ep > impl_->completed_d2h_epoch) {
      impl_->wait_d2h_epoch_host(wait_d2h_ep);
    }

    impl_->touch_entry_lru(entry);
    pinned_full_pages_out = std::move(resolved_phys);
    tail_phys_page_out = tail_vec[0];

    res.hit = true;
    res.from_host_tier = need_host_xfer || !direct_host_ids.empty();
    res.async_pending = (need_host_xfer && opts.defer_host_h2d);
    res.direct_uva_pages = static_cast<int32_t>(direct_host_ids.size());
    res.promoted_host_pages = static_cast<int32_t>(promote_host_ids.size());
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
  const int32_t tail_logical_page = static_cast<int32_t>(e.page_hashes.size());
  uint8_t *rec_slot = rs.rec_pool_base +
                      static_cast<size_t>(e.gpu_rec_slot) * rs.rec_slot_bytes;

  prefix_recurrent_pack_unpack_kernel<false>
      <<<tbl.num_gdn_layers + 2, 256, 0, stream>>>(tbl, rec_slot, e.num_tokens,
                                                   e.mtp_len, tail_logical_page,
                                                   tail_phys_page, rs.has_mtp);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  if (rs.dflash2_kv_bytes > 0 &&
      rs.slot_dflash2_rings[static_cast<size_t>(slot_id)] != nullptr) {
    EDGENG_CUDA_CHECK(
        cudaMemcpyAsync(rs.slot_dflash2_rings[static_cast<size_t>(slot_id)],
                        rec_slot + rs.rec_dflash2_off, rs.dflash2_kv_bytes,
                        cudaMemcpyDeviceToDevice, stream));
  }
  return Status::ok();
}

Status Qwen4PrefixCache::restore_rank_async(int rank, int32_t entry_id,
                                            int32_t tail_phys_page,
                                            cudaStream_t compute_stream,
                                            int32_t slot_id,
                                            LayerRestoreEvents &evts_out) {
  evts_out = LayerRestoreEvents{};
  if (!prefix_caching_enabled() || entry_id < 0 ||
      entry_id >= static_cast<int32_t>(impl_->entries.size())) {
    return Status::error(-1, "Invalid entry_id in restore_rank_async");
  }
  if (impl_->pending_restore.active &&
      impl_->pending_restore.entry_id == entry_id) {
    return impl_->enqueue_pending_restore_rank(rank, tail_phys_page, slot_id,
                                               evts_out);
  }
  // Pure GPU-resident hit: fast direct VRAM unpack on `compute_stream`!
  return restore_rank(rank, entry_id, tail_phys_page, compute_stream, slot_id);
}

Status Qwen4PrefixCache::finalize_async_restore(int32_t entry_id) {
  if (!initialized_ || !impl_->pending_restore.active)
    return Status::ok();
  if (entry_id >= 0 && impl_->pending_restore.entry_id != entry_id)
    return Status::ok();

  for (int r = 0; r < impl_->world_size; ++r) {
    auto &rs = *impl_->ranks[static_cast<size_t>(r)];
    CudaDeviceGuard guard(rs.device_id);
    if (cudaEventQuery(rs.h2d_all_done_evt.get()) == cudaErrorNotReady) {
      EDGENG_CUDA_CHECK(cudaEventSynchronize(rs.h2d_all_done_evt.get()));
    }
  }
  for (int32_t hp : impl_->pending_restore.pinned_host_ids) {
    impl_->host_pages[static_cast<size_t>(hp)].pin_count -= 1;
  }
  impl_->pending_restore = PendingAsyncRestore{};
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
  if (static_cast<int32_t>(slot_page_table.size()) <= full_pages ||
      slot_page_table[static_cast<size_t>(full_pages)] < 0) {
    return -1;
  }

  std::vector<uint64_t> hashes;
  compute_prefix_hashes(tokens, num_tokens, img_sigs, hashes);
  const uint64_t key_h = hashes[static_cast<size_t>(num_tokens - 1)];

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
  // Both GPU-resident pages (`>= 0`) and already-offloaded Host UVA pages
  // (`-(hp + 1) < 0`) are registered directly with zero extra D2H copy!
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
    } else if (phys < 0) {
      const int32_t hp = -(phys + 1);
      if (hp >= 0 && hp < static_cast<int32_t>(impl_->host_pages.size())) {
        if (impl_->host_hash_to_page.find(ph) ==
            impl_->host_hash_to_page.end()) {
          auto &h = impl_->host_pages[static_cast<size_t>(hp)];
          h.valid = true;
          h.page_hash = ph;
          impl_->host_hash_to_page[ph] = hp;
          impl_->touch_host_page_lru(hp);
        }
      }
    }
  }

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
  e.rec_d2h_epoch = 0;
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
  if (rs.dflash2_kv_bytes > 0 &&
      rs.slot_dflash2_rings[static_cast<size_t>(slot_id)] != nullptr) {
    EDGENG_CUDA_CHECK(
        cudaMemcpyAsync(rec_slot + rs.rec_dflash2_off,
                        rs.slot_dflash2_rings[static_cast<size_t>(slot_id)],
                        rs.dflash2_kv_bytes, cudaMemcpyDeviceToDevice, stream));
  }
  // Record stream event so proactive background D2H on `d2h_stream` waits in
  // hardware for this VRAM snapshot save without blocking the host CPU!
  EDGENG_CUDA_CHECK(cudaEventRecord(rs.save_ready_evt.get(), stream));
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
  for (uint64_t ph : e.page_hashes) {
    impl_->page_hash_to_entries[ph].push_back(entry_id);
  }
  impl_->touch_entry_lru(e);
  impl_->active_lengths.insert(e.num_tokens);
  impl_->stats.saves += 1;

  // Proactive non-blocking background D2H write-back on all ranks' `d2h_stream`
  // (overlapped with subsequent prefill/decode compute!).
  // 1. Proactively shadow GDN snapshot into Host RAM so future GPU demotions
  //    are O(1) zero-copy!
  if (cfg_.max_host_entries > 0 && e.gpu_rec_slot >= 0 && e.host_rec_slot < 0) {
    const int32_t hslot = impl_->acquire_host_rec_slot(e.id);
    if (hslot >= 0) {
      int32_t rslot = 0;
      const uint64_t ep = impl_->acquire_d2h_ring_epoch(rslot);
      bool ok = true;
      for (int r = 0; r < impl_->world_size; ++r) {
        auto &rs = *impl_->ranks[static_cast<size_t>(r)];
        CudaDeviceGuard guard(rs.device_id);
        if (rs.save_ready_evt) {
          (void)cudaStreamWaitEvent(rs.d2h_stream.get(),
                                    rs.save_ready_evt.get(), 0);
        }
        const uint8_t *src =
            rs.rec_pool_base +
            static_cast<size_t>(e.gpu_rec_slot) * rs.rec_slot_bytes;
        uint8_t *dst = rs.host_rec_pool_base.data() +
                       static_cast<size_t>(hslot) * rs.rec_slot_bytes;
        if (cudaMemcpyAsync(dst, src, rs.rec_slot_bytes, cudaMemcpyDeviceToHost,
                            rs.d2h_stream.get()) != cudaSuccess ||
            cudaEventRecord(rs.d2h_evts[rslot].get(), rs.d2h_stream.get()) !=
                cudaSuccess) {
          ok = false;
          break;
        }
        rs.d2h_evt_epochs[rslot] = ep;
      }
      if (ok) {
        e.host_rec_slot = hslot;
        e.rec_d2h_epoch = ep;
        impl_->gpu_rec_d2h_epoch[static_cast<size_t>(e.gpu_rec_slot)] = ep;
      } else {
        impl_->free_host_rec_slots.push_back(hslot);
      }
    }
  }

  // 2. Proactively shadow all newly completed full KV pages not yet on Host!
  if (cfg_.max_host_kv_pages > 0 && !e.page_hashes.empty()) {
    std::vector<int32_t> new_gpu;
    std::vector<uint64_t> new_hash;
    new_gpu.reserve(e.page_hashes.size());
    new_hash.reserve(e.page_hashes.size());
    for (uint64_t ph : e.page_hashes) {
      if (impl_->host_hash_to_page.find(ph) != impl_->host_hash_to_page.end())
        continue;
      auto git = impl_->gpu_hash_to_page.find(ph);
      if (git != impl_->gpu_hash_to_page.end()) {
        new_gpu.push_back(git->second);
        new_hash.push_back(ph);
      }
    }
    if (!new_gpu.empty()) {
      impl_->launch_d2h_pages_async(new_gpu, new_hash, /*wait_save_evt=*/true,
                                    /*sync_after=*/false,
                                    /*is_proactive=*/true);
    }
  }
}

void Qwen4PrefixCache::synchronize_async_transfers() {
  if (!initialized_)
    return;
  if (impl_->pending_restore.active) {
    (void)finalize_async_restore(impl_->pending_restore.entry_id);
  }
  impl_->active_bg_promote = false;
  impl_->sync_all_streams();
}

void Qwen4PrefixCache::clear() {
  if (!initialized_)
    return;
  synchronize_async_transfers();
  impl_->key_to_entry.clear();
  impl_->page_hash_to_entries.clear();
  impl_->entry_lru.clear();
  impl_->active_lengths.clear();
  impl_->entries.clear();
  impl_->gpu_hash_to_page.clear();
  std::fill(impl_->gpu_rec_d2h_epoch.begin(), impl_->gpu_rec_d2h_epoch.end(),
            0ULL);

  for (int32_t p : impl_->gpu_evict_lru) {
    auto &rec = impl_->gpu_pages[static_cast<size_t>(p)];
    rec.in_evict_lru = false;
    rec.in_hash = false;
    rec.page_hash = 0;
    rec.d2h_epoch = 0;
    impl_->free_gpu_pages.push_back(p);
  }
  impl_->gpu_evict_lru.clear();
  for (auto &rec : impl_->gpu_pages) {
    rec.in_hash = false;
    rec.page_hash = 0;
    rec.d2h_epoch = 0;
  }

  impl_->host_hash_to_page.clear();
  impl_->host_lru.clear();
  impl_->free_host_pages.clear();
  for (int32_t p = cfg_.max_host_kv_pages - 1; p >= 0; --p) {
    auto &h = impl_->host_pages[static_cast<size_t>(p)];
    if (h.pin_count > 0) {
      h.valid = false;
      h.in_lru = false;
      h.page_hash = 0;
    } else {
      h = HostPhysPage{};
      impl_->free_host_pages.push_back(p);
    }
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
  s.active_host_kv_pages = impl_->active_host_pages_count;
  s.used_host_kv_pages =
      std::max(0, cfg_.max_host_kv_pages -
                      static_cast<int32_t>(impl_->free_host_pages.size()));
  s.max_host_kv_pages = cfg_.max_host_kv_pages;
  s.max_host_entries = cfg_.max_host_entries;
  return s;
}

} // namespace edgeng::models::qwen4_moe
