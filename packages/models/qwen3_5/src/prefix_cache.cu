#include "edgeng/models/qwen3_5/prefix_cache.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <unordered_map>

namespace edgeng::models::qwen3_5 {

namespace {

constexpr int32_t kD2hEvtRing = 16;

uint64_t hash_prefix_key(const int32_t *tokens, int32_t n,
                         const std::vector<PrefixImageSig> &images) {
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
  };
  mix(static_cast<uint64_t>(n));
  for (int32_t i = 0; i < n; ++i) {
    mix(static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])));
  }
  for (const auto &im : images) {
    if (im.token_offset < n) {
      mix(im.image_hash);
      mix(static_cast<uint64_t>(im.token_offset));
      mix(static_cast<uint64_t>(im.num_tokens));
    }
  }
  return h;
}

bool images_match_prefix(const std::vector<PrefixImageSig> &entry_imgs,
                         const std::vector<PrefixImageSig> &query_imgs,
                         int32_t prefix_len) {
  std::vector<PrefixImageSig> q;
  for (const auto &im : query_imgs) {
    if (im.token_offset < prefix_len) {
      q.push_back(im);
    }
  }
  return entry_imgs == q;
}

} // namespace

struct Qwen35PrefixCache::Impl {
  struct GpuSnapSlot {
    // Contiguous per-rank device snapshot buffers inside rank's snap_arena:
    //   gdn_s_base:    [num_gdn_layers * hv_l * 128 * 128] FP32
    //   gdn_conv_base: [num_gdn_layers * dqkv_l * 3] BF16
    //   last_hidden:   [H] BF16
    //   tail_k/v/ks/vs: 1 page across num_kv_layers
    float *gdn_s_base = nullptr;
    __nv_bfloat16 *gdn_conv_base = nullptr;
    std::vector<float *> gdn_s;
    std::vector<__nv_bfloat16 *> gdn_conv;
    __nv_bfloat16 *last_hidden = nullptr;
    std::vector<uint8_t *> tail_k;
    std::vector<uint8_t *> tail_v;
    std::vector<uint8_t *> tail_ks;
    std::vector<uint8_t *> tail_vs;
  };

  struct RankPool {
    Qwen35PrefixRankDesc desc;
    StaticArena snap_arena;
    std::vector<GpuSnapSlot> gpu_snaps;
    std::vector<bool> slot_gdn_s_contiguous;
    std::vector<bool> slot_gdn_conv_contiguous;

    // Dedicated dual-stream async Tier-2 DMA engines + fine-grained events:
    //   d2h_stream (low priority): proactive background D2H mirror / spill
    //   h2d_stream (high priority): layer-ordered H2D restore overlapping
    //                               suffix prefill compute
    CudaStream d2h_stream;
    CudaStream h2d_stream;
    CudaEvent save_ready_evt;
    std::array<CudaEvent, kD2hEvtRing> d2h_evts;
    std::array<CudaEvent, kQwen35MaxGdnEvents> h2d_gdn_evts;
    std::array<CudaEvent, kQwen35MaxKvEvents> h2d_kv_evts;
    CudaEvent h2d_last_hidden_evt;
    CudaEvent h2d_mtp_evt;
    CudaEvent h2d_all_done_evt;
    bool h2d_in_flight = false;

    int32_t main_kv_layers = 0;
    size_t kv_layer_page_bytes = 0;
    size_t sc_layer_page_bytes = 0;
    size_t kv_layer_stride_bytes = 0;
    size_t gdn_s_layer_bytes = 0;
    size_t gdn_conv_layer_bytes = 0;
    size_t last_hidden_bytes = 0;
    size_t snap_recurrent_bytes = 0;
    size_t page_total_bytes = 0;
  };

  struct CacheEntry {
    uint64_t id = 0;
    uint64_t key_hash = 0;
    std::vector<int32_t> tokens;
    std::vector<PrefixImageSig> images;
    int32_t mtp_kv_len = 0;
    int32_t mrope_pos_delta = 0;

    bool in_gpu = false;
    int32_t gpu_snap_idx = -1;
    // Interior full physical GPU pages [0 .. (len - 1)/16 - 1] held by refcount
    std::vector<int32_t> shared_gpu_pages;

    bool in_host = false;
    int32_t host_snap_idx = -1;
    // Host page IDs covering ALL ceil(len / 16) pages (interior + tail)
    std::vector<int32_t> host_pages;

    // Proactive background D2H state (event slot in RankPool::d2h_evts).
    bool d2h_pending = false;
    int32_t d2h_evt_slot = -1;
  };

  std::deque<RankPool> ranks;
  std::vector<int32_t> page_refcount;
  std::vector<int32_t> free_gpu_pages;

  std::vector<int32_t> free_gpu_snaps;
  std::vector<int32_t> free_host_snaps;
  std::vector<int32_t> free_host_pages;

  // Tier-2 pinned host storage (allocated once at init when enabled)
  PinnedHostBuffer<uint8_t> host_snap_slab;
  PinnedHostBuffer<uint8_t> host_kv_slab;
  size_t host_snap_stride_all_ranks = 0;
  size_t host_page_stride_all_ranks = 0;
  int32_t d2h_evt_cursor = 0;

  std::list<CacheEntry> lru_entries; // front = MRU, back = LRU
  uint64_t next_id = 1;

  uint8_t *host_snap_ptr(int32_t host_snap_idx, int32_t rank) {
    return host_snap_slab.data() +
           static_cast<size_t>(host_snap_idx) * host_snap_stride_all_ranks +
           static_cast<size_t>(rank) * ranks[rank].snap_recurrent_bytes;
  }

  uint8_t *host_page_ptr(int32_t host_page_idx, int32_t rank) {
    return host_kv_slab.data() +
           static_cast<size_t>(host_page_idx) * host_page_stride_all_ranks +
           static_cast<size_t>(rank) * ranks[rank].page_total_bytes;
  }

  void wait_entry_d2h(CacheEntry &e) {
    if (!e.d2h_pending || e.d2h_evt_slot < 0)
      return;
    for (auto &rp : ranks) {
      CudaDeviceGuard guard(rp.desc.device_id);
      if (rp.d2h_evts[static_cast<size_t>(e.d2h_evt_slot)].get() != nullptr) {
        (void)cudaEventSynchronize(
            rp.d2h_evts[static_cast<size_t>(e.d2h_evt_slot)].get());
      }
    }
    e.d2h_pending = false;
    e.d2h_evt_slot = -1;
  }

  void wait_all_h2d() {
    for (auto &rp : ranks) {
      if (!rp.h2d_in_flight)
        continue;
      CudaDeviceGuard guard(rp.desc.device_id);
      if (rp.h2d_all_done_evt.get() != nullptr) {
        (void)cudaEventSynchronize(rp.h2d_all_done_evt.get());
      }
      rp.h2d_in_flight = false;
    }
  }

  void synchronize_all_async() {
    for (auto &rp : ranks) {
      CudaDeviceGuard guard(rp.desc.device_id);
      if (rp.d2h_stream.get() != nullptr) {
        (void)cudaStreamSynchronize(rp.d2h_stream.get());
      }
      if (rp.h2d_stream.get() != nullptr) {
        (void)cudaStreamSynchronize(rp.h2d_stream.get());
      }
      rp.h2d_in_flight = false;
    }
    for (auto &e : lru_entries) {
      e.d2h_pending = false;
      e.d2h_evt_slot = -1;
    }
  }

  void inc_page_refs(const std::vector<int32_t> &pages) {
    for (int32_t p : pages) {
      if (p >= 0 && p < static_cast<int32_t>(page_refcount.size())) {
        page_refcount[static_cast<size_t>(p)]++;
      }
    }
  }

  void dec_page_refs(const std::vector<int32_t> &pages) {
    for (int32_t p : pages) {
      if (p >= 0 && p < static_cast<int32_t>(page_refcount.size())) {
        auto &rc = page_refcount[static_cast<size_t>(p)];
        if (rc > 0) {
          rc--;
          if (rc == 0) {
            free_gpu_pages.push_back(p);
          }
        }
      }
    }
  }

  void release_host_entry_resources(CacheEntry &e) {
    wait_entry_d2h(e);
    wait_all_h2d();
    if (e.host_snap_idx >= 0) {
      free_host_snaps.push_back(e.host_snap_idx);
      e.host_snap_idx = -1;
    }
    for (int32_t hp : e.host_pages) {
      free_host_pages.push_back(hp);
    }
    e.host_pages.clear();
    e.in_host = false;
  }

  void release_gpu_entry_resources(CacheEntry &e) {
    // Ensure any proactive background D2H reading gs / shared_gpu_pages has
    // completed before recycling the GPU snapshot slot or physical KV pages.
    wait_entry_d2h(e);
    if (e.gpu_snap_idx >= 0) {
      free_gpu_snaps.push_back(e.gpu_snap_idx);
      e.gpu_snap_idx = -1;
    }
    dec_page_refs(e.shared_gpu_pages);
    e.shared_gpu_pages.clear();
    e.in_gpu = false;
  }

  Status copy_gpu_page_to_host(int32_t rank, int32_t phys_p, int32_t host_p,
                               cudaStream_t stream) {
    auto &rp = ranks[static_cast<size_t>(rank)];
    uint8_t *dst = host_page_ptr(host_p, rank);
    const size_t kv_b = rp.kv_layer_page_bytes;
    const size_t sc_b = rp.sc_layer_page_bytes;
    for (int32_t l = 0; l < rp.desc.num_kv_layers; ++l) {
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(
          dst, rp.desc.k_cache[l] + static_cast<size_t>(phys_p) * kv_b, kv_b,
          cudaMemcpyDeviceToHost, stream));
      dst += kv_b;
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(
          dst, rp.desc.v_cache[l] + static_cast<size_t>(phys_p) * kv_b, kv_b,
          cudaMemcpyDeviceToHost, stream));
      dst += kv_b;
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(
          dst, rp.desc.k_scales[l] + static_cast<size_t>(phys_p) * sc_b, sc_b,
          cudaMemcpyDeviceToHost, stream));
      dst += sc_b;
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(
          dst, rp.desc.v_scales[l] + static_cast<size_t>(phys_p) * sc_b, sc_b,
          cudaMemcpyDeviceToHost, stream));
      dst += sc_b;
    }
    return Status::ok();
  }

  Status copy_host_layer_pages_to_gpu(int32_t rank,
                                      const std::vector<int32_t> &host_pages,
                                      const std::vector<int32_t> &gpu_pages,
                                      int32_t layer_l, cudaStream_t stream) {
    auto &rp = ranks[static_cast<size_t>(rank)];
    const size_t kv_b = rp.kv_layer_page_bytes;
    const size_t sc_b = rp.sc_layer_page_bytes;
    const size_t layer_off =
        static_cast<size_t>(layer_l) * rp.kv_layer_stride_bytes;
    for (size_t i = 0; i < host_pages.size(); ++i) {
      const uint8_t *src = host_page_ptr(host_pages[i], rank) + layer_off;
      const size_t gp = static_cast<size_t>(gpu_pages[i]);
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rp.desc.k_cache[layer_l] + gp * kv_b,
                                        src, kv_b, cudaMemcpyHostToDevice,
                                        stream));
      src += kv_b;
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rp.desc.v_cache[layer_l] + gp * kv_b,
                                        src, kv_b, cudaMemcpyHostToDevice,
                                        stream));
      src += kv_b;
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rp.desc.k_scales[layer_l] + gp * sc_b,
                                        src, sc_b, cudaMemcpyHostToDevice,
                                        stream));
      src += sc_b;
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rp.desc.v_scales[layer_l] + gp * sc_b,
                                        src, sc_b, cudaMemcpyHostToDevice,
                                        stream));
    }
    return Status::ok();
  }

  Status copy_gpu_snap_tail_to_host(int32_t rank, int32_t gpu_snap,
                                    int32_t host_p, cudaStream_t stream) {
    auto &rp = ranks[static_cast<size_t>(rank)];
    const auto &gs = rp.gpu_snaps[static_cast<size_t>(gpu_snap)];
    uint8_t *dst = host_page_ptr(host_p, rank);
    const size_t kv_b = rp.kv_layer_page_bytes;
    const size_t sc_b = rp.sc_layer_page_bytes;
    for (int32_t l = 0; l < rp.desc.num_kv_layers; ++l) {
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(dst, gs.tail_k[l], kv_b,
                                        cudaMemcpyDeviceToHost, stream));
      dst += kv_b;
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(dst, gs.tail_v[l], kv_b,
                                        cudaMemcpyDeviceToHost, stream));
      dst += kv_b;
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(dst, gs.tail_ks[l], sc_b,
                                        cudaMemcpyDeviceToHost, stream));
      dst += sc_b;
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(dst, gs.tail_vs[l], sc_b,
                                        cudaMemcpyDeviceToHost, stream));
      dst += sc_b;
    }
    return Status::ok();
  }

  bool reserve_host_resources(CacheEntry &target, int32_t need_pages,
                              int32_t &h_snap_out,
                              std::vector<int32_t> &h_pages_out) {
    while ((free_host_snaps.empty() ||
            static_cast<int32_t>(free_host_pages.size()) < need_pages)) {
      bool evicted_any = false;
      for (auto it = lru_entries.rbegin(); it != lru_entries.rend(); ++it) {
        if (&(*it) != &target && it->in_host && !it->in_gpu) {
          release_host_entry_resources(*it);
          lru_entries.erase(std::next(it).base());
          evicted_any = true;
          break;
        }
      }
      if (!evicted_any)
        break;
    }
    if (free_host_snaps.empty() ||
        static_cast<int32_t>(free_host_pages.size()) < need_pages) {
      return false;
    }
    h_snap_out = free_host_snaps.back();
    free_host_snaps.pop_back();
    h_pages_out.clear();
    h_pages_out.reserve(static_cast<size_t>(need_pages));
    for (int32_t i = 0; i < need_pages; ++i) {
      h_pages_out.push_back(free_host_pages.back());
      free_host_pages.pop_back();
    }
    return true;
  }

  Status enqueue_entry_d2h(CacheEntry &e,
                           const std::vector<cudaStream_t> *wait_streams,
                           bool sync_after) {
    if (!host_snap_slab || !host_kv_slab || e.in_host || !e.in_gpu ||
        e.gpu_snap_idx < 0) {
      return Status::ok();
    }
    const int32_t need_pages =
        static_cast<int32_t>(e.shared_gpu_pages.size()) + 1;
    int32_t h_snap = -1;
    std::vector<int32_t> h_pages;
    if (!reserve_host_resources(e, need_pages, h_snap, h_pages)) {
      return Status::error(-1, "Host prefix tier full");
    }

    const int32_t evt_slot = d2h_evt_cursor;
    d2h_evt_cursor = (d2h_evt_cursor + 1) % kD2hEvtRing;
    // If any older entry still references this ring event slot, synchronize it
    // before reusing the event.
    for (auto &other : lru_entries) {
      if (other.d2h_pending && other.d2h_evt_slot == evt_slot) {
        wait_entry_d2h(other);
      }
    }

    // Enqueue D2H across ALL ranks asynchronously first so GPU0 and GPU1
    // saturate their independent PCIe links simultaneously (2x bandwidth!).
    for (size_t r = 0; r < ranks.size(); ++r) {
      auto &rp = ranks[r];
      CudaDeviceGuard guard(rp.desc.device_id);
      cudaStream_t ds = rp.d2h_stream.get();
      if (wait_streams != nullptr && r < wait_streams->size()) {
        EDGENG_CUDA_CHECK(
            cudaEventRecord(rp.save_ready_evt.get(), (*wait_streams)[r]));
        EDGENG_CUDA_CHECK(cudaStreamWaitEvent(ds, rp.save_ready_evt.get(), 0));
      }

      const auto &gs = rp.gpu_snaps[static_cast<size_t>(e.gpu_snap_idx)];
      uint8_t *dst = host_snap_ptr(h_snap, static_cast<int32_t>(r));
      for (int32_t g = 0; g < rp.desc.num_gdn_layers; ++g) {
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(dst, gs.gdn_s[g],
                                          rp.gdn_s_layer_bytes,
                                          cudaMemcpyDeviceToHost, ds));
        dst += rp.gdn_s_layer_bytes;
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(dst, gs.gdn_conv[g],
                                          rp.gdn_conv_layer_bytes,
                                          cudaMemcpyDeviceToHost, ds));
        dst += rp.gdn_conv_layer_bytes;
      }
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(dst, gs.last_hidden,
                                        rp.last_hidden_bytes,
                                        cudaMemcpyDeviceToHost, ds));

      for (size_t i = 0; i < e.shared_gpu_pages.size(); ++i) {
        EDGENG_TRY(copy_gpu_page_to_host(
            static_cast<int32_t>(r), e.shared_gpu_pages[i], h_pages[i], ds));
      }
      EDGENG_TRY(copy_gpu_snap_tail_to_host(
          static_cast<int32_t>(r), e.gpu_snap_idx, h_pages.back(), ds));
      EDGENG_CUDA_CHECK(cudaEventRecord(
          rp.d2h_evts[static_cast<size_t>(evt_slot)].get(), ds));
    }

    e.in_host = true;
    e.host_snap_idx = h_snap;
    e.host_pages = std::move(h_pages);
    e.d2h_pending = true;
    e.d2h_evt_slot = evt_slot;
    if (sync_after) {
      wait_entry_d2h(e);
    }
    return Status::ok();
  }

  bool evict_one_lru_gpu_entry(bool allow_spill, uint64_t &evictions_counter) {
    for (auto it = lru_entries.rbegin(); it != lru_entries.rend(); ++it) {
      if (!it->in_gpu)
        continue;
      if (allow_spill && !it->in_host && host_snap_slab && host_kv_slab) {
        (void)enqueue_entry_d2h(*it, nullptr, /*sync_after=*/true);
      }
      release_gpu_entry_resources(*it);
      evictions_counter++;
      if (!it->in_host) {
        lru_entries.erase(std::next(it).base());
      }
      return true;
    }
    return false;
  }
};

Qwen35PrefixCache::Qwen35PrefixCache() : impl_(std::make_unique<Impl>()) {}
Qwen35PrefixCache::~Qwen35PrefixCache() {
  if (impl_) {
    impl_->synchronize_all_async();
  }
}

size_t
Qwen35PrefixCache::estimate_page_bytes_per_rank(const Qwen35PrefixRankDesc &r,
                                                int32_t page_size) {
  const size_t kv_b = static_cast<size_t>(r.attn_hkv_local) * page_size *
                      r.attn_head_dim * r.kv_elem_bytes;
  const size_t sc_b =
      static_cast<size_t>(r.attn_hkv_local) * page_size * r.kv_scale_bytes;
  return static_cast<size_t>(r.num_kv_layers) * (2 * kv_b + 2 * sc_b);
}

size_t
Qwen35PrefixCache::estimate_gpu_snapshot_bytes(const Qwen35PrefixRankDesc &r,
                                               int32_t page_size) {
  const size_t gdn_b =
      static_cast<size_t>(r.num_gdn_layers) *
      (static_cast<size_t>(r.gdn_hv_local) * 128 * 128 * sizeof(float) +
       static_cast<size_t>(r.gdn_dqkv_local) * 3 * sizeof(__nv_bfloat16));
  const size_t hid_b =
      static_cast<size_t>(r.hidden_size) * sizeof(__nv_bfloat16);
  return gdn_b + hid_b + estimate_page_bytes_per_rank(r, page_size);
}

Status Qwen35PrefixCache::init(const Qwen35PrefixCacheConfig &cfg,
                               const std::vector<Qwen35PrefixRankDesc> &ranks) {
  if (impl_) {
    impl_->synchronize_all_async();
  }
  cfg_ = cfg;
  stats_ = Qwen35PrefixCacheStats{};
  impl_->ranks.clear();
  impl_->lru_entries.clear();
  impl_->free_gpu_snaps.clear();
  impl_->free_host_snaps.clear();
  impl_->free_host_pages.clear();
  impl_->host_snap_slab.reset();
  impl_->host_kv_slab.reset();
  impl_->d2h_evt_cursor = 0;

  if (ranks.empty() || cfg_.total_gpu_kv_pages <= 0) {
    return Status::error(-1, "Invalid Qwen35PrefixCache init arguments");
  }

  impl_->page_refcount.assign(static_cast<size_t>(cfg_.total_gpu_kv_pages), 0);
  impl_->free_gpu_pages.resize(static_cast<size_t>(cfg_.total_gpu_kv_pages));
  for (int32_t p = 0; p < cfg_.total_gpu_kv_pages; ++p) {
    impl_->free_gpu_pages[static_cast<size_t>(p)] =
        cfg_.total_gpu_kv_pages - 1 - p;
  }

  const int32_t n_gpu_snaps =
      cfg_.enabled ? std::max<int32_t>(0, cfg_.max_gpu_entries) : 0;
  for (size_t r = 0; r < ranks.size(); ++r) {
    impl_->ranks.emplace_back();
    auto &rp = impl_->ranks.back();
    rp.desc = ranks[r];
    rp.main_kv_layers =
        (rp.desc.num_main_kv_layers > 0)
            ? std::min(rp.desc.num_main_kv_layers, rp.desc.num_kv_layers)
            : rp.desc.num_kv_layers;
    rp.kv_layer_page_bytes = static_cast<size_t>(rp.desc.attn_hkv_local) *
                             cfg_.page_size * rp.desc.attn_head_dim *
                             rp.desc.kv_elem_bytes;
    rp.sc_layer_page_bytes = static_cast<size_t>(rp.desc.attn_hkv_local) *
                             cfg_.page_size * rp.desc.kv_scale_bytes;
    rp.kv_layer_stride_bytes =
        2 * rp.kv_layer_page_bytes + 2 * rp.sc_layer_page_bytes;
    rp.gdn_s_layer_bytes =
        static_cast<size_t>(rp.desc.gdn_hv_local) * 128 * 128 * sizeof(float);
    rp.gdn_conv_layer_bytes =
        static_cast<size_t>(rp.desc.gdn_dqkv_local) * 3 * sizeof(__nv_bfloat16);
    rp.last_hidden_bytes =
        static_cast<size_t>(rp.desc.hidden_size) * sizeof(__nv_bfloat16);
    rp.snap_recurrent_bytes =
        static_cast<size_t>(rp.desc.num_gdn_layers) *
            (rp.gdn_s_layer_bytes + rp.gdn_conv_layer_bytes) +
        rp.last_hidden_bytes;
    rp.page_total_bytes = estimate_page_bytes_per_rank(rp.desc, cfg_.page_size);

    // Enable 2-memcpy contiguous D2D snapshot/restore only when the caller
    // explicitly guarantees single-allocation contiguity (CUDA forbids a single
    // D2D memcpy spanning two separate cudaMalloc memobjs even if adjacent).
    const size_t n_slots = rp.desc.slot_gdn_s.size();
    rp.slot_gdn_s_contiguous.assign(n_slots, false);
    rp.slot_gdn_conv_contiguous.assign(n_slots, false);
    const size_t gdn_s_elems =
        static_cast<size_t>(rp.desc.gdn_hv_local) * 128 * 128;
    const size_t gdn_conv_elems =
        static_cast<size_t>(rp.desc.gdn_dqkv_local) * 3;
    if (rp.desc.slot_gdn_contiguous) {
      for (size_t s = 0; s < n_slots; ++s) {
        bool s_ok = (rp.desc.num_gdn_layers > 0 &&
                     static_cast<int32_t>(rp.desc.slot_gdn_s[s].size()) >=
                         rp.desc.num_gdn_layers);
        bool c_ok = (rp.desc.num_gdn_layers > 0 &&
                     static_cast<int32_t>(rp.desc.slot_gdn_conv[s].size()) >=
                         rp.desc.num_gdn_layers);
        for (int32_t g = 1; g < rp.desc.num_gdn_layers; ++g) {
          if (s_ok && rp.desc.slot_gdn_s[s][g] !=
                          rp.desc.slot_gdn_s[s][0] +
                              static_cast<size_t>(g) * gdn_s_elems)
            s_ok = false;
          if (c_ok && rp.desc.slot_gdn_conv[s][g] !=
                          rp.desc.slot_gdn_conv[s][0] +
                              static_cast<size_t>(g) * gdn_conv_elems)
            c_ok = false;
        }
        rp.slot_gdn_s_contiguous[s] = s_ok;
        rp.slot_gdn_conv_contiguous[s] = c_ok;
      }
    }

    CudaDeviceGuard guard(rp.desc.device_id);
    int low_prio = 0;
    int high_prio = 0;
    EDGENG_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio));
    EDGENG_TRY(rp.d2h_stream.create_with_priority(rp.desc.device_id, low_prio));
    EDGENG_TRY(
        rp.h2d_stream.create_with_priority(rp.desc.device_id, high_prio));
    EDGENG_TRY(
        rp.save_ready_evt.create(rp.desc.device_id, cudaEventDisableTiming));
    for (int32_t i = 0; i < kD2hEvtRing; ++i) {
      EDGENG_TRY(rp.d2h_evts[static_cast<size_t>(i)].create(
          rp.desc.device_id, cudaEventDisableTiming));
    }
    const int32_t n_gdn_evt =
        std::min(rp.desc.num_gdn_layers, kQwen35MaxGdnEvents);
    for (int32_t g = 0; g < n_gdn_evt; ++g) {
      EDGENG_TRY(rp.h2d_gdn_evts[static_cast<size_t>(g)].create(
          rp.desc.device_id, cudaEventDisableTiming));
    }
    const int32_t n_kv_evt =
        std::min(rp.desc.num_kv_layers, kQwen35MaxKvEvents);
    for (int32_t l = 0; l < n_kv_evt; ++l) {
      EDGENG_TRY(rp.h2d_kv_evts[static_cast<size_t>(l)].create(
          rp.desc.device_id, cudaEventDisableTiming));
    }
    EDGENG_TRY(rp.h2d_last_hidden_evt.create(rp.desc.device_id,
                                             cudaEventDisableTiming));
    EDGENG_TRY(
        rp.h2d_mtp_evt.create(rp.desc.device_id, cudaEventDisableTiming));
    EDGENG_TRY(
        rp.h2d_all_done_evt.create(rp.desc.device_id, cudaEventDisableTiming));

    if (n_gpu_snaps > 0) {
      const size_t per_snap =
          estimate_gpu_snapshot_bytes(rp.desc, cfg_.page_size);
      const size_t arena_b =
          static_cast<size_t>(n_gpu_snaps) * per_snap + 16ULL * 1024 * 1024;
      EDGENG_TRY(rp.snap_arena.init(rp.desc.device_id, arena_b));
      rp.gpu_snaps.resize(static_cast<size_t>(n_gpu_snaps));
      for (int32_t s = 0; s < n_gpu_snaps; ++s) {
        auto &gs = rp.gpu_snaps[static_cast<size_t>(s)];
        gs.gdn_s_base = rp.snap_arena.alloc<float>(
            static_cast<size_t>(rp.desc.num_gdn_layers) * gdn_s_elems);
        gs.gdn_conv_base = rp.snap_arena.alloc<__nv_bfloat16>(
            static_cast<size_t>(rp.desc.num_gdn_layers) * gdn_conv_elems);
        gs.gdn_s.resize(static_cast<size_t>(rp.desc.num_gdn_layers));
        gs.gdn_conv.resize(static_cast<size_t>(rp.desc.num_gdn_layers));
        for (int32_t g = 0; g < rp.desc.num_gdn_layers; ++g) {
          gs.gdn_s[g] = gs.gdn_s_base + static_cast<size_t>(g) * gdn_s_elems;
          gs.gdn_conv[g] =
              gs.gdn_conv_base + static_cast<size_t>(g) * gdn_conv_elems;
        }
        gs.last_hidden =
            rp.snap_arena.alloc<__nv_bfloat16>(rp.desc.hidden_size);
        gs.tail_k.resize(static_cast<size_t>(rp.desc.num_kv_layers));
        gs.tail_v.resize(static_cast<size_t>(rp.desc.num_kv_layers));
        gs.tail_ks.resize(static_cast<size_t>(rp.desc.num_kv_layers));
        gs.tail_vs.resize(static_cast<size_t>(rp.desc.num_kv_layers));
        for (int32_t l = 0; l < rp.desc.num_kv_layers; ++l) {
          gs.tail_k[l] = rp.snap_arena.alloc<uint8_t>(rp.kv_layer_page_bytes);
          gs.tail_v[l] = rp.snap_arena.alloc<uint8_t>(rp.kv_layer_page_bytes);
          gs.tail_ks[l] = rp.snap_arena.alloc<uint8_t>(rp.sc_layer_page_bytes);
          gs.tail_vs[l] = rp.snap_arena.alloc<uint8_t>(rp.sc_layer_page_bytes);
        }
      }
      stats_.gpu_snapshot_bytes_per_rank = rp.snap_arena.used_bytes();
    }
  }

  for (int32_t s = 0; s < n_gpu_snaps; ++s) {
    impl_->free_gpu_snaps.push_back(n_gpu_snaps - 1 - s);
  }

  // Optional Tier-2 pinned host spill pool
  if (cfg_.enabled && cfg_.max_host_entries > 0 && cfg_.max_host_kv_pages > 0) {
    const size_t ws = impl_->ranks.size();
    impl_->host_snap_stride_all_ranks =
        ws * impl_->ranks[0].snap_recurrent_bytes;
    impl_->host_page_stride_all_ranks = ws * impl_->ranks[0].page_total_bytes;
    const size_t snap_bytes = static_cast<size_t>(cfg_.max_host_entries) *
                              impl_->host_snap_stride_all_ranks;
    const size_t kv_bytes = static_cast<size_t>(cfg_.max_host_kv_pages) *
                            impl_->host_page_stride_all_ranks;
    auto st1 = impl_->host_snap_slab.allocate(snap_bytes);
    auto st2 = impl_->host_kv_slab.allocate(kv_bytes);
    if (st1.is_ok() && st2.is_ok()) {
      for (int32_t s = 0; s < cfg_.max_host_entries; ++s) {
        impl_->free_host_snaps.push_back(cfg_.max_host_entries - 1 - s);
      }
      for (int32_t p = 0; p < cfg_.max_host_kv_pages; ++p) {
        impl_->free_host_pages.push_back(cfg_.max_host_kv_pages - 1 - p);
      }
      stats_.host_bytes_total = snap_bytes + kv_bytes;
    } else {
      impl_->host_snap_slab.reset();
      impl_->host_kv_slab.reset();
    }
  }

  stats_.free_gpu_pages = static_cast<int32_t>(impl_->free_gpu_pages.size());
  return Status::ok();
}

Status Qwen35PrefixCache::allocate_pages(int32_t count,
                                         std::vector<int32_t> &out_pages) {
  out_pages.clear();
  if (count <= 0)
    return Status::ok();
  while (static_cast<int32_t>(impl_->free_gpu_pages.size()) < count) {
    if (!impl_->evict_one_lru_gpu_entry(true, stats_.evictions)) {
      return Status::oom("Unified GPU KV page pool exhausted");
    }
  }
  out_pages.reserve(static_cast<size_t>(count));
  for (int32_t i = 0; i < count; ++i) {
    const int32_t p = impl_->free_gpu_pages.back();
    impl_->free_gpu_pages.pop_back();
    impl_->page_refcount[static_cast<size_t>(p)] = 1;
    out_pages.push_back(p);
  }
  stats_.free_gpu_pages = static_cast<int32_t>(impl_->free_gpu_pages.size());
  return Status::ok();
}

void Qwen35PrefixCache::release_pages(const std::vector<int32_t> &pages) {
  impl_->dec_page_refs(pages);
  stats_.free_gpu_pages = static_cast<int32_t>(impl_->free_gpu_pages.size());
}

int32_t Qwen35PrefixCache::available_pages() const {
  return static_cast<int32_t>(impl_->free_gpu_pages.size());
}

Status Qwen35PrefixCache::lookup_and_restore(
    int32_t slot_id, const int32_t *token_ids, int32_t num_tokens,
    const std::vector<PrefixImageSig> &images,
    std::vector<int32_t> &slot_page_table_out,
    const std::vector<cudaStream_t> &rank_streams, Qwen35PrefixMatch &match_out,
    std::vector<Qwen35LayerRestoreEvents> *layer_events_out) {
  match_out = Qwen35PrefixMatch{};
  slot_page_table_out.clear();
  if (layer_events_out != nullptr) {
    layer_events_out->assign(impl_->ranks.size(), Qwen35LayerRestoreEvents{});
  }
  if (!cfg_.enabled || num_tokens <= cfg_.min_prefix_tokens) {
    return Status::ok();
  }
  stats_.lookups++;

  // Find longest strict prefix match (< num_tokens so at least 1 suffix token
  // computes fresh logits). Prefer GPU over equal-length Host entries.
  auto best_it = impl_->lru_entries.end();
  int32_t best_len = 0;
  bool best_in_gpu = false;
  for (auto it = impl_->lru_entries.begin(); it != impl_->lru_entries.end();
       ++it) {
    const int32_t elen = static_cast<int32_t>(it->tokens.size());
    if (elen >= num_tokens)
      continue;
    if (!it->in_gpu && !it->in_host)
      continue;
    if (elen < best_len || (elen == best_len && (!it->in_gpu || best_in_gpu)))
      continue;
    if (std::memcmp(it->tokens.data(), token_ids,
                    static_cast<size_t>(elen) * sizeof(int32_t)) != 0) {
      continue;
    }
    if (!images_match_prefix(it->images, images, elen))
      continue;
    best_len = elen;
    best_in_gpu = it->in_gpu;
    best_it = it;
  }
  if (best_it == impl_->lru_entries.end()) {
    return Status::ok();
  }

  // Promote to MRU.
  impl_->lru_entries.splice(impl_->lru_entries.begin(), impl_->lru_entries,
                            best_it);
  auto &entry = impl_->lru_entries.front();

  if (entry.in_gpu) {
    // Tier-1 GPU Hit: zero-copy interior pages (refcount++) + 1 fresh COW tail
    // page + fast contiguous D2D recurrent state restore!
    std::vector<int32_t> tail_page_vec;
    EDGENG_TRY(allocate_pages(1, tail_page_vec));
    const int32_t tail_p = tail_page_vec[0];

    impl_->inc_page_refs(entry.shared_gpu_pages);
    slot_page_table_out = entry.shared_gpu_pages;
    slot_page_table_out.push_back(tail_p);

    for (size_t r = 0; r < impl_->ranks.size(); ++r) {
      auto &rp = impl_->ranks[r];
      CudaDeviceGuard guard(rp.desc.device_id);
      cudaStream_t s = rank_streams[r];
      const auto &gs = rp.gpu_snaps[static_cast<size_t>(entry.gpu_snap_idx)];
      if (rp.slot_gdn_s_contiguous[static_cast<size_t>(slot_id)]) {
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(
            rp.desc.slot_gdn_s[slot_id][0], gs.gdn_s_base,
            static_cast<size_t>(rp.desc.num_gdn_layers) * rp.gdn_s_layer_bytes,
            cudaMemcpyDeviceToDevice, s));
      } else {
        for (int32_t g = 0; g < rp.desc.num_gdn_layers; ++g) {
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(rp.desc.slot_gdn_s[slot_id][g],
                                            gs.gdn_s[g], rp.gdn_s_layer_bytes,
                                            cudaMemcpyDeviceToDevice, s));
        }
      }
      if (rp.slot_gdn_conv_contiguous[static_cast<size_t>(slot_id)]) {
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(rp.desc.slot_gdn_conv[slot_id][0], gs.gdn_conv_base,
                            static_cast<size_t>(rp.desc.num_gdn_layers) *
                                rp.gdn_conv_layer_bytes,
                            cudaMemcpyDeviceToDevice, s));
      } else {
        for (int32_t g = 0; g < rp.desc.num_gdn_layers; ++g) {
          EDGENG_CUDA_CHECK(cudaMemcpyAsync(
              rp.desc.slot_gdn_conv[slot_id][g], gs.gdn_conv[g],
              rp.gdn_conv_layer_bytes, cudaMemcpyDeviceToDevice, s));
        }
      }
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rp.desc.slot_last_hidden[slot_id],
                                        gs.last_hidden, rp.last_hidden_bytes,
                                        cudaMemcpyDeviceToDevice, s));
      const size_t kv_b = rp.kv_layer_page_bytes;
      const size_t sc_b = rp.sc_layer_page_bytes;
      for (int32_t l = 0; l < rp.desc.num_kv_layers; ++l) {
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(
            rp.desc.k_cache[l] + static_cast<size_t>(tail_p) * kv_b,
            gs.tail_k[l], kv_b, cudaMemcpyDeviceToDevice, s));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(
            rp.desc.v_cache[l] + static_cast<size_t>(tail_p) * kv_b,
            gs.tail_v[l], kv_b, cudaMemcpyDeviceToDevice, s));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(
            rp.desc.k_scales[l] + static_cast<size_t>(tail_p) * sc_b,
            gs.tail_ks[l], sc_b, cudaMemcpyDeviceToDevice, s));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(
            rp.desc.v_scales[l] + static_cast<size_t>(tail_p) * sc_b,
            gs.tail_vs[l], sc_b, cudaMemcpyDeviceToDevice, s));
      }
    }

    match_out.hit = true;
    match_out.from_host = false;
    match_out.matched_tokens = best_len;
    match_out.mtp_kv_len = entry.mtp_kv_len;
    match_out.mrope_pos_delta = entry.mrope_pos_delta;
    stats_.gpu_hits++;
    stats_.total_matched_tokens += static_cast<uint64_t>(best_len);
    return Status::ok();
  }

  // Tier-2 Host Hit: allocate fresh GPU pages and stream layer-ordered async
  // H2D across GPU0 || GPU1 simultaneously on per-rank high-priority
  // `h2d_stream`s!
  impl_->wait_all_h2d();
  const int32_t total_p = static_cast<int32_t>(entry.host_pages.size());
  EDGENG_TRY(allocate_pages(total_p, slot_page_table_out));

  for (size_t r = 0; r < impl_->ranks.size(); ++r) {
    auto &rp = impl_->ranks[r];
    CudaDeviceGuard guard(rp.desc.device_id);
    cudaStream_t hs = rp.h2d_stream.get();

    // Ensure any background D2H populating this host entry has finished before
    // `h2d_stream` reads it (zero host blocking!).
    if (entry.d2h_pending && entry.d2h_evt_slot >= 0) {
      EDGENG_CUDA_CHECK(cudaStreamWaitEvent(
          hs, rp.d2h_evts[static_cast<size_t>(entry.d2h_evt_slot)].get(), 0));
    }

    const uint8_t *snap_base =
        impl_->host_snap_ptr(entry.host_snap_idx, static_cast<int32_t>(r));
    const size_t gdn_pair_bytes =
        rp.gdn_s_layer_bytes + rp.gdn_conv_layer_bytes;
    const int32_t num_gdn = rp.desc.num_gdn_layers;
    const int32_t main_kv = rp.main_kv_layers;
    const int32_t gdn_per_blk =
        (main_kv > 0) ? std::max<int32_t>(1, num_gdn / main_kv) : num_gdn;

    int32_t g_cur = 0;
    for (int32_t blk = 0; blk < main_kv; ++blk) {
      const int32_t g_end = std::min(num_gdn, g_cur + gdn_per_blk);
      for (; g_cur < g_end; ++g_cur) {
        const uint8_t *src =
            snap_base + static_cast<size_t>(g_cur) * gdn_pair_bytes;
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(rp.desc.slot_gdn_s[slot_id][g_cur],
                                          src, rp.gdn_s_layer_bytes,
                                          cudaMemcpyHostToDevice, hs));
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(
            rp.desc.slot_gdn_conv[slot_id][g_cur], src + rp.gdn_s_layer_bytes,
            rp.gdn_conv_layer_bytes, cudaMemcpyHostToDevice, hs));
        if (g_cur < kQwen35MaxGdnEvents) {
          EDGENG_CUDA_CHECK(cudaEventRecord(
              rp.h2d_gdn_evts[static_cast<size_t>(g_cur)].get(), hs));
        }
      }
      EDGENG_TRY(impl_->copy_host_layer_pages_to_gpu(
          static_cast<int32_t>(r), entry.host_pages, slot_page_table_out, blk,
          hs));
      if (blk < kQwen35MaxKvEvents) {
        EDGENG_CUDA_CHECK(cudaEventRecord(
            rp.h2d_kv_evts[static_cast<size_t>(blk)].get(), hs));
      }
    }
    // Any remaining GDN layers beyond main_kv * gdn_per_blk.
    for (; g_cur < num_gdn; ++g_cur) {
      const uint8_t *src =
          snap_base + static_cast<size_t>(g_cur) * gdn_pair_bytes;
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(rp.desc.slot_gdn_s[slot_id][g_cur], src,
                                        rp.gdn_s_layer_bytes,
                                        cudaMemcpyHostToDevice, hs));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(
          rp.desc.slot_gdn_conv[slot_id][g_cur], src + rp.gdn_s_layer_bytes,
          rp.gdn_conv_layer_bytes, cudaMemcpyHostToDevice, hs));
      if (g_cur < kQwen35MaxGdnEvents) {
        EDGENG_CUDA_CHECK(cudaEventRecord(
            rp.h2d_gdn_evts[static_cast<size_t>(g_cur)].get(), hs));
      }
    }

    // Restore d_last_hidden and optional MTP KV layer.
    const uint8_t *lh_src =
        snap_base + static_cast<size_t>(num_gdn) * gdn_pair_bytes;
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(rp.desc.slot_last_hidden[slot_id], lh_src,
                                      rp.last_hidden_bytes,
                                      cudaMemcpyHostToDevice, hs));
    EDGENG_CUDA_CHECK(cudaEventRecord(rp.h2d_last_hidden_evt.get(), hs));

    for (int32_t l = main_kv; l < rp.desc.num_kv_layers; ++l) {
      EDGENG_TRY(impl_->copy_host_layer_pages_to_gpu(
          static_cast<int32_t>(r), entry.host_pages, slot_page_table_out, l,
          hs));
      if (l < kQwen35MaxKvEvents) {
        EDGENG_CUDA_CHECK(
            cudaEventRecord(rp.h2d_kv_evts[static_cast<size_t>(l)].get(), hs));
      }
    }
    EDGENG_CUDA_CHECK(cudaEventRecord(rp.h2d_mtp_evt.get(), hs));
    EDGENG_CUDA_CHECK(cudaEventRecord(rp.h2d_all_done_evt.get(), hs));
    rp.h2d_in_flight = true;

    if (layer_events_out != nullptr) {
      auto &ev = (*layer_events_out)[r];
      ev.active = true;
      ev.num_gdn_layers = std::min(num_gdn, kQwen35MaxGdnEvents);
      ev.num_kv_layers = std::min(rp.desc.num_kv_layers, kQwen35MaxKvEvents);
      for (int32_t g = 0; g < ev.num_gdn_layers; ++g) {
        ev.gdn_ready[static_cast<size_t>(g)] =
            rp.h2d_gdn_evts[static_cast<size_t>(g)].get();
      }
      for (int32_t l = 0; l < ev.num_kv_layers; ++l) {
        ev.kv_ready[static_cast<size_t>(l)] =
            rp.h2d_kv_evts[static_cast<size_t>(l)].get();
      }
      ev.last_hidden_ready = rp.h2d_last_hidden_evt.get();
      ev.mtp_ready = rp.h2d_mtp_evt.get();
      ev.all_done = rp.h2d_all_done_evt.get();
    } else {
      // Backward-compatible fallback: synchronize compute stream with all_done.
      EDGENG_CUDA_CHECK(
          cudaStreamWaitEvent(rank_streams[r], rp.h2d_all_done_evt.get(), 0));
    }
  }

  match_out.hit = true;
  match_out.from_host = true;
  match_out.matched_tokens = best_len;
  match_out.mtp_kv_len = entry.mtp_kv_len;
  match_out.mrope_pos_delta = entry.mrope_pos_delta;
  stats_.host_hits++;
  stats_.total_matched_tokens += static_cast<uint64_t>(best_len);
  return Status::ok();
}

Status Qwen35PrefixCache::save_snapshot(
    int32_t slot_id, const int32_t *token_ids, int32_t prefix_tokens,
    int32_t mtp_kv_len, int32_t mrope_pos_delta,
    const std::vector<PrefixImageSig> &images,
    const std::vector<int32_t> &slot_page_table,
    const std::vector<cudaStream_t> &rank_streams) {
  if (!cfg_.enabled || cfg_.max_gpu_entries <= 0 ||
      prefix_tokens < cfg_.min_prefix_tokens) {
    return Status::ok();
  }
  const int32_t last_page_idx = (prefix_tokens - 1) / cfg_.page_size;
  if (last_page_idx >= static_cast<int32_t>(slot_page_table.size())) {
    return Status::error(-1, "save_snapshot: slot_page_table too short");
  }

  const uint64_t kh = hash_prefix_key(token_ids, prefix_tokens, images);
  for (auto it = impl_->lru_entries.begin(); it != impl_->lru_entries.end();
       ++it) {
    if (it->in_gpu && it->key_hash == kh &&
        static_cast<int32_t>(it->tokens.size()) == prefix_tokens &&
        std::memcmp(it->tokens.data(), token_ids,
                    static_cast<size_t>(prefix_tokens) * sizeof(int32_t)) ==
            0 &&
        images_match_prefix(it->images, images, prefix_tokens)) {
      impl_->lru_entries.splice(impl_->lru_entries.begin(), impl_->lru_entries,
                                it);
      return Status::ok();
    }
  }

  // Acquire a GPU snapshot slot (evicting LRU GPU entry if full).
  while (impl_->free_gpu_snaps.empty()) {
    if (!impl_->evict_one_lru_gpu_entry(true, stats_.evictions)) {
      return Status::ok();
    }
  }
  const int32_t gpu_snap = impl_->free_gpu_snaps.back();
  impl_->free_gpu_snaps.pop_back();

  Impl::CacheEntry e{};
  e.id = impl_->next_id++;
  e.key_hash = kh;
  e.tokens.assign(token_ids, token_ids + prefix_tokens);
  for (const auto &im : images) {
    if (im.token_offset < prefix_tokens)
      e.images.push_back(im);
  }
  e.mtp_kv_len = mtp_kv_len;
  e.mrope_pos_delta = mrope_pos_delta;
  e.in_gpu = true;
  e.gpu_snap_idx = gpu_snap;

  // Interior pages [0 .. last_page_idx - 1] are 100% immutable for both Main KV
  // and MTP KV -> pin by refcount++ (zero GPU copy!).
  e.shared_gpu_pages.assign(slot_page_table.begin(),
                            slot_page_table.begin() + last_page_idx);
  impl_->inc_page_refs(e.shared_gpu_pages);
  const int32_t tail_phys_p =
      slot_page_table[static_cast<size_t>(last_page_idx)];

  for (size_t r = 0; r < impl_->ranks.size(); ++r) {
    auto &rp = impl_->ranks[r];
    CudaDeviceGuard guard(rp.desc.device_id);
    cudaStream_t s = rank_streams[r];
    auto &gs = rp.gpu_snaps[static_cast<size_t>(gpu_snap)];
    if (rp.slot_gdn_s_contiguous[static_cast<size_t>(slot_id)]) {
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(
          gs.gdn_s_base, rp.desc.slot_gdn_s[slot_id][0],
          static_cast<size_t>(rp.desc.num_gdn_layers) * rp.gdn_s_layer_bytes,
          cudaMemcpyDeviceToDevice, s));
    } else {
      for (int32_t g = 0; g < rp.desc.num_gdn_layers; ++g) {
        EDGENG_CUDA_CHECK(
            cudaMemcpyAsync(gs.gdn_s[g], rp.desc.slot_gdn_s[slot_id][g],
                            rp.gdn_s_layer_bytes, cudaMemcpyDeviceToDevice, s));
      }
    }
    if (rp.slot_gdn_conv_contiguous[static_cast<size_t>(slot_id)]) {
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(
          gs.gdn_conv_base, rp.desc.slot_gdn_conv[slot_id][0],
          static_cast<size_t>(rp.desc.num_gdn_layers) * rp.gdn_conv_layer_bytes,
          cudaMemcpyDeviceToDevice, s));
    } else {
      for (int32_t g = 0; g < rp.desc.num_gdn_layers; ++g) {
        EDGENG_CUDA_CHECK(cudaMemcpyAsync(
            gs.gdn_conv[g], rp.desc.slot_gdn_conv[slot_id][g],
            rp.gdn_conv_layer_bytes, cudaMemcpyDeviceToDevice, s));
      }
    }
    EDGENG_CUDA_CHECK(
        cudaMemcpyAsync(gs.last_hidden, rp.desc.slot_last_hidden[slot_id],
                        rp.last_hidden_bytes, cudaMemcpyDeviceToDevice, s));
    const size_t kv_b = rp.kv_layer_page_bytes;
    const size_t sc_b = rp.sc_layer_page_bytes;
    for (int32_t l = 0; l < rp.desc.num_kv_layers; ++l) {
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(
          gs.tail_k[l],
          rp.desc.k_cache[l] + static_cast<size_t>(tail_phys_p) * kv_b, kv_b,
          cudaMemcpyDeviceToDevice, s));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(
          gs.tail_v[l],
          rp.desc.v_cache[l] + static_cast<size_t>(tail_phys_p) * kv_b, kv_b,
          cudaMemcpyDeviceToDevice, s));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(
          gs.tail_ks[l],
          rp.desc.k_scales[l] + static_cast<size_t>(tail_phys_p) * sc_b, sc_b,
          cudaMemcpyDeviceToDevice, s));
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(
          gs.tail_vs[l],
          rp.desc.v_scales[l] + static_cast<size_t>(tail_phys_p) * sc_b, sc_b,
          cudaMemcpyDeviceToDevice, s));
    }
  }

  impl_->lru_entries.push_front(std::move(e));
  auto &saved_entry = impl_->lru_entries.front();

  // Proactive non-blocking background D2H mirror onto per-rank low-priority
  // `d2h_stream`s so future GPU evictions complete with ~0 ms stall!
  if (impl_->host_snap_slab && impl_->host_kv_slab) {
    (void)impl_->enqueue_entry_d2h(saved_entry, &rank_streams,
                                   /*sync_after=*/false);
  }

  stats_.saves++;
  int32_t g_cnt = 0, h_cnt = 0;
  for (const auto &en : impl_->lru_entries) {
    if (en.in_gpu)
      g_cnt++;
    if (en.in_host)
      h_cnt++;
  }
  stats_.active_gpu_entries = g_cnt;
  stats_.active_host_entries = h_cnt;
  stats_.free_gpu_pages = static_cast<int32_t>(impl_->free_gpu_pages.size());
  return Status::ok();
}

void Qwen35PrefixCache::synchronize_async_transfers() {
  if (impl_) {
    impl_->synchronize_all_async();
  }
}

void Qwen35PrefixCache::clear() {
  impl_->synchronize_all_async();
  for (auto &e : impl_->lru_entries) {
    if (e.in_gpu)
      impl_->release_gpu_entry_resources(e);
    if (e.in_host)
      impl_->release_host_entry_resources(e);
  }
  impl_->lru_entries.clear();
  stats_.active_gpu_entries = 0;
  stats_.active_host_entries = 0;
  stats_.free_gpu_pages = static_cast<int32_t>(impl_->free_gpu_pages.size());
}

} // namespace edgeng::models::qwen3_5
