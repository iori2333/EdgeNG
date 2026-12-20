#include "edgeng/models/qwen4_moe/ple_host_table.h"

#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <string>
#include <thread>

namespace edgeng::models::qwen4_moe {

namespace {

inline uint16_t float_to_bf16_rn(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return 0x7FC0u; // Quiet NaN
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

inline float fp8_e4m3_to_float(uint8_t b) {
  const int sign = (b >> 7) & 1;
  const int exp = (b >> 3) & 0xF;
  const int mant = b & 0x7;
  if (exp == 15 && mant == 7)
    return 0.0f;
  float val = 0.0f;
  if (exp == 0) {
    val = static_cast<float>(mant) * (1.0f / 512.0f); // mant * 2^-9
  } else {
    val =
        (1.0f + static_cast<float>(mant) * 0.125f) * std::ldexp(1.0f, exp - 7);
  }
  return sign ? -val : val;
}

// Non-negative mathematical remainder matching PyTorch torch.remainder().
inline int64_t py_remainder(int64_t a, int64_t m) {
  int64_t r = a % m;
  if (r < 0)
    r += m;
  return r;
}

} // namespace

Status Qwen4HostTables::bind(const SafetensorsArchive &archive,
                             const Qwen4Config &cfg) {
  hidden_size_ = cfg.hidden_size;
  vocab_size_ = cfg.vocab_size;
  eos_token_id_ = cfg.eos_token_id;
  ngram_size_ = cfg.ngram_size;
  heads_per_ngram_ = cfg.heads_per_ngram;
  num_ngram_heads_ = (ngram_size_ - 1) * heads_per_ngram_;

  const SafetensorInfo *emb =
      archive.find("model.language_model.embed_tokens.weight");
  if (!emb)
    emb = archive.find("model.embed_tokens.weight");
  if (!emb || emb->dtype != DType::BF16) {
    return Status::error(-1, "Missing or non-BF16 embed_tokens.weight");
  }
  embed_bf16_ = reinterpret_cast<const uint16_t *>(emb->data);

  has_ple_ = false;
  if (cfg.ple_layer_ids.empty()) {
    return Status::ok();
  }

  ple_layer_idx_ = cfg.ple_layer_ids[0] - 1;
  const std::string pfx = "model.language_model.layers." +
                          std::to_string(ple_layer_idx_) +
                          ".ple.ple_embedding.";

  const SafetensorInfo *mult_t = archive.find(pfx + "layer_multipliers");
  const SafetensorInfo *off_t = archive.find(pfx + "ngram_heads_offsets");
  const SafetensorInfo *vs_t = archive.find(pfx + "ngram_heads_vocab_sizes");
  const SafetensorInfo *sc_t =
      archive.find(pfx + "ngram_embedding.weight_scale");
  if (!mult_t || !off_t || !vs_t || !sc_t) {
    return Status::error(-1, "Missing PLE metadata tensors under " + pfx);
  }
  if (mult_t->nbytes < 3 * sizeof(int64_t) ||
      off_t->nbytes < static_cast<size_t>(num_ngram_heads_) * sizeof(int64_t) ||
      vs_t->nbytes < static_cast<size_t>(num_ngram_heads_) * sizeof(int64_t) ||
      sc_t->nbytes < sizeof(float)) {
    return Status::error(-1, "Invalid PLE metadata tensor byte sizes");
  }

  std::memcpy(layer_multipliers_.data(), mult_t->data, 3 * sizeof(int64_t));
  std::memcpy(head_offsets_.data(), off_t->data,
              static_cast<size_t>(num_ngram_heads_) * sizeof(int64_t));
  std::memcpy(head_vocab_sizes_.data(), vs_t->data,
              static_cast<size_t>(num_ngram_heads_) * sizeof(int64_t));
  std::memcpy(&ple_weight_scale_, sc_t->data, sizeof(float));

  for (int i = 0; i < 256; ++i) {
    const float v =
        fp8_e4m3_to_float(static_cast<uint8_t>(i)) * ple_weight_scale_;
    fp8_to_bf16_lut_[static_cast<size_t>(i)] = float_to_bf16_rn(v);
  }

  ple_shards_.clear();
  ple_shards_.reserve(static_cast<size_t>(cfg.split_ngram_parts));
  for (int32_t s = 0; s < cfg.split_ngram_parts; ++s) {
    const std::string sname =
        pfx + "ngram_embedding.shard_" + std::to_string(s) + ".weight";
    const SafetensorInfo *st = archive.find(sname);
    if (!st || st->dtype != DType::FP8_E4M3 || st->shape.size() != 2 ||
        st->shape[1] != kNgramHeadDim) {
      return Status::error(-1, "Missing or invalid PLE shard: " + sname);
    }
    if (s == 0) {
      rows_per_shard_ = st->shape[0];
    } else if (st->shape[0] != rows_per_shard_) {
      return Status::error(-1, "Inconsistent rows_per_shard in " + sname);
    }
    ple_shards_.push_back(st->data);
  }

  has_ple_ = true;
  return Status::ok();
}

void Qwen4HostTables::prefault_tables(int num_threads) const {
  const auto advise_range = [](const void *ptr, size_t bytes, int advice) {
    if (!ptr || bytes == 0)
      return;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t page_start = addr & ~static_cast<uintptr_t>(4095);
    const size_t len = bytes + static_cast<size_t>(addr - page_start);
    ::madvise(reinterpret_cast<void *>(page_start), len, advice);
  };

  const size_t emb_bytes =
      static_cast<size_t>(vocab_size_) * hidden_size_ * sizeof(uint16_t);
  advise_range(embed_bf16_, emb_bytes, MADV_WILLNEED);

  // Touch embed_tokens pages sequentially.
  volatile uint64_t sink = 0;
  if (embed_bf16_) {
    const auto *p = reinterpret_cast<const uint8_t *>(embed_bf16_);
    uint64_t acc = 0;
    for (size_t off = 0; off < emb_bytes; off += 4096) {
      acc += p[off];
    }
    sink += acc;
    advise_range(embed_bf16_, emb_bytes, MADV_RANDOM);
  }

  if (!has_ple_ || ple_shards_.empty())
    return;

  const size_t shard_bytes =
      static_cast<size_t>(rows_per_shard_) * kNgramHeadDim;
  for (const uint8_t *sp : ple_shards_) {
    advise_range(sp, shard_bytes, MADV_WILLNEED);
  }

  const int n_shards = static_cast<int>(ple_shards_.size());
  const int n_thr = std::max(1, std::min(num_threads, n_shards));
  std::atomic<int> next_shard{0};
  std::atomic<uint64_t> total_acc{0};
  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(n_thr));
  for (int t = 0; t < n_thr; ++t) {
    threads.emplace_back([&]() {
      uint64_t local_acc = 0;
      while (true) {
        const int s = next_shard.fetch_add(1, std::memory_order_relaxed);
        if (s >= n_shards)
          break;
        const uint8_t *sp = ple_shards_[static_cast<size_t>(s)];
        for (size_t off = 0; off < shard_bytes; off += 4096) {
          local_acc += sp[off];
        }
        advise_range(sp, shard_bytes, MADV_RANDOM);
      }
      total_acc.fetch_add(local_acc, std::memory_order_relaxed);
    });
  }
  for (auto &th : threads) {
    th.join();
  }
  sink += total_acc.load(std::memory_order_relaxed);
  (void)sink;
}

void Qwen4HostTables::lookup_embed(const int32_t *token_ids, int32_t num_tokens,
                                   uint16_t *out_bf16) const {
  const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(uint16_t);
  for (int32_t t = 0; t < num_tokens; ++t) {
    const int32_t tok = std::clamp(token_ids[t], 0, vocab_size_ - 1);
    std::memcpy(out_bf16 + static_cast<size_t>(t) * hidden_size_,
                embed_bf16_ + static_cast<size_t>(tok) * hidden_size_,
                row_bytes);
  }
}

void Qwen4HostTables::compute_ngram_ids(const int32_t *token_ids,
                                        int32_t num_tokens,
                                        const std::array<int32_t, 2> &prev_ctx,
                                        int64_t *out_ids) const {
  // Exact match to Qwen4MoeTextNGramEmbedding::_shift_right_ignore_eos +
  // forward() in modeling_qwen4_moe.py. Uses stack storage on the decode hot
  // path (num_tokens <= 16) to eliminate per-step heap allocations.
  constexpr int32_t kStackMax = 18;
  const int32_t total = num_tokens + 2;
  int64_t hist_stack[kStackMax];
  int32_t seg_stack[kStackMax];
  std::vector<int64_t> hist_heap;
  std::vector<int32_t> seg_heap;
  int64_t *hist = hist_stack;
  int32_t *seg_start = seg_stack;
  if (total > kStackMax) {
    hist_heap.resize(static_cast<size_t>(total));
    seg_heap.resize(static_cast<size_t>(total), 0);
    hist = hist_heap.data();
    seg_start = seg_heap.data();
  }

  hist[0] = prev_ctx[0];
  hist[1] = prev_ctx[1];
  for (int32_t t = 0; t < num_tokens; ++t) {
    hist[t + 2] = token_ids[t];
  }

  // Compute segment_start = previous_eos + 1 (strictly preceding EOS).
  int32_t last_eos = -1;
  for (int32_t p = 0; p < total; ++p) {
    seg_start[p] = last_eos + 1;
    if (hist[p] == eos_token_id_) {
      last_eos = p;
    }
  }

  const int64_t m0 = layer_multipliers_[0];
  const int64_t m1 = layer_multipliers_[1];
  const int64_t m2 = layer_multipliers_[2];

  for (int32_t t = 0; t < num_tokens; ++t) {
    const int32_t p = t + 2;
    const int32_t pos_in_seg = p - seg_start[p];
    const int64_t s0 = hist[p];
    const int64_t s1 = (pos_in_seg >= 1) ? hist[p - 1] : eos_token_id_;
    const int64_t s2 = (pos_in_seg >= 2) ? hist[p - 2] : eos_token_id_;

    // Wrap-safe int64 multiply + bitwise XOR (matching torch.long arithmetic).
    const int64_t mix2 = static_cast<int64_t>(
        (static_cast<uint64_t>(s0) * static_cast<uint64_t>(m0)) ^
        (static_cast<uint64_t>(s1) * static_cast<uint64_t>(m1)));
    const int64_t mix3 = static_cast<int64_t>(
        static_cast<uint64_t>(mix2) ^
        (static_cast<uint64_t>(s2) * static_cast<uint64_t>(m2)));

    int64_t *dst = out_ids + static_cast<size_t>(t) * num_ngram_heads_;
    for (int32_t h = 0; h < heads_per_ngram_; ++h) {
      dst[h] = head_offsets_[static_cast<size_t>(h)] +
               py_remainder(mix2, head_vocab_sizes_[static_cast<size_t>(h)]);
    }
    for (int32_t h = 0; h < heads_per_ngram_; ++h) {
      const int32_t hi = heads_per_ngram_ + h;
      dst[hi] = head_offsets_[static_cast<size_t>(hi)] +
                py_remainder(mix3, head_vocab_sizes_[static_cast<size_t>(hi)]);
    }
  }
}

void Qwen4HostTables::lookup_ple_ngram(const int32_t *token_ids,
                                       int32_t num_tokens,
                                       const std::array<int32_t, 2> &prev_ctx,
                                       uint16_t *out_bf16) const {
  if (!has_ple_ || num_tokens <= 0)
    return;
  constexpr int32_t kStackTok = 16;
  int64_t row_ids_stack[kStackTok * kMaxNgramHeads];
  std::vector<int64_t> row_ids_heap;
  int64_t *row_ids = row_ids_stack;
  if (num_tokens > kStackTok) {
    row_ids_heap.resize(static_cast<size_t>(num_tokens) *
                        static_cast<size_t>(num_ngram_heads_));
    row_ids = row_ids_heap.data();
  }
  compute_ngram_ids(token_ids, num_tokens, prev_ctx, row_ids);

  const uint16_t *lut = fp8_to_bf16_lut_.data();
  for (int32_t t = 0; t < num_tokens; ++t) {
    uint16_t *tok_dst =
        out_bf16 + static_cast<size_t>(t) * num_ngram_heads_ * kNgramHeadDim;
    for (int32_t h = 0; h < num_ngram_heads_; ++h) {
      const int64_t gid =
          row_ids[static_cast<size_t>(t) * num_ngram_heads_ + h];
      const int64_t shard = gid / rows_per_shard_;
      const int64_t lrow = gid % rows_per_shard_;
      const uint8_t *src = ple_shards_[static_cast<size_t>(shard)] +
                           static_cast<size_t>(lrow) * kNgramHeadDim;
      uint16_t *dst = tok_dst + static_cast<size_t>(h) * kNgramHeadDim;
      for (int32_t d = 0; d < kNgramHeadDim; ++d) {
        dst[d] = lut[src[d]];
      }
    }
  }
}

void Qwen4HostTables::advance_ctx(std::array<int32_t, 2> &ctx,
                                  const int32_t *committed_tokens,
                                  int32_t count) {
  if (count <= 0)
    return;
  if (count == 1) {
    ctx[0] = ctx[1];
    ctx[1] = committed_tokens[0];
  } else {
    ctx[0] = committed_tokens[count - 2];
    ctx[1] = committed_tokens[count - 1];
  }
}

} // namespace edgeng::models::qwen4_moe
