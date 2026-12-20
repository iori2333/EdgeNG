#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "edgeng/io/safetensors.h"
#include "edgeng/models/qwen4_moe/config.h"
#include "edgeng/spi/types.h"

namespace edgeng::models::qwen4_moe {

// Zero-VRAM Host RAM tables backed directly by SafetensorsArchive mmap:
//  1. embed_tokens.weight [248320, 2048] BF16 (1.02 GB, 0 bytes GPU VRAM)
//  2. Layer 1 PLE N-gram table: 128 shards x [1250028, 128] FP8 E4M3 + F32
//     scale (20.48 GB, 0 bytes GPU VRAM), converted via a 256-entry pre-scaled
//     BF16 LUT at <1 us/token on CPU so it overlaps completely behind Layer 0!
class Qwen4HostTables {
public:
  static constexpr int32_t kMaxNgramHeads = 16;
  static constexpr int32_t kNgramHeadDim = 128;

  Qwen4HostTables() = default;

  // Binds zero-copy mmap pointers from an open SafetensorsArchive (archive must
  // outlive Qwen4HostTables).
  Status bind(const SafetensorsArchive &archive, const Qwen4Config &cfg);

  // Sequentially pre-faults embed_tokens (1.02 GB) and all 128 PLE shards
  // (20.48 GB) into host page cache using multiple threads, then advises
  // MADV_RANDOM to prevent wasted OS readahead on random N-gram lookups.
  void prefault_tables(int num_threads = 8) const;

  // Gathers `num_tokens` rows of BF16 embeddings [num_tokens, hidden_size] into
  // `out_bf16` (typically pinned host memory for async H2D copy).
  void lookup_embed(const int32_t *token_ids, int32_t num_tokens,
                    uint16_t *out_bf16) const;

  // Computes exact Qwen4 EOS-segmented N-gram hashes over `prev_ctx[2]` +
  // `token_ids[0..num_tokens-1]`, gathers 16 FP8 E4M3 rows (128 dims each) from
  // the 128 mmap shards, and writes dequantized BF16 [num_tokens, 2048] into
  // `out_bf16`. Does NOT mutate `prev_ctx` (caller commits accepted tokens!).
  void lookup_ple_ngram(const int32_t *token_ids, int32_t num_tokens,
                        const std::array<int32_t, 2> &prev_ctx,
                        uint16_t *out_bf16) const;

  // Computes the 16 global N-gram row indices for a sequence (exposed for unit
  // tests against the official Python reference formula).
  void compute_ngram_ids(const int32_t *token_ids, int32_t num_tokens,
                         const std::array<int32_t, 2> &prev_ctx,
                         int64_t *out_ids) const;

  // Helper to advance 2-token N-gram context history after committing tokens.
  static void advance_ctx(std::array<int32_t, 2> &ctx,
                          const int32_t *committed_tokens, int32_t count);

  bool has_ple() const { return has_ple_; }
  int32_t hidden_size() const { return hidden_size_; }
  int32_t vocab_size() const { return vocab_size_; }
  int32_t eos_token_id() const { return eos_token_id_; }
  float ple_weight_scale() const { return ple_weight_scale_; }
  const uint16_t *embed_bf16_data() const { return embed_bf16_; }
  void set_embed_bf16_override(const uint16_t *ptr) {
    if (ptr != nullptr)
      embed_bf16_ = ptr;
  }

private:
  int32_t hidden_size_ = 2048;
  int32_t vocab_size_ = 248320;
  int32_t eos_token_id_ = 248044;

  const uint16_t *embed_bf16_ = nullptr; // [vocab_size, hidden_size]

  bool has_ple_ = false;
  int32_t ple_layer_idx_ = 1;
  int32_t ngram_size_ = 3;
  int32_t heads_per_ngram_ = 8;
  int32_t num_ngram_heads_ = 16;
  int64_t rows_per_shard_ = 0;
  float ple_weight_scale_ = 1.0f;

  std::array<int64_t, 3> layer_multipliers_ = {0, 0, 0};
  std::array<int64_t, kMaxNgramHeads> head_offsets_{};
  std::array<int64_t, kMaxNgramHeads> head_vocab_sizes_{};
  std::vector<const uint8_t *> ple_shards_; // 128 mmap shard pointers
  std::array<uint16_t, 256> fp8_to_bf16_lut_{};
};

} // namespace edgeng::models::qwen4_moe
