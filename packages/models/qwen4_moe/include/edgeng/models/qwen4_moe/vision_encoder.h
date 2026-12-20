#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <list>
#include <memory>
#include <unordered_map>
#include <vector>

#include "edgeng/io/safetensors.h"
#include "edgeng/memory/arena.h"
#include "edgeng/spi/types.h"

namespace edgeng::models::qwen4_moe {

struct Qwen4VisionConfig {
  int32_t depth = 27;
  int32_t hidden_size = 1152;
  int32_t intermediate_size = 4304;
  int32_t num_heads = 16;
  int32_t in_channels = 3;
  int32_t patch_size = 16;
  int32_t spatial_merge_size = 2;
  int32_t temporal_patch_size = 2;
  int32_t num_position_embeddings = 2304; // 48 x 48
  int32_t out_hidden_size = 2048;
  float rope_theta = 10000.0f;
  float layer_norm_eps = 1e-6f;

  int32_t head_dim() const { return hidden_size / num_heads; } // 72
  int32_t grid_per_side() const { return 48; }
  int32_t patch_input_dim() const {
    return in_channels * temporal_patch_size * patch_size * patch_size; // 1536
  }
  int32_t merged_hidden_size() const {
    return hidden_size * spatial_merge_size * spatial_merge_size; // 4608
  }
};

Status load_qwen4_vision_config(const std::string &model_dir,
                                Qwen4VisionConfig &out);

struct Qwen4VisionStageSpec {
  int32_t mesh_rank = 0;
  int device_id = 0;
  int32_t layer_begin = 0;
  int32_t layer_count = 0;
};

// Pure CUDA/cuBLAS 27-layer Qwen4 Vision Transformer (BF16 Tensor Core) with
// 48x48 bilinear pos_embed interpolation, 2D Axial RoPE, tiled bidirectional
// FlashAttention (head_dim=72), 2x2 PatchMerger, and 64-bit hash LRU cache.
class Qwen4VisionEncoder {
public:
  Qwen4VisionEncoder();
  ~Qwen4VisionEncoder();

  Qwen4VisionEncoder(const Qwen4VisionEncoder &) = delete;
  Qwen4VisionEncoder &operator=(const Qwen4VisionEncoder &) = delete;

  // Initializes single-GPU or N-stage pipeline-split ViT from an explicit
  // stage plan (e.g. single GPU on rank 0/1, or custom PP stage layer splits).
  Status init_stages(const SafetensorsArchive &archive,
                     const Qwen4VisionConfig &cfg,
                     const std::vector<Qwen4VisionStageSpec> &stage_specs,
                     int32_t max_patches = 6400);

  // Backward-compatible helper initializing single-GPU or balanced 2-GPU PP.
  Status init(const SafetensorsArchive &archive, const Qwen4VisionConfig &cfg,
              int device_id, int32_t max_patches = 6400,
              int secondary_device_id = -1);

  // Encodes one preprocessed image (patches in 2x2 spatial-merge block order):
  //   pixels_bf16: [T*H_p*W_p, 1536] BF16 on host
  //   grid_thw:    {T_p, H_p, W_p} (H_p and W_p must be even)
  //   image_hash:  64-bit content hash for LRU feature caching (0 = uncached)
  // Outputs `[T*H_p*W_p/4, 2048]` BF16 visual embeddings on host!
  Status encode_image(const uint16_t *pixels_bf16,
                      const std::array<int32_t, 3> &grid_thw,
                      uint64_t image_hash, std::vector<uint16_t> &out_bf16);

  bool is_initialized() const { return initialized_; }
  // stage < 0 returns total across stages; stage >= 0 returns per-stage
  // weight bytes used.
  size_t weight_bytes_used(int stage = -1) const;
  size_t weight_bytes_for_device(int device_id) const;
  const Qwen4VisionConfig &config() const { return cfg_; }

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  Qwen4VisionConfig cfg_;
  bool initialized_ = false;
};

} // namespace edgeng::models::qwen4_moe
