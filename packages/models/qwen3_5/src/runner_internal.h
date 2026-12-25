#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/io/safetensors.h"
#include "edgeng/kernels/dispatch.h"
#include "edgeng/kernels/gdn.h"
#include "edgeng/kernels/nvfp4_linear.h"
#include "edgeng/kernels/paged_attn.h"
#include "edgeng/kernels/sampling.h"
#include "edgeng/memory/arena.h"
#include "edgeng/models/qwen3_5/config.h"
#include "edgeng/models/qwen3_5/parallel_plan.h"
#include "edgeng/models/qwen3_5/prefix_cache.h"
#include "edgeng/models/qwen3_5/qwen3_5_ops.h"
#include "edgeng/models/qwen3_5/runner.h"
#include "edgeng/models/qwen3_5/vision_encoder.h"
#include "edgeng/models/qwen3_5/weights.h"
#include "edgeng/runtime/graph_pool.h"
#include "edgeng/runtime/worker_group.h"
#include "edgeng/spi/comm.h"

#ifdef EDGENG_KERNELS_HAS_SM86
#define EDGENG_FOR_EACH_QWEN3_5_ARCH(M) M(edgeng::kernels::Sm86KernelBackend)
#else
#define EDGENG_FOR_EACH_QWEN3_5_ARCH(M)
#endif

namespace edgeng::models::qwen3_5 {

constexpr int32_t kQwen35PageSize = 16;
constexpr int32_t kQwen35MaxBatch = 4;
constexpr int32_t kQwen35MaxMtpK = 4;
constexpr int32_t kQwen35MaxVerifyW = kQwen35MaxMtpK + 1;
constexpr int32_t kQwen35MtpChunk = 64;

// Packed POD structs for single-DMA H2D/D2H step control transfers.
struct alignas(16) Qwen35StepInputPack {
  int32_t token_ids[kQwen35MaxBatch * kQwen35MaxVerifyW];
  int32_t kv_lens_before[kQwen35MaxBatch];
  int32_t pos_bases[kQwen35MaxBatch];
  int32_t mtp_kv_before[kQwen35MaxBatch * kQwen35MaxMtpK];
  int32_t mtp_pos_before[kQwen35MaxBatch * kQwen35MaxMtpK];
  float temperatures[kQwen35MaxBatch];
  float top_ps[kQwen35MaxBatch];
  int32_t top_ks[kQwen35MaxBatch];
  float rand_u[kQwen35MaxBatch * kQwen35MaxVerifyW];
  float rand_u_resample[kQwen35MaxBatch * kQwen35MaxVerifyW];
  float draft_rand_u[kQwen35MaxBatch * kQwen35MaxMtpK];
};

struct alignas(16) Qwen35StepOutputPack {
  int32_t accepted_tokens[kQwen35MaxBatch * kQwen35MaxVerifyW];
  int32_t num_accept[kQwen35MaxBatch];
  uint32_t stop_flag[kQwen35MaxBatch];
};

enum class Qwen35GraphTag : uint16_t {
  DecodeWhole = 1,
  MtpWhole = 2,
};

template <typename KernelsT>
class Qwen35EngineImpl final : public Qwen35Engine::ImplBase {
public:
  using KernelTraitsT = typename KernelsT::Traits;
  using QuantAct = typename KernelsT::QuantAct;
  using KvElem = typename KernelTraitsT::KvElem;
  using KvScale = typename KernelTraitsT::KvScale;
  using PagedKvCache = typename KernelTraitsT::PagedKvCache;

  struct PendingPrefill {
    bool active = false;
    std::vector<int32_t> token_ids;
    std::vector<PrefixImageSig> img_sigs;
    std::vector<uint16_t> suffix_embeds;
    std::vector<int32_t> pos_3xT;
    std::vector<int32_t> cp_abs;
    size_t cp_idx = 0;
    int32_t cached_tokens = 0;
    int32_t suffix_len = 0;
    int32_t rel_off = 0;
    int32_t new_mrope_delta = 0;
    bool has_suffix_vision = false;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    float u_samp = 0.5f;
    float u_res = 0.5f;
    double elapsed_ms = 0.0;
    std::vector<Qwen35LayerRestoreEvents> restore_evts;
  };

  struct SlotState {
    bool in_use = false;
    int32_t seq_len = 0;
    int32_t mtp_kv_len = 0;
    int32_t mrope_pos_delta = 0;
    int32_t last_token = 0;
    std::vector<int32_t> token_history;
    std::vector<int32_t> page_table_host;
    std::vector<PrefixImageSig> active_images;
    PendingPrefill pending_prefill;
  };

  struct RankSlotBuffers {
    // Contiguous 48L GDN recurrent state S [48 * H_v_l * 128 * 128] FP32
    // and conv state [48 * (2*H_k_l + H_v_l) * 128 * 3] BF16 for fast 2-memset
    // reset_slot & contiguous prefix snapshot transfers.
    float *gdn_s_base = nullptr;
    __nv_bfloat16 *gdn_conv_base = nullptr;
    std::vector<float *> gdn_s;
    std::vector<__nv_bfloat16 *> gdn_conv;
    // Per-slot verify save buffers for Read-Only Verify -> Fast Commit
    std::vector<__nv_bfloat16 *> gdn_qkv_save; // [48][max_W, D_qkv_l]
    std::vector<float *> gdn_q_save;
    std::vector<float *> gdn_k_save;
    std::vector<float *> gdn_v_save;
    std::vector<float *> gdn_alpha_save;
    std::vector<float *> gdn_beta_save;
    std::vector<float *> gdn_o_save;
    kernels::GdnLayerCommitPointers *d_gdn_commit_ptrs = nullptr; // [48]

    int32_t *d_page_table = nullptr;        // [max_pages_per_seq]
    __nv_bfloat16 *d_last_hidden = nullptr; // [H] for MTP next step
  };

  struct RankState {
    int32_t rank = 0;
    int32_t device_id = 0;
    Qwen35RankShardDesc shard;
    CudaStream stream;
    CudaGraphPool graph_pool;
    StaticArena weight_arena;
    StaticArena scratch_arena;
    StaticArena kv_arena;
    Qwen35RankWeights<KernelsT> weights;

    // Unified KV Pool (16 main FullAttn + optional 1 MTP FullAttn)
    std::vector<PagedKvCache> kv_layers;
    int32_t num_kv_layers = 0;
    int32_t total_kv_pages = 0;

    std::vector<RankSlotBuffers> slots;

    // Host UVA embed_tokens pointer mapped to this device
    const __nv_bfloat16 *d_embed_uva = nullptr;

    // Scratch buffers (sized for max_T = max(max_chunk_tokens, max_batch *
    // max_W))
    __nv_bfloat16 *d_hidden = nullptr;     // [max_T, H]
    __nv_bfloat16 *d_proj_out = nullptr;   // [max_T, max_proj_n]
    __nv_bfloat16 *d_attn_out = nullptr;   // [max_T, H_q_l * D]
    __nv_bfloat16 *d_sub_out = nullptr;    // [max_T, H]
    __nv_bfloat16 *d_mlp_inter = nullptr;  // [max_T, inter_l]
    __nv_bfloat16 *d_mtp_2h = nullptr;     // [kQwen35MtpChunk, 2 * H]
    __nv_bfloat16 *d_mtp_hidden = nullptr; // [kQwen35MtpChunk, H]
    __nv_bfloat16 *d_mtp_emb = nullptr;    // [kQwen35MtpChunk, H]
    __nv_bfloat16 *d_logits = nullptr;     // [max_W_batch, vocab_local]

    QuantAct act_h{};         // [max_T, H]
    QuantAct act_2h{};        // [kQwen35MtpChunk, 2 * H]
    QuantAct act_gdn_out{};   // [max_T, dv_l]
    QuantAct act_attn_out{};  // [max_T, hq_l * D]
    QuantAct act_mlp_inter{}; // [max_T, inter_l]

    kernels::LinearWorkspace linear_ws{};
    kernels::Nvfp4LinearWorkspace nvfp4_ws{};
    kernels::GdnWorkspace gdn_ws{};
    kernels::PagedAttnWorkspace attn_ws{};
    KvElem *d_q_quant = nullptr;   // [max_T, H_q_l * D]
    KvScale *d_q_scales = nullptr; // [max_T, H_q_l]

    // Sampling & Graph-safe device control buffers
    kernels::LocalTopKPacket *d_local_pkts = nullptr; // [max_W_batch]
    kernels::LocalTopKPacket *d_all_pkts = nullptr;   // [2 * max_W_batch]
    kernels::LocalTopKPacket *d_empty_pkts = nullptr; // [max_W_batch] (TP1)
    kernels::LocalTopKWorkspace *d_topk_ws = nullptr; // [max_W_batch]
    int32_t *d_token_ids = nullptr;                   // [max_T] (prefill)
    int32_t *d_pos_ids = nullptr;                     // [3 * max_T] (3D MRoPE)
    Qwen35StepInputPack *d_step_in = nullptr;         // packed decode inputs
    Qwen35StepOutputPack *d_step_out = nullptr;       // packed decode outputs
    int32_t *d_step_token_ids = nullptr;              // -> d_step_in->token_ids
    int32_t *d_kv_lens_before = nullptr;              // -> d_step_in->...
    int32_t *d_pos_bases = nullptr;                   // -> d_step_in->...
    int32_t *d_mtp_kv_before = nullptr;               // -> d_step_in->...
    int32_t *d_mtp_pos_before = nullptr;              // -> d_step_in->...
    float *d_temperatures = nullptr;                  // -> d_step_in->...
    float *d_top_ps = nullptr;                        // -> d_step_in->...
    int32_t *d_top_ks = nullptr;                      // -> d_step_in->...
    float *d_rand_u = nullptr;                        // -> d_step_in->...
    float *d_rand_u_resample = nullptr;               // -> d_step_in->...
    float *d_draft_rand_u = nullptr;                  // -> d_step_in->...
    float *d_draft_probs = nullptr;                   // [max_B * max_K]
    int32_t *d_draft_cand_ids = nullptr;              // [max_B * max_K * 64]
    float *d_draft_q_rows = nullptr;                  // [max_B * max_K * 64]
    int32_t *d_accepted_tokens = nullptr;             // -> d_step_out->...
    int32_t *d_num_accept = nullptr;                  // -> d_step_out->...
    int32_t *d_accept_minus1 = nullptr;               // [kQwen35MaxBatch]
    int32_t *d_mtp_step_toks = nullptr;               // [max_B * max_K]
    int32_t *d_mtp_dummy_accept = nullptr;            // [kQwen35MaxBatch]
    uint32_t *d_stop_flag = nullptr;                  // -> d_step_out->...

    // Pinned host staging for zero-overhead single-DMA D2H/H2D sync
    PinnedHostBuffer<Qwen35StepInputPack> h_step_in;
    PinnedHostBuffer<Qwen35StepOutputPack> h_step_out;
    PinnedHostBuffer<int32_t> h_accepted_tokens;
    PinnedHostBuffer<int32_t> h_token_ids;
    PinnedHostBuffer<int32_t> h_pos_ids;
    PinnedHostBuffer<float> h_temperatures;
    PinnedHostBuffer<float> h_top_ps;
    PinnedHostBuffer<int32_t> h_top_ks;
    PinnedHostBuffer<float> h_rand_u;
    PinnedHostBuffer<float> h_rand_u_resample;
  };

  explicit Qwen35EngineImpl(KernelsT kops) : kops_(kops) {}
  ~Qwen35EngineImpl() override;

  Status init(const Qwen35EngineConfig &cfg) override;
  Status warmup() override;
  void set_rng_seed(uint64_t seed) override {
    rng_.seed(static_cast<uint32_t>(seed));
  }
  Status acquire_slot(int32_t &slot_id_out) override;
  void release_slot(int32_t slot_id) override;
  void reset_slot(int32_t slot_id) override;

  Status prefill_multimodal(int32_t slot_id, const int32_t *token_ids,
                            int32_t num_tokens,
                            const std::vector<OwnedImageInput> &images,
                            int32_t &first_token_out,
                            Qwen35PrefillMetrics *metrics, float temperature,
                            float top_p, int32_t top_k) override;

  Status begin_prefill_multimodal(int32_t slot_id, const int32_t *token_ids,
                                  int32_t num_tokens,
                                  const std::vector<OwnedImageInput> &images,
                                  float temperature, float top_p,
                                  int32_t top_k) override;

  Status step_prefill_chunk(int32_t slot_id, int32_t max_chunks, bool &done_out,
                            int32_t &first_token_out,
                            Qwen35PrefillMetrics *metrics) override;

  Status step_decode(int32_t slot_id, int32_t mtp_k,
                     std::vector<int32_t> &accepted_tokens_out,
                     Qwen35StepMetrics *metrics, float temperature, float top_p,
                     int32_t top_k) override;

  Status step_batch(const int32_t *slot_ids, int32_t num_active, int32_t mtp_k,
                    const float *temperatures, const float *top_ps,
                    const int32_t *top_ks,
                    std::vector<int32_t> *accepted_tokens_per_slot,
                    int32_t *draft_proposed_per_slot,
                    double *step_ms_out) override;

  Status force_tokens_slot(int32_t slot_id, const int32_t *tokens,
                           int32_t num_tokens) override;

  const Qwen35Config &config() const override { return cfg_; }
  const QwenVisionConfig &vision_config() const override { return vision_cfg_; }
  const Qwen35MemoryPlan &memory_plan() const override { return mem_plan_; }
  const Qwen35PrefixCacheStats &prefix_cache_stats() const override {
    return prefix_cache_.stats();
  }
  const std::string &comm_backend_name() const override { return comm_name_; }
  const std::string &parallel_plan_summary() const override {
    return plan_.summary;
  }
  bool has_mtp() const override { return has_mtp_; }
  bool has_vision() const override { return has_vision_; }
  bool has_prefix_cache() const override { return has_prefix_cache_; }
  int32_t slot_seq_len(int32_t slot_id) const override {
    if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size()))
      return 0;
    return slots_[static_cast<size_t>(slot_id)].seq_len;
  }
  int32_t max_batch_slots() const override { return max_batch_slots_; }
  int32_t available_kv_pages() const override {
    return prefix_cache_.available_pages();
  }
  size_t rank_weight_bytes(int32_t rank) const override {
    if (rank < 0 || rank >= static_cast<int32_t>(ranks_.size()))
      return 0;
    return ranks_[static_cast<size_t>(rank)].weight_arena.used_bytes();
  }
  size_t rank_vision_weight_bytes(int32_t rank) const override {
    if (!has_vision_ || rank < 0 ||
        rank >= static_cast<int32_t>(ranks_.size())) {
      return 0;
    }
    return vision_encoder_.weight_bytes_for_device(
        ranks_[static_cast<size_t>(rank)].device_id);
  }
  size_t rank_scratch_bytes(int32_t rank) const override {
    if (rank < 0 || rank >= static_cast<int32_t>(ranks_.size()))
      return 0;
    return ranks_[static_cast<size_t>(rank)].scratch_arena.used_bytes();
  }

  // Internal helpers implemented across forward_layers.cu, prefill.cu,
  // decode_step.cu, rank_runtime.cu:
  Status ensure_slot_pages(int32_t slot_id, int32_t needed_len);
  void free_slot_pages(int32_t slot_id);
  Status upload_slot_page_table(int32_t slot_id, int32_t begin_page = 0);

  Status forward_layers_prefill_rank(
      int32_t rank, int32_t slot_id, int32_t kv_len_before, int32_t pos_base,
      const int32_t *d_pos_ids_3xT, int32_t num_tokens, cudaStream_t stream,
      const Qwen35LayerRestoreEvents *layer_wait = nullptr);

  Status forward_layers_decode_rank(int32_t rank, const int32_t *slot_ids,
                                    int32_t batch_size, int32_t tokens_per_slot,
                                    bool read_only_gdn, cudaStream_t stream);

  Status forward_lm_head_and_sample_rank(
      int32_t rank, const __nv_bfloat16 *hidden_bf16, int32_t batch_size,
      int32_t tokens_per_slot, int32_t num_draft_k,
      const int32_t *d_token_ids_base, int32_t token_stride,
      cudaStream_t stream);

  Status forward_mtp_draft_batch_rank(int32_t rank, const int32_t *slot_ids,
                                      int32_t batch_size, int32_t draft_step,
                                      int32_t num_draft_k, cudaStream_t stream);

  Status forward_mtp_kv_only_rank(
      int32_t rank, int32_t slot_id, const int32_t *d_emb_tokens,
      const __nv_bfloat16 *d_prev_hiddens, int32_t kv_len_before_mtp,
      const int32_t *d_kv_len_before_mtp, int32_t pos_base_mtp,
      const int32_t *d_pos_base_mtp, int32_t num_tokens,
      const int32_t *d_valid_tokens, cudaStream_t stream);

  Status forward_mtp_kv_only_batch_rank(int32_t rank, const int32_t *slot_ids,
                                        int32_t batch_size, int32_t num_draft_k,
                                        cudaStream_t stream);

  Status commit_gdn_rank(int32_t rank, const int32_t *slot_ids,
                         int32_t batch_size, int32_t tokens_per_slot,
                         cudaStream_t stream);

private:
  KernelsT kops_;
  Qwen35EngineConfig eng_cfg_;
  Qwen35Config cfg_;
  QwenVisionConfig vision_cfg_;
  Qwen35ResolvedParallelPlan plan_;
  Qwen35MemoryPlan mem_plan_;

  SafetensorsArchive archive_;
  UvaBuffer<__nv_bfloat16> h_embed_uva_;
  QwenVisionEncoder vision_encoder_;
  Qwen35PrefixCache prefix_cache_;

  std::unique_ptr<ICommunicator> comm_;
  std::string comm_name_;
  WorkerGroup workers_;

  std::deque<RankState> ranks_;
  std::vector<SlotState> slots_;

  int32_t world_size_ = 1;
  int32_t max_batch_slots_ = 4;
  int32_t max_pages_per_seq_ = 0;
  int32_t max_chunk_tokens_ = 512;
  int32_t max_mtp_k_ = 3;
  bool has_mtp_ = false;
  bool has_vision_ = false;
  bool has_prefix_cache_ = false;
  bool initialized_ = false;

  std::mt19937 rng_{2026};
};

} // namespace edgeng::models::qwen3_5
