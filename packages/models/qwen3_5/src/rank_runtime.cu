#include "runner_internal.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdio>
#include <cstring>

#ifdef EDGENG_HAS_COMM_PCIE
#include "edgeng/comm/pcie_dual.h"
#endif

namespace edgeng::models::qwen3_5 {

namespace {

template <typename KernelsT>
typename KernelsT::QuantAct alloc_quant_act(const KernelsT &kops,
                                            StaticArena &arena, int32_t M,
                                            int32_t K) {
  return kops.bind_act(arena.allocate(kops.act_data_bytes(M, K)),
                       arena.allocate(kops.act_scale_bytes(M, K)));
}

} // namespace

template <typename KernelsT> Qwen35EngineImpl<KernelsT>::~Qwen35EngineImpl() {
  prefix_cache_.synchronize_async_transfers();
  prefix_cache_.clear();
  workers_.stop();
  for (auto &rs : ranks_) {
    CudaDeviceGuard guard(rs.device_id);
    rs.graph_pool.clear();
  }
  ranks_.clear();
  comm_.reset();
  h_embed_uva_.reset();
}

template <typename KernelsT>
Status Qwen35EngineImpl<KernelsT>::init(const Qwen35EngineConfig &cfg) {
  if (initialized_)
    return Status::error(-1, "Qwen35Engine already initialized");
  eng_cfg_ = cfg;
  if (eng_cfg_.model_dir.empty()) {
    return Status::error(-1, "Qwen35EngineConfig::model_dir is empty");
  }
  if (eng_cfg_.device_ids.empty()) {
    eng_cfg_.device_ids = {0};
  }
  world_size_ = static_cast<int32_t>(eng_cfg_.device_ids.size());
  max_batch_slots_ = std::clamp(eng_cfg_.max_batch_slots, 1, kQwen35MaxBatch);
  max_chunk_tokens_ = std::clamp(eng_cfg_.max_chunk_tokens, 32, 2048);
  max_mtp_k_ = std::clamp(eng_cfg_.max_mtp_k, 0, kQwen35MaxMtpK);

  // 1. Load model config + open safetensors archive.
  EDGENG_TRY(load_qwen3_5_config(eng_cfg_.model_dir, cfg_));
  EDGENG_TRY(archive_.open_dir(eng_cfg_.model_dir));

  const bool ckpt_has_mtp =
      (cfg_.mtp_num_hidden_layers > 0) &&
      (archive_.find("mtp.fc.weight") != nullptr) &&
      (archive_.find("mtp.layers.0.self_attn.q_proj.weight") != nullptr);
  has_mtp_ = eng_cfg_.enable_mtp && ckpt_has_mtp;

  // 2. Probe DeviceMesh and resolve parallel plan.
  DeviceMesh mesh{};
  EDGENG_TRY(DeviceMesh::probe(eng_cfg_.device_ids, mesh));
  EDGENG_TRY(Qwen35ParallelPlanner::resolve(cfg_, mesh, eng_cfg_.parallel_plan,
                                            has_mtp_, plan_));

  // 3. Load embed_tokens into pinned Host UVA (zero-copy across all GPUs!).
  const SafetensorInfo *emb_t =
      archive_.find("model.language_model.embed_tokens.weight");
  if (!emb_t) {
    emb_t = archive_.find("model.embed_tokens.weight");
  }
  if (!emb_t || emb_t->dtype != DType::BF16 || emb_t->shape.size() != 2 ||
      emb_t->shape[0] != cfg_.vocab_size ||
      emb_t->shape[1] != cfg_.hidden_size) {
    return Status::error(-1, "Missing or invalid embed_tokens.weight");
  }
  const size_t emb_elems =
      static_cast<size_t>(cfg_.vocab_size) * cfg_.hidden_size;
  EDGENG_TRY(h_embed_uva_.allocate_for_devices(eng_cfg_.device_ids, emb_elems));
  std::memcpy(h_embed_uva_.host_data(), emb_t->data,
              emb_elems * sizeof(__nv_bfloat16));

  // 4. Create communicator if multi-GPU.
  if (world_size_ > 1) {
#ifdef EDGENG_HAS_COMM_PCIE
    if (CommFactoryRegistry::instance().list_backends().empty()) {
      CommFactoryRegistry::instance().register_backend(
          "pcie_dual", comm::create_pcie_dual_communicator);
    }
#endif
    CommConfig ccfg{};
    ccfg.device_ids = eng_cfg_.device_ids;
    ccfg.buffer_bytes = 64ULL * 1024 * 1024;
    ccfg.force_host_shm = eng_cfg_.force_host_shm;
    EDGENG_TRY(
        CommFactoryRegistry::instance().create("pcie_dual", ccfg, comm_));
    comm_name_ = comm_backend_kind_name(comm_->active_kind());
  } else {
    comm_name_ = "single_gpu";
  }

  // 5. Start 1-thread-per-GPU worker group.
  EDGENG_TRY(workers_.start(eng_cfg_.device_ids));

  // 6. Initialize rank states, allocate weight & fixed scratch arenas, and
  //    load sharded quantized weights in parallel across GPUs.
  ranks_.clear();
  for (int32_t r = 0; r < world_size_; ++r) {
    ranks_.emplace_back();
  }
  const int32_t max_W_batch = max_batch_slots_ * kQwen35MaxVerifyW;
  const int32_t max_T = std::max(max_chunk_tokens_, max_W_batch);

  auto st = workers_.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rs = ranks_[static_cast<size_t>(rank)];
    rs.rank = rank;
    rs.device_id = dev_id;
    rs.shard = plan_.ranks[static_cast<size_t>(rank)];
    rs.graph_pool.set_device(dev_id);
    EDGENG_TRY(rs.stream.create(dev_id));
    rs.d_embed_uva = h_embed_uva_.device_data(dev_id);

    const size_t est_w = Qwen35ParallelPlanner::estimate_rank_weight_bytes(
        cfg_, rs.shard, has_mtp_);
    const size_t w_arena_bytes =
        est_w + std::max<size_t>(est_w / 12, 128ULL * 1024 * 1024);
    EDGENG_TRY(rs.weight_arena.init(dev_id, w_arena_bytes));
    EDGENG_TRY(load_qwen3_5_rank_weights(kops_, archive_, cfg_, rs.shard,
                                         rs.weight_arena, rs.weights,
                                         rs.stream.get(), has_mtp_));

    const int32_t H = cfg_.hidden_size;
    const int32_t D = cfg_.head_dim;
    const int32_t hk_l = rs.shard.gdn_k_head_count;
    const int32_t hv_l = rs.shard.gdn_v_head_count;
    const int32_t dk_l = hk_l * cfg_.linear_key_head_dim;
    const int32_t dv_l = hv_l * cfg_.linear_value_head_dim;
    const int32_t dqkv_l = 2 * dk_l + dv_l;
    const int32_t qkvzab_dim = dqkv_l + dv_l + 2 * hv_l;
    const int32_t hq_l = rs.shard.attn_q_head_count;
    const int32_t hkv_l = rs.shard.attn_kv_head_count;
    const int32_t q_mult = cfg_.attn_output_gate ? 2 : 1;
    const int32_t qgkv_dim = (q_mult * hq_l + 2 * hkv_l) * D;
    const int32_t inter_l = rs.shard.mlp_inter_count;
    const int32_t max_proj_n = std::max({qkvzab_dim, qgkv_dim, 2 * inter_l});
    const int32_t max_lin_splitk_n =
        rs.weights.lm_head_is_nvfp4
            ? max_proj_n
            : std::max(max_proj_n, rs.weights.vocab_local);
    const int32_t num_gdn = cfg_.num_gdn_layers();
    const int32_t num_chunks = (max_T + 31) / 32;

    const size_t per_slot_gdn_bytes =
        static_cast<size_t>(num_gdn) *
        (static_cast<size_t>(hv_l) * 128 * 128 * sizeof(float) +
         static_cast<size_t>(dqkv_l) * 3 * sizeof(__nv_bfloat16) +
         static_cast<size_t>(kQwen35MaxVerifyW) *
             (static_cast<size_t>(dqkv_l) * sizeof(__nv_bfloat16) +
              (2 * static_cast<size_t>(dk_l) + 2 * static_cast<size_t>(dv_l) +
               2 * static_cast<size_t>(hv_l)) *
                  sizeof(float)));

    const size_t scratch_bytes =
        static_cast<size_t>(max_batch_slots_) *
            (per_slot_gdn_bytes + 4ULL * 1024 * 1024) +
        static_cast<size_t>(max_T) * (2 * H + max_proj_n + hq_l * D + inter_l) *
            sizeof(__nv_bfloat16) +
        static_cast<size_t>(max_W_batch) * rs.weights.vocab_local *
            sizeof(__nv_bfloat16) +
        static_cast<size_t>(max_W_batch) * max_lin_splitk_n * 8 *
            sizeof(float) +
        static_cast<size_t>(max_W_batch) * hq_l * 64 * D * sizeof(float) +
        128ULL * 1024 * 1024;
    EDGENG_TRY(rs.scratch_arena.init(dev_id, scratch_bytes));

    StaticArena &a = rs.scratch_arena;
    rs.d_hidden = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
    rs.d_proj_out =
        a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * max_proj_n);
    rs.d_attn_out =
        a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * hq_l * D);
    rs.d_sub_out = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
    rs.d_mlp_inter =
        a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * inter_l);
    rs.d_mtp_2h =
        a.alloc<__nv_bfloat16>(static_cast<size_t>(kQwen35MtpChunk) * 2 * H);
    rs.d_mtp_hidden =
        a.alloc<__nv_bfloat16>(static_cast<size_t>(kQwen35MtpChunk) * H);
    rs.d_mtp_emb =
        a.alloc<__nv_bfloat16>(static_cast<size_t>(kQwen35MtpChunk) * H);
    rs.d_logits = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_W_batch) *
                                         rs.weights.vocab_local);

    rs.act_h = alloc_quant_act(kops_, a, max_T, H);
    rs.act_2h = alloc_quant_act(kops_, a, kQwen35MtpChunk, 2 * H);
    rs.act_gdn_out = alloc_quant_act(kops_, a, max_T, dv_l);
    rs.act_attn_out = alloc_quant_act(kops_, a, max_T, hq_l * D);
    rs.act_mlp_inter = alloc_quant_act(kops_, a, max_T, inter_l);

    rs.linear_ws.splitk_acc_elems =
        static_cast<size_t>(max_W_batch) * max_lin_splitk_n * 8;
    rs.linear_ws.splitk_acc = a.alloc<float>(rs.linear_ws.splitk_acc_elems);

    rs.nvfp4_ws.inter_bf16 = rs.d_mlp_inter;
    rs.nvfp4_ws.inter_bf16_elems = static_cast<size_t>(max_T) * inter_l;

    rs.gdn_ws.q_f32 = a.alloc<float>(static_cast<size_t>(max_T) * dk_l);
    rs.gdn_ws.k_f32 = a.alloc<float>(static_cast<size_t>(max_T) * dk_l);
    rs.gdn_ws.v_f32 = a.alloc<float>(static_cast<size_t>(max_T) * dv_l);
    rs.gdn_ws.alpha_f32 = a.alloc<float>(static_cast<size_t>(max_T) * hv_l);
    rs.gdn_ws.beta_f32 = a.alloc<float>(static_cast<size_t>(max_T) * hv_l);
    rs.gdn_ws.o_f32 = a.alloc<float>(static_cast<size_t>(max_T) * dv_l);
    rs.gdn_ws.chunk_w_bf16 =
        a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * dv_l);
    rs.gdn_ws.chunk_u_bf16 =
        a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * dv_l);
    rs.gdn_ws.chunk_l_bf16 = a.alloc<__nv_bfloat16>(
        static_cast<size_t>(num_chunks) * hv_l * 32 * 32);
    rs.gdn_ws.chunk_g_f32 = a.alloc<float>(static_cast<size_t>(max_T) * hv_l);

    rs.attn_ws.max_tokens = max_W_batch;
    rs.attn_ws.max_splits = 64;
    rs.attn_ws.split_o = a.alloc<float>(static_cast<size_t>(max_W_batch) *
                                        hq_l * rs.attn_ws.max_splits * D);
    rs.attn_ws.split_m = a.alloc<float>(static_cast<size_t>(max_W_batch) *
                                        hq_l * rs.attn_ws.max_splits);
    rs.attn_ws.split_l = a.alloc<float>(static_cast<size_t>(max_W_batch) *
                                        hq_l * rs.attn_ws.max_splits);
    rs.d_q_quant =
        a.template alloc<KvElem>(static_cast<size_t>(max_T) * hq_l * D);
    rs.d_q_scales =
        a.template alloc<KvScale>(static_cast<size_t>(max_T) * hq_l);

    rs.d_local_pkts =
        a.alloc<kernels::LocalTopKPacket>(static_cast<size_t>(max_W_batch));
    rs.d_all_pkts =
        a.alloc<kernels::LocalTopKPacket>(static_cast<size_t>(2 * max_W_batch));
    rs.d_empty_pkts =
        a.alloc<kernels::LocalTopKPacket>(static_cast<size_t>(max_W_batch));
    rs.d_topk_ws =
        a.alloc<kernels::LocalTopKWorkspace>(static_cast<size_t>(max_W_batch));
    rs.d_token_ids = a.alloc<int32_t>(static_cast<size_t>(max_T));
    rs.d_pos_ids = a.alloc<int32_t>(static_cast<size_t>(3 * max_T));
    rs.d_step_in = a.alloc<Qwen35StepInputPack>(1);
    rs.d_step_out = a.alloc<Qwen35StepOutputPack>(1);
    if (!rs.d_step_in || !rs.d_step_out) {
      return Status::oom("Qwen3.5 packed step control buffers OOM");
    }
    rs.d_step_token_ids = rs.d_step_in->token_ids;
    rs.d_kv_lens_before = rs.d_step_in->kv_lens_before;
    rs.d_pos_bases = rs.d_step_in->pos_bases;
    rs.d_mtp_kv_before = rs.d_step_in->mtp_kv_before;
    rs.d_mtp_pos_before = rs.d_step_in->mtp_pos_before;
    rs.d_temperatures = rs.d_step_in->temperatures;
    rs.d_top_ps = rs.d_step_in->top_ps;
    rs.d_top_ks = rs.d_step_in->top_ks;
    rs.d_rand_u = rs.d_step_in->rand_u;
    rs.d_rand_u_resample = rs.d_step_in->rand_u_resample;
    rs.d_draft_rand_u = rs.d_step_in->draft_rand_u;
    rs.d_draft_probs =
        a.alloc<float>(static_cast<size_t>(kQwen35MaxBatch) * kQwen35MaxMtpK);
    rs.d_draft_cand_ids =
        a.alloc<int32_t>(static_cast<size_t>(kQwen35MaxBatch) * kQwen35MaxMtpK *
                         kernels::kTp2MergedTopK);
    rs.d_draft_q_rows =
        a.alloc<float>(static_cast<size_t>(kQwen35MaxBatch) * kQwen35MaxMtpK *
                       kernels::kTp2MergedTopK);
    rs.d_accepted_tokens = rs.d_step_out->accepted_tokens;
    rs.d_num_accept = rs.d_step_out->num_accept;
    rs.d_stop_flag = rs.d_step_out->stop_flag;
    rs.d_accept_minus1 = a.alloc<int32_t>(kQwen35MaxBatch);
    rs.d_mtp_step_toks =
        a.alloc<int32_t>(static_cast<size_t>(kQwen35MaxBatch) * kQwen35MaxMtpK);
    rs.d_mtp_dummy_accept = a.alloc<int32_t>(kQwen35MaxBatch);

    rs.slots.resize(static_cast<size_t>(max_batch_slots_));
    std::vector<std::vector<kernels::GdnLayerCommitPointers>> all_commit_ptrs(
        static_cast<size_t>(max_batch_slots_));
    const size_t gdn_s_layer_elems = static_cast<size_t>(hv_l) * 128 * 128;
    const size_t gdn_conv_layer_elems = static_cast<size_t>(dqkv_l) * 3;
    for (int32_t s = 0; s < max_batch_slots_; ++s) {
      auto &sl = rs.slots[static_cast<size_t>(s)];
      sl.gdn_s_base =
          a.alloc<float>(static_cast<size_t>(num_gdn) * gdn_s_layer_elems);
      sl.gdn_conv_base = a.alloc<__nv_bfloat16>(static_cast<size_t>(num_gdn) *
                                                gdn_conv_layer_elems);
      if (!sl.gdn_s_base || !sl.gdn_conv_base) {
        return Status::oom("Qwen3.5 contiguous slot GDN state OOM");
      }
      sl.gdn_s.resize(static_cast<size_t>(num_gdn));
      sl.gdn_conv.resize(static_cast<size_t>(num_gdn));
      sl.gdn_qkv_save.resize(static_cast<size_t>(num_gdn));
      sl.gdn_q_save.resize(static_cast<size_t>(num_gdn));
      sl.gdn_k_save.resize(static_cast<size_t>(num_gdn));
      sl.gdn_v_save.resize(static_cast<size_t>(num_gdn));
      sl.gdn_alpha_save.resize(static_cast<size_t>(num_gdn));
      sl.gdn_beta_save.resize(static_cast<size_t>(num_gdn));
      sl.gdn_o_save.resize(static_cast<size_t>(num_gdn));
      auto &h_commit_ptrs = all_commit_ptrs[static_cast<size_t>(s)];
      h_commit_ptrs.resize(static_cast<size_t>(num_gdn));
      for (int32_t g = 0; g < num_gdn; ++g) {
        sl.gdn_s[g] =
            sl.gdn_s_base + static_cast<size_t>(g) * gdn_s_layer_elems;
        sl.gdn_conv[g] =
            sl.gdn_conv_base + static_cast<size_t>(g) * gdn_conv_layer_elems;
        sl.gdn_qkv_save[g] = a.alloc<__nv_bfloat16>(
            static_cast<size_t>(kQwen35MaxVerifyW) * dqkv_l);
        sl.gdn_q_save[g] =
            a.alloc<float>(static_cast<size_t>(kQwen35MaxVerifyW) * dk_l);
        sl.gdn_k_save[g] =
            a.alloc<float>(static_cast<size_t>(kQwen35MaxVerifyW) * dk_l);
        sl.gdn_v_save[g] =
            a.alloc<float>(static_cast<size_t>(kQwen35MaxVerifyW) * dv_l);
        sl.gdn_alpha_save[g] =
            a.alloc<float>(static_cast<size_t>(kQwen35MaxVerifyW) * hv_l);
        sl.gdn_beta_save[g] =
            a.alloc<float>(static_cast<size_t>(kQwen35MaxVerifyW) * hv_l);
        sl.gdn_o_save[g] =
            a.alloc<float>(static_cast<size_t>(kQwen35MaxVerifyW) * dv_l);
        auto &cp = h_commit_ptrs[static_cast<size_t>(g)];
        cp.conv_state = sl.gdn_conv[g];
        cp.qkv_raw_save = sl.gdn_qkv_save[g];
        cp.state_s = sl.gdn_s[g];
        cp.k_f32 = sl.gdn_k_save[g];
        cp.v_f32 = sl.gdn_v_save[g];
        cp.alpha_f32 = sl.gdn_alpha_save[g];
        cp.beta_f32 = sl.gdn_beta_save[g];
      }
      sl.d_gdn_commit_ptrs = a.alloc<kernels::GdnLayerCommitPointers>(
          static_cast<size_t>(num_gdn));
      if (!sl.d_gdn_commit_ptrs) {
        return Status::oom("Qwen3.5 GDN commit pointer table OOM");
      }
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(sl.d_gdn_commit_ptrs, h_commit_ptrs.data(),
                          static_cast<size_t>(num_gdn) *
                              sizeof(kernels::GdnLayerCommitPointers),
                          cudaMemcpyHostToDevice, rs.stream.get()));
      sl.d_last_hidden = a.alloc<__nv_bfloat16>(static_cast<size_t>(H));
    }

    if (!rs.d_logits || !rs.linear_ws.splitk_acc || !rs.attn_ws.split_o ||
        !rs.d_empty_pkts || !rs.d_draft_q_rows ||
        !rs.slots.back().d_last_hidden) {
      return Status::oom("Qwen3.5 fixed scratch arena OOM");
    }

    EDGENG_TRY(launch_fill_empty_topk_packets(rs.d_empty_pkts, max_W_batch,
                                              rs.stream.get()));

    EDGENG_TRY(rs.h_step_in.allocate(1));
    EDGENG_TRY(rs.h_step_out.allocate(1));
    EDGENG_TRY(rs.h_accepted_tokens.allocate(static_cast<size_t>(max_W_batch)));
    EDGENG_TRY(rs.h_token_ids.allocate(static_cast<size_t>(max_T)));
    EDGENG_TRY(rs.h_pos_ids.allocate(static_cast<size_t>(3 * max_T)));
    EDGENG_TRY(rs.h_temperatures.allocate(kQwen35MaxBatch));
    EDGENG_TRY(rs.h_top_ps.allocate(kQwen35MaxBatch));
    EDGENG_TRY(rs.h_top_ks.allocate(kQwen35MaxBatch));
    EDGENG_TRY(rs.h_rand_u.allocate(static_cast<size_t>(max_W_batch)));
    EDGENG_TRY(rs.h_rand_u_resample.allocate(static_cast<size_t>(max_W_batch)));

    EDGENG_CUDA_CHECK(cudaStreamSynchronize(rs.stream.get()));
    return Status::ok();
  });
  EDGENG_TRY(st);

  // 7. Optional Shared 27L Qwen Vision Transformer (PP2 across dual GPUs or
  //    single-GPU when world_size == 1).
  if (eng_cfg_.enable_vision &&
      archive_.has("model.visual.patch_embed.proj.weight")) {
    vision_cfg_.out_hidden_size = cfg_.hidden_size;
    EDGENG_TRY(load_qwen_vision_config(eng_cfg_.model_dir, vision_cfg_));
    const int sec_dev = (world_size_ >= 2) ? eng_cfg_.device_ids[1] : -1;
    EDGENG_TRY(vision_encoder_.init(archive_, vision_cfg_,
                                    eng_cfg_.device_ids[0], 6400, sec_dev));
    has_vision_ = vision_encoder_.is_initialized();
  }

  // Release mmap page-cache pages now that all LLM + ViT weights & embed_tokens
  // are resident in GPU arenas and pinned UVA!
  archive_.advise_dontneed_except({});

  // 8. Phase 2 Memory Plan: derive Unified GPU KV Pool + Prefix Cache budgets.
  const int32_t num_kv_layers =
      cfg_.num_full_attn_layers() + (has_mtp_ ? 1 : 0);
  const int32_t hkv_l = plan_.ranks[0].attn_kv_head_count;
  const int32_t D = cfg_.head_dim;
  const size_t kv_bytes_per_page =
      static_cast<size_t>(num_kv_layers) * hkv_l * kQwen35PageSize *
      (2 * static_cast<size_t>(D) * sizeof(KvElem) + 2 * sizeof(KvScale));

  size_t min_avail_kv_bytes = SIZE_MAX;
  size_t min_target_bytes = SIZE_MAX;
  size_t max_fixed_bytes = 0;
  constexpr size_t kCudaGraphAndDriverHeadroom = 384ULL * 1024 * 1024;

  for (int32_t r = 0; r < world_size_; ++r) {
    CudaDeviceGuard guard(ranks_[static_cast<size_t>(r)].device_id);
    size_t free_b = 0;
    size_t total_b = 0;
    EDGENG_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const size_t used_b = total_b - free_b;

    size_t cap_b = 0;
    if (static_cast<size_t>(r) < eng_cfg_.max_vram_bytes_per_gpu.size() &&
        eng_cfg_.max_vram_bytes_per_gpu[static_cast<size_t>(r)] > 0) {
      cap_b = eng_cfg_.max_vram_bytes_per_gpu[static_cast<size_t>(r)];
    } else if (eng_cfg_.max_vram_bytes > 0) {
      cap_b = eng_cfg_.max_vram_bytes;
    } else {
      cap_b = static_cast<size_t>(
          static_cast<double>(total_b) *
          std::clamp(eng_cfg_.gpu_memory_utilization, 0.50f, 0.98f));
    }
    cap_b = std::min<size_t>(cap_b, total_b - 256ULL * 1024 * 1024);
    const size_t kv_budget =
        (cap_b > used_b + kCudaGraphAndDriverHeadroom)
            ? (cap_b - used_b - kCudaGraphAndDriverHeadroom)
            : (64ULL * 1024 * 1024);
    min_avail_kv_bytes = std::min(min_avail_kv_bytes, kv_budget);
    min_target_bytes = std::min(min_target_bytes, cap_b);
    max_fixed_bytes = std::max(max_fixed_bytes, used_b);
  }

  // Reserve space for Tier-1 GPU Prefix Cache recurrent snapshots (~77
  // MiB/snap) before sizing the Unified GPU KV page pool.
  Qwen35PrefixRankDesc sample_rd{};
  sample_rd.num_gdn_layers = cfg_.num_gdn_layers();
  sample_rd.gdn_hv_local = plan_.ranks[0].gdn_v_head_count;
  sample_rd.gdn_dqkv_local =
      (2 * plan_.ranks[0].gdn_k_head_count + plan_.ranks[0].gdn_v_head_count) *
      cfg_.linear_key_head_dim;
  sample_rd.hidden_size = cfg_.hidden_size;
  sample_rd.num_kv_layers = num_kv_layers;
  sample_rd.attn_hkv_local = hkv_l;
  sample_rd.attn_head_dim = D;
  sample_rd.kv_elem_bytes = sizeof(KvElem);
  sample_rd.kv_scale_bytes = sizeof(KvScale);
  const size_t per_snap_bytes = Qwen35PrefixCache::estimate_gpu_snapshot_bytes(
      sample_rd, kQwen35PageSize);

  int32_t gpu_prefix_snaps = 0;
  size_t snap_reserve_bytes = 0;
  if (eng_cfg_.enable_prefix_cache) {
    const int32_t req = (eng_cfg_.prefix_cache_gpu_entries > 0)
                            ? eng_cfg_.prefix_cache_gpu_entries
                            : 4;
    const int32_t max_fit = static_cast<int32_t>(
        (min_avail_kv_bytes / 5) / std::max<size_t>(per_snap_bytes, 1ULL));
    gpu_prefix_snaps = std::clamp(req, 0, std::max<int32_t>(0, max_fit));
    if (gpu_prefix_snaps > 0) {
      snap_reserve_bytes =
          static_cast<size_t>(gpu_prefix_snaps) * per_snap_bytes +
          24ULL * 1024 * 1024;
    }
  }
  const size_t kv_pool_budget =
      (min_avail_kv_bytes > snap_reserve_bytes + 64ULL * 1024 * 1024)
          ? (min_avail_kv_bytes - snap_reserve_bytes)
          : (64ULL * 1024 * 1024);

  int32_t total_pages =
      static_cast<int32_t>((kv_pool_budget * 96 / 100) / kv_bytes_per_page);
  const int32_t max_model_pages =
      (cfg_.max_position_embeddings + kQwen35PageSize - 1) / kQwen35PageSize;
  int32_t target_seq_pages =
      (eng_cfg_.max_seq_len > 0)
          ? ((std::min(eng_cfg_.max_seq_len, cfg_.max_position_embeddings) +
              kQwen35PageSize - 1) /
             kQwen35PageSize)
          : max_model_pages;
  if (eng_cfg_.max_seq_len > 0) {
    const int32_t desired_pool =
        std::min(total_pages, std::max(target_seq_pages,
                                       target_seq_pages * max_batch_slots_));
    total_pages = std::max(64, desired_pool);
  } else {
    total_pages = std::max(64, total_pages);
  }

  max_pages_per_seq_ = std::min(total_pages, target_seq_pages);
  const int32_t eff_max_seq = std::min(cfg_.max_position_embeddings,
                                       max_pages_per_seq_ * kQwen35PageSize);

  const size_t page_table_bytes = static_cast<size_t>(max_batch_slots_) *
                                  static_cast<size_t>(max_pages_per_seq_) *
                                  sizeof(int32_t);
  const size_t kv_arena_bytes =
      static_cast<size_t>(total_pages) * kv_bytes_per_page + page_table_bytes +
      32ULL * 1024 * 1024;

  st = workers_.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rs = ranks_[static_cast<size_t>(rank)];
    EDGENG_TRY(rs.kv_arena.init(dev_id, kv_arena_bytes));
    rs.num_kv_layers = num_kv_layers;
    rs.total_kv_pages = total_pages;
    rs.kv_layers.resize(static_cast<size_t>(num_kv_layers));
    const size_t kv_elems =
        static_cast<size_t>(total_pages) * hkv_l * kQwen35PageSize * D;
    const size_t sc_elems =
        static_cast<size_t>(total_pages) * hkv_l * kQwen35PageSize;
    for (int32_t l = 0; l < num_kv_layers; ++l) {
      auto &kv = rs.kv_layers[static_cast<size_t>(l)];
      kv.num_kv_heads = hkv_l;
      kv.head_dim = D;
      kv.page_size = kQwen35PageSize;
      kv.k_cache = rs.kv_arena.template alloc<KvElem>(kv_elems);
      kv.k_scales = rs.kv_arena.template alloc<KvScale>(sc_elems);
      kv.v_cache = rs.kv_arena.template alloc<KvElem>(kv_elems);
      kv.v_scales = rs.kv_arena.template alloc<KvScale>(sc_elems);
      if (!kv.k_cache || !kv.k_scales || !kv.v_cache || !kv.v_scales) {
        return Status::oom("Qwen3.5 KV arena OOM");
      }
    }
    for (int32_t s = 0; s < max_batch_slots_; ++s) {
      rs.slots[static_cast<size_t>(s)].d_page_table =
          rs.kv_arena.template alloc<int32_t>(
              static_cast<size_t>(max_pages_per_seq_));
      if (!rs.slots[static_cast<size_t>(s)].d_page_table) {
        return Status::oom("Qwen3.5 page_table allocation OOM");
      }
    }
    return Status::ok();
  });
  EDGENG_TRY(st);

  // 9. Initialize unified Qwen35PrefixCache (owns physical GPU KV page
  //    refcounts + Tier-1 GPU snapshots + optional Tier-2 Pinned Host spill).
  std::vector<Qwen35PrefixRankDesc> pc_ranks(static_cast<size_t>(world_size_));
  for (int32_t r = 0; r < world_size_; ++r) {
    auto &rs = ranks_[static_cast<size_t>(r)];
    auto &rd = pc_ranks[static_cast<size_t>(r)];
    rd.rank = r;
    rd.device_id = rs.device_id;
    rd.num_gdn_layers = cfg_.num_gdn_layers();
    rd.gdn_hv_local = rs.shard.gdn_v_head_count;
    rd.gdn_dqkv_local =
        (2 * rs.shard.gdn_k_head_count + rs.shard.gdn_v_head_count) *
        cfg_.linear_key_head_dim;
    rd.hidden_size = cfg_.hidden_size;
    rd.num_kv_layers = num_kv_layers;
    rd.num_main_kv_layers = cfg_.num_full_attn_layers();
    rd.attn_hkv_local = hkv_l;
    rd.attn_head_dim = D;
    rd.kv_elem_bytes = sizeof(KvElem);
    rd.kv_scale_bytes = sizeof(KvScale);
    rd.k_cache.resize(static_cast<size_t>(num_kv_layers));
    rd.v_cache.resize(static_cast<size_t>(num_kv_layers));
    rd.k_scales.resize(static_cast<size_t>(num_kv_layers));
    rd.v_scales.resize(static_cast<size_t>(num_kv_layers));
    for (int32_t l = 0; l < num_kv_layers; ++l) {
      rd.k_cache[l] = reinterpret_cast<uint8_t *>(rs.kv_layers[l].k_cache);
      rd.v_cache[l] = reinterpret_cast<uint8_t *>(rs.kv_layers[l].v_cache);
      rd.k_scales[l] = reinterpret_cast<uint8_t *>(rs.kv_layers[l].k_scales);
      rd.v_scales[l] = reinterpret_cast<uint8_t *>(rs.kv_layers[l].v_scales);
    }
    rd.slot_gdn_s.resize(static_cast<size_t>(max_batch_slots_));
    rd.slot_gdn_conv.resize(static_cast<size_t>(max_batch_slots_));
    rd.slot_last_hidden.resize(static_cast<size_t>(max_batch_slots_));
    rd.slot_gdn_contiguous = true;
    for (int32_t s = 0; s < max_batch_slots_; ++s) {
      rd.slot_gdn_s[s] = rs.slots[s].gdn_s;
      rd.slot_gdn_conv[s] = rs.slots[s].gdn_conv;
      rd.slot_last_hidden[s] = rs.slots[s].d_last_hidden;
    }
  }

  int32_t host_snaps = 0;
  int32_t host_kv_pages = 0;
  if (eng_cfg_.enable_prefix_cache && gpu_prefix_snaps > 0 &&
      eng_cfg_.host_kv_cache_bytes != 0) {
    const size_t host_budget =
        (eng_cfg_.host_kv_cache_bytes > 0)
            ? static_cast<size_t>(eng_cfg_.host_kv_cache_bytes)
            : (2ULL * 1024 * 1024 * 1024);
    const size_t snap_all =
        static_cast<size_t>(world_size_) * (per_snap_bytes - kv_bytes_per_page);
    const size_t page_all =
        static_cast<size_t>(world_size_) * kv_bytes_per_page;
    if (host_budget >= snap_all + 64 * page_all) {
      host_snaps = std::clamp<int32_t>(
          static_cast<int32_t>((host_budget / 3) /
                               std::max<size_t>(snap_all, 1ULL)),
          1, 16);
      const size_t rem =
          host_budget - static_cast<size_t>(host_snaps) * snap_all;
      host_kv_pages =
          static_cast<int32_t>(rem / std::max<size_t>(page_all, 1ULL));
    }
  }

  Qwen35PrefixCacheConfig pc_cfg{};
  pc_cfg.enabled = eng_cfg_.enable_prefix_cache && (gpu_prefix_snaps > 0);
  pc_cfg.total_gpu_kv_pages = total_pages;
  pc_cfg.max_gpu_entries = gpu_prefix_snaps;
  pc_cfg.max_host_entries = host_snaps;
  pc_cfg.max_host_kv_pages = host_kv_pages;
  pc_cfg.min_prefix_tokens = 32;
  pc_cfg.page_size = kQwen35PageSize;
  EDGENG_TRY(prefix_cache_.init(pc_cfg, pc_ranks));
  has_prefix_cache_ = pc_cfg.enabled;

  slots_.resize(static_cast<size_t>(max_batch_slots_));

  mem_plan_.per_gpu_target_bytes = min_target_bytes;
  mem_plan_.per_gpu_fixed_bytes = max_fixed_bytes;
  mem_plan_.per_gpu_kv_pool_bytes =
      static_cast<size_t>(total_pages) * kv_bytes_per_page;
  mem_plan_.gpu_total_kv_pages = total_pages;
  mem_plan_.effective_max_seq_len = eff_max_seq;
  mem_plan_.gpu_prefix_snapshots = gpu_prefix_snaps;
  mem_plan_.host_kv_pool_bytes_total = prefix_cache_.stats().host_bytes_total;
  mem_plan_.host_prefix_snapshots =
      (mem_plan_.host_kv_pool_bytes_total > 0) ? host_snaps : 0;
  mem_plan_.host_prefix_kv_pages =
      (mem_plan_.host_kv_pool_bytes_total > 0) ? host_kv_pages : 0;

  initialized_ = true;
  return Status::ok();
}

template <typename KernelsT> Status Qwen35EngineImpl<KernelsT>::warmup() {
  if (!initialized_)
    return Status::error(-1, "Qwen35Engine not initialized");
  int32_t slot = -1;
  EDGENG_TRY(acquire_slot(slot));

  // Warm up MMA prefill (T >= 32), Chunk-32 WY GDN, PagedAttn prefill, and
  // MTP KV-only catch-up with a full 512-token dummy chunk, then capture both
  // K=max_mtp_k and K=0 decode CUDA Graphs, and warm up 27L ViT if present.
  const int32_t warmup_len =
      std::min({max_chunk_tokens_, 512,
                std::max<int32_t>(4, mem_plan_.effective_max_seq_len - 16)});
  std::vector<int32_t> dummy(static_cast<size_t>(warmup_len));
  for (int32_t i = 0; i < warmup_len; ++i) {
    dummy[static_cast<size_t>(i)] = 1 + (i % 100);
  }
  int32_t first_tok = 0;
  Status st = prefill_multimodal(slot, dummy.data(), warmup_len, {}, first_tok,
                                 nullptr, 0.0f, 1.0f, 0);
  if (st.is_ok()) {
    std::vector<int32_t> acc;
    if (has_mtp_ && max_mtp_k_ > 0) {
      st = step_decode(slot, max_mtp_k_, acc, nullptr, 0.0f, 1.0f, 0);
    }
    if (st.is_ok()) {
      st = step_decode(slot, 0, acc, nullptr, 0.0f, 1.0f, 0);
    }
  }
  if (st.is_ok() && has_vision_) {
    const int32_t merge = vision_cfg_.spatial_merge_size;
    const std::array<int32_t, 3> g = {1, merge, merge};
    std::vector<uint16_t> pix(
        static_cast<size_t>(merge * merge) * vision_cfg_.patch_input_dim(), 0);
    std::vector<uint16_t> vis_out;
    st = vision_encoder_.encode_image(pix.data(), g, /*image_hash=*/0, vis_out);
  }
  release_slot(slot);
  if (has_prefix_cache_) {
    prefix_cache_.clear();
  }
  return st;
}

template <typename KernelsT>
Status Qwen35EngineImpl<KernelsT>::acquire_slot(int32_t &slot_id_out) {
  for (int32_t s = 0; s < max_batch_slots_; ++s) {
    if (!slots_[static_cast<size_t>(s)].in_use) {
      slots_[static_cast<size_t>(s)].in_use = true;
      reset_slot(s);
      slot_id_out = s;
      return Status::ok();
    }
  }
  return Status::error(-1, "No free batch slot available");
}

template <typename KernelsT>
void Qwen35EngineImpl<KernelsT>::release_slot(int32_t slot_id) {
  if (slot_id < 0 || slot_id >= max_batch_slots_)
    return;
  reset_slot(slot_id);
  slots_[static_cast<size_t>(slot_id)].in_use = false;
}

template <typename KernelsT>
void Qwen35EngineImpl<KernelsT>::reset_slot(int32_t slot_id) {
  if (slot_id < 0 || slot_id >= max_batch_slots_)
    return;
  free_slot_pages(slot_id);
  auto &slot = slots_[static_cast<size_t>(slot_id)];
  slot.seq_len = 0;
  slot.mtp_kv_len = 0;
  slot.mrope_pos_delta = 0;
  slot.last_token = 0;
  slot.token_history.clear();
  slot.active_images.clear();
  if (slot.pending_prefill.active &&
      !slot.pending_prefill.restore_evts.empty()) {
    prefix_cache_.synchronize_async_transfers();
  }
  slot.pending_prefill = PendingPrefill{};

  if (!initialized_)
    return;
  const int32_t num_gdn = cfg_.num_gdn_layers();
  (void)workers_.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rs = ranks_[static_cast<size_t>(rank)];
    auto &sl = rs.slots[static_cast<size_t>(slot_id)];
    cudaStream_t stream = rs.stream.get();
    const int32_t hv_l = rs.shard.gdn_v_head_count;
    const int32_t dqkv_l =
        (2 * rs.shard.gdn_k_head_count + hv_l) * cfg_.linear_key_head_dim;
    EDGENG_CUDA_CHECK(cudaMemsetAsync(sl.gdn_s_base, 0,
                                      static_cast<size_t>(num_gdn) * hv_l *
                                          128 * 128 * sizeof(float),
                                      stream));
    EDGENG_CUDA_CHECK(cudaMemsetAsync(sl.gdn_conv_base, 0,
                                      static_cast<size_t>(num_gdn) * dqkv_l *
                                          3 * sizeof(__nv_bfloat16),
                                      stream));
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(stream));
    return Status::ok();
  });
}

template <typename KernelsT>
Status Qwen35EngineImpl<KernelsT>::upload_slot_page_table(int32_t slot_id,
                                                          int32_t begin_page) {
  auto &slot = slots_[static_cast<size_t>(slot_id)];
  const int32_t total = static_cast<int32_t>(slot.page_table_host.size());
  if (begin_page >= total)
    return Status::ok();
  const int32_t count = total - begin_page;
  return workers_.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rs = ranks_[static_cast<size_t>(rank)];
    auto &sl = rs.slots[static_cast<size_t>(slot_id)];
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(
        sl.d_page_table + begin_page, slot.page_table_host.data() + begin_page,
        static_cast<size_t>(count) * sizeof(int32_t), cudaMemcpyHostToDevice,
        rs.stream.get()));
    return Status::ok();
  });
}

template <typename KernelsT>
Status Qwen35EngineImpl<KernelsT>::ensure_slot_pages(int32_t slot_id,
                                                     int32_t needed_len) {
  auto &slot = slots_[static_cast<size_t>(slot_id)];
  const int32_t needed_pages =
      (needed_len + kQwen35PageSize - 1) / kQwen35PageSize;
  if (needed_pages > max_pages_per_seq_) {
    return Status::oom("Sequence exceeds max_pages_per_seq");
  }
  const int32_t cur_pages = static_cast<int32_t>(slot.page_table_host.size());
  if (needed_pages <= cur_pages)
    return Status::ok();

  std::vector<int32_t> fresh;
  EDGENG_TRY(prefix_cache_.allocate_pages(needed_pages - cur_pages, fresh));
  slot.page_table_host.insert(slot.page_table_host.end(), fresh.begin(),
                              fresh.end());
  return upload_slot_page_table(slot_id, cur_pages);
}

template <typename KernelsT>
void Qwen35EngineImpl<KernelsT>::free_slot_pages(int32_t slot_id) {
  auto &slot = slots_[static_cast<size_t>(slot_id)];
  if (!slot.page_table_host.empty()) {
    prefix_cache_.release_pages(slot.page_table_host);
    slot.page_table_host.clear();
  }
}

// ---------------------------------------------------------------------------
// Qwen35Engine public pImpl wrapper with compile-time architecture dispatch.
// ---------------------------------------------------------------------------

namespace {

template <typename KernelsT>
concept Qwen35SupportedKernels =
    std::derived_from<KernelsT,
                      kernels::Nvfp4LinearOpsBase<typename KernelsT::Traits>> &&
    std::derived_from<KernelsT,
                      kernels::PagedAttnOpsBase<typename KernelsT::Traits>> &&
    std::derived_from<KernelsT, kernels::GdnOpsBase<typename KernelsT::Traits>>;

} // namespace

Qwen35Engine::Qwen35Engine() = default;
Qwen35Engine::~Qwen35Engine() = default;

Status Qwen35Engine::init(const Qwen35EngineConfig &cfg) {
  const int dev_id = cfg.device_ids.empty() ? 0 : cfg.device_ids[0];
  return kernels::dispatch_device_arch(dev_id, [&](const auto &kops) -> Status {
    using KernelsT = std::decay_t<decltype(kops)>;
    if constexpr (Qwen35SupportedKernels<KernelsT>) {
      auto impl = std::make_unique<Qwen35EngineImpl<KernelsT>>(kops);
      EDGENG_TRY(impl->init(cfg));
      impl_ = std::move(impl);
      return Status::ok();
    } else {
      return Status::error(-1, "Model 'qwen3_5' does not support kernel "
                               "backend '" +
                                   std::string(KernelsT::arch_name()) + "'");
    }
  });
}

Status Qwen35Engine::warmup() {
  return impl_ ? impl_->warmup() : Status::error(-1, "Not initialized");
}
void Qwen35Engine::set_rng_seed(uint64_t seed) {
  if (impl_)
    impl_->set_rng_seed(seed);
}
Status Qwen35Engine::acquire_slot(int32_t &slot_id_out) {
  return impl_ ? impl_->acquire_slot(slot_id_out)
               : Status::error(-1, "Not initialized");
}
void Qwen35Engine::release_slot(int32_t slot_id) {
  if (impl_)
    impl_->release_slot(slot_id);
}
void Qwen35Engine::reset_slot(int32_t slot_id) {
  if (impl_)
    impl_->reset_slot(slot_id);
}
Status Qwen35Engine::prefill(int32_t slot_id, const int32_t *token_ids,
                             int32_t num_tokens, int32_t &first_token_out,
                             Qwen35PrefillMetrics *metrics, float temperature,
                             float top_p, int32_t top_k) {
  return prefill_multimodal(slot_id, token_ids, num_tokens, {}, first_token_out,
                            metrics, temperature, top_p, top_k);
}
Status Qwen35Engine::prefill_multimodal(
    int32_t slot_id, const int32_t *token_ids, int32_t num_tokens,
    const std::vector<OwnedImageInput> &images, int32_t &first_token_out,
    Qwen35PrefillMetrics *metrics, float temperature, float top_p,
    int32_t top_k) {
  return impl_ ? impl_->prefill_multimodal(slot_id, token_ids, num_tokens,
                                           images, first_token_out, metrics,
                                           temperature, top_p, top_k)
               : Status::error(-1, "Not initialized");
}
Status Qwen35Engine::begin_prefill_multimodal(
    int32_t slot_id, const int32_t *token_ids, int32_t num_tokens,
    const std::vector<OwnedImageInput> &images, float temperature, float top_p,
    int32_t top_k) {
  return impl_ ? impl_->begin_prefill_multimodal(slot_id, token_ids, num_tokens,
                                                 images, temperature, top_p,
                                                 top_k)
               : Status::error(-1, "Not initialized");
}
Status Qwen35Engine::step_prefill_chunk(int32_t slot_id, int32_t max_chunks,
                                        bool &done_out,
                                        int32_t &first_token_out,
                                        Qwen35PrefillMetrics *metrics) {
  return impl_ ? impl_->step_prefill_chunk(slot_id, max_chunks, done_out,
                                           first_token_out, metrics)
               : Status::error(-1, "Not initialized");
}
Status Qwen35Engine::step_decode(int32_t slot_id, int32_t mtp_k,
                                 std::vector<int32_t> &accepted_tokens_out,
                                 Qwen35StepMetrics *metrics, float temperature,
                                 float top_p, int32_t top_k) {
  return impl_ ? impl_->step_decode(slot_id, mtp_k, accepted_tokens_out,
                                    metrics, temperature, top_p, top_k)
               : Status::error(-1, "Not initialized");
}
Status Qwen35Engine::step_batch(const int32_t *slot_ids, int32_t num_active,
                                int32_t mtp_k, const float *temperatures,
                                const float *top_ps, const int32_t *top_ks,
                                std::vector<int32_t> *accepted_tokens_per_slot,
                                int32_t *draft_proposed_per_slot,
                                double *step_ms_out) {
  return impl_ ? impl_->step_batch(slot_ids, num_active, mtp_k, temperatures,
                                   top_ps, top_ks, accepted_tokens_per_slot,
                                   draft_proposed_per_slot, step_ms_out)
               : Status::error(-1, "Not initialized");
}
Status Qwen35Engine::force_tokens_slot(int32_t slot_id, const int32_t *tokens,
                                       int32_t num_tokens) {
  return impl_ ? impl_->force_tokens_slot(slot_id, tokens, num_tokens)
               : Status::error(-1, "Not initialized");
}
const Qwen35Config &Qwen35Engine::config() const { return impl_->config(); }
const QwenVisionConfig &Qwen35Engine::vision_config() const {
  return impl_->vision_config();
}
const Qwen35MemoryPlan &Qwen35Engine::memory_plan() const {
  return impl_->memory_plan();
}
const Qwen35PrefixCacheStats &Qwen35Engine::prefix_cache_stats() const {
  return impl_->prefix_cache_stats();
}
const std::string &Qwen35Engine::comm_backend_name() const {
  return impl_->comm_backend_name();
}
const std::string &Qwen35Engine::parallel_plan_summary() const {
  return impl_->parallel_plan_summary();
}
bool Qwen35Engine::has_mtp() const { return impl_ && impl_->has_mtp(); }
bool Qwen35Engine::has_vision() const { return impl_ && impl_->has_vision(); }
bool Qwen35Engine::has_prefix_cache() const {
  return impl_ && impl_->has_prefix_cache();
}
int32_t Qwen35Engine::slot_seq_len(int32_t slot_id) const {
  return impl_ ? impl_->slot_seq_len(slot_id) : 0;
}
int32_t Qwen35Engine::max_batch_slots() const {
  return impl_ ? impl_->max_batch_slots() : 0;
}
int32_t Qwen35Engine::available_kv_pages() const {
  return impl_ ? impl_->available_kv_pages() : 0;
}
size_t Qwen35Engine::rank_weight_bytes(int32_t rank) const {
  return impl_ ? impl_->rank_weight_bytes(rank) : 0;
}
size_t Qwen35Engine::rank_vision_weight_bytes(int32_t rank) const {
  return impl_ ? impl_->rank_vision_weight_bytes(rank) : 0;
}
size_t Qwen35Engine::rank_scratch_bytes(int32_t rank) const {
  return impl_ ? impl_->rank_scratch_bytes(rank) : 0;
}

#define EDGENG_INST_QWEN3_5_RT(KernelsT)                                       \
  template class Qwen35EngineImpl<KernelsT>;

EDGENG_FOR_EACH_QWEN3_5_ARCH(EDGENG_INST_QWEN3_5_RT)
#undef EDGENG_INST_QWEN3_5_RT

} // namespace edgeng::models::qwen3_5
