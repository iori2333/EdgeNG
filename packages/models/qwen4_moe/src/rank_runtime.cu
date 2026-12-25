#include "edgeng/models/qwen4_moe/arch_dispatch.h"
#include "runner_internal.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace edgeng::models::qwen4_moe {

namespace {

__global__ void
fill_empty_packet_kernel(kernels::LocalTopKPacket *__restrict__ pkt,
                         int32_t num_tokens) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= num_tokens)
    return;
  if (threadIdx.x == 0) {
    pkt[t].log_sum_exp = -1e30f;
    pkt[t].max_logit = -1e30f;
  }
  if (threadIdx.x < kernels::kTp2TopK) {
    pkt[t].topk_logits[threadIdx.x] = -1e30f;
    pkt[t].topk_ids[threadIdx.x] = -1;
  }
}

template <typename KernelsT>
typename KernelsT::QuantAct alloc_quant_act(const KernelsT &kops,
                                            StaticArena &arena, int32_t M,
                                            int32_t K) {
  return kops.bind_act(arena.allocate(kops.act_data_bytes(M, K)),
                       arena.allocate(kops.act_scale_bytes(M, K)));
}

// Allocates ONE shared physical KV + decoupled GPU compressed-key mirror
// layer buffer in `arena`. `total_comp_pages >= total_phys_pages` reserves
// `[total_phys_pages .. total_comp_pages)` as GPU HBM mirrors for cold Host UVA
// pages so Indexer Top-K stays 100% HBM-bound.
template <typename Qwen4T>
Status alloc_shared_attn_kv_layer(StaticArena &arena, int32_t total_phys_pages,
                                  int32_t total_comp_pages, int32_t h_kv_l,
                                  int32_t head_dim,
                                  FullAttnCacheSlot<Qwen4T> &out) {
  using KvElem = typename Qwen4T::KvElem;
  using KvScale = typename Qwen4T::KvScale;
  using IdxElem = typename Qwen4T::IdxElem;
  using IdxScale = typename Qwen4T::IdxScale;
  const size_t kv_elems =
      static_cast<size_t>(total_phys_pages) * h_kv_l * kKvPageSize * head_dim;
  const size_t sc_elems =
      static_cast<size_t>(total_phys_pages) * h_kv_l * kKvPageSize;
  const size_t total_comp_blocks =
      static_cast<size_t>(std::max(total_phys_pages, total_comp_pages)) * 4;
  out.kv.num_pages = total_phys_pages;
  out.kv.k_cache = arena.alloc<KvElem>(kv_elems);
  out.kv.k_scales = arena.alloc<KvScale>(sc_elems);
  out.kv.v_cache = arena.alloc<KvElem>(kv_elems);
  out.kv.v_scales = arena.alloc<KvScale>(sc_elems);
  out.k_comp = arena.alloc<IdxElem>(total_comp_blocks * 128);
  out.k_comp_scale = arena.alloc<IdxScale>(total_comp_blocks);
  if (!out.kv.k_cache || !out.kv.k_scales || !out.kv.v_cache ||
      !out.kv.v_scales || !out.k_comp || !out.k_comp_scale) {
    return Status::oom("KV arena OOM allocating unified FullAttn KV");
  }
  return Status::ok();
}

template <typename Qwen4T>
Status alloc_slot_indexer_rings(StaticArena &arena,
                                FullAttnCacheSlot<Qwen4T> &slot) {
  slot.k_raw_ring =
      arena.alloc<float>(static_cast<size_t>(kRawIndexerRing) * 128);
  slot.k_pos_ring =
      arena.alloc<int32_t>(static_cast<size_t>(kRawIndexerRing) * 3);
  if (!slot.k_raw_ring || !slot.k_pos_ring) {
    return Status::oom("KV arena OOM allocating indexer ring");
  }
  return Status::ok();
}

} // namespace

template <typename KernelsT, typename Qwen4T>
Qwen4EngineImpl<KernelsT, Qwen4T>::~Qwen4EngineImpl() {
  cancel_pending_promote_for_slot(-1);
  cancel_pending_offload_for_slot(-1);
  prefix_cache.synchronize_async_transfers();
  workers.stop();
  ranks.clear();
  comm_groups_.release();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::exchange_topk_packets(
    const RankRt &rt, int32_t num_tokens, cudaStream_t stream) const {
  if (rt.shard.lm_out_op == TransitionOp::TpTopKPacket &&
      rt.lm_comm != nullptr && rt.lm_comm->comm != nullptr) {
    return rt.lm_comm->comm->all_gather_small(
        rt.local_pkts, rt.pkt_all,
        static_cast<size_t>(num_tokens) * sizeof(kernels::LocalTopKPacket),
        static_cast<size_t>(kMaxExchangeTokens) *
            sizeof(kernels::LocalTopKPacket),
        rt.shard.lm_tp_rank, stream);
  }
  EDGENG_CUDA_CHECK(cudaMemcpyAsync(rt.pkt_rank0, rt.local_pkts,
                                    static_cast<size_t>(num_tokens) *
                                        sizeof(kernels::LocalTopKPacket),
                                    cudaMemcpyDeviceToDevice, stream));
  fill_empty_packet_kernel<<<num_tokens, 32, 0, stream>>>(rt.pkt_rank1,
                                                          num_tokens);
  EDGENG_CUDA_CHECK(cudaGetLastError());
  return Status::ok();
}

// Phase 1: Fixed compute/activation workspaces (independent of max_seq_len).
template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::init_rank_fixed_scratch(
    RankRt &rt, const Qwen4Config &cfg, const Qwen4EngineConfig &ecfg) {
  using KvElem = typename Qwen4T::KvElem;
  using KvScale = typename Qwen4T::KvScale;
  using IdxElem = typename Qwen4T::IdxElem;
  using IdxScale = typename Qwen4T::IdxScale;
  CudaDeviceGuard guard(rt.device_id);
  const int32_t H = cfg.hidden_size;
  const int32_t hc_dim = cfg.hc_hidden_size();
  const int32_t max_T = ecfg.max_chunk_tokens;
  const int32_t max_W = kMaxExchangeTokens;
  const int32_t max_assign = max_T * cfg.num_experts_per_tok;

  const int32_t hk_l = rt.shard.gdn_k_head_count;
  const int32_t hv_l = rt.shard.gdn_v_head_count;
  const int32_t dk_l = hk_l * cfg.linear_key_head_dim;
  const int32_t dv_l = hv_l * cfg.linear_value_head_dim;
  const int32_t dqkv_l = 2 * dk_l + dv_l;
  const int32_t qkvzab_dim = dqkv_l + dv_l + 2 * hv_l;

  const int32_t hq_l = rt.shard.attn_q_head_count;
  const int32_t hkv_l = rt.shard.attn_kv_head_count;
  const int32_t qgkv_dim = (2 * hq_l + 2 * hkv_l) * cfg.head_dim;
  const int32_t proj_dim = std::max(qkvzab_dim, qgkv_dim);

  // Fixed compute scratch (~205 MiB base + optional ~40 MiB DFlash2) with
  // headroom for replicated LMHead/Attn workspaces when configured.
  const size_t lm_extra = (rt.shard.lm_tp_size == 1 && rt.shard.world_size > 1)
                              ? (64ULL * 1024 * 1024)
                              : 0ULL;
  const size_t kFixedScratchBytes =
      (ecfg.draft_model_dir.empty() ? (384ULL * 1024 * 1024)
                                    : (432ULL * 1024 * 1024)) +
      lm_extra;
  StaticArena &a = rt.scratch_arena;
  auto st = a.init(rt.device_id, kFixedScratchBytes);
  if (!st.is_ok())
    return st;

  // 5. Activations & HC buffers.
  rt.embed_dev = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
  rt.ple_emb_dev = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
  rt.x_hc = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * hc_dim);
  rt.hc_verify = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_W) * hc_dim);
  rt.mtp_hc = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * hc_dim);
  rt.batch_hc_in = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_W) * hc_dim);
  rt.sub_in_bf16 = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
  rt.sub_in_quant = alloc_quant_act(kops_, a, max_T, H);
  rt.sub_out_local = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
  rt.sub_out_reduced = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
  rt.shared_out = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
  rt.shared_gate_logit = a.alloc<float>(static_cast<size_t>(max_T));
  rt.alpha_inj = a.alloc<float>(static_cast<size_t>(max_T) * 4);
  rt.proj_buf = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * proj_dim);
  rt.attn_out_bf16 = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
  rt.attn_out_quant = alloc_quant_act(kops_, a, max_T, H);
  rt.q_quant =
      a.alloc<KvElem>(static_cast<size_t>(max_T) * hq_l * cfg.head_dim);
  rt.q_sc = a.alloc<KvScale>(static_cast<size_t>(max_T) * hq_l);
  rt.idx_qk_scratch = a.alloc<__nv_bfloat16>(
      static_cast<size_t>(max_T) *
      (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim);
  rt.q_idx_quant = a.alloc<IdxElem>(static_cast<size_t>(max_T) *
                                    cfg.indexer_n_heads * cfg.indexer_head_dim);
  rt.q_idx_sc =
      a.alloc<IdxScale>(static_cast<size_t>(max_T) * cfg.indexer_n_heads);

  rt.d_step_in = a.alloc<Qwen4StepInputPack>(1);
  rt.d_step_out = a.alloc<Qwen4StepOutputPack>(1);
  rt.d_prefill_pos_ids = a.alloc<int32_t>(static_cast<size_t>(max_T) * 3);
  rt.d_prefill_slot_mapping = a.alloc<int32_t>(static_cast<size_t>(max_T));
  if (!rt.d_step_in || !rt.d_step_out || !rt.d_prefill_pos_ids ||
      !rt.d_prefill_slot_mapping) {
    return Status::error(-1, "Scratch arena OOM allocating step control packs");
  }
  rt.d_pos_ids = rt.d_step_in->pos_ids;
  rt.d_slot_mapping = rt.d_step_in->slot_mapping;
  rt.d_kv_lens = rt.d_step_in->kv_lens;

  // 6. LMHead & Sampling buffers.
  rt.lm_logits = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_W) *
                                        rt.weights.vocab_local);
  rt.topk_ws = a.alloc<kernels::LocalTopKWorkspace>(static_cast<size_t>(max_W));
  rt.local_pkts = a.alloc<kernels::LocalTopKPacket>(static_cast<size_t>(max_W));
  rt.pkt_all =
      a.alloc<kernels::LocalTopKPacket>(static_cast<size_t>(2 * max_W));
  rt.pkt_rank0 = rt.pkt_all;
  rt.pkt_rank1 = rt.pkt_all + max_W;
  rt.d_draft_tokens = a.alloc<int32_t>(static_cast<size_t>(max_W));
  rt.d_draft_probs = a.alloc<float>(static_cast<size_t>(max_W));
  rt.d_draft_cand_ids =
      a.alloc<int32_t>(static_cast<size_t>(max_W) * kernels::kTp2MergedTopK);
  rt.d_draft_q_rows =
      a.alloc<float>(static_cast<size_t>(max_W) * kernels::kTp2MergedTopK);
  rt.d_rand_u = rt.d_step_in->rand_u;
  rt.d_rand_u_res = rt.d_step_in->rand_u_res;
  rt.d_temperatures = rt.d_step_in->temperatures;
  rt.d_top_p = rt.d_step_in->top_p;
  rt.d_top_k = rt.d_step_in->top_k;
  rt.d_accepted_tokens = rt.d_step_out->accepted_tokens;
  rt.d_num_accept = rt.d_step_out->num_accept;
  rt.d_stop_flag = rt.d_step_out->stop_flag;
  rt.d_total_local_assign = a.alloc<int32_t>(1);

  // 7. Kernel Workspaces.
  rt.lin_ws.splitk_acc_elems =
      static_cast<size_t>(max_W) * rt.weights.vocab_local * 8;
  rt.lin_ws.splitk_acc = a.alloc<float>(rt.lin_ws.splitk_acc_elems);

  rt.hc_ws.x_norm_bf16 =
      a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * hc_dim);
  rt.hc_ws.x_norm_quant = alloc_quant_act(kops_, a, max_T, hc_dim);
  rt.hc_ws.down_bf16 =
      a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * cfg.hc_lowrank);
  rt.hc_ws.down_quant = alloc_quant_act(kops_, a, max_T, cfg.hc_lowrank);
  rt.hc_ws.up_bf16 =
      a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * hc_dim);

  rt.ple_ws.emb_quant = alloc_quant_act(kops_, a, max_T, H);
  rt.ple_ws.k_bf16 =
      a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * hc_dim);
  rt.ple_ws.v_bf16 = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
  rt.ple_ws.gv_bf16 =
      a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * hc_dim);
  rt.ple_ws.gv_normed =
      a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * hc_dim);

  rt.shared_ws.gate_up_bf16 = a.alloc<__nv_bfloat16>(
      static_cast<size_t>(max_T) * 2 * cfg.shared_expert_intermediate_size);
  rt.shared_ws.act_quant =
      alloc_quant_act(kops_, a, max_T, cfg.shared_expert_intermediate_size);

  rt.mtp_fuse_ws.emb_quant = alloc_quant_act(kops_, a, max_T, H);
  rt.mtp_fuse_ws.e_proj =
      a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * H);
  rt.mtp_fuse_ws.h_quant = alloc_quant_act(kops_, a, max_T * 4, H);

  rt.mtp_moe_ws.inter_f32 = a.alloc<float>(static_cast<size_t>(max_assign) *
                                           cfg.moe_intermediate_size);
  rt.mtp_moe_ws.inter_quant =
      alloc_quant_act(kops_, a, max_assign, cfg.moe_intermediate_size);
  rt.mtp_moe_ws.pair_to_expert =
      a.alloc<int32_t>(static_cast<size_t>(max_assign));
  rt.mtp_moe_ws.out_f32 = a.alloc<float>(static_cast<size_t>(max_T) * H);

  // GDN Chunk-32 Prefill & Recurrence workspace.
  const int32_t max_chunks32 = (max_T + 31) / 32;
  rt.gdn_ws.q_f32 = a.alloc<float>(static_cast<size_t>(max_T) * dk_l);
  rt.gdn_ws.k_f32 = a.alloc<float>(static_cast<size_t>(max_T) * dk_l);
  rt.gdn_ws.v_f32 = a.alloc<float>(static_cast<size_t>(max_T) * dv_l);
  rt.gdn_ws.alpha_f32 = a.alloc<float>(static_cast<size_t>(max_T) * hv_l);
  rt.gdn_ws.beta_f32 = a.alloc<float>(static_cast<size_t>(max_T) * hv_l);
  rt.gdn_ws.o_f32 = a.alloc<float>(static_cast<size_t>(max_T) * dv_l);
  rt.gdn_ws.chunk_w_bf16 =
      a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * dv_l);
  rt.gdn_ws.chunk_u_bf16 =
      a.alloc<__nv_bfloat16>(static_cast<size_t>(max_T) * dv_l);
  rt.gdn_ws.chunk_l_bf16 = a.alloc<__nv_bfloat16>(
      static_cast<size_t>(max_chunks32) * hv_l * 32 * 32);
  rt.gdn_ws.chunk_g_f32 = a.alloc<float>(static_cast<size_t>(max_T) * hv_l);

  // SparseAttn Split-KV fixed buffers (idx_scores & page_table allocated in
  // Phase 2 once effective_max_seq_len is finalized).
  rt.attn_ws.max_splits = 64;
  rt.attn_ws.max_comp_blocks = 0;
  rt.attn_ws.split_o = a.alloc<float>(static_cast<size_t>(max_W) * hq_l *
                                      rt.attn_ws.max_splits * cfg.head_dim);
  rt.attn_ws.split_m =
      a.alloc<float>(static_cast<size_t>(max_W) * hq_l * rt.attn_ws.max_splits);
  rt.attn_ws.split_l =
      a.alloc<float>(static_cast<size_t>(max_W) * hq_l * rt.attn_ws.max_splits);
  rt.attn_ws.combine_bf16 =
      a.alloc<__nv_bfloat16>(static_cast<size_t>(max_W) * H);
  rt.attn_ws.combine_sync = a.alloc<uint32_t>(static_cast<size_t>(max_W) * 2);
  rt.attn_ws.selected_blocks =
      a.alloc<int32_t>(static_cast<size_t>(max_W) * (cfg.indexer_budget / 4));
  rt.attn_ws.idx_scratch = a.alloc<uint32_t>(static_cast<size_t>(max_W) * 272);
  constexpr int32_t kPrefillStagePages = 256; // 4096 tokens/strip (1x PCIe)
  rt.attn_ws.prefill_stage_pages = kPrefillStagePages;
  rt.attn_ws.prefill_max_tokens = max_T;
  for (int b = 0; b < 2; ++b) {
    rt.attn_ws.prefill_stage_k[b] =
        a.alloc<KvElem>(static_cast<size_t>(kPrefillStagePages) * hkv_l *
                        kKvPageSize * cfg.head_dim);
    rt.attn_ws.prefill_stage_v[b] =
        a.alloc<KvElem>(static_cast<size_t>(kPrefillStagePages) * hkv_l *
                        kKvPageSize * cfg.head_dim);
    rt.attn_ws.prefill_stage_ks[b] = a.alloc<KvScale>(
        static_cast<size_t>(kPrefillStagePages) * hkv_l * kKvPageSize);
    rt.attn_ws.prefill_stage_vs[b] = a.alloc<KvScale>(
        static_cast<size_t>(kPrefillStagePages) * hkv_l * kKvPageSize);
  }
  rt.attn_ws.prefill_acc_o =
      a.alloc<float>(static_cast<size_t>(max_T) * hq_l * cfg.head_dim);
  rt.attn_ws.prefill_acc_m = a.alloc<float>(static_cast<size_t>(max_T) * hq_l);
  rt.attn_ws.prefill_acc_l = a.alloc<float>(static_cast<size_t>(max_T) * hq_l);
  int low_prio = 0, high_prio = 0;
  cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio);
  EDGENG_TRY(
      rt.prefill_prefetch_stream.create_with_priority(rt.device_id, high_prio));
  rt.attn_ws.prefill_prefetch_stream = rt.prefill_prefetch_stream.get();
  for (int b = 0; b < 2; ++b) {
    EDGENG_TRY(rt.prefill_gather_evts[static_cast<size_t>(b)].create(
        rt.device_id, cudaEventDisableTiming));
    EDGENG_TRY(rt.prefill_mma_evts[static_cast<size_t>(b)].create(
        rt.device_id, cudaEventDisableTiming));
    rt.attn_ws.prefill_gather_done[b] =
        rt.prefill_gather_evts[static_cast<size_t>(b)].get();
    rt.attn_ws.prefill_mma_done[b] =
        rt.prefill_mma_evts[static_cast<size_t>(b)].get();
  }
  rt.enable_sparse_suffix_prefill = ecfg.enable_sparse_suffix_prefill;
  rt.enable_sparse_hot_promotion = ecfg.enable_sparse_hot_promotion;
  EDGENG_CUDA_CHECK(cudaMemsetAsync(
      rt.attn_ws.combine_sync, 0,
      static_cast<size_t>(max_W) * 2 * sizeof(uint32_t), rt.stream.get()));
  EDGENG_CUDA_CHECK(cudaMemsetAsync(
      rt.attn_ws.idx_scratch, 0,
      static_cast<size_t>(max_W) * 272 * sizeof(uint32_t), rt.stream.get()));

  // Router + NVFP4 MoE workspace (sized from RankShardDesc.expert_count).
  const int32_t e_local = rt.shard.expert_count;
  rt.router_ws.router_logits = a.alloc<float>(16ULL * cfg.num_experts);
  rt.router_ws.top8_ids = a.alloc<int32_t>(static_cast<size_t>(max_T) * 8);
  rt.router_ws.top8_weights = a.alloc<float>(static_cast<size_t>(max_T) * 8);
  rt.router_ws.expert_counts = a.alloc<int32_t>(static_cast<size_t>(e_local));
  rt.router_ws.expert_cursors = a.alloc<int32_t>(static_cast<size_t>(e_local));

  rt.moe_ws.expert_offsets = a.alloc<int32_t>(static_cast<size_t>(e_local + 1));
  rt.moe_ws.permuted_tok_ids =
      a.alloc<int32_t>(static_cast<size_t>(max_assign));
  rt.moe_ws.permuted_weights = a.alloc<float>(static_cast<size_t>(max_assign));
  rt.moe_ws.schedule = a.alloc<kernels::MoeScheduleMeta>(1);
  rt.moe_ws.x_quant = alloc_quant_act(kops_, a, max_T, H);
  rt.moe_ws.gate_up_f32_acc = a.alloc<float>(static_cast<size_t>(max_assign) *
                                             2 * cfg.moe_intermediate_size);
  rt.moe_ws.inter_bf16 = a.alloc<__nv_bfloat16>(
      static_cast<size_t>(max_assign) * cfg.moe_intermediate_size);
  rt.moe_ws.inter_quant =
      alloc_quant_act(kops_, a, max_assign, cfg.moe_intermediate_size);
  rt.moe_ws.out_f32_acc = a.alloc<float>(static_cast<size_t>(max_T) * H);

  // Verify all scratch pointers succeeded.
  if (!rt.moe_ws.out_f32_acc || !rt.lin_ws.splitk_acc ||
      !rt.attn_ws.idx_scratch || !rt.attn_ws.prefill_stage_vs[1] ||
      !rt.sub_in_quant.is_valid() || !rt.moe_ws.inter_quant.is_valid()) {
    return Status::error(-1, "Scratch arena OOM during Qwen4 runtime init");
  }

  // 8. Pinned host buffers for fast async transfers.
  EDGENG_TRY(rt.h_step_in.allocate(1));
  EDGENG_TRY(rt.h_step_out.allocate(1));
  EDGENG_TRY(rt.h_embed_pin.allocate(static_cast<size_t>(max_T) * H));
  EDGENG_TRY(rt.h_ple_pin.allocate(static_cast<size_t>(max_T) * H));
  EDGENG_TRY(rt.h_pos_pin.allocate(static_cast<size_t>(max_T) * 3));
  EDGENG_TRY(rt.h_slot_pin.allocate(static_cast<size_t>(max_T)));
  EDGENG_TRY(rt.h_mtp_pos_pin.allocate(static_cast<size_t>(max_T + 2) * 3));
  EDGENG_TRY(rt.h_mtp_slot_pin.allocate(static_cast<size_t>(max_T + 2)));
  EDGENG_TRY(rt.h_sample_out_pin.allocate(
      static_cast<size_t>(max_W + 2 * kMaxBatchSlots)));
  EDGENG_TRY(rt.h_draft_tok_pin.allocate(static_cast<size_t>(max_W)));
  EDGENG_TRY(rt.h_rand_u_pin.allocate(static_cast<size_t>(max_W)));
  EDGENG_TRY(rt.h_rand_u_res_pin.allocate(static_cast<size_t>(max_W)));
  EDGENG_TRY(rt.h_temps_pin.allocate(static_cast<size_t>(kMaxBatchSlots)));
  EDGENG_TRY(rt.h_top_p_pin.allocate(static_cast<size_t>(kMaxBatchSlots)));
  EDGENG_TRY(rt.h_top_k_pin.allocate(static_cast<size_t>(kMaxBatchSlots)));
  EDGENG_TRY(rt.h_kv_lens_pin.allocate(static_cast<size_t>(kMaxBatchSlots)));

  // 9. Pre-populate static kernel configs.
  rt.gdn_cfg.num_k_heads = hk_l;
  rt.gdn_cfg.num_v_heads = hv_l;
  rt.gdn_cfg.head_dim = cfg.linear_key_head_dim;
  rt.gdn_cfg.conv_kernel_size = cfg.linear_conv_kernel_dim;
  rt.gdn_cfg.rms_norm_eps = cfg.rms_norm_eps;
  rt.gdn_cfg.l2_norm_eps = 1e-6f;
  rt.gdn_cfg.q_scale =
      1.0f / std::sqrt(static_cast<float>(cfg.linear_key_head_dim));
  rt.gdn_cfg.output_gate_sigmoid = cfg.output_gate_sigmoid;
  rt.gdn_cfg.force_fp32_verify = ecfg.force_fp32_gdn_verify;
  rt.gdn_cfg.qkv_row_stride = qkvzab_dim;
  rt.gdn_cfg.z_row_stride = qkvzab_dim;
  rt.gdn_cfg.ab_row_stride = qkvzab_dim;

  rt.attn_cfg.num_q_heads = hq_l;
  rt.attn_cfg.num_kv_heads = hkv_l;
  rt.attn_cfg.head_dim = cfg.head_dim;
  rt.attn_cfg.rotary_dim = cfg.rotary_dim();
  rt.attn_cfg.mrope_section[0] = cfg.mrope_section[0];
  rt.attn_cfg.mrope_section[1] = cfg.mrope_section[1];
  rt.attn_cfg.mrope_section[2] = cfg.mrope_section[2];
  rt.attn_cfg.rope_theta = cfg.rope_theta;
  rt.attn_cfg.rms_norm_eps = cfg.rms_norm_eps;
  rt.attn_cfg.rms_weight_offset = 1.0f;
  rt.attn_cfg.softmax_scale =
      1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
  rt.attn_cfg.indexer_n_heads = cfg.indexer_n_heads;
  rt.attn_cfg.indexer_head_dim = cfg.indexer_head_dim;
  rt.attn_cfg.indexer_compress_ratio = cfg.indexer_compress_ratio;
  rt.attn_cfg.indexer_budget = cfg.indexer_budget;
  rt.attn_cfg.q_row_stride = qgkv_dim;
  rt.attn_cfg.kv_row_stride = qgkv_dim;
  rt.attn_cfg.gate_row_stride = qgkv_dim;

  rt.graph_pool.set_device(rt.device_id);
  EDGENG_CUDA_CHECK(cudaStreamSynchronize(rt.stream.get()));
  return Status::ok();
}

// batch slots + per-slot recurrent states, per-slot page tables, and indexer
// score workspace.
template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::init_rank_kv_pool(
    RankRt &rt, const Qwen4Config &cfg, const Qwen4EngineConfig &ecfg,
    int32_t total_phys_pages, int32_t total_comp_pages,
    int32_t max_logical_pages, bool has_mtp) {
  constexpr size_t kKvElemB = sizeof(typename Qwen4T::KvElem);
  constexpr size_t kKvScaleB = sizeof(typename Qwen4T::KvScale);
  constexpr size_t kIdxElemB = sizeof(typename Qwen4T::IdxElem);
  constexpr size_t kIdxScaleB = sizeof(typename Qwen4T::IdxScale);
  CudaDeviceGuard guard(rt.device_id);
  const int32_t hc_dim = cfg.hc_hidden_size();
  const int32_t max_W = kMaxExchangeTokens;
  const int32_t num_slots = std::clamp(ecfg.max_batch_slots, 1, kMaxBatchSlots);

  const int32_t hk_l = rt.shard.gdn_k_head_count;
  const int32_t hv_l = rt.shard.gdn_v_head_count;
  const int32_t dqkv_l = (2 * hk_l + hv_l) * cfg.linear_key_head_dim;
  const int32_t hkv_l = rt.shard.attn_kv_head_count;
  const int32_t max_comp_blocks = max_logical_pages * 4;

  int32_t num_gdn = 0, num_attn = 0;
  for (auto lt : cfg.layer_types) {
    if (lt == LayerType::LinearAttention)
      ++num_gdn;
    else
      ++num_attn;
  }
  const int32_t total_kv_layers = num_attn + (has_mtp ? 1 : 0);

  const size_t gdn_per_slot =
      static_cast<size_t>(num_gdn) *
          (static_cast<size_t>(hv_l) * 128 * 128 * sizeof(float) +
           static_cast<size_t>(dqkv_l) * 3 * sizeof(__nv_bfloat16) +
           static_cast<size_t>(max_W) * dqkv_l * sizeof(__nv_bfloat16) +
           static_cast<size_t>(max_W) * (2 * hk_l + hv_l) * 128 *
               sizeof(float) +
           static_cast<size_t>(max_W) * 2 * hv_l * sizeof(float) + 4096ULL) +
      static_cast<size_t>(hc_dim) * (cfg.ple_conv_state_len() + 2) *
          sizeof(__nv_bfloat16);

  const size_t ring_per_slot =
      static_cast<size_t>(total_kv_layers) *
      (static_cast<size_t>(kRawIndexerRing) *
           (128 * sizeof(float) + 3 * sizeof(int32_t)) +
       1024ULL);

  const int32_t eff_comp_pages = std::max(total_phys_pages, total_comp_pages);
  const size_t shared_kv_per_layer =
      static_cast<size_t>(total_phys_pages) *
          (static_cast<size_t>(hkv_l) * kKvPageSize *
           (2ULL * cfg.head_dim * kKvElemB + 2ULL * kKvScaleB)) +
      static_cast<size_t>(eff_comp_pages) * 4ULL *
          (128ULL * kIdxElemB + kIdxScaleB) +
      4096ULL;

  const size_t needed_kv_arena =
      static_cast<size_t>(total_kv_layers) * shared_kv_per_layer +
      static_cast<size_t>(num_slots) *
          (gdn_per_slot + ring_per_slot +
           static_cast<size_t>(max_logical_pages) *
               (sizeof(int32_t) + sizeof(uint32_t)) +
           4096ULL) +
      static_cast<size_t>(max_W) * max_comp_blocks * sizeof(float) +
      8ULL * 1024 * 1024;

  StaticArena &a = rt.kv_arena;
  auto st = a.init(rt.device_id, needed_kv_arena);
  if (!st.is_ok())
    return st;

  // 1. Allocate ONE unified physical KV pool shared across ALL slots & prefix
  //    cache on this GPU rank.
  std::vector<FullAttnCacheSlot<Qwen4T>> shared_attn(
      static_cast<size_t>(num_attn));
  for (int32_t i = 0; i < num_attn; ++i) {
    st = alloc_shared_attn_kv_layer<Qwen4T>(
        a, total_phys_pages, eff_comp_pages, hkv_l, cfg.head_dim,
        shared_attn[static_cast<size_t>(i)]);
    if (!st.is_ok())
      return st;
  }
  FullAttnCacheSlot<Qwen4T> shared_mtp;
  if (has_mtp) {
    st = alloc_shared_attn_kv_layer<Qwen4T>(a, total_phys_pages, eff_comp_pages,
                                            hkv_l, cfg.head_dim, shared_mtp);
    if (!st.is_ok())
      return st;
  }

  // 2. Allocate per-slot recurrent states, per-slot tiny indexer rings, and
  //    fixed-address per-slot device page tables (Graph-safe!).
  rt.slots.resize(static_cast<size_t>(num_slots));
  std::vector<std::vector<kernels::GdnLayerCommitPointers>> all_commit_ptrs(
      static_cast<size_t>(num_slots));
  for (int32_t s = 0; s < num_slots; ++s) {
    auto &sl = rt.slots[static_cast<size_t>(s)];
    sl.gdn_states.resize(static_cast<size_t>(num_gdn));
    sl.gdn_convs.resize(static_cast<size_t>(num_gdn));
    sl.gdn_verify_buf.resize(static_cast<size_t>(num_gdn));
    auto &h_commit_ptrs = all_commit_ptrs[static_cast<size_t>(s)];
    h_commit_ptrs.resize(static_cast<size_t>(num_gdn));
    for (int32_t i = 0; i < num_gdn; ++i) {
      sl.gdn_states[i] = a.alloc<float>(static_cast<size_t>(hv_l) * 128 * 128);
      sl.gdn_convs[i] = a.alloc<__nv_bfloat16>(static_cast<size_t>(dqkv_l) * 3);
      auto &vb = sl.gdn_verify_buf[i];
      vb.qkv_raw = a.alloc<__nv_bfloat16>(static_cast<size_t>(max_W) * dqkv_l);
      vb.q_f32 = a.alloc<float>(static_cast<size_t>(max_W) * hk_l * 128);
      vb.k_f32 = a.alloc<float>(static_cast<size_t>(max_W) * hk_l * 128);
      vb.v_f32 = a.alloc<float>(static_cast<size_t>(max_W) * hv_l * 128);
      vb.alpha_f32 = a.alloc<float>(static_cast<size_t>(max_W) * hv_l);
      vb.beta_f32 = a.alloc<float>(static_cast<size_t>(max_W) * hv_l);
      auto &cp = h_commit_ptrs[static_cast<size_t>(i)];
      cp.conv_state = sl.gdn_convs[i];
      cp.qkv_raw_save = vb.qkv_raw;
      cp.state_s = sl.gdn_states[i];
      cp.k_f32 = vb.k_f32;
      cp.v_f32 = vb.v_f32;
      cp.alpha_f32 = vb.alpha_f32;
      cp.beta_f32 = vb.beta_f32;
    }
    sl.d_gdn_commit_ptrs =
        a.alloc<kernels::GdnLayerCommitPointers>(static_cast<size_t>(num_gdn));
    if (!sl.d_gdn_commit_ptrs) {
      return Status::oom("KV arena OOM allocating GDN commit pointer table");
    }
    EDGENG_CUDA_CHECK(cudaMemcpyAsync(
        sl.d_gdn_commit_ptrs, h_commit_ptrs.data(),
        static_cast<size_t>(num_gdn) * sizeof(kernels::GdnLayerCommitPointers),
        cudaMemcpyHostToDevice, rt.stream.get()));
    sl.ple_conv_state = a.alloc<__nv_bfloat16>(static_cast<size_t>(hc_dim) *
                                               cfg.ple_conv_state_len());
    sl.last_hc = a.alloc<__nv_bfloat16>(static_cast<size_t>(hc_dim));
    sl.mtp_hc_save = a.alloc<__nv_bfloat16>(static_cast<size_t>(hc_dim));
    sl.d_page_table = a.alloc<int32_t>(static_cast<size_t>(max_logical_pages));
    if (!sl.d_page_table) {
      return Status::error(-1, "KV arena OOM allocating slot page_table");
    }
    EDGENG_CUDA_CHECK(cudaMemsetAsync(sl.d_page_table, 0,
                                      static_cast<size_t>(max_logical_pages) *
                                          sizeof(int32_t),
                                      rt.stream.get()));
    if (rt.rank == 0) {
      sl.d_page_hit_counts =
          a.alloc<uint32_t>(static_cast<size_t>(max_logical_pages));
      if (!sl.d_page_hit_counts) {
        return Status::error(-1, "KV arena OOM allocating page_hit_counts");
      }
      EDGENG_CUDA_CHECK(cudaMemsetAsync(sl.d_page_hit_counts, 0,
                                        static_cast<size_t>(max_logical_pages) *
                                            sizeof(uint32_t),
                                        rt.stream.get()));
    } else {
      sl.d_page_hit_counts = nullptr;
    }

    sl.attn_kv = shared_attn;
    for (int32_t i = 0; i < num_attn; ++i) {
      st = alloc_slot_indexer_rings(a, sl.attn_kv[static_cast<size_t>(i)]);
      if (!st.is_ok())
        return st;
    }
    if (has_mtp) {
      sl.mtp_kv = shared_mtp;
      st = alloc_slot_indexer_rings(a, sl.mtp_kv);
      if (!st.is_ok())
        return st;
    }
  }
  rt.bind_slot(0);

  rt.max_logical_pages = max_logical_pages;
  EDGENG_TRY(rt.h_page_table_pin.allocate(static_cast<size_t>(num_slots) *
                                          max_logical_pages));
  if (rt.rank == 0) {
    EDGENG_TRY(rt.h_page_hits_pin.allocate(static_cast<size_t>(num_slots) *
                                           max_logical_pages));
  }

  rt.attn_ws.max_comp_blocks = max_comp_blocks;
  rt.attn_ws.idx_scores =
      a.alloc<float>(static_cast<size_t>(max_W) * max_comp_blocks);
  if (!rt.attn_ws.idx_scores) {
    return Status::oom("KV pool arena OOM allocating indexer buf");
  }

  EDGENG_TRY(rt.stream.synchronize());
  return Status::ok();
}

// Coarse context-length bucket for device-length Whole-Step CUDA Graphs.

Qwen4DualGpuEngine::Impl::DevKvBucket
Qwen4DualGpuEngine::Impl::make_dev_kv_bucket(const int32_t *kv_lens_before,
                                             int32_t B, int32_t W,
                                             int32_t indexer_budget,
                                             int32_t max_comp_blocks) {
  DevKvBucket bkt;
  int32_t sparse_mask = 0;
  int32_t max_dense = 0;
  int32_t max_sparse_comp = 0;
  int32_t sparse_code = 0;
  for (int32_t b = 0; b < B; ++b) {
    const int32_t total_kv = kv_lens_before[b] + W;
    if (total_kv > indexer_budget) {
      bkt.is_sparse[b] = true;
      sparse_mask |= (1 << b);
      const int32_t comp = (total_kv + 3) / 4;
      // Logarithmic buckets (4K, 8K, 16K, 32K, 64K, 128K, 256K, 512K, 1M)
      // -> 4 bits (codes 1..9)!
      int32_t code = 1;
      int32_t cap = 1024;
      while (cap < comp && code < 9) {
        cap <<= 1;
        ++code;
      }
      if (cap < comp) {
        bkt.active = false;
        return bkt;
      }
      const int32_t clamped = std::min(max_comp_blocks, cap);
      if (code > sparse_code) {
        sparse_code = code;
        max_sparse_comp = clamped;
      }
    } else {
      bkt.is_sparse[b] = false;
      const int32_t rounded =
          std::min(indexer_budget, ((total_kv + 255) / 256) * 256);
      max_dense = std::max(max_dense, rounded);
    }
  }
  const int32_t dense_code = max_dense / 256;
  if (dense_code > 8 || sparse_code > 9) {
    bkt.active = false;
    return bkt;
  }
  bkt.active = true;
  bkt.dense_kv_bucket = max_dense;
  bkt.sparse_comp_bucket = max_sparse_comp;
  bkt.bucket_key =
      (sparse_mask & 15) | ((dense_code & 15) << 4) | ((sparse_code & 15) << 8);
  return bkt;
}

// ============================================================================
// Concrete SM-Specialized Engine Lifecycle (`Qwen4EngineImpl`)
// ============================================================================
template <typename KernelsT, typename Qwen4T>
Status
Qwen4EngineImpl<KernelsT, Qwen4T>::init_engine(const Qwen4EngineConfig &cfg) {
  constexpr size_t kKvElemB = sizeof(typename Qwen4T::KvElem);
  constexpr size_t kKvScaleB = sizeof(typename Qwen4T::KvScale);
  constexpr size_t kIdxElemB = sizeof(typename Qwen4T::IdxElem);
  constexpr size_t kIdxScaleB = sizeof(typename Qwen4T::IdxScale);

  eng_cfg_ = cfg;
  mem_plan_ = Qwen4MemoryPlan{};
  parallel_plan_ = Qwen4ResolvedParallelPlan{};
  comm_groups_.release();
  if (eng_cfg_.device_ids.empty() || eng_cfg_.device_ids.size() > 2) {
    return Status::error(-1, "Qwen4DualGpuEngine supports 1 or 2 GPUs");
  }
  eng_cfg_.max_mtp_k =
      std::clamp(eng_cfg_.max_mtp_k, 0, kMaxExchangeTokens - 1);
  eng_cfg_.max_batch_slots =
      std::clamp(eng_cfg_.max_batch_slots, 1, kMaxBatchSlots);
  slots_.assign(static_cast<size_t>(eng_cfg_.max_batch_slots), HostSeqSlot{});

  auto st = load_qwen4_config(eng_cfg_.model_dir, model_cfg_);
  if (!st.is_ok())
    return st;

  // 1. Open safetensors archive (zero-copy mmap), probe DeviceMesh, and load
  //    optional vision / DFlash2 configs before compiling ParallelPlan.
  st = archive.open_dir(eng_cfg_.model_dir);
  if (!st.is_ok())
    return st;

  st = DeviceMesh::probe(eng_cfg_.device_ids, device_mesh_);
  if (!st.is_ok())
    return st;

  use_dflash2_ = false;
  if (eng_cfg_.enable_mtp && !eng_cfg_.draft_model_dir.empty()) {
    st = load_dflash2_config(eng_cfg_.draft_model_dir, dflash_cfg_);
    if (!st.is_ok())
      return st;
    st = dflash_archive.open_dir(eng_cfg_.draft_model_dir);
    if (!st.is_ok())
      return st;
    st = dflash_codebooks.load(dflash_archive, dflash_cfg_);
    if (!st.is_ok())
      return st;
    use_dflash2_ = true;
  }

  const bool has_vis_weights =
      eng_cfg_.enable_vision &&
      archive.has("model.visual.patch_embed.proj.weight");
  if (has_vis_weights) {
    st = load_qwen4_vision_config(eng_cfg_.model_dir, vision_cfg_);
    if (!st.is_ok())
      return st;
  }
  const bool want_builtin_mtp = !use_dflash2_ && eng_cfg_.enable_mtp &&
                                archive.has("mtp.fc_embedding.weight");

  // 1b. Compile declarative ParallelPlan -> per-rank RankShardDesc (single
  //     source of truth for weights, comm subgroups, vision stages, and KV).
  st = Qwen4ParallelPlanner::resolve(
      device_mesh_, model_cfg_, has_vis_weights ? &vision_cfg_ : nullptr,
      use_dflash2_ ? &dflash_cfg_ : nullptr, has_vis_weights, want_builtin_mtp,
      use_dflash2_, eng_cfg_.parallel_plan, parallel_plan_);
  if (!st.is_ok())
    return st;
  std::fprintf(stderr, "[EdgeNG] Parallel Plan: %s (arch=%s)\n",
               parallel_plan_.summary.c_str(), Qwen4T::arch_name());

  st = host_tables.bind(archive, model_cfg_);
  if (!st.is_ok())
    return st;

  // Pin & UVA-map embed_tokens (~970 MiB) when embed_mode == HostUva so GPUs
  // read draft embeddings directly over PCIe inside Whole-Draft CUDA Graphs.
  if (parallel_plan_.ranks[0].embed_mode == ParallelMode::HostUva &&
      host_tables.embed_bf16_data() != nullptr) {
    const size_t emb_elems = static_cast<size_t>(model_cfg_.vocab_size) *
                             static_cast<size_t>(model_cfg_.hidden_size);
    if (embed_uva.allocate_for_devices(eng_cfg_.device_ids, emb_elems)
            .is_ok()) {
      std::memcpy(embed_uva.host_data(), host_tables.embed_bf16_data(),
                  embed_uva.bytes());
      host_tables.set_embed_bf16_override(embed_uva.host_data());
    } else {
      cudaGetLastError();
      embed_uva.reset();
    }
  }

  // 2. Materialize deduplicated per-component CommGroups via SPI registry.
  const int world_size = parallel_plan_.world_size();
  if (CommFactoryRegistry::instance().list_backends().empty()) {
    CommFactoryRegistry::instance().register_backend(
        "pcie_dual", comm::create_pcie_dual_communicator);
  }
  constexpr size_t kCommBufBytes = 32ULL * 1024 * 1024;
  struct RankCommBindings {
    const CommGroup *gdn = nullptr;
    const CommGroup *attn = nullptr;
    const CommGroup *moe = nullptr;
    const CommGroup *lm = nullptr;
    const CommGroup *dflash = nullptr;
  };
  std::vector<RankCommBindings> comm_bindings(static_cast<size_t>(world_size));
  for (int r = 0; r < world_size; ++r) {
    const auto &desc = parallel_plan_.ranks[static_cast<size_t>(r)];
    auto &cb = comm_bindings[static_cast<size_t>(r)];
    st = comm_groups_.get_or_create(desc.gdn_group_ranks, device_mesh_,
                                    kCommBufBytes, eng_cfg_.force_host_shm,
                                    cb.gdn);
    if (!st.is_ok())
      return st;
    st = comm_groups_.get_or_create(desc.attn_group_ranks, device_mesh_,
                                    kCommBufBytes, eng_cfg_.force_host_shm,
                                    cb.attn);
    if (!st.is_ok())
      return st;
    st = comm_groups_.get_or_create(desc.moe_group_ranks, device_mesh_,
                                    kCommBufBytes, eng_cfg_.force_host_shm,
                                    cb.moe);
    if (!st.is_ok())
      return st;
    st = comm_groups_.get_or_create(desc.lm_group_ranks, device_mesh_,
                                    kCommBufBytes, eng_cfg_.force_host_shm,
                                    cb.lm);
    if (!st.is_ok())
      return st;
    if (use_dflash2_) {
      st = comm_groups_.get_or_create(desc.dflash_group_ranks, device_mesh_,
                                      kCommBufBytes, eng_cfg_.force_host_shm,
                                      cb.dflash);
      if (!st.is_ok())
        return st;
    }
  }

  // 3. Start 1-thread-per-GPU worker pool.
  st = workers.start(eng_cfg_.device_ids);
  if (!st.is_ok())
    return st;

  // 4. Phase 1: Parallel weight loading + repacking + fixed compute scratch
  //    strictly driven by each rank's compiled `Qwen4RankShardDesc`.
  ranks.resize(static_cast<size_t>(world_size));
  st = workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto rt = std::make_unique<RankRt>();
    rt->rank = rank;
    rt->device_id = dev_id;
    rt->shard = parallel_plan_.ranks[static_cast<size_t>(rank)];
    rt->gdn_comm = comm_bindings[static_cast<size_t>(rank)].gdn;
    rt->attn_comm = comm_bindings[static_cast<size_t>(rank)].attn;
    rt->moe_comm = comm_bindings[static_cast<size_t>(rank)].moe;
    rt->lm_comm = comm_bindings[static_cast<size_t>(rank)].lm;
    rt->dflash_comm = comm_bindings[static_cast<size_t>(rank)].dflash;

    EDGENG_TRY(rt->stream.create(dev_id));
    const size_t rank_weight_bytes =
        (eng_cfg_.weight_arena_bytes > 0)
            ? eng_cfg_.weight_arena_bytes
            : Qwen4ParallelPlanner::estimate_rank_weight_arena_bytes(
                  model_cfg_, use_dflash2_ ? &dflash_cfg_ : nullptr, rt->shard,
                  want_builtin_mtp, use_dflash2_,
                  eng_cfg_.dflash2_bf16_backbone);
    EDGENG_TRY(rt->weight_arena.init(dev_id, rank_weight_bytes));

    EDGENG_TRY(load_qwen4_rank_weights(
        kops_, qops_, archive, model_cfg_, rt->shard, rt->weight_arena,
        rt->weights, rt->stream.get(), /*load_builtin_mtp=*/want_builtin_mtp));

    if (use_dflash2_) {
      EDGENG_TRY(load_dflash2_rank_weights(
          kops_, dflash_archive, dflash_cfg_, rt->shard.dflash_tp_rank,
          rt->shard.dflash_tp_size, dev_id, eng_cfg_.dflash2_bf16_backbone,
          rt->weight_arena, rt->dflash2.weights, rt->stream.get()));
    }

    EDGENG_TRY(init_rank_fixed_scratch(*rt, model_cfg_, eng_cfg_));

    if (use_dflash2_) {
      EDGENG_TRY(rt->dflash2.init_runtime(
          dflash_cfg_, dev_id, rt->shard.dflash_tp_rank,
          rt->shard.dflash_tp_size, eng_cfg_.max_batch_slots,
          eng_cfg_.max_chunk_tokens, eng_cfg_.dflash2_bf16_backbone,
          eng_cfg_.dflash2_int4_lm_head, rt->scratch_arena, rt->stream.get()));
    }

    if (embed_uva) {
      rt->d_embed_uva = embed_uva.device_data(dev_id);
    }

    ranks[static_cast<size_t>(rank)] = std::move(rt);
    return Status::ok();
  });
  if (!st.is_ok())
    return st;

  has_builtin_mtp_ =
      !use_dflash2_ && eng_cfg_.enable_mtp && ranks[0]->weights.mtp.present;
  has_mtp_ = use_dflash2_ || has_builtin_mtp_;
  if (use_dflash2_) {
    const int32_t df_tp = parallel_plan_.ranks[0].dflash_tp_size;
    std::fprintf(
        stderr,
        "[EdgeNG] DFlash2 Draft Enabled: layers=%d block_size=%d "
        "sliding_window=%d backbone=%s lm_head=%s taps=%d "
        "ring_kv=%.1f MiB/slot/GPU codebooks=HostUVA\n",
        dflash_cfg_.num_hidden_layers, dflash_cfg_.block_size,
        dflash_cfg_.sliding_window,
        eng_cfg_.dflash2_bf16_backbone ? "BF16" : "Quant",
        eng_cfg_.dflash2_int4_lm_head ? "LowBit" : "Quant",
        dflash_cfg_.num_taps(),
        static_cast<double>(dflash2_slot_kv_bytes(dflash_cfg_, df_tp)) /
            (1024.0 * 1024.0));
  }
  has_vision_ = false;
  if (parallel_plan_.vision.enabled) {
    st = vision_encoder.init_stages(archive, vision_cfg_,
                                    parallel_plan_.vision.stages,
                                    /*max_patches=*/6400);
    if (!st.is_ok())
      return st;
    has_vision_ = vision_encoder.is_initialized();
  }

  // 5. Real GPU VRAM probe & Two-Phase KV Pool / Auto max_seq_len planning.
  const size_t runtime_headroom =
      eng_cfg_.use_cuda_graph ? (512ULL * 1024 * 1024) : (192ULL * 1024 * 1024);
  size_t min_total_vram = SIZE_MAX;
  size_t min_target_vram = SIZE_MAX;
  size_t max_fixed_used = 0;
  size_t gpu_kv_budget = SIZE_MAX;

  for (int r = 0; r < world_size; ++r) {
    const int dev_id = eng_cfg_.device_ids[static_cast<size_t>(r)];
    CudaDeviceGuard guard(dev_id);
    size_t free_b = 0;
    size_t total_b = 0;
    EDGENG_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const size_t used_b = total_b - free_b;

    size_t target_b = 0;
    if (static_cast<size_t>(r) < eng_cfg_.max_vram_bytes_per_gpu.size() &&
        eng_cfg_.max_vram_bytes_per_gpu[static_cast<size_t>(r)] > 0) {
      target_b = std::min(
          total_b, eng_cfg_.max_vram_bytes_per_gpu[static_cast<size_t>(r)]);
    } else if (eng_cfg_.max_vram_bytes > 0) {
      target_b = std::min(total_b, eng_cfg_.max_vram_bytes);
    } else {
      const float util =
          std::clamp(eng_cfg_.gpu_memory_utilization, 0.10f, 0.98f);
      target_b = static_cast<size_t>(static_cast<double>(total_b) * util);
    }

    min_total_vram = std::min(min_total_vram, total_b);
    min_target_vram = std::min(min_target_vram, target_b);
    max_fixed_used = std::max(max_fixed_used, used_b);

    if (target_b <= used_b + runtime_headroom) {
      char msg[320];
      std::snprintf(
          msg, sizeof(msg),
          "GPU %d VRAM budget %.2f GiB is insufficient after loading fixed "
          "weights/ViT/scratch (%.2f GiB used + %.2f GiB runtime headroom). "
          "Raise --max-vram / --gpu-memory-utilization or disable vision.",
          dev_id, static_cast<double>(target_b) / (1024.0 * 1024.0 * 1024.0),
          static_cast<double>(used_b) / (1024.0 * 1024.0 * 1024.0),
          static_cast<double>(runtime_headroom) / (1024.0 * 1024.0 * 1024.0));
      return Status::error(-1, msg);
    }
    const size_t budget_from_target = target_b - used_b - runtime_headroom;
    const size_t budget_from_free =
        (free_b > runtime_headroom) ? (free_b - runtime_headroom) : 0;
    gpu_kv_budget =
        std::min(gpu_kv_budget, std::min(budget_from_target, budget_from_free));
  }

  // Exact per-slot & per-page memory math matching `init_rank_kv_pool` and
  // `Qwen4PrefixCache::init_multi_slot`, derived from `RankShardDesc`.
  const int32_t num_slots = eng_cfg_.max_batch_slots;
  const auto &shard0 = parallel_plan_.ranks[0];
  const int32_t hk_l = shard0.gdn_k_head_count;
  const int32_t hv_l = shard0.gdn_v_head_count;
  const int32_t dqkv_l = (2 * hk_l + hv_l) * model_cfg_.linear_key_head_dim;
  const int32_t hkv_l = shard0.attn_kv_head_count;
  const int32_t hc_dim = model_cfg_.hc_hidden_size();

  int32_t num_gdn = 0;
  int32_t num_attn = 0;
  for (auto lt : model_cfg_.layer_types) {
    if (lt == LayerType::LinearAttention)
      ++num_gdn;
    else
      ++num_attn;
  }
  const int32_t total_kv_layers = num_attn + (has_builtin_mtp_ ? 1 : 0);

  const size_t gdn_per_slot =
      static_cast<size_t>(num_gdn) *
          (static_cast<size_t>(hv_l) * 128 * 128 * sizeof(float) +
           static_cast<size_t>(dqkv_l) * 3 * sizeof(__nv_bfloat16) +
           static_cast<size_t>(kMaxExchangeTokens) * dqkv_l *
               sizeof(__nv_bfloat16) +
           static_cast<size_t>(kMaxExchangeTokens) * (2 * hk_l + hv_l) * 128 *
               sizeof(float) +
           static_cast<size_t>(kMaxExchangeTokens) * 2 * hv_l * sizeof(float) +
           4096ULL) +
      static_cast<size_t>(hc_dim) * (model_cfg_.ple_conv_state_len() + 2) *
          sizeof(__nv_bfloat16);

  const size_t fixed_ring_per_slot =
      static_cast<size_t>(total_kv_layers) *
      (static_cast<size_t>(kRawIndexerRing) *
           (128 * sizeof(float) + 3 * sizeof(int32_t)) +
       1024ULL);

  // One physical 16-token KV page across all `total_kv_layers` (shared by ALL
  // active batch slots and GPU prefix cache!).
  const size_t shared_kv_bytes_per_page =
      static_cast<size_t>(total_kv_layers) *
      (static_cast<size_t>(hkv_l) * kKvPageSize *
           (2ULL * model_cfg_.head_dim * kKvElemB + 2ULL * kKvScaleB) +
       4ULL * (128ULL * kIdxElemB + kIdxScaleB));

  const size_t raw_layer_page =
      static_cast<size_t>(hkv_l) * kKvPageSize *
          (2ULL * model_cfg_.head_dim * kKvElemB + 2ULL * kKvScaleB) +
      4ULL * (128ULL * kIdxElemB + kIdxScaleB);
  const size_t layer_page_aligned = (raw_layer_page + 63ULL) & ~63ULL;
  const size_t prefix_kv_page_bytes =
      static_cast<size_t>(total_kv_layers) * layer_page_aligned;

  // Per-snapshot GDN recurrent + conv + PLE + last_hc + rings + 1 tail page
  // (+ fixed 5 MiB DFlash2 sliding KV ring when DFlash2 is enabled).
  const size_t dflash2_ring_bytes =
      use_dflash2_ ? dflash2_slot_kv_bytes(dflash_cfg_, shard0.dflash_tp_size)
                   : 0ULL;
  const size_t raw_rec_snap =
      static_cast<size_t>(num_gdn) *
          (static_cast<size_t>(hv_l) * 128 * 128 * sizeof(float) +
           static_cast<size_t>(dqkv_l) * 3 * sizeof(__nv_bfloat16)) +
      (2ULL * 4 * 2048 * 2) + (4ULL * 2048 * 2) +
      static_cast<size_t>(total_kv_layers) * 3ULL *
          (128ULL * sizeof(float) + 3ULL * sizeof(int32_t)) +
      prefix_kv_page_bytes;
  const size_t rec_dflash2_off = (raw_rec_snap + 255ULL) & ~255ULL;
  const size_t prefix_rec_snap_bytes =
      (rec_dflash2_off + dflash2_ring_bytes + 255ULL) & ~255ULL;

  // Tier-2 Pinned Host RAM KV Pool sizing (used for both Prefix Cache spill and
  // active cold-page Host UVA offloading).
  int32_t plan_host_snaps = 0;
  int32_t plan_host_kv_pages = 0;
  if (eng_cfg_.enable_prefix_cache || eng_cfg_.host_kv_cache_bytes > 0) {
    size_t host_budget_total = 0;
    const size_t avail_host = probe_host_mem_info().avail_bytes;
    if (eng_cfg_.host_kv_cache_bytes == 0) {
      host_budget_total = 0;
    } else if (eng_cfg_.host_kv_cache_bytes > 0) {
      host_budget_total = static_cast<size_t>(eng_cfg_.host_kv_cache_bytes);
      constexpr size_t kMinOsHeadroom = 2ULL * 1024 * 1024 * 1024;
      if (avail_host > 0 && host_budget_total + kMinOsHeadroom > avail_host) {
        char msg[256];
        std::snprintf(
            msg, sizeof(msg),
            "Requested --host-kv-cache-size=%.2f GiB exceeds available Host "
            "RAM (%.2f GiB MemAvailable, need >= 2.00 GiB OS headroom).",
            static_cast<double>(host_budget_total) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(avail_host) / (1024.0 * 1024.0 * 1024.0));
        return Status::error(-1, msg);
      }
    } else {
      // Auto mode: reserve 22 GiB for Host PLE/embed tables + 8 GiB OS margin.
      constexpr size_t kHostReserve = 30ULL * 1024 * 1024 * 1024;
      if (avail_host > kHostReserve + 512ULL * 1024 * 1024) {
        const size_t spare = avail_host - kHostReserve;
        host_budget_total =
            std::min<size_t>(spare / 4, 8ULL * 1024 * 1024 * 1024);
      }
    }

    const size_t host_budget_per_rank =
        host_budget_total / static_cast<size_t>(world_size);
    if (host_budget_per_rank >= prefix_rec_snap_bytes) {
      const int32_t max_h_snaps =
          static_cast<int32_t>(host_budget_per_rank / prefix_rec_snap_bytes);
      if (eng_cfg_.prefix_cache_host_entries > 0) {
        plan_host_snaps =
            std::min(eng_cfg_.prefix_cache_host_entries, max_h_snaps);
      } else {
        const int32_t target_h_snaps = static_cast<int32_t>(
            (host_budget_per_rank / 4) / prefix_rec_snap_bytes);
        plan_host_snaps =
            std::clamp(target_h_snaps, 1, std::min(128, max_h_snaps));
      }
      const size_t rem_h_pages_b =
          host_budget_per_rank -
          static_cast<size_t>(plan_host_snaps) * prefix_rec_snap_bytes;
      const int32_t max_h_pages =
          static_cast<int32_t>(rem_h_pages_b / prefix_kv_page_bytes);
      if (eng_cfg_.prefix_cache_host_kv_pages > 0) {
        plan_host_kv_pages =
            std::min(eng_cfg_.prefix_cache_host_kv_pages, max_h_pages);
      } else {
        plan_host_kv_pages = max_h_pages;
      }
    }
  }

  // Per-slot page tables & shared indexer score workspace sized for the model's
  // full logical context window (e.g. 1M tokens -> 1 MiB page tables + 8 MiB).
  const int32_t max_logical_pages =
      (model_cfg_.max_position_embeddings + kKvPageSize - 1) / kKvPageSize;
  const size_t active_fixed_bytes =
      static_cast<size_t>(num_slots) *
          (gdn_per_slot + fixed_ring_per_slot +
           static_cast<size_t>(max_logical_pages) *
               (sizeof(int32_t) + sizeof(uint32_t)) +
           4096ULL) +
      static_cast<size_t>(kMaxExchangeTokens) *
          static_cast<size_t>(max_logical_pages) * 4ULL * sizeof(float) +
      static_cast<size_t>(total_kv_layers) * 4096ULL + 8ULL * 1024 * 1024;

  // Small fixed GPU GDN snapshot reservation (default 8 snapshots ~= 247 MiB;
  // GPU KV pages themselves are 100% unified with active requests!).
  const size_t host_stage_gpu_bytes =
      (plan_host_kv_pages > 0) ? (64ULL * prefix_kv_page_bytes + 4096ULL) : 0;
  int32_t plan_gpu_snaps = 0;
  size_t gpu_snap_reserved = host_stage_gpu_bytes;
  if (eng_cfg_.enable_prefix_cache &&
      gpu_kv_budget > active_fixed_bytes + host_stage_gpu_bytes +
                          prefix_rec_snap_bytes + 2ULL * 1024 * 1024) {
    const size_t spare_for_snaps = gpu_kv_budget - active_fixed_bytes -
                                   host_stage_gpu_bytes - 2ULL * 1024 * 1024;
    const int32_t max_fit_snaps =
        static_cast<int32_t>(spare_for_snaps / prefix_rec_snap_bytes);
    if (eng_cfg_.prefix_cache_gpu_entries > 0) {
      plan_gpu_snaps =
          std::min(eng_cfg_.prefix_cache_gpu_entries, max_fit_snaps);
    } else {
      // Reserve up to 8 hot GDN snapshots (~247 MiB), or ~6% of KV budget if
      // VRAM is tight, leaving ~94%+ of VRAM for the unified physical KV pool.
      const int32_t auto_snaps =
          static_cast<int32_t>((spare_for_snaps / 16) / prefix_rec_snap_bytes);
      plan_gpu_snaps = std::clamp(auto_snaps, 1, std::min(8, max_fit_snaps));
    }
    gpu_snap_reserved =
        static_cast<size_t>(plan_gpu_snaps) * prefix_rec_snap_bytes +
        host_stage_gpu_bytes + 2ULL * 1024 * 1024;
  }

  if (gpu_kv_budget <= active_fixed_bytes + gpu_snap_reserved +
                           16ULL * shared_kv_bytes_per_page) {
    char msg[320];
    std::snprintf(
        msg, sizeof(msg),
        "Available GPU KV budget (%.2f GiB/GPU) cannot hold per-slot GDN "
        "states for max_batch_size=%d (%.2f GiB) plus minimum 256-token KV "
        "pool. Raise --max-vram or reduce --max-batch-size.",
        static_cast<double>(gpu_kv_budget) / (1024.0 * 1024.0 * 1024.0),
        num_slots,
        static_cast<double>(active_fixed_bytes + gpu_snap_reserved) /
            (1024.0 * 1024.0 * 1024.0));
    return Status::error(-1, msg);
  }

  // Reserve GPU-resident compressed-key mirror for Host UVA pages so Indexer
  // Top-K always runs at full GPU HBM speed.
  const size_t k_comp_bytes_per_page = static_cast<size_t>(total_kv_layers) *
                                       4ULL * (128ULL * kIdxElemB + kIdxScaleB);
  const size_t avail_before_comp =
      gpu_kv_budget - active_fixed_bytes - gpu_snap_reserved;
  const int32_t min_gpu_kv_pages = std::max(32, num_slots * 16);
  const size_t min_gpu_kv_bytes =
      static_cast<size_t>(min_gpu_kv_pages) * shared_kv_bytes_per_page;
  if (plan_host_kv_pages > 0 && avail_before_comp > min_gpu_kv_bytes) {
    const int32_t max_mirror_pages = static_cast<int32_t>(
        (avail_before_comp - min_gpu_kv_bytes) / k_comp_bytes_per_page);
    plan_host_kv_pages = std::min(plan_host_kv_pages, max_mirror_pages);
  } else if (avail_before_comp <= min_gpu_kv_bytes) {
    plan_host_kv_pages = 0;
  }
  const size_t host_k_comp_mirror_bytes =
      static_cast<size_t>(plan_host_kv_pages) * k_comp_bytes_per_page;

  // Remaining GPU VRAM becomes ONE unified physical KV page pool shared across
  // ALL active batch slots and cached prefixes!
  const size_t avail_for_kv_pages =
      avail_before_comp - host_k_comp_mirror_bytes;
  int32_t total_gpu_pages =
      static_cast<int32_t>(avail_for_kv_pages / shared_kv_bytes_per_page);
  if (eng_cfg_.max_gpu_kv_pages_override > 0) {
    total_gpu_pages =
        std::min(total_gpu_pages, eng_cfg_.max_gpu_kv_pages_override);
  }
  const int32_t total_comp_pages = total_gpu_pages + plan_host_kv_pages;
  const int32_t total_addressable_pages =
      (eng_cfg_.enable_active_uva_offload && plan_host_kv_pages > 0)
          ? (total_gpu_pages + plan_host_kv_pages)
          : total_gpu_pages;
  const int32_t max_supported_tokens =
      std::min(model_cfg_.max_position_embeddings,
               ((total_addressable_pages * kKvPageSize) / 256) * 256);

  const bool auto_max_seq = (eng_cfg_.max_seq_len <= 0);
  int32_t effective_max_seq = 0;

  if (!auto_max_seq) {
    if (eng_cfg_.max_seq_len > model_cfg_.max_position_embeddings) {
      char msg[256];
      std::snprintf(
          msg, sizeof(msg),
          "Requested --max-seq-len=%d exceeds model max_position_embeddings=%d",
          eng_cfg_.max_seq_len, model_cfg_.max_position_embeddings);
      return Status::error(-1, msg);
    }
    const int32_t req_pages =
        (eng_cfg_.max_seq_len + kKvPageSize - 1) / kKvPageSize;
    if (req_pages > total_addressable_pages) {
      const size_t req_kv_bytes =
          static_cast<size_t>(req_pages) * shared_kv_bytes_per_page;
      const double needed_gib =
          static_cast<double>(max_fixed_used + runtime_headroom +
                              active_fixed_bytes + gpu_snap_reserved +
                              req_kv_bytes) /
          (1024.0 * 1024.0 * 1024.0);
      char msg[384];
      std::snprintf(
          msg, sizeof(msg),
          "Requested max_seq_len=%d requires %d KV pages (%.2f GiB/GPU), but "
          "GPU+Host KV pool has %d pages (%d GPU + %d Host). Reduce "
          "--max-seq-len <= %d, use --max-seq-len auto, or raise --max-vram / "
          "--host-kv-cache-size (all-GPU needs >= %.2f GiB).",
          eng_cfg_.max_seq_len, req_pages,
          static_cast<double>(req_kv_bytes) / (1024.0 * 1024.0 * 1024.0),
          total_addressable_pages, total_gpu_pages, plan_host_kv_pages,
          max_supported_tokens, needed_gib);
      return Status::error(-1, msg);
    }
    effective_max_seq = eng_cfg_.max_seq_len;
  } else {
    if (max_supported_tokens < 256) {
      return Status::error(
          -1, "Insufficient GPU VRAM budget to derive effective max_seq_len");
    }
    effective_max_seq = max_supported_tokens;
  }

  eng_cfg_.max_seq_len = effective_max_seq;

  // 6. Phase 2: Pre-allocate ONE unified physical GPU KV pool + GPU-resident
  //    k_comp mirror + per-slot GDN states & page tables on all ranks.
  st = workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rt = *ranks[static_cast<size_t>(rank)];
    return init_rank_kv_pool(rt, model_cfg_, eng_cfg_, total_gpu_pages,
                             total_comp_pages, max_logical_pages,
                             has_builtin_mtp_);
  });
  if (!st.is_ok())
    return st;

  // 7. Phase 2b: Bind unified physical GPU KV pool manager & optional Two-Tier
  //    Prefix Cache snapshots + Pinned Host KV spill pool.
  {
    std::vector<std::vector<RankStatePointers>> rptrs(
        static_cast<size_t>(world_size));
    for (int r = 0; r < world_size; ++r) {
      auto &rt = *ranks[static_cast<size_t>(r)];
      rptrs[static_cast<size_t>(r)].reserve(rt.slots.size());
      for (size_t s = 0; s < rt.slots.size(); ++s) {
        const auto &sl = rt.slots[s];
        RankStatePointers p;
        p.rank = r;
        p.device_id = rt.device_id;
        p.num_gdn_layers = static_cast<int32_t>(sl.gdn_states.size());
        p.gdn_hv_local = rt.gdn_cfg.num_v_heads;
        p.gdn_dqkv_local =
            (2 * rt.gdn_cfg.num_k_heads + rt.gdn_cfg.num_v_heads) *
            rt.gdn_cfg.head_dim;
        p.attn_hkv_local = rt.attn_cfg.num_kv_heads;
        p.attn_head_dim = model_cfg_.head_dim;
        p.kv_elem_bytes = kKvElemB;
        p.kv_scale_bytes = kKvScaleB;
        p.idx_elem_bytes = kIdxElemB;
        p.idx_scale_bytes = kIdxScaleB;
        p.k_comp_capacity_pages = total_comp_pages;
        p.has_mtp = has_builtin_mtp_;
        p.gdn_states = sl.gdn_states;
        p.gdn_convs = sl.gdn_convs;
        p.ple_conv_state = sl.ple_conv_state;
        p.last_hc = sl.last_hc;
        for (const auto &kv_slot : sl.attn_kv) {
          p.k_cache.push_back(reinterpret_cast<uint8_t *>(kv_slot.kv.k_cache));
          p.v_cache.push_back(reinterpret_cast<uint8_t *>(kv_slot.kv.v_cache));
          p.k_scales.push_back(
              reinterpret_cast<uint8_t *>(kv_slot.kv.k_scales));
          p.v_scales.push_back(
              reinterpret_cast<uint8_t *>(kv_slot.kv.v_scales));
          p.k_comp.push_back(reinterpret_cast<uint8_t *>(kv_slot.k_comp));
          p.k_comp_scale.push_back(
              reinterpret_cast<uint8_t *>(kv_slot.k_comp_scale));
          p.k_raw_ring.push_back(kv_slot.k_raw_ring);
          p.k_pos_ring.push_back(kv_slot.k_pos_ring);
        }
        if (has_builtin_mtp_) {
          p.k_cache.push_back(
              reinterpret_cast<uint8_t *>(sl.mtp_kv.kv.k_cache));
          p.v_cache.push_back(
              reinterpret_cast<uint8_t *>(sl.mtp_kv.kv.v_cache));
          p.k_scales.push_back(
              reinterpret_cast<uint8_t *>(sl.mtp_kv.kv.k_scales));
          p.v_scales.push_back(
              reinterpret_cast<uint8_t *>(sl.mtp_kv.kv.v_scales));
          p.k_comp.push_back(reinterpret_cast<uint8_t *>(sl.mtp_kv.k_comp));
          p.k_comp_scale.push_back(
              reinterpret_cast<uint8_t *>(sl.mtp_kv.k_comp_scale));
          p.k_raw_ring.push_back(sl.mtp_kv.k_raw_ring);
          p.k_pos_ring.push_back(sl.mtp_kv.k_pos_ring);
        }
        p.num_attn_layers = static_cast<int32_t>(p.k_cache.size());
        if (use_dflash2_ && rt.dflash2.active) {
          p.dflash2_kv_ring = rt.dflash2.slot_kv_rings[s];
          p.dflash2_kv_bytes = rt.dflash2.slot_kv_bytes;
        }
        rptrs[static_cast<size_t>(r)].push_back(std::move(p));
      }
    }
    Qwen4PrefixCacheConfig pccfg;
    pccfg.prefix_caching_enabled =
        eng_cfg_.enable_prefix_cache && (plan_gpu_snaps > 0);
    pccfg.total_gpu_kv_pages = total_gpu_pages;
    pccfg.max_gpu_entries = plan_gpu_snaps;
    pccfg.max_host_entries = pccfg.prefix_caching_enabled ? plan_host_snaps : 0;
    pccfg.max_host_kv_pages = plan_host_kv_pages;
    st = prefix_cache.init_multi_slot(pccfg, rptrs);
    if (!st.is_ok())
      return st;
    has_prefix_cache_ = prefix_cache.prefix_caching_enabled();

    // Bind per-rank, per-layer Host UVA KV slab base pointers for fused
    // GPU+Host-UVA attention.
    for (int r = 0; r < world_size; ++r) {
      auto &rt = *ranks[static_cast<size_t>(r)];
      rt.host_kv_page_stride = prefix_cache.host_layer_page_bytes(r);
      const int32_t n_attn = static_cast<int32_t>(rt.slots[0].attn_kv.size()) +
                             (has_builtin_mtp_ ? 1 : 0);
      for (int32_t l = 0; l < n_attn && l < 12; ++l) {
        rt.host_kv_uva_ptrs[static_cast<size_t>(l)] =
            prefix_cache.host_kv_uva_layer_ptr(r, l);
      }
    }
  }

  // Record finalized memory plan & emit concise startup summary.
  const auto pc_stats = prefix_cache.stats();
  mem_plan_.effective_max_seq_len = effective_max_seq;
  mem_plan_.max_seq_len_auto = auto_max_seq;
  mem_plan_.gpu_total_bytes_min = min_total_vram;
  mem_plan_.gpu_target_bytes_min = min_target_vram;
  mem_plan_.gpu_fixed_used_max = max_fixed_used;
  mem_plan_.gpu_kv_pool_bytes_per_rank =
      ranks[0]->kv_arena.used_bytes() + pc_stats.gpu_snapshot_bytes_per_rank;
  mem_plan_.gpu_total_kv_pages = total_gpu_pages;
  mem_plan_.gpu_prefix_snapshots = has_prefix_cache_ ? plan_gpu_snaps : 0;
  mem_plan_.host_kv_pool_bytes_total = pc_stats.host_bytes_total;
  mem_plan_.host_prefix_snapshots = pc_stats.max_host_entries;
  mem_plan_.host_prefix_kv_pages = pc_stats.max_host_kv_pages;

  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  std::fprintf(
      stderr,
      "[EdgeNG] Qwen4 Memory Plan (%d GPU%s, target=%.2f/%.2f GiB, "
      "fixed=%.2f GiB): effective_max_seq_len=%d (%s) | max_batch=%d | "
      "Unified GPU KV Pool=%.2f GiB/GPU (%d pages / %dK tok shared, %d GDN "
      "snapshots) | Host KV Pool=%.2f GiB (%d snapshots, %d pages / %dK tok)\n",
      world_size, (world_size > 1 ? "s" : ""),
      static_cast<double>(mem_plan_.gpu_target_bytes_min) / kGiB,
      static_cast<double>(mem_plan_.gpu_total_bytes_min) / kGiB,
      static_cast<double>(mem_plan_.gpu_fixed_used_max) / kGiB,
      mem_plan_.effective_max_seq_len,
      (mem_plan_.max_seq_len_auto ? "auto" : "explicit"), num_slots,
      static_cast<double>(mem_plan_.gpu_kv_pool_bytes_per_rank) / kGiB,
      mem_plan_.gpu_total_kv_pages,
      (mem_plan_.gpu_total_kv_pages * kKvPageSize) / 1000,
      mem_plan_.gpu_prefix_snapshots,
      static_cast<double>(mem_plan_.host_kv_pool_bytes_total) / kGiB,
      mem_plan_.host_prefix_snapshots, mem_plan_.host_prefix_kv_pages,
      (mem_plan_.host_prefix_kv_pages * kKvPageSize) / 1000);

  if (eng_cfg_.prefault_host_tables) {
    // Release GPU-resident weight shards from OS page cache while preserving
    // the Host PLE + embed_tokens shard so it stays hot in RAM.
    archive.advise_dontneed_except({"ple_embedding", "embed_tokens"});
    host_tables.prefault_tables(8);
  }
  for (int32_t s = 0; s < eng_cfg_.max_batch_slots; ++s) {
    st = reset_sequence(s);
    if (!st.is_ok())
      return st;
  }
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::warmup(int32_t default_mtp_k) {
  if (slots_.empty()) {
    return Status::error(-1, "Engine must be initialized before warmup");
  }
  const auto t0 = std::chrono::steady_clock::now();
  const bool saved_pc = has_prefix_cache_;
  const uint64_t saved_rng = rng_state_;
  has_prefix_cache_ = false;

  auto cleanup = [&]() {
    (void)reset_sequence(0);
    slots_[0].in_use = false;
    has_prefix_cache_ = saved_pc;
    rng_state_ = saved_rng;
  };

  // 1. Prefill warmup (1 full chunk <= 512 tokens) to trigger lazy CUDA module
  //    loading, dynamic SMEM attributes, PCIe AllReduce paths, and P0 clocks.
  const int32_t warm_prefill = std::min(
      eng_cfg_.max_chunk_tokens, std::max(16, eng_cfg_.max_seq_len - 32));
  std::vector<int32_t> dummy_prompt(static_cast<size_t>(warm_prefill), 1);
  int32_t first_tok = -1;
  auto st = prefill_with_embeds(dummy_prompt.data(), nullptr, nullptr,
                                warm_prefill, 0.0f, first_tok, nullptr, nullptr,
                                /*slot_id=*/0, /*top_p=*/1.0f, /*top_k=*/0);
  if (!st.is_ok()) {
    cleanup();
    return st;
  }

  // 2. Pre-capture hot B=1 (slot 0) Whole-Step CUDA Graphs:
  //    - Dense buckets: 256 (short prompts <=256) and 512 (257..512)
  //    - Sparse buckets: 4K, 8K, 16K (covering typical 2K..16K agent prompts)
  int32_t graphs_warmed = 0;
  const int32_t max_spec_k =
      use_dflash2_ ? std::min(eng_cfg_.max_mtp_k, dflash_cfg_.block_size - 1)
                   : eng_cfg_.max_mtp_k;
  const int32_t warm_k =
      has_mtp_ ? std::clamp(default_mtp_k, 0, max_spec_k) : 0;
  if (eng_cfg_.use_cuda_graph) {
    auto &sl = slots_[0];
    int32_t next_tok = -1;
    // Short-prompt dense bucket (code 1: <= 256 tokens): K=0 and K=warm_k.
    if (warm_prefill >= 64) {
      sl.main_kv_len = 64;
      sl.mtp_kv_len = has_builtin_mtp_ ? 63 : 0;
      sl.next_text_pos = 64;
      sl.mrope_pos_delta = 0;
      sl.pending_tok = 1;
    }
    st = decode_step(0.0f, next_tok, nullptr, 0, 1.0f, 0);
    if (!st.is_ok()) {
      cleanup();
      return st;
    }
    ++graphs_warmed;

    if (warm_k > 0) {
      std::vector<int32_t> acc;
      st = mtp_step(warm_k, 0.0f, acc, nullptr, 0, 1.0f, 0);
      if (!st.is_ok()) {
        cleanup();
        return st;
      }
      graphs_warmed += 2; // Whole-Draft + Whole-Verify (dense <=256)

      // Medium-prompt dense bucket (code 2: 257..512 tokens) when pref >= 320.
      if (warm_prefill >= 320) {
        sl.main_kv_len = 320;
        sl.mtp_kv_len = has_builtin_mtp_ ? 319 : 0;
        sl.next_text_pos = 320;
        sl.mrope_pos_delta = 0;
        sl.pending_tok = 1;
        st = mtp_step(warm_k, 0.0f, acc, nullptr, 0, 1.0f, 0);
        if (!st.is_ok()) {
          cleanup();
          return st;
        }
        graphs_warmed += 2;
      }
    }

    const int32_t sparse_targets[] = {2064, 4112, 8208}; // 4K, 8K, 16K buckets
    std::vector<int32_t> active_targets;
    int32_t max_needed_pages = 0;
    const int32_t total_free_pages =
        static_cast<int32_t>(sl.page_table.size()) +
        prefix_cache.available_gpu_pages();
    for (int32_t tkv : sparse_targets) {
      if (tkv <= model_cfg_.indexer_budget)
        continue;
      const int32_t need_pg =
          (tkv + warm_k + 32 + kKvPageSize - 1) / kKvPageSize;
      if (tkv + warm_k + 32 <= eng_cfg_.max_seq_len &&
          need_pg <= total_free_pages) {
        active_targets.push_back(tkv);
        max_needed_pages = std::max(max_needed_pages, need_pg);
      }
    }

    if (!active_targets.empty()) {
      st = ensure_slot_pages(0, max_needed_pages);
      if (!st.is_ok()) {
        cleanup();
        return st;
      }
      int32_t max_phys = 0;
      for (int32_t p : sl.page_table) {
        max_phys = std::max(max_phys, p);
      }
      const int32_t zero_pages = max_phys + 1;
      const int32_t hkv_l = parallel_plan_.ranks[0].attn_kv_head_count;
      const size_t sc_bytes = static_cast<size_t>(zero_pages) * hkv_l *
                              kKvPageSize * sizeof(typename Qwen4T::KvScale);
      const size_t kc_sc_bytes = static_cast<size_t>(zero_pages) * 4 *
                                 sizeof(typename Qwen4T::IdxScale);

      // Zero KV & compressed-key scales for warmup pages so uninitialized VRAM
      // never introduces NaN/Inf during sparse graph capture.
      st = workers.run_all([&](int rank, int dev_id) -> Status {
        CudaDeviceGuard guard(dev_id);
        auto &rt = *ranks[static_cast<size_t>(rank)];
        auto &rsl = rt.slots[0];
        for (auto &akv : rsl.attn_kv) {
          EDGENG_CUDA_CHECK(
              cudaMemsetAsync(akv.kv.k_scales, 0, sc_bytes, rt.stream.get()));
          EDGENG_CUDA_CHECK(
              cudaMemsetAsync(akv.kv.v_scales, 0, sc_bytes, rt.stream.get()));
          EDGENG_CUDA_CHECK(cudaMemsetAsync(akv.k_comp_scale, 0, kc_sc_bytes,
                                            rt.stream.get()));
        }
        if (has_builtin_mtp_ && rsl.mtp_kv.kv.k_scales != nullptr) {
          EDGENG_CUDA_CHECK(cudaMemsetAsync(rsl.mtp_kv.kv.k_scales, 0, sc_bytes,
                                            rt.stream.get()));
          EDGENG_CUDA_CHECK(cudaMemsetAsync(rsl.mtp_kv.kv.v_scales, 0, sc_bytes,
                                            rt.stream.get()));
          EDGENG_CUDA_CHECK(cudaMemsetAsync(rsl.mtp_kv.k_comp_scale, 0,
                                            kc_sc_bytes, rt.stream.get()));
        }
        return Status::ok();
      });
      if (!st.is_ok()) {
        cleanup();
        return st;
      }

      for (int32_t tkv : active_targets) {
        sl.main_kv_len = tkv;
        sl.mtp_kv_len = has_builtin_mtp_ ? (tkv - 1) : 0;
        sl.next_text_pos = tkv;
        sl.mrope_pos_delta = 0;
        sl.pending_tok = 1;
        if (warm_k > 0) {
          std::vector<int32_t> acc;
          st = mtp_step(warm_k, 0.0f, acc, nullptr, 0, 1.0f, 0);
          if (!st.is_ok()) {
            cleanup();
            return st;
          }
          graphs_warmed += 2;
        } else {
          st = decode_step(0.0f, next_tok, nullptr, 0, 1.0f, 0);
          if (!st.is_ok()) {
            cleanup();
            return st;
          }
          ++graphs_warmed;
        }
      }
    }
  }

  // 3. Minimal ViT warmup (image_hash = 0 bypasses LRU cache) to initialize
  //    cuBLAS handles and vision kernels once before serving.
  bool vision_warmed = false;
  if (has_vision_) {
    const int32_t m = std::max(2, vision_cfg_.spatial_merge_size);
    const std::array<int32_t, 3> g = {1, m, m};
    std::vector<uint16_t> dummy_px(
        static_cast<size_t>(m * m) * vision_cfg_.patch_input_dim(), 0);
    std::vector<uint16_t> vis_emb;
    st = vision_encoder.encode_image(dummy_px.data(), g,
                                     /*image_hash=*/0, vis_emb);
    if (!st.is_ok()) {
      cleanup();
      return st;
    }
    vision_warmed = true;
  }

  cleanup();
  const auto t1 = std::chrono::steady_clock::now();
  const double warm_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  std::fprintf(stderr,
               "[EdgeNG] Warmup complete in %.1f ms (prefill=%d, graphs=%d, "
               "mtp_k=%d, vision=%d)\n",
               warm_ms, warm_prefill, graphs_warmed, warm_k,
               vision_warmed ? 1 : 0);
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::upload_slot_page_table_range(
    int32_t slot_id, int32_t start_lp, int32_t count) {
  const auto &sl = slots_[static_cast<size_t>(slot_id)];
  const int32_t *src = sl.page_table.data() + start_lp;
  const size_t bytes =
      (count > 0) ? (static_cast<size_t>(count) * sizeof(int32_t)) : 0;
  return workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rt = *ranks[static_cast<size_t>(rank)];
    rt.slots[static_cast<size_t>(slot_id)].has_host_pages = sl.has_host_pages;
    if (rt.active_slot_id == slot_id) {
      rt.active_has_host_pages = sl.has_host_pages;
    }
    if (count > 0) {
      int32_t *h_pin = rt.h_page_table_pin.data() +
                       static_cast<size_t>(slot_id) * rt.max_logical_pages +
                       start_lp;
      std::memcpy(h_pin, src, bytes);
      int32_t *dst =
          rt.slots[static_cast<size_t>(slot_id)].d_page_table + start_lp;
      EDGENG_CUDA_CHECK(cudaMemcpyAsync(
          dst, h_pin, bytes, cudaMemcpyHostToDevice, rt.stream.get()));
    }
    return Status::ok();
  });
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::poll_and_commit_pending_offload(
    bool force_wait) {
  if (!pending_offload_.active)
    return Status::ok();
  if (!force_wait &&
      !prefix_cache.is_offload_epoch_ready(pending_offload_.epoch)) {
    return Status::ok();
  }
  if (force_wait && pending_offload_.epoch > 0) {
    std::vector<cudaStream_t> rank_streams;
    rank_streams.reserve(ranks.size());
    for (const auto &rt : ranks) {
      rank_streams.push_back(rt->stream.get());
    }
    EDGENG_TRY(
        prefix_cache.wait_offload_epoch(pending_offload_.epoch, &rank_streams));
  }

  std::vector<int32_t> min_lp(slots_.size(), INT_MAX);
  std::vector<int32_t> max_lp(slots_.size(), -1);
  const size_t n = pending_offload_.slots.size();
  for (size_t k = 0; k < n; ++k) {
    const int32_t s = pending_offload_.slots[k];
    const int32_t lp = pending_offload_.lps[k];
    auto &tsl = slots_[static_cast<size_t>(s)];
    tsl.page_table[static_cast<size_t>(lp)] =
        pending_offload_.neg_host_pages[k];
    tsl.has_host_pages = true;
    tsl.num_host_pages += 1;
    min_lp[static_cast<size_t>(s)] =
        std::min(min_lp[static_cast<size_t>(s)], lp);
    max_lp[static_cast<size_t>(s)] =
        std::max(max_lp[static_cast<size_t>(s)], lp);
  }
  for (size_t s = 0; s < slots_.size(); ++s) {
    if (max_lp[s] >= min_lp[s]) {
      EDGENG_TRY(upload_slot_page_table_range(
          static_cast<int32_t>(s), min_lp[s], max_lp[s] - min_lp[s] + 1));
    }
  }
  prefix_cache.complete_offload_active_pages(pending_offload_.gpu_phys);
  pending_offload_.clear();
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
void Qwen4EngineImpl<KernelsT, Qwen4T>::cancel_pending_offload_for_slot(
    int32_t slot_id) {
  if (!pending_offload_.active)
    return;
  if (slot_id >= 0) {
    bool touches = false;
    for (int32_t s : pending_offload_.slots) {
      if (s == slot_id) {
        touches = true;
        break;
      }
    }
    if (!touches)
      return;
  }
  prefix_cache.cancel_offload_active_pages(pending_offload_.epoch,
                                           pending_offload_.neg_host_pages);
  pending_offload_.clear();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::poll_and_commit_pending_promote(
    bool force_wait) {
  if (!pending_promote_.active)
    return Status::ok();
  if (!force_wait && !prefix_cache.is_promote_ready()) {
    return Status::ok();
  }
  if (force_wait) {
    std::vector<cudaStream_t> rank_streams;
    rank_streams.reserve(ranks.size());
    for (const auto &rt : ranks) {
      rank_streams.push_back(rt->stream.get());
    }
    EDGENG_TRY(prefix_cache.wait_promote_done(&rank_streams));
  }

  std::vector<int32_t> min_lp(slots_.size(), INT_MAX);
  std::vector<int32_t> max_lp(slots_.size(), -1);
  const size_t n = pending_promote_.slots.size();
  for (size_t k = 0; k < n; ++k) {
    const int32_t s = pending_promote_.slots[k];
    const int32_t lp = pending_promote_.lps[k];
    auto &tsl = slots_[static_cast<size_t>(s)];
    tsl.page_table[static_cast<size_t>(lp)] = pending_promote_.gpu_phys[k];
    if (tsl.num_host_pages > 0)
      tsl.num_host_pages -= 1;
    tsl.has_host_pages = (tsl.num_host_pages > 0);
    min_lp[static_cast<size_t>(s)] =
        std::min(min_lp[static_cast<size_t>(s)], lp);
    max_lp[static_cast<size_t>(s)] =
        std::max(max_lp[static_cast<size_t>(s)], lp);
  }
  for (size_t s = 0; s < slots_.size(); ++s) {
    if (max_lp[s] >= min_lp[s]) {
      EDGENG_TRY(upload_slot_page_table_range(
          static_cast<int32_t>(s), min_lp[s], max_lp[s] - min_lp[s] + 1));
    }
  }
  prefix_cache.complete_promote_host_pages(pending_promote_.neg_host_pages);
  pending_promote_.clear();
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
void Qwen4EngineImpl<KernelsT, Qwen4T>::cancel_pending_promote_for_slot(
    int32_t slot_id) {
  if (hot_hits_pending_) {
    if (slot_id < 0 || std::find(hot_hits_slots_.begin(), hot_hits_slots_.end(),
                                 slot_id) != hot_hits_slots_.end()) {
      hot_hits_pending_ = false;
      hot_hits_slots_.clear();
      hot_hits_pages_.clear();
    }
  }
  if (!pending_promote_.active)
    return;
  if (slot_id >= 0) {
    bool touches = false;
    for (int32_t s : pending_promote_.slots) {
      if (s == slot_id) {
        touches = true;
        break;
      }
    }
    if (!touches)
      return;
  }
  prefix_cache.cancel_promote_host_pages(pending_promote_.gpu_phys);
  pending_promote_.clear();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::sync_sparse_hotness_and_maybe_promote(
    const int32_t *slot_ids, int32_t B) {
  if (B <= 0)
    return Status::ok();

  // Always harvest completed background transfers with zero stall.
  EDGENG_TRY(poll_and_commit_pending_promote(/*force_wait=*/false));
  EDGENG_TRY(poll_and_commit_pending_offload(/*force_wait=*/false));

  if (!eng_cfg_.enable_sparse_hot_promotion ||
      prefix_cache.max_host_kv_pages() <= 0) {
    return Status::ok();
  }

  // Consume previously enqueued async D2H hit-count snapshot with ZERO
  // `cudaStreamSynchronize` (completed naturally by the decode step's sync!).
  bool just_sampled = false;
  if (hot_hits_pending_) {
    const auto &rt0 = *ranks[0];
    for (size_t i = 0; i < hot_hits_slots_.size(); ++i) {
      const int32_t sid = hot_hits_slots_[i];
      auto &sl = slots_[static_cast<size_t>(sid)];
      if (!sl.has_host_pages)
        continue;
      const size_t n_lp = std::min(hot_hits_pages_[i], sl.page_table.size());
      if (sl.page_hotness.size() < n_lp) {
        sl.page_hotness.resize(n_lp, 0);
      }
      const uint32_t *h_src = rt0.h_page_hits_pin.data() +
                              static_cast<size_t>(sid) * rt0.max_logical_pages;
      for (size_t lp = 0; lp < n_lp; ++lp) {
        sl.page_hotness[lp] = ((sl.page_hotness[lp] * 3u) >> 2) + h_src[lp];
      }
    }
    hot_hits_pending_ = false;
    hot_hits_slots_.clear();
    hot_hits_pages_.clear();
    just_sampled = true;
  }

  // Zero overhead on all-GPU paths: exit immediately if no active slot holds
  // Host UVA pages.
  bool any_host = false;
  int32_t max_steps = 0;
  for (int32_t b = 0; b < B; ++b) {
    auto &sl = slots_[static_cast<size_t>(slot_ids[b])];
    if (sl.has_host_pages) {
      any_host = true;
      sl.decode_steps_since_hot_sync += 1;
      max_steps = std::max(max_steps, sl.decode_steps_since_hot_sync);
    }
  }
  if (!any_host)
    return Status::ok();

  // Enqueue next async D2H hit-count copy without blocking host CPU.
  const int32_t interval = std::max(1, eng_cfg_.sparse_promote_interval_steps);
  if (max_steps >= interval) {
    auto &rt0 = *ranks[0];
    CudaDeviceGuard guard(rt0.device_id);
    cudaStream_t s0 = rt0.stream.get();
    hot_hits_slots_.clear();
    hot_hits_pages_.clear();
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = slot_ids[b];
      auto &sl = slots_[static_cast<size_t>(sid)];
      if (!sl.has_host_pages)
        continue;
      sl.decode_steps_since_hot_sync = 0;
      const size_t cur_pages = sl.page_table.size();
      uint32_t *d_hits = rt0.slots[static_cast<size_t>(sid)].d_page_hit_counts;
      if (cur_pages == 0 || d_hits == nullptr)
        continue;
      uint32_t *h_dst = rt0.h_page_hits_pin.data() +
                        static_cast<size_t>(sid) * rt0.max_logical_pages;
      const size_t bytes = cur_pages * sizeof(uint32_t);
      EDGENG_CUDA_CHECK(
          cudaMemcpyAsync(h_dst, d_hits, bytes, cudaMemcpyDeviceToHost, s0));
      EDGENG_CUDA_CHECK(cudaMemsetAsync(d_hits, 0, bytes, s0));
      hot_hits_slots_.push_back(sid);
      hot_hits_pages_.push_back(cur_pages);
    }
    hot_hits_pending_ = !hot_hits_slots_.empty();
  }

  if (pending_promote_.active || pending_offload_.active)
    return Status::ok();

  const int32_t low_wm =
      std::min(std::max(16, eng_cfg_.offload_low_watermark_pages),
               std::max(16, mem_plan_.gpu_total_kv_pages / 8));
  const int32_t avail_gpu = prefix_cache.available_gpu_pages();
  const int32_t free_for_promote = std::max(0, avail_gpu - low_wm);

  // Between sample intervals, only trigger immediate promotion when a prior
  // swap offload just opened GPU headroom above `low_wm`.
  if (!just_sampled && free_for_promote <= 0)
    return Status::ok();

  struct HotHostCand {
    int32_t slot;
    int32_t lp;
    int32_t neg_hp;
    uint32_t score;
  };
  std::vector<HotHostCand> hot_host;
  const uint32_t min_promote_score = (free_for_promote > 0) ? 4u : 8u;
  for (int32_t b = 0; b < B; ++b) {
    const int32_t sid = slot_ids[b];
    const auto &sl = slots_[static_cast<size_t>(sid)];
    if (!sl.has_host_pages)
      continue;
    const size_t n_lp = std::min(sl.page_table.size(), sl.page_hotness.size());
    for (size_t lp = 0; lp < n_lp; ++lp) {
      const int32_t phys = sl.page_table[lp];
      if (phys < 0 && sl.page_hotness[lp] >= min_promote_score) {
        hot_host.push_back(HotHostCand{sid, static_cast<int32_t>(lp), phys,
                                       sl.page_hotness[lp]});
      }
    }
  }
  if (hot_host.empty())
    return Status::ok();

  std::sort(hot_host.begin(), hot_host.end(),
            [](const HotHostCand &a, const HotHostCand &b) {
              if (a.score != b.score)
                return a.score > b.score;
              if (a.slot != b.slot)
                return a.slot < b.slot;
              return a.lp < b.lp;
            });

  const int32_t max_batch =
      std::clamp(eng_cfg_.sparse_promote_max_pages, 1, 64);

  // Case 1: Free GPU pool headroom exists above `low_wm` -> immediately
  // promote hottest Host UVA pages asynchronously on `h2d_stream`.
  if (free_for_promote > 0) {
    const int32_t n_prom =
        std::min<int32_t>(static_cast<int32_t>(hot_host.size()),
                          std::min(free_for_promote, max_batch));
    std::vector<int32_t> p_slots, p_lps, p_negs;
    p_slots.reserve(static_cast<size_t>(n_prom));
    p_lps.reserve(static_cast<size_t>(n_prom));
    p_negs.reserve(static_cast<size_t>(n_prom));
    for (int32_t k = 0; k < n_prom; ++k) {
      p_slots.push_back(hot_host[static_cast<size_t>(k)].slot);
      p_lps.push_back(hot_host[static_cast<size_t>(k)].lp);
      p_negs.push_back(hot_host[static_cast<size_t>(k)].neg_hp);
    }
    std::vector<int32_t> gpu_phys;
    auto st = prefix_cache.begin_promote_host_pages_async(p_negs, gpu_phys);
    if (st.is_ok()) {
      pending_promote_.active = true;
      pending_promote_.slots = std::move(p_slots);
      pending_promote_.lps = std::move(p_lps);
      pending_promote_.neg_host_pages = std::move(p_negs);
      pending_promote_.gpu_phys = std::move(gpu_phys);
    }
    return Status::ok();
  }

  // Case 2: GPU pool is full at/below `low_wm` -> swap cold private middle GPU
  // pages out on `d2h_stream` iff strictly colder than the hottest Host UVA
  // pages (`victim.score * 4 + 8 < host.score` hysteresis prevents thrashing).
  if (!eng_cfg_.enable_active_uva_offload)
    return Status::ok();

  const int32_t total_gpu_pg = std::max(1, mem_plan_.gpu_total_kv_pages);
  std::vector<int32_t> phys_refs(static_cast<size_t>(total_gpu_pg), 0);
  for (const auto &cand : slots_) {
    for (int32_t phys : cand.page_table) {
      if (phys >= 0 && phys < total_gpu_pg) {
        phys_refs[static_cast<size_t>(phys)] += 1;
      }
    }
  }

  const int32_t per_slot_budget =
      mem_plan_.gpu_total_kv_pages / std::max(1, eng_cfg_.max_batch_slots);
  const int32_t eff_sink =
      std::max(0, std::min(eng_cfg_.sink_gpu_kv_pages, per_slot_budget / 8));
  const int32_t default_hot =
      std::max(4, std::min(eng_cfg_.hot_gpu_kv_window_pages,
                           std::max(4, per_slot_budget / 2)));

  struct ColdGpuCand {
    int32_t slot;
    int32_t lp;
    int32_t phys;
    uint32_t score;
  };
  std::vector<ColdGpuCand> cold_gpu;
  for (size_t s = 0; s < slots_.size(); ++s) {
    const auto &cand = slots_[s];
    if (cand.page_table.empty())
      continue;
    int32_t sealed_end = cand.main_kv_len / kKvPageSize;
    if (has_builtin_mtp_) {
      sealed_end = std::min(sealed_end,
                            std::max(0, (cand.mtp_kv_len / kKvPageSize) - 1));
    }
    sealed_end =
        std::min(sealed_end, static_cast<int32_t>(cand.page_table.size()));
    const int32_t evict_end = std::max(eff_sink, sealed_end - default_hot);
    for (int32_t lp = eff_sink; lp < evict_end; ++lp) {
      const int32_t phys = cand.page_table[static_cast<size_t>(lp)];
      if (phys >= 0 && phys < total_gpu_pg &&
          phys_refs[static_cast<size_t>(phys)] == 1) {
        const uint32_t sc = (static_cast<size_t>(lp) < cand.page_hotness.size())
                                ? cand.page_hotness[static_cast<size_t>(lp)]
                                : 0u;
        cold_gpu.push_back(ColdGpuCand{static_cast<int32_t>(s), lp, phys, sc});
      }
    }
  }
  if (cold_gpu.empty())
    return Status::ok();

  std::sort(cold_gpu.begin(), cold_gpu.end(),
            [](const ColdGpuCand &a, const ColdGpuCand &b) {
              if (a.score != b.score)
                return a.score < b.score;
              return a.lp < b.lp;
            });

  const int32_t max_pairs = std::min<int32_t>(
      max_batch,
      static_cast<int32_t>(std::min(cold_gpu.size(), hot_host.size())));
  int32_t n_swap = 0;
  while (n_swap < max_pairs &&
         cold_gpu[static_cast<size_t>(n_swap)].score * 4u + 8u <
             hot_host[static_cast<size_t>(n_swap)].score) {
    ++n_swap;
  }
  if (n_swap < 4)
    return Status::ok();

  std::vector<int32_t> v_slots, v_lps, v_phys;
  v_slots.reserve(static_cast<size_t>(n_swap));
  v_lps.reserve(static_cast<size_t>(n_swap));
  v_phys.reserve(static_cast<size_t>(n_swap));
  for (int32_t k = 0; k < n_swap; ++k) {
    v_slots.push_back(cold_gpu[static_cast<size_t>(k)].slot);
    v_lps.push_back(cold_gpu[static_cast<size_t>(k)].lp);
    v_phys.push_back(cold_gpu[static_cast<size_t>(k)].phys);
  }

  std::vector<cudaStream_t> rank_streams;
  rank_streams.reserve(ranks.size());
  for (const auto &rt : ranks) {
    rank_streams.push_back(rt->stream.get());
  }
  std::vector<int32_t> neg_host;
  uint64_t ep = 0;
  auto st = prefix_cache.begin_offload_active_pages_async(v_phys, rank_streams,
                                                          neg_host, ep);
  if (st.is_ok()) {
    pending_offload_.active = true;
    pending_offload_.epoch = ep;
    pending_offload_.slots = std::move(v_slots);
    pending_offload_.lps = std::move(v_lps);
    pending_offload_.gpu_phys = std::move(v_phys);
    pending_offload_.neg_host_pages = std::move(neg_host);
  }
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::maybe_start_proactive_offload(
    int32_t prefer_slot_id) {
  if (pending_offload_.active || pending_promote_.active ||
      !eng_cfg_.enable_active_uva_offload ||
      prefix_cache.max_host_kv_pages() <= 0 ||
      eng_cfg_.offload_low_watermark_pages <= 0) {
    return Status::ok();
  }
  const int32_t low_wm =
      std::min(std::max(16, eng_cfg_.offload_low_watermark_pages),
               std::max(16, mem_plan_.gpu_total_kv_pages / 8));
  const int32_t avail_gpu = prefix_cache.available_gpu_pages();
  if (avail_gpu >= low_wm)
    return Status::ok();

  const int32_t per_slot_budget =
      mem_plan_.gpu_total_kv_pages / std::max(1, eng_cfg_.max_batch_slots);
  const int32_t eff_sink =
      std::max(0, std::min(eng_cfg_.sink_gpu_kv_pages, per_slot_budget / 8));
  const int32_t default_hot =
      std::max(4, std::min(eng_cfg_.hot_gpu_kv_window_pages,
                           std::max(4, per_slot_budget / 2)));
  const int32_t target_phys = std::clamp(low_wm - avail_gpu + 16, 16, 64);

  // Group all active `(slot, lp)` owners by physical GPU page so shared prefix
  // pages are evicted atomically across all sharing slots (actually freeing the
  // physical page with 1x D2H).
  const int32_t total_gpu_pg = std::max(1, mem_plan_.gpu_total_kv_pages);
  struct PhysGroup {
    int32_t phys = -1;
    uint32_t max_hot = 0;
    size_t min_order = SIZE_MAX;
    int32_t min_lp = INT_MAX;
    bool eligible = true;
    std::vector<std::pair<int32_t, int32_t>> owners;
  };
  std::vector<int32_t> phys_to_grp(static_cast<size_t>(total_gpu_pg), -1);
  std::vector<PhysGroup> groups;
  for (size_t idx = 0; idx < slots_.size(); ++idx) {
    const int32_t s = static_cast<int32_t>(
        (static_cast<size_t>(std::max(0, prefer_slot_id)) + idx) %
        slots_.size());
    const auto &cand = slots_[static_cast<size_t>(s)];
    if (cand.page_table.empty())
      continue;
    int32_t sealed_end = cand.main_kv_len / kKvPageSize;
    if (has_builtin_mtp_) {
      sealed_end = std::min(sealed_end,
                            std::max(0, (cand.mtp_kv_len / kKvPageSize) - 1));
    }
    sealed_end =
        std::min(sealed_end, static_cast<int32_t>(cand.page_table.size()));
    const int32_t evict_end = std::max(eff_sink, sealed_end - default_hot);
    for (int32_t lp = 0; lp < static_cast<int32_t>(cand.page_table.size());
         ++lp) {
      const int32_t phys = cand.page_table[static_cast<size_t>(lp)];
      if (phys < 0 || phys >= total_gpu_pg)
        continue;
      int32_t &gi = phys_to_grp[static_cast<size_t>(phys)];
      if (gi < 0) {
        gi = static_cast<int32_t>(groups.size());
        PhysGroup pg;
        pg.phys = phys;
        groups.push_back(std::move(pg));
      }
      auto &g = groups[static_cast<size_t>(gi)];
      g.owners.emplace_back(s, lp);
      if (lp < eff_sink || lp >= evict_end) {
        g.eligible = false;
      } else {
        const uint32_t hot =
            (static_cast<size_t>(lp) < cand.page_hotness.size())
                ? cand.page_hotness[static_cast<size_t>(lp)]
                : 0u;
        g.max_hot = std::max(g.max_hot, hot);
        g.min_order = std::min(g.min_order, idx);
        g.min_lp = std::min(g.min_lp, lp);
      }
    }
  }

  std::vector<size_t> elig;
  elig.reserve(groups.size());
  for (size_t gi = 0; gi < groups.size(); ++gi) {
    if (groups[gi].eligible && !groups[gi].owners.empty())
      elig.push_back(gi);
  }
  if (elig.empty())
    return Status::ok();

  std::sort(elig.begin(), elig.end(), [&](size_t ia, size_t ib) {
    const auto &a = groups[ia];
    const auto &b = groups[ib];
    if (a.max_hot != b.max_hot)
      return a.max_hot < b.max_hot;
    if (a.min_order != b.min_order)
      return a.min_order < b.min_order;
    return a.min_lp < b.min_lp;
  });

  const size_t take =
      std::min<size_t>(elig.size(), static_cast<size_t>(target_phys));
  std::vector<int32_t> v_slots, v_lps, v_phys;
  v_slots.reserve(take);
  v_lps.reserve(take);
  v_phys.reserve(take);
  for (size_t k = 0; k < take; ++k) {
    const auto &g = groups[elig[k]];
    for (const auto &ow : g.owners) {
      v_slots.push_back(ow.first);
      v_lps.push_back(ow.second);
      v_phys.push_back(g.phys);
    }
  }

  std::vector<cudaStream_t> rank_streams;
  rank_streams.reserve(ranks.size());
  for (const auto &rt : ranks) {
    rank_streams.push_back(rt->stream.get());
  }

  std::vector<int32_t> neg_host;
  uint64_t ep = 0;
  auto st = prefix_cache.begin_offload_active_pages_async(v_phys, rank_streams,
                                                          neg_host, ep);
  if (!st.is_ok()) {
    return Status::ok();
  }
  pending_offload_.active = true;
  pending_offload_.epoch = ep;
  pending_offload_.slots = std::move(v_slots);
  pending_offload_.lps = std::move(v_lps);
  pending_offload_.gpu_phys = std::move(v_phys);
  pending_offload_.neg_host_pages = std::move(neg_host);
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
Status
Qwen4EngineImpl<KernelsT, Qwen4T>::ensure_slot_pages(int32_t slot_id,
                                                     int32_t needed_pages) {
  // 1. Poll & commit any already-finished background offload / hot promotion
  //    with zero stream stall.
  EDGENG_TRY(poll_and_commit_pending_promote(/*force_wait=*/false));
  EDGENG_TRY(poll_and_commit_pending_offload(/*force_wait=*/false));

  auto &sl = slots_[static_cast<size_t>(slot_id)];
  const int32_t cur = static_cast<int32_t>(sl.page_table.size());
  if (needed_pages <= cur) {
    return maybe_start_proactive_offload(slot_id);
  }
  const int32_t add = needed_pages - cur;

  // 2. If GPU pool cannot satisfy `add` yet, harvest in-flight proactive
  //    offload or release speculative promotion GPU pages first.
  int32_t avail_gpu = prefix_cache.available_gpu_pages();
  if (avail_gpu < add && pending_offload_.active) {
    EDGENG_TRY(poll_and_commit_pending_offload(/*force_wait=*/true));
    avail_gpu = prefix_cache.available_gpu_pages();
  }
  if (avail_gpu < add && pending_promote_.active) {
    cancel_pending_promote_for_slot(-1);
    avail_gpu = prefix_cache.available_gpu_pages();
  }

  // 3. Reactive fallback when immediate deficit remains: group all active
  //    `(slot, lp)` owners by unique physical GPU page so shared prefix pages
  //    evict atomically across all sharing slots (freeing 1 GPU page with 1x
  //    D2H), sorted by `(hotness ASC, order ASC, lp ASC)` while preserving
  //    leading Sink pages and trailing Local Window first.
  if (avail_gpu < add && eng_cfg_.enable_active_uva_offload &&
      prefix_cache.max_host_kv_pages() > 0) {
    const int32_t deficit = add - avail_gpu;
    const int32_t target_phys = std::max(deficit, std::min(128, deficit + 64));
    const int32_t total_gpu_pg = std::max(1, mem_plan_.gpu_total_kv_pages);

    struct PhysGroup {
      int32_t phys = -1;
      uint32_t max_hot = 0;
      size_t min_order = SIZE_MAX;
      int32_t min_lp = INT_MAX;
      bool picked = false;
      std::vector<std::pair<int32_t, int32_t>> owners;
    };
    std::vector<int32_t> sealed_ends(slots_.size(), 0);
    std::vector<int32_t> phys_to_grp(static_cast<size_t>(total_gpu_pg), -1);
    std::vector<PhysGroup> groups;

    for (size_t idx = 0; idx < slots_.size(); ++idx) {
      const int32_t s = static_cast<int32_t>(
          (static_cast<size_t>(slot_id) + idx) % slots_.size());
      const auto &cand = slots_[static_cast<size_t>(s)];
      if (cand.page_table.empty())
        continue;
      int32_t se = cand.main_kv_len / kKvPageSize;
      if (has_builtin_mtp_) {
        se = std::min(se, std::max(0, (cand.mtp_kv_len / kKvPageSize) - 1));
      }
      se = std::min(se, static_cast<int32_t>(cand.page_table.size()));
      sealed_ends[static_cast<size_t>(s)] = se;

      for (int32_t lp = 0; lp < static_cast<int32_t>(cand.page_table.size());
           ++lp) {
        const int32_t phys = cand.page_table[static_cast<size_t>(lp)];
        if (phys < 0 || phys >= total_gpu_pg)
          continue;
        int32_t &gi = phys_to_grp[static_cast<size_t>(phys)];
        if (gi < 0) {
          gi = static_cast<int32_t>(groups.size());
          PhysGroup pg;
          pg.phys = phys;
          groups.push_back(std::move(pg));
        }
        auto &g = groups[static_cast<size_t>(gi)];
        g.owners.emplace_back(s, lp);
        const uint32_t hot =
            (static_cast<size_t>(lp) < cand.page_hotness.size())
                ? cand.page_hotness[static_cast<size_t>(lp)]
                : 0u;
        g.max_hot = std::max(g.max_hot, hot);
        g.min_order = std::min(g.min_order, idx);
        g.min_lp = std::min(g.min_lp, lp);
      }
    }

    std::vector<size_t> picked_groups;
    picked_groups.reserve(static_cast<size_t>(target_phys));

    auto collect_unique_phys = [&](int32_t sink_pages, int32_t hot_win_pages,
                                   int32_t cap) {
      if (static_cast<int32_t>(picked_groups.size()) >= cap)
        return;
      std::vector<size_t> tier_cands;
      for (size_t gi = 0; gi < groups.size(); ++gi) {
        const auto &g = groups[gi];
        if (g.picked || g.owners.empty())
          continue;
        bool all_elig = true;
        for (const auto &ow : g.owners) {
          const int32_t se = sealed_ends[static_cast<size_t>(ow.first)];
          const int32_t evict_begin = std::max(0, sink_pages);
          const int32_t evict_end = std::max(evict_begin, se - hot_win_pages);
          if (ow.second < evict_begin || ow.second >= evict_end) {
            all_elig = false;
            break;
          }
        }
        if (all_elig)
          tier_cands.push_back(gi);
      }
      std::sort(tier_cands.begin(), tier_cands.end(),
                [&](size_t ia, size_t ib) {
                  const auto &a = groups[ia];
                  const auto &b = groups[ib];
                  if (a.max_hot != b.max_hot)
                    return a.max_hot < b.max_hot;
                  if (a.min_order != b.min_order)
                    return a.min_order < b.min_order;
                  return a.min_lp < b.min_lp;
                });
      const size_t need = static_cast<size_t>(cap) - picked_groups.size();
      const size_t take = std::min(need, tier_cands.size());
      for (size_t k = 0; k < take; ++k) {
        groups[tier_cands[k]].picked = true;
        picked_groups.push_back(tier_cands[k]);
      }
    };

    const int32_t per_slot_budget =
        mem_plan_.gpu_total_kv_pages / std::max(1, eng_cfg_.max_batch_slots);
    const int32_t eff_sink =
        std::max(0, std::min(eng_cfg_.sink_gpu_kv_pages, per_slot_budget / 8));
    const int32_t default_hot =
        std::max(4, std::min(eng_cfg_.hot_gpu_kv_window_pages,
                             std::max(4, per_slot_budget / 2)));
    // Tier 1: middle cold band [eff_sink .. sealed_end - default_hot).
    collect_unique_phys(eff_sink, default_hot, target_phys);
    // Tier 2: relax local hot window to 4 while keeping attention sinks.
    if (static_cast<int32_t>(picked_groups.size()) < deficit &&
        default_hot > 4) {
      collect_unique_phys(eff_sink, 4, deficit);
    }
    // Tier 3: relax sink pages if hard deficit remains.
    if (static_cast<int32_t>(picked_groups.size()) < deficit && eff_sink > 0) {
      collect_unique_phys(0, 4, deficit);
    }
    // Tier 4 (last resort): any sealed page across slots.
    if (static_cast<int32_t>(picked_groups.size()) < deficit) {
      collect_unique_phys(0, 0, deficit);
    }

    if (!picked_groups.empty()) {
      struct OwnerVictim {
        int32_t slot;
        int32_t lp;
        int32_t phys;
      };
      std::vector<OwnerVictim> victims;
      std::vector<int32_t> gpu_phys;
      for (size_t gi : picked_groups) {
        const auto &g = groups[gi];
        for (const auto &ow : g.owners) {
          victims.push_back(OwnerVictim{ow.first, ow.second, g.phys});
          gpu_phys.push_back(g.phys);
        }
      }

      std::vector<cudaStream_t> rank_streams;
      rank_streams.reserve(ranks.size());
      for (const auto &rt : ranks) {
        rank_streams.push_back(rt->stream.get());
      }

      std::vector<int32_t> neg_host_pages;
      EDGENG_TRY(prefix_cache.offload_active_pages(gpu_phys, rank_streams,
                                                   neg_host_pages));

      std::vector<int32_t> min_lp(slots_.size(), INT_MAX);
      std::vector<int32_t> max_lp(slots_.size(), -1);
      for (size_t k = 0; k < victims.size(); ++k) {
        const auto &v = victims[k];
        auto &tsl = slots_[static_cast<size_t>(v.slot)];
        tsl.page_table[static_cast<size_t>(v.lp)] = neg_host_pages[k];
        tsl.has_host_pages = true;
        tsl.num_host_pages += 1;
        min_lp[static_cast<size_t>(v.slot)] =
            std::min(min_lp[static_cast<size_t>(v.slot)], v.lp);
        max_lp[static_cast<size_t>(v.slot)] =
            std::max(max_lp[static_cast<size_t>(v.slot)], v.lp);
      }
      for (size_t s = 0; s < slots_.size(); ++s) {
        if (max_lp[s] >= min_lp[s]) {
          EDGENG_TRY(upload_slot_page_table_range(
              static_cast<int32_t>(s), min_lp[s], max_lp[s] - min_lp[s] + 1));
        }
      }
    }
  }

  std::vector<int32_t> new_phys;
  auto st = prefix_cache.allocate_pages(add, new_phys);
  if (!st.is_ok())
    return st;
  sl.page_table.insert(sl.page_table.end(), new_phys.begin(), new_phys.end());
  sl.page_hotness.resize(sl.page_table.size(), 0);
  EDGENG_TRY(upload_slot_page_table_range(slot_id, cur, add));

  // 4. Kick off next background D2H proactively when free GPU pool drops below
  //    low watermark so D2H overlaps with upcoming GPU forward passes.
  return maybe_start_proactive_offload(slot_id);
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::acquire_slot(int32_t &slot_id_out) {
  for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
    if (!slots_[static_cast<size_t>(s)].in_use) {
      slots_[static_cast<size_t>(s)].in_use = true;
      slot_id_out = s;
      return reset_sequence(s);
    }
  }
  return Status::error(-1, "No free batch slot available");
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::release_slot(int32_t slot_id) {
  if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) {
    return Status::error(-1, "Invalid slot_id");
  }
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  if (has_prefix_cache_ && sl.main_kv_len >= 32 &&
      static_cast<int32_t>(sl.active_tokens.size()) == sl.main_kv_len) {
    (void)save_prefix_checkpoint(slot_id);
  }
  // Ensure any in-flight async host-prefix restore is synchronized before
  // releasing the slot's physical KV pages or recurrent buffers.
  if (sl.pending_prefill.active && sl.pending_prefill.cursor == 0) {
    (void)prefix_cache.finalize_async_restore(-1);
    for (auto &rt : ranks) {
      rt->async_restore_evts = LayerRestoreEvents{};
    }
  }
  // Cancel any in-flight proactive offload or hot promotion referencing this
  // slot before releasing its physical KV pages.
  cancel_pending_promote_for_slot(slot_id);
  cancel_pending_offload_for_slot(slot_id);
  // Release physical KV pages immediately back to the unified pool (indexed
  // full pages remain hot in GPU VRAM as evictable prefix cache!).
  if (!sl.page_table.empty()) {
    prefix_cache.release_pages(sl.page_table);
    sl.page_table.clear();
  }
  sl.page_hotness.clear();
  sl.decode_steps_since_hot_sync = 0;
  sl.in_use = false;
  sl.lazy_reset_pending = false;
  sl.has_host_pages = false;
  sl.num_host_pages = 0;
  sl.main_kv_len = 0;
  sl.mtp_kv_len = 0;
  sl.pending_tok = -1;
  sl.active_tokens.clear();
  sl.active_img_sigs.clear();
  sl.pending_prefill.clear();
  for (auto &rt : ranks) {
    rt->slots[static_cast<size_t>(slot_id)].has_host_pages = false;
    if (rt->active_slot_id == slot_id)
      rt->active_has_host_pages = false;
  }
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
Status Qwen4EngineImpl<KernelsT, Qwen4T>::reset_sequence(int32_t slot_id) {
  if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots_.size())) {
    return Status::error(-1, "Invalid slot_id in reset_sequence");
  }
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  cancel_pending_promote_for_slot(slot_id);
  cancel_pending_offload_for_slot(slot_id);
  if (!sl.page_table.empty()) {
    prefix_cache.release_pages(sl.page_table);
    sl.page_table.clear();
  }
  sl.page_hotness.clear();
  sl.decode_steps_since_hot_sync = 0;
  sl.has_host_pages = false;
  sl.num_host_pages = 0;
  sl.main_kv_len = 0;
  sl.mtp_kv_len = 0;
  sl.next_text_pos = 0;
  sl.mrope_pos_delta = 0;
  sl.pending_tok = -1;
  sl.lazy_reset_pending = false;
  sl.active_tokens.clear();
  sl.active_img_sigs.clear();
  sl.pending_prefill.clear();
  sl.ple_ctx = {model_cfg_.eos_token_id, model_cfg_.eos_token_id};

  return workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rt = *ranks[static_cast<size_t>(rank)];
    rt.slots[static_cast<size_t>(slot_id)].has_host_pages = false;
    rt.bind_slot(slot_id);
    const int32_t hv_l = rt.gdn_cfg.num_v_heads;
    const int32_t dqkv_l =
        (2 * rt.gdn_cfg.num_k_heads + hv_l) * rt.gdn_cfg.head_dim;

    for (size_t i = 0; i < rt.gdn_states.size(); ++i) {
      EDGENG_CUDA_CHECK(
          cudaMemsetAsync(rt.gdn_states[i], 0,
                          static_cast<size_t>(hv_l) * 128 * 128 * sizeof(float),
                          rt.stream.get()));
      EDGENG_CUDA_CHECK(cudaMemsetAsync(rt.gdn_convs[i], 0,
                                        static_cast<size_t>(dqkv_l) * 3 *
                                            sizeof(__nv_bfloat16),
                                        rt.stream.get()));
    }
    EDGENG_CUDA_CHECK(cudaMemsetAsync(
        rt.ple_conv_state, 0,
        static_cast<size_t>(model_cfg_.hc_hidden_size()) *
            model_cfg_.ple_conv_state_len() * sizeof(__nv_bfloat16),
        rt.stream.get()));
    if (rank == 0 && rt.page_hit_counts != nullptr &&
        rt.max_logical_pages > 0) {
      EDGENG_CUDA_CHECK(cudaMemsetAsync(
          rt.page_hit_counts, 0,
          static_cast<size_t>(rt.max_logical_pages) * sizeof(uint32_t),
          rt.stream.get()));
    }
    if (rt.dflash2.active) {
      auto dst = rt.dflash2.clear_slot(slot_id, rt.stream.get());
      if (!dst.is_ok())
        return dst;
    }
    EDGENG_CUDA_CHECK(cudaStreamSynchronize(rt.stream.get()));
    return Status::ok();
  });
}

template <typename KernelsT, typename Qwen4T>
Status
Qwen4EngineImpl<KernelsT, Qwen4T>::prepare_next_request_lazy(int32_t slot_id) {
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  if (has_prefix_cache_ && sl.main_kv_len >= 32 &&
      static_cast<int32_t>(sl.active_tokens.size()) == sl.main_kv_len) {
    auto st = save_prefix_checkpoint(slot_id);
    if (!st.is_ok())
      return st;
  }
  return reset_sequence(slot_id);
}

template <typename KernelsT, typename Qwen4T>
Status
Qwen4EngineImpl<KernelsT, Qwen4T>::save_prefix_checkpoint(int32_t slot_id) {
  auto &sl = slots_[static_cast<size_t>(slot_id)];
  if (!has_prefix_cache_ || sl.main_kv_len < 32 ||
      static_cast<int32_t>(sl.active_tokens.size()) != sl.main_kv_len) {
    return Status::ok();
  }
  if (has_builtin_mtp_ && sl.mtp_kv_len != sl.main_kv_len - 1) {
    return Status::ok();
  }
  // Commit any in-flight proactive offload or hot promotion touching this slot
  // first so prefix checkpoints capture the final page locations cleanly.
  if (pending_promote_.active) {
    bool touches = false;
    for (int32_t s : pending_promote_.slots) {
      if (s == slot_id) {
        touches = true;
        break;
      }
    }
    if (touches) {
      EDGENG_TRY(poll_and_commit_pending_promote(/*force_wait=*/true));
    }
  }
  if (pending_offload_.active) {
    bool touches = false;
    for (int32_t s : pending_offload_.slots) {
      if (s == slot_id) {
        touches = true;
        break;
      }
    }
    if (touches) {
      EDGENG_TRY(poll_and_commit_pending_offload(/*force_wait=*/true));
    }
  }
  const int32_t eid = prefix_cache.begin_save_paged(
      sl.active_tokens.data(), sl.main_kv_len, sl.active_img_sigs,
      sl.page_table, sl.next_text_pos, sl.mrope_pos_delta, sl.ple_ctx);
  if (eid < 0)
    return Status::ok();

  auto st = workers.run_all([&](int rank, int dev_id) -> Status {
    CudaDeviceGuard guard(dev_id);
    auto &rt = *ranks[static_cast<size_t>(rank)];
    return prefix_cache.save_rank(rank, eid, rt.stream.get(), slot_id);
  });
  if (!st.is_ok())
    return st;
  // Non-blocking commit: kicks off proactive background D2H on all ranks'
  // `d2h_stream` (ordered in hardware behind `save_rank` via event)!
  prefix_cache.commit_save(eid);
  return Status::ok();
}

template <typename KernelsT, typename Qwen4T>
void Qwen4EngineImpl<KernelsT, Qwen4T>::clear_prefix_cache() {
  cancel_pending_promote_for_slot(-1);
  cancel_pending_offload_for_slot(-1);
  prefix_cache.clear();
}

template <typename KernelsT, typename Qwen4T>
size_t Qwen4EngineImpl<KernelsT, Qwen4T>::weight_bytes_used(int rank) const {
  if (rank < 0 || rank >= static_cast<int>(ranks.size()))
    return 0;
  return ranks[static_cast<size_t>(rank)]->weight_arena.used_bytes();
}

template <typename KernelsT, typename Qwen4T>
size_t Qwen4EngineImpl<KernelsT, Qwen4T>::scratch_bytes_used(int rank) const {
  if (rank < 0 || rank >= static_cast<int>(ranks.size()))
    return 0;
  const auto &rt = *ranks[static_cast<size_t>(rank)];
  return rt.scratch_arena.used_bytes() + rt.kv_arena.used_bytes();
}

#define EDGENG_INST_QWEN4_RUNTIME(KernelsT, Qwen4T)                            \
  template Qwen4EngineImpl<KernelsT, Qwen4T>::~Qwen4EngineImpl();              \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::init_engine(              \
      const Qwen4EngineConfig &);                                              \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::warmup(int32_t);          \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::reset_sequence(int32_t);  \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::acquire_slot(int32_t &);  \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::release_slot(int32_t);    \
  template Status                                                              \
  Qwen4EngineImpl<KernelsT, Qwen4T>::prepare_next_request_lazy(int32_t);       \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::save_prefix_checkpoint(   \
      int32_t);                                                                \
  template void Qwen4EngineImpl<KernelsT, Qwen4T>::clear_prefix_cache();       \
  template size_t Qwen4EngineImpl<KernelsT, Qwen4T>::weight_bytes_used(int)    \
      const;                                                                   \
  template size_t Qwen4EngineImpl<KernelsT, Qwen4T>::scratch_bytes_used(int)   \
      const;                                                                   \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::init_rank_fixed_scratch(  \
      RankRuntime<KernelsT, Qwen4T> &, const Qwen4Config &,                    \
      const Qwen4EngineConfig &);                                              \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::init_rank_kv_pool(        \
      RankRuntime<KernelsT, Qwen4T> &, const Qwen4Config &,                    \
      const Qwen4EngineConfig &, int32_t, int32_t, int32_t, bool);             \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::exchange_topk_packets(    \
      const RankRuntime<KernelsT, Qwen4T> &, int32_t, cudaStream_t) const;     \
  template Status                                                              \
  Qwen4EngineImpl<KernelsT, Qwen4T>::poll_and_commit_pending_offload(bool);    \
  template void                                                                \
  Qwen4EngineImpl<KernelsT, Qwen4T>::cancel_pending_offload_for_slot(int32_t); \
  template Status                                                              \
  Qwen4EngineImpl<KernelsT, Qwen4T>::poll_and_commit_pending_promote(bool);    \
  template void                                                                \
  Qwen4EngineImpl<KernelsT, Qwen4T>::cancel_pending_promote_for_slot(int32_t); \
  template Status                                                              \
  Qwen4EngineImpl<KernelsT, Qwen4T>::sync_sparse_hotness_and_maybe_promote(    \
      const int32_t *, int32_t);                                               \
  template Status                                                              \
  Qwen4EngineImpl<KernelsT, Qwen4T>::maybe_start_proactive_offload(int32_t);   \
  template Status Qwen4EngineImpl<KernelsT, Qwen4T>::ensure_slot_pages(        \
      int32_t, int32_t);                                                       \
  template Status                                                              \
  Qwen4EngineImpl<KernelsT, Qwen4T>::upload_slot_page_table_range(             \
      int32_t, int32_t, int32_t);

EDGENG_FOR_EACH_QWEN4_ARCH(EDGENG_INST_QWEN4_RUNTIME)
#undef EDGENG_INST_QWEN4_RUNTIME

// ============================================================================
// Public Qwen4DualGpuEngine Handle (Thin pImpl Forwarders)
// ============================================================================
Qwen4DualGpuEngine::Qwen4DualGpuEngine() = default;
Qwen4DualGpuEngine::~Qwen4DualGpuEngine() = default;

Status Qwen4DualGpuEngine::init(const Qwen4EngineConfig &cfg) {
  impl_.reset();
  if (cfg.device_ids.empty() || cfg.device_ids.size() > 2) {
    return Status::error(-1, "Qwen4DualGpuEngine supports 1 or 2 GPUs");
  }
  return dispatch_device_qwen4_arch(
      cfg.device_ids[0], [&](auto kops, auto qops) -> Status {
        using KernelsT = std::decay_t<decltype(kops)>;
        using Qwen4T = std::decay_t<decltype(qops)>;
        auto engine = std::make_unique<Qwen4EngineImpl<KernelsT, Qwen4T>>();
        auto st = engine->init_engine(cfg);
        if (!st.is_ok()) {
          return st;
        }
        impl_ = std::move(engine);
        return Status::ok();
      });
}

Status Qwen4DualGpuEngine::warmup(int32_t default_mtp_k) {
  return impl_ ? impl_->warmup(default_mtp_k)
               : Status::error(-1, "Engine not initialized");
}

Status Qwen4DualGpuEngine::reset_sequence(int32_t slot_id) {
  return impl_ ? impl_->reset_sequence(slot_id)
               : Status::error(-1, "Engine not initialized");
}

int32_t Qwen4DualGpuEngine::max_batch_slots() const {
  return impl_ ? static_cast<int32_t>(impl_->slots_.size()) : 0;
}

Status Qwen4DualGpuEngine::acquire_slot(int32_t &slot_id_out) {
  return impl_ ? impl_->acquire_slot(slot_id_out)
               : Status::error(-1, "Engine not initialized");
}

Status Qwen4DualGpuEngine::release_slot(int32_t slot_id) {
  return impl_ ? impl_->release_slot(slot_id)
               : Status::error(-1, "Engine not initialized");
}

Status Qwen4DualGpuEngine::prepare_next_request_lazy(int32_t slot_id) {
  return impl_ ? impl_->prepare_next_request_lazy(slot_id)
               : Status::error(-1, "Engine not initialized");
}

Status Qwen4DualGpuEngine::save_prefix_checkpoint(int32_t slot_id) {
  return impl_ ? impl_->save_prefix_checkpoint(slot_id)
               : Status::error(-1, "Engine not initialized");
}

void Qwen4DualGpuEngine::clear_prefix_cache() {
  if (impl_)
    impl_->clear_prefix_cache();
}

Status Qwen4DualGpuEngine::prefill(const int32_t *token_ids, int32_t num_tokens,
                                   float temperature, int32_t &first_token_out,
                                   Qwen4StepStats *stats_out, float top_p,
                                   int32_t top_k) {
  return impl_ ? impl_->prefill(token_ids, num_tokens, temperature,
                                first_token_out, stats_out, top_p, top_k)
               : Status::error(-1, "Engine not initialized");
}

Status Qwen4DualGpuEngine::prefill_multimodal(
    const int32_t *token_ids, int32_t num_tokens,
    const std::vector<OwnedImageInput> &images, float temperature,
    int32_t &first_token_out, Qwen4StepStats *stats_out, int32_t slot_id,
    float top_p, int32_t top_k) {
  return impl_ ? impl_->prefill_multimodal(token_ids, num_tokens, images,
                                           temperature, first_token_out,
                                           stats_out, slot_id, top_p, top_k)
               : Status::error(-1, "Engine not initialized");
}

Status Qwen4DualGpuEngine::begin_prefill_multimodal(
    const int32_t *token_ids, int32_t num_tokens,
    const std::vector<OwnedImageInput> &images, float temperature,
    int32_t slot_id, float top_p, int32_t top_k) {
  return impl_ ? impl_->begin_prefill_multimodal(token_ids, num_tokens, images,
                                                 temperature, slot_id, top_p,
                                                 top_k)
               : Status::error(-1, "Engine not initialized");
}

Status Qwen4DualGpuEngine::step_prefill_chunk(int32_t slot_id,
                                              int32_t max_chunks,
                                              bool &done_out,
                                              int32_t &first_token_out,
                                              Qwen4StepStats *stats_out) {
  return impl_ ? impl_->step_prefill_chunk(slot_id, max_chunks, done_out,
                                           first_token_out, stats_out)
               : Status::error(-1, "Engine not initialized");
}

Status Qwen4DualGpuEngine::prefill_with_embeds(
    const int32_t *token_ids, const uint16_t *override_embeds_bf16,
    const int32_t *pos_ids_3xT, int32_t num_tokens, float temperature,
    int32_t &first_token_out, Qwen4StepStats *stats_out,
    const std::vector<int32_t> *checkpoint_ends, int32_t slot_id, float top_p,
    int32_t top_k) {
  return impl_ ? impl_->prefill_with_embeds(
                     token_ids, override_embeds_bf16, pos_ids_3xT, num_tokens,
                     temperature, first_token_out, stats_out, checkpoint_ends,
                     slot_id, top_p, top_k)
               : Status::error(-1, "Engine not initialized");
}

Status Qwen4DualGpuEngine::force_tokens(std::span<const int32_t> tokens,
                                        float temperature,
                                        int32_t &next_token_out,
                                        int32_t slot_id, float top_p,
                                        int32_t top_k) {
  return impl_ ? impl_->force_tokens(tokens, temperature, next_token_out,
                                     slot_id, top_p, top_k)
               : Status::error(-1, "Engine not initialized");
}

Status Qwen4DualGpuEngine::decode_step(float temperature,
                                       int32_t &next_token_out,
                                       Qwen4StepStats *stats_out,
                                       int32_t slot_id, float top_p,
                                       int32_t top_k) {
  return impl_ ? impl_->decode_step(temperature, next_token_out, stats_out,
                                    slot_id, top_p, top_k)
               : Status::error(-1, "Engine not initialized");
}

Status Qwen4DualGpuEngine::mtp_step(int32_t num_draft_k, float temperature,
                                    std::vector<int32_t> &accepted_out,
                                    Qwen4StepStats *stats_out, int32_t slot_id,
                                    float top_p, int32_t top_k) {
  return impl_ ? impl_->mtp_step(num_draft_k, temperature, accepted_out,
                                 stats_out, slot_id, top_p, top_k)
               : Status::error(-1, "Engine not initialized");
}

Status Qwen4DualGpuEngine::step_batch(const std::vector<BatchedStepItem> &items,
                                      std::vector<BackendStepOutput> &outs) {
  return impl_ ? impl_->step_batch(items, outs)
               : Status::error(-1, "Engine not initialized");
}

void Qwen4DualGpuEngine::set_force_fp32_gdn_verify(bool enable) {
  if (impl_)
    impl_->eng_cfg_.force_fp32_gdn_verify = enable;
}

void Qwen4DualGpuEngine::set_use_cuda_graph(bool enable) {
  if (impl_)
    impl_->eng_cfg_.use_cuda_graph = enable;
}

void Qwen4DualGpuEngine::set_mtp_pos_offset(int32_t offset) {
  if (impl_)
    impl_->eng_cfg_.mtp_pos_offset = offset;
}

void Qwen4DualGpuEngine::set_rng_seed(uint64_t seed) {
  if (impl_)
    impl_->rng_state_ = seed ? seed : 0x9E3779B97F4A7C15ULL;
}

const Qwen4Config &Qwen4DualGpuEngine::model_config() const {
  static const Qwen4Config kEmpty{};
  return impl_ ? impl_->model_cfg_ : kEmpty;
}

const Qwen4VisionConfig &Qwen4DualGpuEngine::vision_config() const {
  static const Qwen4VisionConfig kEmpty{};
  return impl_ ? impl_->vision_cfg_ : kEmpty;
}

const Qwen4EngineConfig &Qwen4DualGpuEngine::engine_config() const {
  static const Qwen4EngineConfig kEmpty{};
  return impl_ ? impl_->eng_cfg_ : kEmpty;
}

int32_t Qwen4DualGpuEngine::seq_len(int32_t slot_id) const {
  if (!impl_ || slot_id < 0 ||
      slot_id >= static_cast<int32_t>(impl_->slots_.size()))
    return 0;
  return impl_->slots_[static_cast<size_t>(slot_id)].main_kv_len;
}

int32_t Qwen4DualGpuEngine::next_text_pos(int32_t slot_id) const {
  if (!impl_ || slot_id < 0 ||
      slot_id >= static_cast<int32_t>(impl_->slots_.size()))
    return 0;
  return impl_->slots_[static_cast<size_t>(slot_id)].next_text_pos;
}

int32_t Qwen4DualGpuEngine::pending_token(int32_t slot_id) const {
  if (!impl_ || slot_id < 0 ||
      slot_id >= static_cast<int32_t>(impl_->slots_.size()))
    return -1;
  return impl_->slots_[static_cast<size_t>(slot_id)].pending_tok;
}

bool Qwen4DualGpuEngine::has_mtp() const { return impl_ && impl_->has_mtp_; }

bool Qwen4DualGpuEngine::has_builtin_mtp() const {
  return impl_ && impl_->has_builtin_mtp_;
}

bool Qwen4DualGpuEngine::has_dflash2() const {
  return impl_ && impl_->use_dflash2_;
}

int32_t Qwen4DualGpuEngine::dflash2_block_size() const {
  return impl_ ? impl_->dflash_cfg_.block_size : 0;
}

bool Qwen4DualGpuEngine::has_vision() const {
  return impl_ && impl_->has_vision_;
}

bool Qwen4DualGpuEngine::has_prefix_cache() const {
  return impl_ && impl_->has_prefix_cache_;
}

const Qwen4MemoryPlan &Qwen4DualGpuEngine::memory_plan() const {
  static const Qwen4MemoryPlan kEmpty{};
  return impl_ ? impl_->mem_plan_ : kEmpty;
}

const Qwen4ResolvedParallelPlan &Qwen4DualGpuEngine::parallel_plan() const {
  static const Qwen4ResolvedParallelPlan kEmpty{};
  return impl_ ? impl_->parallel_plan_ : kEmpty;
}

const std::string &Qwen4DualGpuEngine::parallel_plan_summary() const {
  static const std::string kEmpty{};
  return impl_ ? impl_->parallel_plan_.summary : kEmpty;
}

int32_t Qwen4DualGpuEngine::effective_max_seq_len() const {
  return impl_ ? impl_->mem_plan_.effective_max_seq_len : 0;
}

int32_t Qwen4DualGpuEngine::available_kv_pages() const {
  return impl_ ? impl_->prefix_cache.available_gpu_pages() : 0;
}

int32_t Qwen4DualGpuEngine::slot_host_kv_pages(int32_t slot_id) const {
  if (!impl_ || slot_id < 0 ||
      slot_id >= static_cast<int32_t>(impl_->slots_.size()))
    return 0;
  return impl_->slots_[static_cast<size_t>(slot_id)].num_host_pages;
}

int32_t Qwen4DualGpuEngine::slot_gpu_kv_pages(int32_t slot_id) const {
  if (!impl_ || slot_id < 0 ||
      slot_id >= static_cast<int32_t>(impl_->slots_.size()))
    return 0;
  const auto &sl = impl_->slots_[static_cast<size_t>(slot_id)];
  return static_cast<int32_t>(sl.page_table.size()) - sl.num_host_pages;
}

Qwen4PrefixCacheStats Qwen4DualGpuEngine::prefix_cache_stats() const {
  return impl_ ? impl_->prefix_cache.stats() : Qwen4PrefixCacheStats{};
}

size_t Qwen4DualGpuEngine::weight_bytes_used(int rank) const {
  return impl_ ? impl_->weight_bytes_used(rank) : 0;
}

size_t Qwen4DualGpuEngine::scratch_bytes_used(int rank) const {
  return impl_ ? impl_->scratch_bytes_used(rank) : 0;
}

CommBackendKind Qwen4DualGpuEngine::comm_backend() const {
  if (!impl_)
    return CommBackendKind::Unknown;
  for (size_t i = 0; i < impl_->comm_groups_.num_groups(); ++i) {
    const CommGroup *g =
        impl_->comm_groups_.group_by_id(static_cast<int32_t>(i));
    if (g != nullptr && g->comm != nullptr) {
      return g->comm->active_kind();
    }
  }
  return CommBackendKind::Unknown;
}

size_t Qwen4DualGpuEngine::vision_weight_bytes_used(int rank) const {
  if (!impl_)
    return 0;
  if (rank < 0)
    return impl_->vision_encoder.weight_bytes_used(-1);
  if (rank >= static_cast<int>(impl_->eng_cfg_.device_ids.size()))
    return 0;
  return impl_->vision_encoder.weight_bytes_for_device(
      impl_->eng_cfg_.device_ids[static_cast<size_t>(rank)]);
}

} // namespace edgeng::models::qwen4_moe
