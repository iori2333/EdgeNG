#include <cuda_runtime.h>
#include <poll.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/common/host_utils.h"
#include "edgeng/io/safetensors.h"
#include "edgeng/memory/arena.h"
#include "edgeng/memory/state_pool.h"
#include "edgeng/runtime/async_serving_engine.h"
#include "edgeng/runtime/graph_pool.h"
#include "edgeng/runtime/scheduler.h"
#include "edgeng/runtime/worker_group.h"
#include "edgeng/spi/parallel.h"

namespace {

void check(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "FAILED: %s\n", msg);
    std::exit(1);
  }
}

__global__ void add_one_and_maybe_stop_kernel(int32_t *acc,
                                              const int32_t *step_counter,
                                              int32_t *stop_flag,
                                              const int32_t *stop_at_step) {
  const int32_t cur = *step_counter;
  *acc += (cur + 1);
  if (stop_at_step != nullptr && *stop_at_step > 0 &&
      (cur + 1) >= *stop_at_step) {
    *stop_flag = 1;
  }
}

void test_safetensors_mmap() {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() /
                           ("edgeng_test_st_" + std::to_string(::getpid()));
  fs::remove_all(tmp_dir);
  fs::create_directories(tmp_dir);
  const fs::path st_path = tmp_dir / "model.safetensors";

  const std::string header =
      R"({"__metadata__":{"format":"pt"},"w":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]}})";
  const uint64_t hlen = static_cast<uint64_t>(header.size());
  float payload[8] = {1.0f, -2.5f, 3.25f, 4.0f, 5.5f, -6.0f, 7.0f, 8.75f};

  {
    std::ofstream ofs(st_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char *>(&hlen), sizeof(hlen));
    ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
    ofs.write(reinterpret_cast<const char *>(payload), sizeof(payload));
  }

  edgeng::SafetensorsArchive archive;
  auto st = archive.open_dir(tmp_dir.string());
  check(st.is_ok(), st.message.c_str());
  check(archive.num_shards() == 1, "Expected 1 shard");
  check(archive.num_tensors() == 1, "Expected 1 tensor");

  const edgeng::SafetensorInfo *info = archive.find("w");
  check(info != nullptr, "Missing tensor w");
  check(info->dtype == edgeng::DType::FP32, "Wrong dtype");
  check(info->shape.size() == 2 && info->shape[0] == 2 && info->shape[1] == 4,
        "Wrong shape");
  check(info->nbytes == 32, "Wrong nbytes");
  float got[8] = {};
  std::memcpy(got, info->data, sizeof(got));
  for (int i = 0; i < 8; ++i) {
    check(got[i] == payload[i], "Safetensors payload mismatch");
  }

  archive.close();
  fs::remove_all(tmp_dir);
  std::printf("[PASS] Safetensors mmap + JSON parser\n");
}

void test_unified_state_pool(int device_id) {
  // 1. Multimodal BlockKey collision resistance.
  int32_t img_pad_toks[16];
  uint64_t img_a[16], img_b[16];
  int32_t patch_off[16];
  for (int i = 0; i < 16; ++i) {
    img_pad_toks[i] = 248056;
    img_a[i] = 0x1111222233334444ULL;
    img_b[i] = 0xAAAABBBBCCCCDDDDULL;
    patch_off[i] = i;
  }
  const auto ka1 =
      edgeng::compute_block_key(0, img_pad_toks, 16, img_a, patch_off);
  const auto ka2 =
      edgeng::compute_block_key(0, img_pad_toks, 16, img_a, patch_off);
  const auto kb =
      edgeng::compute_block_key(0, img_pad_toks, 16, img_b, patch_off);
  const auto ktxt = edgeng::compute_block_key(0, img_pad_toks, 16);
  check(ka1 == ka2, "Identical multimodal page keys must match");
  check(!(ka1 == kb), "Distinct images must not collide on <|image_pad|>");
  check(!(ka1 == ktxt), "Image page must not collide with text-only page");

  // 2. Tier-0 GPU <-> Tier-1 Pinned Host KV Offload & Recurrent Snapshot.
  edgeng::StatePoolConfig cfg{};
  cfg.device_id = device_id;
  cfg.page_size = 16;
  cfg.num_kv_layers = 2;
  cfg.page_bytes_per_layer = 256;
  cfg.num_gpu_pages = 2; // Tight GPU pool to force eviction -> HostPinned!
  cfg.num_host_pages = 4;
  cfg.recurrent_bytes_per_seq = 1024;
  cfg.max_recurrent_slots = 2;
  cfg.max_host_snapshots = 2;

  edgeng::StaticArena arena;
  check(arena.init(device_id, 64 * 1024).is_ok(), "arena init");

  edgeng::UnifiedStatePool pool;
  check(pool.init(cfg, &arena).is_ok(), "state pool init");

  edgeng::CudaStream stream;
  check(stream.create(device_id).is_ok(), "stream create");

  int32_t p0 = -1, p1 = -1;
  check(pool.alloc_gpu_page(p0, stream.get()).is_ok(), "alloc p0");
  check(pool.alloc_gpu_page(p1, stream.get()).is_ok(), "alloc p1");

  // Fill p0 layer 0 & layer 1 with known bytes.
  std::vector<uint8_t> h_l0(256, 0x3A), h_l1(256, 0xC5);
  EDGENG_CUDA_ABORT(cudaMemcpyAsync(pool.gpu_kv_page_ptr(0, p0), h_l0.data(),
                                    256, cudaMemcpyHostToDevice, stream.get()));
  EDGENG_CUDA_ABORT(cudaMemcpyAsync(pool.gpu_kv_page_ptr(1, p0), h_l1.data(),
                                    256, cudaMemcpyHostToDevice, stream.get()));
  EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream.get()));

  int32_t canon = -1;
  check(pool.insert_prefix_page(ka1, p0, canon).is_ok() && canon == p0,
        "insert ka1");
  check(pool.insert_prefix_page(kb, p1, canon).is_ok() && canon == p1,
        "insert kb");

  // Release p0 so it becomes LRU-evictable while p1 stays pinned.
  pool.release_gpu_page(p0);
  check(pool.num_evictable_gpu_pages() == 1, "Expected 1 evictable GPU page");

  // Allocating a 3rd page must evict p0 (ka1) -> Tier-1 HostPinned!
  int32_t p2 = -1;
  check(pool.alloc_gpu_page(p2, stream.get()).is_ok(), "alloc p2 with evict");
  check(p2 == p0, "Expected recycled victim page p0");
  EDGENG_CUDA_ABORT(
      cudaMemsetAsync(pool.gpu_kv_page_ptr(0, p2), 0x00, 256, stream.get()));
  EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream.get()));
  check(pool.num_host_cached_pages() == 1, "Expected 1 page offloaded to Host");

  // Prefix match for ka1 should report Host hit!
  auto pm = pool.match_prefix({ka1});
  check(pm.matched_pages == 1 && pm.host_hit_pages == 1 &&
            pm.gpu_hit_pages == 0,
        "Expected Tier-1 Host prefix hit");

  // Free p2 (unindexed) so we have a free GPU page, then materialize ka1 back.
  pool.release_gpu_page(p2);
  int32_t restored_p = -1;
  check(pool.materialize_host_page(ka1, restored_p, stream.get(), stream.get())
            .is_ok(),
        "materialize ka1");
  std::vector<uint8_t> got_l0(256, 0), got_l1(256, 0);
  EDGENG_CUDA_ABORT(cudaMemcpyAsync(got_l0.data(),
                                    pool.gpu_kv_page_ptr(0, restored_p), 256,
                                    cudaMemcpyDeviceToHost, stream.get()));
  EDGENG_CUDA_ABORT(cudaMemcpyAsync(got_l1.data(),
                                    pool.gpu_kv_page_ptr(1, restored_p), 256,
                                    cudaMemcpyDeviceToHost, stream.get()));
  EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream.get()));
  check(got_l0 == h_l0 && got_l1 == h_l1,
        "GPU->Host->GPU KV page data mismatch!");

  // 3. Recurrent State Snapshot save/restore.
  int32_t slot = -1;
  check(pool.alloc_recurrent_slot(slot).is_ok(), "alloc rec slot");
  std::vector<uint8_t> rec_src(1024, 0x7E), rec_got(1024, 0x00);
  EDGENG_CUDA_ABORT(cudaMemcpyAsync(pool.gpu_recurrent_slot_ptr(slot),
                                    rec_src.data(), 1024,
                                    cudaMemcpyHostToDevice, stream.get()));
  check(
      pool.save_recurrent_snapshot(ka1.prefix_hash, slot, stream.get()).is_ok(),
      "save recurrent snapshot");
  EDGENG_CUDA_ABORT(cudaMemsetAsync(pool.gpu_recurrent_slot_ptr(slot), 0x11,
                                    1024, stream.get()));
  check(pool.has_recurrent_snapshot(ka1.prefix_hash), "missing snapshot");
  check(pool.restore_recurrent_snapshot(ka1.prefix_hash, slot, stream.get())
            .is_ok(),
        "restore recurrent snapshot");
  EDGENG_CUDA_ABORT(cudaMemcpyAsync(rec_got.data(),
                                    pool.gpu_recurrent_slot_ptr(slot), 1024,
                                    cudaMemcpyDeviceToHost, stream.get()));
  EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream.get()));
  check(rec_got == rec_src, "Recurrent snapshot restore mismatch!");

  pool.free_recurrent_slot(slot);
  pool.release_gpu_page(p1);
  pool.release_gpu_page(restored_p);
  std::printf("[PASS] UnifiedStatePool (Multimodal Radix + Tier-1 Offload + "
              "Recurrent Snapshot)\n");
}

void test_cuda_graph_pool_while(int device_id) {
  edgeng::CudaDeviceGuard guard(device_id);
  edgeng::CudaStream stream;
  check(stream.create(device_id).is_ok(), "graph stream create");

  int32_t *d_acc = nullptr, *d_cnt = nullptr, *d_max = nullptr,
          *d_stop = nullptr, *d_stop_at = nullptr;
  EDGENG_CUDA_ABORT(cudaMalloc(&d_acc, sizeof(int32_t)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_cnt, sizeof(int32_t)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_max, sizeof(int32_t)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_stop, sizeof(int32_t)));
  EDGENG_CUDA_ABORT(cudaMalloc(&d_stop_at, sizeof(int32_t)));

  edgeng::CudaGraphPool gpool;
  gpool.set_device(device_id);
  const edgeng::GraphKey key{.kind = edgeng::StepKind::MtpDraft,
                             .tag = 1,
                             .batch_size = 1,
                             .num_tokens = 1,
                             .sub_id = 0,
                             .variant_id = 0};

  auto st = gpool.capture_while(
      key, stream.get(),
      [&](cudaStream_t s) -> edgeng::Status {
        auto r1 = edgeng::launch_reset_counter(d_cnt, s);
        if (!r1.is_ok())
          return r1;
        auto r2 = edgeng::launch_reset_counter(d_acc, s);
        if (!r2.is_ok())
          return r2;
        return edgeng::launch_reset_counter(d_stop, s);
      },
      [&](cudaStream_t s, cudaGraphConditionalHandle h) -> edgeng::Status {
        add_one_and_maybe_stop_kernel<<<1, 1, 0, s>>>(d_acc, d_cnt, d_stop,
                                                      d_stop_at);
        EDGENG_CUDA_CHECK(cudaGetLastError());
        return edgeng::launch_while_loop_gate(h, d_cnt, d_max, d_stop, s);
      });
  check(st.is_ok(), st.message.c_str());

  // Launch 1: max_steps = 5, no early stop -> acc = 1+2+3+4+5 = 15, cnt = 5.
  int32_t max_steps = 5, stop_at = 0, got_acc = 0, got_cnt = 0;
  EDGENG_CUDA_ABORT(cudaMemcpy(d_max, &max_steps, 4, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_stop_at, &stop_at, 4, cudaMemcpyHostToDevice));
  check(gpool.launch(key, stream.get()).is_ok(), "while launch 1");
  EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream.get()));
  EDGENG_CUDA_ABORT(cudaMemcpy(&got_acc, d_acc, 4, cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(&got_cnt, d_cnt, 4, cudaMemcpyDeviceToHost));
  check(got_cnt == 5 && got_acc == 15, "WHILE graph run 1 mismatch");

  // Launch 2: same graph, early stop at step 3 -> acc = 1+2+3 = 6, cnt = 3!
  max_steps = 7;
  stop_at = 3;
  EDGENG_CUDA_ABORT(cudaMemcpy(d_max, &max_steps, 4, cudaMemcpyHostToDevice));
  EDGENG_CUDA_ABORT(cudaMemcpy(d_stop_at, &stop_at, 4, cudaMemcpyHostToDevice));
  check(gpool.launch(key, stream.get()).is_ok(), "while launch 2");
  EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream.get()));
  EDGENG_CUDA_ABORT(cudaMemcpy(&got_acc, d_acc, 4, cudaMemcpyDeviceToHost));
  EDGENG_CUDA_ABORT(cudaMemcpy(&got_cnt, d_cnt, 4, cudaMemcpyDeviceToHost));
  check(got_cnt == 3 && got_acc == 6, "WHILE graph early-stop run 2 mismatch");

  gpool.clear();
  cudaFree(d_acc);
  cudaFree(d_cnt);
  cudaFree(d_max);
  cudaFree(d_stop);
  cudaFree(d_stop_at);
  std::printf("[PASS] CudaGraphPool + CUDA 13.5 WHILE Conditional Graph\n");
}

void test_scheduler_and_mtp(int device_id) {
  edgeng::StatePoolConfig pcfg{};
  pcfg.device_id = device_id;
  pcfg.page_size = 16;
  pcfg.num_kv_layers = 1;
  pcfg.page_bytes_per_layer = 128;
  pcfg.num_gpu_pages = 16;
  pcfg.num_host_pages = 8;
  pcfg.recurrent_bytes_per_seq = 256;
  pcfg.max_recurrent_slots = 4;
  pcfg.max_host_snapshots = 4;

  edgeng::UnifiedStatePool pool;
  check(pool.init(pcfg).is_ok(), "sched pool init");
  edgeng::CudaStream stream;
  check(stream.create(device_id).is_ok(), "sched stream");

  edgeng::SchedulerConfig scfg{};
  scfg.max_batch_size = 4;
  scfg.max_prefill_chunk = 20;
  scfg.page_size = 16;
  scfg.mtp.initial_k = 5;
  scfg.mtp.max_k = 7;

  edgeng::SpeculativeScheduler sched(scfg);

  // Request 1: 36 tokens (2 full pages + 4 tail tokens).
  edgeng::SequenceRequest r1{};
  r1.req_id = 1;
  r1.max_new_tokens = 10;
  r1.stop_token_ids = {999};
  for (int i = 0; i < 36; ++i)
    r1.prompt_tokens.push_back(100 + i);
  check(sched.enqueue(r1).is_ok(), "enqueue r1");

  edgeng::ScheduledBatch batch{};
  // Chunk 1: [0, 20)
  check(sched.schedule_next(batch, &pool, stream.get()), "sched chunk 1");
  check(batch.plan.kind == edgeng::StepKind::Prefill &&
            batch.token_starts[0] == 0 && batch.token_counts[0] == 20,
        "chunk 1 bounds");
  check(sched.commit_prefill(1, 20, 0, &pool).is_ok(), "commit chunk 1");

  // Chunk 2: [20, 36) -> completes prefill & produces first token 200.
  check(sched.schedule_next(batch, &pool, stream.get()), "sched chunk 2");
  check(batch.plan.kind == edgeng::StepKind::Prefill &&
            batch.token_starts[0] == 20 && batch.token_counts[0] == 16,
        "chunk 2 bounds");
  check(sched.commit_prefill(1, 16, 200, &pool).is_ok(), "commit chunk 2");

  // Save recurrent snapshot at page 1 (32-token prefix breakpoint).
  const auto *s1 = sched.get_sequence(1);
  check(s1 != nullptr && s1->page_keys.size() == 2, "s1 page keys");
  check(pool.save_recurrent_snapshot(s1->page_keys[1].prefix_hash,
                                     s1->recurrent_slot, stream.get())
            .is_ok(),
        "save breakpoint snapshot");
  EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream.get()));

  // Decode step with MTP K=5 -> accept 5/5 drafts + 1 bonus (stop token 999).
  check(sched.schedule_next(batch, &pool, stream.get()), "sched decode 1");
  check(batch.plan.kind == edgeng::StepKind::DecodeVerify && batch.draft_k == 5,
        "expected K=5 decode");
  check(
      sched.commit_decode(1, {201, 202, 203, 204, 205, 999}, 5, &pool).is_ok(),
      "commit decode 1");
  check(sched.get_sequence(1)->status == edgeng::SequenceStatus::FinishedStop,
        "r1 should finish on stop token");
  check(sched.mtp_controller().current_k() == 6,
        "MTP K should step up to 6 after 100% accept");

  // Request 2 shares the exact 32-token prefix + 5 new tokens -> instant hit!
  edgeng::SequenceRequest r2{};
  r2.req_id = 2;
  r2.max_new_tokens = 2;
  for (int i = 0; i < 32; ++i)
    r2.prompt_tokens.push_back(100 + i);
  for (int i = 0; i < 5; ++i)
    r2.prompt_tokens.push_back(500 + i);
  check(sched.enqueue(r2).is_ok(), "enqueue r2");

  check(sched.schedule_next(batch, &pool, stream.get()), "sched r2 prefix");
  const auto *s2 = sched.get_sequence(2);
  check(s2->prefix_cached_tokens == 32, "Expected 32-token prefix cache hit!");
  check(batch.token_starts[0] == 32 && batch.token_counts[0] == 5,
        "r2 should only prefill the 5 uncached suffix tokens");
  check(sched.commit_prefill(2, 5, 600, &pool).is_ok(), "commit r2 prefill");
  check(sched.commit_decode(2, {601}, 0, &pool).is_ok(), "commit r2 finish");
  check(sched.get_sequence(2)->status == edgeng::SequenceStatus::FinishedLength,
        "r2 should finish on max_new_tokens");
  check(pool.num_free_recurrent_slots() == 4, "All recurrent slots freed");

  std::printf("[PASS] SpeculativeScheduler + MtpController + Prefix Hit\n");
}

class MockServingBackend final : public edgeng::IServingBackend {
public:
  edgeng::Status init(const edgeng::ServingEngineConfig & /*cfg*/) override {
    return edgeng::Status::ok();
  }
  edgeng::Status warmup() override {
    ++warmup_calls;
    return edgeng::Status::ok();
  }
  edgeng::Status reset_sequence() override {
    step_idx_ = 0;
    forced_count_ = 0;
    return edgeng::Status::ok();
  }
  edgeng::Status prefill(const std::vector<int32_t> & /*prompt_ids*/,
                         const std::vector<edgeng::OwnedImageInput> & /*imgs*/,
                         float /*temperature*/, uint64_t /*seed*/,
                         edgeng::BackendStepOutput &out) override {
    // Emit `<think>` (1000) as first token.
    out.token_ids = {1000};
    out.elapsed_ms = 0.5;
    return edgeng::Status::ok();
  }
  edgeng::Status step(int32_t /*mtp_k*/, float /*temperature*/,
                      edgeng::BackendStepOutput &out) override {
    ++step_idx_;
    if (forced_count_ > 0) {
      // After forced `</think>`, emit answer token 500 then EOS 999.
      out.token_ids = {500, 999};
    } else {
      out.token_ids = {10 + step_idx_, 20 + step_idx_};
      out.draft_proposed = 1;
      out.draft_accepted = 1;
    }
    out.elapsed_ms = 1.0;
    return edgeng::Status::ok();
  }
  edgeng::Status force_tokens(const std::vector<int32_t> & /*tokens*/,
                              float /*temperature*/,
                              edgeng::BackendStepOutput &out) override {
    ++forced_count_;
    out.token_ids = {400};
    return edgeng::Status::ok();
  }
  int32_t eos_token_id() const override { return 999; }
  int32_t think_open_token_id() const override { return 1000; }
  int32_t think_close_token_id() const override { return 1001; }
  int32_t default_mtp_k() const override { return 2; }
  bool has_mtp() const override { return true; }
  bool has_vision() const override { return false; }
  size_t weight_bytes(int /*rank*/) const override { return 0; }

  static int32_t warmup_calls;

private:
  int32_t step_idx_ = 0;
  int32_t forced_count_ = 0;
};

int32_t MockServingBackend::warmup_calls = 0;

class MockBatchServingBackend final : public edgeng::IServingBackend {
public:
  edgeng::Status init(const edgeng::ServingEngineConfig & /*cfg*/) override {
    return edgeng::Status::ok();
  }
  edgeng::Status reset_sequence() override { return edgeng::Status::ok(); }
  int32_t max_batch_size() const override { return 4; }
  edgeng::Status acquire_slot(int32_t &slot_id_out) override {
    for (int32_t i = 0; i < 4; ++i) {
      if (!in_use_[i]) {
        in_use_[i] = true;
        steps_[i] = 0;
        slot_id_out = i;
        return edgeng::Status::ok();
      }
    }
    return edgeng::Status::error(-1, "No free mock slot");
  }
  void release_slot(int32_t slot_id) override {
    if (slot_id >= 0 && slot_id < 4)
      in_use_[slot_id] = false;
  }
  edgeng::Status prefill(const std::vector<int32_t> &,
                         const std::vector<edgeng::OwnedImageInput> &, float,
                         uint64_t, edgeng::BackendStepOutput &) override {
    return edgeng::Status::ok();
  }
  edgeng::Status prefill_slot(int32_t slot_id,
                              const std::vector<int32_t> &prompt_ids,
                              const std::vector<edgeng::OwnedImageInput> &,
                              float, uint64_t, edgeng::BackendStepOutput &out,
                              float /*top_p*/ = 1.0f,
                              int32_t /*top_k*/ = 0) override {
    out.token_ids = {100 + slot_id};
    out.cached_tokens = static_cast<int32_t>(prompt_ids.size()) - 1;
    out.elapsed_ms = 0.5;
    return edgeng::Status::ok();
  }
  edgeng::Status step(int32_t, float, edgeng::BackendStepOutput &) override {
    return edgeng::Status::ok();
  }
  edgeng::Status
  step_batch(const std::vector<edgeng::BatchedStepItem> &items,
             std::vector<edgeng::BackendStepOutput> &outs) override {
    if (static_cast<int32_t>(items.size()) > max_observed_batch)
      max_observed_batch = static_cast<int32_t>(items.size());
    outs.resize(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
      const int32_t s = items[i].slot_id;
      steps_[s] += 1;
      outs[i].elapsed_ms = 1.0;
      if (steps_[s] >= 3) {
        outs[i].token_ids = {200 + s, 999};
      } else {
        outs[i].token_ids = {200 + s * 10 + steps_[s]};
      }
    }
    return edgeng::Status::ok();
  }
  edgeng::Status force_tokens(const std::vector<int32_t> &, float,
                              edgeng::BackendStepOutput &) override {
    return edgeng::Status::ok();
  }
  int32_t eos_token_id() const override { return 999; }
  int32_t default_mtp_k() const override { return 3; }
  bool has_mtp() const override { return true; }
  bool has_vision() const override { return false; }
  bool has_prefix_cache() const override { return true; }
  size_t weight_bytes(int) const override { return 0; }

  static int32_t max_observed_batch;

private:
  bool in_use_[4] = {false, false, false, false};
  int32_t steps_[4] = {0, 0, 0, 0};
};

int32_t MockBatchServingBackend::max_observed_batch = 0;

class MockChunkedPrefillBackend final : public edgeng::IServingBackend {
public:
  edgeng::Status init(const edgeng::ServingEngineConfig & /*cfg*/) override {
    return edgeng::Status::ok();
  }
  edgeng::Status reset_sequence() override { return edgeng::Status::ok(); }
  int32_t max_batch_size() const override { return 4; }
  bool supports_chunked_prefill() const override { return true; }

  edgeng::Status acquire_slot(int32_t &slot_id_out) override {
    for (int32_t i = 0; i < 4; ++i) {
      if (!in_use_[i]) {
        in_use_[i] = true;
        steps_[i] = 0;
        chunks_left_[i] = 0;
        slot_id_out = i;
        return edgeng::Status::ok();
      }
    }
    return edgeng::Status::error(-1, "No free chunked mock slot");
  }
  void release_slot(int32_t slot_id) override {
    if (slot_id >= 0 && slot_id < 4) {
      in_use_[slot_id] = false;
      chunks_left_[slot_id] = 0;
    }
  }
  edgeng::Status prefill(const std::vector<int32_t> &,
                         const std::vector<edgeng::OwnedImageInput> &, float,
                         uint64_t, edgeng::BackendStepOutput &) override {
    return edgeng::Status::ok();
  }
  edgeng::Status
  begin_prefill_slot(int32_t slot_id, const std::vector<int32_t> &prompt_ids,
                     const std::vector<edgeng::OwnedImageInput> &, float,
                     uint64_t, float /*top_p*/ = 1.0f,
                     int32_t /*top_k*/ = 0) override {
    // 1 chunk per 4 tokens (min 1) so long prompts require multiple chunks.
    chunks_left_[slot_id] =
        std::max(1, static_cast<int32_t>((prompt_ids.size() + 3) / 4));
    return edgeng::Status::ok();
  }
  edgeng::Status step_prefill_slot(int32_t slot_id, int32_t max_chunks,
                                   bool &done_out,
                                   edgeng::BackendStepOutput &out) override {
    int32_t run = std::min(max_chunks, chunks_left_[slot_id]);
    chunks_left_[slot_id] -= run;
    done_out = (chunks_left_[slot_id] <= 0);
    event_log.push_back(done_out ? ('P') : ('c'));
    out = edgeng::BackendStepOutput{};
    out.elapsed_ms = 5.0 * run;
    if (done_out) {
      out.token_ids = {100 + slot_id};
    }
    return edgeng::Status::ok();
  }
  edgeng::Status step(int32_t, float, edgeng::BackendStepOutput &) override {
    return edgeng::Status::ok();
  }
  edgeng::Status
  step_batch(const std::vector<edgeng::BatchedStepItem> &items,
             std::vector<edgeng::BackendStepOutput> &outs) override {
    event_log.push_back('D');
    outs.resize(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
      const int32_t s = items[i].slot_id;
      steps_[s] += 1;
      outs[i].elapsed_ms = 1.0;
      if (steps_[s] >= 6) {
        outs[i].token_ids = {300 + s, 999};
      } else {
        outs[i].token_ids = {300 + s * 10 + steps_[s]};
      }
    }
    // Tiny delay so main test thread can submit req2 while req1 is decoding.
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return edgeng::Status::ok();
  }
  edgeng::Status force_tokens(const std::vector<int32_t> &, float,
                              edgeng::BackendStepOutput &) override {
    return edgeng::Status::ok();
  }
  int32_t eos_token_id() const override { return 999; }
  int32_t default_mtp_k() const override { return 0; }
  bool has_mtp() const override { return false; }
  bool has_vision() const override { return false; }
  size_t weight_bytes(int) const override { return 0; }

  static std::string event_log;

private:
  bool in_use_[4] = {false, false, false, false};
  int32_t steps_[4] = {0, 0, 0, 0};
  int32_t chunks_left_[4] = {0, 0, 0, 0};
};

std::string MockChunkedPrefillBackend::event_log;

void test_async_serving_engine() {
  edgeng::ServingBackendRegistry::instance().register_backend(
      "mock_test_backend", [](std::unique_ptr<edgeng::IServingBackend> &out) {
        out = std::make_unique<MockServingBackend>();
        return edgeng::Status::ok();
      });
  edgeng::ServingBackendRegistry::instance().register_backend(
      "mock_batch_backend", [](std::unique_ptr<edgeng::IServingBackend> &out) {
        out = std::make_unique<MockBatchServingBackend>();
        return edgeng::Status::ok();
      });
  edgeng::ServingBackendRegistry::instance().register_backend(
      "mock_chunked_backend",
      [](std::unique_ptr<edgeng::IServingBackend> &out) {
        out = std::make_unique<MockChunkedPrefillBackend>();
        return edgeng::Status::ok();
      });

  MockServingBackend::warmup_calls = 0;
  edgeng::AsyncServingEngine engine;
  edgeng::ServingEngineConfig cfg;
  cfg.model_type = "mock_test_backend";
  check(engine.start(cfg).is_ok(), "AsyncServingEngine start");
  check(MockServingBackend::warmup_calls == 1,
        "Expected warmup() called once when enable_warmup=true");
  check(engine.event_fd() >= 0, "event_fd invalid");

  // Submit request with thinking_budget=3 -> should force `</think>` (1001)
  // then emit 400, 500 and finish on EOS 999!
  edgeng::SamplingParams sp;
  sp.max_tokens = 32;
  sp.thinking_budget = 3;
  const uint64_t req_id = engine.submit({1, 2, 3, 4}, {}, sp);

  std::vector<int32_t> all_toks;
  edgeng::FinishReason final_reason = edgeng::FinishReason::None;
  for (int iter = 0; iter < 50 && final_reason == edgeng::FinishReason::None;
       ++iter) {
    struct pollfd pfd{};
    pfd.fd = engine.event_fd();
    pfd.events = POLLIN;
    int pr = ::poll(&pfd, 1, 500);
    check(pr > 0, "eventfd poll timeout");
    auto evs = engine.drain_events();
    for (const auto &ev : evs) {
      if (ev.req_id != req_id)
        continue;
      for (int32_t t : ev.token_ids)
        all_toks.push_back(t);
      if (ev.finish_reason != edgeng::FinishReason::None) {
        final_reason = ev.finish_reason;
      }
    }
  }
  check(final_reason == edgeng::FinishReason::StopToken,
        "Expected StopToken after thinking_budget close");
  bool saw_close = false;
  for (int32_t t : all_toks) {
    if (t == 1001)
      saw_close = true;
  }
  check(saw_close && all_toks.back() == 500,
        "Expected forced </think> (1001) and final answer token 500");

  auto m = engine.metrics();
  check(m.requests_completed == 1 && m.total_prompt_tokens == 4,
        "ServingMetrics mismatch");

  engine.stop();

  // Verify enable_warmup=false skips backend warmup().
  edgeng::ServingEngineConfig cfg_no_warm;
  cfg_no_warm.model_type = "mock_test_backend";
  cfg_no_warm.enable_warmup = false;
  check(engine.start(cfg_no_warm).is_ok(),
        "AsyncServingEngine start (enable_warmup=false)");
  check(MockServingBackend::warmup_calls == 1,
        "Expected warmup() skipped when enable_warmup=false");
  engine.stop();

  // Test B=4 concurrent continuous batching + cached_tokens metrics!
  MockBatchServingBackend::max_observed_batch = 0;
  edgeng::AsyncServingEngine batch_engine;
  edgeng::ServingEngineConfig bcfg;
  bcfg.model_type = "mock_batch_backend";
  bcfg.max_batch_size = 4;
  check(batch_engine.start(bcfg).is_ok(), "Batch AsyncServingEngine start");

  edgeng::SamplingParams bsp;
  bsp.max_tokens = 16;
  for (int i = 0; i < 4; ++i) {
    batch_engine.submit({10, 20, 30, 40 + i}, {}, bsp);
  }
  int done_cnt = 0;
  int cached_sum = 0;
  for (int iter = 0; iter < 100 && done_cnt < 4; ++iter) {
    struct pollfd pfd{};
    pfd.fd = batch_engine.event_fd();
    pfd.events = POLLIN;
    int pr = ::poll(&pfd, 1, 500);
    check(pr > 0, "batch eventfd poll timeout");
    for (const auto &ev : batch_engine.drain_events()) {
      if (ev.finish_reason == edgeng::FinishReason::StopToken) {
        ++done_cnt;
        cached_sum += ev.cached_tokens;
      }
    }
  }
  check(done_cnt == 4, "Expected all 4 batched requests to finish");
  check(cached_sum == 12, "Expected cached_tokens=3 per request");
  check(MockBatchServingBackend::max_observed_batch >= 2,
        "Expected multi-slot step_batch invocation");
  auto bm = batch_engine.metrics();
  check(bm.requests_completed == 4 && bm.prefix_cache_hits == 4 &&
            bm.total_cached_tokens == 12,
        "Batch ServingMetrics mismatch");
  batch_engine.stop();

  // Test chunked-prefill interleaving with active decoding + mid-prefill
  // cancellation.
  MockChunkedPrefillBackend::event_log.clear();
  edgeng::AsyncServingEngine chunk_engine;
  edgeng::ServingEngineConfig ccfg;
  ccfg.model_type = "mock_chunked_backend";
  ccfg.max_batch_size = 4;
  check(chunk_engine.start(ccfg).is_ok(), "Chunked AsyncServingEngine start");

  edgeng::SamplingParams csp;
  csp.max_tokens = 16;
  const uint64_t r1 = chunk_engine.submit({1, 2, 3, 4}, {}, csp);
  bool r1_started = false;
  uint64_t r2 = 0;
  int chunk_done = 0;
  for (int iter = 0; iter < 200 && chunk_done < 2; ++iter) {
    struct pollfd pfd{};
    pfd.fd = chunk_engine.event_fd();
    pfd.events = POLLIN;
    int pr = ::poll(&pfd, 1, 500);
    check(pr > 0, "chunked eventfd poll timeout");
    for (const auto &ev : chunk_engine.drain_events()) {
      if (ev.req_id == r1 && !r1_started) {
        r1_started = true;
        // Submit a 4-chunk prefill while r1 is actively decoding.
        std::vector<int32_t> long_prompt(16, 7);
        r2 = chunk_engine.submit(std::move(long_prompt), {}, csp);
      }
      if (ev.finish_reason == edgeng::FinishReason::StopToken) {
        ++chunk_done;
      }
    }
  }
  check(r2 != 0 && chunk_done == 2,
        "Expected both interleaved requests to finish");
  check(MockChunkedPrefillBackend::event_log.find("cD") != std::string::npos,
        "Expected decode step interleaved between prefill chunks");

  // Mid-prefill cancellation test: submit r3 (active), then long r4 & cancel.
  const uint64_t r3 = chunk_engine.submit({1, 2, 3, 4}, {}, csp);
  uint64_t r4 = 0;
  bool r3_done = false;
  bool r4_aborted = false;
  for (int iter = 0; iter < 200 && !(r3_done && r4_aborted); ++iter) {
    struct pollfd pfd{};
    pfd.fd = chunk_engine.event_fd();
    pfd.events = POLLIN;
    int pr = ::poll(&pfd, 1, 500);
    check(pr > 0, "chunked cancel poll timeout");
    for (const auto &ev : chunk_engine.drain_events()) {
      if (ev.req_id == r3 && r4 == 0) {
        std::vector<int32_t> huge_prompt(80, 9);
        r4 = chunk_engine.submit(std::move(huge_prompt), {}, csp);
        chunk_engine.cancel(r4);
      }
      if (ev.req_id == r3 &&
          ev.finish_reason == edgeng::FinishReason::StopToken) {
        r3_done = true;
      }
      if (ev.req_id == r4 &&
          ev.finish_reason == edgeng::FinishReason::Aborted) {
        r4_aborted = true;
      }
    }
  }
  check(r3_done && r4_aborted,
        "Expected mid-prefill cancellation to abort r4 cleanly");

  // Test lock-free cancel_all() aborts both active and queued requests cleanly.
  const uint64_t r5 = chunk_engine.submit({1, 2, 3, 4}, {}, csp);
  const uint64_t r6 = chunk_engine.submit(std::vector<int32_t>(40, 5), {}, csp);
  chunk_engine.cancel_all();
  bool r5_done = false, r6_done = false;
  for (int iter = 0; iter < 200 && !(r5_done && r6_done); ++iter) {
    struct pollfd pfd{};
    pfd.fd = chunk_engine.event_fd();
    pfd.events = POLLIN;
    int pr = ::poll(&pfd, 1, 500);
    check(pr > 0, "cancel_all poll timeout");
    for (const auto &ev : chunk_engine.drain_events()) {
      if (ev.req_id == r5 && ev.finish_reason == edgeng::FinishReason::Aborted)
        r5_done = true;
      if (ev.req_id == r6 && ev.finish_reason == edgeng::FinishReason::Aborted)
        r6_done = true;
    }
  }
  check(r5_done && r6_done, "Expected cancel_all() to abort r5 and r6");
  chunk_engine.stop();

  std::printf("[PASS] AsyncServingEngine (eventfd + thinking_budget + B=4 "
              "continuous batching + chunked-prefill interleaving)\n");
}

} // namespace

void test_raii_and_host_utils(int device_id) {
  using namespace edgeng;

  // DeviceBuffer<T> move-only RAII + zeroed allocation.
  DeviceBuffer<int32_t> dbuf;
  check(dbuf.allocate_zeroed(device_id, 64).is_ok(), "DeviceBuffer alloc");
  check(static_cast<bool>(dbuf) && dbuf.size() == 64 && dbuf.bytes() == 256,
        "DeviceBuffer size");
  DeviceBuffer<int32_t> dbuf_moved = std::move(dbuf);
  check(!dbuf && static_cast<bool>(dbuf_moved) && dbuf_moved.size() == 64,
        "DeviceBuffer move");

  // PinnedHostBuffer<T> DMA-staging allocation + move semantics.
  PinnedHostBuffer<uint32_t> pbuf;
  check(pbuf.allocate(32).is_ok(), "PinnedHostBuffer alloc");
  pbuf[0] = 0x12345678u;
  PinnedHostBuffer<uint32_t> pbuf_moved = std::move(pbuf);
  check(!pbuf && pbuf_moved[0] == 0x12345678u, "PinnedHostBuffer move");

  // UvaBuffer<T> zero-copy host/device mapped allocation + move + reset.
  UvaBuffer<uint32_t> ubuf;
  check(ubuf.allocate_for_device(device_id, 32).is_ok(), "UvaBuffer alloc");
  ubuf.zero();
  check(ubuf[0] == 0u && ubuf.host_data() != nullptr &&
            ubuf.device_data(device_id) != nullptr,
        "UvaBuffer pointers");
  ubuf[0] = 0xCAFEBABEu;
  UvaBuffer<uint32_t> ubuf_moved = std::move(ubuf);
  check(!ubuf && ubuf.device_data() == nullptr &&
            ubuf_moved.device_data(device_id) != nullptr &&
            ubuf_moved[0] == 0xCAFEBABEu,
        "UvaBuffer move");
  ubuf_moved.reset();
  check(!ubuf_moved && ubuf_moved.device_data() == nullptr, "UvaBuffer reset");

  // StaticArena typed alloc<T> + host_utils helpers.
  StaticArena arena;
  check(arena.init(device_id, 1024 * 1024).is_ok(), "arena init");
  float *fp = arena.alloc<float>(128);
  check(fp != nullptr && (reinterpret_cast<uintptr_t>(fp) % 256) == 0,
        "StaticArena::alloc<T>");
  check(align_up(13, 256) == 256 && align_up(512, 256) == 512, "align_up");
  check(bf16_bits_to_f32(0x3F80u) == 1.0f, "bf16_bits_to_f32");
  const HostMemInfo hmem = probe_host_mem_info();
  check(hmem.total_bytes > 0, "probe_host_mem_info");

  // EDGENG_TRY + ErrorCode constructors.
  auto try_helper = [](bool fail) -> Status {
    EDGENG_TRY(fail ? Status::invalid_arg("bad") : Status::ok());
    return Status::ok();
  };
  check(try_helper(false).is_ok() && !try_helper(true).is_ok() &&
            try_helper(true).code ==
                static_cast<int>(ErrorCode::InvalidArgument),
        "EDGENG_TRY + ErrorCode");

  std::printf("[PASS] Core RAII (DeviceBuffer, PinnedHostBuffer, UvaBuffer, "
              "Arena::alloc, EDGENG_TRY)\n");
}

void test_parallel_spi(const std::vector<int> &device_ids) {
  using namespace edgeng;

  // 1. DeviceMesh::probe on real machine GPUs.
  DeviceMesh mesh;
  auto st = DeviceMesh::probe(device_ids, mesh);
  check(st.is_ok(), st.message.c_str());
  check(mesh.num_gpus() == static_cast<int32_t>(device_ids.size()),
        "mesh gpu count");
  check(mesh.gpus[0].total_vram_bytes > 0, "mesh vram probe");
  check(mesh.host_ram_total_bytes > 0, "mesh host ram probe");
  check(mesh.has_p2p(0, 0), "self p2p");

  // 2. Shorthand ComponentSpec parsing.
  ComponentSpec cs;
  check(parse_component_spec_shorthand("tp:2", cs).is_ok() &&
            cs.mode == ParallelMode::TP && cs.size == 2 && cs.tp == 2,
        "parse tp:2");
  check(parse_component_spec_shorthand("ep:152,104", cs).is_ok() &&
            cs.mode == ParallelMode::EP && cs.experts_per_rank.size() == 2 &&
            cs.experts_per_rank[0] == 152 && cs.experts_per_rank[1] == 104,
        "parse ep:152,104");
  check(parse_component_spec_shorthand("pp:14+13", cs).is_ok() &&
            cs.mode == ParallelMode::PP && cs.stage_layers.size() == 2 &&
            cs.stage_layers[0] == 14 && cs.stage_layers[1] == 13,
        "parse pp:14+13");
  check(parse_component_spec_shorthand("single:1", cs).is_ok() &&
            cs.mode == ParallelMode::Single && cs.ranks.size() == 1 &&
            cs.ranks[0] == 1,
        "parse single:1");
  check(parse_component_spec_shorthand("dp_tp:2x2", cs).is_ok() &&
            cs.mode == ParallelMode::DPxTP && cs.dp == 2 && cs.tp == 2 &&
            cs.size == 4,
        "parse dp_tp:2x2");
  check(!parse_component_spec_shorthand("bogus_mode:2", cs).is_ok(),
        "reject invalid mode");

  // 3. JSON ParallelPlan parsing + CLI override merge.
  const std::string plan_json = R"({
    "devices": [0, 1],
    "components": {
      "embed":       { "mode": "host_uva" },
      "ple":         { "mode": "host_mmap" },
      "vision":      { "mode": "pp", "stages": [[0], [1]], "stage_layers": [14, 13] },
      "linear_attn": { "mode": "tp", "size": 2 },
      "full_attn":   { "mode": "tp", "size": 2 },
      "moe_routed":  { "mode": "ep", "experts_per_rank": [152, 104] },
      "moe_shared":  { "mode": "replicated" },
      "lm_head":     "tp:2"
    }
  })";
  ParallelPlan plan;
  st = parse_parallel_plan_json(plan_json, plan);
  check(st.is_ok(), st.message.c_str());
  check(plan.devices.size() == 2 && plan.devices[0] == 0 &&
            plan.devices[1] == 1,
        "json devices");
  check(plan.find("vision") != nullptr &&
            plan.find("vision")->stage_layers.size() == 2 &&
            plan.find("vision")->stage_layers[0] == 14,
        "json vision stages");
  check(plan.find("moe_routed") != nullptr &&
            plan.find("moe_routed")->experts_per_rank[0] == 152,
        "json asymmetric ep");
  check(plan.find("lm_head") != nullptr &&
            plan.find("lm_head")->mode == ParallelMode::TP &&
            plan.find("lm_head")->size == 2,
        "json string shorthand");

  check(apply_parallel_override(plan, "vision=single:0").is_ok(),
        "apply override");
  check(plan.find("vision")->mode == ParallelMode::Single &&
            plan.find("vision")->ranks[0] == 0,
        "override replaced vision");

  // 4. CommGroupManager single-rank nullptr fast path + deduplication.
  CommGroupManager cgm;
  const CommGroup *g0 = nullptr;
  const CommGroup *g0_dup = nullptr;
  check(cgm.get_or_create({0}, mesh, 4096, false, g0).is_ok(),
        "single-rank group");
  check(g0 != nullptr && g0->group_size() == 1 && g0->comm == nullptr &&
            g0->local_rank_of_mesh_rank(0) == 0,
        "single-rank comm must be nullptr");
  check(cgm.get_or_create({0}, mesh, 4096, false, g0_dup).is_ok(),
        "dedup single-rank group");
  check(g0_dup == g0 && cgm.num_groups() == 1, "group dedup pointer identity");

  // Register a dummy multi-GPU comm backend in CommFactoryRegistry to verify
  // multi-rank subgroup creation and deduplication without linking pcie_dual.
  class DummyComm final : public ICommunicator {
  public:
    explicit DummyComm(std::vector<int> devs) : devs_(std::move(devs)) {}
    CommBackendKind active_kind() const override {
      return CommBackendKind::External;
    }
    int world_size() const override { return static_cast<int>(devs_.size()); }
    int device_id(int r) const override {
      return devs_[static_cast<size_t>(r)];
    }
    bool p2p_enabled() const override { return false; }
    Status all_reduce_sum(const void *, void *, size_t, DType, int,
                          cudaStream_t) override {
      return Status::ok();
    }
    Status all_reduce_push(const void *, size_t, DType, int,
                           cudaStream_t) override {
      return Status::ok();
    }
    Status all_reduce_wait_reduce(const void *, const void *, void *, size_t,
                                  DType, int, cudaStream_t) override {
      return Status::ok();
    }
    Status p2p_copy(const void *, void *, size_t, int, int, int,
                    cudaStream_t) override {
      return Status::ok();
    }
    Status all_gather_small(const void *, void *, size_t, size_t, int,
                            cudaStream_t) override {
      return Status::ok();
    }

  private:
    std::vector<int> devs_;
  };
  CommFactoryRegistry::instance().register_backend(
      "test_dummy",
      [](const CommConfig &cfg, std::unique_ptr<ICommunicator> &out) -> Status {
        out = std::make_unique<DummyComm>(cfg.device_ids);
        return Status::ok();
      });

  DeviceMesh synth = DeviceMesh::from_specs(
      {GpuDeviceInfo{0, "GPU0", 8, 6, 20ULL << 30, 19ULL << 30, true, true},
       GpuDeviceInfo{1, "GPU1", 8, 6, 20ULL << 30, 19ULL << 30, true, true},
       GpuDeviceInfo{2, "GPU2", 8, 6, 20ULL << 30, 19ULL << 30, true, true},
       GpuDeviceInfo{3, "GPU3", 8, 6, 20ULL << 30, 19ULL << 30, true, true}});
  const CommGroup *g01 = nullptr;
  const CommGroup *g01_again = nullptr;
  const CommGroup *g23 = nullptr;
  check(
      cgm.get_or_create({0, 1}, synth, 4096, false, g01, "test_dummy").is_ok(),
      "create {0,1} subgroup");
  check(cgm.get_or_create({0, 1}, synth, 4096, false, g01_again, "test_dummy")
            .is_ok(),
        "dedup {0,1} subgroup");
  check(
      cgm.get_or_create({2, 3}, synth, 4096, false, g23, "test_dummy").is_ok(),
      "create {2,3} subgroup");
  check(g01 == g01_again && g01 != g23 && g01->comm != nullptr &&
            g23->local_rank_of_mesh_rank(3) == 1 &&
            g23->local_rank_of_mesh_rank(0) == -1,
        "subgroup isolation & local rank mapping");

  std::printf(
      "[PASS] Parallel SPI (DeviceMesh, ParallelPlan, CommGroupManager)\n");
}

int main() {
  std::vector<edgeng::DeviceInfo> devs;
  auto st = edgeng::probe_devices(devs);
  check(st.is_ok(), st.message.c_str());
  check(!devs.empty(), "At least one CUDA device is required");

  std::printf("Detected %zu CUDA device(s):\n", devs.size());
  for (const auto &d : devs) {
    std::printf("  GPU %d: %s | sm_%d | %d SMs | %.2f GiB | L2 %.2f MiB | "
                "bus %d-bit\n",
                d.device_id, d.name.c_str(), d.sm_arch(), d.sm_count,
                static_cast<double>(d.total_global_mem) /
                    (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(d.l2_cache_bytes) / (1024.0 * 1024.0),
                d.memory_bus_width_bits);
  }

  // Test StaticArena alignment and mark/restore.
  edgeng::StaticArena arena;
  st = arena.init(devs[0].device_id, 4 * 1024 * 1024);
  check(st.is_ok(), st.message.c_str());

  void *p1 = arena.allocate(13);
  void *p2 = arena.allocate(512);
  check(p1 != nullptr && p2 != nullptr, "Arena allocation failed");
  check((reinterpret_cast<uintptr_t>(p1) % 256) == 0, "p1 misaligned");
  check((reinterpret_cast<uintptr_t>(p2) % 256) == 0, "p2 misaligned");

  const size_t saved = arena.mark();
  void *p3 = arena.allocate(1024);
  check(p3 != nullptr, "p3 allocation failed");
  arena.restore(saved);
  check(arena.used_bytes() == saved, "Arena restore failed");
  arena.reset();
  check(arena.used_bytes() == 0, "Arena reset failed");

  // Test WorkerGroup across all detected GPUs.
  std::vector<int> ids;
  for (const auto &d : devs) {
    ids.push_back(d.device_id);
  }
  edgeng::WorkerGroup wg;
  st = wg.start(ids);
  check(st.is_ok(), st.message.c_str());

  st = wg.run_all([](int rank, int dev_id) -> edgeng::Status {
    int active = -1;
    EDGENG_CUDA_CHECK(cudaGetDevice(&active));
    if (active != dev_id) {
      return edgeng::Status::error(-1, "Worker bound to wrong CUDA device");
    }
    (void)rank;
    return edgeng::Status::ok();
  });
  check(st.is_ok(), st.message.c_str());

  test_safetensors_mmap();
  test_unified_state_pool(devs[0].device_id);
  test_cuda_graph_pool_while(devs[0].device_id);
  test_scheduler_and_mtp(devs[0].device_id);
  test_async_serving_engine();
  test_raii_and_host_utils(devs[0].device_id);
  test_parallel_spi(ids);

  std::printf("test_core ALL PASSED\n");
  return 0;
}
