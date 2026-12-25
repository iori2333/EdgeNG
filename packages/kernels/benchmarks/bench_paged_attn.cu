#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/kernels/dispatch.h"

namespace {

using namespace edgeng::kernels;

template <typename Fn>
float bench_ms(Fn &&fn, int warmup, int iters, cudaStream_t stream) {
  for (int i = 0; i < warmup; ++i)
    fn();
  EDGENG_CUDA_ABORT(cudaStreamSynchronize(stream));
  cudaEvent_t t0, t1;
  EDGENG_CUDA_ABORT(cudaEventCreate(&t0));
  EDGENG_CUDA_ABORT(cudaEventCreate(&t1));
  EDGENG_CUDA_ABORT(cudaEventRecord(t0, stream));
  for (int i = 0; i < iters; ++i)
    fn();
  EDGENG_CUDA_ABORT(cudaEventRecord(t1, stream));
  EDGENG_CUDA_ABORT(cudaEventSynchronize(t1));
  float ms = 0.0f;
  EDGENG_CUDA_ABORT(cudaEventElapsedTime(&ms, t0, t1));
  EDGENG_CUDA_ABORT(cudaEventDestroy(t0));
  EDGENG_CUDA_ABORT(cudaEventDestroy(t1));
  return ms / static_cast<float>(iters);
}

} // namespace

int main() {
  auto st = dispatch_current_device_arch([&](auto ops) -> edgeng::Status {
    cudaStream_t stream = nullptr;
    PagedAttnConfig cfg{}; // Qwen3.5 TP2: H_q=12, H_kv=2, D=256
    const int32_t H_q = cfg.num_q_heads;
    const int32_t H_kv = cfg.num_kv_heads;
    const int32_t D = cfg.head_dim;
    constexpr int32_t kMaxKv = 32768;
    constexpr int32_t kPages = kMaxKv / 16;
    constexpr int32_t kMaxSplits = 64;

    using KvElem = typename decltype(ops)::Traits::KvElem;
    using KvScale = typename decltype(ops)::Traits::KvScale;
    edgeng::DeviceBuffer<KvElem> d_q, d_kc, d_vc;
    edgeng::DeviceBuffer<KvScale> d_qs, d_ks, d_vs;
    edgeng::DeviceBuffer<__nv_bfloat16> d_g, d_out;
    edgeng::DeviceBuffer<uint8_t> d_oq, d_os;
    edgeng::DeviceBuffer<float> d_so, d_sm, d_sl;
    edgeng::DeviceBuffer<int32_t> d_pt;

    EDGENG_TRY(d_q.allocate_zeroed(0, static_cast<size_t>(512) * H_q * D));
    EDGENG_TRY(d_qs.allocate_zeroed(0, static_cast<size_t>(512) * H_q));
    EDGENG_TRY(d_kc.allocate_zeroed(0, static_cast<size_t>(kMaxKv) * H_kv * D));
    EDGENG_TRY(d_vc.allocate_zeroed(0, static_cast<size_t>(kMaxKv) * H_kv * D));
    EDGENG_TRY(d_ks.allocate_zeroed(0, static_cast<size_t>(kMaxKv) * H_kv));
    EDGENG_TRY(d_vs.allocate_zeroed(0, static_cast<size_t>(kMaxKv) * H_kv));
    EDGENG_TRY(d_g.allocate_zeroed(0, static_cast<size_t>(512) * H_q * D));
    EDGENG_TRY(d_out.allocate_zeroed(0, static_cast<size_t>(512) * H_q * D));
    EDGENG_TRY(d_oq.allocate_zeroed(0, ops.act_data_bytes(512, H_q * D)));
    EDGENG_TRY(d_os.allocate_zeroed(0, ops.act_scale_bytes(512, H_q * D)));
    EDGENG_TRY(d_so.allocate_zeroed(0, static_cast<size_t>(16) * H_q *
                                           kMaxSplits * D));
    EDGENG_TRY(
        d_sm.allocate_zeroed(0, static_cast<size_t>(16) * H_q * kMaxSplits));
    EDGENG_TRY(
        d_sl.allocate_zeroed(0, static_cast<size_t>(16) * H_q * kMaxSplits));
    EDGENG_TRY(d_pt.allocate(0, kPages));
    std::vector<int32_t> h_pt(kPages);
    for (int32_t i = 0; i < kPages; ++i)
      h_pt[i] = i;
    EDGENG_CUDA_CHECK(cudaMemcpy(d_pt.data(), h_pt.data(), kPages * 4,
                                 cudaMemcpyHostToDevice));

    typename decltype(ops)::Traits::PagedKvCache kv{
        d_kc.data(), d_vc.data(), d_ks.data(), d_vs.data(), H_kv, D, 16};
    PagedAttnWorkspace ws{d_so.data(), d_sm.data(), d_sl.data(), 16,
                          kMaxSplits};
    auto oq = ops.bind_act(d_oq.data(), d_os.data());

    std::printf("=== Dense GQA Paged INT8 KV Attn Benchmark (H_q=12, H_kv=2, "
                "D=256) ===\n");
    for (int32_t kv_len : {512, 2048, 8192, 32768}) {
      for (int32_t W : {1, 4}) {
        PagedAttnForwardArgs<typename decltype(ops)::Traits> fa{};
        fa.q_quant = d_q.data();
        fa.q_scales = d_qs.data();
        fa.gate_bf16 = d_g.data();
        fa.kv = &kv;
        fa.page_table = d_pt.data();
        fa.kv_len_total = kv_len;
        fa.num_q_tokens = W;
        fa.out_quant = &oq;
        fa.ws = &ws;
        fa.cfg = &cfg;
        const float ms = bench_ms(
            [&]() { (void)ops.paged_attn_decode(fa, stream); }, 5, 30, stream);
        const double bytes =
            static_cast<double>(kv_len) * H_kv * (2.0 * D + 8.0) * W;
        std::printf("Decode kv=%5d W=%d (fused gate+quant): %6.3f ms (eff "
                    "%5.1f GB/s)\n",
                    kv_len, W, ms, (bytes / 1e9) / (ms * 1e-3));
      }
    }
    for (int32_t T : {128, 512}) {
      PagedAttnForwardArgs<typename decltype(ops)::Traits> fa{};
      fa.q_quant = d_q.data();
      fa.q_scales = d_qs.data();
      fa.gate_bf16 = d_g.data();
      fa.kv = &kv;
      fa.page_table = d_pt.data();
      fa.kv_len_total = T;
      fa.num_q_tokens = T;
      fa.out_bf16 = d_out.data();
      fa.out_quant = &oq;
      fa.cfg = &cfg;
      const float ms = bench_ms(
          [&]() { (void)ops.paged_attn_prefill(fa, stream); }, 3, 15, stream);
      std::printf("Prefill T=%3d: %6.3f ms\n", T, ms);
    }
    return edgeng::Status::ok();
  });
  if (!st.is_ok()) {
    std::fprintf(stderr, "Benchmark failed: %s\n", st.message.c_str());
    return 1;
  }
  return 0;
}
