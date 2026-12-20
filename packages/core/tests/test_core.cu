#include <cstdio>
#include <cstdlib>
#include <vector>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/memory/arena.h"
#include "edgeng/runtime/worker_group.h"

namespace {

void check(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "FAILED: %s\n", msg);
    std::exit(1);
  }
}

} // namespace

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

  std::printf("test_core PASSED\n");
  return 0;
}
