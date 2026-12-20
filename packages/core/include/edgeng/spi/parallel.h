#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "edgeng/spi/comm.h"
#include "edgeng/spi/types.h"

namespace edgeng {

// Physical compute and memory topology probed at init time.
struct GpuDeviceInfo {
  int device_id = 0;
  std::string name;
  int sm_major = 0;
  int sm_minor = 0;
  size_t total_vram_bytes = 0;
  size_t free_vram_bytes = 0;
  bool unified_addressing = false;
  bool can_map_host_memory = false;
};

struct DeviceMesh {
  std::vector<GpuDeviceInfo> gpus;
  std::vector<std::vector<bool>> p2p_matrix; // [num_gpus][num_gpus]
  size_t host_ram_total_bytes = 0;
  size_t host_ram_avail_bytes = 0;

  // Probes CUDA devices, P2P accessibility, and Host RAM (/proc/meminfo).
  static Status probe(const std::vector<int> &device_ids, DeviceMesh &out);

  // Constructs a synthetic mesh (useful for unit tests and offline planning).
  static DeviceMesh from_specs(std::vector<GpuDeviceInfo> gpu_specs,
                               size_t host_total_bytes = 0,
                               size_t host_avail_bytes = 0,
                               std::vector<std::vector<bool>> p2p = {});

  int32_t num_gpus() const { return static_cast<int32_t>(gpus.size()); }

  int device_id(int32_t rank) const {
    return (rank >= 0 && rank < num_gpus())
               ? gpus[static_cast<size_t>(rank)].device_id
               : -1;
  }

  int32_t find_rank_by_device(int dev_id) const {
    for (int32_t r = 0; r < num_gpus(); ++r) {
      if (gpus[static_cast<size_t>(r)].device_id == dev_id)
        return r;
    }
    return -1;
  }

  bool has_p2p(int32_t r0, int32_t r1) const {
    if (r0 == r1)
      return true;
    if (r0 < 0 || r1 < 0 || r0 >= num_gpus() || r1 >= num_gpus())
      return false;
    if (static_cast<size_t>(r0) >= p2p_matrix.size() ||
        static_cast<size_t>(r1) >= p2p_matrix[static_cast<size_t>(r0)].size()) {
      return false;
    }
    return p2p_matrix[static_cast<size_t>(r0)][static_cast<size_t>(r1)];
  }
};

// Component-level parallelization mode (model-agnostic).
enum class ParallelMode : uint8_t {
  Auto = 0,
  Single = 1,
  Replicated = 2,
  TP = 3,
  EP = 4,
  PP = 5,
  DP = 6,
  DPxTP = 7,
  EPxTP = 8,
  HostUva = 9,
  HostMmap = 10,
};

inline constexpr const char *parallel_mode_name(ParallelMode mode) {
  switch (mode) {
  case ParallelMode::Auto:
    return "auto";
  case ParallelMode::Single:
    return "single";
  case ParallelMode::Replicated:
    return "replicated";
  case ParallelMode::TP:
    return "tp";
  case ParallelMode::EP:
    return "ep";
  case ParallelMode::PP:
    return "pp";
  case ParallelMode::DP:
    return "dp";
  case ParallelMode::DPxTP:
    return "dp_tp";
  case ParallelMode::EPxTP:
    return "ep_tp";
  case ParallelMode::HostUva:
    return "host_uva";
  case ParallelMode::HostMmap:
    return "host_mmap";
  default:
    return "unknown";
  }
}

Status parse_parallel_mode(const std::string &str, ParallelMode &out);

// Boundary transition between adjacent components (resolved once at init()).
enum class TransitionOp : uint8_t {
  NoOp = 0,
  AllReduce = 1,
  SplitPushOverlapWait = 2,
  AllToAll = 3,
  StageHandoff = 4,
  TpTopKPacket = 5,
};

inline constexpr const char *transition_op_name(TransitionOp op) {
  switch (op) {
  case TransitionOp::NoOp:
    return "noop";
  case TransitionOp::AllReduce:
    return "all_reduce";
  case TransitionOp::SplitPushOverlapWait:
    return "split_push_overlap_wait";
  case TransitionOp::AllToAll:
    return "all_to_all";
  case TransitionOp::StageHandoff:
    return "stage_handoff";
  case TransitionOp::TpTopKPacket:
    return "tp_topk_packet";
  default:
    return "unknown";
  }
}

// Declarative placement / sharding specification for one semantic component.
struct ComponentSpec {
  ParallelMode mode = ParallelMode::Auto;
  int32_t size = 0; // Parallel degree for TP / EP / DP / PP when shorthand used
  int32_t dp = 0;
  int32_t tp = 0;
  int32_t ep = 0;
  std::vector<int32_t> ranks;               // Logical mesh ranks (0..N-1)
  std::vector<std::vector<int32_t>> stages; // PP stage -> logical mesh ranks
  std::vector<int32_t> stage_layers;        // Optional explicit layers / stage
  std::vector<int32_t> experts_per_rank;    // Optional explicit experts / rank
  std::unordered_map<std::string, std::string> sub_components;
};

// Model-agnostic declarative component-level parallel plan.
struct ParallelPlan {
  std::vector<int> devices; // Optional explicit CUDA device IDs
  std::unordered_map<std::string, ComponentSpec> components;

  bool empty() const { return components.empty(); }

  const ComponentSpec *find(const std::string &name) const {
    auto it = components.find(name);
    return (it == components.end()) ? nullptr : &it->second;
  }
};

// Parses CLI shorthand specs such as:
//   "auto", "replicated", "host_uva", "host_mmap",
//   "single:0", "tp:2", "ep:2", "ep:152,104", "ep:128+128",
//   "pp:2", "pp:14+13", "dp:2", "dp_tp:2x2", "ep_tp:2x2".
Status parse_component_spec_shorthand(const std::string &spec_str,
                                      ComponentSpec &out);

// Parses a JSON parallel plan document (`{"devices": [...], "components":
// ...}`) from an in-memory string or file path.
Status parse_parallel_plan_json(const std::string &json_text,
                                ParallelPlan &out);
Status load_parallel_plan_json_file(const std::string &path, ParallelPlan &out);

// Parses and merges a single `"component=spec"` override into `plan`.
Status apply_parallel_override(ParallelPlan &plan,
                               const std::string &component_eq_spec);

// Communication subgroup bound to a subset of ranks in a `DeviceMesh`.
// When `group_size() <= 1`, `comm` is `nullptr` so hot paths execute zero
// collective kernels.
struct CommGroup {
  int32_t group_id = -1;
  std::vector<int32_t> mesh_ranks;
  std::vector<int> device_ids;
  ICommunicator *comm = nullptr;

  int32_t group_size() const { return static_cast<int32_t>(device_ids.size()); }

  int32_t local_rank_of_mesh_rank(int32_t mesh_rank) const {
    for (int32_t i = 0; i < static_cast<int32_t>(mesh_ranks.size()); ++i) {
      if (mesh_ranks[static_cast<size_t>(i)] == mesh_rank)
        return i;
    }
    return -1;
  }
};

// Creates and caches `CommGroup` instances per unique device subset via
// `CommFactoryRegistry`, preventing duplicate collective buffer allocations
// when multiple components share the same device group.
class CommGroupManager {
public:
  CommGroupManager() = default;
  ~CommGroupManager() { release(); }

  CommGroupManager(const CommGroupManager &) = delete;
  CommGroupManager &operator=(const CommGroupManager &) = delete;

  Status get_or_create(const std::vector<int32_t> &mesh_ranks,
                       const DeviceMesh &mesh, size_t buffer_bytes,
                       bool force_host_shm, const CommGroup *&out_group,
                       const std::string &backend_name = "");

  const CommGroup *group_by_id(int32_t id) const;
  size_t num_groups() const { return groups_.size(); }
  void release();

private:
  struct Entry {
    CommGroup group;
    std::unique_ptr<ICommunicator> owned_comm;
  };
  std::vector<std::unique_ptr<Entry>> groups_;
  std::unordered_map<std::string, int32_t> key_to_id_;
};

} // namespace edgeng
