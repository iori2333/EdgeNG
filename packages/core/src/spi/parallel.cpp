#include "edgeng/spi/parallel.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>

#include "edgeng/common/cuda_utils.h"
#include "edgeng/io/safetensors.h"

namespace edgeng {

namespace {

std::string trim_copy(const std::string &s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
    ++b;
  }
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) {
    --e;
  }
  return s.substr(b, e - b);
}

std::string lower_copy(std::string s) {
  for (char &c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

bool parse_int32_strict(const std::string &raw, int32_t &out) {
  const std::string s = trim_copy(raw);
  if (s.empty())
    return false;
  char *end = nullptr;
  const long long v = std::strtoll(s.c_str(), &end, 10);
  if (end == s.c_str() || *end != '\0')
    return false;
  if (v < INT32_MIN || v > INT32_MAX)
    return false;
  out = static_cast<int32_t>(v);
  return true;
}

bool split_ints(const std::string &s, char delim, std::vector<int32_t> &out) {
  out.clear();
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, delim)) {
    int32_t v = 0;
    if (!parse_int32_strict(item, v))
      return false;
    out.push_back(v);
  }
  return !out.empty();
}

void probe_host_meminfo(size_t &total_bytes, size_t &avail_bytes) {
  total_bytes = 0;
  avail_bytes = 0;
  std::ifstream f("/proc/meminfo");
  if (!f.is_open())
    return;
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("MemTotal:", 0) == 0) {
      std::istringstream iss(line.substr(9));
      size_t kb = 0;
      if (iss >> kb)
        total_bytes = kb * 1024ULL;
    } else if (line.rfind("MemAvailable:", 0) == 0) {
      std::istringstream iss(line.substr(13));
      size_t kb = 0;
      if (iss >> kb)
        avail_bytes = kb * 1024ULL;
    }
  }
}

Status parse_int_array_json(const JsonValue &arr, const std::string &field,
                            std::vector<int32_t> &out) {
  if (!arr.is_array()) {
    return Status::error(-1, "Parallel plan field '" + field +
                                 "' must be a JSON array of integers");
  }
  out.clear();
  out.reserve(arr.arr_val.size());
  for (const auto &el : arr.arr_val) {
    if (!el.is_number()) {
      return Status::error(-1, "Non-integer element in parallel plan field '" +
                                   field + "'");
    }
    out.push_back(static_cast<int32_t>(el.as_int()));
  }
  return Status::ok();
}

Status parse_component_spec_json(const std::string &comp_name,
                                 const JsonValue &val, ComponentSpec &out) {
  out = ComponentSpec{};
  if (val.is_string()) {
    return parse_component_spec_shorthand(val.as_string(), out);
  }
  if (!val.is_object()) {
    return Status::error(-1, "Parallel plan component '" + comp_name +
                                 "' must be a JSON string or object");
  }

  if (const JsonValue *mv = val.get("mode")) {
    if (!mv->is_string()) {
      return Status::error(-1, "Component '" + comp_name +
                                   "': 'mode' must be a string");
    }
    auto st = parse_parallel_mode(mv->as_string(), out.mode);
    if (!st.is_ok())
      return st;
  }

  if (const JsonValue *sv = val.get("size")) {
    if (!sv->is_number()) {
      return Status::error(-1, "Component '" + comp_name +
                                   "': 'size' must be an integer");
    }
    out.size = static_cast<int32_t>(sv->as_int());
  }
  if (const JsonValue *dpv = val.get("dp")) {
    if (!dpv->is_number())
      return Status::error(-1, "Component '" + comp_name + "': invalid 'dp'");
    out.dp = static_cast<int32_t>(dpv->as_int());
  }
  if (const JsonValue *tpv = val.get("tp")) {
    if (!tpv->is_number())
      return Status::error(-1, "Component '" + comp_name + "': invalid 'tp'");
    out.tp = static_cast<int32_t>(tpv->as_int());
  }
  if (const JsonValue *epv = val.get("ep")) {
    if (!epv->is_number())
      return Status::error(-1, "Component '" + comp_name + "': invalid 'ep'");
    out.ep = static_cast<int32_t>(epv->as_int());
  }
  if (const JsonValue *rv = val.get("ranks")) {
    auto st = parse_int_array_json(*rv, comp_name + ".ranks", out.ranks);
    if (!st.is_ok())
      return st;
  }
  if (const JsonValue *slv = val.get("stage_layers")) {
    auto st = parse_int_array_json(*slv, comp_name + ".stage_layers",
                                   out.stage_layers);
    if (!st.is_ok())
      return st;
  }
  if (const JsonValue *eprv = val.get("experts_per_rank")) {
    auto st = parse_int_array_json(*eprv, comp_name + ".experts_per_rank",
                                   out.experts_per_rank);
    if (!st.is_ok())
      return st;
  }
  if (const JsonValue *stv = val.get("stages")) {
    if (!stv->is_array()) {
      return Status::error(-1, "Component '" + comp_name +
                                   "': 'stages' must be an array");
    }
    out.stages.clear();
    out.stages.reserve(stv->arr_val.size());
    for (const auto &s_el : stv->arr_val) {
      std::vector<int32_t> sranks;
      if (s_el.is_number()) {
        sranks.push_back(static_cast<int32_t>(s_el.as_int()));
      } else if (s_el.is_array()) {
        auto st = parse_int_array_json(s_el, comp_name + ".stages[]", sranks);
        if (!st.is_ok())
          return st;
      } else {
        return Status::error(-1, "Component '" + comp_name +
                                     "': invalid entry in 'stages'");
      }
      out.stages.push_back(std::move(sranks));
    }
  }

  // Record any nested sub-component shorthand entries (e.g. mtp.full_attn).
  static const char *kKnownKeys[] = {
      "mode",   "size",         "dp",
      "tp",     "ep",           "ranks",
      "stages", "stage_layers", "experts_per_rank"};
  for (const auto &kv : val.obj_val) {
    bool known = false;
    for (const char *kk : kKnownKeys) {
      if (kv.first == kk) {
        known = true;
        break;
      }
    }
    if (!known && kv.second.is_string()) {
      out.sub_components[kv.first] = kv.second.as_string();
    }
  }
  return Status::ok();
}

std::string make_group_key(const std::vector<int> &dev_ids,
                           const std::string &backend_name) {
  std::ostringstream oss;
  oss << backend_name << ":";
  for (size_t i = 0; i < dev_ids.size(); ++i) {
    if (i > 0)
      oss << ",";
    oss << dev_ids[i];
  }
  return oss.str();
}

} // namespace

Status DeviceMesh::probe(const std::vector<int> &device_ids, DeviceMesh &out) {
  out = DeviceMesh{};
  if (device_ids.empty()) {
    return Status::error(-1, "DeviceMesh::probe requires at least one device");
  }
  int num_cuda = 0;
  EDGENG_CUDA_CHECK(cudaGetDeviceCount(&num_cuda));

  const size_t n = device_ids.size();
  out.gpus.resize(n);
  for (size_t i = 0; i < n; ++i) {
    const int dev = device_ids[i];
    if (dev < 0 || dev >= num_cuda) {
      return Status::error(-1, "Invalid CUDA device id " + std::to_string(dev) +
                                   " (detected " + std::to_string(num_cuda) +
                                   " device(s))");
    }
    for (size_t j = 0; j < i; ++j) {
      if (device_ids[j] == dev) {
        return Status::error(-1, "Duplicate CUDA device id " +
                                     std::to_string(dev) + " in DeviceMesh");
      }
    }
    CudaDeviceGuard guard(dev);
    cudaDeviceProp prop{};
    EDGENG_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    size_t free_b = 0;
    size_t total_b = 0;
    EDGENG_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));

    auto &g = out.gpus[i];
    g.device_id = dev;
    g.name = prop.name;
    g.sm_major = prop.major;
    g.sm_minor = prop.minor;
    g.total_vram_bytes = total_b;
    g.free_vram_bytes = free_b;
    g.unified_addressing = (prop.unifiedAddressing != 0);
    g.can_map_host_memory = (prop.canMapHostMemory != 0);
  }

  out.p2p_matrix.assign(n, std::vector<bool>(n, false));
  for (size_t i = 0; i < n; ++i) {
    out.p2p_matrix[i][i] = true;
    for (size_t j = 0; j < n; ++j) {
      if (i == j)
        continue;
      int can_access = 0;
      if (cudaDeviceCanAccessPeer(&can_access, device_ids[i], device_ids[j]) ==
          cudaSuccess) {
        out.p2p_matrix[i][j] = (can_access != 0);
      } else {
        cudaGetLastError();
      }
    }
  }

  probe_host_meminfo(out.host_ram_total_bytes, out.host_ram_avail_bytes);
  return Status::ok();
}

DeviceMesh DeviceMesh::from_specs(std::vector<GpuDeviceInfo> gpu_specs,
                                  size_t host_total_bytes,
                                  size_t host_avail_bytes,
                                  std::vector<std::vector<bool>> p2p) {
  DeviceMesh m;
  const size_t n = gpu_specs.size();
  m.gpus = std::move(gpu_specs);
  m.host_ram_total_bytes = host_total_bytes;
  m.host_ram_avail_bytes = host_avail_bytes;
  if (p2p.size() == n) {
    m.p2p_matrix = std::move(p2p);
  } else {
    m.p2p_matrix.assign(n, std::vector<bool>(n, false));
    for (size_t i = 0; i < n; ++i)
      m.p2p_matrix[i][i] = true;
  }
  return m;
}

Status parse_parallel_mode(const std::string &str, ParallelMode &out) {
  const std::string s = lower_copy(trim_copy(str));
  if (s == "auto") {
    out = ParallelMode::Auto;
  } else if (s == "single") {
    out = ParallelMode::Single;
  } else if (s == "replicated" || s == "rep") {
    out = ParallelMode::Replicated;
  } else if (s == "tp") {
    out = ParallelMode::TP;
  } else if (s == "ep") {
    out = ParallelMode::EP;
  } else if (s == "pp") {
    out = ParallelMode::PP;
  } else if (s == "dp") {
    out = ParallelMode::DP;
  } else if (s == "dp_tp" || s == "dpxtp") {
    out = ParallelMode::DPxTP;
  } else if (s == "ep_tp" || s == "epxtp") {
    out = ParallelMode::EPxTP;
  } else if (s == "host_uva") {
    out = ParallelMode::HostUva;
  } else if (s == "host_mmap") {
    out = ParallelMode::HostMmap;
  } else {
    return Status::error(-1, "Unknown parallel mode: '" + str + "'");
  }
  return Status::ok();
}

Status parse_component_spec_shorthand(const std::string &spec_str,
                                      ComponentSpec &out) {
  out = ComponentSpec{};
  const std::string trimmed = trim_copy(spec_str);
  if (trimmed.empty()) {
    return Status::error(-1, "Empty parallel component spec");
  }

  std::string mode_part = trimmed;
  std::string arg_part;
  const size_t colon = trimmed.find(':');
  if (colon != std::string::npos) {
    mode_part = trimmed.substr(0, colon);
    arg_part = trim_copy(trimmed.substr(colon + 1));
  }

  auto st = parse_parallel_mode(mode_part, out.mode);
  if (!st.is_ok())
    return st;

  if (arg_part.empty()) {
    return Status::ok();
  }

  switch (out.mode) {
  case ParallelMode::Single: {
    int32_t r = 0;
    if (!parse_int32_strict(arg_part, r) || r < 0) {
      return Status::error(-1, "Invalid single rank spec: '" + spec_str + "'");
    }
    out.ranks = {r};
    out.size = 1;
    return Status::ok();
  }
  case ParallelMode::TP:
  case ParallelMode::DP: {
    int32_t sz = 0;
    if (!parse_int32_strict(arg_part, sz) || sz <= 0) {
      return Status::error(-1, "Invalid parallel degree in '" + spec_str + "'");
    }
    out.size = sz;
    if (out.mode == ParallelMode::TP)
      out.tp = sz;
    else
      out.dp = sz;
    return Status::ok();
  }
  case ParallelMode::EP: {
    if (arg_part.find(',') != std::string::npos ||
        arg_part.find('+') != std::string::npos) {
      const char sep = (arg_part.find(',') != std::string::npos) ? ',' : '+';
      if (!split_ints(arg_part, sep, out.experts_per_rank)) {
        return Status::error(-1,
                             "Invalid experts_per_rank in '" + spec_str + "'");
      }
      out.size = static_cast<int32_t>(out.experts_per_rank.size());
      out.ep = out.size;
    } else {
      int32_t sz = 0;
      if (!parse_int32_strict(arg_part, sz) || sz <= 0) {
        return Status::error(-1, "Invalid EP degree in '" + spec_str + "'");
      }
      out.size = sz;
      out.ep = sz;
    }
    return Status::ok();
  }
  case ParallelMode::PP: {
    if (arg_part.find('+') != std::string::npos) {
      // Explicit layer counts per stage, e.g. "pp:14+13" or "pp:20+7".
      if (!split_ints(arg_part, '+', out.stage_layers)) {
        return Status::error(-1,
                             "Invalid PP stage_layers in '" + spec_str + "'");
      }
      out.size = static_cast<int32_t>(out.stage_layers.size());
      out.stages.clear();
      for (int32_t s = 0; s < out.size; ++s) {
        out.stages.push_back({s});
      }
    } else if (arg_part.find(',') != std::string::npos) {
      // Explicit ordered rank list per stage, e.g. "pp:0,1" or "pp:1,0".
      std::vector<int32_t> rank_list;
      if (!split_ints(arg_part, ',', rank_list)) {
        return Status::error(-1,
                             "Invalid PP stage ranks in '" + spec_str + "'");
      }
      out.size = static_cast<int32_t>(rank_list.size());
      out.stages.clear();
      for (int32_t r : rank_list) {
        out.stages.push_back({r});
      }
    } else {
      int32_t sz = 0;
      if (!parse_int32_strict(arg_part, sz) || sz <= 0) {
        return Status::error(-1, "Invalid PP degree in '" + spec_str + "'");
      }
      out.size = sz;
    }
    return Status::ok();
  }
  case ParallelMode::DPxTP:
  case ParallelMode::EPxTP: {
    const std::string low = lower_copy(arg_part);
    const size_t x_pos = low.find('x');
    if (x_pos == std::string::npos) {
      return Status::error(-1, "Expected '<A>x<B>' in '" + spec_str + "'");
    }
    int32_t a = 0;
    int32_t b = 0;
    if (!parse_int32_strict(low.substr(0, x_pos), a) ||
        !parse_int32_strict(low.substr(x_pos + 1), b) || a <= 0 || b <= 0) {
      return Status::error(-1,
                           "Invalid composite degree in '" + spec_str + "'");
    }
    if (out.mode == ParallelMode::DPxTP) {
      out.dp = a;
      out.tp = b;
    } else {
      out.ep = a;
      out.tp = b;
    }
    out.size = a * b;
    return Status::ok();
  }
  default:
    return Status::error(-1, "Unexpected argument for parallel mode in '" +
                                 spec_str + "'");
  }
}

Status parse_parallel_plan_json(const std::string &json_text,
                                ParallelPlan &out) {
  out = ParallelPlan{};
  if (trim_copy(json_text).empty())
    return Status::ok();

  JsonValue root;
  auto st = parse_json(json_text.data(), json_text.size(), root);
  if (!st.is_ok())
    return st;
  if (!root.is_object()) {
    return Status::error(-1, "Parallel plan JSON root must be an object");
  }

  if (const JsonValue *dv = root.get("devices")) {
    std::vector<int32_t> devs;
    st = parse_int_array_json(*dv, "devices", devs);
    if (!st.is_ok())
      return st;
    out.devices.assign(devs.begin(), devs.end());
  }

  const JsonValue *comps = root.get("components");
  if (comps != nullptr) {
    if (!comps->is_object()) {
      return Status::error(
          -1, "Parallel plan field 'components' must be an object");
    }
    for (const auto &kv : comps->obj_val) {
      ComponentSpec cs;
      st = parse_component_spec_json(kv.first, kv.second, cs);
      if (!st.is_ok())
        return st;
      out.components[kv.first] = std::move(cs);
    }
  }
  return Status::ok();
}

Status load_parallel_plan_json_file(const std::string &path,
                                    ParallelPlan &out) {
  std::ifstream f(path);
  if (!f.is_open()) {
    return Status::error(-1, "Failed to open parallel plan file: " + path);
  }
  std::ostringstream oss;
  oss << f.rdbuf();
  return parse_parallel_plan_json(oss.str(), out);
}

Status apply_parallel_override(ParallelPlan &plan,
                               const std::string &component_eq_spec) {
  const size_t eq = component_eq_spec.find('=');
  if (eq == std::string::npos) {
    return Status::error(-1, "Invalid --parallel override '" +
                                 component_eq_spec +
                                 "': expected <component>=<spec>");
  }
  const std::string comp = trim_copy(component_eq_spec.substr(0, eq));
  const std::string spec_str = trim_copy(component_eq_spec.substr(eq + 1));
  if (comp.empty() || spec_str.empty()) {
    return Status::error(-1, "Invalid --parallel override '" +
                                 component_eq_spec + "'");
  }
  ComponentSpec cs;
  auto st = parse_component_spec_shorthand(spec_str, cs);
  if (!st.is_ok())
    return st;
  plan.components[comp] = std::move(cs);
  return Status::ok();
}

Status CommGroupManager::get_or_create(const std::vector<int32_t> &mesh_ranks,
                                       const DeviceMesh &mesh,
                                       size_t buffer_bytes, bool force_host_shm,
                                       const CommGroup *&out_group,
                                       const std::string &backend_name) {
  out_group = nullptr;
  if (mesh_ranks.empty()) {
    return Status::error(-1, "CommGroupManager: empty mesh_ranks");
  }

  std::vector<int> dev_ids;
  dev_ids.reserve(mesh_ranks.size());
  for (int32_t mr : mesh_ranks) {
    if (mr < 0 || mr >= mesh.num_gpus()) {
      return Status::error(-1, "CommGroupManager: mesh rank " +
                                   std::to_string(mr) + " out of range [0, " +
                                   std::to_string(mesh.num_gpus()) + ")");
    }
    const int did = mesh.device_id(mr);
    if (std::find(dev_ids.begin(), dev_ids.end(), did) != dev_ids.end()) {
      return Status::error(-1, "CommGroupManager: duplicate device in group");
    }
    dev_ids.push_back(did);
  }

  std::string chosen_backend = backend_name;
  if (chosen_backend.empty() && dev_ids.size() > 1) {
    chosen_backend = "pcie_dual";
  }

  const std::string key = make_group_key(dev_ids, chosen_backend);
  auto it = key_to_id_.find(key);
  if (it != key_to_id_.end()) {
    out_group = &groups_[static_cast<size_t>(it->second)]->group;
    return Status::ok();
  }

  auto entry = std::make_unique<Entry>();
  entry->group.group_id = static_cast<int32_t>(groups_.size());
  entry->group.mesh_ranks = mesh_ranks;
  entry->group.device_ids = dev_ids;
  entry->group.comm = nullptr;

  if (dev_ids.size() > 1) {
    CommConfig ccfg;
    ccfg.device_ids = dev_ids;
    ccfg.buffer_bytes = buffer_bytes;
    ccfg.force_host_shm = force_host_shm;
    auto st = CommFactoryRegistry::instance().create(chosen_backend, ccfg,
                                                     entry->owned_comm);
    if (!st.is_ok()) {
      return Status::error(st.code, "Failed to create CommGroup on devices [" +
                                        key + "]: " + st.message);
    }
    entry->group.comm = entry->owned_comm.get();
  }

  const int32_t id = entry->group.group_id;
  key_to_id_[key] = id;
  groups_.push_back(std::move(entry));
  out_group = &groups_[static_cast<size_t>(id)]->group;
  return Status::ok();
}

const CommGroup *CommGroupManager::group_by_id(int32_t id) const {
  if (id < 0 || static_cast<size_t>(id) >= groups_.size())
    return nullptr;
  return &groups_[static_cast<size_t>(id)]->group;
}

void CommGroupManager::release() {
  groups_.clear();
  key_to_id_.clear();
}

} // namespace edgeng
