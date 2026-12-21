#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

namespace edgeng {

// Rounds `value` up to a multiple of `alignment` (alignment must be power of
// 2).
constexpr size_t align_up(size_t value, size_t alignment) noexcept {
  return (value + (alignment - 1ULL)) & ~(alignment - 1ULL);
}

inline float bf16_bits_to_f32(uint16_t bits) noexcept {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

struct HostMemInfo {
  size_t total_bytes = 0;
  size_t avail_bytes = 0;
};

// Probes Linux `/proc/meminfo` for total and available physical Host RAM.
inline HostMemInfo probe_host_mem_info() {
  HostMemInfo info{};
  std::ifstream f("/proc/meminfo");
  if (!f.is_open()) {
    return info;
  }
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("MemTotal:", 0) == 0) {
      std::istringstream iss(line.substr(9));
      size_t kb = 0;
      if (iss >> kb) {
        info.total_bytes = kb * 1024ULL;
      }
    } else if (line.rfind("MemAvailable:", 0) == 0) {
      std::istringstream iss(line.substr(13));
      size_t kb = 0;
      if (iss >> kb) {
        info.avail_bytes = kb * 1024ULL;
      }
    }
  }
  return info;
}

inline bool parse_bool_string(std::string_view v, bool &out) noexcept {
  if (v == "1" || v == "true" || v == "True" || v == "TRUE" || v == "yes" ||
      v == "on") {
    out = true;
    return true;
  }
  if (v == "0" || v == "false" || v == "False" || v == "FALSE" || v == "no" ||
      v == "off") {
    out = false;
    return true;
  }
  return false;
}

} // namespace edgeng
