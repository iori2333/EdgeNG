#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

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

// Resolves a locally cached Hugging Face Hub snapshot directory without
// hardcoding a cache root or commit SHA. Search order matches `huggingface_hub`
// conventions:
//   1. Non-empty `env_override` environment variable (if provided)
//   2. `HF_HUB_CACHE` -> `HUGGINGFACE_HUB_CACHE` -> `HF_HOME/hub` ->
//      `XDG_CACHE_HOME/huggingface/hub` -> `HOME/.cache/huggingface/hub`
//      -> `models--<org>--<repo>/refs/<revision>` -> `snapshots/<sha>`
//      -> fallback: last sorted `snapshots/*` directory containing
//         `config.json`.
inline std::string
resolve_cached_hf_snapshot(std::string_view repo_id,
                           const char *env_override = nullptr,
                           std::string_view revision = "main") {
  namespace fs = std::filesystem;
  auto trim_copy = [](std::string s) {
    auto is_ws = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.front()))) {
      s.erase(s.begin());
    }
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.back()))) {
      s.pop_back();
    }
    return s;
  };
  auto expand_tilde = [&](const std::string &raw) -> fs::path {
    if (raw == "~" || raw.rfind("~/", 0) == 0) {
      if (const char *home = std::getenv("HOME");
          home != nullptr && home[0] != '\0') {
        if (raw.size() == 1) {
          return fs::path(home);
        }
        return fs::path(home) / raw.substr(2);
      }
    }
    return fs::path(raw);
  };
  auto is_valid_snapshot = [](const fs::path &dir) {
    std::error_code ec;
    return fs::is_directory(dir, ec) &&
           fs::is_regular_file(dir / "config.json", ec);
  };

  if (env_override != nullptr) {
    if (const char *val = std::getenv(env_override); val != nullptr) {
      std::string trimmed = trim_copy(val);
      if (!trimmed.empty()) {
        return expand_tilde(trimmed).string();
      }
    }
  }

  std::string cache_folder = "models--";
  for (char c : repo_id) {
    cache_folder.push_back(c == '/' ? '-' : c);
    if (c == '/') {
      cache_folder.push_back('-');
    }
  }

  auto env_path = [&](const char *var, const char *suffix) -> fs::path {
    if (const char *val = std::getenv(var); val != nullptr) {
      std::string trimmed = trim_copy(val);
      if (!trimmed.empty()) {
        fs::path p = expand_tilde(trimmed);
        if (suffix != nullptr && suffix[0] != '\0') {
          p /= suffix;
        }
        return p;
      }
    }
    return {};
  };

  fs::path hub_root = env_path("HF_HUB_CACHE", "");
  if (hub_root.empty())
    hub_root = env_path("HUGGINGFACE_HUB_CACHE", "");
  if (hub_root.empty())
    hub_root = env_path("HF_HOME", "hub");
  if (hub_root.empty())
    hub_root = env_path("XDG_CACHE_HOME", "huggingface/hub");
  if (hub_root.empty())
    hub_root = env_path("HOME", ".cache/huggingface/hub");
  if (hub_root.empty())
    hub_root = fs::path(".cache/huggingface/hub");

  const fs::path repo_dir = hub_root / cache_folder;
  const fs::path snapshots_dir = repo_dir / "snapshots";
  std::error_code ec;
  if (!fs::is_directory(repo_dir, ec)) {
    return {};
  }

  // 1. Direct commit/ref under snapshots/<revision>.
  const fs::path direct = snapshots_dir / std::string(revision);
  if (is_valid_snapshot(direct)) {
    return direct.string();
  }

  // 2. Named ref under refs/<revision>.
  std::ifstream ref_file(repo_dir / "refs" / std::string(revision));
  if (ref_file.is_open()) {
    std::string sha;
    std::getline(ref_file, sha);
    sha = trim_copy(std::move(sha));
    if (!sha.empty()) {
      const fs::path cand = snapshots_dir / sha;
      if (is_valid_snapshot(cand)) {
        return cand.string();
      }
    }
  }

  // 3. Fallback when refs/main is absent: sorted valid snapshot directories.
  if (revision == "main" && fs::is_directory(snapshots_dir, ec)) {
    std::vector<fs::path> dirs;
    for (const auto &entry : fs::directory_iterator(snapshots_dir, ec)) {
      if (is_valid_snapshot(entry.path())) {
        dirs.push_back(entry.path());
      }
    }
    if (!dirs.empty()) {
      std::sort(dirs.begin(), dirs.end());
      return dirs.back().string();
    }
  }
  return {};
}

} // namespace edgeng
