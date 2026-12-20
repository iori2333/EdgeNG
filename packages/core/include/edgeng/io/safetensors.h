#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "edgeng/spi/types.h"

namespace edgeng {

// Lightweight self-contained JSON value tree (zero external dependencies).
struct JsonValue {
  enum class Kind : uint8_t { Null, Bool, Number, String, Array, Object };

  Kind kind = Kind::Null;
  bool bool_val = false;
  double num_val = 0.0;
  int64_t int_val = 0;
  bool is_integer = false;
  std::string str_val;
  std::vector<JsonValue> arr_val;
  std::unordered_map<std::string, JsonValue> obj_val;

  bool is_null() const { return kind == Kind::Null; }
  bool is_bool() const { return kind == Kind::Bool; }
  bool is_number() const { return kind == Kind::Number; }
  bool is_string() const { return kind == Kind::String; }
  bool is_array() const { return kind == Kind::Array; }
  bool is_object() const { return kind == Kind::Object; }

  const JsonValue *get(const std::string &key) const {
    if (kind != Kind::Object)
      return nullptr;
    auto it = obj_val.find(key);
    return (it == obj_val.end()) ? nullptr : &it->second;
  }

  int64_t as_int(int64_t fallback = 0) const {
    if (kind != Kind::Number)
      return fallback;
    return is_integer ? int_val : static_cast<int64_t>(num_val);
  }
  double as_double(double fallback = 0.0) const {
    return (kind == Kind::Number) ? num_val : fallback;
  }
  bool as_bool(bool fallback = false) const {
    return (kind == Kind::Bool) ? bool_val : fallback;
  }
  const std::string &as_string() const { return str_val; }
};

Status parse_json(const char *data, size_t len, JsonValue &out);
Status parse_json_file(const std::string &path, JsonValue &out);

// Metadata & zero-copy host pointer view for a tensor inside a safetensors
// file.
struct SafetensorInfo {
  std::string name;
  DType dtype = DType::Unknown;
  std::vector<int64_t> shape;
  size_t data_offset = 0; // Offset relative to the data section start.
  size_t nbytes = 0;
  const uint8_t *data = nullptr; // Direct mmap pointer into file.

  int64_t numel() const {
    if (shape.empty())
      return 1;
    int64_t n = 1;
    for (int64_t d : shape)
      n *= d;
    return n;
  }
};

// Zero-copy mmap reader for a single .safetensors shard.
class SafetensorsFile {
public:
  SafetensorsFile() = default;
  ~SafetensorsFile();

  SafetensorsFile(const SafetensorsFile &) = delete;
  SafetensorsFile &operator=(const SafetensorsFile &) = delete;
  SafetensorsFile(SafetensorsFile &&other) noexcept;
  SafetensorsFile &operator=(SafetensorsFile &&other) noexcept;

  Status open(const std::string &path, bool advise_sequential = true);
  void close();

  Status advise_willneed(size_t offset_from_data, size_t bytes) const;
  void advise_dontneed() const;

  bool is_open() const { return mapped_ != nullptr; }
  const std::string &path() const { return path_; }
  const std::unordered_map<std::string, SafetensorInfo> &tensors() const {
    return tensors_;
  }
  const SafetensorInfo *find(const std::string &name) const;

private:
  std::string path_;
  int fd_ = -1;
  uint8_t *mapped_ = nullptr;
  size_t file_size_ = 0;
  size_t data_base_offset_ = 0;
  std::unordered_map<std::string, SafetensorInfo> tensors_;
};

// Multi-shard Safetensors archive reader (supports both single
// model.safetensors and sharded model.safetensors.index.json directories).
class SafetensorsArchive {
public:
  SafetensorsArchive() = default;
  ~SafetensorsArchive() = default;

  SafetensorsArchive(const SafetensorsArchive &) = delete;
  SafetensorsArchive &operator=(const SafetensorsArchive &) = delete;

  Status open_dir(const std::string &model_dir);
  void close();

  const SafetensorInfo *find(const std::string &name) const;
  bool has(const std::string &name) const { return find(name) != nullptr; }
  std::vector<std::string> tensor_names() const;
  size_t num_shards() const { return shards_.size(); }
  size_t num_tensors() const { return index_.size(); }
  void advise_dontneed_all() const;
  void
  advise_dontneed_except(const std::vector<std::string> &keep_substrings) const;

private:
  std::vector<std::unique_ptr<SafetensorsFile>> shards_;
  std::unordered_map<std::string, const SafetensorInfo *> index_;
};

} // namespace edgeng
