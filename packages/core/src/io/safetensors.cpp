#include "edgeng/io/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace edgeng {

namespace {

class JsonParser {
public:
  JsonParser(const char *data, size_t len) : data_(data), len_(len) {}

  Status parse(JsonValue &out) {
    skip_ws();
    auto st = parse_value(out);
    if (!st.is_ok())
      return st;
    skip_ws();
    if (pos_ != len_) {
      return Status::error(-1, "Unexpected trailing characters in JSON");
    }
    return Status::ok();
  }

private:
  void skip_ws() {
    while (pos_ < len_ &&
           std::isspace(static_cast<unsigned char>(data_[pos_]))) {
      ++pos_;
    }
  }

  Status parse_value(JsonValue &out) {
    skip_ws();
    if (pos_ >= len_) {
      return Status::error(-1, "Unexpected end of JSON input");
    }
    const char c = data_[pos_];
    if (c == '{')
      return parse_object(out);
    if (c == '[')
      return parse_array(out);
    if (c == '"') {
      out = JsonValue{};
      out.kind = JsonValue::Kind::String;
      return parse_string(out.str_val);
    }
    if (c == 't' && pos_ + 4 <= len_ &&
        std::memcmp(data_ + pos_, "true", 4) == 0) {
      pos_ += 4;
      out = JsonValue{};
      out.kind = JsonValue::Kind::Bool;
      out.bool_val = true;
      return Status::ok();
    }
    if (c == 'f' && pos_ + 5 <= len_ &&
        std::memcmp(data_ + pos_, "false", 5) == 0) {
      pos_ += 5;
      out = JsonValue{};
      out.kind = JsonValue::Kind::Bool;
      out.bool_val = false;
      return Status::ok();
    }
    if (c == 'n' && pos_ + 4 <= len_ &&
        std::memcmp(data_ + pos_, "null", 4) == 0) {
      pos_ += 4;
      out = JsonValue{};
      out.kind = JsonValue::Kind::Null;
      return Status::ok();
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      return parse_number(out);
    }
    return Status::error(-1, std::string("Unexpected JSON token: ") + c);
  }

  Status parse_string(std::string &out) {
    if (pos_ >= len_ || data_[pos_] != '"') {
      return Status::error(-1, "Expected '\"' in JSON string");
    }
    ++pos_;
    out.clear();
    while (pos_ < len_) {
      const char c = data_[pos_++];
      if (c == '"') {
        return Status::ok();
      }
      if (c == '\\') {
        if (pos_ >= len_)
          return Status::error(-1, "Unterminated escape in JSON string");
        const char e = data_[pos_++];
        switch (e) {
        case '"':
        case '\\':
        case '/':
          out.push_back(e);
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          if (pos_ + 4 > len_)
            return Status::error(-1, "Incomplete \\uXXXX escape in JSON");
          unsigned cp = 0;
          for (int i = 0; i < 4; ++i) {
            const char h = data_[pos_++];
            cp <<= 4;
            if (h >= '0' && h <= '9')
              cp |= static_cast<unsigned>(h - '0');
            else if (h >= 'a' && h <= 'f')
              cp |= static_cast<unsigned>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F')
              cp |= static_cast<unsigned>(h - 'A' + 10);
            else
              return Status::error(-1, "Invalid hex digit in \\uXXXX escape");
          }
          if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
          } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
          } else {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
          }
          break;
        }
        default:
          return Status::error(-1, "Unsupported escape sequence in JSON");
        }
      } else {
        out.push_back(c);
      }
    }
    return Status::error(-1, "Unterminated JSON string");
  }

  Status parse_number(JsonValue &out) {
    const size_t start = pos_;
    bool is_float = false;
    if (data_[pos_] == '-')
      ++pos_;
    while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(data_[pos_])))
      ++pos_;
    if (pos_ < len_ && data_[pos_] == '.') {
      is_float = true;
      ++pos_;
      while (pos_ < len_ &&
             std::isdigit(static_cast<unsigned char>(data_[pos_])))
        ++pos_;
    }
    if (pos_ < len_ && (data_[pos_] == 'e' || data_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < len_ && (data_[pos_] == '+' || data_[pos_] == '-'))
        ++pos_;
      while (pos_ < len_ &&
             std::isdigit(static_cast<unsigned char>(data_[pos_])))
        ++pos_;
    }
    std::string tok(data_ + start, pos_ - start);
    out = JsonValue{};
    out.kind = JsonValue::Kind::Number;
    char *endp = nullptr;
    if (!is_float) {
      errno = 0;
      long long iv = std::strtoll(tok.c_str(), &endp, 10);
      if (errno == 0 && endp == tok.c_str() + tok.size()) {
        out.is_integer = true;
        out.int_val = static_cast<int64_t>(iv);
        out.num_val = static_cast<double>(iv);
        return Status::ok();
      }
    }
    errno = 0;
    double dv = std::strtod(tok.c_str(), &endp);
    if (endp != tok.c_str() + tok.size()) {
      return Status::error(-1, "Failed to parse JSON number: " + tok);
    }
    out.is_integer = false;
    out.num_val = dv;
    out.int_val = static_cast<int64_t>(dv);
    return Status::ok();
  }

  Status parse_array(JsonValue &out) {
    ++pos_; // skip '['
    out = JsonValue{};
    out.kind = JsonValue::Kind::Array;
    skip_ws();
    if (pos_ < len_ && data_[pos_] == ']') {
      ++pos_;
      return Status::ok();
    }
    while (pos_ < len_) {
      JsonValue elem;
      auto st = parse_value(elem);
      if (!st.is_ok())
        return st;
      out.arr_val.push_back(std::move(elem));
      skip_ws();
      if (pos_ < len_ && data_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (pos_ < len_ && data_[pos_] == ']') {
        ++pos_;
        return Status::ok();
      }
      return Status::error(-1, "Expected ',' or ']' in JSON array");
    }
    return Status::error(-1, "Unterminated JSON array");
  }

  Status parse_object(JsonValue &out) {
    ++pos_; // skip '{'
    out = JsonValue{};
    out.kind = JsonValue::Kind::Object;
    skip_ws();
    if (pos_ < len_ && data_[pos_] == '}') {
      ++pos_;
      return Status::ok();
    }
    while (pos_ < len_) {
      skip_ws();
      std::string key;
      auto st = parse_string(key);
      if (!st.is_ok())
        return st;
      skip_ws();
      if (pos_ >= len_ || data_[pos_] != ':') {
        return Status::error(-1, "Expected ':' in JSON object");
      }
      ++pos_;
      JsonValue val;
      st = parse_value(val);
      if (!st.is_ok())
        return st;
      out.obj_val.emplace(std::move(key), std::move(val));
      skip_ws();
      if (pos_ < len_ && data_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (pos_ < len_ && data_[pos_] == '}') {
        ++pos_;
        return Status::ok();
      }
      return Status::error(-1, "Expected ',' or '}' in JSON object");
    }
    return Status::error(-1, "Unterminated JSON object");
  }

  const char *data_ = nullptr;
  size_t len_ = 0;
  size_t pos_ = 0;
};

DType parse_safetensor_dtype(const std::string &s) {
  if (s == "F32")
    return DType::FP32;
  if (s == "F16")
    return DType::FP16;
  if (s == "BF16")
    return DType::BF16;
  if (s == "F8_E4M3")
    return DType::FP8_E4M3;
  if (s == "I8")
    return DType::INT8;
  if (s == "U8")
    return DType::UINT8;
  if (s == "I32")
    return DType::INT32;
  if (s == "I64")
    return DType::INT64;
  return DType::Unknown;
}

} // namespace

Status parse_json(const char *data, size_t len, JsonValue &out) {
  JsonParser parser(data, len);
  return parser.parse(out);
}

Status parse_json_file(const std::string &path, JsonValue &out) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    return Status::error(-1, "Failed to open JSON file: " + path);
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  const std::string content = oss.str();
  return parse_json(content.data(), content.size(), out);
}

SafetensorsFile::~SafetensorsFile() { close(); }

SafetensorsFile::SafetensorsFile(SafetensorsFile &&other) noexcept
    : path_(std::move(other.path_)), fd_(other.fd_), mapped_(other.mapped_),
      file_size_(other.file_size_), data_base_offset_(other.data_base_offset_),
      tensors_(std::move(other.tensors_)) {
  other.fd_ = -1;
  other.mapped_ = nullptr;
  other.file_size_ = 0;
  other.data_base_offset_ = 0;
}

SafetensorsFile &SafetensorsFile::operator=(SafetensorsFile &&other) noexcept {
  if (this != &other) {
    close();
    path_ = std::move(other.path_);
    fd_ = other.fd_;
    mapped_ = other.mapped_;
    file_size_ = other.file_size_;
    data_base_offset_ = other.data_base_offset_;
    tensors_ = std::move(other.tensors_);
    other.fd_ = -1;
    other.mapped_ = nullptr;
    other.file_size_ = 0;
    other.data_base_offset_ = 0;
  }
  return *this;
}

void SafetensorsFile::close() {
  tensors_.clear();
  if (mapped_ != nullptr) {
    ::munmap(mapped_, file_size_);
    mapped_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  file_size_ = 0;
  data_base_offset_ = 0;
}

Status SafetensorsFile::open(const std::string &path, bool advise_sequential) {
  close();
  path_ = path;
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) {
    return Status::error(-1, "Failed to open safetensors file: " + path);
  }

  struct stat st_buf{};
  if (::fstat(fd_, &st_buf) != 0) {
    close();
    return Status::error(-1, "fstat failed on safetensors file: " + path);
  }
  file_size_ = static_cast<size_t>(st_buf.st_size);
  if (file_size_ < 8) {
    close();
    return Status::error(-1, "Safetensors file too small: " + path);
  }

  void *ptr = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (ptr == MAP_FAILED) {
    close();
    return Status::error(-1, "mmap failed on safetensors file: " + path);
  }
  mapped_ = static_cast<uint8_t *>(ptr);
  if (advise_sequential) {
    ::madvise(mapped_, file_size_, MADV_SEQUENTIAL);
  }

  uint64_t header_len = 0;
  std::memcpy(&header_len, mapped_, sizeof(uint64_t));
  if (8ULL + header_len > file_size_) {
    close();
    return Status::error(-1, "Corrupt safetensors header length in " + path);
  }
  data_base_offset_ = 8ULL + static_cast<size_t>(header_len);

  JsonValue root;
  auto pst = parse_json(reinterpret_cast<const char *>(mapped_ + 8),
                        static_cast<size_t>(header_len), root);
  if (!pst.is_ok() || !root.is_object()) {
    close();
    return Status::error(-1, "Failed to parse safetensors JSON header in " +
                                 path + ": " + pst.message);
  }

  for (const auto &kv : root.obj_val) {
    if (kv.first == "__metadata__")
      continue;
    const JsonValue &entry = kv.second;
    if (!entry.is_object())
      continue;
    const JsonValue *dt_v = entry.get("dtype");
    const JsonValue *sh_v = entry.get("shape");
    const JsonValue *off_v = entry.get("data_offsets");
    if (!dt_v || !sh_v || !off_v || !dt_v->is_string() || !sh_v->is_array() ||
        !off_v->is_array() || off_v->arr_val.size() != 2) {
      close();
      return Status::error(-1, "Malformed tensor metadata for " + kv.first);
    }

    const size_t begin = static_cast<size_t>(off_v->arr_val[0].as_int(0));
    const size_t end = static_cast<size_t>(off_v->arr_val[1].as_int(0));
    if (end < begin || data_base_offset_ + end > file_size_) {
      close();
      return Status::error(-1, "Tensor offset out of bounds for " + kv.first);
    }

    SafetensorInfo info{};
    info.name = kv.first;
    info.dtype = parse_safetensor_dtype(dt_v->as_string());
    info.shape.reserve(sh_v->arr_val.size());
    for (const auto &dim : sh_v->arr_val) {
      info.shape.push_back(dim.as_int(0));
    }
    info.data_offset = begin;
    info.nbytes = end - begin;
    info.data = mapped_ + data_base_offset_ + begin;
    tensors_.emplace(kv.first, std::move(info));
  }

  return Status::ok();
}

Status SafetensorsFile::advise_willneed(size_t offset_from_data,
                                        size_t bytes) const {
  if (!mapped_)
    return Status::error(-1, "SafetensorsFile not open");
  const size_t page_size = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
  const size_t raw_start = data_base_offset_ + offset_from_data;
  if (raw_start >= file_size_)
    return Status::ok();
  const size_t aligned_start = (raw_start / page_size) * page_size;
  const size_t raw_end = std::min(file_size_, raw_start + bytes);
  if (raw_end <= aligned_start)
    return Status::ok();
  ::madvise(mapped_ + aligned_start, raw_end - aligned_start, MADV_WILLNEED);
  return Status::ok();
}

void SafetensorsFile::advise_dontneed() const {
  if (mapped_ && file_size_ > 0) {
    ::madvise(mapped_, file_size_, MADV_DONTNEED);
  }
  if (fd_ >= 0) {
    ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
  }
}

const SafetensorInfo *SafetensorsFile::find(const std::string &name) const {
  auto it = tensors_.find(name);
  return (it == tensors_.end()) ? nullptr : &it->second;
}

void SafetensorsArchive::close() {
  index_.clear();
  shards_.clear();
}

Status SafetensorsArchive::open_dir(const std::string &model_dir) {
  close();
  namespace fs = std::filesystem;
  const fs::path root(model_dir);
  const fs::path index_path = root / "model.safetensors.index.json";

  std::vector<fs::path> shard_paths;
  if (fs::exists(index_path)) {
    JsonValue idx_json;
    auto st = parse_json_file(index_path.string(), idx_json);
    if (!st.is_ok())
      return st;
    const JsonValue *wmap = idx_json.get("weight_map");
    if (!wmap || !wmap->is_object()) {
      return Status::error(-1, "Missing weight_map in " + index_path.string());
    }
    std::vector<std::string> unique_files;
    for (const auto &kv : wmap->obj_val) {
      if (kv.second.is_string()) {
        unique_files.push_back(kv.second.as_string());
      }
    }
    std::sort(unique_files.begin(), unique_files.end());
    unique_files.erase(std::unique(unique_files.begin(), unique_files.end()),
                       unique_files.end());
    for (const auto &rel : unique_files) {
      shard_paths.push_back(root / rel);
    }
  } else if (fs::exists(root / "model.safetensors")) {
    shard_paths.push_back(root / "model.safetensors");
  } else {
    for (const auto &entry : fs::directory_iterator(root)) {
      if (entry.is_regular_file() &&
          entry.path().extension() == ".safetensors") {
        shard_paths.push_back(entry.path());
      }
    }
    std::sort(shard_paths.begin(), shard_paths.end());
  }

  if (shard_paths.empty()) {
    return Status::error(-1, "No .safetensors files found in " + model_dir);
  }

  shards_.reserve(shard_paths.size());
  for (const auto &sp : shard_paths) {
    auto f = std::make_unique<SafetensorsFile>();
    auto st = f->open(sp.string(), true);
    if (!st.is_ok()) {
      close();
      return st;
    }
    for (const auto &kv : f->tensors()) {
      index_[kv.first] = &kv.second;
    }
    shards_.push_back(std::move(f));
  }
  return Status::ok();
}

const SafetensorInfo *SafetensorsArchive::find(const std::string &name) const {
  auto it = index_.find(name);
  return (it == index_.end()) ? nullptr : it->second;
}

std::vector<std::string> SafetensorsArchive::tensor_names() const {
  std::vector<std::string> names;
  names.reserve(index_.size());
  for (const auto &kv : index_) {
    names.push_back(kv.first);
  }
  std::sort(names.begin(), names.end());
  return names;
}

void SafetensorsArchive::advise_dontneed_all() const {
  for (const auto &sh : shards_) {
    if (sh)
      sh->advise_dontneed();
  }
}

void SafetensorsArchive::advise_dontneed_except(
    const std::vector<std::string> &keep_substrings) const {
  for (const auto &sh : shards_) {
    if (!sh)
      continue;
    bool keep = false;
    for (const auto &kv : sh->tensors()) {
      for (const auto &sub : keep_substrings) {
        if (!sub.empty() && kv.first.find(sub) != std::string::npos) {
          keep = true;
          break;
        }
      }
      if (keep)
        break;
    }
    if (!keep)
      sh->advise_dontneed();
  }
}

} // namespace edgeng
