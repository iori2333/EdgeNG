#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace edgeng {

enum class DType : uint8_t {
  Unknown = 0,
  FP32,
  FP16,
  BF16,
  FP8_E4M3,
  INT8,
  UINT8,
  NVFP4,
  INT32,
  INT64,
};

inline constexpr size_t dtype_element_bytes(DType dt) {
  switch (dt) {
  case DType::FP32:
  case DType::INT32:
    return 4;
  case DType::FP16:
  case DType::BF16:
    return 2;
  case DType::FP8_E4M3:
  case DType::INT8:
  case DType::UINT8:
    return 1;
  case DType::INT64:
    return 8;
  default:
    return 0; // Packed formats (e.g. NVFP4) use explicit byte strides.
  }
}

inline constexpr const char *dtype_name(DType dt) {
  switch (dt) {
  case DType::FP32:
    return "fp32";
  case DType::FP16:
    return "fp16";
  case DType::BF16:
    return "bf16";
  case DType::FP8_E4M3:
    return "fp8_e4m3";
  case DType::INT8:
    return "int8";
  case DType::UINT8:
    return "uint8";
  case DType::NVFP4:
    return "nvfp4";
  case DType::INT32:
    return "int32";
  case DType::INT64:
    return "int64";
  default:
    return "unknown";
  }
}

enum class ErrorCode : int32_t {
  Ok = 0,
  InvalidArgument = -1,
  OutOfMemory = -2,
  IoError = -3,
  CudaError = -4,
  Unsupported = -5,
  Internal = -6,
};

struct Status {
  int code = 0;
  std::string message;

  static Status ok() { return Status{0, {}}; }
  static Status error(int c, std::string msg) {
    return Status{c == 0 ? -1 : c, std::move(msg)};
  }
  static Status error(ErrorCode ec, std::string msg) {
    return error(static_cast<int>(ec), std::move(msg));
  }
  static Status invalid_arg(std::string msg) {
    return error(ErrorCode::InvalidArgument, std::move(msg));
  }
  static Status oom(std::string msg) {
    return error(ErrorCode::OutOfMemory, std::move(msg));
  }
  static Status io_error(std::string msg) {
    return error(ErrorCode::IoError, std::move(msg));
  }
  static Status unsupported(std::string msg) {
    return error(ErrorCode::Unsupported, std::move(msg));
  }
  static Status internal(std::string msg) {
    return error(ErrorCode::Internal, std::move(msg));
  }

  bool is_ok() const { return code == 0; }
  explicit operator bool() const { return is_ok(); }
};

#define EDGENG_TRY(expr)                                                       \
  do {                                                                         \
    ::edgeng::Status edgeng_st__ = (expr);                                     \
    if (!edgeng_st__.is_ok()) {                                                \
      return edgeng_st__;                                                      \
    }                                                                          \
  } while (0)

struct DeviceInfo {
  int device_id = -1;
  std::string name;
  int compute_major = 0;
  int compute_minor = 0;
  int sm_count = 0;
  size_t total_global_mem = 0;
  size_t l2_cache_bytes = 0;
  int pcie_bus_id = 0;
  int pcie_device_id = 0;
  int pcie_domain_id = 0;
  int memory_bus_width_bits = 0;
  int memory_clock_khz = 0;

  int sm_arch() const { return compute_major * 10 + compute_minor; }
  double theoretical_bandwidth_gbs() const {
    // DDR/GDDR6X effective rate is 2x memory clock (or higher for PAM4); this
    // gives the standard CUDA reported baseline for rough comparison.
    return 2.0 * static_cast<double>(memory_clock_khz) * 1e3 *
           (static_cast<double>(memory_bus_width_bits) / 8.0) / 1e9;
  }
};

struct TensorView {
  void *data = nullptr;
  DType dtype = DType::Unknown;
  int32_t ndim = 0;
  std::array<int64_t, 4> shape = {0, 0, 0, 0};
  std::array<int64_t, 4> stride = {0, 0, 0, 0};
  int32_t device_id = -1; // -1 denotes host memory.

  int64_t numel() const {
    if (ndim <= 0)
      return 0;
    int64_t n = 1;
    for (int32_t i = 0; i < ndim; ++i)
      n *= shape[static_cast<size_t>(i)];
    return n;
  }
};

enum class WeightLayout : uint8_t {
  RawRowMajor = 0,
  RepackedArchSpecific = 1,
};

struct NVFP4WeightView {
  uint32_t *qdata = nullptr;       // Packed FP4 E2M1 weights (8 elems/uint32).
  uint8_t *block_scales = nullptr; // Per-16 FP8 E4M3 scales.
  float global_scale = 1.0f;       // Per-tensor FP32 global scale.
  int32_t rows = 0;                // Output dimension N.
  int32_t cols = 0;                // Reduction dimension K (multiple of 16).
  WeightLayout layout = WeightLayout::RawRowMajor;
};

struct ImageInput {
  uint64_t image_hash = 0;
  std::array<int32_t, 3> grid_thw = {1, 0, 0};
  int32_t token_offset = 0;
  int32_t num_tokens = 0;
  const uint16_t *pixels_bf16 = nullptr; // Host pointer (non-owning view).
  size_t num_pixel_elems = 0;
};

enum class StepKind : uint8_t {
  Prefill = 0,
  DecodeVerify = 1,
  MtpDraft = 2,
};

struct StepPlan {
  uint64_t step_id = 0;
  StepKind kind = StepKind::DecodeVerify;
  int32_t num_seqs = 0;
  int32_t total_tokens = 0;
  int32_t mtp_steps = 0;
  bool use_cuda_graph = false;
};

} // namespace edgeng
