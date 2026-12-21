#pragma once

#include <cstddef>
#include <cstdint>

#include "edgeng/spi/types.h"

namespace edgeng {

// Boot-time linear device memory arena enforcing zero runtime cudaMalloc.
class StaticArena {
public:
  static constexpr size_t kDefaultAlignment = 256;

  StaticArena() = default;
  ~StaticArena();

  StaticArena(const StaticArena &) = delete;
  StaticArena &operator=(const StaticArena &) = delete;

  Status init(int device_id, size_t capacity_bytes);
  void release();

  void *allocate(size_t bytes, size_t alignment = kDefaultAlignment);

  template <typename T>
  T *alloc(size_t count, size_t alignment = kDefaultAlignment) {
    return static_cast<T *>(allocate(count * sizeof(T), alignment));
  }

  void reset();

  size_t mark() const { return offset_; }
  void restore(size_t saved_mark);

  int device_id() const { return device_id_; }
  size_t capacity_bytes() const { return capacity_bytes_; }
  size_t used_bytes() const { return offset_; }
  size_t remaining_bytes() const { return capacity_bytes_ - offset_; }
  void *base_ptr() const { return base_; }

private:
  int device_id_ = -1;
  uint8_t *base_ = nullptr;
  size_t capacity_bytes_ = 0;
  size_t offset_ = 0;
};

} // namespace edgeng
