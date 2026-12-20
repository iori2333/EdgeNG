#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "edgeng/spi/comm.h"
#include "edgeng/spi/types.h"

namespace edgeng {

class StaticArena;

struct MemoryFootprint {
  size_t weight_bytes = 0;
  size_t scratch_bytes = 0;
  size_t kv_bytes_per_token = 0;
  size_t recurrent_bytes_per_seq = 0;
};

struct ModelLoadConfig {
  std::string model_dir;
  int world_size = 1;
  int max_batch_size = 16;
  int max_prefill_chunk = 512;
  int max_mtp_steps = 8;
};

// Model specialization SPI implemented by packages/models/<model>/.
class IModelRunner {
public:
  virtual ~IModelRunner() = default;

  virtual std::string model_type() const = 0;
  virtual MemoryFootprint estimate_memory(int rank,
                                          const ModelLoadConfig &cfg) const = 0;
  virtual Status load_weights(int rank, const ModelLoadConfig &cfg,
                              StaticArena &weight_arena) = 0;
  virtual Status bind_runtime(int rank, StaticArena &scratch_arena,
                              ICommunicator &comm) = 0;
  virtual Status forward_step(int rank, const StepPlan &plan,
                              cudaStream_t stream) = 0;
};

using ModelFactoryFn = std::function<Status(const ModelLoadConfig &,
                                            std::unique_ptr<IModelRunner> &)>;

class ModelFactoryRegistry {
public:
  static ModelFactoryRegistry &instance();

  void register_model(const std::string &model_type, ModelFactoryFn factory);
  Status create(const std::string &model_type, const ModelLoadConfig &cfg,
                std::unique_ptr<IModelRunner> &out) const;
  std::vector<std::string> list_models() const;

private:
  ModelFactoryRegistry() = default;
};

} // namespace edgeng
