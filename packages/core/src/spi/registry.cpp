#include "edgeng/spi/comm.h"
#include "edgeng/spi/model_runner.h"

#include <mutex>
#include <unordered_map>

namespace edgeng {

namespace {
struct CommRegistryState {
  std::mutex mu;
  std::unordered_map<std::string, CommFactoryFn> factories;
};

struct ModelRegistryState {
  std::mutex mu;
  std::unordered_map<std::string, ModelFactoryFn> factories;
};

CommRegistryState &comm_state() {
  static CommRegistryState state;
  return state;
}

ModelRegistryState &model_state() {
  static ModelRegistryState state;
  return state;
}
} // namespace

CommFactoryRegistry &CommFactoryRegistry::instance() {
  static CommFactoryRegistry reg;
  return reg;
}

void CommFactoryRegistry::register_backend(const std::string &name,
                                           CommFactoryFn factory) {
  auto &st = comm_state();
  std::lock_guard<std::mutex> lock(st.mu);
  st.factories[name] = std::move(factory);
}

Status CommFactoryRegistry::create(const std::string &name,
                                   const CommConfig &cfg,
                                   std::unique_ptr<ICommunicator> &out) const {
  CommFactoryFn fn;
  {
    auto &st = comm_state();
    std::lock_guard<std::mutex> lock(st.mu);
    auto it = st.factories.find(name);
    if (it == st.factories.end()) {
      return Status::error(-1, "Unknown comm backend: " + name);
    }
    fn = it->second;
  }
  return fn(cfg, out);
}

std::vector<std::string> CommFactoryRegistry::list_backends() const {
  auto &st = comm_state();
  std::lock_guard<std::mutex> lock(st.mu);
  std::vector<std::string> names;
  names.reserve(st.factories.size());
  for (const auto &kv : st.factories) {
    names.push_back(kv.first);
  }
  return names;
}

ModelFactoryRegistry &ModelFactoryRegistry::instance() {
  static ModelFactoryRegistry reg;
  return reg;
}

void ModelFactoryRegistry::register_model(const std::string &model_type,
                                          ModelFactoryFn factory) {
  auto &st = model_state();
  std::lock_guard<std::mutex> lock(st.mu);
  st.factories[model_type] = std::move(factory);
}

Status ModelFactoryRegistry::create(const std::string &model_type,
                                    const ModelLoadConfig &cfg,
                                    std::unique_ptr<IModelRunner> &out) const {
  ModelFactoryFn fn;
  {
    auto &st = model_state();
    std::lock_guard<std::mutex> lock(st.mu);
    auto it = st.factories.find(model_type);
    if (it == st.factories.end()) {
      return Status::error(-1, "Unknown model runner: " + model_type);
    }
    fn = it->second;
  }
  return fn(cfg, out);
}

std::vector<std::string> ModelFactoryRegistry::list_models() const {
  auto &st = model_state();
  std::lock_guard<std::mutex> lock(st.mu);
  std::vector<std::string> names;
  names.reserve(st.factories.size());
  for (const auto &kv : st.factories) {
    names.push_back(kv.first);
  }
  return names;
}

} // namespace edgeng
