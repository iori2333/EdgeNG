#include "edgeng/common/cuda_utils.h"

namespace edgeng {

Status probe_devices(std::vector<DeviceInfo> &out_devices) {
  out_devices.clear();
  int count = 0;
  EDGENG_CUDA_CHECK(cudaGetDeviceCount(&count));
  out_devices.reserve(static_cast<size_t>(count));

  for (int i = 0; i < count; ++i) {
    cudaDeviceProp prop{};
    EDGENG_CUDA_CHECK(cudaGetDeviceProperties(&prop, i));

    int mem_clock_khz = 0;
    cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, i);

    DeviceInfo info{};
    info.device_id = i;
    info.name = prop.name;
    info.compute_major = prop.major;
    info.compute_minor = prop.minor;
    info.sm_count = prop.multiProcessorCount;
    info.total_global_mem = prop.totalGlobalMem;
    info.l2_cache_bytes = static_cast<size_t>(prop.l2CacheSize);
    info.pcie_bus_id = prop.pciBusID;
    info.pcie_device_id = prop.pciDeviceID;
    info.pcie_domain_id = prop.pciDomainID;
    info.memory_bus_width_bits = prop.memoryBusWidth;
    info.memory_clock_khz = mem_clock_khz;
    out_devices.push_back(std::move(info));
  }
  return Status::ok();
}

bool can_access_peer(int src_device, int dst_device) {
  if (src_device == dst_device)
    return true;
  int can_access = 0;
  cudaError_t err =
      cudaDeviceCanAccessPeer(&can_access, src_device, dst_device);
  return (err == cudaSuccess) && (can_access != 0);
}

} // namespace edgeng
