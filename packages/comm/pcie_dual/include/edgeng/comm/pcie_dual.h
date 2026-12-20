#pragma once

#include <memory>

#include "edgeng/spi/comm.h"

namespace edgeng::comm {

// Creates a zero-NCCL dual-GPU communicator supporting automatic Direct P2P
// with Host-Pinned Mapped SHM fallback. Both modes are CUDA-Graph safe via
// device-side monotonic sequence counters and ping-pong slots.
Status create_pcie_dual_communicator(const CommConfig &cfg,
                                     std::unique_ptr<ICommunicator> &out);

} // namespace edgeng::comm
