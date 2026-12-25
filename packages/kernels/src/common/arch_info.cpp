#include "edgeng/kernels/dispatch.h"

namespace edgeng::kernels {

const char *selected_arch_name(int32_t sm_arch) {
#ifdef EDGENG_KERNELS_HAS_SM120
  if (sm_arch >= 120)
    return Sm120Traits::kName;
#endif
#ifdef EDGENG_KERNELS_HAS_SM89
  if (sm_arch >= 89)
    return Sm89Traits::kName;
#endif
#ifdef EDGENG_KERNELS_HAS_SM86
  if (sm_arch >= 86)
    return Sm86Traits::kName;
#endif
  (void)sm_arch;
  return nullptr;
}

} // namespace edgeng::kernels
