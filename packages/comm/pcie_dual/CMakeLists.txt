add_library(edgeng_comm_pcie SHARED
  src/pcie_dual_comm.cu
)
add_library(edgeng::comm_pcie ALIAS edgeng_comm_pcie)

target_include_directories(edgeng_comm_pcie
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(edgeng_comm_pcie
  PUBLIC
    edgeng::core
    CUDA::cudart
)

target_compile_options(edgeng_comm_pcie PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
)

if(EDGENG_BUILD_BENCHMARKS)
  add_executable(bench_hw_topo benchmarks/bench_hw_topo.cu)
  target_link_libraries(bench_hw_topo PRIVATE edgeng::comm_pcie edgeng::core)
  target_compile_options(bench_hw_topo PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )
endif()
