add_library(edgeng_core
  src/common/cuda_utils.cu
  src/io/safetensors.cpp
  src/memory/arena.cu
  src/memory/state_pool.cu
  src/spi/parallel.cpp
  src/spi/registry.cpp
  src/runtime/async_serving_engine.cpp
  src/runtime/graph_pool.cu
  src/runtime/scheduler.cpp
  src/runtime/worker_group.cpp
)
add_library(edgeng::core ALIAS edgeng_core)

target_include_directories(edgeng_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(edgeng_core
  PUBLIC
    CUDA::cudart
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

target_compile_options(edgeng_core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
)
edgeng_set_target_cuda_archs(edgeng_core)

if(EDGENG_BUILD_TESTS)
  add_executable(test_core tests/test_core.cu)
  target_link_libraries(test_core PRIVATE edgeng::core)
  edgeng_set_target_cuda_archs(test_core)
  add_test(NAME test_core COMMAND test_core)
endif()
