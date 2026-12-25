# Qwen3.5 Dense model package (L3: architecture-agnostic templated engine).
# All quantized / SM-specific operators come from `edgeng::kernels` (L4).

include(${CMAKE_CURRENT_SOURCE_DIR}/vision.cmake)

add_library(edgeng_model_qwen3_5
  src/config.cpp
  src/parallel_plan.cpp
  src/prefix_cache.cu
  src/qwen3_5_ops.cu
  src/weight_loader.cu
  src/forward_layers.cu
  src/prefill.cu
  src/decode_step.cu
  src/rank_runtime.cu
  src/serving_backend.cpp
)
add_library(edgeng::model_qwen3_5 ALIAS edgeng_model_qwen3_5)

target_include_directories(edgeng_model_qwen3_5
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(edgeng_model_qwen3_5
  PUBLIC
    edgeng::core
    edgeng::kernels
    edgeng::qwen_vision
    CUDA::cudart
  PRIVATE
    CUDA::cublas
)
if(TARGET edgeng::comm_pcie)
  target_link_libraries(edgeng_model_qwen3_5 PUBLIC edgeng::comm_pcie)
  target_compile_definitions(edgeng_model_qwen3_5 PRIVATE EDGENG_HAS_COMM_PCIE=1)
endif()

target_compile_options(edgeng_model_qwen3_5 PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
)
edgeng_set_target_cuda_archs(edgeng_model_qwen3_5)

if(EDGENG_BUILD_TESTS)
  add_executable(test_qwen3_5_ops tests/test_qwen3_5_ops.cu)
  target_link_libraries(test_qwen3_5_ops PRIVATE edgeng::model_qwen3_5 edgeng::core)
  target_compile_options(test_qwen3_5_ops PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )
  edgeng_set_target_cuda_archs(test_qwen3_5_ops)
  add_test(NAME test_qwen3_5_ops COMMAND test_qwen3_5_ops)
endif()

if(EDGENG_BUILD_BENCHMARKS)
  add_executable(bench_qwen3_5_e2e benchmarks/bench_qwen3_5_e2e.cu)
  target_link_libraries(bench_qwen3_5_e2e PRIVATE edgeng::model_qwen3_5 edgeng::core)
  if(TARGET edgeng::comm_pcie)
    target_link_libraries(bench_qwen3_5_e2e PRIVATE edgeng::comm_pcie)
  endif()
  target_compile_options(bench_qwen3_5_e2e PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )
  edgeng_set_target_cuda_archs(bench_qwen3_5_e2e)
endif()
