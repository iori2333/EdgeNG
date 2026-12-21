add_library(edgeng_model_qwen4_moe SHARED
  src/config.cpp
  src/decode_step.cu
  src/dflash2.cu
  src/forward_layers.cu
  src/parallel_plan.cpp
  src/ple_host_table.cpp
  src/prefill.cu
  src/prefix_cache.cu
  src/qwen4_ops.cu
  src/rank_runtime.cu
  src/serving_backend.cpp
  src/vision_encoder.cu
  src/weight_loader.cu
)
add_library(edgeng::model_qwen4_moe ALIAS edgeng_model_qwen4_moe)

target_include_directories(edgeng_model_qwen4_moe
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(edgeng_model_qwen4_moe
  PUBLIC
    edgeng::core
    edgeng::kernels_sm86
    edgeng::comm_pcie
    CUDA::cudart
    CUDA::cublas
)

target_compile_options(edgeng_model_qwen4_moe PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
)

if(EDGENG_BUILD_TESTS)
  add_executable(test_qwen4_ops tests/test_qwen4_ops.cu)
  target_link_libraries(test_qwen4_ops PRIVATE edgeng::model_qwen4_moe edgeng::core)
  target_compile_options(test_qwen4_ops PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )
  add_test(NAME test_qwen4_ops COMMAND test_qwen4_ops)
endif()

if(EDGENG_BUILD_BENCHMARKS)
  add_executable(bench_qwen4_e2e benchmarks/bench_qwen4_e2e.cu)
  target_link_libraries(bench_qwen4_e2e PRIVATE edgeng::model_qwen4_moe edgeng::core)
  target_compile_options(bench_qwen4_e2e PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )
endif()
