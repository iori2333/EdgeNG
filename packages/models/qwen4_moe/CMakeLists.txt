set(_q4_arch_objs "")

# sm_86 baseline Qwen4-specific kernel specializations (compiled for sm_86 /
# sm_89 / sm_120 until dedicated sm89 / sm120 specializations override them).
edgeng_filter_cuda_archs(_q4_sm86_archs "86;89;120")
if(_q4_sm86_archs)
  add_library(edgeng_model_qwen4_sm86_obj OBJECT
    src/arch/sm86/dflash2_ops.cu
    src/arch/sm86/int4_lm_head.cu
    src/arch/sm86/mhc.cu
    src/arch/sm86/qwen4_quant_ops.cu
    src/arch/sm86/sparse_attn.cu
  )
  target_include_directories(edgeng_model_qwen4_sm86_obj
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/arch/sm86
  )
  target_link_libraries(edgeng_model_qwen4_sm86_obj
    PRIVATE
      edgeng::core
      edgeng::kernels
      CUDA::cudart
  )
  target_compile_options(edgeng_model_qwen4_sm86_obj PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
  )
  edgeng_set_target_cuda_archs(edgeng_model_qwen4_sm86_obj ${_q4_sm86_archs})
  list(APPEND _q4_arch_objs $<TARGET_OBJECTS:edgeng_model_qwen4_sm86_obj>)
  set(_q4_has_sm86 ON)
endif()

include(${CMAKE_CURRENT_SOURCE_DIR}/../qwen3_5/vision.cmake)

add_library(edgeng_model_qwen4_moe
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
  src/weight_loader.cu
  ${_q4_arch_objs}
)
add_library(edgeng::model_qwen4_moe ALIAS edgeng_model_qwen4_moe)
if(_q4_has_sm86)
  target_compile_definitions(edgeng_model_qwen4_moe PUBLIC EDGENG_QWEN4_HAS_SM86=1)
endif()

target_include_directories(edgeng_model_qwen4_moe
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(edgeng_model_qwen4_moe
  PUBLIC
    edgeng::core
    edgeng::kernels
    edgeng::comm_pcie
    edgeng::qwen_vision
    CUDA::cudart
    CUDA::cublas
)

target_compile_options(edgeng_model_qwen4_moe PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
)
edgeng_set_target_cuda_archs(edgeng_model_qwen4_moe)

if(EDGENG_BUILD_TESTS)
  foreach(_t IN ITEMS test_qwen4_ops test_qwen4_mhc test_sparse_attn test_dflash2)
    add_executable(${_t} tests/${_t}.cu)
    target_link_libraries(${_t} PRIVATE edgeng::model_qwen4_moe edgeng::core)
    target_compile_options(${_t} PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
    )
    edgeng_set_target_cuda_archs(${_t})
    add_test(NAME ${_t} COMMAND ${_t})
  endforeach()
endif()

if(EDGENG_BUILD_BENCHMARKS)
  foreach(_b IN ITEMS bench_qwen4_e2e bench_sparse_attn bench_dflash2)
    add_executable(${_b} benchmarks/${_b}.cu)
    target_link_libraries(${_b} PRIVATE edgeng::model_qwen4_moe edgeng::core)
    target_compile_options(${_b} PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
    )
    edgeng_set_target_cuda_archs(${_b})
  endforeach()
endif()
