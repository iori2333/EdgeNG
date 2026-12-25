set(_kernel_objs "")

# sm_86 baseline architecture kernel specializations (also compiled for sm_89 /
# sm_120 until dedicated sm89 / sm120 specializations override them).
edgeng_filter_cuda_archs(_sm86_archs "86;89;120")
if(_sm86_archs)
  add_library(edgeng_kernels_sm86_obj OBJECT
    src/arch/sm86/int8_linear.cu
    src/arch/sm86/nvfp4_linear.cu
    src/arch/sm86/nvfp4_moe.cu
    src/arch/sm86/gdn.cu
    src/arch/sm86/paged_attn.cu
    src/arch/sm86/router.cu
  )
  target_include_directories(edgeng_kernels_sm86_obj
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/arch/sm86
  )
  target_link_libraries(edgeng_kernels_sm86_obj
    PRIVATE
      edgeng::core
      CUDA::cudart
  )
  target_compile_options(edgeng_kernels_sm86_obj PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
  )
  edgeng_set_target_cuda_archs(edgeng_kernels_sm86_obj ${_sm86_archs})
  list(APPEND _kernel_objs $<TARGET_OBJECTS:edgeng_kernels_sm86_obj>)
  set(_has_sm86 ON)
endif()

add_library(edgeng_kernels
  src/common/arch_info.cpp
  src/common/sampling.cu
  ${_kernel_objs}
)
add_library(edgeng::kernels ALIAS edgeng_kernels)
if(_has_sm86)
  target_compile_definitions(edgeng_kernels PUBLIC EDGENG_KERNELS_HAS_SM86=1)
endif()

target_include_directories(edgeng_kernels
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(edgeng_kernels
  PUBLIC
    edgeng::core
    CUDA::cudart
)

target_compile_options(edgeng_kernels PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
)
edgeng_set_target_cuda_archs(edgeng_kernels)

if(EDGENG_BUILD_TESTS)
  foreach(_t IN ITEMS test_linear test_nvfp4_linear test_nvfp4_moe test_gdn test_paged_attn test_router_sample)
    add_executable(${_t} tests/${_t}.cu)
    target_link_libraries(${_t} PRIVATE edgeng::kernels edgeng::core)
    target_compile_options(${_t} PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
    )
    edgeng_set_target_cuda_archs(${_t})
    add_test(NAME ${_t} COMMAND ${_t})
  endforeach()
  if(_has_sm86)
    target_include_directories(test_nvfp4_moe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  endif()
endif()

if(EDGENG_BUILD_BENCHMARKS)
  foreach(_b IN ITEMS bench_linear bench_nvfp4_linear bench_nvfp4_moe bench_gdn bench_paged_attn bench_router_sample)
    add_executable(${_b} benchmarks/${_b}.cu)
    target_link_libraries(${_b} PRIVATE edgeng::kernels edgeng::core)
    target_compile_options(${_b} PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
    )
    edgeng_set_target_cuda_archs(${_b})
  endforeach()
endif()
