add_library(edgeng_kernels_sm86 SHARED
  src/nvfp4_moe.cu
  src/int8_linear.cu
  src/gdn.cu
  src/sparse_attn.cu
  src/mhc_router_sample.cu
  src/dflash2.cu
)
add_library(edgeng::kernels_sm86 ALIAS edgeng_kernels_sm86)

target_include_directories(edgeng_kernels_sm86
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(edgeng_kernels_sm86
  PUBLIC
    edgeng::core
    CUDA::cudart
)

target_compile_options(edgeng_kernels_sm86 PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
)

if(EDGENG_BUILD_TESTS)
  add_executable(test_nvfp4_moe tests/test_nvfp4_moe.cu)
  target_link_libraries(test_nvfp4_moe PRIVATE edgeng::kernels_sm86 edgeng::core)
  target_compile_options(test_nvfp4_moe PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )
  add_test(NAME test_nvfp4_moe COMMAND test_nvfp4_moe)

  add_executable(test_int8_linear tests/test_int8_linear.cu)
  target_link_libraries(test_int8_linear PRIVATE edgeng::kernels_sm86 edgeng::core)
  target_compile_options(test_int8_linear PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )
  add_test(NAME test_int8_linear COMMAND test_int8_linear)

  add_executable(test_gdn tests/test_gdn.cu)
  target_link_libraries(test_gdn PRIVATE edgeng::kernels_sm86 edgeng::core)
  target_compile_options(test_gdn PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )
  add_test(NAME test_gdn COMMAND test_gdn)

  add_executable(test_sparse_attn tests/test_sparse_attn.cu)
  target_link_libraries(test_sparse_attn PRIVATE edgeng::kernels_sm86 edgeng::core)
  target_compile_options(test_sparse_attn PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )
  add_test(NAME test_sparse_attn COMMAND test_sparse_attn)

  add_executable(test_mhc_router_sample tests/test_mhc_router_sample.cu)
  target_link_libraries(test_mhc_router_sample PRIVATE edgeng::kernels_sm86 edgeng::core)
  target_compile_options(test_mhc_router_sample PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )
  add_test(NAME test_mhc_router_sample COMMAND test_mhc_router_sample)

  add_executable(test_dflash2 tests/test_dflash2.cu)
  target_link_libraries(test_dflash2 PRIVATE edgeng::kernels_sm86 edgeng::core)
  target_compile_options(test_dflash2 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )
  add_test(NAME test_dflash2 COMMAND test_dflash2)
endif()

if(EDGENG_BUILD_BENCHMARKS)
  add_executable(bench_nvfp4_moe benchmarks/bench_nvfp4_moe.cu)
  target_link_libraries(bench_nvfp4_moe PRIVATE edgeng::kernels_sm86 edgeng::core)
  target_compile_options(bench_nvfp4_moe PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )

  add_executable(bench_int8_linear benchmarks/bench_int8_linear.cu)
  target_link_libraries(bench_int8_linear PRIVATE edgeng::kernels_sm86 edgeng::core)
  target_compile_options(bench_int8_linear PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )

  add_executable(bench_gdn benchmarks/bench_gdn.cu)
  target_link_libraries(bench_gdn PRIVATE edgeng::kernels_sm86 edgeng::core)
  target_compile_options(bench_gdn PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )

  add_executable(bench_sparse_attn benchmarks/bench_sparse_attn.cu)
  target_link_libraries(bench_sparse_attn PRIVATE edgeng::kernels_sm86 edgeng::core)
  target_compile_options(bench_sparse_attn PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )

  add_executable(bench_mhc_router_sample benchmarks/bench_mhc_router_sample.cu)
  target_link_libraries(bench_mhc_router_sample PRIVATE edgeng::kernels_sm86 edgeng::core)
  target_compile_options(bench_mhc_router_sample PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )

  add_executable(bench_dflash2 benchmarks/bench_dflash2.cu)
  target_link_libraries(bench_dflash2 PRIVATE edgeng::kernels_sm86 edgeng::core)
  target_compile_options(bench_dflash2 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )
endif()
