# Unified L3 models library (`edgeng_models`) auto-discovering all model
# implementations under `packages/models/<model>/`.
#
# Architecture compatibility:
#   - By default, a model is assumed architecture-agnostic and compiled for all
#     requested `EDGENG_CUDA_ARCHS`.
#   - A model with hard SM restrictions may provide `<model>/arch.cmake` setting
#     `EDGENG_MODEL_ARCHS_<model>` (e.g. `"86;89"` or `"120"`). Models whose
#     supported SM set does not intersect `EDGENG_CUDA_ARCHS` are cleanly
#     skipped; strict subsets in multi-SM fatbins compile in a scoped OBJECT
#     library with their supported subset of `CUDA_ARCHITECTURES`.
#   - Per-SM model specializations (`src/arch/<sm>/`) are filtered automatically
#     against each model's active SMs and define `EDGENG_MODEL_<UPPER>_HAS_<SM>`.

file(GLOB _model_entries CONFIGURE_DEPENDS LIST_DIRECTORIES true
  "${CMAKE_CURRENT_SOURCE_DIR}/*"
)
list(SORT _model_entries)

set(_active_models "")
set(_model_srcs "")
set(_model_pub_inc "")
set(_model_defs "")
set(_model_arch_objs "")
set(_subset_obj_targets "")
set(_sm86_obj_targets "")

set(_req_archs_sorted ${EDGENG_CUDA_ARCHS})
list(REMOVE_DUPLICATES _req_archs_sorted)
list(SORT _req_archs_sorted)

foreach(_mdir IN LISTS _model_entries)
  if(NOT IS_DIRECTORY "${_mdir}/src")
    continue()
  endif()
  get_filename_component(_m "${_mdir}" NAME)

  # Optional per-model SM restriction file (`<model>/arch.cmake`).
  if(EXISTS "${_mdir}/arch.cmake")
    include("${_mdir}/arch.cmake")
  endif()

  if(DEFINED EDGENG_MODEL_ARCHS_${_m})
    edgeng_filter_cuda_archs(_m_archs "${EDGENG_MODEL_ARCHS_${_m}}")
    list(SORT _m_archs)
  else()
    set(_m_archs "${_req_archs_sorted}")
  endif()

  if(NOT _m_archs)
    message(STATUS "Skipping model '${_m}' (unsupported on EDGENG_CUDA_ARCHS=${EDGENG_CUDA_ARCHS})")
    continue()
  endif()

  list(APPEND _active_models "${_m}")
  if(IS_DIRECTORY "${_mdir}/include")
    list(APPEND _model_pub_inc "${_mdir}/include")
  endif()

  file(GLOB _m_srcs CONFIGURE_DEPENDS
    "${_mdir}/src/*.cpp"
    "${_mdir}/src/*.cu"
  )
  list(SORT _m_srcs)

  if(_m_archs STREQUAL _req_archs_sorted)
    list(APPEND _model_srcs ${_m_srcs})
  else()
    # Multi-SM fatbin where this model only supports a strict subset of SMs.
    set(_m_obj "edgeng_model_${_m}_obj")
    add_library(${_m_obj} OBJECT ${_m_srcs})
    list(APPEND _subset_obj_targets "${_m_obj}")
    set(_subset_obj_archs_${_m_obj} "${_m_archs}")
    list(APPEND _model_arch_objs $<TARGET_OBJECTS:${_m_obj}>)
  endif()

  if(IS_DIRECTORY "${_mdir}/src/arch/sm86")
    # Intersect this model's active SMs with sm86-compatible baseline archs.
    set(_m_sm86_archs "")
    foreach(_a IN LISTS _m_archs)
      if(_a STREQUAL "86" OR _a STREQUAL "89" OR _a STREQUAL "120")
        list(APPEND _m_sm86_archs "${_a}")
      endif()
    endforeach()
    if(_m_sm86_archs)
      file(GLOB _m_sm86_srcs CONFIGURE_DEPENDS
        "${_mdir}/src/arch/sm86/*.cpp"
        "${_mdir}/src/arch/sm86/*.cu"
      )
      list(SORT _m_sm86_srcs)
      set(_sm86_obj "edgeng_model_${_m}_sm86_obj")
      add_library(${_sm86_obj} OBJECT ${_m_sm86_srcs})
      list(APPEND _sm86_obj_targets "${_sm86_obj}")
      set(_sm86_obj_archs_${_sm86_obj} "${_m_sm86_archs}")
      list(APPEND _model_arch_objs $<TARGET_OBJECTS:${_sm86_obj}>)
      string(TOUPPER "${_m}" _m_upper)
      list(APPEND _model_defs "EDGENG_MODEL_${_m_upper}_HAS_SM86=1")
    endif()
  endif()
endforeach()

# Configure any subset-SM model OBJECT libraries now that `_model_pub_inc` is complete.
foreach(_m_obj IN LISTS _subset_obj_targets)
  target_include_directories(${_m_obj} PRIVATE ${_model_pub_inc})
  target_link_libraries(${_m_obj}
    PRIVATE
      edgeng::core
      edgeng::kernels
      CUDA::cudart
      CUDA::cublas
  )
  if(TARGET edgeng::comm_pcie)
    target_link_libraries(${_m_obj} PRIVATE edgeng::comm_pcie)
    target_compile_definitions(${_m_obj} PRIVATE EDGENG_HAS_COMM_PCIE=1)
  endif()
  target_compile_options(${_m_obj} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
  )
  edgeng_set_target_cuda_archs(${_m_obj} ${_subset_obj_archs_${_m_obj}})
endforeach()

# Configure per-model SM-specialized OBJECT libraries with each model's exact SM subset.
foreach(_sm86_obj IN LISTS _sm86_obj_targets)
  target_include_directories(${_sm86_obj} PRIVATE ${_model_pub_inc})
  target_link_libraries(${_sm86_obj}
    PRIVATE
      edgeng::core
      edgeng::kernels
      CUDA::cudart
  )
  target_compile_options(${_sm86_obj} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
  )
  edgeng_set_target_cuda_archs(${_sm86_obj} ${_sm86_obj_archs_${_sm86_obj}})
endforeach()

# Ensure `edgeng_models` remains a valid library target even if every model is
# skipped for a given target SM architecture.
if(NOT _model_srcs AND NOT _model_arch_objs)
  set(_empty_stub "${CMAKE_CURRENT_BINARY_DIR}/edgeng_models_empty.cpp")
  if(NOT EXISTS "${_empty_stub}")
    file(WRITE "${_empty_stub}" "// Auto-generated stub when no models match EDGENG_CUDA_ARCHS.\n")
  endif()
  list(APPEND _model_srcs "${_empty_stub}")
endif()

add_library(edgeng_models
  ${_model_srcs}
  ${_model_arch_objs}
)
add_library(edgeng::models ALIAS edgeng_models)

if(_model_defs)
  target_compile_definitions(edgeng_models PUBLIC ${_model_defs})
endif()

# Expose only public `include/` directories; private headers (e.g. per-model
# `src/runner_internal.h`) resolve via same-directory quoted `#include "..."`.
set(_pub_inc_genex "")
foreach(_inc IN LISTS _model_pub_inc)
  list(APPEND _pub_inc_genex $<BUILD_INTERFACE:${_inc}>)
endforeach()
target_include_directories(edgeng_models
  PUBLIC
    ${_pub_inc_genex}
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(edgeng_models
  PUBLIC
    edgeng::core
    edgeng::kernels
    CUDA::cudart
    CUDA::cublas
)
if(TARGET edgeng::comm_pcie)
  target_link_libraries(edgeng_models PUBLIC edgeng::comm_pcie)
  target_compile_definitions(edgeng_models PRIVATE EDGENG_HAS_COMM_PCIE=1)
endif()

target_compile_options(edgeng_models PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
)
edgeng_set_target_cuda_archs(edgeng_models)

# Auto-discover model unit tests and benchmarks (preserving per-model output dirs).
foreach(_m IN LISTS _active_models)
  set(_mdir "${CMAKE_CURRENT_SOURCE_DIR}/${_m}")

  if(EDGENG_BUILD_TESTS AND IS_DIRECTORY "${_mdir}/tests")
    file(GLOB _m_tests CONFIGURE_DEPENDS "${_mdir}/tests/*.cu")
    list(SORT _m_tests)
    foreach(_src IN LISTS _m_tests)
      get_filename_component(_t "${_src}" NAME_WE)
      add_executable(${_t} "${_src}")
      target_link_libraries(${_t} PRIVATE edgeng::models edgeng::core)
      target_compile_options(${_t} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
      )
      set_target_properties(${_t} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/${_m}"
      )
      edgeng_set_target_cuda_archs(${_t})
      add_test(NAME ${_t} COMMAND ${_t})
    endforeach()
  endif()

  if(EDGENG_BUILD_BENCHMARKS AND IS_DIRECTORY "${_mdir}/benchmarks")
    file(GLOB _m_benches CONFIGURE_DEPENDS "${_mdir}/benchmarks/*.cu")
    list(SORT _m_benches)
    foreach(_src IN LISTS _m_benches)
      get_filename_component(_b "${_src}" NAME_WE)
      add_executable(${_b} "${_src}")
      target_link_libraries(${_b} PRIVATE edgeng::models edgeng::core)
      if(TARGET edgeng::comm_pcie)
        target_link_libraries(${_b} PRIVATE edgeng::comm_pcie)
      endif()
      target_compile_options(${_b} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
      )
      set_target_properties(${_b} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/${_m}"
      )
      edgeng_set_target_cuda_archs(${_b})
    endforeach()
  endif()
endforeach()
