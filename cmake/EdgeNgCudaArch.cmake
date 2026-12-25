# Per-target CUDA SM architecture filtering helpers.
#
# Prevents incompatible SM codegen across architecture-specialized targets
# (e.g. sm86 vs sm89 vs sm120) when building multi-SM fatbins, while letting
# shared targets (core, comm, model common) compile for all requested SMs.

function(edgeng_filter_cuda_archs OUT_VAR ALLOWED_ARCHS)
  set(_result "")
  foreach(_req IN LISTS EDGENG_CUDA_ARCHS)
    string(STRIP "${_req}" _req_clean)
    if(_req_clean IN_LIST ALLOWED_ARCHS)
      list(APPEND _result "${_req_clean}")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES _result)
  set(${OUT_VAR} "${_result}" PARENT_SCOPE)
endfunction()

function(edgeng_set_target_cuda_archs TARGET_NAME)
  set(_archs "${ARGN}")
  if(NOT _archs)
    set(_archs "${EDGENG_CUDA_ARCHS}")
  endif()
  set_target_properties(${TARGET_NAME} PROPERTIES
    CUDA_ARCHITECTURES "${_archs}"
  )
endfunction()
