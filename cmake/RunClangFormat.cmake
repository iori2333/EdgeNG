# Dynamic clang-format runner invoked by the `format` and `format-check` targets.
# Expects:
#   -DCLANG_FORMAT_EXE=<path>
#   -DSOURCE_ROOT=<path>
#   -DCHECK_ONLY=ON|OFF

if(NOT CLANG_FORMAT_EXE)
  message(FATAL_ERROR "CLANG_FORMAT_EXE is required")
endif()

if(NOT SOURCE_ROOT)
  message(FATAL_ERROR "SOURCE_ROOT is required")
endif()

file(GLOB_RECURSE FORMAT_FILES
  LIST_DIRECTORIES FALSE
  "${SOURCE_ROOT}/packages/*.h"
  "${SOURCE_ROOT}/packages/*.hpp"
  "${SOURCE_ROOT}/packages/*.c"
  "${SOURCE_ROOT}/packages/*.cc"
  "${SOURCE_ROOT}/packages/*.cpp"
  "${SOURCE_ROOT}/packages/*.cu"
  "${SOURCE_ROOT}/packages/*.cuh"
)

list(SORT FORMAT_FILES)

if(NOT FORMAT_FILES)
  message(STATUS "clang-format: no C/C++/CUDA files found under ${SOURCE_ROOT}/packages")
  return()
endif()

if(CHECK_ONLY)
  execute_process(
    COMMAND "${CLANG_FORMAT_EXE}" --dry-run --Werror --style=file ${FORMAT_FILES}
    WORKING_DIRECTORY "${SOURCE_ROOT}"
    RESULT_VARIABLE FORMAT_RESULT
  )
  if(NOT FORMAT_RESULT EQUAL 0)
    message(FATAL_ERROR "clang-format check failed. Run `cmake --build <build_dir> --target format`.")
  endif()
  list(LENGTH FORMAT_FILES FILE_COUNT)
  message(STATUS "clang-format check passed (${FILE_COUNT} files).")
else()
  execute_process(
    COMMAND "${CLANG_FORMAT_EXE}" -i --style=file ${FORMAT_FILES}
    WORKING_DIRECTORY "${SOURCE_ROOT}"
    RESULT_VARIABLE FORMAT_RESULT
  )
  if(NOT FORMAT_RESULT EQUAL 0)
    message(FATAL_ERROR "clang-format execution failed with exit code ${FORMAT_RESULT}.")
  endif()
  list(LENGTH FORMAT_FILES FILE_COUNT)
  message(STATUS "clang-format formatted ${FILE_COUNT} files.")
endif()
