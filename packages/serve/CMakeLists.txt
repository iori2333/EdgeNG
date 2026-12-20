find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE NB_DIR
  RESULT_VARIABLE NB_RES
)
if(NOT NB_RES EQUAL 0 OR NOT EXISTS "${NB_DIR}")
  message(FATAL_ERROR "nanobind not found for Python=${Python_EXECUTABLE}. Install nanobind in the active environment.")
endif()
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_edgeng_ext STABLE_ABI
  csrc/nanobind_module.cpp
)

target_link_libraries(_edgeng_ext PRIVATE edgeng::core)
target_compile_options(_edgeng_ext PRIVATE -Wall -Wextra -Wno-unused-parameter)
