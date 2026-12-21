cmake_minimum_required(VERSION 3.24)
project(edgeng LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Package selection options (one-way dependency inversion via packages/core SPI)
set(EDGENG_CUDA_ARCHS "86" CACHE STRING "Target CUDA SM architectures")
set(CMAKE_CUDA_ARCHITECTURES "${EDGENG_CUDA_ARCHS}")

set(EDGENG_COMM_BACKENDS "pcie_dual" CACHE STRING "Semicolon-separated comm packages under packages/comm/")
set(EDGENG_KERNEL_ARCHS "" CACHE STRING "Semicolon-separated kernel packages under packages/kernels/")
set(EDGENG_MODELS "" CACHE STRING "Semicolon-separated model packages under packages/models/")
option(EDGENG_BUILD_SERVE "Build Rust serving binary (edgeng) in packages/serve" OFF)
option(EDGENG_BUILD_TESTS "Build unit and integration tests" ON)
option(EDGENG_BUILD_BENCHMARKS "Build package benchmarks" ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# Base formatting targets using LLVM style (.clang-format)
find_program(CLANG_FORMAT_EXECUTABLE NAMES clang-format)
if(CLANG_FORMAT_EXECUTABLE)
  add_custom_target(format
    COMMAND ${CMAKE_COMMAND}
      -DCLANG_FORMAT_EXE=${CLANG_FORMAT_EXECUTABLE}
      -DSOURCE_ROOT=${CMAKE_SOURCE_DIR}
      -DCHECK_ONLY=OFF
      -P ${CMAKE_SOURCE_DIR}/cmake/RunClangFormat.cmake
    COMMENT "Formatting C/C++/CUDA sources with clang-format (LLVM style)"
    VERBATIM
  )
  add_custom_target(format-check
    COMMAND ${CMAKE_COMMAND}
      -DCLANG_FORMAT_EXE=${CLANG_FORMAT_EXECUTABLE}
      -DSOURCE_ROOT=${CMAKE_SOURCE_DIR}
      -DCHECK_ONLY=ON
      -P ${CMAKE_SOURCE_DIR}/cmake/RunClangFormat.cmake
    COMMENT "Checking C/C++/CUDA formatting with clang-format (LLVM style)"
    VERBATIM
  )
else()
  message(WARNING "clang-format not found; `format` and `format-check` targets are unavailable.")
endif()

if(EDGENG_BUILD_TESTS)
  enable_testing()
endif()

# Shared foundation layer (L2 runtime + SPI headers)
add_subdirectory(packages/core)

# Pluggable communication backends (L4 comm)
foreach(comm_pkg IN LISTS EDGENG_COMM_BACKENDS)
  if(EXISTS "${CMAKE_SOURCE_DIR}/packages/comm/${comm_pkg}/CMakeLists.txt")
    add_subdirectory("packages/comm/${comm_pkg}")
  else()
    message(FATAL_ERROR "Requested comm package not found: packages/comm/${comm_pkg}")
  endif()
endforeach()

# Pluggable hardware kernel packages (L4 kernels)
foreach(kernel_pkg IN LISTS EDGENG_KERNEL_ARCHS)
  if(EXISTS "${CMAKE_SOURCE_DIR}/packages/kernels/${kernel_pkg}/CMakeLists.txt")
    add_subdirectory("packages/kernels/${kernel_pkg}")
  else()
    message(FATAL_ERROR "Requested kernel package not found: packages/kernels/${kernel_pkg}")
  endif()
endforeach()

# Pluggable specialized model packages (L3 models)
foreach(model_pkg IN LISTS EDGENG_MODELS)
  if(EXISTS "${CMAKE_SOURCE_DIR}/packages/models/${model_pkg}/CMakeLists.txt")
    add_subdirectory("packages/models/${model_pkg}")
  else()
    message(FATAL_ERROR "Requested model package not found: packages/models/${model_pkg}")
  endif()
endforeach()

# Shared Rust serving frontend & cxx C++ bridge (L1)
if(EDGENG_BUILD_SERVE)
  if(EXISTS "${CMAKE_SOURCE_DIR}/packages/serve/CMakeLists.txt")
    add_subdirectory(packages/serve)
  else()
    message(FATAL_ERROR "EDGENG_BUILD_SERVE=ON but packages/serve/CMakeLists.txt not found")
  endif()
endif()
