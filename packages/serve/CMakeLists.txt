find_program(CARGO_EXECUTABLE NAMES cargo REQUIRED)

# Derive Cargo model codec features from EDGENG_MODELS (e.g. qwen4_moe -> model-qwen4-moe).
set(EDGENG_CARGO_FEATURES "")
foreach(model_pkg IN LISTS EDGENG_MODELS)
  string(REPLACE "_" "-" feat_suffix "${model_pkg}")
  list(APPEND EDGENG_CARGO_FEATURES "model-${feat_suffix}")
endforeach()
string(REPLACE ";" "," EDGENG_CARGO_FEATURES_CSV "${EDGENG_CARGO_FEATURES}")

set(EDGENG_CARGO_ARGS
  build
  --release
  --bin edgeng
  --no-default-features
)
if(NOT EDGENG_CARGO_FEATURES_CSV STREQUAL "")
  list(APPEND EDGENG_CARGO_ARGS --features "${EDGENG_CARGO_FEATURES_CSV}")
endif()

set(EDGENG_SERVE_BIN "${CMAKE_CURRENT_BINARY_DIR}/edgeng")

set(EDGENG_SERVE_DEPS edgeng_core)
foreach(model_pkg IN LISTS EDGENG_MODELS)
  if(TARGET "edgeng_model_${model_pkg}")
    list(APPEND EDGENG_SERVE_DEPS "edgeng_model_${model_pkg}")
  endif()
endforeach()

add_custom_target(edgeng_serve ALL
  COMMAND ${CMAKE_COMMAND} -E env
    "EDGENG_BUILD_DIR=${CMAKE_BINARY_DIR}"
    "EDGENG_CORE_LIB_DIR=$<TARGET_FILE_DIR:edgeng_core>"
    "${CARGO_EXECUTABLE}" ${EDGENG_CARGO_ARGS}
  COMMAND ${CMAKE_COMMAND} -E create_symlink
    "${CMAKE_SOURCE_DIR}/target/release/edgeng"
    "${EDGENG_SERVE_BIN}"
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  DEPENDS ${EDGENG_SERVE_DEPS}
  COMMENT "Building Rust serving binary (edgeng) with cxx C++ bridge"
  VERBATIM
)

if(EDGENG_BUILD_TESTS)
  add_test(
    NAME test_serve_rust
    COMMAND ${CMAKE_COMMAND} -E env
      "EDGENG_BUILD_DIR=${CMAKE_BINARY_DIR}"
      "EDGENG_CORE_LIB_DIR=$<TARGET_FILE_DIR:edgeng_core>"
      "${CARGO_EXECUTABLE}" test --workspace
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  )
endif()
