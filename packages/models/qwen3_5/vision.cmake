# Standalone 27L Qwen Vision Transformer (ViT) library shared one-way from
# `packages/models/qwen3_5` into `packages/models/qwen4_moe`.
# Guarded so dual-model builds include it safely without duplicate targets.
if(NOT TARGET edgeng_qwen_vision)
  add_library(edgeng_qwen_vision
    ${CMAKE_CURRENT_LIST_DIR}/src/vision_encoder.cu
  )
  add_library(edgeng::qwen_vision ALIAS edgeng_qwen_vision)

  target_include_directories(edgeng_qwen_vision
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/include>
      $<INSTALL_INTERFACE:include>
  )

  target_link_libraries(edgeng_qwen_vision
    PUBLIC
      edgeng::core
      CUDA::cudart
      CUDA::cublas
  )

  target_compile_options(edgeng_qwen_vision PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
  )
  edgeng_set_target_cuda_archs(edgeng_qwen_vision)
endif()
