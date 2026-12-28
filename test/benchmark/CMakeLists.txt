# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

add_subdirectory(contrib_ops)
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  add_subdirectory(spine_kernel_ext)
else()
  message(STATUS "Skipping spine_kernel_ext RVV benchmarks: RVV is unavailable")
endif()
set(TARGET_DENSE_K_BENCH_NAME spacemit_ep_dense_k_blocking_bench)
spine_add_executable(${TARGET_DENSE_K_BENCH_NAME} dense_k_blocking_bench.cc)
target_include_directories(
  ${TARGET_DENSE_K_BENCH_NAME}
  PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/test/common
          ${SPINE_KERNEL_SRC_DIR}/inc)
target_link_libraries(
  ${TARGET_DENSE_K_BENCH_NAME}
  PRIVATE spacemit_ep_test_common
          -Wl,--start-group
          spine_optimizer
          -Wl,--whole-archive
          spine_operator_impl
          -Wl,--no-whole-archive
          spine_framework
          spine_frontend_onnxruntime
          spine_backend
          ${SPINE_RUNTIME_TARGET}
          spine_utils
          -Wl,--end-group
          ${SPINE_KERNEL_TARGET}
          ${ONNX_LIB}
          ${ONNXRUNTIME_LIB}
          ${PROTOBUF_LIB}
          ${ABSEIL_LIBS})
if(SPACEMIT_EP_BUILD_WITH_SPINE_MLIR)
  target_link_libraries(
    ${TARGET_DENSE_K_BENCH_NAME} PRIVATE -Wl,--whole-archive spine_mlir_impl
                                         -Wl,--no-whole-archive)
  spine_link_mlir(${TARGET_DENSE_K_BENCH_NAME})
endif()
