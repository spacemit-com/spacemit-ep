# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

set(TARGET_DEFAULT_TEST_NAME spacemit_ep_test_backend_default)
spine_add_executable(
  ${TARGET_DEFAULT_TEST_NAME}
  operator/attention/attention_test.cc
  operator/convolution/conv_test.cc
  operator/convolution/conv_transpose_test.cc
  operator/convolution/patch_embed_test.cc
  operator/matmul/matmul_test.cc
  operator/normalization/normalization_test.cc
  operator/operator_test_utils.cc
  operator/pointwise/binary_test.cc
  operator/pointwise/unary_test.cc
  operator/pooling/pool_test.cc
  operator/quantization/quantization_test.cc
  operator/recurrent/lstm_test.cc
  operator/reduction/reduction_test.cc
  operator/tensor/data_movement_test.cc
  operator/tensor/indexing_spatial_test.cc
  runtime/dense_k_blocking_test.cc
  runtime/executor_lifecycle_test.cc
  runtime/pitched_layout_contract_test.cc
  runtime/runtime_memory_plan_test.cc)

target_include_directories(
  ${TARGET_DEFAULT_TEST_NAME}
  PRIVATE ${CMAKE_CURRENT_LIST_DIR}/operator ${CMAKE_SOURCE_DIR}/include
          ${SPINE_KERNEL_SRC_DIR}/inc)
target_link_libraries(
  ${TARGET_DEFAULT_TEST_NAME}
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
          GTest::gtest_main
          ${ONNX_LIB}
          ${ONNXRUNTIME_LIB}
          ${PROTOBUF_LIB}
          ${ABSEIL_LIBS})

add_test(NAME backend.default.fast COMMAND ${TARGET_DEFAULT_TEST_NAME}
                                           "--gtest_filter=-Full/*:*_Full")
set_tests_properties(backend.default.fast PROPERTIES LABELS "fast;full")

add_test(NAME backend.default.extended COMMAND ${TARGET_DEFAULT_TEST_NAME}
                                               "--gtest_filter=Full/*:*_Full")
set_tests_properties(backend.default.extended PROPERTIES LABELS "full")

# With the MLIR backend enabled, spine_backend's executor factory references
# spine_mlir_impl symbols; the test executable needs the same MLIR/LLVM closure
# the EP DSO links (spine_link_mlir in src/backend/mlir).
if(SPACEMIT_EP_BUILD_WITH_SPINE_MLIR)
  target_link_libraries(
    ${TARGET_DEFAULT_TEST_NAME} PRIVATE -Wl,--whole-archive spine_mlir_impl
                                        -Wl,--no-whole-archive)
  spine_link_mlir(${TARGET_DEFAULT_TEST_NAME})
endif()
