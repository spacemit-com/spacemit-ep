# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

set(TARGET_OPTIMIZER_TEST_NAME spacemit_ep_test_optimizer)

spine_add_executable(
  ${TARGET_OPTIMIZER_TEST_NAME}
  axis_role_analysis_test.cc
  conv_matmul_specialization_test.cc
  kernel_abi_test.cc
  patch_embed_fusion_test.cc
  qdq_fusion_test.cc
  pattern_fusion_test.cc
  rotary_attention_fusion_test.cc
  canonicalization_test.cc
  slice_propagation_test.cc
  spine_graph_importer_test.cc
  symbolic_shape_test.cc
  tile_op_strategy_dispatch_test.cc)

target_include_directories(
  ${TARGET_OPTIMIZER_TEST_NAME}
  PRIVATE ${CMAKE_CURRENT_LIST_DIR} ${CMAKE_SOURCE_DIR}/include
          ${CMAKE_SOURCE_DIR}/src/paddle/compiler_compat
          ${SPINE_KERNEL_SRC_DIR}/inc)

target_link_libraries(
  ${TARGET_OPTIMIZER_TEST_NAME}
  PRIVATE spacemit_ep_test_common
          -Wl,--start-group
          paddle_frontend
          paddle_cinn
          spine_framework
          ${SPINE_RUNTIME_TARGET}
          spine_utils
          -Wl,--end-group
          ${SPINE_KERNEL_TARGET}
          GTest::gtest_main
          ${ONNX_LIB}
          ${PROTOBUF_LIB}
          ${ABSEIL_LIBS}
          ${CMAKE_DL_LIBS})

add_test(NAME optimizer.spacemit_ep COMMAND ${TARGET_OPTIMIZER_TEST_NAME})
set_tests_properties(optimizer.spacemit_ep PROPERTIES LABELS "fast;full")
