# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

set(TARGET_FRAMEWORK_TEST_NAME spacemit_ep_test_framework)

spine_add_executable(
  ${TARGET_FRAMEWORK_TEST_NAME} core_types_test.cc
  spine_graph_partitioning_test.cc ort_graph_importer_test.cc
  tile_compiler_capability_test.cc)

# Enforce public header namespace isolation on every framework test build.
add_dependencies(${TARGET_FRAMEWORK_TEST_NAME} spacemit_plugin_header_check
                 onnxruntime_ep_spacemit)

target_compile_definitions(
  ${TARGET_FRAMEWORK_TEST_NAME}
  PRIVATE SPACEMIT_EP_TEST_EP_LIB_PATH="$<TARGET_FILE:onnxruntime_ep_spacemit>")

target_include_directories(
  ${TARGET_FRAMEWORK_TEST_NAME}
  PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../common ${CMAKE_SOURCE_DIR}/include
          ${SPINE_KERNEL_SRC_DIR}/inc)

target_link_libraries(
  ${TARGET_FRAMEWORK_TEST_NAME}
  PRIVATE spacemit_ep_test_common
          -Wl,--start-group
          spine_optimizer
          -Wl,--whole-archive
          spine_operator_impl
          -Wl,--no-whole-archive
          spine_framework
          spine_frontend
          spine_frontend_onnxruntime
          spine_epc_export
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

if(SPACEMIT_EP_BUILD_WITH_SPINE_MLIR)
  target_link_libraries(
    ${TARGET_FRAMEWORK_TEST_NAME} PRIVATE -Wl,--whole-archive spine_mlir_impl
                                          -Wl,--no-whole-archive)
  spine_link_mlir(${TARGET_FRAMEWORK_TEST_NAME})
endif()

add_test(NAME framework.spacemit_ep COMMAND ${TARGET_FRAMEWORK_TEST_NAME})
set_tests_properties(framework.spacemit_ep PROPERTIES LABELS "fast;full")
