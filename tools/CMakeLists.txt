if(SPACEMIT_EP_BUILD_TOOLS)
  add_subdirectory(onnx_test_runner)
  add_subdirectory(triton_aot)
endif()

# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

add_subdirectory(epc_cli)

# Model validation tools are installed alongside the compiler CLI.
if(NOT SPACEMIT_EP_BUILD_TOOLS)
  return()
endif()
find_package(Threads REQUIRED)
add_library(
  epc_tool_utils STATIC utils/options.cc utils/dataset.cc utils/session.cc
                        utils/epc_session.cc utils/onnx_session.cc)
spine_configure_target(epc_tool_utils)
target_compile_features(epc_tool_utils PUBLIC cxx_std_17)
target_include_directories(epc_tool_utils
                           PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/utils)
target_link_libraries(
  epc_tool_utils PUBLIC model_test_tensors spine_epc_runtime
                        ${SPINE_RUNTIME_TARGET} onnxruntime Threads::Threads)
target_link_libraries(epc_tool_utils PUBLIC onnxruntime_ep_spacemit)
foreach(_tool IN ITEMS epc_test_runner epc_imagenet_test)
  add_executable(${_tool} ${_tool}/main.cc)
  spine_configure_target(${_tool})
  target_link_libraries(${_tool} PRIVATE epc_tool_utils)
  install(TARGETS ${_tool} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endforeach()
