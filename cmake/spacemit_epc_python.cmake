# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "spacemit-epc wheels currently support Linux only")
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(EPC_PYTHON_DIR "${CMAKE_CURRENT_BINARY_DIR}/epc_python")
file(MAKE_DIRECTORY "${EPC_PYTHON_DIR}")
add_custom_target(
  spacemit_epc_python_wheel ALL
  COMMAND ${CMAKE_COMMAND} -E rm -rf "${EPC_PYTHON_DIR}/spacemit_epc"
          "${EPC_PYTHON_DIR}/build" "${EPC_PYTHON_DIR}/dist"
  COMMAND
    ${CMAKE_COMMAND} -E copy_directory
    "${SPACEMIT_EP_ROOT_DIR}/python/spacemit_epc"
    "${EPC_PYTHON_DIR}/spacemit_epc"
  COMMAND ${CMAKE_COMMAND} -E copy "${SPACEMIT_EP_ROOT_DIR}/python/setup_epc.py"
          "${EPC_PYTHON_DIR}/setup.py"
  COMMAND ${CMAKE_COMMAND} -E copy "${SPACEMIT_EP_ROOT_DIR}/VERSION_NUMBER"
          "${EPC_PYTHON_DIR}/VERSION_NUMBER"
  COMMAND
    ${CMAKE_COMMAND} -E copy "$<TARGET_FILE:spine_epc_runtime>"
    "${EPC_PYTHON_DIR}/spacemit_epc/$<TARGET_SONAME_FILE_NAME:spine_epc_runtime>"
  COMMAND
    ${CMAKE_COMMAND} -E copy "$<TARGET_FILE:${SPINE_RUNTIME_TARGET}>"
    "${EPC_PYTHON_DIR}/spacemit_epc/$<TARGET_SONAME_FILE_NAME:${SPINE_RUNTIME_TARGET}>"
  COMMAND ${CMAKE_COMMAND} -E copy "${SPACEMIT_EP_ROOT_DIR}/LICENSE" ./
  COMMAND ${CMAKE_COMMAND} -E copy
          "${SPACEMIT_EP_ROOT_DIR}/THIRD-PARTY-NOTICES.md" ./spacemit_epc/
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${SPACEMIT_EP_ROOT_DIR}/LICENSES"
          ./spacemit_epc/LICENSES
  COMMAND ${Python3_EXECUTABLE} setup.py bdist_wheel
          --plat-name=linux_${CMAKE_SYSTEM_PROCESSOR}
  WORKING_DIRECTORY "${EPC_PYTHON_DIR}"
  DEPENDS spine_epc_runtime ${SPINE_RUNTIME_TARGET}
  VERBATIM)
install(
  DIRECTORY "${EPC_PYTHON_DIR}/dist/"
  DESTINATION python
  FILES_MATCHING
  PATTERN "spacemit_epc*.whl")
