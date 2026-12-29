# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

set(TARGET_NAME spine_operator_impl)
file(GLOB OPERATOR_IMPL_SOURCES CONFIGURE_DEPENDS "*.cc" "impl/*.cc")
list(REMOVE_ITEM OPERATOR_IMPL_SOURCES
     "${CMAKE_CURRENT_SOURCE_DIR}/spine_default_capability.cc")
spine_add_static_library(${TARGET_NAME} ${OPERATOR_IMPL_SOURCES})
set(SPACEMIT_TRITON_AOT_DIR
    ""
    CACHE PATH "Optional external Triton AOT package")
if(NOT SPACEMIT_TRITON_AOT_DIR STREQUAL "")
  include("${CMAKE_CURRENT_LIST_DIR}/../../triton_kernel/import_aot.cmake")
  spacemit_import_triton("${SPACEMIT_TRITON_AOT_DIR}")
  target_link_libraries(${TARGET_NAME} PRIVATE spacemit_triton)
endif()
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  target_compile_definitions(${TARGET_NAME}
                             PRIVATE SPINE_OPERATOR_IMPL_HAS_RVV=1)
endif()
if(SPINE_KERNEL_ENABLE_RVV
   AND SPINE_KERNEL_ENABLE_IME2
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S8
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S4)
  target_compile_definitions(${TARGET_NAME}
                             PRIVATE SPINE_OPERATOR_IMPL_HAS_IME2=1)
endif()
target_include_directories(
  ${TARGET_NAME}
  PRIVATE ${SPINE_KERNEL_SRC_DIR}/inc ${SPINE_KERNEL_SRC_DIR}/src ${PADDLE_INC}
          ${PADDLE_SRC_INC})
target_link_libraries(
  ${TARGET_NAME} PUBLIC paddle_operator_dialect paddle_pir_core paddle_common
                        phi_meta)

target_link_libraries(${TARGET_NAME} PRIVATE spine_framework paddle_frontend
                                             ${SPINE_RUNTIME_TARGET})
