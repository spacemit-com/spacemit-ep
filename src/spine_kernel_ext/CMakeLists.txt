# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

set(TARGET_NAME spacemit_core)

file(GLOB SPINE_KERNEL_EXT_SCALAR_SRCS CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_LIST_DIR}/src/scalar/*.cc")
file(GLOB SPINE_KERNEL_EXT_RVV_SRCS CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_LIST_DIR}/src/rvv/*.cc")
file(GLOB SPINE_KERNEL_EXT_IME2_SRCS CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_LIST_DIR}/src/ime2/*.cc")

if(NOT SPINE_KERNEL_ENABLE_RVV OR NOT SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  set(SPINE_KERNEL_EXT_RVV_SRCS)
endif()
if(NOT SPINE_KERNEL_ENABLE_IME2
   OR NOT SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S8
   OR NOT SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S4)
  set(SPINE_KERNEL_EXT_IME2_SRCS)
endif()

add_library(
  ${TARGET_NAME} SHARED
  src/spe_kernel_artifacts.cc
  ${SPINE_KERNEL_EXT_SCALAR_SRCS}
  ${SPINE_KERNEL_EXT_RVV_SRCS}
  ${SPINE_KERNEL_EXT_IME2_SRCS}
  ../contrib_ops/deform_conv2d.cc
  ../contrib_ops/patch_embed.cc
  ../contrib_ops/grid_sample.cc
  ../contrib_ops/rotary_embedding.cc
  ../contrib_ops/attention.cc
  ../contrib_ops/attention_impl.cc
  ../contrib_ops/swin_attention.cc
  ../contrib_ops/whole_operator_workspace.cc
  ../contrib_ops/yolo_decode.cc
  ../contrib_ops/permute_expand_single_axis.cc)
spine_configure_core_target(${TARGET_NAME})

target_include_directories(
  ${TARGET_NAME}
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/inc>
         $<BUILD_INTERFACE:${SPINE_KERNEL_SRC_DIR}/inc>
         $<BUILD_INTERFACE:${SPERT_INCLUDE_DIR}>
         $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/..>
         $<BUILD_INTERFACE:${DLPACK_INCLUDE_DIR}>
         $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/spacemit_ep>
  PRIVATE ${CMAKE_CURRENT_LIST_DIR}/src ${SPINE_KERNEL_SRC_DIR}/src
          ${SPINE_KERNEL_SRC_DIR}/utils)
target_compile_features(${TARGET_NAME} PRIVATE cxx_std_17)
# Include the shared runtime utilities even when only generated code uses them.
target_link_libraries(
  ${TARGET_NAME}
  PUBLIC $<BUILD_INTERFACE:spine::tensor_types>
         $<BUILD_INTERFACE:${SPERT_TARGET}>
         $<INSTALL_INTERFACE:spine-runtime::spert>
  PRIVATE -Wl,--whole-archive
          ${SPINE_KERNEL_TARGET}
          -Wl,--no-whole-archive
          Threads::Threads
          ${CMAKE_DL_LIBS}
          -Wl,--whole-archive
          spacemit_core_common
          -Wl,--no-whole-archive)

# Keep the SPE module's virtual-PC period independent of extension text growth.
# Supported K1/K3 instruction caches span at most 64 KiB / 4 ways per index
# period. This constrains virtual layout, not physical cache coloring.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv64"
   AND CMAKE_CXX_COMPILER_LINKER_ID STREQUAL "GNU")
  # Align extension kernel entry points and hot loops to K1/K3 64-byte I-cache
  # lines so unrelated text growth never shifts a tight loop across a fetch
  # boundary (e.g., spe_gather in Swin Transformer).
  target_compile_options(${TARGET_NAME} PRIVATE -falign-functions=64
                                                -falign-loops=64)
  math(EXPR SPINE_KERNEL_TEXT_INDEX_PERIOD "64 * 1024 / 4")
  set(SPINE_KERNEL_TEXT_ALIGNMENT
      "MAX(CONSTANT (COMMONPAGESIZE), ${SPINE_KERNEL_TEXT_INDEX_PERIOD})")
  set(SPINE_KERNEL_TEXT_SCRIPT
      "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/spekernel_text.ld")
  file(
    GENERATE
    OUTPUT "${SPINE_KERNEL_TEXT_SCRIPT}"
    CONTENT
      "SECTIONS {
  .text.spekernel ALIGN(${SPINE_KERNEL_TEXT_ALIGNMENT}) : ALIGN(${SPINE_KERNEL_TEXT_ALIGNMENT}) {
    *$<TARGET_FILE_NAME:${SPINE_KERNEL_TARGET}>:*(.text .text.*)
  }
}
INSERT AFTER .text;
")
  target_link_options(${TARGET_NAME} PRIVATE
                      "LINKER:-T,${SPINE_KERNEL_TEXT_SCRIPT}")
  set_property(
    TARGET ${TARGET_NAME}
    APPEND
    PROPERTY LINK_DEPENDS "${SPINE_KERNEL_TEXT_SCRIPT}")
endif()

set_target_properties(
  ${TARGET_NAME} PROPERTIES VERSION ${SPACEMIT_EP_VERSION}
                            SOVERSION ${SPACEMIT_EP_SOVERSION})
set_target_properties(${TARGET_NAME} PROPERTIES INSTALL_RPATH "$ORIGIN"
                                                BUILD_WITH_INSTALL_RPATH ON)
spine_apply_ohos_shared_link_options(${TARGET_NAME})

if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  target_compile_definitions(${TARGET_NAME}
                             PRIVATE SPINE_KERNEL_ARTIFACTS_HAS_RVV=1)
endif()
if(SPINE_KERNEL_ENABLE_IME1 AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_IME1)
  target_sources(${TARGET_NAME} PRIVATE src/ime1/spe_mv.cc
                                        src/ime1/spe_dense_kchunk_i8.cc)
  target_compile_definitions(${TARGET_NAME}
                             PRIVATE SPINE_KERNEL_ARTIFACTS_HAS_IME1=1)
endif()
if(SPINE_KERNEL_ENABLE_RVV
   AND SPINE_KERNEL_ENABLE_IME2
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S8
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S4)
  target_compile_definitions(${TARGET_NAME}
                             PRIVATE SPINE_KERNEL_ARTIFACTS_HAS_IME2=1)
endif()

if(PROJECT_NAME STREQUAL "onnxruntime_ep_spacemit")
  install(
    TARGETS ${TARGET_NAME}
    EXPORT spacemit_epTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
else()
  install(
    TARGETS ${TARGET_NAME}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
