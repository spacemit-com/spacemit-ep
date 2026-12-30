# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

set(SPINE_KERNEL_EXT_TEST_INCLUDES
    ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/inc
    ${PROJECT_SOURCE_DIR}/src/spine_kernel_ext/src
    ${SPINE_KERNEL_SRC_DIR}/inc
    ${SPINE_KERNEL_SRC_DIR}/src
    ${SPINE_KERNEL_SRC_DIR}/utils
    ${SPERT_INCLUDE_DIR})

set(SPINE_KERNEL_EXT_TEST_SRCS
    spe_colsum_colscale_hp_test.cc
    spe_deform_im2col_pack_2d_test.cc
    spe_dense_kchunk_test.cc
    spe_flash_attention_test.cc
    spe_gather_test.cc
    spe_im2col_pack_test.cc
    spe_kernel_artifacts_test.cc
    spe_kernel_ext_col2im_test.cc
    spe_kernel_ext_conv2d_pack_weight_test.cc
    spe_kernel_ext_convtranspose_quantize_test.cc
    spe_kernel_ext_gdw_test.cc
    spe_kernel_ext_layernorm_nc_test.cc
    spe_kernel_ext_packed_mv_test.cc
    spe_kernel_ext_pointwise_2d_test.cc
    spe_kernel_ext_pointwise_new_ops_test.cc
    spe_kernel_ext_poolnd_test.cc
    spe_kernel_ext_quantization_test.cc
    spe_kernel_ext_quantized_average_test.cc
    spe_kernel_ext_quantized_dw_test.cc
    spe_kernel_ext_quantized_mv_test.cc
    spe_kernel_ext_reduce_avg_nc_test.cc
    spe_kernel_ext_reduce_max_nc_test.cc
    spe_kernel_ext_reduce_test.cc
    spe_kernel_ext_row_table_test.cc
    spe_log_softmax_test.cc
    spe_mmt4d_pack_v2_test.cc
    spe_norm_nc_test.cc
    spe_permute_test.cc
    spe_reduce_quantize_test.cc
    spe_resize_nd_test.cc
    spe_rotary_embedding_test.cc
    spe_where_test.cc)
if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  list(
    APPEND
    SPINE_KERNEL_EXT_TEST_SRCS
    spe_column_preparation_rvv_test.cc
    spe_gather_rvv_test.cc
    spe_kernel_ext_rvv_copy_test.cc
    spe_kernel_ext_rvv_mv_test.cc
    spe_kernel_ext_rvv_resize2d_test.cc)
endif()

add_executable(spacemit_ep_test_spine_kernel_ext ${SPINE_KERNEL_EXT_TEST_SRCS})
target_include_directories(spacemit_ep_test_spine_kernel_ext
                           PRIVATE ${SPINE_KERNEL_EXT_TEST_INCLUDES})
target_compile_features(spacemit_ep_test_spine_kernel_ext PRIVATE cxx_std_17)
target_link_libraries(spacemit_ep_test_spine_kernel_ext
                      PRIVATE spacemit_core GTest::gtest_main)

if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  target_compile_definitions(spacemit_ep_test_spine_kernel_ext
                             PRIVATE SPACEMIT_SPEKERNEL_TEST_RVV=1)
endif()

if(SPINE_KERNEL_ENABLE_IME1 AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_IME1)
  target_compile_definitions(spacemit_ep_test_spine_kernel_ext
                             PRIVATE SPACEMIT_SPEKERNEL_TEST_IME1=1)
endif()

if(SPINE_KERNEL_ENABLE_IME2
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S8
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S4)
  target_compile_definitions(spacemit_ep_test_spine_kernel_ext
                             PRIVATE SPACEMIT_SPEKERNEL_TEST_IME2=1)
endif()

add_test(NAME spine_kernel_ext.fast COMMAND spacemit_ep_test_spine_kernel_ext
                                            "--gtest_filter=-Full/*:*_Full")
set_tests_properties(spine_kernel_ext.fast PROPERTIES LABELS "fast;full")

add_test(NAME spine_kernel_ext.extended
         COMMAND spacemit_ep_test_spine_kernel_ext
                 "--gtest_filter=Full/*:*_Full")
set_tests_properties(spine_kernel_ext.extended PROPERTIES LABELS "full")
