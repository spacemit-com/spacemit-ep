// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/backends/spe_kernel_emitc_prologue.h"

#include <optional>
#include <set>
#include <string_view>
#include <tuple>

namespace cinn {
namespace backends {
namespace {

// (func_name, optional scope) -> template declaration body (trailing semicolon included).
// Only mlir::speir::spekernel_ext declarations live here; all core
// mlir::speir::spekernel declarations (including v2 kernels, MEMREF_ARGDEF_*
// macros, and spe_kernel_block_* tags) come directly from spe_kernel_decl.h.
// Keep in sync with spe_kernel_ext.h and the kEntries registry.
struct KernelDecl {
    std::string_view func_name;
    std::string_view decl;
    std::optional<SpeKernelScope> scope{};
};

constexpr KernelDecl kKernelDecls[] = {
    { "spe_cast_2d",
      "template <typename I, typename O>\n"
      "void spe_cast_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1);" },
    { "spe_clip_2d",
      "template <typename T>\n"
      "void spe_clip_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, T minimum, T maximum);" },
    { "spe_logical_unary_2d",
      "template <mlir::speir::spekernel_ext::spe_logical_op op>\n"
      "void spe_logical_unary_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1);" },
    { "spe_logical_binary_2d",
      "template <mlir::speir::spekernel_ext::spe_logical_op op>\n"
      "void spe_logical_binary_2d(void * lhs, int64_t lhs_offset, int64_t lhs_stride, void * rhs, int64_t rhs_offset, int64_t rhs_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, int64_t x2, int64_t x3);" },
    { "spe_bitwise_unary_2d",
      "template <typename T, mlir::speir::spekernel_ext::spe_bitwise_op op>\n"
      "void spe_bitwise_unary_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1);" },
    { "spe_bitwise_binary_2d",
      "template <typename T, mlir::speir::spekernel_ext::spe_bitwise_op op>\n"
      "void spe_bitwise_binary_2d(void * lhs, int64_t lhs_offset, int64_t lhs_stride, void * rhs, int64_t rhs_offset, int64_t rhs_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, int64_t x2, int64_t x3);" },
    { "spe_unary_2d",
      "template <typename I, typename O, spe_unary_op op>\n"
      "void spe_unary_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, void * config);" },
    { "spe_binary_2d",
      "template <typename L, typename R, typename O, spe_binary_op op>\n"
      "void spe_binary_2d(void * lhs, int64_t lhs_offset, int64_t lhs_stride, void * rhs, int64_t rhs_offset, int64_t rhs_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, int64_t x2, int64_t x3);" },
    { "spe_unary_2d_quantize",
      "template <typename I, typename O, spe_unary_op op>\n"
      "void spe_unary_2d_quantize(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, void * config, float in_scale, int32_t in_zp, float out_scale, int32_t out_zp);" },
    { "spe_binary_2d_quantize",
      "template <typename L, typename R, typename O, spe_binary_op op>\n"
      "void spe_binary_2d_quantize(void * lhs, int64_t lhs_offset, int64_t lhs_stride, void * rhs, int64_t rhs_offset, int64_t rhs_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, int64_t x2, int64_t x3, float lhs_scale, int32_t lhs_zp, float rhs_scale, int32_t rhs_zp, float out_scale, int32_t out_zp);" },
    { "spe_quantize_2d",
      "template <typename I, typename O>\n"
      "void spe_quantize_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, float out_scale, int32_t out_zp);" },
    { "spe_dequantize_2d",
      "template <typename I, typename O>\n"
      "void spe_dequantize_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, float in_scale, int32_t in_zp);" },
    { "spe_requantize_2d",
      "template <typename I, typename O>\n"
      "void spe_requantize_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, float in_scale, int32_t in_zp, float out_scale, int32_t out_zp);" },
    { "spe_col_scale",
      "template <typename in_type, typename out_type>\n"
      "void spe_col_scale(void * in_scale, void * weight_scale, void * out_scale, void * col_scale,\n"
      "                   int64_t channels, int64_t weight_scale_count);" },
    { "spe_colsum_colscale_hp",
      "template <typename T, typename C>\n"
      "void spe_colsum_colscale_hp(void * weight, void * bias, void * in_scale, void * weight_scale,\n"
      "    void * out_scale, void * hp_bias, void * hp_scale, std::array<int64_t, 5> shape,\n"
      "    int64_t in_nc_stride, int64_t groups, int64_t channels_per_group,\n"
      "    int64_t weight_scale_count, T in_zp, T out_zp);\n" },
    { "spe_colsum",
      "template <typename T, typename C = int32_t>\n"
      "void spe_colsum(void * in, void * out, std::array<int64_t, 5> in_shape,\n"
      "                int64_t in_nc_stride, int64_t out_nc_stride, int64_t nb, T zp);" },
    { "spe_pool2d_avg_quantize_nc",
      "template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh,\n"
      "          size_t dw, size_t epilogue_type>\n"
      "void spe_pool2d_avg_quantize_nc(const T * const * input_rows, void * out, int64_t input_row_count,\n"
      "                                   int64_t valid_w_begin, int64_t valid_w_end, int64_t iw_stride,\n"
      "                                   int64_t cin, int64_t oh, int64_t ow, int64_t oh_stride,\n"
      "                                   int64_t ow_stride, int64_t count_include_pad, float in_scale,\n"
      "                                   int32_t in_zero_point, float out_scale, int32_t out_zero_point);" },
    { "spe_gather",
      "template <size_t element_bytes, typename Index>\n"
      "void spe_gather(const void * data, const void * indices, void * output, int64_t axis_extent,\n"
      "                int64_t axis_stride, int64_t data_step, int64_t index_step, int64_t output_step, int64_t count);" },
    { "spe_unary",
      "template <typename in_type, typename out_type, spe_unary_op op>\n"
      "void spe_unary(MEMREF_ARGDEF_STRIDEN(in_type, in, 1),\n"
      "               MEMREF_ARGDEF_STRIDEN(out_type, out, 1), int64_t size, void * config);" },
    { "spe_layernorm_nc",
      "template <typename in_type>\n"
      "void spe_layernorm_nc(void * in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride,\n"
      "                      void * gamma, int64_t gamma_offset, void * beta, int64_t beta_offset,\n"
      "                      void * out, int64_t out_offset, int64_t out_row_stride, int64_t out_chan_stride,\n"
      "                      int64_t n, int64_t c, float epsilon, void * workspace);" },
    { "spe_layernorm_quantize_nc",
      "template <typename in_type>\n"
      "void spe_layernorm_quantize_nc(void * in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride,\n"
      "                      void * gamma, int64_t gamma_offset, void * beta, int64_t beta_offset,\n"
      "                      void * out, int64_t out_offset, int64_t out_row_stride, int64_t out_chan_stride,\n"
      "                      int64_t n, int64_t c, float epsilon, float in_scale, int32_t in_zero_point,\n"
      "                      float out_scale, int32_t out_zero_point, void * workspace);" },
    { "spe_log_softmax_nc",
      "template <typename T>\n"
      "void spe_log_softmax_nc(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),\n"
      "    MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2), int64_t c, int64_t n, void * workspace);",
      SpeKernelScope::kSpeKernelExt },
    { "spe_log_softmax_cn",
      "template <typename T>\n"
      "void spe_log_softmax_cn(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),\n"
      "    MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2), int64_t c, int64_t n, void * workspace);",
      SpeKernelScope::kSpeKernelExt },
    { "spe_softmax_nc",
      "template <typename T>\n"
      "void spe_softmax_nc(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),\n"
      "    MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2), int64_t c, int64_t n, void * workspace);",
      SpeKernelScope::kSpeKernelExt },
    { "spe_softmax_cn",
      "template <typename T>\n"
      "void spe_softmax_cn(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),\n"
      "    MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2), int64_t c, int64_t n, void * workspace);",
      SpeKernelScope::kSpeKernelExt },
    { "spe_direct_conv2d_pack",
      "template <class Dst>\n"
      "void spe_direct_conv2d_pack(const typename Dst::raw_elem_t * data_im,\n"
      " Dst dst,\n"
      " std::array<int64_t, 2> i_size,\n"
      " std::array<int64_t, 2> i_stride,\n"
      " std::array<int64_t, 2> o_start,\n"
      " std::array<int64_t, 3> o_size,\n"
      " int64_t pad_t,\n"
      " int64_t pad_l,\n"
      " int64_t input_channels,\n"
      " const typename Dst::raw_elem_t * pad);" },
    { "spe_conv2d_transpose_mmt4d_pack_weight",
      "template <class Dst>\n"
      "void spe_conv2d_transpose_mmt4d_pack_weight(const typename Dst::raw_elem_t * weight,\n"
      " Dst dst,\n"
      " int64_t ic,\n"
      " int64_t oc,\n"
      " int64_t kh,\n"
      " int64_t kw,\n"
      " int64_t group);" },
    { "spe_col2im_2d_nc",
      "template <typename in_type, typename out_type, size_t kh, size_t kw, size_t sh, size_t sw>\n"
      "void spe_col2im_2d_nc(const in_type* data_col, out_type* data_acc,\n"
      "    std::array<int64_t, 2> input_size, std::array<int64_t, 2> col_start,\n"
      "    std::array<int64_t, 2> col_size, std::array<int64_t, 3> col_stride,\n"
      "    int64_t tap_start, int64_t tap_count, std::array<int64_t, 2> output_start,\n"
      "    std::array<int64_t, 2> output_size, std::array<int64_t, 2> acc_stride,\n"
      "    int64_t channels, int64_t pad_t, int64_t pad_l);" },
    { "spe_col2im_2d_nc_common",
      "template <typename in_type, typename out_type>\n"
      "void spe_col2im_2d_nc_common(const in_type* data_col, out_type* data_acc,\n"
      "    std::array<int64_t, 2> input_size, std::array<int64_t, 2> col_start,\n"
      "    std::array<int64_t, 2> col_size, std::array<int64_t, 3> col_stride,\n"
      "    int64_t tap_start, int64_t tap_count, std::array<int64_t, 2> output_start,\n"
      "    std::array<int64_t, 2> output_size, std::array<int64_t, 2> acc_stride,\n"
      "    int64_t channels, int64_t kh, int64_t kw, int64_t sh, int64_t sw,\n"
      "    int64_t dh, int64_t dw, int64_t pad_t, int64_t pad_l);" },
    { "spe_conv2d_transpose_finalize_quantize",
      "void spe_conv2d_transpose_finalize_quantize(const int32_t* acc, const float* bias, const float* scale, int8_t* output,\n"
      "    std::array<int64_t, 2> output_size, std::array<int64_t, 2> acc_stride,\n"
      "    std::array<int64_t, 2> output_stride, int64_t channels, int8_t output_zero_point);" },
    { "spe_conv2d_transpose_finalize",
      "template <typename T>\n"
      "void spe_conv2d_transpose_finalize(const float* acc, const float* bias, T* output,\n"
      "    std::array<int64_t, 2> output_size, std::array<int64_t, 2> acc_stride,\n"
      "    std::array<int64_t, 2> output_stride, int64_t channels,\n"
      "    float clip_min, float clip_max);" },
    { "spe_im2col_2d_nc",
      "template <typename T, size_t kh, size_t kw, size_t sh, size_t sw>\n"
      "void spe_im2col_2d_nc(void * data_im, void * data_col, std::array<int64_t, 2> i_size,\n"
      "                      std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_start,\n"
      "                      std::array<int64_t, 2> o_size, int64_t pad_t, int64_t pad_l,\n"
      "                      int64_t group_channels, int64_t input_channels, void * pad);" },
    { "spe_im2col_2d_nc_common",
      "template <typename T>\n"
      "void spe_im2col_2d_nc_common(void * data_im, void * data_col, std::array<int64_t, 2> i_size,\n"
      "                             std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_start,\n"
      "                             std::array<int64_t, 2> o_size, int64_t kh, int64_t kw, int64_t sh,\n"
      "                             int64_t sw, int64_t dh, int64_t dw, int64_t pad_t, int64_t pad_l,\n"
      "                             int64_t group_channels, int64_t input_channels, void * pad);" },
    { "spe_conv2d_dw_nc",
      "template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh,\n"
      "          size_t dw, size_t epilogue_type>\n"
      "void spe_conv2d_dw_nc(const T * const * input_rows, void * weight, void * out,\n"
      "                         int64_t input_row_count, int64_t valid_w_begin, int64_t valid_w_end,\n"
      "                         int64_t iw_stride, int64_t cin, int64_t oh, int64_t ow,\n"
      "                         int64_t oh_stride, int64_t ow_stride, void * epilogue, void * pad);" },
    { "spe_conv2d_dw_nc_common",
      "template <typename T, size_t nb, size_t epilogue_type>\n"
      "void spe_conv2d_dw_nc_common(const T * const * input_rows, void * weight, void * out,\n"
      "                             int64_t input_row_count, int64_t valid_w_begin, int64_t valid_w_end,\n"
      "                             int64_t iw_stride, int64_t cin, int64_t oh, int64_t ow,\n"
      "                             int64_t oh_stride, int64_t ow_stride, int64_t kh, int64_t kw,\n"
      "                             int64_t sh, int64_t sw, int64_t dh, int64_t dw,\n"
      "                             void * epilogue, void * pad);" },
    { "spe_conv2d_gdw_nc",
      "template <typename T, size_t nb, size_t mult, size_t epilogue_type>\n"
      "void spe_conv2d_gdw_nc(const T * const * input_rows, void * weight, void * out,\n"
      "                       int64_t input_row_count, int64_t valid_w_begin, int64_t valid_w_end,\n"
      "                       int64_t iw_stride, int64_t cin, int64_t oh, int64_t ow,\n"
      "                       int64_t oh_stride, int64_t ow_stride, int64_t kh, int64_t kw,\n"
      "                       int64_t sh, int64_t sw, int64_t dh, int64_t dw,\n"
      "                       void * epilogue, void * pad);" },
    { "spe_pool2d_avg_nc",
      "template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh,\n"
      "          size_t dw, size_t epilogue_type>\n"
      "void spe_pool2d_avg_nc(const T * const * input_rows, void * out, int64_t input_row_count,\n"
      "                          int64_t valid_w_begin, int64_t valid_w_end, int64_t iw_stride,\n"
      "                          int64_t cin, int64_t oh, int64_t ow, int64_t oh_stride,\n"
      "                          int64_t ow_stride, int64_t count_include_pad);" },
    { "spe_pool2d_max_nc",
      "template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh,\n"
      "          size_t dw, size_t epilogue_type>\n"
      "void spe_pool2d_max_nc(const T * const * input_rows, void * out, int64_t input_row_count,\n"
      "                          int64_t valid_w_begin, int64_t valid_w_end, int64_t iw_stride,\n"
      "                          int64_t cin, int64_t oh, int64_t ow, int64_t oh_stride,\n"
      "                          int64_t ow_stride);" },
    { "spe_mv_v2",
      "template <class V, class W, class Out, size_t epilogue_type>\n"
      "typename MvSignature<V, W>::type spe_mv_v2(V vec_view, W weight_view,\n"
      "    const typename MvBiasTrait<W>::type * bias, Out * out, int64_t k, int64_t m, void * epilogue);" },
    { "spe_resize2d_linear_nc",
      "template <typename T, size_t nb,\n"
      "          mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>\n"
      "void spe_resize2d_linear_nc(void * in, void * out, int64_t cin,\n"
      "                            std::array<int64_t, 2> i_full, std::array<int64_t, 2> o_full,\n"
      "                            std::array<int64_t, 2> i_view, std::array<int64_t, 2> i_origin,\n"
      "                            std::array<int64_t, 2> o_start, std::array<int64_t, 2> o_size,\n"
      "                            std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_stride);" },
    { "spe_resize2d_nearest_nc",
      "template <typename T, size_t nb,\n"
      "          mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode,\n"
      "          spe_resize2d_nearest_mode nearest_mode>\n"
      "void spe_resize2d_nearest_nc(void * in, void * out, int64_t cin,\n"
      "                             std::array<int64_t, 2> i_full, std::array<int64_t, 2> o_full,\n"
      "                             std::array<int64_t, 2> i_view, std::array<int64_t, 2> i_origin,\n"
      "                             std::array<int64_t, 2> o_start, std::array<int64_t, 2> o_size,\n"
      "                             std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_stride);" },
    { "spe_conv2d_mmt4d_pack_weight",
      "template <class Dst>\n"
      "void spe_conv2d_mmt4d_pack_weight(const typename Dst::raw_elem_t * weight,\n"
      " Dst dst,\n"
      " int64_t ic, \n"
      " int64_t kh,\n"
      " int64_t kw,\n"
      " int64_t oc, \n"
      " int64_t group, \n"
      " int64_t nc_start, \n"
      " int64_t nc_count,\n"
      " const typename Dst::raw_elem_t * pad);" },
    { "spe_direct_conv2d_pack_weight",
      "template <class Dst>\n"
      "void spe_direct_conv2d_pack_weight(const typename Dst::raw_elem_t * weight,\n"
      " Dst dst,\n"
      " int64_t oc, \n"
      " int64_t ic, \n"
      " int64_t kh,\n"
      " int64_t kw,\n"
      " int64_t group, \n"
      " int64_t nc_start, \n"
      " int64_t nc_count,\n"
      " const typename Dst::raw_elem_t * pad);" },
    { "spe_conv2d_dw_pack_weight",
      "template <typename T>\n"
      "void spe_conv2d_dw_pack_weight(void * weight, void * packed, int64_t ic, int64_t kh, int64_t kw,\n"
      "                               int64_t nb);" },
    { "spe_conv2d_gdw_pack_weight",
      "template <typename T>\n"
      "void spe_conv2d_gdw_pack_weight(void * weight, void * packed, int64_t ic, int64_t kh, int64_t kw,\n"
      "                                int64_t nb, int64_t multiplier);" },
    { "spe_conv2d_expand_mmt4d_pack_weight",
      "template <class Dst>\n"
      "void spe_conv2d_expand_mmt4d_pack_weight(const typename Dst::raw_elem_t * weight,\n"
      " Dst dst,\n"
      " int64_t ic,\n"
      " int64_t ic_expand,\n"
      " int64_t kh,\n"
      " int64_t kw,\n"
      " int64_t kw_expand,\n"
      " int64_t oc,\n"
      " int64_t nc_start,\n"
      " int64_t nc_count,\n"
      " const typename Dst::raw_elem_t * pad);" },
    { "spe_reduce_nc",
      "template <typename in_type, typename out_type, spe_reduce_op op>\n"
      "void spe_reduce_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),\n"
      "    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t c, int64_t n);" },
    { "spe_reduce_cn",
      "template <typename in_type, typename out_type, spe_reduce_op op>\n"
      "void spe_reduce_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),\n"
      "    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t c, int64_t n);" },
    { "spe_reduce_quantize_nc",
      "template <typename in_type, typename out_type, spe_reduce_op op>\n"
      "void spe_reduce_quantize_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),\n"
      "    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t c, int64_t n,\n"
      "    float in_scale, int32_t in_zero_point, float out_scale, int32_t out_zero_point);" },
    { "spe_reduce_quantize_cn",
      "template <typename in_type, typename out_type, spe_reduce_op op>\n"
      "void spe_reduce_quantize_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),\n"
      "    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t c, int64_t n,\n"
      "    float in_scale, int32_t in_zero_point, float out_scale, int32_t out_zero_point);" },
};

std::string FindKernelDecl(const std::string & func_name, SpeKernelScope scope) {
    for (const auto & entry : kKernelDecls) {
        if (entry.func_name == func_name && (!entry.scope || *entry.scope == scope)) {
            return std::string(entry.decl);
        }
    }
    return {};
}

const char * ArchName(SpeKernelArch arch) {
    switch (arch) {
        case SpeKernelArch::kScalar:
            return "scalar";
        case SpeKernelArch::kRvv:
            return "rvv";
        case SpeKernelArch::kIme1:
            return "ime1";
        case SpeKernelArch::kIme2:
            return "ime2";
    }
    return "scalar";
}

const char * ScopeName(SpeKernelScope scope) {
    return scope == SpeKernelScope::kSpeKernelExt ? "spekernel_ext" : "spekernel";
}

}  // namespace

std::string SpeKernelEmitCDecls(const std::vector<SpeKernelEmitCUse> & uses) {
    // Core mlir::speir::spekernel declarations (including v2 kernels,
    // MEMREF_ARGDEF_* macros, and spe_kernel_block_* tags) come from
    // spe_kernel_decl.h; emit only spekernel_ext declarations here.
    std::set<std::tuple<int, int, std::string>> ordered;
    for (const auto & use : uses) {
        if (use.ns.scope == SpeKernelScope::kSpeKernel) {
            continue;
        }
        ordered.emplace(static_cast<int>(use.ns.scope), static_cast<int>(use.ns.arch), use.func_name);
    }

    std::string out;
    out +=
        "// --- on-demand kernel-ext ABI (keep in sync with spe_kernel_ext.h --------\n"
        "// --- and the SPE registry; core spekernel comes from spe_kernel_decl.h) --\n\n";

    // Resize nearest-mode and logical/bitwise op tokens named by ext kernel templates.
    out +=
        "namespace mlir::speir::spekernel_ext {\n"
        "template <class V, class W> struct MvSignature : std::enable_if<\n"
        "    std::is_same_v<V, mlir::speir::ConstPackedPtr<typename W::raw_elem_t, mlir::speir::Tile2D<1, 1>>> &&\n"
        "    std::is_const_v<typename W::elem_t>> {};\n"
        "template<class W> struct MvBiasTrait { using type=std::conditional_t<std::is_same_v<typename W::raw_elem_t,int8_t>,float,typename W::raw_elem_t>; };\n"
        "enum class spe_resize2d_nearest_mode : size_t {\n"
        "    NEAREST_MODE_FLOOR              = 0,\n"
        "    NEAREST_MODE_ROUND_PREFER_FLOOR = 1,\n"
        "};\n"
        "enum class spe_logical_op : int64_t {\n"
        "    Not = 0,\n"
        "    And = 1,\n"
        "    Or  = 2,\n"
        "    Xor = 3,\n"
        "};\n"
        "enum class spe_bitwise_op : int64_t {\n"
        "    Not        = 0,\n"
        "    And        = 1,\n"
        "    Or         = 2,\n"
        "    Xor        = 3,\n"
        "    ShiftLeft  = 4,\n"
        "    ShiftRight = 5,\n"
        "};\n"
        "}  // namespace mlir::speir::spekernel_ext\n\n";

    // Group the requested declarations by scope/arch and emit one namespace
    // block per non-empty group.
    int current_scope = -1;
    int current_arch  = -1;
    for (const auto & [scope, arch, func_name] : ordered) {
        const std::string decl = FindKernelDecl(func_name, static_cast<SpeKernelScope>(scope));
        if (decl.empty()) {
            continue;
        }
        if (scope != current_scope || arch != current_arch) {
            if (current_scope != -1) {
                out += "}  // namespace mlir::speir::";
                out += ScopeName(static_cast<SpeKernelScope>(current_scope));
                out += "::";
                out += ArchName(static_cast<SpeKernelArch>(current_arch));
                out += "\n\n";
            }
            current_scope = scope;
            current_arch  = arch;
            out += "namespace mlir::speir::";
            out += ScopeName(static_cast<SpeKernelScope>(scope));
            out += "::";
            out += ArchName(static_cast<SpeKernelArch>(arch));
            out += " {\n";
        }
        out += decl;
        out += "\n";
    }
    if (current_scope != -1) {
        out += "}  // namespace mlir::speir::";
        out += ScopeName(static_cast<SpeKernelScope>(current_scope));
        out += "::";
        out += ArchName(static_cast<SpeKernelArch>(current_arch));
        out += "\n";
    }
    return out;
}

}  // namespace backends
}  // namespace cinn
