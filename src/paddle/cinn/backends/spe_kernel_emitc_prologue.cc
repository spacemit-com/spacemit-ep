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
    { "spe_gather",
      "template <size_t element_bytes, typename Index>\n"
      "void spe_gather(const void * data, const void * indices, void * output, int64_t axis_extent,\n"
      "                int64_t axis_stride, int64_t data_step, int64_t index_step, int64_t output_step, int64_t count);" },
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
    { "spe_conv2d_transpose_mmt4d_pack_weight",
      "template <class Dst>\n"
      "void spe_conv2d_transpose_mmt4d_pack_weight(const typename Dst::raw_elem_t * weight,\n"
      " Dst dst,\n"
      " int64_t ic,\n"
      " int64_t oc,\n"
      " int64_t kh,\n"
      " int64_t kw,\n"
      " int64_t group);" },
    { "spe_mv_v2",
      "template <class V, class W, class Out, size_t epilogue_type>\n"
      "typename MvSignature<V, W>::type spe_mv_v2(V vec_view, W weight_view,\n"
      "    const typename MvBiasTrait<W>::type * bias, Out * out, int64_t k, int64_t m, void * epilogue);" },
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

    // Logical/bitwise op tokens named by ext kernel templates.
    out +=
        "namespace mlir::speir::spekernel_ext {\n"
        "template <class V, class W> struct MvSignature : std::enable_if<\n"
        "    std::is_same_v<V, mlir::speir::ConstPackedPtr<typename W::raw_elem_t, mlir::speir::Tile2D<1, 1>>> &&\n"
        "    std::is_const_v<typename W::elem_t>> {};\n"
        "template<class W> struct MvBiasTrait { using type=std::conditional_t<std::is_same_v<typename W::raw_elem_t,int8_t>,float,typename W::raw_elem_t>; };\n"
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
