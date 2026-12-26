// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/backends/kernel_abi.h"

#include <sstream>
#include <string>

#include "core/pointwise_ops.h"
#include "paddle/cinn/ir/ir.h"
#include "paddle/common/enforce.h"
#include "spe_kernel_cxx.h"
#include "spert_arch_info.h"

namespace cinn::backends {

namespace {

using ::mlir::speir::spekernel::spe_binary_op;
using ::mlir::speir::spekernel::spe_unary_op;

int IntAttr(const ir::Call * op, const char * key, int fallback = 0) {
    const auto it = op->attrs.find(key);
    if (it == op->attrs.end()) return fallback;
    PADDLE_ENFORCE_EQ(std::holds_alternative<int>(it->second), true,
                      ::common::errors::InvalidArgument("SPE attr %s must be int", key));
    return std::get<int>(it->second);
}

std::string StringAttr(const ir::Call * op, const char * key, std::string fallback = {}) {
    const auto it = op->attrs.find(key);
    if (it == op->attrs.end()) return fallback;
    PADDLE_ENFORCE_EQ(std::holds_alternative<std::string>(it->second), true,
                      ::common::errors::InvalidArgument("SPE attr %s must be string", key));
    return std::get<std::string>(it->second);
}

std::string BoolToken(int value) { return value != 0 ? "true" : "false"; }

// Map the lowering's `spe.epilogue_type` bit set to the spine-kernel token of
// the SAME value. NONE is 1 (not 0) and the fused ADD_BIAS|MINMAXCLIP pack is
// 136, so a "nonzero means clip" fold would silently pick the wrong template
// instantiation.
std::string EpilogueToken(const ir::Call * op, int fallback = 0) {
    const int value = IntAttr(op, "spe.epilogue_type", fallback);
    if (value == static_cast<int>(EPILOGUE_TYPE_NONE)) return "EPILOGUE_TYPE_NONE";
    if (value == static_cast<int>(EPILOGUE_TYPE_MINMAXCLIP)) return "EPILOGUE_TYPE_MINMAXCLIP";
    if (value == static_cast<int>(EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)) return "EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP";
    if (value == static_cast<int>(EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP)) return "EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP";
    if (value == static_cast<int>(EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)) return "EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT";
    if (value == static_cast<int>(EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)) return "EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT";
    if (value == static_cast<int>(EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT)) return "EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT";
    if (value == static_cast<int>(EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT)) return "EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT";
    if (value == static_cast<int>(EPILOGUE_TYPE_MINMAXCLIP_REQUANT)) return "EPILOGUE_TYPE_MINMAXCLIP_REQUANT";
    if (value == static_cast<int>(EPILOGUE_TYPE_MINMAXCLIP_DEQUANT)) return "EPILOGUE_TYPE_MINMAXCLIP_DEQUANT";
    PADDLE_THROW(::common::errors::InvalidArgument("unsupported SPE epilogue type %d", value));
}

std::string Block(int mb, int nb, int kb) {
    return "spe_kernel_block_m" + std::to_string(mb) + "n" + std::to_string(nb) + "k" + std::to_string(kb);
}

// Map the lowering's `spe.coordinate_mode` / `spe.nearest_mode` ints to the
// qualified enum tokens of the resize2d template non-type parameters. Values
// follow spe_resize_op_coordinate_mode / spe_resize2d_nearest_mode; anything
// else fails loud rather than silently picking the wrong instantiation.
std::string CoordModeToken(const ir::Call * op) {
    const int value = IntAttr(op, "spe.coordinate_mode", 0);
    if (value == 0) return "mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC";
    if (value == 1) return "mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL";
    PADDLE_THROW(::common::errors::InvalidArgument("unsupported SPE coordinate mode %d", value));
}

std::string NearestModeToken(const ir::Call * op) {
    const int value = IntAttr(op, "spe.nearest_mode", 0);
    if (value == 0) return "mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR";
    if (value == 1) return "mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR";
    PADDLE_THROW(::common::errors::InvalidArgument("unsupported SPE nearest mode %d", value));
}

SpeKernelNs SelectMemcpy(SpeKernelTarget arch, const ir::Call *) { return SelectSpeMemcpyNs(arch); }
SpeKernelNs SelectMemcpy2d(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeMemcpy2dNs(arch, SpeElementBytes(StringAttr(op, "spe.dtype", "float")));
}
SpeKernelNs SelectMemcpy2dQuantize(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeMemcpy2dQuantizeNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "int8_t")));
}
SpeKernelNs SelectFillN(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeFillNNs(arch, IntAttr(op, "spe.element_bytes", 4));
}
SpeKernelNs SelectCast(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeCastNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                           SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", "float")));
}
SpeKernelNs SelectPermute(SpeKernelTarget arch, const ir::Call * op) {
    const int bytes = SpeElementBytes(StringAttr(op, "spe.dtype", "float"));
    const int vector_only = IntAttr(op, "spe.permute_vector_only", 0);
    PADDLE_ENFORCE_EQ(vector_only == 0 || vector_only == 1, true,
                      ::common::errors::InvalidArgument("permute vector-only attribute must be zero or one"));
    if (vector_only) {
        PADDLE_ENFORCE_EQ(bytes, 1,
                          ::common::errors::InvalidArgument("permute vector-only algorithm requires one-byte elements"));
        // The direct algorithm preserves arbitrary matrix row pitches. Clear
        // only matrix extensions; compiled RVV/scalar availability still owns
        // dispatch, while staged and unmarked calls keep their original target.
        SpineArchInfoDef vector_arch{};
        vector_arch.value = arch.arch;
        vector_arch.fields.core_ext_info.fields.ime = 0;
        arch.arch = vector_arch.value;
    }
    return SelectSpePermuteNs(arch, bytes);
}
SpeKernelNs SelectBinary(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    // The vector-scalar instantiation (template tail parameter true) is a
    // SEPARATE registered artifact: the selector must key on the lowering's
    // `spe.vector_scalar` broadcast flag or the emitted call would name an
    // instantiation that was never retained.
    return SelectSpeBinaryNs(arch, dtype, dtype, dtype,
                             SpeKernelBinaryOpId(StringAttr(op, "spe.semantic", "")),
                             IntAttr(op, "spe.vector_scalar", 0) != 0);
}
SpeKernelNs SelectUnary(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeUnaryNs(arch, dtype, dtype, SpeKernelUnaryOpId(StringAttr(op, "spe.semantic", "")));
}
SpeKernelNs SelectPack(SpeKernelTarget arch, const ir::Call * op) {
    const int bytes = SpeElementBytes(StringAttr(op, "spe.dtype", "float"));
    const auto * strides = op->read_args.size() > 1 ? op->read_args[1].As<ir::Call>() : nullptr;
    const bool known_strides = strides != nullptr && strides->name == "spe_array" && strides->read_args.size() == 2;
    // Derive the view contract from the lowering-owned byte strides. The
    // artifact selector knows which public instances support a strided or
    // unknown inner pitch and keeps legacy instances contiguous-only.
    const auto * inner = known_strides ? strides->read_args[1].As<ir::IntImm>() : nullptr;
    const auto * unsigned_inner = known_strides ? strides->read_args[1].As<ir::UIntImm>() : nullptr;
    const bool contiguous = (inner != nullptr && inner->value == bytes) ||
                            (unsigned_inner != nullptr && unsigned_inner->value == static_cast<uint64_t>(bytes));
    return SelectSpePackNs(arch, bytes, IntAttr(op, "spe.mb", 1),
                           IntAttr(op, "spe.kb", 1), IntAttr(op, "spe.perm_inner", 0) != 0,
                           IntAttr(op, "spe.perm_outer", 0) != 0, contiguous);
}
SpeKernelNs SelectIm2colPack2d(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeIm2colPack2dNs(arch, SpeElementBytes(StringAttr(op, "spe.dtype", "int8_t")),
                                   IntAttr(op, "spe.mb", 16), IntAttr(op, "spe.nb", 16), IntAttr(op, "spe.kh", 1),
                                   IntAttr(op, "spe.kw", 1), IntAttr(op, "spe.sh", 1), IntAttr(op, "spe.sw", 1),
                                   IntAttr(op, "spe.dh", 1), IntAttr(op, "spe.dw", 1));
}
SpeKernelNs SelectDirectPack(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeConv2dDirectPackNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")), IntAttr(op, "spe.mb", 16), IntAttr(op, "spe.kb", 8));
}
SpeKernelNs SelectDirect(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeDirectConv2dNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
// v2 row-table window kernels: the full effective geometry (dh/dw) rides the
// selector so a dilated call never resolves to a dense-tap artifact.
SpeKernelNs SelectDwV2(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeConv2dDwNcV2Ns(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                                   IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.kh", 1), IntAttr(op, "spe.kw", 1),
                                   IntAttr(op, "spe.sh", 1), IntAttr(op, "spe.sw", 1), IntAttr(op, "spe.dh", 1),
                                   IntAttr(op, "spe.dw", 1), IntAttr(op, "spe.epilogue_type", 0));
}
SpeKernelNs SelectDwCommon(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeConv2dDwNcCommonNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                                       IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.epilogue_type", 0));
}
SpeKernelNs SelectGdwNc(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeConv2dGdwNcNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                                  IntAttr(op, "spe.nb", 16), IntAttr(op, "spe.mult", 2),
                                  IntAttr(op, "spe.epilogue_type", 0));
}
SpeKernelNs SelectPoolV2(SpeKernelTarget arch, const ir::Call * op, bool average, bool quantized_average) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", quantized_average ? "int8_t" : "float"));
    const int nb = IntAttr(op, "spe.nb", 1);
    const int kh = IntAttr(op, "spe.kh", 1), kw = IntAttr(op, "spe.kw", 1);
    const int sh = IntAttr(op, "spe.sh", 1), sw = IntAttr(op, "spe.sw", 1);
    const int dh = IntAttr(op, "spe.dh", 1), dw = IntAttr(op, "spe.dw", 1);
    const int epilogue = IntAttr(op, "spe.epilogue_type", 0);
    // Default can still choose a runtime-geometry ND window. EmitC needs
    // the exact fixed template, including scalar-only AvgPool instances.
    PADDLE_ENFORCE_EQ((!average || quantized_average == (dtype == static_cast<int>(SpeKernelDType::kInt8))) &&
                          SupportsSpePool2dNcV2(average, dtype, nb, kh, kw, sh, sw, dh, dw, epilogue),
                      true, ::common::errors::InvalidArgument("unavailable SPE Pool2D instance for {}", op->name));
    const auto select = quantized_average ? SelectSpePool2dAvgQuantizeNcV2Ns :
                        average ? SelectSpePool2dAvgNcV2Ns : SelectSpePool2dMaxNcV2Ns;
    return select(arch, dtype, nb, kh, kw, sh, sw, dh, dw, epilogue);
}
SpeKernelNs SelectPoolAvgV2(SpeKernelTarget arch, const ir::Call * op) {
    return SelectPoolV2(arch, op, true, false);
}
SpeKernelNs SelectPoolMaxV2(SpeKernelTarget arch, const ir::Call * op) {
    return SelectPoolV2(arch, op, false, false);
}
SpeKernelNs SelectGather(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeGatherNs(arch, IntAttr(op, "spe.element_bytes", 0),
                            SpeKernelDTypeId(StringAttr(op, "spe.index_dtype", "")));
}
SpeKernelNs SelectResize2dLinear(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeResize2dLinearNcNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                                       IntAttr(op, "spe.nb", 32), IntAttr(op, "spe.coordinate_mode", 0));
}
SpeKernelNs SelectResize2dNearest(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeResize2dNearestNcNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                                        IntAttr(op, "spe.nb", 32), IntAttr(op, "spe.coordinate_mode", 0),
                                        IntAttr(op, "spe.nearest_mode", 0));
}
SpeKernelNs SelectReduceAvgCn(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceAvgCnNs(arch, dtype, dtype, EPILOGUE_TYPE_MINMAXCLIP);
}
SpeKernelNs SelectReduceSumCn(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceSumCnNs(arch, dtype, dtype, EPILOGUE_TYPE_MINMAXCLIP);
}
SpeKernelNs SelectReduceMaxCn(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceMaxCnNs(arch, dtype, dtype, EPILOGUE_TYPE_NONE);
}
SpeKernelNs SelectReduceAvgNc(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceAvgNcNs(arch, dtype, dtype, EPILOGUE_TYPE_MINMAXCLIP);
}
SpeKernelNs SelectReduceSumNc(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceSumNcNs(arch, dtype, dtype, EPILOGUE_TYPE_MINMAXCLIP);
}
SpeKernelNs SelectReduceMaxNc(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceMaxNcNs(arch, dtype, dtype, EPILOGUE_TYPE_NONE);
}
SpeKernelNs SelectReduceNcExt(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeReduceNcExtNs(arch, SpeKernelDTypeId(dtype), SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)),
                                  SpeKernelReduceOpId(StringAttr(op, "spe.semantic", "")));
}
SpeKernelNs SelectReduceCnExt(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeReduceCnExtNs(arch, SpeKernelDTypeId(dtype), SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)),
                                  SpeKernelReduceOpId(StringAttr(op, "spe.semantic", "")));
}
SpeKernelNs SelectReduceQuantizeNc(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "int8_t");
    return SelectSpeReduceQuantizeNcNs(arch, SpeKernelDTypeId(dtype),
                                       SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)),
                                       SpeKernelReduceOpId(StringAttr(op, "spe.semantic", "")));
}
SpeKernelNs SelectReduceQuantizeCn(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "int8_t");
    return SelectSpeReduceQuantizeCnNs(arch, SpeKernelDTypeId(dtype),
                                       SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)),
                                       SpeKernelReduceOpId(StringAttr(op, "spe.semantic", "")));
}
SpeKernelNs SelectSoftmaxNc(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeSoftmaxNcNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
SpeKernelNs SelectSoftmaxCn(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeSoftmaxCnNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
SpeKernelNs SelectSoftmaxExt(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeSoftmaxExtNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
SpeKernelNs SelectLogSoftmaxNc(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeLogSoftmaxNcNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
SpeKernelNs SelectLogSoftmaxCn(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeLogSoftmaxCnNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
SpeKernelNs SelectMv(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeMvNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.lhs_dtype", dtype)),
                         SpeKernelDTypeId(StringAttr(op, "spe.rhs_dtype", dtype)),
                         SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)),
                         IntAttr(op, "spe.epilogue_type", 0), IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.kb", 1),
                         IntAttr(op, "spe.perm_inner", 0));
}
SpeKernelNs SelectMmt4d(SpeKernelTarget arch, const ir::Call * op) {
    const int  dtype      = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    const bool perm_inner = IntAttr(op, "spe.perm_inner", 0) != 0;
    return SelectSpeMmt4dNs(arch, dtype, dtype, dtype, IntAttr(op, "spe.mb", 16), IntAttr(op, "spe.nb", 1),
                            IntAttr(op, "spe.kb", 1), perm_inner,
                            IntAttr(op, "spe.epilogue_type", EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));
}
SpeKernelNs SelectMmt4dAdd(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeMmt4dAddNs(arch, dtype, dtype, dtype, IntAttr(op, "spe.mb", 16), IntAttr(op, "spe.nb", 1),
                               IntAttr(op, "spe.kb", 1), IntAttr(op, "spe.perm_inner", 0) != 0,
                               IntAttr(op, "spe.epilogue_type", EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));
}
SpeKernelNs SelectMmt4dAddQuantize(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "int8_t"));
    const auto out = SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", StringAttr(op, "spe.dtype", "int8_t")));
    return SelectSpeMmt4dAddQuantizeNs(arch, dtype, dtype, out, IntAttr(op, "spe.mb", 16), IntAttr(op, "spe.nb", 32),
                                       IntAttr(op, "spe.kb", 16),
                                       IntAttr(op, "spe.epilogue_type", EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT));
}
SpeKernelNs SelectIm2col(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeIm2col2dNcNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")), IntAttr(op, "spe.kh", 1),
                                 IntAttr(op, "spe.kw", 1), IntAttr(op, "spe.sh", 1), IntAttr(op, "spe.sw", 1));
}
SpeKernelNs SelectIm2colCommon(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeIm2col2dNcCommonNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
SpeKernelNs SelectCol2im(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeCol2im2dNcNs(arch, SpeKernelDTypeId(dtype),
        SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)),
        IntAttr(op, "spe.kh", 1), IntAttr(op, "spe.kw", 1), IntAttr(op, "spe.sh", 1), IntAttr(op, "spe.sw", 1));
}
SpeKernelNs SelectCol2imCommon(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeCol2im2dNcCommonNs(arch, SpeKernelDTypeId(dtype),
        SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)));
}
SpeKernelNs SelectTransposeFinalizeQuantize(SpeKernelTarget arch, const ir::Call *) {
    return SelectSpeConv2dTransposeFinalizeQuantizeNs(arch);
}
SpeKernelNs SelectTransposePackWeight(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeConv2dTransposeMmt4dPackWeightNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
        IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.kb", 1), IntAttr(op, "spe.perm_inner", 0) != 0);
}
SpeKernelNs SelectTransposeFinalize(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeConv2dTransposeFinalizeNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
// Init-phase weight pack transforms (spine_init prologue). They live in the
// spekernel_ext namespace and always select a host-safe (scalar) artifact.
SpeKernelNs SelectMmt4dPackWeight(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeConv2dMmt4dPackWeightNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                                             IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.kb", 1),
                                             IntAttr(op, "spe.perm_inner", 0) != 0);
}
SpeKernelNs SelectExpandMmt4dPackWeight(SpeKernelTarget arch, const ir::Call * op) {
    // The expanded variant reads the ORIGINAL [oc,ic,kh,kw] initializer and
    // zero-fills the added reduction lanes while packing; ic_expand/kw_expand
    // are runtime arguments and do not select the instantiation.
    return SelectSpeConv2dExpandMmt4dPackWeightNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                                                  IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.kb", 1),
                                                  IntAttr(op, "spe.perm_inner", 0) != 0);
}
SpeKernelNs SelectDirectPackWeight(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeConv2dDirectPackWeightNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                                             IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.kb", 1));
}
SpeKernelNs SelectDwPackWeight(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeConv2dDwPackWeightNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
SpeKernelNs SelectGdwPackWeight(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeConv2dGdwPackWeightNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}

SpeKernelNs SelectQuantize(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeQuantizeNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                              SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", "int8_t")));
}
SpeKernelNs SelectBinaryQuantize(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "int8_t"));
    return SelectSpeBinaryQuantizeNs(arch, dtype, dtype, dtype,
                                    SpeKernelBinaryOpId(StringAttr(op, "spe.semantic", "")),
                                    IntAttr(op, "spe.vector_scalar", 0) != 0);
}
SpeKernelNs SelectUnaryQuantize(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "int8_t"));
    return SelectSpeUnaryQuantizeNs(arch, dtype, dtype, SpeKernelUnaryOpId(StringAttr(op, "spe.semantic", "")));
}
SpeKernelNs SelectMmt4dQuantize(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "int8_t"));
    const auto out = SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", StringAttr(op, "spe.dtype", "int8_t")));
    return SelectSpeMmt4dQuantizeNs(arch, dtype, dtype, out, IntAttr(op, "spe.mb", 16),
                                   IntAttr(op, "spe.nb", 32), IntAttr(op, "spe.kb", 16),
                                   IntAttr(op, "spe.epilogue_type", EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT));
}
SpeKernelNs SelectDirectQuantize(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeDirectConv2dQuantizeNs(arch,
        SpeKernelDTypeId(StringAttr(op, "spe.dtype", "int8_t")),
        SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", "int8_t")),
        IntAttr(op, "spe.mb", 16), IntAttr(op, "spe.nb", 32), IntAttr(op, "spe.kb", 16),
        IntAttr(op, "spe.kh", 3), IntAttr(op, "spe.kw", 3),
        IntAttr(op, "spe.sh", 1), IntAttr(op, "spe.sw", 1),
        IntAttr(op, "spe.epilogue_type", EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT));
}
SpeKernelNs SelectColScale(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeColScaleNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype")),
                              SpeKernelDTypeId(StringAttr(op, "spe.out_dtype")));
}
SpeKernelNs SelectColsumColscaleHp(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeColsumColscaleHpNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype")),
                                      SpeKernelDTypeId(StringAttr(op, "spe.out_dtype")));
}
SpeKernelNs SelectColsum(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeColsumNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "int8_t")));
}
SpeKernelNs SelectLayernormQuantizeNc(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeLayernormQuantizeNcNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype")));
}
SpeKernelNs SelectLayernormNc(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeLayernormNcNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
SpeKernelNs SelectPoolAvgQuantize(SpeKernelTarget arch, const ir::Call * op) {
    return SelectPoolV2(arch, op, true, true);
}

SpeKernelNs SelectCast2D(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeCast2DNs(arch, SpeKernelDTypeId(dtype), SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)));
}
SpeKernelNs SelectClip2D(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeClip2DNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
SpeKernelNs SelectLogicalUnary2D(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeLogicalUnary2DNs(arch, SpeKernelLogicalOpId(StringAttr(op, "spe.semantic", "")));
}
SpeKernelNs SelectLogicalBinary2D(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeLogicalBinary2DNs(arch, SpeKernelLogicalOpId(StringAttr(op, "spe.semantic", "")));
}
SpeKernelNs SelectBitwiseUnary2D(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeBitwiseUnary2DNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "int32_t")),
                                     SpeKernelBitwiseOpId(StringAttr(op, "spe.semantic", "")));
}
SpeKernelNs SelectBitwiseBinary2D(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeBitwiseBinary2DNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "int32_t")),
                                      SpeKernelBitwiseOpId(StringAttr(op, "spe.semantic", "")));
}
std::string SpeLogicalOpEnum(const std::string & semantic) {
    const auto * op = ::spacemit::core::FindPointwise(semantic);
    PADDLE_ENFORCE_EQ(op && op->family == ::spacemit::core::PointwiseFamily::kLogical, true,
                      ::common::errors::InvalidArgument("unsupported SPE logical op %s", semantic));
    return std::string("mlir::speir::spekernel_ext::spe_logical_op::") + op->opcode;
}
std::string SpeBitwiseOpEnum(const std::string & semantic) {
    const auto * op = ::spacemit::core::FindPointwise(semantic);
    PADDLE_ENFORCE_EQ(op && op->family == ::spacemit::core::PointwiseFamily::kBitwise, true,
                      ::common::errors::InvalidArgument("unsupported SPE bitwise op %s", semantic));
    return std::string("mlir::speir::spekernel_ext::spe_bitwise_op::") + op->opcode;
}
SpeKernelNs SelectUnary2D(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeUnary2DNs(arch, SpeKernelDTypeId(dtype), SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)),
        SpeKernelUnaryOpId(StringAttr(op, "spe.semantic", "")));
}
SpeKernelNs SelectUnary2DQuantize(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeUnary2DQuantizeNs(arch, SpeKernelDTypeId(dtype), SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)),
        SpeKernelUnaryOpId(StringAttr(op, "spe.semantic", "")));
}
SpeKernelNs SelectBinary2D(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeBinary2DNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.lhs_dtype", dtype)),
        SpeKernelDTypeId(StringAttr(op, "spe.rhs_dtype", dtype)), SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)),
        SpeKernelBinaryOpId(StringAttr(op, "spe.semantic", "")));
}
SpeKernelNs SelectBinary2DQuantize(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeBinary2DQuantizeNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.lhs_dtype", dtype)),
        SpeKernelDTypeId(StringAttr(op, "spe.rhs_dtype", dtype)), SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)),
        SpeKernelBinaryOpId(StringAttr(op, "spe.semantic", "")));
}
SpeKernelNs SelectQuantize2D(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeQuantize2DNs(arch, SpeKernelDTypeId(dtype), SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)));
}
SpeKernelNs SelectDequantize2D(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeDequantize2DNs(arch, SpeKernelDTypeId(dtype), SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)));
}
SpeKernelNs SelectRequantize2D(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeRequantize2DNs(arch, SpeKernelDTypeId(dtype), SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)));
}

struct TemplateContext {
    std::string dtype;
    std::string lhs_dtype;
    std::string rhs_dtype;
    std::string out_dtype;
    int bytes{ 0 };
};

TemplateContext ReadTemplateContext(const ir::Call * op) {
    TemplateContext ctx;
    ctx.dtype = StringAttr(op, "spe.dtype", "float");
    ctx.lhs_dtype = StringAttr(op, "spe.lhs_dtype", ctx.dtype);
    ctx.rhs_dtype = StringAttr(op, "spe.rhs_dtype", ctx.dtype);
    ctx.out_dtype = StringAttr(op, "spe.out_dtype", ctx.dtype);
    ctx.bytes = SpeElementBytes(ctx.dtype);
    return ctx;
}

std::string EmptyTemplate(const ir::Call * op) {
    (void) ReadTemplateContext(op);
    return {};
}

std::string DtypeTemplate(const ir::Call * op) { return ReadTemplateContext(op).dtype; }

std::string DtypeOutDtypeTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    return ctx.dtype + ", " + ctx.out_dtype;
}

std::string ElementBytesTemplate(const ir::Call * op) { return std::to_string(ReadTemplateContext(op).bytes); }

std::string Logical2DTemplate(const ir::Call * op) {
    (void) ReadTemplateContext(op);
    return SpeLogicalOpEnum(StringAttr(op, "spe.semantic", ""));
}

std::string Bitwise2DTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    return ctx.dtype + ", " + SpeBitwiseOpEnum(StringAttr(op, "spe.semantic", ""));
}

std::string UnaryTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    return ctx.dtype + ", " + ctx.dtype + ", " + SpeUnaryOpEnum(StringAttr(op, "spe.semantic", ""));
}

std::string UnaryOutDtypeTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    return ctx.dtype + ", " + ctx.out_dtype + ", " + SpeUnaryOpEnum(StringAttr(op, "spe.semantic", ""));
}

std::string Binary2DTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    return ctx.lhs_dtype + ", " + ctx.rhs_dtype + ", " + ctx.out_dtype + ", " +
           SpeBinaryOpEnum(StringAttr(op, "spe.semantic", ""));
}

std::string BinaryTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    std::ostringstream out;
    out << ctx.dtype << ", " << ctx.dtype << ", " << ctx.dtype << ", "
        << SpeBinaryOpEnum(StringAttr(op, "spe.semantic", "")) << ", "
        << BoolToken(IntAttr(op, "spe.vector_scalar", 0));
    return out.str();
}

std::string BinaryQuantizeTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    std::ostringstream out;
    out << ctx.lhs_dtype << ", " << ctx.rhs_dtype << ", " << ctx.out_dtype << ", "
        << SpeBinaryOpEnum(StringAttr(op, "spe.semantic", "")) << ", "
        << BoolToken(IntAttr(op, "spe.vector_scalar", 0));
    return out.str();
}

std::string GatherTemplate(const ir::Call * op) {
    (void) ReadTemplateContext(op);
    std::ostringstream out;
    out << IntAttr(op, "spe.element_bytes", 0) << ", " << StringAttr(op, "spe.index_dtype", "");
    return out.str();
}

std::string FillNTemplate(const ir::Call * op) {
    (void) ReadTemplateContext(op);
    return std::to_string(IntAttr(op, "spe.element_bytes", 4));
}

std::string CastTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    return ctx.dtype + ", " + StringAttr(op, "spe.out_dtype", "float");
}

std::string ColsumTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    return ctx.dtype + ", " + StringAttr(op, "spe.out_dtype", "int32_t");
}

std::string QuantizeWithScaleTypeTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    return ctx.dtype + ", float, " + ctx.out_dtype;
}

std::string PackV2Template(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    const bool perm_inner = IntAttr(op, "spe.perm_inner", 0) != 0;
    const bool perm_outer = IntAttr(op, "spe.perm_outer", 0) != 0;
    std::ostringstream out;
    out << "mlir::speir::ConstPackedPtr<std::array<std::byte, " << ctx.bytes << ">, mlir::speir::Tile2D<1, 1>>, "
        << "mlir::speir::PackedPtr<std::array<std::byte, " << ctx.bytes << ">, mlir::speir::"
        << (perm_inner ? "Tile2D_T" : "Tile2D") << "<" << IntAttr(op, "spe.mb", 1) << ", "
        << IntAttr(op, "spe.kb", 1) << ">, mlir::speir::" << (perm_outer ? "ColMajor" : "RowMajor") << ">";
    return out.str();
}

std::string Im2colPack2dV2Template(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    std::ostringstream out;
    out << "mlir::speir::ConstPackedPtr<std::array<std::byte, " << ctx.bytes << ">, mlir::speir::Tile2D<1, 1>>, "
        << "mlir::speir::PackedPtr<std::array<std::byte, " << ctx.bytes << ">, mlir::speir::Tile2D<"
        << IntAttr(op, "spe.mb", 16) << ", " << IntAttr(op, "spe.nb", 16) << ">>, "
        << IntAttr(op, "spe.kh", 1) << ", " << IntAttr(op, "spe.kw", 1) << ", " << IntAttr(op, "spe.sh", 1)
        << ", " << IntAttr(op, "spe.sw", 1) << ", " << IntAttr(op, "spe.dh", 1) << ", " << IntAttr(op, "spe.dw", 1);
    return out.str();
}

std::string DirectPackTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    std::ostringstream out;
    out << ctx.dtype << ", " << IntAttr(op, "spe.mb", 16) << ", " << IntAttr(op, "spe.kb", 8);
    return out.str();
}

std::string WindowV2Template(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    std::ostringstream out;
    out << ctx.dtype << ", " << IntAttr(op, "spe.nb", 1) << ", " << IntAttr(op, "spe.kh", 1) << ", "
        << IntAttr(op, "spe.kw", 1) << ", " << IntAttr(op, "spe.sh", 1) << ", " << IntAttr(op, "spe.sw", 1) << ", "
        << IntAttr(op, "spe.dh", 1) << ", " << IntAttr(op, "spe.dw", 1) << ", " << EpilogueToken(op);
    return out.str();
}

std::string DwCommonTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    std::ostringstream out;
    out << ctx.dtype << ", " << IntAttr(op, "spe.nb", 1) << ", " << EpilogueToken(op);
    return out.str();
}

std::string GdwNcTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    std::ostringstream out;
    out << ctx.dtype << ", " << IntAttr(op, "spe.nb", 16) << ", " << IntAttr(op, "spe.mult", 2) << ", "
        << EpilogueToken(op);
    return out.str();
}

std::string ReduceExtTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    return ctx.dtype + ", " + ctx.out_dtype + ", " + SpeReduceOpEnum(StringAttr(op, "spe.semantic", ""));
}

std::string ReduceMinMaxClipTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    return ctx.dtype + ", " + ctx.dtype + ", EPILOGUE_TYPE_MINMAXCLIP";
}

std::string ReduceNoneTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    return ctx.dtype + ", " + ctx.dtype + ", EPILOGUE_TYPE_NONE";
}

std::string MvTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    std::ostringstream out;
    out << ctx.lhs_dtype << ", " << ctx.rhs_dtype << ", " << ctx.out_dtype << ", "
        << IntAttr(op, "spe.nb", 1) << ", " << IntAttr(op, "spe.kb", 1) << ", "
        << EpilogueToken(op) << ", " << BoolToken(IntAttr(op, "spe.perm_inner", 0));
    return out.str();
}

std::string Mmt4dV2Template(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    const int mb = IntAttr(op, "spe.mb", 16);
    const int nb = IntAttr(op, "spe.nb", 1);
    const int kb = IntAttr(op, "spe.kb", 1);
    const bool perm_inner = IntAttr(op, "spe.perm_inner", 0) != 0;
    std::ostringstream out;
    out << "mlir::speir::ConstPackedPtr<" << ctx.lhs_dtype << ", mlir::speir::Tile2D<" << mb << ", " << kb << ">>, "
        << "mlir::speir::ConstPackedPtr<" << ctx.rhs_dtype << ", mlir::speir::"
        << (perm_inner ? "Tile2D_T" : "Tile2D") << "<" << nb << ", " << kb << ">>, "
        << "mlir::speir::PackedPtr<" << ctx.out_dtype << ", mlir::speir::Tile2D<1, 1>>, "
        << EpilogueToken(op, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    return out.str();
}

std::string DirectConv2dTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    std::ostringstream out;
    out << ctx.lhs_dtype << ", " << ctx.rhs_dtype << ", " << ctx.out_dtype << ", "
        << Block(IntAttr(op, "spe.mb", 16), IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.kb", 1)) << ", 1, "
        << IntAttr(op, "spe.kh", 3) << ", " << IntAttr(op, "spe.kw", 3) << ", " << IntAttr(op, "spe.sh", 1) << ", "
        << IntAttr(op, "spe.sw", 1) << ", 1, 1, " << EpilogueToken(op, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    return out.str();
}

std::string Im2colTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    std::ostringstream out;
    out << ctx.dtype << ", " << IntAttr(op, "spe.kh", 1) << ", " << IntAttr(op, "spe.kw", 1) << ", "
        << IntAttr(op, "spe.sh", 1) << ", " << IntAttr(op, "spe.sw", 1);
    return out.str();
}

std::string Col2imTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    std::ostringstream out;
    out << ctx.dtype << ", " << ctx.out_dtype << ", " << IntAttr(op, "spe.kh", 1) << ", "
        << IntAttr(op, "spe.kw", 1) << ", " << IntAttr(op, "spe.sh", 1) << ", " << IntAttr(op, "spe.sw", 1);
    return out.str();
}

std::string Resize2dLinearTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    std::ostringstream out;
    out << ctx.dtype << ", " << IntAttr(op, "spe.nb", 32) << ", " << CoordModeToken(op);
    return out.str();
}

std::string Resize2dNearestTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    std::ostringstream out;
    out << ctx.dtype << ", " << IntAttr(op, "spe.nb", 32) << ", " << CoordModeToken(op) << ", "
        << NearestModeToken(op);
    return out.str();
}

std::string Mmt4dPackWeightTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    std::ostringstream out;
    out << ctx.dtype << ", " << IntAttr(op, "spe.nb", 1) << ", " << IntAttr(op, "spe.kb", 1) << ", "
        << BoolToken(IntAttr(op, "spe.perm_inner", 0));
    return out.str();
}

std::string DirectPackWeightTemplate(const ir::Call * op) {
    const auto ctx = ReadTemplateContext(op);
    std::ostringstream out;
    out << ctx.dtype << ", " << IntAttr(op, "spe.nb", 1) << ", " << IntAttr(op, "spe.kb", 1);
    return out.str();
}

const KernelAbi kEntries[] = {
    { "spekernel_ext", "spe_conv2d_transpose_finalize_quantize", SelectTransposeFinalizeQuantize, nullptr, 9, 9 },
    { "spekernel_ext", "spe_col2im_2d_nc", SelectCol2im, Col2imTemplate, 14, 14 },
    { "spekernel_ext", "spe_col2im_2d_nc_common", SelectCol2imCommon, DtypeOutDtypeTemplate, 20, 20 },
    { "spekernel_ext", "spe_conv2d_transpose_mmt4d_pack_weight", SelectTransposePackWeight, Mmt4dPackWeightTemplate, 7, 7, true },
    { "spekernel_ext", "spe_conv2d_transpose_finalize", SelectTransposeFinalize, DtypeTemplate, 9, 9 },
    // Explicit byte offsets/pitches, independent dtypes and two-axis shapes.
    { "spekernel_ext", "spe_cast_2d", SelectCast2D, DtypeOutDtypeTemplate, 8, 8 },
    { "spekernel_ext", "spe_clip_2d", SelectClip2D, DtypeTemplate, 10, 10 },
    { "spekernel_ext", "spe_logical_unary_2d", SelectLogicalUnary2D, Logical2DTemplate, 8, 8 },
    { "spekernel_ext", "spe_logical_binary_2d", SelectLogicalBinary2D, Logical2DTemplate, 13, 13 },
    { "spekernel_ext", "spe_bitwise_unary_2d", SelectBitwiseUnary2D, Bitwise2DTemplate, 8, 8 },
    { "spekernel_ext", "spe_bitwise_binary_2d", SelectBitwiseBinary2D, Bitwise2DTemplate, 13, 13 },
    { "spekernel_ext", "spe_unary_2d", SelectUnary2D, UnaryOutDtypeTemplate, 9, 9 },
    { "spekernel_ext", "spe_binary_2d", SelectBinary2D, Binary2DTemplate, 13, 13 },
    { "spekernel_ext", "spe_unary_2d_quantize", SelectUnary2DQuantize, UnaryOutDtypeTemplate, 13, 13 },
    { "spekernel_ext", "spe_binary_2d_quantize", SelectBinary2DQuantize, Binary2DTemplate, 19, 19 },
    { "spekernel_ext", "spe_quantize_2d", SelectQuantize2D, DtypeOutDtypeTemplate, 10, 10 },
    { "spekernel_ext", "spe_dequantize_2d", SelectDequantize2D, DtypeOutDtypeTemplate, 10, 10 },
    { "spekernel_ext", "spe_requantize_2d", SelectRequantize2D, DtypeOutDtypeTemplate, 12, 12 },
    { "spekernel_ext", "spe_layernorm_quantize_nc", SelectLayernormQuantizeNc, DtypeTemplate, 20, 20 },
    { "spekernel_ext", "spe_layernorm_nc", SelectLayernormNc, DtypeTemplate, 16, 16 },

    // spine-kernel core namespace (spekernel).
    { "spekernel", "spe_memcpy", SelectMemcpy, EmptyTemplate, 3, 3 },
    { "spekernel", "spe_memcpy2d", SelectMemcpy2d, ElementBytesTemplate, 8, 8 },
    // Fused int8->int8 requantization. Element-unit offsets/strides (see
    // doc/tile_compiler/spe_kernel.md); n counts the uniform rows the lowering
    // folds on top of the contiguous segment, and the row stride carries them.
    { "spekernel", "spe_memcpy2d_quantize", SelectMemcpy2dQuantize, DtypeTemplate, 12, 12 },
    // Constant buffer fill (the init-time pad fill vector): dst, numel, value.
    { "spekernel", "spe_fill_n", SelectFillN, FillNTemplate, 3, 3 },
    { "spekernel", "spe_cast", SelectCast, CastTemplate, 7, 7 },
    { "spekernel", "spe_permute", SelectPermute, ElementBytesTemplate, 8, 8 },
    { "spekernel", "spe_pack_v2", SelectPack, PackV2Template, 7, 7 },
    // Fused im2col + lhs pack v2 (in_view, in_stride, out_view, out_stride,
    // input_shape, output_shape, pad_left, pad_right, pad_top, pad_bottom,
    // output_start, output_count, pad_raw).
    { "spekernel", "spe_im2col_pack_2d_v2", SelectIm2colPack2d, Im2colPack2dV2Template, 13, 13 },
    { "spekernel", "spe_binary", SelectBinary, BinaryTemplate, 12, 12 },
    { "spekernel", "spe_unary", SelectUnary, UnaryTemplate, 8, 8 },
    { "spekernel", "spe_reduce_avg_cn", SelectReduceAvgCn, ReduceMinMaxClipTemplate, 10, 10 },
    { "spekernel", "spe_reduce_sum_cn", SelectReduceSumCn, ReduceMinMaxClipTemplate, 10, 10 },
    { "spekernel", "spe_reduce_max_cn", SelectReduceMaxCn, ReduceNoneTemplate, 10, 10 },
    { "spekernel", "spe_reduce_avg_nc", SelectReduceAvgNc, ReduceMinMaxClipTemplate, 10, 10 },
    { "spekernel", "spe_reduce_sum_nc", SelectReduceSumNc, ReduceMinMaxClipTemplate, 10, 10 },
    { "spekernel", "spe_reduce_max_nc", SelectReduceMaxNc, ReduceNoneTemplate, 10, 10 },
    { "spekernel_ext", "spe_log_softmax_nc", SelectLogSoftmaxNc, DtypeTemplate, 9, 9 },
    { "spekernel_ext", "spe_log_softmax_cn", SelectLogSoftmaxCn, DtypeTemplate, 9, 9 },
    { "spekernel", "spe_softmax_nc", SelectSoftmaxNc, DtypeTemplate, 9, 9 },
    { "spekernel", "spe_softmax_cn", SelectSoftmaxCn, DtypeTemplate, 9, 9 },
    { "spekernel_ext", "spe_softmax_nc", SelectSoftmaxExt, DtypeTemplate, 9, 9 },
    { "spekernel_ext", "spe_softmax_cn", SelectSoftmaxExt, DtypeTemplate, 9, 9 },
    { "spekernel", "spe_mmt4d_v2", SelectMmt4d, Mmt4dV2Template, 12, 12 },
    { "spekernel", "spe_mmt4d_add_v2", SelectMmt4dAdd, Mmt4dV2Template, 14, 14 },
    { "spekernel", "spe_direct_conv2d", SelectDirect, DirectConv2dTemplate, 17, 17 },
    { "spekernel", "spe_mmt4d_quantize_v2", SelectMmt4dQuantize, Mmt4dV2Template, 12, 12 },
    { "spekernel", "spe_mmt4d_add_quantize_v2", SelectMmt4dAddQuantize, Mmt4dV2Template, 14, 14 },
    { "spekernel", "spe_direct_conv2d_quantize_channel", SelectDirectQuantize, DirectConv2dTemplate, 17, 17 },
    // Extension kernels (spe_kernel_ext; scalar/rvv artifacts only).
    { "spekernel", "spe_quantize", SelectQuantize, DtypeOutDtypeTemplate, 14, 14 },
    { "spekernel", "spe_quantize_with_scale_type", SelectQuantize, QuantizeWithScaleTypeTemplate, 14, 14 },
    { "spekernel", "spe_dequantize", SelectQuantize, DtypeOutDtypeTemplate, 14, 14 },
    { "spekernel", "spe_binary_quantize", SelectBinaryQuantize, BinaryQuantizeTemplate, 18, 18 },
    { "spekernel", "spe_unary_quantize", SelectUnaryQuantize, UnaryOutDtypeTemplate, 12, 12 },
    { "spekernel_ext", "spe_colsum_colscale_hp", SelectColsumColscaleHp, DtypeOutDtypeTemplate, 14, 14, true },
    { "spekernel_ext", "spe_col_scale", SelectColScale, DtypeOutDtypeTemplate, 6, 6 },
    { "spekernel_ext", "spe_colsum", SelectColsum, ColsumTemplate, 7, 7, true },
    { "spekernel_ext", "spe_pool2d_avg_quantize_nc", SelectPoolAvgQuantize, WindowV2Template, 16, 16 },
    { "spekernel_ext", "spe_conv2d_direct_pack", SelectDirectPack, DirectPackTemplate, 10, 10 },
    { "spekernel_ext", "spe_im2col_2d_nc", SelectIm2col, Im2colTemplate, 11, 11 },
    { "spekernel_ext", "spe_im2col_2d_nc_common", SelectIm2colCommon, DtypeTemplate, 17, 17 },
    // v2 row-table window kernels (design: pool2d-dwconv row-table ABI).
    // Runtime arity counts every C-level argument including input_rows and
    // input_row_count (dw 14 — the trailing per-channel pad vector, nullptr
    // while the pad slot carries the shared zero vector; avg 12 with
    // count_include_pad, max 11).
    { "spekernel_ext", "spe_conv2d_dw_nc", SelectDwV2, WindowV2Template, 14, 14 },
    { "spekernel_ext", "spe_conv2d_dw_nc_common", SelectDwCommon, DwCommonTemplate, 20, 20 },
    { "spekernel_ext", "spe_conv2d_gdw_nc", SelectGdwNc, GdwNcTemplate, 20, 20 },
    { "spekernel_ext", "spe_pool2d_avg_nc", SelectPoolAvgV2, WindowV2Template, 12, 12 },
    { "spekernel_ext", "spe_pool2d_max_nc", SelectPoolMaxV2, WindowV2Template, 11, 11 },
    { "spekernel_ext", "spe_mv", SelectMv, MvTemplate, 7, 7 },
    // NC reduces [n,c] over rows, CN reduces [c,n] over the trailing axis.
    { "spekernel_ext", "spe_reduce_nc", SelectReduceNcExt, ReduceExtTemplate, 8, 8 },
    { "spekernel_ext", "spe_reduce_cn", SelectReduceCnExt, ReduceExtTemplate, 8, 8 },
    { "spekernel_ext", "spe_reduce_quantize_nc", SelectReduceQuantizeNc, ReduceExtTemplate, 12, 12 },
    { "spekernel_ext", "spe_reduce_quantize_cn", SelectReduceQuantizeCn, ReduceExtTemplate, 12, 12 },
    // Precise sigmoid/swish (Sigmoid/Swish x f32/f16; see doc/tile_compiler/
    // spe_kernel.md). Same 8-arg OP_DECL_UNARY shape as the spekernel row —
    // the selector is what routes those four instantiations to the ext
    // namespace; every other unary stays on the spekernel row above.
    { "spekernel_ext", "spe_unary", SelectUnary, UnaryTemplate, 8, 8 },
    // Resize2d: 11 runtime args (each std::array counts as one read arg —
    // in, out, cin, i_full, o_full, i_view, i_origin, o_start, o_size,
    // i_stride, o_stride); attrs spe.nb / spe.coordinate_mode /
    // spe.nearest_mode select the template instantiation.
    { "spekernel_ext", "spe_gather", SelectGather, GatherTemplate, 9, 9 },
    { "spekernel_ext", "spe_resize2d_linear_nc", SelectResize2dLinear, Resize2dLinearTemplate, 11, 11 },
    { "spekernel_ext", "spe_resize2d_nearest_nc", SelectResize2dNearest, Resize2dNearestTemplate, 11, 11 },
    // Init-phase weight pack transforms (spine_init prologue only).
    { "spekernel_ext", "spe_conv2d_mmt4d_pack_weight", SelectMmt4dPackWeight, Mmt4dPackWeightTemplate, 10, 10, true },
    // Eleven runtime arguments: the unexpanded form plus ic_expand and
    // kw_expand, which the kernel applies while packing.
    { "spekernel_ext", "spe_conv2d_expand_mmt4d_pack_weight", SelectExpandMmt4dPackWeight, Mmt4dPackWeightTemplate, 11, 11, true },
    { "spekernel_ext", "spe_conv2d_direct_pack_weight", SelectDirectPackWeight, DirectPackWeightTemplate, 10, 10, true },
    { "spekernel_ext", "spe_conv2d_dw_pack_weight", SelectDwPackWeight, DtypeTemplate, 6, 6, true },
    { "spekernel_ext", "spe_conv2d_gdw_pack_weight", SelectGdwPackWeight, DtypeTemplate, 7, 7, true },
};

}  // namespace

int SpeIntAttr(const ir::Call * op, const char * key, int fallback) { return IntAttr(op, key, fallback); }
std::string SpeStringAttr(const ir::Call * op, const char * key, const std::string & fallback) { return StringAttr(op, key, fallback); }
float SpeFloatAttr(const ir::Call * op, const char * key, float fallback) {
    const auto it = op->attrs.find(key);
    if (it == op->attrs.end()) return fallback;
    PADDLE_ENFORCE_EQ(std::holds_alternative<float>(it->second), true,
                      ::common::errors::InvalidArgument("SPE attr %s must be float", key));
    return std::get<float>(it->second);
}
int SpeElementBytes(const std::string & dtype) {
    if (dtype == "bool" || dtype == "int8_t" || dtype == "uint8_t") return 1;
    if (dtype == "int16_t" || dtype == "uint16_t") return 2;
    if (dtype == "int32_t" || dtype == "uint32_t") return 4;
    if (dtype == "int64_t" || dtype == "uint64_t") return 8;
    if (dtype == "_spe_fp16_") return 2;
    if (dtype == "float") return 4;
    if (dtype == "double") return 8;
    PADDLE_THROW(::common::errors::InvalidArgument("unsupported SPE dtype %s", dtype));
}
int SpeRequiredIntAttr(const ir::Call * op, const char * key) {
    PADDLE_ENFORCE_NE(op->attrs.find(key), op->attrs.end(),
                      ::common::errors::InvalidArgument("SPE call is missing required attr %s", key));
    return IntAttr(op, key);
}
std::string SpeUnaryOpEnum(const std::string & semantic) {
    if (semantic == "pd_op.gelu_tanh") return "spe_unary_op::GeluTanh";
    const auto * op = ::spacemit::core::FindPointwise(semantic);
    return op && op->tile_elementwise && op->family == ::spacemit::core::PointwiseFamily::kUnary ?
               std::string("spe_unary_op::") + op->opcode : "spe_unary_op::UNARY_NONE";
}
std::string SpeBinaryOpEnum(const std::string & semantic) {
    if (semantic == "pd_op.geglu_tanh") return "spe_binary_op::GegluTanh";
    if (semantic == "pd_op.mod_trunc") return "spe_binary_op::ModTrunc";
    const auto * op = ::spacemit::core::FindPointwise(semantic);
    return op && op->family == ::spacemit::core::PointwiseFamily::kBinary ?
               std::string("spe_binary_op::") + op->opcode : "spe_binary_op::BINARY_NONE";
}
std::string SpeReduceOpEnum(const std::string & semantic) {
    if (semantic == "pd_op.sum") return "spe_reduce_op::ReduceSum";
    if (semantic == "pd_op.mean") return "spe_reduce_op::ReduceMean";
    if (semantic == "pd_op.max") return "spe_reduce_op::ReduceMax";
    if (semantic == "pd_op.min") return "spe_reduce_op::ReduceMin";
    PADDLE_THROW(::common::errors::InvalidArgument("unsupported SPE reduce op %s", semantic));
}

const KernelAbi * GetKernelAbi(std::string_view name_space, std::string_view func_name) {
    PADDLE_ENFORCE_EQ(!name_space.empty(), true,
                      ::common::errors::InvalidArgument("SPE registry namespace must not be empty"));
    PADDLE_ENFORCE_EQ(!func_name.empty(), true,
                      ::common::errors::InvalidArgument("SPE registry function name must not be empty"));
    for (const auto & entry : kEntries) {
        if (entry.name_space == name_space && entry.func_name == func_name) return &entry;
    }
    return nullptr;
}

const KernelAbi * GetKernelAbi(std::string_view func_name) {
    for (const auto & entry : kEntries) {
        if (entry.func_name == func_name) return &entry;
    }
    return nullptr;
}

std::string MakeTemplate(const ir::Call * op) {
    const auto scope = StringAttr(op, "spe.name_space");
    const auto fn = StringAttr(op, "spe.func_name", op->name);
    const auto * abi = scope.empty() ? GetKernelAbi(fn) : GetKernelAbi(scope, fn);
    if (!abi && !scope.empty()) {
        abi = GetKernelAbi(fn);
    }
    return abi && abi->template_maker ? abi->template_maker(op) : EmptyTemplate(op);
}

}  // namespace cinn::backends
