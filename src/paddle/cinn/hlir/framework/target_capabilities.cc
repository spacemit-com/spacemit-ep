// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/target_capabilities.h"

#include <algorithm>
#include <limits>

#include "paddle/common/enforce.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/operation.h"
#include "core/core.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_artifacts.h"

namespace cinn::hlir::framework {
namespace {
constexpr int64_t kHpMaxInputChannels = 256;

int DenseKernelDType(::pir::Type dtype) {
    using backends::SpeKernelDType;
    if (dtype.isa<::pir::Float32Type>()) return static_cast<int>(SpeKernelDType::kFloat32);
    if (dtype.isa<::pir::Float16Type>()) return static_cast<int>(SpeKernelDType::kFloat16);
    if (dtype.isa<::pir::Int8Type>()) return static_cast<int>(SpeKernelDType::kInt8);
    return static_cast<int>(SpeKernelDType::kUnknown);
}

// Check both operands in the layout the matrix instance consumes. A MatMul
// RHS uses the [N,K] view of spe_pack even when its source is [K,N].
bool SupportsMatrixTile(const TargetCapabilities & caps, const InnerTile & tile, int dtype, int out,
                        bool matmul, bool expanded, uint64_t epilogue) {
    const auto target = caps.KernelTarget();
    const int bytes = dtype == static_cast<int>(backends::SpeKernelDType::kInt8) ? 1 :
                      dtype == static_cast<int>(backends::SpeKernelDType::kFloat16) ? 2 : 4;
    const bool rhs = matmul ? backends::SupportsSpePack(target, bytes, tile.nb, tile.kb, tile.perm_inner, false) :
                              backends::SupportsSpeConv2dMmt4dPackWeight(dtype, tile.nb, tile.kb, tile.perm_inner, expanded);
    return rhs && (expanded || backends::SupportsSpePack(target, bytes, tile.mb, tile.kb, false, false)) &&
           backends::SupportsSpeMmt4d(target, dtype, out, tile.mb, tile.nb, tile.kb, tile.perm_inner, epilogue);
}

bool SupportsMatrixAddTile(const TargetCapabilities & caps, const InnerTile & tile, int dtype, int out,
                           bool matmul, uint64_t epilogue) {
    const auto target = caps.KernelTarget();
    const int bytes = dtype == static_cast<int>(backends::SpeKernelDType::kInt8) ? 1 :
                      dtype == static_cast<int>(backends::SpeKernelDType::kFloat16) ? 2 : 4;
    const bool rhs = matmul ? backends::SupportsSpePack(target, bytes, tile.nb, tile.kb, tile.perm_inner, false) :
                              backends::SupportsSpeConv2dMmt4dPackWeight(dtype, tile.nb, tile.kb, tile.perm_inner, false);
    return rhs &&
           backends::SupportsSpePack(target, bytes, tile.mb, tile.kb, false, false) &&
           backends::SupportsSpeMmt4dAdd(target, dtype, out, tile.mb, tile.nb, tile.kb, tile.perm_inner, epilogue);
}
}  // namespace

double TargetCapabilities::ComputeFlopsPerSecond(const ::pir::Operation & op) const {
    if (op.name() == "pd_op.conv2d_transpose_mmt4d") {
        const auto family = op.attribute<::pir::StrAttribute>("matrix_kernel");
        if (family && family.AsString() == "spe_mmt4d_quantize_v2") {
            const auto mb = op.attribute<::pir::Int64Attribute>("mb").data();
            const auto nb = op.attribute<::pir::Int64Attribute>("nb").data();
            const auto kb = op.attribute<::pir::Int64Attribute>("kb").data();
            const auto ns = backends::SelectSpeMmt4dQuantizeNs(
                KernelTarget(), backends::SpeKernelDTypeId("int8_t"), backends::SpeKernelDTypeId("int8_t"),
                backends::SpeKernelDTypeId("int32_t"), mb, nb, kb, EPILOGUE_TYPE_NONE);
            return (ns.arch == backends::SpeKernelArch::kIme2 || ns.arch == backends::SpeKernelArch::kIme1) ?
                       per_core_int8_matrix_flops_per_sec :
                       per_core_flops_per_sec;
        }
        const int dtype = backends::SpeKernelDTypeId("_spe_fp16_");
        const bool perm_inner = op.HasAttribute("perm_inner") &&
                                op.attribute<::pir::BoolAttribute>("perm_inner").data();
        if (family && family.AsString() == "spe_mmt4d_v2") {
            if (!perm_inner &&
                backends::SelectSpeMmt4dNs(KernelTarget(), dtype, dtype, dtype, 16, 32, 8, false, EPILOGUE_TYPE_NONE)
                        .arch == backends::SpeKernelArch::kIme2) {
                return per_core_fp16_matrix_flops_per_sec;
            }
            if (perm_inner) {
                const auto type = op.num_operands() && op.operand_source(0) ?
                                      op.operand_source(0).type().dyn_cast<::pir::DenseTensorType>() :
                                      ::pir::DenseTensorType{};
                const auto mb = op.HasAttribute("mb") ? op.attribute<::pir::Int64Attribute>("mb").data() : 8;
                const auto nb = op.HasAttribute("nb") ? op.attribute<::pir::Int64Attribute>("nb").data() : 16;
                const auto kb = op.HasAttribute("kb") ? op.attribute<::pir::Int64Attribute>("kb").data() : 8;
                if (type && type.dtype().isa<::pir::Float16Type>() &&
                    backends::SelectSpeMmt4dNs(KernelTarget(), dtype, dtype, dtype, mb, nb, kb, true,
                                               EPILOGUE_TYPE_NONE)
                            .arch == backends::SpeKernelArch::kRvv) {
                    return per_core_fp16_matrix_flops_per_sec;
                }
            }
        }
        return per_core_flops_per_sec;
    }
    const bool matrix = op.name() == "pd_op.conv2d_direct" || op.name() == "pd_op.conv2d_im2col_mmt4d" ||
                        op.name() == "pd_op.conv2d_im2col_mmt4d_with_binary" ||
                        op.name() == "pd_op.matmul_mmt4d_constant" ||
                        op.name() == "pd_op.matmul_mmt4d_constant_with_binary";
    const auto type = op.num_operands() && op.operand_source(0) ?
                          op.operand_source(0).type().dyn_cast<::pir::DenseTensorType>() :
                          ::pir::DenseTensorType{};
    if ((HasIme2() || HasIme1()) && matrix && type) {
        if (type.dtype().isa<::pir::Int8Type>()) return per_core_int8_matrix_flops_per_sec;
        if (type.dtype().isa<::pir::Float16Type>()) return per_core_fp16_matrix_flops_per_sec;
    }
    return per_core_flops_per_sec;
}

ConvTransposeMmt4dConfig DecideConvTransposeMmt4d(const TargetCapabilities & caps, ::pir::Type dtype) {
    using backends::SpeKernelArch;
    using backends::SpeKernelDType;
    const auto target = caps.KernelTarget();

    const auto checked = [&](ConvTransposeMmt4dConfig config) {
        const auto & t = config.tile;
        const int input = DenseKernelDType(dtype);
        const int output = dtype.isa<::pir::Int8Type>() ? static_cast<int>(SpeKernelDType::kInt32) : input;
        const int bytes = dtype.isa<::pir::Int8Type>() ? 1 : dtype.isa<::pir::Float16Type>() ? 2 : 4;
        PADDLE_ENFORCE_EQ(backends::SupportsSpeConv2dTransposeMmt4dPackWeight(input, t.nb, t.kb, t.perm_inner) &&
                              backends::SupportsSpePack(target, bytes, t.mb, t.kb, false, false) &&
                              backends::SupportsSpeMmt4d(target, input, output, t.mb, t.nb, t.kb, t.perm_inner,
                                                        EPILOGUE_TYPE_NONE),
                          true, ::common::errors::InvalidArgument("ConvTranspose pack and matrix must both be available"));
        return config;
    };

    if (dtype.isa<::pir::Int8Type>()) {
        // Each tap produces INT32. Requantization follows overlap accumulation.
        const int in = static_cast<int>(SpeKernelDType::kInt8);
        const int out = static_cast<int>(SpeKernelDType::kInt32);
        const InnerTile ime1_tile{ 8, 16, 8, false };
        const auto matrix = backends::SelectSpeMmt4dQuantizeNs(
            target, in, in, out, ime1_tile.mb, ime1_tile.nb, ime1_tile.kb, EPILOGUE_TYPE_NONE);
        const auto tile = matrix.arch == SpeKernelArch::kIme1 ? ime1_tile : InnerTile{ 16, 32, 16, false };
        return checked({ tile, "spe_mmt4d_quantize_v2", true });
    }

    const bool half = dtype.isa<::pir::Float16Type>();
    PADDLE_ENFORCE_EQ(half || dtype.isa<::pir::Float32Type>(), true,
        ::common::errors::InvalidArgument("ConvTranspose requires f16/f32/i8"));
    // Both floating dtypes have an RVV transb kernel at VLEN256.
    const int floating_dtype = static_cast<int>(half ? SpeKernelDType::kFloat16 : SpeKernelDType::kFloat32);
    const InnerTile rvv_tile{ 8, 16, 8, true };
    const auto matrix = backends::SelectSpeMmt4dNs(
        target, floating_dtype, floating_dtype, floating_dtype, rvv_tile.mb, rvv_tile.nb, rvv_tile.kb, true,
        EPILOGUE_TYPE_NONE);
    if (matrix.arch == SpeKernelArch::kRvv) {
        return checked({ rvv_tile, "spe_mmt4d_v2", false });
    }
    if (half) {
        // The wide FP16 layout serves both the IME2 kernel and its scalar fallback.
        return checked({ { 16, 32, 8, false }, "spe_mmt4d_v2", true });
    }
    return checked({ { 8, 32, 8, true }, "spe_mmt4d_v2", false });
}

int64_t DecideSoftmaxColumnTile(const TargetCapabilities & caps, int64_t reduction_extent, int64_t columns) {
    PADDLE_ENFORCE_EQ(reduction_extent > 0 && columns > 0, true,
                      ::common::errors::InvalidArgument("softmax requires positive static extents"));
    const int64_t float_capacity = caps.PerCoreTcmBytes() / sizeof(float);
    const int64_t column_elements = mlir::speir::spekernel_ext::SoftmaxWorkspaceElements(true, 1, reduction_extent);
    PADDLE_ENFORCE_LE(column_elements, float_capacity,
                      ::common::errors::ResourceExhausted("one softmax column exceeds TCM capacity"));
    return std::min(columns, float_capacity / column_elements);
}

std::optional<InnerTile> DecideMmt4dAddTile(const TargetCapabilities & caps,
                                            ::pir::Type                dtype,
                                            int64_t                    input_channels,
                                            bool                       matmul,
                                            bool                       hp_scale_safe,
                                            bool                       disable_float16_epilogue) {
    const int64_t vlen_bits = caps.VlenBits();
    const int     kind      = DenseKernelDType(dtype);
    if (dtype.isa<::pir::Int8Type>()) {
        const bool wide = caps.HasIme2() && vlen_bits == 1024;
        if (!wide && !(caps.HasIme1() && vlen_bits == 256)) return {};
        const bool want_hp = !disable_float16_epilogue &&
                             (matmul ? hp_scale_safe
                                     : (input_channels > 0 && input_channels <= kHpMaxInputChannels && hp_scale_safe));
        const auto candidate = [&](bool use_hp) -> std::optional<InnerTile> {
            InnerTile tile = wide ? InnerTile{ use_hp ? 32 : 16, 32, 16, false } : InnerTile{ 8, 16, 8, false };
            tile.hp_epilogue = use_hp;
            const auto epilogue = use_hp ? EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT
                                         : EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;
            if (SupportsMatrixAddTile(caps, tile, kind, kind, matmul, epilogue)) return tile;
            return {};
        };
        if (want_hp) {
            if (auto tile = candidate(true)) return tile;
        }
        return candidate(false);
    }
    if (dtype.isa<::pir::Float16Type>()) {
        InnerTile base;
        if (caps.HasIme2() && vlen_bits == 1024) {
            base = { 16, 32, 8, false };
        } else if (caps.HasRvv() && vlen_bits == 256) {
            base = { 8, 16, 8, true };
        } else {
            return {};
        }
        const bool want_hp =
            !disable_float16_epilogue && !matmul && input_channels > 0 && input_channels <= kHpMaxInputChannels;
        const auto candidate = [&](bool use_hp) -> std::optional<InnerTile> {
            InnerTile tile   = base;
            tile.hp_epilogue = use_hp;
            const auto epilogue = use_hp ? EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP : EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
            if (SupportsMatrixAddTile(caps, tile, kind, kind, matmul, epilogue)) return tile;
            return {};
        };
        if (want_hp) {
            if (auto tile = candidate(true)) return tile;
        }
        return candidate(false);
    }
    if (dtype.isa<::pir::Float32Type>()) {
        InnerTile tile;
        if (caps.HasRvv() && vlen_bits == 1024) {
            tile = { 8, 32, 8, true };
        } else if (caps.HasRvv() && vlen_bits == 256) {
            tile = { 8, 16, 8, true };
        } else {
            return {};
        }
        if (SupportsMatrixAddTile(caps, tile, kind, kind, matmul, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)) return tile;
        return {};
    }
    return {};
}

std::optional<InnerTile> DecideConvAddTile(const TargetCapabilities & caps,
                                           int64_t                    input_channels,
                                           bool                       hp_scale_safe,
                                           bool                       disable_float16_epilogue) {
    return DecideMmt4dAddTile(caps, ::pir::Int8Type::get(::pir::IrContext::Instance()), input_channels,
                              /*matmul=*/false, hp_scale_safe, disable_float16_epilogue);
}

InnerTile DecideInnerTileMMT4D(const TargetCapabilities & caps, pir::Operation * op, Mmt4dAlgorithm algorithm,
                                bool int8_hp_scale_safe, bool disable_float16_epilogue) {
    PADDLE_ENFORCE_NOT_NULL(op, ::common::errors::InvalidArgument("DecideInnerTileMMT4D requires an operation"));
    PADDLE_ENFORCE_GE(op->num_operands(), 2U,
                      ::common::errors::InvalidArgument("mmt4d op requires at least input and filter operands"));

    // The mmt4d kernel is typed by A == B. For patch_embed the raw input may
    // carry UINT8 or FP32 while the projection weight defines the compute dtype.
    const bool         is_patch_embed = op->name() == "pd_op.patch_embed";
    const ::pir::Value input          = is_patch_embed ? op->operand_source(1) : op->operand_source(0);
    const auto         input_tensor   = input.type().dyn_cast<::pir::DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(input_tensor), true,
                      ::common::errors::InvalidArgument("mmt4d input must be a dense tensor"));
    const ::pir::Type dtype     = input_tensor.dtype();
    const auto output_tensor = op->num_results() == 1 ? op->result(0).type().dyn_cast<::pir::DenseTensorType>() :
                                                     ::pir::DenseTensorType{};
    const bool real_output_int8 = dtype.isa<::pir::Int8Type>() && output_tensor &&
        (output_tensor.dtype().isa<::pir::Float32Type>() || output_tensor.dtype().isa<::pir::Float16Type>());
    const int64_t     vlen_bits = caps.VlenBits();
    const bool expanded = algorithm == Mmt4dAlgorithm::kExpandedConv;
    PADDLE_ENFORCE_EQ(!expanded || (op->name() == "pd_op.conv2d" && dtype.isa<::pir::Int8Type>()), true,
                      ::common::errors::InvalidArgument("expanded mmt4d requires an int8 convolution"));

    InnerTile tile;
    if ((op->name() == "pd_op.conv1d" || op->name() == "pd_op.conv2d" || op->name() == "pd_op.conv3d") &&
        (dtype.isa<::pir::Int8Type>() || dtype.isa<::pir::Float16Type>())) {
        const auto format = op->attribute<::pir::StrAttribute>("data_format");
        const bool last = !format || format.AsString() == "NWC" || format.AsString() == "NHWC" || format.AsString() == "NDHWC";
        const auto channel_axis = last ? input_tensor.dims().size() - 1 : 1;
        PADDLE_ENFORCE_GT(input_tensor.dims().size(), channel_axis,
                          ::common::errors::InvalidArgument("conv input must contain its channel axis"));
        // Use the original total IC, not the per-group or expanded reduction.
        int64_t channels = input_tensor.dims()[channel_axis];
        if (channels < 0) {
            const auto weight = op->operand_source(1).type().dyn_cast<::pir::DenseTensorType>();
            const auto group_attr = op->attribute<::pir::Int64Attribute>("group");
            const int64_t group = group_attr ? group_attr.data() : 1;
            if (weight && weight.dims().size() >= 3 && weight.dims()[1] > 0 && group > 0 &&
                weight.dims()[1] <= std::numeric_limits<int64_t>::max() / group) {
                channels = weight.dims()[1] * group;
            }
        }
        tile.hp_epilogue = channels > 0 && channels <= kHpMaxInputChannels &&
                           (!dtype.isa<::pir::Int8Type>() || int8_hp_scale_safe);
    } else if ((op->name() == "pd_op.matmul" || is_patch_embed) && dtype.isa<::pir::Int8Type>()) {
        // The proof includes constant RHS and the output-specific scale bounds.
        // MatMul and PatchEmbed use logical K in the scale proof, not Conv's IC threshold.
        tile.hp_epilogue = int8_hp_scale_safe;
    }
    // Precision policy participates in blocking selection; changing only the
    // epilogue after packing would violate the selected kernel ABI.
    if (disable_float16_epilogue) tile.hp_epilogue = false;
    if (dtype.isa<::pir::Int8Type>()) {
        // Match the legacy MMT4D dispatch for ordinary and expanded Conv.
        // Output dtype cannot silently switch a narrow target to a wide tile.
        if (caps.HasIme2() && vlen_bits == 1024) {
            // The exported INT8 HP instance uses m32n32k16.
            tile.mb = tile.hp_epilogue ? 32 : 16;
            tile.nb = 32;
            tile.kb = 16;
        } else if (caps.HasIme1() && vlen_bits == 256) {
            tile.mb = 8;
            tile.nb = 16;
            tile.kb = 8;

        } else {
            PADDLE_THROW(
                ::common::errors::InvalidArgument("s8 mmt4d is unsupported on this target (vlen {} bits)", vlen_bits));
        }
    } else if (dtype.isa<::pir::Float16Type>()) {
        // fp16 x fp16 — IME on the wide vector, RVV on the narrow one.
        if (caps.HasIme2() && vlen_bits == 1024) {
            tile.mb = 16;
            tile.nb = 32;
            tile.kb = 8;
        } else if (caps.HasRvv() && vlen_bits == 256) {
            tile.mb         = 8;
            tile.nb         = 16;
            tile.kb         = 8;
            tile.perm_inner = true;
        } else {
            PADDLE_THROW(::common::errors::InvalidArgument("fp16 mmt4d is unsupported on this target (vlen {} bits)",
                                                           vlen_bits));
        }
    } else if (dtype.isa<::pir::Float32Type>()) {
        // fp32 x fp32 — RVV only.
        if (caps.HasRvv() && vlen_bits == 1024) {
            tile.mb         = 8;
            tile.nb         = 32;
            tile.kb         = 8;
            tile.perm_inner = true;
        } else if (caps.HasRvv() && vlen_bits == 256) {
            tile.mb         = 8;
            tile.nb         = 16;
            tile.kb         = 8;
            tile.perm_inner = true;
        } else {
            PADDLE_THROW(::common::errors::InvalidArgument("fp32 mmt4d is unsupported on this target (vlen {} bits)",
                                                           vlen_bits));
        }
    } else {
        PADDLE_THROW(::common::errors::InvalidArgument("unsupported mmt4d input dtype"));
    }
    const int input_kind = DenseKernelDType(dtype);
    const int output_kind = output_tensor ? DenseKernelDType(output_tensor.dtype()) : input_kind;
    const auto available = [&]() {
        // Floating MatMul also lowers with the universal bias + unbounded
        // clip instance, regardless of the presence of its optional bias.
        const auto epilogue = real_output_int8 ?
                (tile.hp_epilogue ? EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT : EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT) :
            dtype.isa<::pir::Int8Type>() ?
                (tile.hp_epilogue ? EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT : EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT) :
                (tile.hp_epilogue ? EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP : EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
        const bool use_matmul_pack =
            op->name() == "pd_op.matmul" ||
            (is_patch_embed && op->attribute<::pir::StrAttribute>("data_format") &&
             op->attribute<::pir::StrAttribute>("data_format").AsString() == "NCHW");
        return SupportsMatrixTile(caps, tile, input_kind, output_kind, use_matmul_pack, expanded, epilogue);
    };
    if (available()) return tile;
    if (tile.hp_epilogue) {
        tile.hp_epilogue = false;
        if (dtype.isa<::pir::Int8Type>() && caps.HasIme2() && vlen_bits == 1024) tile.mb = 16;
        if (available()) return tile;
    }
    PADDLE_THROW(::common::errors::InvalidArgument(
        "{} has no compatible MMT4D pack and compute instance for block {}x{}x{}", op->name(), tile.mb, tile.nb, tile.kb));
}

std::optional<DirectConvCapability> QueryDirectConvCapability(const TargetCapabilities & caps,
                                                              ::pir::Type dtype,
                                                              ::pir::Type output_dtype,
                                                              const std::vector<int64_t> & kernel_size,
                                                              const std::vector<int64_t> & strides,
                                                              const std::vector<int64_t> & dilations,
                                                              int64_t group,
                                                              int64_t group_input_channels) {
    // Migrate the legacy Direct support list, intersected with concrete kernel
    // artifacts. Missing types/geometries retain the ordinary MMT4D path.
    const auto rank = kernel_size.size();
    if ((rank != 1 && rank != 2) || strides.size() != rank || dilations.size() != rank ||
        group <= 0 || group_input_channels <= 0) return std::nullopt;
    const bool integer = dtype.isa<::pir::Int8Type>();
    const bool requant = integer && output_dtype.isa<::pir::Int8Type>();
    const bool dequant = integer && (output_dtype.isa<::pir::Float32Type>() || output_dtype.isa<::pir::Float16Type>());
    const bool half = dtype.isa<::pir::Float16Type>() && output_dtype == dtype;
    const bool k1 = caps.HasIme1() && caps.VlenBits() == 256;
    const bool k3 = caps.HasIme2() && caps.VlenBits() == 1024;
    for (const auto * dimensions : { &kernel_size, &strides, &dilations }) {
        for (const auto dim : *dimensions) {
            if (dim <= 0 || dim > std::numeric_limits<int>::max()) return std::nullopt;
        }
    }
    // Policy may be narrower than the exports. The artifact module owns
    // the actual kernel, stride and block inventory.
    if (rank == 1) {
        const bool narrow = k1 && (dequant || requant) && dilations[0] == 1;
        const bool wide =
            k3 && (dequant || requant) && dilations[0] >= 1 && dilations[0] <= 16;
        if ((!narrow && !wide) || strides[0] != 1) return std::nullopt;
    } else {
        if (!(k1 && (requant || dequant)) && !(k3 && (requant || dequant || half))) return std::nullopt;
        if (kernel_size[0] != kernel_size[1] || strides[0] != strides[1] ||
            dilations[0] != 1 || dilations[1] != 1) return std::nullopt;
    }
    InnerTile tile;
    tile.mb = k1 ? 8 : 16;
    tile.nb = k1 ? 16 : 32;
    tile.kb = k1 || half ? 8 : 16;
    const int input = DenseKernelDType(dtype);
    const int out = DenseKernelDType(output_dtype);
    if (!backends::SupportsSpeConv2dDirectPackWeight(input, tile.nb, tile.kb)) return std::nullopt;
    const auto epilogue = requant ? EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT :
                          dequant ? EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT : EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
    // Both narrow (K1) and wide (K3) rank-one DirectConv use the unified
    // [1, KW] spe_direct_conv2d_quantize_v2 interface.
    if (!backends::SupportsSpeDirectConv2d(caps.KernelTarget(), input, out, tile.mb, tile.nb, tile.kb,
                                           rank == 1 ? 1 : kernel_size[0], kernel_size.back(),
                                           rank == 1 ? 1 : strides[0], strides.back(), epilogue)) {
        return std::nullopt;
    }
    const bool feature_pack =
        rank == 2 ? backends::SupportsSpeConv2dDirectPack(input, tile.mb, tile.kb) :
                    backends::SupportsSpePack(caps.KernelTarget(), 1, tile.mb, tile.kb, false, false) &&
                        backends::SupportsSpePackSlide(1, tile.mb, tile.kb);
    if (!feature_pack) return std::nullopt;
    return DirectConvCapability{tile, half ? 2 : 1};
}

InnerTile DecideMvWeightTile(const TargetCapabilities & caps, ::pir::Type weight_dtype) {
    using namespace backends;
    const int compute = DenseKernelDType(weight_dtype);
    const bool half = compute == static_cast<int>(SpeKernelDType::kFloat16);
    const bool single = compute == static_cast<int>(SpeKernelDType::kFloat32);
    if (!half && !single) {
        return { 1, 1, 1 };
    }
    const InnerTile tile{ 1, half ? 32 : 16, 8, !half || !caps.HasIme2() || caps.VlenBits() != 1024 };
    if (SupportsSpeConv2dMmt4dPackWeight(compute, tile.nb, tile.kb, tile.perm_inner) &&
        SupportsSpeMv(compute, compute, compute, EPILOGUE_TYPE_NONE, tile.nb, tile.kb, tile.perm_inner)) {
        return tile;
    }
    return { 1, 1, 1 };
}

InnerTile DecideSEWeightTile(const TargetCapabilities & caps, ::pir::Type feature_dtype,
                             const std::string & activation0, const std::string & activation1) {
    using namespace backends;
    const int feature = DenseKernelDType(feature_dtype);
    const bool quantized = feature == static_cast<int>(SpeKernelDType::kInt8);
    const int compute = quantized ? static_cast<int>(SpeKernelDType::kFloat16) : feature;
    const auto target = caps.KernelTarget();
    const auto mul = SpeKernelBinaryOpId("pd_op.multiply");
    const bool gate = quantized ? SupportsSpeQuantize2D(compute, feature) &&
                                  SupportsSpeBinary2DQuantize(feature, feature, feature, mul) :
                                  SupportsSpeBinary2D(feature, feature, feature, mul);
    PADDLE_ENFORCE_EQ(gate && SupportsSpeUnary2D(compute, compute, SpeKernelUnaryOpId("pd_op." + activation0)) &&
                          SupportsSpeUnary2D(compute, compute, SpeKernelUnaryOpId("pd_op." + activation1)),
                      true, ::common::errors::InvalidArgument("SE activation or gate kernel is unavailable"));
    // GAP and the elementwise gate do not depend on weight packing.
    const int mean = SpeKernelReduceOpId("pd_op.mean");
    if (quantized) {
        SelectSpeReduceQuantizeNcNs(target, feature, compute, mean);
    } else {
        SelectSpeReduceNcExtNs(target, feature, compute, mean);
    }
    const ::pir::Type compute_dtype =
        quantized ? ::pir::Type(::pir::Float16Type::get(feature_dtype.ir_context())) : feature_dtype;
    const auto tile = DecideMvWeightTile(caps, compute_dtype);
    if (tile.nb != 1 || tile.kb != 1) {
        return tile;
    }
    PADDLE_ENFORCE_EQ(SupportsSpeMv(compute, compute, compute, EPILOGUE_TYPE_NONE, 1, 1, false), true,
                      ::common::errors::InvalidArgument("SE has no compatible MV layout"));
    return { 1, 1, 1 };
}

InnerTileNC DecideInnerTileNC(const TargetCapabilities & caps, pir::Operation * op) {
    PADDLE_ENFORCE_NOT_NULL(op, ::common::errors::InvalidArgument("DecideInnerTileNC requires an operation"));
    PADDLE_ENFORCE_GE(op->num_operands(), 1U,
                      ::common::errors::InvalidArgument("NC op requires at least one input operand"));

    const ::pir::Value input        = op->operand_source(0);
    const auto         input_tensor = input.type().dyn_cast<::pir::DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(input_tensor), true,
                      ::common::errors::InvalidArgument("NC input must be a dense tensor"));

    const ::pir::Type dtype = input_tensor.dtype();

    const int64_t vlen_bits = caps.VlenBits();
    PADDLE_ENFORCE_GT(vlen_bits, 0,
                      ::common::errors::InvalidArgument("NC backend must report a non-zero vector length"));
    InnerTileNC tile;
    if (dtype.isa<::pir::Int8Type>()) {
        tile.nb = vlen_bits / 8;
    } else if (dtype.isa<::pir::Float16Type>() || dtype.isa<::pir::BFloat16Type>()) {
        tile.nb = vlen_bits / 16;
    } else if (dtype.isa<::pir::Float32Type>()) {
        tile.nb = vlen_bits / 32;
    } else {
        PADDLE_THROW(::common::errors::InvalidArgument("unsupported NC input dtype"));
    }
    PADDLE_ENFORCE_GT(tile.nb, 0, ::common::errors::InvalidArgument("NC channel block must be positive"));
    tile.mb = 8;
    return tile;
}

InnerTileNC DecideInnerTilePool2d(const TargetCapabilities & caps, pir::Operation * op,
                                  bool average, const std::vector<int64_t> & kernel,
                                  const std::vector<int64_t> & strides,
                                  const std::vector<int64_t> & dilations) {
    auto tile = DecideInnerTileNC(caps, op);
    const auto dtype = DenseKernelDType(op->operand_source(0).type().dyn_cast<::pir::DenseTensorType>().dtype());
    PADDLE_ENFORCE_EQ(kernel.size() == 2 && strides.size() == 2 && dilations.size() == 2, true,
                      ::common::errors::InvalidArgument("Pool2D requires two-dimensional window geometry"));
    // Prefer one vector. Fixed NB32 and NB64 exports can be independent
    // of VLEN, including the scalar-only floating 3x3 stride-two kernels.
    for (const auto nb : { tile.nb, int64_t(32), int64_t(64) }) {
        if (backends::SupportsSpePool2dNcV2(average, dtype, nb, kernel[0], kernel[1], strides[0], strides[1],
                                           dilations[0], dilations[1], EPILOGUE_TYPE_NONE)) {
            tile.nb = nb;
            return tile;
        }
    }
    // Default's generic ND window uses runtime taps. Tile checks the
    // selected row-table instance before emitting its fixed template.
    return tile;
}

InnerTileNC DecideInnerTileDepthwise(const TargetCapabilities & caps, pir::Operation * op, int64_t channels) {
    auto tile = DecideInnerTileNC(caps, op);
    const auto dtype = op->operand_source(0).type().dyn_cast<::pir::DenseTensorType>().dtype();
    PADDLE_ENFORCE_EQ(dtype.isa<::pir::Float32Type>() || dtype.isa<::pir::Float16Type>() || dtype.isa<::pir::Int8Type>(),
                      true, ::common::errors::InvalidArgument("unsupported depthwise input dtype"));
    PADDLE_ENFORCE_GT(channels, 0, ::common::errors::InvalidArgument("depthwise channels must be positive"));
    if (!caps.HasRvv()) {
        tile.nb = channels <= 48 ? 32 : 64;
        return tile;
    }

    const int    element_bits = dtype.isa<::pir::Float32Type>() ? 32 : dtype.isa<::pir::Float16Type>() ? 16 : 8;
    const auto   capacity     = backends::DepthwiseLmul2Capacity(caps.VlenBits(), element_bits);
    const auto & blocks       = backends::kDepthwiseChannelBlocks;
    PADDLE_ENFORCE_GE(capacity, blocks.front(),
                      ::common::errors::InvalidArgument("target LMUL=2 cannot fit the minimum depthwise NB"));

    // Move up a tier only after passing the midpoint to the next legal block.
    tile.nb = blocks.front();
    for (size_t i = 1; i < blocks.size(); ++i) {
        const auto block = blocks[i];
        if (block > capacity || channels <= (tile.nb + block) / 2) {
            break;
        }
        tile.nb = block;
    }
    return tile;
}

bool SupportsDepthwiseKernel(const TargetCapabilities & caps, pir::Operation * op, int64_t channels,
                              const std::vector<int64_t> & kernel, const std::vector<int64_t> & strides,
                              const std::vector<int64_t> & dilations) {
    if (kernel.size() != 2 || strides.size() != 2 || dilations.size() != 2) return false;
    for (const auto * dims : { &kernel, &strides, &dilations })
        for (auto dim : *dims) if (dim <= 0 || dim > std::numeric_limits<int>::max()) return false;
    const auto type = op->operand_source(0).type().dyn_cast<::pir::DenseTensorType>();
    if (!type || channels <= 0 || caps.VlenBits() <= 0) return false;
    const auto dtype = type.dtype();
    const int kind = DenseKernelDType(dtype);
    if (!backends::SupportsSpeConv2dDwPackWeight(kind)) return false;
    const int bits = dtype.isa<::pir::Float32Type>() ? 32 : dtype.isa<::pir::Float16Type>() ? 16 : 8;
    if (caps.HasRvv() && backends::DepthwiseLmul2Capacity(caps.VlenBits(), bits) <
                             backends::kDepthwiseChannelBlocks.front()) return false;
    const auto tile     = DecideInnerTileDepthwise(caps, op, channels);
    const auto epilogue = dtype.isa<::pir::Int8Type>() ? EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT :
                                                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
    return backends::SupportsSpeConv2dDwNcV2(kind, tile.nb, kernel[0], kernel[1], strides[0], strides[1],
                                             dilations[0], dilations[1], epilogue) ||
           backends::SupportsSpeConv2dDwNcCommon(kind, tile.nb, kernel[0], kernel[1], strides[0], strides[1],
                                                 dilations[0], dilations[1], epilogue);
}

InnerTileNC DecideInnerTileGdw(const TargetCapabilities & caps, pir::Operation * op, int64_t input_channels) {
    auto tile = DecideInnerTileNC(caps, op);
    const auto dtype = op->operand_source(0).type().dyn_cast<::pir::DenseTensorType>().dtype();
    PADDLE_ENFORCE_EQ(dtype.isa<::pir::Float32Type>() || dtype.isa<::pir::Float16Type>() || dtype.isa<::pir::Int8Type>(),
                      true, ::common::errors::InvalidArgument("unsupported grouped depthwise input dtype"));
    PADDLE_ENFORCE_GT(input_channels, 0,
                      ::common::errors::InvalidArgument("grouped depthwise input channels must be positive"));
    const int element_bits = dtype.isa<::pir::Float32Type>() ? 32 : dtype.isa<::pir::Float16Type>() ? 16 : 8;
    const int capacity = caps.HasRvv() ? backends::GdwChannelCapacity(caps.VlenBits(), element_bits) :
                                         (element_bits == 32 ? 32 : 64);
    const auto & blocks = backends::kGdwChannelBlocks;
    PADDLE_ENFORCE_GE(capacity, blocks.front(),
                      ::common::errors::InvalidArgument("target cannot fit the minimum grouped depthwise NB"));
    tile.nb = blocks.front();
    for (size_t i = 1; i < blocks.size(); ++i) {
        const auto block = blocks[i];
        if (block > capacity || input_channels <= (tile.nb + block) / 2) {
            break;
        }
        tile.nb = block;
    }
    return tile;
}

bool SupportsGdwKernel(const TargetCapabilities & caps, pir::Operation * op, int64_t input_channels,
                       int64_t multiplier, const std::vector<int64_t> & kernel,
                       const std::vector<int64_t> & strides, const std::vector<int64_t> & dilations) {
    if (!backends::IsGdwMultiplier(static_cast<int>(multiplier))) return false;
    if (kernel.size() != 2 || strides.size() != 2 || dilations.size() != 2) return false;
    for (const auto * dims : { &kernel, &strides, &dilations }) {
        for (auto dim : *dims) {
            if (dim <= 0 || dim > std::numeric_limits<int>::max()) return false;
        }
    }
    const auto type = op->operand_source(0).type().dyn_cast<::pir::DenseTensorType>();
    if (!type || input_channels <= 0 || caps.VlenBits() <= 0) return false;
    const auto dtype = type.dtype();
    if (!dtype.isa<::pir::Float32Type>() && !dtype.isa<::pir::Float16Type>() && !dtype.isa<::pir::Int8Type>()) {
        return false;
    }
    const int kind = DenseKernelDType(dtype);
    if (!backends::SupportsSpeConv2dGdwPackWeight(kind)) return false;
    const int bits = dtype.isa<::pir::Float32Type>() ? 32 : dtype.isa<::pir::Float16Type>() ? 16 : 8;
    if (caps.HasRvv() &&
        backends::GdwChannelCapacity(caps.VlenBits(), bits) < backends::kGdwChannelBlocks.front()) {
        return false;
    }
    const auto tile     = DecideInnerTileGdw(caps, op, input_channels);
    const auto epilogue = dtype.isa<::pir::Int8Type>() ? EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT :
                                                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
    return backends::SupportsSpeConv2dGdwNc(kind, tile.nb, static_cast<int>(multiplier), epilogue);
}

TargetCapabilities MakeTargetCapabilities(const common::Target & target) {
    TargetCapabilities caps;
    // Populate backend-exposed runtime facts from spert::backend_info and
    // per-target bandwidth / cache / throughput parameters from the shared
    // core TargetHardwareProfile table.
    auto       backend_handle = target.backend_handle();
    auto       backend_info   = spert::backend_info(backend_handle);
    const auto arch_id        = static_cast<SpineCoreArchID>(backend_info.core_arch_id);

    caps.ApplyHardwareProfile(::spacemit::core::GetTargetHardwareProfile(arch_id));
    caps.per_core_tcm_bytes  = backend_info.shared_mem_size;
    caps.kernel_capabilities = target.kernel_capabilities;

    SpineCoreInfo::GetSpineCoreArchInfo(caps.arch_info, arch_id);

    return caps;
}

}  // namespace cinn::hlir::framework
