// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/spmd_parallel_interface.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <unordered_map>

#include "paddle/cinn/hlir/framework/pir/utils.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/cinn/utils/type_defs.h"
#include "paddle/common/enforce.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/gather_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/layer_norm_utils.h"
#include "paddle/pir/include/core/builtin_type.h"

namespace cinn::hlir::framework {
namespace {

using utils::Attribute;
using utils::AttributeMap;

const Attribute * GetAttr(const AttributeMap & attrs, const std::string & key) {
    auto it = attrs.find(key);
    return it == attrs.end() ? nullptr : &it->second;
}

const std::vector<int64_t> & LogicalShape(const LogicalShapeTable & shapes, ::pir::Value value) {
    const auto found = shapes.find(value);
    PADDLE_ENFORCE_NE(found, shapes.end(),
                     ::common::errors::InvalidArgument("tensor access is missing a logical shape fact"));
    return found->second;
}

AxisAccess MappedAxis(int64_t output_axis) {
    AxisAccess result;
    result.output_axis = output_axis;
    return result;
}

AxisAccess FullAxis() {
    AxisAccess result;
    result.kind = AxisAccessKind::kFull;
    return result;
}

OpTileAccess DescribeFullOperands(const ::pir::Operation & op, const LogicalShapeTable & shapes) {
    OpTileAccess result;
    // The mapper owns the runtime/attribute distinction. Dense Full literals
    // and shape operands can carry attributes without being runtime reads.
    // Preserve original PIR slots, including gaps before later pad operands.
    for (const auto slot : pir::CompatibleInfo::RuntimeOperandIndices(op)) {
        const auto i = static_cast<uint32_t>(slot);
        const auto value = op.operand_source(i);
        if (!value || !value.type().isa<::pir::DenseTensorType>()) {
            continue;
        }
        OperandAccess access;
        access.access_id = i;
        access.operand_index = i;
        access.input_axes.assign(LogicalShape(shapes, value).size(), FullAxis());
        result.tensor_reads.push_back(std::move(access));
    }
    return result;
}

OpTileAccess DescribeBroadcastAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) {
    PADDLE_ENFORCE_EQ(op.num_results(), 1U,
                     ::common::errors::InvalidArgument("pointwise tile access requires one result"));
    auto result = DescribeFullOperands(op, shapes);
    const auto & output = LogicalShape(shapes, op.result(0));
    for (auto & read : result.tensor_reads) {
        const auto & input = LogicalShape(shapes, op.operand_source(read.operand_index));
        PADDLE_ENFORCE_LE(input.size(), output.size(),
                         ::common::errors::InvalidArgument("broadcast operand rank exceeds output rank"));
        for (size_t axis = 0; axis < input.size(); ++axis) {
            const size_t output_axis = output.size() - input.size() + axis;
            PADDLE_ENFORCE_EQ(input[axis] == 1 || input[axis] == output[output_axis], true,
                             ::common::errors::InvalidArgument("incompatible logical broadcast shape"));
            read.input_axes[axis] = MappedAxis(static_cast<int64_t>(output_axis));
            if (input[axis] == 1 && output[output_axis] != 1) {
                read.input_axes[axis].kind = AxisAccessKind::kBroadcast;
            }
        }
    }
    return result;
}

OpTileAccess DescribeWindowAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes,
                                bool convolution, bool algorithm);

// Explicit point and broadcast semantics for registered injective families.
class IdentitySpmdParallelInterface : public SpmdParallelInterface {
  public:
    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        return DescribeBroadcastAccess(op, shapes);
    }
};

// Quantization feature axes map directly; parameter vectors stay full.
class QuantizationSpmdParallelInterface : public IdentitySpmdParallelInterface {
  public:
    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        auto result = DescribeFullOperands(op, shapes);
        for (auto & read : result.tensor_reads) {
            if (read.operand_index == 0) {
                const auto & output = LogicalShape(shapes, op.result(0));
                PADDLE_ENFORCE_EQ(read.input_axes.size(), output.size(),
                                 ::common::errors::InvalidArgument("quantization feature rank mismatch"));
                for (size_t axis = 0; axis < read.input_axes.size(); ++axis) {
                    read.input_axes[axis] = MappedAxis(axis);
                }
            }
        }
        return result;
    }
};

// The selected source coordinate is non-affine; keep the data producer at a
// boundary while permitting output tiles on retained and index coordinates.
class GatherSpmdParallelInterface : public SpmdParallelInterface {
  public:
    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        auto result = DescribeFullOperands(op, shapes);
        PADDLE_ENFORCE_EQ(result.tensor_reads.size(), 2U,
                         ::common::errors::InvalidArgument("Gather requires data and indices"));
        const auto & data = LogicalShape(shapes, op.operand_source(0));
        const auto & indices = LogicalShape(shapes, op.operand_source(1));
        const int64_t axis = ::paddle::dialect::GatherAxis(op.attributes(), data.size());
        const bool scalar = ::paddle::dialect::GatherIndexIsScalar(op.attributes(), indices);
        const int64_t index_rank = scalar ? 0 : indices.size();
        for (int64_t d = 0; d < static_cast<int64_t>(data.size()); ++d) {
            if (d != axis) result.tensor_reads[0].input_axes[d] = MappedAxis(d < axis ? d : d - 1 + index_rank);
        }
        if (!scalar) {
            for (int64_t d = 0; d < index_rank; ++d) result.tensor_reads[1].input_axes[d] = MappedAxis(axis + d);
        }
        return result;
    }
    bool RequiresBoundaryFeatureInput(const ::pir::Operation &) const override { return true; }
};

class GatherElementsSpmdParallelInterface : public SpmdParallelInterface {
  public:
    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        auto result = DescribeFullOperands(op, shapes);
        PADDLE_ENFORCE_EQ(result.tensor_reads.size(), 2U,
                          ::common::errors::InvalidArgument("GatherElements requires data and indices"));
        const auto & data    = LogicalShape(shapes, op.operand_source(0));
        const auto & indices = LogicalShape(shapes, op.operand_source(1));
        PADDLE_ENFORCE_EQ(data.size(), indices.size(),
                          ::common::errors::InvalidArgument("GatherElements data and index ranks differ"));
        const int64_t axis = ::paddle::dialect::GatherAxis(op.attributes(), data.size());
        for (int64_t d = 0; d < static_cast<int64_t>(data.size()); ++d) {
            if (d != axis) {
                result.tensor_reads[0].input_axes[d] = MappedAxis(d);
            }
            result.tensor_reads[1].input_axes[d] = MappedAxis(d);
        }
        return result;
    }
    bool RequiresBoundaryFeatureInput(const ::pir::Operation &) const override { return true; }
};

// Resize gathers from the full spatial image. Rational output-to-input maps
// are not integer-affine halo maps, so the feature stays a DDR boundary;
// batch and channel still follow the output tile without replication.
class Resize2dSpmdParallelInterface : public SpmdParallelInterface {
  public:
    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        auto result = DescribeFullOperands(op, shapes);
        PADDLE_ENFORCE_EQ(result.tensor_reads.front().input_axes.size(), 4U,
                         ::common::errors::InvalidArgument("Resize feature access requires NHWC rank four"));
        result.tensor_reads.front().input_axes[0] = MappedAxis(0);
        result.tensor_reads.front().input_axes[3] = MappedAxis(3);
        return result;
    }

    bool RequiresBoundaryFeatureInput(const ::pir::Operation &) const override { return true; }

};

// LayerNorm owns the complete normalized suffix. Only independent prefix
// coordinates map to the worker tile; affine remains a complete read.
class LayerNormSpmdParallelInterface : public SpmdParallelInterface {
  public:
    std::vector<int64_t> FullOutputAxes(const ::pir::Operation & op) const override {
        const auto rank = static_cast<int64_t>(ReadLogicalShape(op.result(0)).size());
        const auto axis = paddle::dialect::LayerNormAxis(op.attributes(), rank);
        std::vector<int64_t> result;
        for (int64_t i = axis; i < rank; ++i) result.push_back(i);
        return result;
    }

    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        auto         result = DescribeFullOperands(op, shapes);
        const auto & output = LogicalShape(shapes, op.result(0));
        const auto   rank   = static_cast<int64_t>(output.size());
        const auto   axis   = FullOutputAxes(op).front();
        for (auto & read : result.tensor_reads) {
            if (read.operand_index != 0) {
                continue;
            }
            PADDLE_ENFORCE_EQ(read.input_axes.size(), output.size(),
                              ::common::errors::InvalidArgument("layer_norm feature rank mismatch"));
            for (int64_t i = 0; i < rank; ++i) {
                if (i < axis) {
                    read.input_axes[static_cast<std::size_t>(i)] = MappedAxis(i);
                }
            }
        }
        return result;
    }
};

// Softmax and LogSoftmax own complete distributions while its independent coordinates
// follow the output tile. Output ownership is local to this op, not a kReduce
// role propagated into downstream joins of differently normalized branches.
class SoftmaxSpmdParallelInterface : public SpmdParallelInterface {
  public:
    std::vector<int64_t> FullOutputAxes(const ::pir::Operation & op) const override {
        const int64_t rank = ReadLogicalShape(op.result(0)).size();
        PADDLE_ENFORCE_GT(rank, 0, ::common::errors::InvalidArgument("softmax requires a ranked output"));
        int64_t axis = -1;
        if (op.HasAttribute("axis")) {
            const auto attr = op.attribute("axis");
            if (const auto value = attr.dyn_cast<::pir::Int64Attribute>()) axis = value.data();
            else if (const auto value = attr.dyn_cast<::pir::Int32Attribute>()) axis = value.data();
            else PADDLE_THROW(::common::errors::InvalidArgument("softmax axis must be an integer"));
        }
        if (axis < 0) axis += rank;
        PADDLE_ENFORCE_EQ(axis >= 0 && axis < rank, true,
                          ::common::errors::InvalidArgument("softmax axis is out of range"));
        return { axis };
    }

    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        auto result = DescribeFullOperands(op, shapes);
        const auto & output = LogicalShape(shapes, op.result(0));
        const int64_t axis = FullOutputAxes(op).front();
        PADDLE_ENFORCE_EQ(result.tensor_reads.size(), 1UL,
                          ::common::errors::InvalidArgument("softmax requires one feature input"));
        auto & feature = result.tensor_reads.front();
        PADDLE_ENFORCE_EQ(feature.input_axes.size(), output.size(),
                          ::common::errors::InvalidArgument("softmax feature rank mismatch"));
        for (size_t i = 0; i < output.size(); ++i) {
            if (static_cast<int64_t>(i) != axis) feature.input_axes[i] = MappedAxis(i);
        }
        return result;
    }
};

class ConcatSpmdParallelInterface : public SpmdParallelInterface {
  public:
    static int64_t Axis(const ::pir::Operation & op, size_t rank) {
        const auto attr = op.attribute("axis");
        PADDLE_ENFORCE_EQ(attr.isa<::pir::Int32Attribute>() || attr.isa<::pir::Int64Attribute>(), true,
                          ::common::errors::InvalidArgument("concat axis must be integer"));
        int64_t axis = attr.isa<::pir::Int32Attribute>() ? attr.dyn_cast<::pir::Int32Attribute>().data()
                                                      : attr.dyn_cast<::pir::Int64Attribute>().data();
        if (axis < 0) axis += rank;
        PADDLE_ENFORCE_EQ(axis >= 0 && axis < static_cast<int64_t>(rank), true,
                          ::common::errors::InvalidArgument("concat axis is out of range"));
        return axis;
    }
    std::vector<int64_t> FullOutputAxes(const ::pir::Operation & op) const override {
        return { Axis(op, op.result(0).type().dyn_cast<::pir::DenseTensorType>().dims().size()) };
    }
    bool RequiresAtomicExecutionWhenStandalone() const override { return true; }
    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        PADDLE_ENFORCE_EQ(op.num_results(), 1U,
                          ::common::errors::InvalidArgument("concat requires one result"));
        const auto & output = LogicalShape(shapes, op.result(0));
        const auto axis = Axis(op, output.size());
        auto result = DescribeFullOperands(op, shapes);
        int64_t channels = 0;
        for (auto & read : result.tensor_reads) {
            const auto & input = LogicalShape(shapes, op.operand_source(read.operand_index));
            PADDLE_ENFORCE_EQ(input.size(), output.size(),
                              ::common::errors::InvalidArgument("concat input rank mismatch"));
            for (size_t a = 0; a < input.size(); ++a) {
                PADDLE_ENFORCE_GT(input[a], 0, ::common::errors::InvalidArgument("concat requires positive dimensions"));
                if (a == static_cast<size_t>(axis)) continue;
                PADDLE_ENFORCE_EQ(input[a], output[a],
                                  ::common::errors::InvalidArgument("concat non-axis extent mismatch"));
                read.input_axes[a] = MappedAxis(a);
            }
            PADDLE_ENFORCE_LE(input[axis], output[axis] - channels,
                              ::common::errors::InvalidArgument("concat sections exceed output"));
            channels += input[axis];
        }
        PADDLE_ENFORCE_EQ(channels, output[axis],
                          ::common::errors::InvalidArgument("concat sections do not cover output"));
        return result;
    }
};

class ForbiddenMergeSpmdParallelInterface : public IdentitySpmdParallelInterface {
  public:
    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        // Atomic execution reads complete operands once and writes every
        // result in its own logical domain. Keep result slots explicit for
        // split and other multi-output data movement.
        auto result = DescribeFullOperands(op, shapes);
        const auto reads = result.tensor_reads;
        for (uint32_t output = 1; output < op.num_results(); ++output) {
            for (auto read : reads) {
                read.output_index = output;
                read.access_id = output * op.num_operands() + read.operand_index;
                result.tensor_reads.push_back(std::move(read));
            }
        }
        return result;
    }

    bool ForbidsGroupMerge() const override { return true; }

};

// These transforms exist only in the hoisted initialization closure. Their
// registry entries describe complete preparation reads without advertising a
// worker tiling path. Other preparation ops (copy/cast/arithmetic/col_scale/DQ)
// also have runtime uses and retain their ordinary explicit interfaces.
class InitPreparationSpmdParallelInterface : public ForbiddenMergeSpmdParallelInterface {
  public:
    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        const auto * parent = op.GetParentOp();
        PADDLE_ENFORCE_EQ(parent != nullptr && parent->name() == "pd_op.module_init", true,
                          ::common::errors::InvalidArgument("initialization preparation requires ModuleInit"));
        return DescribeFullOperands(op, shapes);
    }
};

// Reduction axes are explicit operator attributes; output tile dimensions
// cannot distinguish a reduction from a size-one tail on a mapped axis.
class ReduceSpmdParallelInterface : public SpmdParallelInterface {
  public:
    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        auto result = DescribeFullOperands(op, shapes);
        const auto & input = LogicalShape(shapes, op.operand_source(0));
        const auto & output = LogicalShape(shapes, op.result(0));
        const auto attrs = pir::CompatibleInfo::ConvertAttributes(op);
        const auto * axis_attr = GetAttr(attrs, "axis");
        PADDLE_ENFORCE_NOT_NULL(axis_attr, ::common::errors::InvalidArgument("reduction access requires explicit axes"));
        std::vector<int64_t> axes;
        if (const auto * values = std::get_if<std::vector<int64_t>>(axis_attr)) {
            axes = *values;
        } else if (const auto * values = std::get_if<std::vector<int>>(axis_attr)) {
            axes.assign(values->begin(), values->end());
        } else {
            PADDLE_THROW(::common::errors::InvalidArgument("reduction axes must be an integer array"));
        }
        const auto * all_attr = GetAttr(attrs, "reduce_all");
        const bool all = axes.empty() || (all_attr && std::get<bool>(*all_attr));
        std::vector<bool> reduced(input.size(), all);
        for (auto axis : axes) {
            if (axis < 0) axis += static_cast<int64_t>(input.size());
            PADDLE_ENFORCE_EQ(axis >= 0 && axis < static_cast<int64_t>(input.size()), true,
                              ::common::errors::InvalidArgument("reduction access axis is out of range"));
            reduced[axis] = true;
        }
        const auto * keep_attr = GetAttr(attrs, "keepdim");
        const bool keep = keep_attr && std::get<bool>(*keep_attr);
        auto & feature = result.tensor_reads.front();
        size_t output_axis = 0;
        for (size_t axis = 0; axis < input.size(); ++axis) {
            if (!reduced[axis]) {
                PADDLE_ENFORCE_EQ(output_axis < output.size() && input[axis] == output[output_axis], true,
                                  ::common::errors::InvalidArgument("reduction access has a stale logical output"));
                feature.input_axes[axis] = MappedAxis(output_axis);
            }
            if (!reduced[axis] || keep) ++output_axis;
        }
        PADDLE_ENFORCE_EQ(output_axis, output.size(),
                          ::common::errors::InvalidArgument("reduction output rank differs from declared axes"));
        return result;
    }
};

// Shared helper for the windowed ops (conv2d/pool2d). Resolves the spatial and
// channel axis indices from `data_format` and expands the output spatial tile
// into the input spatial tile with stride/padding/kernel halo.
struct WindowAxis {
    // NHWC default: [N, H, W, C]. Note h/w are 1/2, not 0/1 -- with 0/1 the
    // batch assignment below silently overwrites the H halo and `w` lands on the
    // H axis, which only looks right while exactly one spatial axis is tiled.
    int64_t h{ 1 };
    int64_t w{ 2 };
    int64_t c{ 3 };
};

std::vector<int64_t> ReadWindowIntVec(const ::pir::Operation & op, const std::string & key,
                                    std::initializer_list<int64_t> defaults) {
    if (!op.HasAttribute(key)) {
        return defaults;
    }
    const auto array = op.attribute(key).dyn_cast<::pir::ArrayAttribute>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(array), true,
                     ::common::errors::InvalidArgument("window attribute '%s' must be an integer array", key));
    std::vector<int64_t> result;
    for (const auto attribute : array.AsVector()) {
        if (const auto extent = attribute.dyn_cast<::pir::Int64Attribute>()) {
            result.push_back(extent.data());
        } else if (const auto extent = attribute.dyn_cast<::pir::Int32Attribute>()) {
            result.push_back(extent.data());
        } else {
            PADDLE_THROW(::common::errors::InvalidArgument("window attribute '%s' needs int32 or int64 entries", key));
        }
    }
    return result;
}

OpTileAccess DescribeWindowAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes,
                                bool convolution, bool algorithm) {
    const auto format = op.attribute("data_format").dyn_cast<::pir::StrAttribute>();
    const auto layout = spe::LayoutAxes::From(format ? format.AsString() : algorithm ? "NHWC" : "NCHW");
    const WindowAxis axes{ layout.h, layout.w, layout.c };
    auto result = DescribeFullOperands(op, shapes);
    PADDLE_ENFORCE_EQ(result.tensor_reads.empty(), false,
                     ::common::errors::InvalidArgument("window access requires a feature operand"));
    auto & feature = result.tensor_reads.front();
    PADDLE_ENFORCE_EQ(feature.operand_index, 0U,
                     ::common::errors::InvalidArgument("window feature must occupy operand zero"));
    PADDLE_ENFORCE_EQ(feature.input_axes.size(), 4U,
                     ::common::errors::InvalidArgument("window feature must have rank four"));
    PADDLE_ENFORCE_EQ(LogicalShape(shapes, op.result(0)).size(), 4U,
                     ::common::errors::InvalidArgument("window output must have rank four"));
    feature.input_axes[0] = MappedAxis(0);
    const auto name = pir::CompatibleInfo::OpName(op);
    if (!convolution || name == "conv2d_dw" || name == "depthwise_conv2d") {
        feature.input_axes[axes.c] = MappedAxis(axes.c);
    }

    const auto global_attr = op.attribute("global_pooling").dyn_cast<::pir::BoolAttribute>();
    const auto origin_global_attr = op.attribute("origin_global_pooling").dyn_cast<::pir::BoolAttribute>();
    const bool global = !convolution &&
                        (name == "poolnd_global_avg" || name == "poolnd_global_max" ||
                         (global_attr && global_attr.data()) || (origin_global_attr && origin_global_attr.data()));
    if (global) {
        return result;
    }

    // Read semantic PIR facts directly. The legacy CINN attribute projection
    // narrows some arrays to int32 and drops generic convolution dilation.
    auto kernel = ReadWindowIntVec(op, algorithm ? "kernel_size" : "kernel_shape", { 1, 1 });
    if (convolution && !algorithm) {
        const auto & weight = LogicalShape(shapes, op.operand_source(1));
        PADDLE_ENFORCE_EQ(weight.size(), 4U,
                         ::common::errors::InvalidArgument("generic convolution weights must have rank four"));
        kernel = { weight[2], weight[3] };
    }
    const auto stride = ReadWindowIntVec(op, "strides", { 1, 1 });
    const auto dilation = ReadWindowIntVec(op, "dilations", { 1, 1 });
    const auto padding = ReadWindowIntVec(op, algorithm ? "paddings" : "pads", { 0, 0 });
    PADDLE_ENFORCE_EQ(kernel.size(), 2U, ::common::errors::InvalidArgument("window access needs two kernel extents"));
    PADDLE_ENFORCE_EQ(stride.size(), 2U, ::common::errors::InvalidArgument("window access needs two strides"));
    PADDLE_ENFORCE_EQ(dilation.size(), 2U, ::common::errors::InvalidArgument("window access needs two dilations"));
    PADDLE_ENFORCE_EQ(padding.size() == 2 || padding.size() == 4, true,
                     ::common::errors::InvalidArgument("window access needs two or four paddings"));
    for (size_t spatial = 0; spatial < 2; ++spatial) {
        PADDLE_ENFORCE_GT(stride[spatial], 0, ::common::errors::InvalidArgument("window stride must be positive"));
        PADDLE_ENFORCE_GT(dilation[spatial], 0, ::common::errors::InvalidArgument("window dilation must be positive"));
        PADDLE_ENFORCE_GT(kernel[spatial], 0, ::common::errors::InvalidArgument("window kernel extent must be positive"));
        PADDLE_ENFORCE_GE(padding[spatial], 0, ::common::errors::InvalidArgument("window padding must be nonnegative"));
        const auto axis = spatial == 0 ? axes.h : axes.w;
        auto & access = feature.input_axes[axis];
        access = MappedAxis(axis);
        access.scale = stride[spatial];
        access.shift = -static_cast<int64_t>(padding[spatial]);
        access.tap_count = kernel[spatial];
        access.tap_stride = dilation[spatial];
    }
    return result;
}

class ConvSpmdParallelInterface : public SpmdParallelInterface {
  public:
    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        return DescribeWindowAccess(op, shapes, true, false);
    }
};
// Inverse stride and divisibility are lowered inside an owned output tile.
// Until the access algebra has an inverse-window relation, require a materialized
// feature boundary and conservatively read complete H/W/C for the mapped batch.
class ConvTransposeSpmdParallelInterface : public SpmdParallelInterface {
  public:
    bool RequiresBoundaryFeatureInput(const ::pir::Operation &) const override { return true; }
    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        auto access = DescribeFullOperands(op, shapes);
        for (auto & read : access.tensor_reads) {
            if (read.operand_index != 0) { continue; }
            PADDLE_ENFORCE_EQ(read.input_axes.size(), 4U,
                              ::common::errors::InvalidArgument("ConvTranspose feature must be NHWC"));
            read.input_axes[0] = MappedAxis(0);
        }
        return access;
    }
};

class ConvAlgorithmSpmdParallelInterface : public SpmdParallelInterface {
  public:
    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        auto result = DescribeWindowAccess(op, shapes, true, true);
        if (op.isa<::paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp>()) {
            for (auto & read : result.tensor_reads) {
                if (read.operand_index == ::paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp::kResidual) {
                    PADDLE_ENFORCE_EQ(read.input_axes.size(), 4U,
                                      ::common::errors::InvalidArgument("conv_with_binary residual must have rank four"));
                    for (int64_t axis = 0; axis < 4; ++axis) {
                        read.input_axes[static_cast<std::size_t>(axis)] = MappedAxis(axis);
                    }
                }
            }
        }
        return result;
    }
};

// Stage-5 window pool algorithm ops (pool2d_avg / pool2d_max): same halo
// propagation as conv (stride/pad/kernel expand the output tile into the input
// receptive field), geometry read off typed accessors. Dilations widen the
// EFFECTIVE kernel ((k-1)*d+1) exactly as in the conv interface — the halo and
// the compute must agree on the tap footprint. Global pool reduces only H/W;
// N/C remain identity axes even when a channel tile has width one.
class PoolAlgorithmSpmdParallelInterface : public SpmdParallelInterface {
  public:
    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        return DescribeWindowAccess(op, shapes, false, true);
    }
};

class PoolSpmdParallelInterface : public SpmdParallelInterface {
  public:
    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        return DescribeWindowAccess(op, shapes, false, false);
    }
};

// Matmul with runtime operands (pd_op.matmul_mmt4d). The output [...,M,N] tiles
// along M, N and the leading batch axes; both operands are read in FULL along
// the contraction axis, which is what keeps the reduction complete on one
// worker. Each leading axis is a folded batch (attention's head axis): the batch
// slices are independent matmuls, so a worker that takes one of them reads only
// that slice of both operands.
//
// `transA` / `transB` only decide WHICH of an operand's last two axes
// is the free one; the contraction axis is mapped to nothing either way, so the
// tile map is the same for all four combinations.
//
// An operand's rank must equal the result's: a batch axis that broadcasts one
// operand against the other would need its own mapping rule, and none exists.
class MatmulSpmdParallelInterface : public SpmdParallelInterface {
  public:
    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        auto       result    = DescribeFullOperands(op, shapes);
        const auto out_shape = LogicalShape(shapes, op.result(0));
        PADDLE_ENFORCE_GE(out_shape.size(), 2U,
                          ::common::errors::InvalidArgument("matmul output must have at least two axes"));
        const auto read_flag = [&op](const char * name) {
            const auto attr = op.attribute(name);
            return attr && attr.dyn_cast<::pir::BoolAttribute>() && attr.dyn_cast<::pir::BoolAttribute>().data();
        };
        const bool transA = read_flag("transA");
        const bool transB = read_flag("transB");
        for (auto & read : result.tensor_reads) {
            const auto shape = LogicalShape(shapes, op.operand_source(read.operand_index));
            if (read.operand_index == 2U) {
                PADDLE_ENFORCE_EQ(shape == std::vector<int64_t>{ out_shape.back() }, true,
                                  ::common::errors::InvalidArgument("runtime matmul bias must have logical [N] shape"));
                // The float epilogue indexes global N; tail staging copies the
                // complete bias. Keep its backing full even for an N tile.
                continue;
            }
            PADDLE_ENFORCE_EQ(read.operand_index < 2U, true,
                              ::common::errors::InvalidArgument("runtime matmul supports only lhs, rhs and bias"));
            PADDLE_ENFORCE_EQ(read.input_axes.size(), shape.size(),
                              ::common::errors::InvalidArgument("matmul operand access rank mismatch"));
            PADDLE_ENFORCE_EQ(shape.size(), out_shape.size(),
                              ::common::errors::InvalidArgument("matmul operand and result ranks must agree"));
            const int64_t rank     = static_cast<int64_t>(shape.size());
            const bool    is_lhs   = read.operand_index == 0;
            const bool    transposed = is_lhs ? transA : transB;
            // Index (0 or 1) of the free axis inside the operand's last two
            // axes. A transposed operand stores the contraction axis last.
            const int64_t free_slot = is_lhs ? (transposed ? 1 : 0) : (transposed ? 0 : 1);
            const int64_t free_output_axis = is_lhs ? rank - 2 : rank - 1;
            for (int64_t axis = 0; axis < rank; ++axis) {
                if (axis < rank - 2) {
                    PADDLE_ENFORCE_EQ(shape[axis], out_shape[axis],
                                      ::common::errors::InvalidArgument("TileCompiler runtime matmul does not support batch broadcasting"));
                    read.input_axes[axis] = MappedAxis(axis);
                } else if (axis - (rank - 2) == free_slot) {
                    read.input_axes[axis] = MappedAxis(free_output_axis);
                }
                // The remaining axis is the contraction: it stays full.
            }
        }
        return result;
    }
};

// Matmul with a pre-packed constant rhs (pd_op.matmul_mmt4d_constant). The
// output `[batch..., M, N]` tiles along M and N; the lhs `[batch..., M, K]`
// follows M with K kept full (K is a contraction axis, never tiled). A batched
// activation — a transformer's positions x 1 x features — keeps its leading
// axes; each is independent of the others, so it maps one-to-one onto the
// output tile just like a batch axis anywhere else. Packed RHS and bias keep
// full backing envelopes for their existing preparation reads; the schedule
// records exact block traffic independently.
class MatmulMmt4dSpmdParallelInterface : public SpmdParallelInterface {
  public:
    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        auto         result = DescribeFullOperands(op, shapes);
        const auto & output = LogicalShape(shapes, op.result(0));
        PADDLE_ENFORCE_GE(output.size(), 2U,
                          ::common::errors::InvalidArgument("packed matmul output needs logical [..., M, N] shape"));
        const auto rank = static_cast<int64_t>(output.size());
        for (auto & read : result.tensor_reads) {
            if (read.operand_index == 0) {
                PADDLE_ENFORCE_EQ(read.input_axes.size(), output.size(),
                                  ::common::errors::InvalidArgument("packed matmul lhs rank must match the result"));
                // Leading batch axes follow the output one-to-one; M maps to the
                // output's M axis; the contraction axis last stays full.
                for (int64_t axis = 0; axis < rank - 2; ++axis) {
                    read.input_axes[static_cast<std::size_t>(axis)] = MappedAxis(axis);
                }
                read.input_axes[static_cast<std::size_t>(rank - 2)] = MappedAxis(rank - 2);
            } else if (read.operand_index == 2) {
                PADDLE_ENFORCE_EQ(read.input_axes.size(), 1U,
                                  ::common::errors::InvalidArgument("packed matmul bias must have logical [N] shape"));
            } else if (op.isa<::paddle::dialect::MatmulMmt4dConstantWithBinaryOp>() &&
                       read.operand_index == ::paddle::dialect::MatmulMmt4dConstantWithBinaryOp::kResidual) {
                PADDLE_ENFORCE_EQ(read.input_axes.size(), output.size(),
                                  ::common::errors::InvalidArgument(
                                      "packed matmul residual rank must match the result"));
                for (int64_t axis = 0; axis < rank; ++axis) {
                    read.input_axes[static_cast<std::size_t>(axis)] = MappedAxis(axis);
                }
            }
        }
        // The packed RHS uses floor(N/nb), outside the integer-affine feature
        // map. Tail-N preparation also copies the complete bias before the
        // compute block reads it. Both backing envelopes therefore stay full;
        // the frozen schedule retains exact compute reads and their traffic,
        // without changing packed storage, preparation, or the kernel ABI.
        return result;
    }
};

// Squeeze-and-excitation module: the GAP reduces the WHOLE spatial plane and
// the two 1x1 FCs mix the full channel axis, so operand 0 (the feature map)
// must be read in full regardless of the output tile. The broadcast multiply
// then reads the same full feature map at the output tile's coordinates. This
// forces a group cut immediately before the SE module (a producer's tile is
// never "exactly" the full map), so the feature map arrives as a boundary
// tensor and the GAP sees the full HxW plane instead of a per-tile partial
// average. The OUTPUT remains tileable: each worker recomputes the small scale
// vector, then multiplies only its disjoint output spatial/channel tile.
class SEModuleSpmdParallelInterface : public SpmdParallelInterface {
  public:
    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        auto result = DescribeFullOperands(op, shapes);
        OperandAccess gate = result.tensor_reads.front();
        gate.access_id = op.num_operands();
        for (size_t axis = 0; axis < gate.input_axes.size(); ++axis) {
            gate.input_axes[axis] = MappedAxis(axis);
        }
        result.tensor_reads.push_back(std::move(gate));
        return result;
    }

    bool RequiresBoundaryFeatureInput(const ::pir::Operation & op) const override {
        (void)op;
        return true;
    }
};

// pd_op.permute_single_axis: the moved axis is the channel — input axis `from`
// becomes output axis `to`, every other axis keeps relative order. The reverse
// propagation maps the output tile back through that correspondence (the output
// channel tile feeds the input channel axis, each spatial tile its matching
// spatial input axis), so the planner can analyse the op's axis mapping instead
// of treating a whole transpose as an opaque full-tensor sync.
//
// It is NOT a forbidden-merge op: a rank-preserving single-axis move carries a
// well-defined {from,to} bijection, so it fuses with a downstream NHWC consumer
// (e.g. an NCHW->NHWC layout permute feeding the first conv). The consumer reads
// the permute's output through its own axis correspondence (halo included), and
// the permute's spatial axes are split exactly like the consumer's — the fusion
// only needs the spatial tile to be contiguous along the moved-fold inner axis,
// which the lowering enforces. rank-CHANGING re-layouts (reshape/flatten) stay
// atomic; a single-axis move does not.
class PermuteSingleAxisSpmdParallelInterface : public SpmdParallelInterface {
  public:
    OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const override {
        const auto permute = op.dyn_cast<::paddle::dialect::PermuteSingleAxisOp>();
        PADDLE_ENFORCE_EQ(static_cast<bool>(permute), true,
                         ::common::errors::InvalidArgument("axis permute access requires a permute op"));
        auto result = DescribeFullOperands(op, shapes);
        auto & axes = result.tensor_reads.front().input_axes;
        const int64_t from = permute.from();
        const int64_t to = permute.to();
        for (int64_t axis = 0; axis < static_cast<int64_t>(axes.size()); ++axis) {
            int64_t output_axis = axis;
            if (axis == from) {
                output_axis = to;
            } else if (from < to && axis > from && axis <= to) {
                output_axis = axis - 1;
            } else if (to < from && axis >= to && axis < from) {
                output_axis = axis + 1;
            }
            axes[axis] = MappedAxis(output_axis);
        }
        return result;
    }

    bool RequiresBoundaryFeatureInput(const ::pir::Operation & op) const override {
        (void)op;
        return true;
    }
};

std::unordered_map<std::string, SpmdParallelInterface *> & Registry() {
    static std::unordered_map<std::string, SpmdParallelInterface *> registry;
    return registry;
}

}  // namespace

OpTileAccess SpmdParallelInterface::DescribeTileAccess(const ::pir::Operation & op,
                                                    const LogicalShapeTable & /*shapes*/) const {
    OpTileAccess result;
    result.legacy = true;
    result.legacy_reason = "explicit legacy tile access for " + op.name();
    return result;
}

std::vector<SpmdTile> SpmdParallelInterface::PropagateInputTiles(const SpmdTile & output_tile,
                                                                const ::pir::Operation & op) const {
    PADDLE_ENFORCE_GT(op.num_results(), 0U,
                      ::common::errors::InvalidArgument("budget tile adapter requires an output"));
    PADDLE_ENFORCE_EQ(output_tile.start.size(), output_tile.size.size(),
                      ::common::errors::InvalidArgument("output tile start/size rank mismatch"));
    LogicalShapeTable shapes;
    for (const auto value : op.results()) {
        if (value.type().isa<::pir::DenseTensorType>()) shapes.emplace(value, ReadLogicalShape(value));
    }
    for (const auto value : op.operands_source()) {
        if (value && value.type().isa<::pir::DenseTensorType>()) shapes.emplace(value, ReadLogicalShape(value));
    }
    const auto & output_shape = LogicalShape(shapes, op.result(0));
    TensorRegion output;
    // Legacy budget shape arithmetic represents a scalar with one unit axis.
    // Keep that projection at this boundary; descriptors remain rank zero.
    if (output_shape.empty() && !output_tile.size.empty()) {
        PADDLE_ENFORCE_EQ(output_tile.start == std::vector<int64_t>{ 0 } &&
                              output_tile.size.size() == 1 && output_tile.size[0] >= 0 && output_tile.size[0] <= 1,
                          true, ::common::errors::InvalidArgument("scalar budget tile must contain zero or one element"));
        output.empty = ir::Expr(output_tile.size[0] == 0);
    } else {
        PADDLE_ENFORCE_EQ(output_tile.size.size(), output_shape.size(),
                          ::common::errors::InvalidArgument("budget tile rank differs from logical output"));
        for (size_t axis = 0; axis < output_shape.size(); ++axis) {
            PADDLE_ENFORCE_GE(output_tile.size[axis], 0,
                              ::common::errors::InvalidArgument("output tile size must be nonnegative"));
            output.axes.push_back({ ir::Expr(output_tile.start[axis]), ir::Expr(output_tile.size[axis]) });
        }
    }
    const auto description = DescribeTileAccess(op, shapes);
    PADDLE_ENFORCE_EQ(description.legacy, false,
                      ::common::errors::InvalidArgument("budget requires an explicit operand access descriptor"));
    std::vector<std::optional<TensorRegion>> requests(op.num_operands());
    for (const auto & access : description.tensor_reads) {
        PADDLE_ENFORCE_LT(access.operand_index, op.num_operands(),
                          ::common::errors::InvalidArgument("budget access operand slot is out of range"));
        PADDLE_ENFORCE_LT(access.output_index, op.num_results(),
                          ::common::errors::InvalidArgument("budget access output slot is out of range"));
        auto read_output = output;
        if (access.output_index != 0) {
            bool full_output = !SimplifyTileExpr(RegionIsEmpty(output)).as_bool();
            for (size_t axis = 0; axis < output_shape.size(); ++axis) {
                full_output &= output_tile.start[axis] == 0 && output_tile.size[axis] == output_shape[axis];
            }
            PADDLE_ENFORCE_EQ(ForbidsGroupMerge() && full_output, true,
                              ::common::errors::InvalidArgument("multi-result budget adaptation requires atomic full outputs"));
            read_output = LogicalDomain(LogicalShape(shapes, op.result(access.output_index)));
        }
        auto request = RequiredInputRegion(access, read_output,
                                            LogicalShape(shapes, op.operand_source(access.operand_index)));
        auto & combined = requests[access.operand_index];
        combined = combined ? CoverRegions(*combined, request) : std::move(request);
    }
    std::vector<SpmdTile> result(op.num_operands());
    for (size_t slot = 0; slot < requests.size(); ++slot) {
        if (!requests[slot]) continue;  // Attribute/absent slots occupy no storage.
        const auto & request = *requests[slot];
        if (request.axes.empty()) {
            result[slot] = { { 0 }, { SimplifyTileExpr(RegionIsEmpty(request)).as_bool() ? 0 : 1 } };
            continue;
        }
        for (const auto & axis : request.axes) {
            const auto begin = SimplifyTileExpr(axis.begin);
            const auto size = SimplifyTileExpr(axis.size);
            PADDLE_ENFORCE_EQ(begin.is_constant() && size.is_constant(), true,
                              ::common::errors::InvalidArgument("budget adapter requires static access bounds"));
            result[slot].start.push_back(begin.as_int64());
            result[slot].size.push_back(size.as_int64());
        }
    }
    return result;
}

SpmdParallelInterface * GetSpmdParallelInterface(const std::string & op_name) {
    auto & registry = Registry();
    auto   it       = registry.find(op_name);
    PADDLE_ENFORCE_NE(it, registry.end(),
                      ::common::errors::InvalidArgument(
                          "op '%s' has no SpmdParallelInterface registered: an unregistered op used to fall back "
                          "to the identity tile propagation silently, which mis-tiles any op with real "
                          "receptive-field or gather semantics. Identity semantics are opt-in: register the op "
                          "explicitly (see the registrar below) or give it a real interface",
                          op_name));
    return it->second;
}

SpmdTile UnionSpmdTiles(const SpmdTile & existing, const SpmdTile & incoming) {
    PADDLE_ENFORCE_EQ(existing.start.size(), existing.size.size(),
                      ::common::errors::InvalidArgument("existing tile start/size rank mismatch"));
    PADDLE_ENFORCE_EQ(incoming.start.size(), incoming.size.size(),
                      ::common::errors::InvalidArgument("incoming tile start/size rank mismatch"));
    PADDLE_ENFORCE_EQ(existing.start.size(), incoming.start.size(),
                      ::common::errors::InvalidArgument("tile union rank mismatch"));

    SpmdTile result;
    result.start.resize(existing.start.size());
    result.size.resize(existing.size.size());
    for (std::size_t axis = 0; axis < result.start.size(); ++axis) {
        PADDLE_ENFORCE_GE(existing.size[axis], 0,
                          ::common::errors::InvalidArgument("existing tile size must not be negative"));
        PADDLE_ENFORCE_GE(incoming.size[axis], 0,
                          ::common::errors::InvalidArgument("incoming tile size must not be negative"));
        const int64_t lo = std::min(existing.start[axis], incoming.start[axis]);
        const int64_t hi =
            std::max(existing.start[axis] + existing.size[axis], incoming.start[axis] + incoming.size[axis]);
        result.start[axis] = lo;
        result.size[axis]  = hi - lo;
    }
    return result;
}

void RegisterSpmdParallelInterface(const std::string & op_name, std::unique_ptr<SpmdParallelInterface> iface) {
    Registry().emplace(op_name, iface.release());
}

// Register the concrete interfaces once at static-init time. Identity is NOT
// a fallback: an op reaches this registry only by being listed, so every op
// the pipeline can query is either named here with its real semantics or
// explicitly declared injective (the elementwise family).
namespace {

struct SpmdInterfaceRegistrar {
    SpmdInterfaceRegistrar() {
        // Elementwise / injective family: the output tile maps one-to-one onto
        // each input tile (broadcast axes stay size 1). These are the ops the
        // frontend can emit for the tile compiler's claimed elementwise set —
        // registering them keeps identity semantics EXPLICIT instead of the
        // old silent fallback. Names are CompatibleInfo::OpName-resolved
        // ("pd_op.add" -> "elementwise_add"), the same key the lookup uses.
        for (const char * name :
             { "elementwise_add", "subtract", "elementwise_mul", "divide", "mod", "relu", "abs", "sigmoid", "tanh",
               "exp", "expm1", "round", "sign", "mish", "shrink", "thresholded_relu",
               "clip", "swish", "hard_sigmoid", "hard_swish", "gelu", "cast", "copy", "erf", "sqrt", "log", "log1p",
               "neg",
               "softplus", "sin", "cos", "pow", "prelu", "geglu", "swiglu", "logical_not", "logical_and", "logical_or",
               "logical_xor", "bitwise_not", "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_left_shift",
               "bitwise_right_shift" }) {
            RegisterSpmdParallelInterface(name, std::make_unique<IdentitySpmdParallelInterface>());
        }
        for (const char * name : { "reduce_sum", "reduce_mean", "reduce_max", "reduce_min", "reduce_prod" }) {
            RegisterSpmdParallelInterface(name, std::make_unique<ReduceSpmdParallelInterface>());
        }
        // There is no "conv2d" / "depthwise_conv2d" / "matmul" entry on purpose:
        // specialization rewrites every one of them into the algorithm ops below
        // (a generic conv always becomes im2col-mmt4d, direct or dw; a generic
        // matmul becomes matmul_mmt4d_constant or matmul_mmt4d), so a query for
        // the generic name means the rewrite was skipped — which must fail loud
        // rather than tile an op whose algorithm was never chosen.
        RegisterSpmdParallelInterface("conv2d_transpose_mmt4d", std::make_unique<ConvTransposeSpmdParallelInterface>());
        RegisterSpmdParallelInterface("conv2d_im2col_mmt4d", std::make_unique<ConvAlgorithmSpmdParallelInterface>());
        RegisterSpmdParallelInterface("conv2d_im2col_mmt4d_with_binary",
                                      std::make_unique<ConvAlgorithmSpmdParallelInterface>());
        // The expanded form's window semantics are the same as the general
        // im2col conv's (stride/pad/kernel expand the output tile into the
        // input receptive field); its zero paddings and expanded kernel width
        // are read straight off the op, and the producer owns the padding.
        RegisterSpmdParallelInterface("conv2d_expand_im2col_mmt4d",
                                      std::make_unique<ConvAlgorithmSpmdParallelInterface>());
        RegisterSpmdParallelInterface("conv2d_direct", std::make_unique<ConvAlgorithmSpmdParallelInterface>());
        RegisterSpmdParallelInterface("conv2d_dw", std::make_unique<ConvAlgorithmSpmdParallelInterface>());
        RegisterSpmdParallelInterface("conv2d_gdw", std::make_unique<ConvAlgorithmSpmdParallelInterface>());
        RegisterSpmdParallelInterface("pool2d", std::make_unique<PoolSpmdParallelInterface>());
        RegisterSpmdParallelInterface("pool2d_avg", std::make_unique<PoolAlgorithmSpmdParallelInterface>());
        RegisterSpmdParallelInterface("pool2d_max", std::make_unique<PoolAlgorithmSpmdParallelInterface>());
        RegisterSpmdParallelInterface("poolnd_global_avg", std::make_unique<PoolAlgorithmSpmdParallelInterface>());
        RegisterSpmdParallelInterface("poolnd_global_max", std::make_unique<PoolAlgorithmSpmdParallelInterface>());
        RegisterSpmdParallelInterface("se_module", std::make_unique<SEModuleSpmdParallelInterface>());
        RegisterSpmdParallelInterface("quantize_linear", std::make_unique<QuantizationSpmdParallelInterface>());
        RegisterSpmdParallelInterface("dequantize_linear", std::make_unique<QuantizationSpmdParallelInterface>());
        // The fused int8 boundary maps its feature axis 1:1 like the explicit
        // Q/DQ pair it replaces; its four encoding scalars stay full reads.
        RegisterSpmdParallelInterface("requantize_linear", std::make_unique<QuantizationSpmdParallelInterface>());
        RegisterSpmdParallelInterface("matmul_mmt4d_constant", std::make_unique<MatmulMmt4dSpmdParallelInterface>());
        RegisterSpmdParallelInterface("matmul_mmt4d_constant_with_binary",
                                      std::make_unique<MatmulMmt4dSpmdParallelInterface>());
        RegisterSpmdParallelInterface("matmul_mmt4d", std::make_unique<MatmulSpmdParallelInterface>());
        for (const char * name : { "conv2d_transpose_mmt4d_pack_weight", "conv2d_mmt4d_pack_weight", "conv2d_direct_pack_weight",
                                  "conv2d_dw_pack_weight", "conv2d_gdw_pack_weight", "matmul_mmt4d_pack_weight",
                                  "col_sum", "assign_value" }) {
            RegisterSpmdParallelInterface(name, std::make_unique<InitPreparationSpmdParallelInterface>());
        }
        // Rank-changing layout ops are atomic: reshape/flatten read their full
        // input on one worker and act as a sync boundary. permute_single_axis
        // carries a real axis correspondence and is tileable; it only requires
        // its input to be a materialized boundary, then may head a compute group.
        RegisterSpmdParallelInterface("permute_single_axis", std::make_unique<PermuteSingleAxisSpmdParallelInterface>());
        // A nonconstant preparation computes the full channel vector once per invocation.
        RegisterSpmdParallelInterface("col_scale", std::make_unique<ForbiddenMergeSpmdParallelInterface>());
        RegisterSpmdParallelInterface("colsum_colscale_hp", std::make_unique<ForbiddenMergeSpmdParallelInterface>());
        RegisterSpmdParallelInterface("depth_to_space", std::make_unique<ForbiddenMergeSpmdParallelInterface>());
        RegisterSpmdParallelInterface("resize2d", std::make_unique<Resize2dSpmdParallelInterface>());
        RegisterSpmdParallelInterface("reshape", std::make_unique<ForbiddenMergeSpmdParallelInterface>());
        RegisterSpmdParallelInterface("flatten", std::make_unique<ForbiddenMergeSpmdParallelInterface>());
        RegisterSpmdParallelInterface("squeeze", std::make_unique<ForbiddenMergeSpmdParallelInterface>());
        RegisterSpmdParallelInterface("unsqueeze", std::make_unique<ForbiddenMergeSpmdParallelInterface>());
        // Split remains a standalone atomic data-movement boundary. Concat may
        // merge when its internal result is consumed within the group; its
        // singleton interface retains the original full-window execution.
        RegisterSpmdParallelInterface("split", std::make_unique<ForbiddenMergeSpmdParallelInterface>());
        RegisterSpmdParallelInterface("slice", std::make_unique<ForbiddenMergeSpmdParallelInterface>());
        // Gather sources stay boundary reads; independent output coordinates can split.
        RegisterSpmdParallelInterface("gather", std::make_unique<GatherSpmdParallelInterface>());
        RegisterSpmdParallelInterface("gather_elements", std::make_unique<GatherElementsSpmdParallelInterface>());
        RegisterSpmdParallelInterface("concat", std::make_unique<ConcatSpmdParallelInterface>());
        // Both normalization variants share complete-distribution ownership.
        RegisterSpmdParallelInterface("softmax", std::make_unique<SoftmaxSpmdParallelInterface>());
        // LayerNorm owns a complete row reduction but nothing else: the rows
        // themselves are independent, so it splits on every axis except the one
        // it normalizes (see LayerNormSpmdParallelInterface). This also permits
        // merging without forcing a one-worker group.
        RegisterSpmdParallelInterface("layer_norm", std::make_unique<LayerNormSpmdParallelInterface>());
        RegisterSpmdParallelInterface("log_softmax", std::make_unique<SoftmaxSpmdParallelInterface>());
    }
} registrar;

}  // namespace

}  // namespace cinn::hlir::framework
