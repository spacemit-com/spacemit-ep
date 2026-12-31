// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/dialect/operator/transforms/axis_role_analysis.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/pointwise_ops.h"
#include "paddle/common/ddim.h"
#include "paddle/common/enforce.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/attention_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/gather_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/pir/include/core/block.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/program.h"
#include "paddle/pir/include/core/value.h"

namespace cinn::dialect::ir {
namespace {

using ::pir::Operation;
using ::pir::Value;
using AxisRole = ::paddle::dialect::AxisRole;

// Keep input constraints separate from the public per-operation result table.
struct RoleAssignments {
    AxisRoleMap operations;
    // An unknown input axis retains its fallback; it is not a semantic fact.
    std::unordered_map<Value, std::vector<std::optional<AxisRole>>> inputs;
};

std::vector<int64_t> DenseDims(const Value & value) {
    const auto type = value.type().dyn_cast<::pir::DenseTensorType>();
    PADDLE_ENFORCE_NOT_NULL(type, ::common::errors::InvalidArgument("axis-role value is not a dense tensor"));
    return ::common::vectorize<int64_t>(type.dims());
}

// Graph inputs carry no defining op, so their roles come from a rank-based
// NHWC convention: [B,S,S,C] for rank 4, [B,S,S] rank 3, [C,C] rank 2, [C]
// rank 1. This is a fallback, not a layout fact: graph inputs can remain NCHW
// with an explicit adapter inserted by ORT. Layout-sensitive operators establish
// their own result roles from their declared layout. Rank-2/rank-1 defaults
// are layout-neutral.
std::vector<AxisRole> DefaultInputRoles(int64_t rank) {
    switch (rank) {
        case 0:
            return {};  // Scalar broadcast operands have no logical axes.
        case 4:
            return std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kSpatial, AxisRole::kChannel};
        case 3:
            return {AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kSpatial};
        case 2:
            return {AxisRole::kChannel, AxisRole::kChannel};
        case 1:
            return {AxisRole::kChannel};
        default:
            PADDLE_THROW(::common::errors::InvalidArgument("graph input rank {} has no default axis roles", rank));
    }
}

std::string_view OpNameView(const Operation & op) {
    const auto info = op.info();
    if (!info) {
        return {};
    }
    const char * name = info.name();
    return name != nullptr ? std::string_view(name) : std::string_view{};
}

bool IsModuleInitOp(const Operation * op) {
    return op != nullptr && OpNameView(*op) == "pd_op.module_init";
}

// Ops the analysis gives no axis semantics to: the terminator, init-phase
// carriers, already-materialized parallel regions, and weight-pack ops (their
// output is a constant weight buffer, not an activation — the prepack-hoist
// pass normally sinks them into module_init before this analysis runs, but
// skipping here keeps the analysis robust when called earlier). Literal data
// is also prepared in module_init and requires no activation axis roles.
std::unordered_set<std::string_view> BuildSkippedOpsRegistry() {
    std::unordered_set<std::string_view> registry;
    registry.reserve(16);
    const auto add = [&](std::string_view op_name) {
        PADDLE_ENFORCE_EQ(!op_name.empty(), true,
                          ::common::errors::InvalidArgument("skipped axis-role op name must not be empty"));
        const auto [it, inserted] = registry.emplace(op_name);
        PADDLE_ENFORCE_EQ(inserted, true,
                          ::common::errors::InvalidArgument("duplicate skipped axis-role op entry for %s",
                                                            std::string(op_name)));
    };
    add("cf.yield");
    add("pd_op.module_init");
    add("pd_op.parallel_dispatch");
    add("pd_op.conv2d_mmt4d_pack_weight");
    add("pd_op.conv2d_transpose_mmt4d_pack_weight");
    add("pd_op.conv1d_transpose_mmt4d_pack_weight");
    add("pd_op.conv3d_transpose_mmt4d_pack_weight");
    add("pd_op.conv1d_transpose_subpixel_pack_weight");
    add("pd_op.conv2d_transpose_subpixel_pack_weight");
    add("pd_op.conv1d_direct_pack_weight");
    add("pd_op.conv2d_direct_pack_weight");
    add("pd_op.conv2d_dw_pack_weight");
    add("pd_op.conv2d_gdw_pack_weight");
    add("pd_op.matmul_mmt4d_pack_weight");
    add("pd_op.assign_value");
    return registry;
}

const std::unordered_set<std::string_view> & SkippedOpsRegistry() {
    static const auto kRegistry = BuildSkippedOpsRegistry();
    return kRegistry;
}

bool IsAnalysisSkipped(const Operation * op) {
    return SkippedOpsRegistry().count(OpNameView(*op)) != 0U;
}

// True when every activation operand of `op` already carries roles, so the
// forward direction can decide it. Operands the analysis skips are metadata or
// bound weights, not activations, and never hold an op back.
bool OperandsReady(const Operation * op, const RoleAssignments & map) {
    for (uint32_t i = 0; i < op->num_operands(); ++i) {
        const auto * producer = op->operand_source(i).defining_op();
        if (producer == nullptr || IsAnalysisSkipped(producer)) {
            continue;
        }
        if (map.operations.find(producer) == map.operations.end()) {
            return false;
        }
    }
    return true;
}

// The output-axis roles of `value`: its defining op's entry in the table, or the
// rank-based default when `value` is a graph input.
std::vector<AxisRole> RolesOf(const Value & value, const RoleAssignments & map) {
    const auto * def = value.defining_op();
    if (def == nullptr) {
        auto roles = DefaultInputRoles(static_cast<int64_t>(DenseDims(value).size()));
        const auto input = map.inputs.find(value);
        if (input != map.inputs.end()) {
            for (size_t axis = 0; axis < roles.size(); ++axis) {
                if (input->second[axis]) roles[axis] = *input->second[axis];
            }
        }
        return roles;
    }
    // An init-phase constant reaching a DATA slot (e.g. a per-channel scale
    // multiplied with an activation — mobilenet_v3_small fp16 imports one) is an
    // externally-produced value, so the same rank-based NHWC convention as graph
    // inputs applies. Weight buffers feeding conv/matmul weight slots never get
    // here: those ops resolve their roles from the static signature, not from
    // the operand.
    if (IsModuleInitOp(def)) {
        return DefaultInputRoles(static_cast<int64_t>(DenseDims(value).size()));
    }
    const auto it = map.operations.find(def);
    PADDLE_ENFORCE_EQ(it != map.operations.end(), true,
                      ::common::errors::InvalidArgument("axis-role of producer '" + def->name() +
                                                        "' not yet computed (the producer must precede its consumer in "
                                                        "program order and must not be an analysis-skipped op)"));
    // A role list describes the value's axes one for one: a signature that
    // under-counts them (a rank-2 signature on a rank-3 result) would be read
    // past its end by every fold, permute and broadcast that consumes it.
    PADDLE_ENFORCE_EQ(it->second.size(), DenseDims(value).size(),
                      ::common::errors::InvalidArgument("producer '%s' declares %d axis roles for a rank-%d result",
                                                        def->name().c_str(), static_cast<int>(it->second.size()),
                                                        static_cast<int>(DenseDims(value).size())));
    return it->second;
}

// Spatial/layout algorithms own their output-axis semantics. Input defaults
// propagated through a metadata-only layout adapter cannot override this fact.
std::vector<AxisRole> RankFourLayoutRoles(const Operation * op, const char * default_layout) {
    PADDLE_ENFORCE_EQ(DenseDims(op->result(0)).size(), 4U,
                      ::common::errors::InvalidArgument("{} requires rank-four layout roles", op->name()));
    const auto format = op->attribute<::pir::StrAttribute>("data_format");
    const auto layout = format ? format.AsString() : std::string(default_layout);
    PADDLE_ENFORCE_EQ(layout == "NHWC" || layout == "NCHW", true,
                      ::common::errors::InvalidArgument("{} has unsupported layout {}", op->name(), layout));
    return layout == "NHWC" ? std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kSpatial, AxisRole::kChannel}
                            : std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kChannel, AxisRole::kSpatial, AxisRole::kSpatial};
}

// Elementwise unary / cast / copy: role follows the (single) data operand.
std::vector<AxisRole> UnaryRoles(Operation * op, const RoleAssignments & map) {
    return RolesOf(op->operand_source(0), map);
}

// Binary broadcast: right-align the two operand role lists and broadcast the
// size-1 axes (a size-1 axis becomes kSingleton, a broadcasted axis takes the
std::string ProducerName(const Value & value) {
    const auto * def = value.defining_op();
    return def == nullptr ? std::string("(graph input)") : def->name();
}

const char * RoleName(AxisRole role) {
    switch (role) {
        case AxisRole::kBatch: return "batch";
        case AxisRole::kSpatial: return "spatial";
        case AxisRole::kChannel: return "channel";
        case AxisRole::kReduce: return "reduce";
        case AxisRole::kSingleton: return "singleton";
    }
    return "?";
}

// One value's axes as `size:role` pairs, for diagnostics.
std::string DescribeAxes(const std::vector<int64_t> & dims, const std::vector<AxisRole> & roles) {
    std::string text;
    for (std::size_t k = 0; k < dims.size(); ++k) {
        text += (k == 0 ? "" : ",");
        text += std::to_string(dims[k]);
        text += ":";
        text += RoleName(roles[k]);
    }
    return text;
}

// Concat folds N sections into one along a single axis, so a section's axis
// semantics survive being concatenated and every section carries the result's
// roles. The representative is the first section that is an activation: an
// initializer operand (a class token or positional embedding) has only the
// rank-based default to offer, and letting it decide — which the first-operand
// rule did — gives the whole tensor a layout its data operands do not have.
std::vector<AxisRole> ConcatRoles(Operation * op, const RoleAssignments & map) {
    for (uint32_t i = 0; i < op->num_operands(); ++i) {
        const auto * producer = op->operand_source(i).defining_op();
        if (producer != nullptr && !IsModuleInitOp(producer)) {
            return RolesOf(op->operand_source(i), map);
        }
    }
    return RolesOf(op->operand_source(0), map);
}

// other operand's role, and both non-singleton data axes must agree).
std::vector<AxisRole> BroadcastRoles(Operation * op, const RoleAssignments & map) {
    const auto lhs_roles = RolesOf(op->operand_source(0), map);
    const auto rhs_roles = RolesOf(op->operand_source(1), map);
    const auto lhs_dims  = DenseDims(op->operand_source(0));
    const auto rhs_dims  = DenseDims(op->operand_source(1));

    const auto is_initializer = [](const Value & value) {
        return IsModuleInitOp(value.defining_op());
    };
    const auto out_dims      = DenseDims(op->result(0));
    const bool lhs_constant = is_initializer(op->operand_source(0));
    const bool rhs_constant = is_initializer(op->operand_source(1));

    const int64_t out_rank = std::max<int64_t>(lhs_roles.size(), rhs_roles.size());
    std::vector<AxisRole> out(static_cast<std::size_t>(out_rank));
    for (int64_t i = 0; i < out_rank; ++i) {
        const int64_t lhs_i = static_cast<int64_t>(lhs_roles.size()) - out_rank + i;
        const int64_t rhs_i = static_cast<int64_t>(rhs_roles.size()) - out_rank + i;
        const bool    lhs_has = lhs_i >= 0;
        const bool    rhs_has = rhs_i >= 0;
        const bool    lhs_one = lhs_has && lhs_dims[static_cast<std::size_t>(lhs_i)] == 1;
        const bool    rhs_one = rhs_has && rhs_dims[static_cast<std::size_t>(rhs_i)] == 1;

        if (!lhs_has) {
            // rhs-only axis: this is not a broadcast, it is a rank the lhs does
            // not reach — keep rhs's true role even when size-1 (a size-1 batch
            // axis is still kBatch, not a broadcast singleton).
            out[static_cast<std::size_t>(i)] = rhs_roles[static_cast<std::size_t>(rhs_i)];
        } else if (!rhs_has) {
            out[static_cast<std::size_t>(i)] = lhs_roles[static_cast<std::size_t>(lhs_i)];
        } else if (lhs_one && rhs_one) {
            // Both size-1 (elementwise on a size-1 axis, not a broadcast): keep
            // the role when they agree (e.g. batch=1 stays kBatch), else singleton.
            out[static_cast<std::size_t>(i)] = (lhs_roles[static_cast<std::size_t>(lhs_i)] ==
                                                rhs_roles[static_cast<std::size_t>(rhs_i)])
                                                   ? lhs_roles[static_cast<std::size_t>(lhs_i)]
                                                   : AxisRole::kSingleton;
        } else if (lhs_one) {
            out[static_cast<std::size_t>(i)] = rhs_roles[static_cast<std::size_t>(rhs_i)];
        } else if (rhs_one) {
            out[static_cast<std::size_t>(i)] = lhs_roles[static_cast<std::size_t>(lhs_i)];
        } else if (lhs_constant != rhs_constant) {
            // Initializer rank defaults are not layout constraints: e.g. a
            // [1,N] detection stride constant scales [B,4,N] spatial positions.
            // Resolve its aligned non-singleton axis from the actual data.
            out[static_cast<std::size_t>(i)] = lhs_constant ? rhs_roles[static_cast<std::size_t>(rhs_i)] :
                                                            lhs_roles[static_cast<std::size_t>(lhs_i)];
        } else {
            PADDLE_ENFORCE_EQ(lhs_roles[static_cast<std::size_t>(lhs_i)],
                              rhs_roles[static_cast<std::size_t>(rhs_i)],
                              ::common::errors::InvalidArgument(
                                  "broadcast of %s (%s <- %s) mixes axis roles on output axis %d at size %d: "
                                  "lhs=%s rhs=%s dims_l=%d dims_r=%d",
                                  op->name(), ProducerName(op->operand_source(0)).c_str(),
                                  ProducerName(op->operand_source(1)).c_str(), static_cast<int>(i),
                                  static_cast<int>(i < static_cast<int64_t>(out_dims.size()) ? out_dims[i] : -1),
                                  RoleName(lhs_roles[static_cast<std::size_t>(lhs_i)]),
                                  RoleName(rhs_roles[static_cast<std::size_t>(rhs_i)]),
                                  static_cast<int>(lhs_dims.size()), static_cast<int>(rhs_dims.size())));
            out[static_cast<std::size_t>(i)] = lhs_roles[static_cast<std::size_t>(lhs_i)];
        }
    }
    return out;
}

// Axis-role propagation between two views of the same elements in the same
// order: reshape's fold and unfold, in either direction (the caller passes the
// source's shape and roles plus the destination's shape — the backward
// direction simply swaps which one is which). Axes are aligned by their
// cumulative element boundaries (row-major): a non-size-1 source axis gives its
// role to every destination axis it overlaps, and a size-1 source axis gives
// nothing to a fold but keeps its role when it is the only one overlapping a
// destination axis (so flatten [1,2048,1,1] -> [1,2048] keeps the batch axis's
// kBatch rather than degrading it to a singleton).
//
// One destination axis covered by non-singleton source axes of DIFFERENT roles
// has no answer here. That fold is a layout only a constraint from the other
// end of the graph can name — merging attention heads back into features is a
// channel axis even though the source axes say batch and channel — so it
// returns nullopt with `conflict` filled, and the caller defers until a
// consumer names it.
// Resolve one destination coordinate with the same interval/singleton rule
// used by full reshape propagation and projection-local prefix queries.
template <typename ReadRole>
std::optional<AxisRole> FoldAxisRole(const std::vector<int64_t> & from_dims,
                                      const std::vector<int64_t> & to_dims,
                                      size_t axis, ReadRole read_role) {
    std::vector<int64_t> from_cum(from_dims.size()), to_cum(to_dims.size());
    int64_t acc = 1;
    for (size_t i = 0; i < from_dims.size(); ++i) from_cum[i] = (acc *= from_dims[i]);
    acc = 1;
    for (size_t i = 0; i < to_dims.size(); ++i) to_cum[i] = (acc *= to_dims[i]);
    PADDLE_ENFORCE_EQ(from_cum.empty() ? 1 : from_cum.back(), to_cum.empty() ? 1 : to_cum.back(),
                      ::common::errors::InvalidArgument("reshape has mismatched element counts"));
    const int64_t lo = axis == 0 ? 0 : to_cum[axis - 1], hi = to_cum[axis];
    const auto overlaps = [&](size_t i) {
        const int64_t ilo = i == 0 ? 0 : from_cum[i - 1];
        return ilo < hi && from_cum[i] > lo;
    };
    bool has_nonsingleton = false;
    for (size_t i = 0; i < from_dims.size(); ++i) {
        has_nonsingleton |= from_dims[i] > 1 && overlaps(i);
    }
    std::optional<AxisRole> role;
    for (size_t i = 0; i < from_dims.size(); ++i) {
        if (!overlaps(i) || (has_nonsingleton && from_dims[i] <= 1)) continue;
        const auto source = read_role(i);
        if (!source) return std::nullopt;
        if (!role || (!has_nonsingleton && *role == AxisRole::kSingleton)) {
            role = source;
        } else if (*role != *source) {
            PADDLE_ENFORCE_EQ(has_nonsingleton, true,
                              ::common::errors::InvalidArgument("reshape folds singleton axes of mixed roles"));
            return std::nullopt;
        }
    }
    return role.value_or(AxisRole::kSingleton);
}

std::optional<std::vector<AxisRole>> FoldRoles(const std::vector<int64_t> & from_dims,
                                               const std::vector<AxisRole> & from_roles,
                                               const std::vector<int64_t> & to_dims,
                                               std::string * conflict) {
    PADDLE_ENFORCE_EQ(from_roles.size(), from_dims.size(),
                      ::common::errors::InvalidArgument("fold has %d axis roles for %d axes",
                                                        static_cast<int>(from_roles.size()),
                                                        static_cast<int>(from_dims.size())));
    if (to_dims.empty()) {
        int64_t elements = 1;
        for (auto dim : from_dims) elements *= dim;
        PADDLE_ENFORCE_EQ(elements, 1, ::common::errors::InvalidArgument("reshape has mismatched element counts"));
    }
    std::vector<AxisRole> out;
    for (size_t axis = 0; axis < to_dims.size(); ++axis) {
        const auto role = FoldAxisRole(from_dims, to_dims, axis, [&](size_t i) {
            return std::optional<AxisRole>(from_roles[i]);
        });
        if (!role) {
            if (conflict) {
                *conflict = "reshape folds axes of mixed roles: in=[" + DescribeAxes(from_dims, from_roles) +
                            "] out_rank=" + std::to_string(to_dims.size()) + " on output axis " +
                            std::to_string(axis) + " at size " + std::to_string(to_dims[axis]);
            }
            return std::nullopt;
        }
        out.push_back(*role);
    }
    return out;
}

// Reshape / flatten: a pure re-view of the operand, so its roles are the
// operand's folded forward; a fold that merges roles waits for the backward
// direction to name them.
std::optional<std::vector<AxisRole>> ReshapeRoles(const Operation * op, const RoleAssignments & map,
                                                  std::string * defer_reason) {
    const auto source = op->operand_source(0);
    const auto * producer = source.defining_op();
    const auto dims = DenseDims(source);
    if (dims.size() > 4 && (!producer || IsModuleInitOp(producer))) {
        // An external parameter has no rank-based activation layout. Preserve
        // reshape validation while waiting for a semantic consumer to name it.
        const auto elements = [](const std::vector<int64_t> & shape) {
            int64_t count = 1;
            for (int64_t extent : shape) {
                PADDLE_ENFORCE_EQ(extent > 0 && count <= std::numeric_limits<int64_t>::max() / extent, true,
                                 ::common::errors::InvalidArgument("reshape requires positive non-overflowing dimensions"));
                count *= extent;
            }
            return count;
        };
        PADDLE_ENFORCE_EQ(elements(dims), elements(DenseDims(op->result(0))),
                         ::common::errors::InvalidArgument("reshape has mismatched element counts"));
        const auto inferred = ::paddle::dialect::InferMetaForOp(op->name(), op->operands_source(), op->attributes());
        PADDLE_ENFORCE_EQ(inferred.size() == 1 && inferred.front() == op->result(0).type(), true,
                         ::common::errors::InvalidArgument("reshape attributes disagree with its declared result"));
        if (defer_reason) *defer_reason = "external high-rank reshape requires semantic consumer roles";
        return std::nullopt;
    }
    return FoldRoles(dims, RolesOf(source, map), DenseDims(op->result(0)), defer_reason);
}

// A scalar `axis` attribute normalized into [0, rank). A missing attribute
// takes `fallback`, which is the source dialect's own default (rank-relative
// for the reduce/softmax family, 0 for gather).
int64_t NormalizedAxisAttr(const Operation * op, int64_t rank, int64_t fallback) {
    int64_t axis = fallback;
    if (op->HasAttribute("axis")) {
        const auto attr = op->attribute("axis");
        if (const auto v = attr.dyn_cast<::pir::Int64Attribute>()) {
            axis = v.data();
        } else if (const auto v = attr.dyn_cast<::pir::Int32Attribute>()) {
            axis = v.data();
        }
    }
    if (axis < 0) {
        axis += rank;
    }
    PADDLE_ENFORCE_EQ(axis >= 0 && axis < rank, true,
                      ::common::errors::InvalidArgument("axis {} is out of range for {}", axis, op->name()));
    return axis;
}

// Normalization preserves activation coordinates. Complete row ownership is an
// operation-local FullOutputAxes/access/schedule constraint, not a Reduce label
// propagated into residual joins and subsequent projections.
std::vector<AxisRole> LayerNormRoles(const Operation * op, const RoleAssignments & map) {
    auto          roles = RolesOf(op->operand_source(0), map);
    const int64_t axis  = NormalizedAxisAttr(op, static_cast<int64_t>(roles.size()), -1);
    (void)axis; // Complete normalization rows are enforced by FullOutputAxes.
    return roles;
}

std::vector<AxisRole> SoftmaxRoles(const Operation * op, const RoleAssignments & map) {
    auto roles = RolesOf(op->operand_source(0), map);
    (void)NormalizedAxisAttr(op, static_cast<int64_t>(roles.size()), -1);
    // Normalization preserves output coordinates. Its complete reduction is
    // enforced locally by the shared full-output-axis constraint. Propagating
    // kReduce would conflict when differently normalized branches
    // rejoin through an elementwise operation.
    return roles;
}

// Read the squeeze/unsqueeze axis list. The pd_op attribute is named "axis";
// "axes" is accepted for the ONNX-sourced spelling that some producers still
// emit.
std::vector<int64_t> ReadAxesAttr(const Operation * op) {
    for (const char * key : { "axis", "axes" }) {
        if (!op->HasAttribute(key)) {
            continue;
        }
        const auto attr = op->attribute(key);
        if (!attr) {
            continue;
        }
        const auto arr = attr.dyn_cast<::pir::ArrayAttribute>();
        if (!arr) {
            continue;
        }
        std::vector<int64_t> axes;
        axes.reserve(arr.size());
        for (std::size_t i = 0; i < arr.size(); ++i) {
            if (const auto v = arr.at(i).dyn_cast<::pir::Int64Attribute>()) {
                axes.push_back(v.data());
            } else if (const auto v = arr.at(i).dyn_cast<::pir::Int32Attribute>()) {
                axes.push_back(v.data());
            } else {
                PADDLE_THROW(::common::errors::InvalidArgument("squeeze/unsqueeze axis element is not an int"));
            }
        }
        return axes;
    }
    return {};
}

// Squeeze: drop size-1 axes. An empty axis list drops every size-1 axis; a
// non-empty list drops exactly the named axes (each must be size-1).
std::vector<AxisRole> SqueezeRoles(Operation * op, const RoleAssignments & map) {
    const auto in_roles = RolesOf(op->operand_source(0), map);
    const auto in_dims  = DenseDims(op->operand_source(0));
    auto       axes     = ReadAxesAttr(op);
    const int64_t rank  = static_cast<int64_t>(in_roles.size());

    for (auto & a : axes) {
        if (a < 0) {
            a += rank;
        }
        PADDLE_ENFORCE_EQ(a >= 0 && a < rank, true,
                          ::common::errors::InvalidArgument("squeeze axis {} is out of range", a));
    }

    std::vector<AxisRole> out;
    out.reserve(in_roles.size());
    for (int64_t i = 0; i < rank; ++i) {
        const bool dropped = axes.empty() ? (in_dims[static_cast<std::size_t>(i)] == 1)
                                          : (std::find(axes.begin(), axes.end(), i) != axes.end());
        if (dropped) {
            PADDLE_ENFORCE_EQ(in_dims[static_cast<std::size_t>(i)] == 1, true,
                              ::common::errors::InvalidArgument("squeeze axis {} is not size-1", i));
            continue;
        }
        out.push_back(in_roles[static_cast<std::size_t>(i)]);
    }
    return out;
}

// Unsqueeze: insert size-1 (kSingleton) axes at the named output positions.
std::vector<AxisRole> UnsqueezeRoles(Operation * op, const RoleAssignments & map) {
    const auto    in_roles = RolesOf(op->operand_source(0), map);
    auto          axes     = ReadAxesAttr(op);
    const int64_t in_rank  = static_cast<int64_t>(in_roles.size());
    const int64_t out_rank = in_rank + static_cast<int64_t>(axes.size());

    for (auto & a : axes) {
        if (a < 0) {
            a += out_rank;
        }
        PADDLE_ENFORCE_EQ(a >= 0 && a < out_rank, true,
                          ::common::errors::InvalidArgument("unsqueeze axis {} is out of range", a));
    }

    std::vector<AxisRole> out;
    out.reserve(static_cast<std::size_t>(out_rank));
    std::size_t in_i = 0;
    for (int64_t o = 0; o < out_rank; ++o) {
        if (std::find(axes.begin(), axes.end(), o) != axes.end()) {
            out.push_back(AxisRole::kSingleton);
        } else {
            PADDLE_ENFORCE_LT(in_i, in_roles.size(),
                              ::common::errors::InvalidArgument("unsqueeze consumed more input axes than exist"));
            out.push_back(in_roles[in_i++]);
        }
    }
    return out;
}

// Scalar int64 attribute with a default; `axis_role_analysis` reads only
// scalar ints here, so the array reader above does not apply.
int64_t ScalarIntAttr(const Operation * op, const char * name, int64_t fallback) {
    const auto attr = op->attribute(name);
    if (!attr) {
        return fallback;
    }
    const auto value = attr.dyn_cast<::pir::Int64Attribute>();
    return value ? value.data() : fallback;
}

// PermuteSingleAxis is a pure axis move: output axis `to` carries the input
// axis `from`, and the axes in between shift by one. The roles therefore
// permute with it -- an axis does not change what it means by being moved.
// Deriving them here (not in the op's AxisRoleInterface) is what makes the
// mapping follow the operand: the interface sees only the operation.
std::vector<AxisRole> PermuteSingleAxisRoles(Operation * op, const RoleAssignments & map) {
    const auto    in_roles = RolesOf(op->operand_source(0), map);
    const int64_t rank     = static_cast<int64_t>(in_roles.size());
    int64_t       from     = ScalarIntAttr(op, "from", 0);
    int64_t       to       = ScalarIntAttr(op, "to", 0);
    if (from < 0) { from += rank; }
    if (to < 0) { to += rank; }
    PADDLE_ENFORCE_EQ(from >= 0 && from < rank && to >= 0 && to < rank, true,
                      ::common::errors::InvalidArgument("permute_single_axis from/to is out of range"));
    // Same MoveAxis the op's symbolic shape inference applies, so shape and
    // role can never disagree about which axis moved where.
    std::vector<AxisRole> out(static_cast<std::size_t>(rank), AxisRole::kSingleton);
    for (int64_t axis = 0; axis < rank; ++axis) {
        int64_t output_axis = axis;
        if (axis == from) {
            output_axis = to;
        } else if (from < to && axis > from && axis <= to) {
            output_axis = axis - 1;
        } else if (to < from && axis >= to && axis < from) {
            output_axis = axis + 1;
        }
        out[static_cast<std::size_t>(output_axis)] = in_roles[static_cast<std::size_t>(axis)];
    }
    return out;
}

// Constant-weight projections establish feature axes but preserve proven rows. Runtime matrices
// instead preserve their two free coordinates; the contracted coordinates do
// not appear in the result and impose no semantic equality requirement.
std::vector<AxisRole> MatmulSignatureRoles(int64_t rank) {
    PADDLE_ENFORCE_GE(rank, 2, ::common::errors::InvalidArgument("matmul output must have at least two axes"));
    std::vector<AxisRole> out(static_cast<std::size_t>(rank) - 2, AxisRole::kBatch);
    out.push_back(AxisRole::kSpatial);
    out.push_back(AxisRole::kChannel);
    return out;
}

bool IsConstantMatmul(const Operation * op) {
    const auto name = OpNameView(*op);
    if (name == "pd_op.matmul_mmt4d_constant" || name == "pd_op.matmul_mmt4d_constant_with_binary") return true;
    if (name != "pd_op.matmul") return false;
    return IsModuleInitOp(op->operand_source(1).defining_op());
}

bool IsResidualBinaryOp(const Operation * op) {
    const auto name = OpNameView(*op);
    return name == "pd_op.conv2d_im2col_mmt4d_with_binary" ||
           name == "pd_op.matmul_mmt4d_constant_with_binary";
}

constexpr uint32_t kResidualOperandIndex = ::paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp::kResidual;
static_assert(::paddle::dialect::MatmulMmt4dConstantWithBinaryOp::kResidual == kResidualOperandIndex,
              "fused binary residual operand index mismatch");

bool IsRuntimeMatmul(const Operation * op) {
    const auto name = OpNameView(*op);
    return (name == "pd_op.matmul" || name == "pd_op.matmul_mmt4d") && !IsConstantMatmul(op);
}

int64_t InversePermuteAxis(int64_t axis, int64_t from, int64_t to) {
    if (axis == to) {
        return from;
    }
    if (from < to && axis >= from && axis < to) {
        return axis + 1;
    }
    if (to < from && axis > to && axis <= from) {
        return axis - 1;
    }
    return axis;
}

std::optional<AxisRole> ProjectionAxisRole(Value value, size_t axis, const RoleAssignments & map);
Value ShapePreservingSource(Value value);

// Preserve independent output facts even while some row coordinates defer.
// External residual constraints need not wait for the complete forward result.
std::vector<std::optional<AxisRole>> PartialConstantMatmulRoles(Operation * op, const RoleAssignments & map) {
    const auto lhs = op->operand_source(0);
    const auto in_dims = DenseDims(lhs), out_dims = DenseDims(op->result(0));
    const auto transA = op->attribute("transA");
    PADDLE_ENFORCE_EQ(!transA || (transA.isa<::pir::BoolAttribute>() && !transA.dyn_cast<::pir::BoolAttribute>().data()),
                      true, ::common::errors::InvalidArgument("constant projection contracts its last input axis"));
    PADDLE_ENFORCE_EQ(in_dims.size() >= 2 && in_dims.size() == out_dims.size() &&
                          std::equal(in_dims.begin(), in_dims.end() - 1, out_dims.begin()),
                      true, ::common::errors::InvalidArgument("constant projection must preserve row coordinates"));
    // Only external rank defaults use the historical matrix frame. Established
    // producer coordinates must be proved, never replaced with that fallback.
    const auto external = ShapePreservingSource(lhs);
    if (!external.defining_op() || IsModuleInitOp(external.defining_op())) {
        auto roles = MatmulSignatureRoles(out_dims.size());
        const auto constraints = map.inputs.find(external);
        if (constraints != map.inputs.end()) {
            for (size_t axis = 0; axis + 1 < roles.size(); ++axis) {
                if (constraints->second[axis]) roles[axis] = *constraints->second[axis];
            }
        }
        return {roles.begin(), roles.end()};
    }
    std::vector<std::optional<AxisRole>> roles(out_dims.size());
    for (size_t axis = 0; axis + 1 < in_dims.size(); ++axis) {
        roles[axis] = ProjectionAxisRole(lhs, axis, map);
    }
    if (OpNameView(*op) == "pd_op.matmul_mmt4d_constant_with_binary" && op->num_operands() > kResidualOperandIndex &&
        op->operand_source(kResidualOperandIndex)) {
        const auto res = op->operand_source(kResidualOperandIndex);
        if (auto * res_def = res.defining_op()) {
            const auto it = map.operations.find(res_def);
            if (it != map.operations.end() && it->second.size() == out_dims.size()) {
                for (size_t axis = 0; axis + 1 < in_dims.size(); ++axis) {
                    if (!roles[axis]) roles[axis] = it->second[axis];
                }
            }
        }
    }
    roles.back() = AxisRole::kChannel;  // New output feature N, not the contracted K.
    return roles;
}

std::optional<std::vector<AxisRole>> ConstantMatmulRoles(Operation * op, const RoleAssignments & map) {
    std::vector<AxisRole> roles;
    for (const auto & role : PartialConstantMatmulRoles(op, map)) {
        if (!role) return std::nullopt;
        roles.push_back(*role);
    }
    return roles;
}

std::vector<AxisRole> MatmulRoles(Operation * op, const RoleAssignments & map) {
    const auto out_dims = DenseDims(op->result(0));
    PADDLE_ENFORCE_GE(out_dims.size(), 2UL, ::common::errors::InvalidArgument("matmul output rank must be at least two"));
    const auto lhs_dims = DenseDims(op->operand_source(0));
    const auto rhs_dims = DenseDims(op->operand_source(1));
    const auto lhs = RolesOf(op->operand_source(0), map);
    const auto rhs = RolesOf(op->operand_source(1), map);
    PADDLE_ENFORCE_GE(lhs.size(), 2UL, ::common::errors::InvalidArgument("matmul lhs rank must be at least two"));
    PADDLE_ENFORCE_GE(rhs.size(), 2UL, ::common::errors::InvalidArgument("matmul rhs rank must be at least two"));
    PADDLE_ENFORCE_EQ(out_dims.size(), std::max(lhs.size(), rhs.size()),
                      ::common::errors::InvalidArgument("matmul output batch rank mismatch"));
    const auto transpose = [&](const char * name) {
        return op->HasAttribute(name) && op->attribute(name).dyn_cast<::pir::BoolAttribute>().data();
    };
    std::vector<AxisRole> out(out_dims.size(), AxisRole::kBatch);
    // Matrix batch dimensions broadcast independently of M, N and K. Each is
    // a batch coordinate even when its operand came through a rank-changing view.
    for (size_t axis = 0; axis + 2 < out.size(); ++axis) {
        const int64_t li = static_cast<int64_t>(axis) + static_cast<int64_t>(lhs.size()) - static_cast<int64_t>(out.size());
        const int64_t ri = static_cast<int64_t>(axis) + static_cast<int64_t>(rhs.size()) - static_cast<int64_t>(out.size());
        const int64_t ld = li < 0 ? 1 : lhs_dims[li];
        const int64_t rd = ri < 0 ? 1 : rhs_dims[ri];
        PADDLE_ENFORCE_EQ(ld == rd || ld == 1 || rd == 1, true,
                          ::common::errors::InvalidArgument("matmul batch dimensions do not broadcast"));
        PADDLE_ENFORCE_EQ(out_dims[axis], std::max(ld, rd),
                          ::common::errors::InvalidArgument("matmul batch output extent mismatch"));
    }
    out[out.size() - 2] = lhs[lhs.size() - (transpose("transA") ? 1 : 2)];
    out.back() = rhs[rhs.size() - (transpose("transB") ? 2 : 1)];
    return out;
}

std::vector<AxisRole> ReduceRoles(Operation * op, const RoleAssignments & map) {
    const auto input = RolesOf(op->operand_source(0), map);
    const auto axes  = ReadAxesAttr(op);
    const bool keep  = op->attribute("keepdim").dyn_cast<::pir::BoolAttribute>().data();
    std::vector<AxisRole> output;
    for (size_t axis = 0; axis < input.size(); ++axis) {
        const bool reduced = std::find(axes.begin(), axes.end(), static_cast<int64_t>(axis)) != axes.end();
        if (!reduced) output.push_back(input[axis]);
        else if (keep) output.push_back(AxisRole::kSingleton);
    }
    return output;
}

std::vector<AxisRole> GatherRoles(Operation * op, const RoleAssignments & map) {
    auto          roles    = RolesOf(op->operand_source(0), map);
    const int64_t axis     = ::paddle::dialect::GatherAxis(op->attributes(), roles.size());
    const auto    dims     = DenseDims(op->operand_source(1));
    const bool    scalar   = ::paddle::dialect::GatherIndexIsScalar(op->attributes(), dims);
    const auto    selected = roles[axis];
    roles.erase(roles.begin() + axis);
    if (!scalar) roles.insert(roles.begin() + axis, dims.size(), selected);
    PADDLE_ENFORCE_EQ(roles.size(), DenseDims(op->result(0)).size(),
                      ::common::errors::InvalidArgument("Gather output rank disagrees with logical indices"));
    return roles;
}

std::vector<AxisRole> GatherElementsRoles(Operation * op, const RoleAssignments & map) {
    const auto roles = RolesOf(op->operand_source(0), map);
    PADDLE_ENFORCE_EQ(roles.size(), DenseDims(op->result(0)).size(),
                      ::common::errors::InvalidArgument("GatherElements output rank disagrees with data rank"));
    return roles;
}

// --- Forward dispatch handlers ----------------------------------------------

std::optional<std::vector<AxisRole>> ForwardPermuteSingleAxis(Operation * op, const RoleAssignments & map,
                                                              std::string * /*defer_reason*/) {
    return PermuteSingleAxisRoles(op, map);
}

std::optional<std::vector<AxisRole>> ForwardConstantMatmul(Operation * op, const RoleAssignments & map,
                                                           std::string * /*defer_reason*/) {
    return ConstantMatmulRoles(op, map);
}

std::optional<std::vector<AxisRole>> ForwardMatmul(Operation * op, const RoleAssignments & map,
                                                   std::string * /*defer_reason*/) {
    if (IsConstantMatmul(op)) {
        return ConstantMatmulRoles(op, map);
    }
    return MatmulRoles(op, map);
}

std::optional<std::vector<AxisRole>> ForwardRuntimeMatmul(Operation * op, const RoleAssignments & map,
                                                          std::string * /*defer_reason*/) {
    return MatmulRoles(op, map);
}

std::optional<std::vector<AxisRole>> ForwardResize1dOr3d(Operation * op, const RoleAssignments & /*map*/,
                                                         std::string * /*defer_reason*/) {
    const auto rank   = op->result(0).type().cast<::pir::DenseTensorType>().dims().size();
    const auto format = op->attribute<::pir::StrAttribute>("data_format");
    if ((rank == 3 && format && format.AsString() == "NWC") ||
        (rank == 5 && format && format.AsString() == "NDHWC")) {
        std::vector<AxisRole> roles(rank, AxisRole::kSpatial);
        roles.front() = AxisRole::kBatch;
        roles.back()  = AxisRole::kChannel;
        return roles;
    }
    return std::nullopt;
}

std::optional<std::vector<AxisRole>> ForwardRankFourNchwLayout(Operation * op, const RoleAssignments & /*map*/,
                                                               std::string * /*defer_reason*/) {
    return RankFourLayoutRoles(op, "NCHW");
}

std::optional<std::vector<AxisRole>> ForwardRankFourNhwcLayout(Operation * op, const RoleAssignments & /*map*/,
                                                               std::string * /*defer_reason*/) {
    return RankFourLayoutRoles(op, "NHWC");
}

std::optional<std::vector<AxisRole>> ForwardAttentionLike(Operation * op, const RoleAssignments & /*map*/,
                                                          std::string * /*defer_reason*/) {
    const auto rank = op->result(0).type().cast<::pir::DenseTensorType>().dims().size();
    return rank == 3 ? std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kChannel}
                     : std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kBatch, AxisRole::kSpatial,
                                             AxisRole::kChannel};
}

std::optional<std::vector<AxisRole>> ForwardYoloDecode(Operation * /*op*/, const RoleAssignments & /*map*/,
                                                       std::string * /*defer_reason*/) {
    // The NCW output is a new semantic boundary, not an elementwise
    // propagation through the DFL reduction channels.
    return std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kChannel, AxisRole::kSpatial};
}

std::optional<std::vector<AxisRole>> ForwardPermuteExpandSingleAxis(Operation * /*op*/, const RoleAssignments & /*map*/,
                                                                    std::string * /*defer_reason*/) {
    // The move lands the channel last, so the result is a plain NHWC
    // feature boundary like any conv activation.
    return std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kSpatial, AxisRole::kChannel};
}

std::optional<std::vector<AxisRole>> ForwardPatchEmbedMmt4d(Operation * op, const RoleAssignments & /*map*/,
                                                            std::string * /*defer_reason*/) {
    const auto fmt = op->attribute<::pir::StrAttribute>("output_format");
    if (fmt && fmt.AsString() == "NHWC") {
        return std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kSpatial, AxisRole::kChannel};
    }
    if (fmt && fmt.AsString() == "LC") {
        return std::vector<AxisRole>{AxisRole::kSpatial, AxisRole::kChannel};
    }
    return std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kChannel};
}

std::optional<std::vector<AxisRole>> ForwardUnary(Operation * op, const RoleAssignments & map,
                                                  std::string * /*defer_reason*/) {
    return UnaryRoles(op, map);
}

std::optional<std::vector<AxisRole>> ForwardBroadcast(Operation * op, const RoleAssignments & map,
                                                      std::string * /*defer_reason*/) {
    return BroadcastRoles(op, map);
}

std::optional<std::vector<AxisRole>> ForwardReshape(Operation * op, const RoleAssignments & map,
                                                    std::string * defer_reason) {
    return ReshapeRoles(op, map, defer_reason);
}

std::optional<std::vector<AxisRole>> ForwardSoftmax(Operation * op, const RoleAssignments & map,
                                                    std::string * /*defer_reason*/) {
    return SoftmaxRoles(op, map);
}

std::optional<std::vector<AxisRole>> ForwardReduce(Operation * op, const RoleAssignments & map,
                                                   std::string * /*defer_reason*/) {
    return ReduceRoles(op, map);
}

std::optional<std::vector<AxisRole>> ForwardLayerNorm(Operation * op, const RoleAssignments & map,
                                                      std::string * /*defer_reason*/) {
    return LayerNormRoles(op, map);
}

std::optional<std::vector<AxisRole>> ForwardGather(Operation * op, const RoleAssignments & map,
                                                   std::string * /*defer_reason*/) {
    return GatherRoles(op, map);
}

std::optional<std::vector<AxisRole>> ForwardGatherElements(Operation * op, const RoleAssignments & map,
                                                           std::string * /*defer_reason*/) {
    return GatherElementsRoles(op, map);
}

std::optional<std::vector<AxisRole>> ForwardSqueeze(Operation * op, const RoleAssignments & map,
                                                    std::string * /*defer_reason*/) {
    return SqueezeRoles(op, map);
}

std::optional<std::vector<AxisRole>> ForwardUnsqueeze(Operation * op, const RoleAssignments & map,
                                                      std::string * /*defer_reason*/) {
    return UnsqueezeRoles(op, map);
}

std::optional<std::vector<AxisRole>> ForwardConcat(Operation * op, const RoleAssignments & map,
                                                   std::string * /*defer_reason*/) {
    return ConcatRoles(op, map);
}

// --- Backward dispatch handlers ---------------------------------------------

// Roles that carry over axis for axis, right-aligned: the shapes differ only
// in the axes the op itself consumes or prepends (a matmul's contraction
// pair, a broadcast's leading axes). An operand axis that is broadcast (the
// operand is size-1 where the result is larger) has no recoverable role.
std::optional<std::vector<AxisRole>> BackwardAlignedRoles(const std::vector<int64_t> & operand_dims,
                                                          const std::vector<int64_t> & out_dims,
                                                          const std::vector<AxisRole> & out_roles) {
    const auto rank = static_cast<int64_t>(operand_dims.size());
    if (rank > static_cast<int64_t>(out_dims.size())) {
        return std::nullopt;
    }
    const auto offset = static_cast<int64_t>(out_dims.size()) - rank;
    for (int64_t i = 0; i < rank; ++i) {
        if (operand_dims[static_cast<std::size_t>(i)] != out_dims[static_cast<std::size_t>(i + offset)]) {
            return std::nullopt;
        }
    }
    return std::vector<AxisRole>(out_roles.begin() + offset, out_roles.end());
}

std::optional<std::vector<AxisRole>> BackwardAlignedAnyOperand(Operation * /*op*/, uint32_t /*operand_index*/,
                                                               const std::vector<int64_t> & operand_dims,
                                                               const std::vector<int64_t> & out_dims,
                                                               const std::vector<AxisRole> & out_roles) {
    return BackwardAlignedRoles(operand_dims, out_dims, out_roles);
}

std::optional<std::vector<AxisRole>> BackwardAlignedOperand0(Operation * /*op*/, uint32_t operand_index,
                                                             const std::vector<int64_t> & operand_dims,
                                                             const std::vector<int64_t> & out_dims,
                                                             const std::vector<AxisRole> & out_roles) {
    return operand_index == 0 ? BackwardAlignedRoles(operand_dims, out_dims, out_roles) : std::nullopt;
}

using AttentionValidatorFn =
    std::vector<int64_t> (*)(const std::vector<::pir::Type> &, const ::pir::AttributeMap &, bool);

std::optional<std::vector<AxisRole>> BackwardAttentionFamily(Operation * op, uint32_t operand_index,
                                                             const std::vector<int64_t> & operand_dims,
                                                             const std::vector<int64_t> & out_dims,
                                                             const std::vector<AxisRole> & out_roles,
                                                             AttentionValidatorFn validate) {
    if (operand_index >= 3) {
        std::vector<::pir::Type> inputs;
        for (const auto value : op->operands_source()) inputs.push_back(value ? value.type() : ::pir::Type());
        const auto expected = validate(inputs, op->attributes(), /*require_static=*/true);
        PADDLE_ENFORCE_EQ(expected, out_dims,
                          ::common::errors::InvalidArgument("masked attention result shape disagrees with its schema"));
        const auto                  rank = static_cast<int64_t>(operand_dims.size());
        const std::vector<AxisRole> score{AxisRole::kBatch, AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kSpatial};
        std::vector<AxisRole>       roles;
        for (int64_t axis = 0; axis < rank; ++axis) {
            roles.push_back(operand_dims[axis] == 1 ? AxisRole::kSingleton : score[4 - rank + axis]);
        }
        return roles;
    }
    return operand_index == 0 ? BackwardAlignedRoles(operand_dims, out_dims, out_roles) : std::nullopt;
}

std::optional<std::vector<AxisRole>> BackwardAttention(Operation * op, uint32_t operand_index,
                                                       const std::vector<int64_t> & operand_dims,
                                                       const std::vector<int64_t> & out_dims,
                                                       const std::vector<AxisRole> & out_roles) {
    return BackwardAttentionFamily(op, operand_index, operand_dims, out_dims, out_roles,
                                   &::paddle::dialect::ValidateAttention);
}

std::optional<std::vector<AxisRole>> BackwardSwinAttention(Operation * op, uint32_t operand_index,
                                                           const std::vector<int64_t> & operand_dims,
                                                           const std::vector<int64_t> & out_dims,
                                                           const std::vector<AxisRole> & out_roles) {
    return BackwardAttentionFamily(op, operand_index, operand_dims, out_dims, out_roles,
                                   &::paddle::dialect::ValidateSwinAttention);
}

std::optional<std::vector<AxisRole>> BackwardPermuteSingleAxis(Operation * op, uint32_t /*operand_index*/,
                                                               const std::vector<int64_t> & operand_dims,
                                                               const std::vector<int64_t> & /*out_dims*/,
                                                               const std::vector<AxisRole> & out_roles) {
    // The inverse move: the result's axis `to` came from the operand's
    // `from`, and the axes in between shifted the other way.
    const auto rank = static_cast<int64_t>(operand_dims.size());
    int64_t    from = ScalarIntAttr(op, "from", 0);
    int64_t    to   = ScalarIntAttr(op, "to", 0);
    if (from < 0) { from += rank; }
    if (to < 0) { to += rank; }
    if (from < 0 || from >= rank || to < 0 || to >= rank) {
        return std::nullopt;
    }
    std::vector<AxisRole> in(static_cast<std::size_t>(rank));
    for (int64_t axis = 0; axis < rank; ++axis) {
        const int64_t operand_axis = InversePermuteAxis(axis, from, to);
        in[static_cast<std::size_t>(operand_axis)] = out_roles[static_cast<std::size_t>(axis)];
    }
    return in;
}

std::optional<std::vector<AxisRole>> BackwardFold(Operation * /*op*/, uint32_t /*operand_index*/,
                                                  const std::vector<int64_t> & operand_dims,
                                                  const std::vector<int64_t> & out_dims,
                                                  const std::vector<AxisRole> & out_roles) {
    return FoldRoles(out_dims, out_roles, operand_dims, nullptr);
}

std::optional<std::vector<AxisRole>> BackwardConstantMatmul(Operation * op, uint32_t operand_index,
                                                            const std::vector<int64_t> & operand_dims,
                                                            const std::vector<int64_t> & out_dims,
                                                            const std::vector<AxisRole> & out_roles) {
    if (OpNameView(*op) == "pd_op.matmul_mmt4d_constant_with_binary" && operand_index == kResidualOperandIndex) {
        return BackwardAlignedRoles(operand_dims, out_dims, out_roles);
    }
    if (operand_index != 0) {
        return std::nullopt;
    }
    auto input_roles = out_roles;
    // K is independently named by the projection's input-feature contract;
    // it is not inferred from the unrelated new output coordinate N.
    input_roles.back() = AxisRole::kChannel;
    return input_roles;
}

std::optional<std::vector<AxisRole>> BackwardMatmul(Operation * op, uint32_t operand_index,
                                                    const std::vector<int64_t> & operand_dims,
                                                    const std::vector<int64_t> & out_dims,
                                                    const std::vector<AxisRole> & out_roles) {
    // The result does not identify either operand's contracted coordinate for a
    // runtime matrix. A complete reverse role list would invent that missing fact.
    if (!IsConstantMatmul(op)) {
        return std::nullopt;
    }
    return BackwardConstantMatmul(op, operand_index, operand_dims, out_dims, out_roles);
}

// --- Projection-local prefix axis handlers ----------------------------------

std::optional<AxisRole> ProjectionSameShapeOperand0Axis(Operation * producer, Value value, size_t axis,
                                                        const RoleAssignments & map) {
    if (DenseDims(value) == DenseDims(producer->operand_source(0))) {
        return ProjectionAxisRole(producer->operand_source(0), axis, map);
    }
    return std::nullopt;
}

std::optional<AxisRole> ProjectionFoldAxis(Operation * producer, Value value, size_t axis,
                                           const RoleAssignments & map) {
    const auto source = producer->operand_source(0);
    return FoldAxisRole(DenseDims(source), DenseDims(value), axis, [&](size_t input_axis) {
        return ProjectionAxisRole(source, input_axis, map);
    });
}

std::optional<AxisRole> ProjectionPermuteSingleAxis(Operation * producer, Value value, size_t axis,
                                                    const RoleAssignments & map) {
    const int64_t rank = DenseDims(value).size();
    int64_t       from = ScalarIntAttr(producer, "from", 0);
    int64_t       to   = ScalarIntAttr(producer, "to", 0);
    if (from < 0) from += rank;
    if (to < 0) to += rank;
    PADDLE_ENFORCE_EQ(from >= 0 && from < rank && to >= 0 && to < rank, true,
                      ::common::errors::InvalidArgument("permute_single_axis from/to is out of range"));
    const int64_t source_axis = InversePermuteAxis(static_cast<int64_t>(axis), from, to);
    return ProjectionAxisRole(producer->operand_source(0), static_cast<size_t>(source_axis), map);
}

// --- Unified per-op axis-role rule registry ---------------------------------

enum class SignatureKind {
    kNever,
    kAlways,
    kIfConstantMatmul,
};

enum class InputConstraintKind {
    kNone,
    kTransport,  // Shape-preserving pointwise unary/cast/copy chain (AxisRule::kPreserve)
    kSeed,       // Equal-shape binary broadcast join (AxisRule::kBroadcast)
};

using ForwardRolesFn =
    std::optional<std::vector<AxisRole>> (*)(Operation * op, const RoleAssignments & map, std::string * defer_reason);
using BackwardRolesFn = std::optional<std::vector<AxisRole>> (*)(Operation * op,
                                                                 uint32_t operand_index,
                                                                 const std::vector<int64_t> & operand_dims,
                                                                 const std::vector<int64_t> & out_dims,
                                                                 const std::vector<AxisRole> & out_roles);
using ProjectionAxisRoleFn = std::optional<AxisRole> (*)(Operation * producer,
                                                         Value value,
                                                         size_t axis,
                                                         const RoleAssignments & map);

struct AxisRoleOpRule {
    SignatureKind        signature{SignatureKind::kNever};
    InputConstraintKind  input_constraint{InputConstraintKind::kNone};
    ForwardRolesFn       forward{nullptr};
    BackwardRolesFn      backward{nullptr};
    ProjectionAxisRoleFn projection_axis{nullptr};
};

using AxisRoleRuleMap = std::unordered_map<std::string_view, AxisRoleOpRule>;

AxisRoleRuleMap BuildAxisRoleRuleRegistry() {
    const auto &    skipped = SkippedOpsRegistry();
    AxisRoleRuleMap registry;
    registry.reserve(96);

    const auto add = [&](std::string_view op_name, AxisRoleOpRule rule) {
        PADDLE_ENFORCE_EQ(!op_name.empty() && rule.forward != nullptr, true,
                          ::common::errors::InvalidArgument(
                              "axis-role rule entry requires non-empty op name and forward handler"));
        PADDLE_ENFORCE_EQ(skipped.count(op_name), 0U,
                          ::common::errors::InvalidArgument("axis-role rule entry %s overlaps skipped ops",
                                                            std::string(op_name)));
        PADDLE_ENFORCE_NE(op_name, std::string_view("pd_op.full"),
                          ::common::errors::InvalidArgument("pd_op.full is pre-seeded before propagation"));
        const auto [it, inserted] = registry.emplace(op_name, rule);
        PADDLE_ENFORCE_EQ(inserted, true,
                          ::common::errors::InvalidArgument("duplicate axis-role rule entry for %s",
                                                            std::string(op_name)));
    };

    // Ops that intentionally override AxisRoleInterface:
    // - permute_single_axis derives the true moved axis roles from its operand
    //   rather than the interface's role-less heuristic.
    // - matmul_mmt4d_constant preserves proven LHS row coordinates and defers
    //   when rows are unresolved rather than falling back to static [B...,S,C].
    add("pd_op.permute_single_axis",
        {SignatureKind::kNever, InputConstraintKind::kNone, &ForwardPermuteSingleAxis, &BackwardPermuteSingleAxis,
         &ProjectionPermuteSingleAxis});
    add("pd_op.matmul_mmt4d_constant",
        {SignatureKind::kAlways, InputConstraintKind::kNone, &ForwardConstantMatmul, &BackwardConstantMatmul, nullptr});
    add("pd_op.matmul_mmt4d_constant_with_binary",
        {SignatureKind::kAlways, InputConstraintKind::kNone, &ForwardConstantMatmul, &BackwardConstantMatmul, nullptr});

    // Runtime / dual-mode matrix multiplications
    add("pd_op.matmul",
        {SignatureKind::kIfConstantMatmul, InputConstraintKind::kNone, &ForwardMatmul, &BackwardMatmul, nullptr});
    add("pd_op.matmul_mmt4d",
        {SignatureKind::kNever, InputConstraintKind::kNone, &ForwardRuntimeMatmul, nullptr, nullptr});

    // Layout, spatial, attention, and semantic boundary ops
    add("pd_op.resize1d",
        {SignatureKind::kAlways, InputConstraintKind::kNone, &ForwardResize1dOr3d, &BackwardAlignedOperand0, nullptr});
    add("pd_op.resize3d",
        {SignatureKind::kAlways, InputConstraintKind::kNone, &ForwardResize1dOr3d, &BackwardAlignedOperand0, nullptr});
    add("pd_op.grid_sample",
        {SignatureKind::kAlways, InputConstraintKind::kNone, &ForwardRankFourNchwLayout, &BackwardAlignedOperand0,
         nullptr});
    add("pd_op.depth_to_space",
        {SignatureKind::kAlways, InputConstraintKind::kNone, &ForwardRankFourNchwLayout, &BackwardAlignedOperand0,
         nullptr});
    add("pd_op.resize2d",
        {SignatureKind::kAlways, InputConstraintKind::kNone, &ForwardRankFourNhwcLayout, &BackwardAlignedOperand0,
         nullptr});
    add("pd_op.attention",
        {SignatureKind::kAlways, InputConstraintKind::kNone, &ForwardAttentionLike, &BackwardAttention, nullptr});
    add("pd_op.swin_attention",
        {SignatureKind::kAlways, InputConstraintKind::kNone, &ForwardAttentionLike, &BackwardSwinAttention, nullptr});
    add("pd_op.rotary_embedding",
        {SignatureKind::kNever, InputConstraintKind::kNone, &ForwardAttentionLike, nullptr, nullptr});
    add("pd_op.yolo_decode",
        {SignatureKind::kAlways, InputConstraintKind::kNone, &ForwardYoloDecode, &BackwardAlignedOperand0, nullptr});
    add("pd_op.permute_expand_single_axis",
        {SignatureKind::kAlways, InputConstraintKind::kNone, &ForwardPermuteExpandSingleAxis, &BackwardAlignedOperand0,
         nullptr});
    add("pd_op.patch_embed_mmt4d",
        {SignatureKind::kAlways, InputConstraintKind::kNone, &ForwardPatchEmbedMmt4d, nullptr, nullptr});

    // View and shape-transform ops
    add("pd_op.reshape",
        {SignatureKind::kNever, InputConstraintKind::kNone, &ForwardReshape, &BackwardFold, &ProjectionFoldAxis});
    add("pd_op.flatten",
        {SignatureKind::kNever, InputConstraintKind::kNone, &ForwardReshape, &BackwardFold, &ProjectionFoldAxis});
    add("pd_op.squeeze",
        {SignatureKind::kNever, InputConstraintKind::kNone, &ForwardSqueeze, &BackwardFold, nullptr});
    add("pd_op.unsqueeze",
        {SignatureKind::kNever, InputConstraintKind::kNone, &ForwardUnsqueeze, &BackwardFold, nullptr});
    add("pd_op.split",
        {SignatureKind::kNever, InputConstraintKind::kNone, &ForwardUnary, &BackwardAlignedAnyOperand, nullptr});
    add("pd_op.slice",
        {SignatureKind::kNever, InputConstraintKind::kNone, &ForwardUnary, &BackwardAlignedAnyOperand, nullptr});
    add("pd_op.concat",
        {SignatureKind::kNever, InputConstraintKind::kNone, &ForwardConcat, &BackwardAlignedAnyOperand, nullptr});

    // Normalization, softmax, reductions, and gather
    add("pd_op.layer_norm",
        {SignatureKind::kNever, InputConstraintKind::kNone, &ForwardLayerNorm, &BackwardAlignedOperand0,
         &ProjectionSameShapeOperand0Axis});
    add("pd_op.softmax",
        {SignatureKind::kNever, InputConstraintKind::kNone, &ForwardSoftmax, &BackwardAlignedAnyOperand, nullptr});
    add("pd_op.log_softmax",
        {SignatureKind::kNever, InputConstraintKind::kNone, &ForwardSoftmax, &BackwardAlignedAnyOperand, nullptr});
    add("pd_op.mean", {SignatureKind::kNever, InputConstraintKind::kNone, &ForwardReduce, nullptr, nullptr});
    add("pd_op.sum", {SignatureKind::kNever, InputConstraintKind::kNone, &ForwardReduce, nullptr, nullptr});
    add("pd_op.gather", {SignatureKind::kNever, InputConstraintKind::kNone, &ForwardGather, nullptr, nullptr});
    add("pd_op.gather_elements",
        {SignatureKind::kNever, InputConstraintKind::kNone, &ForwardGatherElements, nullptr, nullptr});

    // Pointwise ops derived from the single core/pointwise_ops.h table.
    for (const auto & pointwise : ::spacemit::core::kPointwiseOps) {
        switch (pointwise.axis_rule) {
            case ::spacemit::core::AxisRule::kPreserve:
                add(pointwise.pir_name,
                    {SignatureKind::kNever, InputConstraintKind::kTransport, &ForwardUnary, &BackwardAlignedAnyOperand,
                     &ProjectionSameShapeOperand0Axis});
                break;
            case ::spacemit::core::AxisRule::kBroadcast:
                add(pointwise.pir_name,
                    {SignatureKind::kNever, InputConstraintKind::kSeed, &ForwardBroadcast, &BackwardAlignedAnyOperand,
                     nullptr});
                break;
            case ::spacemit::core::AxisRule::kSpecial:
                break;
            default:
                PADDLE_THROW(::common::errors::InvalidArgument("unsupported pointwise axis_rule for %s",
                                                               std::string(pointwise.pir_name)));
        }
    }

    return registry;
}

const AxisRoleRuleMap & AxisRoleRuleRegistry() {
    static const auto kRegistry = BuildAxisRoleRuleRegistry();
    return kRegistry;
}

const AxisRoleOpRule * FindOpRule(const Operation * op) {
    const auto & registry = AxisRoleRuleRegistry();
    const auto   it       = registry.find(OpNameView(*op));
    return it != registry.end() ? &it->second : nullptr;
}

// A constant projection needs only its LHS row coordinates. An unresolved
// reshape may still prove those while its final contracted axis merges roles.
std::optional<AxisRole> ProjectionAxisRole(Value value, size_t axis, const RoleAssignments & map) {
    auto * producer = value.defining_op();
    if (!producer || IsModuleInitOp(producer)) return RolesOf(value, map)[axis];
    const auto known = map.operations.find(producer);
    if (known != map.operations.end()) return RolesOf(value, map)[axis];
    if (auto explicit_roles = ::paddle::dialect::GetReshapeResultRoles(producer)) return (*explicit_roles)[axis];
    if (const auto * rule = FindOpRule(producer)) {
        return rule->projection_axis ? rule->projection_axis(producer, value, axis, map) : std::nullopt;
    }
    // Never infer across an unresolved contraction or semantic producer.
    return std::nullopt;
}

// True when dispatch can attempt an own or partial semantic relation before
// every operand has a complete role list. Static signatures need no operands;
// constant projections query only their preserved row prefixes and may defer.
// This also lets consumers name a producer's unresolved contracted feature axis.
bool IsSignatureOp(const Operation * op) {
    if (::paddle::dialect::GetReshapeResultRoles(op)) return true;
    if (const auto * rule = FindOpRule(op)) {
        switch (rule->signature) {
            case SignatureKind::kAlways:
                return true;
            case SignatureKind::kIfConstantMatmul:
                return IsConstantMatmul(op);
            case SignatureKind::kNever:
                return false;
        }
    }
    // The dyn_cast result is an OpBase wrapper: it must be tested with its
    // bool conversion, because comparing it against nullptr calls operator
    // Operation*(), which asserts on a failed cast.
    return static_cast<bool>(op->dyn_cast<::paddle::dialect::AxisRoleInterface>());
}

// The output-axis roles of `op`, derived from its operands. nullopt means the
// forward direction cannot decide it yet: a relation that has to wait for a
// consumer's constraint (a fold that merges roles), in which case
// `defer_reason` carries the diagnostic to report if nothing ever names it.
// Every other failure — a rule the op does not have, a broadcast that mixes
// roles — still throws here, because no constraint could repair it.
std::optional<std::vector<AxisRole>> ResolveOpRoles(Operation * op, const RoleAssignments & map,
                                                    std::string * defer_reason) {
    if (auto roles = ::paddle::dialect::GetReshapeResultRoles(op)) return roles;
    if (const auto * rule = FindOpRule(op)) {
        return rule->forward ? rule->forward(op, map, defer_reason) : std::nullopt;
    }
    // Static-signature algorithm ops registered via AxisRoleInterface.
    if (auto iface = op->dyn_cast<::paddle::dialect::AxisRoleInterface>()) {
        auto roles = iface.OutputRoles(op);
        if (!roles.empty()) {
            return roles;
        }
    }
    return std::nullopt;
}

// Only identity axis relations can transport an external input constraint.
// Ordinary views and permutations remain barriers, even at equal element count.
Value ShapePreservingSource(Value value) {
    while (auto * op = value.defining_op()) {
        if (IsSignatureOp(op)) {
            break;
        }
        const auto * rule = FindOpRule(op);
        if (!rule || rule->input_constraint != InputConstraintKind::kTransport || op->num_results() != 1 ||
            op->num_operands() == 0 || !op->operand_source(0) ||
            DenseDims(value) != DenseDims(op->operand_source(0))) {
            break;
        }
        value = op->operand_source(0);
    }
    return value;
}

void ConstrainInputAxis(Value input, size_t axis, AxisRole role, RoleAssignments * map) {
    const auto dims = DenseDims(input);
    const auto entry = map->inputs.try_emplace(input, dims.size()).first;
    auto & existing = entry->second[axis];
    if (existing && *existing != role) {
        // Size-one axes carry no conflicting coordinate semantics.
        PADDLE_ENFORCE_EQ(dims[axis], 1,
                          ::common::errors::InvalidArgument("conflicting semantic axis roles for graph input"));
        role = AxisRole::kSingleton;
    }
    existing = role;
}

// An equal-shape residual signature can constrain an external matrix's free
// coordinates. This is a partial inverse: contraction and batch-input roles
// cannot be recovered from the output. Established producers remain barriers.
void ConstrainMatmulInputs(Operation * matrix, const std::vector<std::optional<AxisRole>> & roles,
                          RoleAssignments * map) {
    if (!IsRuntimeMatmul(matrix) || roles.size() < 2) return;
    const auto output_dims = DenseDims(matrix->result(0));
    for (uint32_t operand = 0; operand < 2; ++operand) {
        const auto input = ShapePreservingSource(matrix->operand_source(operand));
        if (input.defining_op() != nullptr) continue;
        const auto dims = DenseDims(input);
        PADDLE_ENFORCE_GE(dims.size(), 2UL,
                          ::common::errors::InvalidArgument("matmul input rank must be at least two"));
        const auto flag = matrix->attribute(operand == 0 ? "transA" : "transB");
        PADDLE_ENFORCE_EQ(!flag || flag.isa<::pir::BoolAttribute>(), true,
                          ::common::errors::InvalidArgument("matmul transpose flag must be boolean"));
        const bool transposed = flag && flag.dyn_cast<::pir::BoolAttribute>().data();
        const size_t axis = dims.size() - (operand == 0 ? (transposed ? 1 : 2) : (transposed ? 2 : 1));
        const size_t out_axis = roles.size() - (operand == 0 ? 2 : 1);
        if (!roles[out_axis]) continue;
        PADDLE_ENFORCE_EQ(dims[axis], output_dims[out_axis],
                          ::common::errors::InvalidArgument("matmul free axis must match its output extent"));
        ConstrainInputAxis(input, axis, *roles[out_axis], map);
    }
}

// An equal-shape elementwise join with known semantic signature coordinates constrains
// graph-input fallback roles, directly or through a matrix's free coordinates.
// Seed before propagation so every branch sees the same fact in any op order.
void ConstrainExternalInputs(const std::vector<Operation *> & ops, RoleAssignments * map) {
    const auto apply_constraint = [&](Value target, const std::vector<int64_t> & dims,
                                      const std::vector<std::optional<AxisRole>> & roles) {
        PADDLE_ENFORCE_EQ(roles.size(), dims.size(),
                          ::common::errors::InvalidArgument("external input constraint has incorrect rank"));
        if (auto * matrix = target.defining_op()) {
            if (!IsSignatureOp(matrix)) ConstrainMatmulInputs(matrix, roles, map);
        } else {
            for (size_t axis = 0; axis < dims.size(); ++axis) {
                // Unknown prefix coordinates are not rank-default facts.
                if (roles[axis]) ConstrainInputAxis(target, axis, *roles[axis], map);
            }
        }
    };
    const auto signature_roles = [&](Operation * producer) -> std::optional<std::vector<std::optional<AxisRole>>> {
        if (IsConstantMatmul(producer)) {
            return PartialConstantMatmulRoles(producer, *map);
        }
        std::string reason;
        const auto  complete = ResolveOpRoles(producer, *map, &reason);
        if (!complete) return std::nullopt;
        return std::vector<std::optional<AxisRole>>(complete->begin(), complete->end());
    };
    for (auto * op : ops) {
        if (IsResidualBinaryOp(op) && op->num_operands() > kResidualOperandIndex &&
            op->operand_source(kResidualOperandIndex) && op->num_results() == 1) {
            const auto dims = DenseDims(op->result(0));
            const auto res  = op->operand_source(kResidualOperandIndex);
            if (DenseDims(res) == dims) {
                if (const auto roles = signature_roles(op)) {
                    apply_constraint(ShapePreservingSource(res), dims, *roles);
                }
            }
            continue;
        }
        const auto * rule = FindOpRule(op);
        if (!rule || rule->input_constraint != InputConstraintKind::kSeed || op->num_operands() < 2 ||
            op->num_results() != 1) {
            continue;
        }
        const auto dims = DenseDims(op->result(0));
        if (DenseDims(op->operand_source(0)) != dims || DenseDims(op->operand_source(1)) != dims) continue;
        for (uint32_t side = 0; side < 2; ++side) {
            const auto input = ShapePreservingSource(op->operand_source(side));
            const auto signature = ShapePreservingSource(op->operand_source(1 - side));
            auto * producer = signature.defining_op();
            if (producer == nullptr || IsAnalysisSkipped(producer) || !IsSignatureOp(producer)) continue;
            if (const auto roles = signature_roles(producer)) {
                apply_constraint(input, dims, *roles);
            }
        }
    }
}

// The roles of one operand of `op`, derived from the roles of its result. Only
// exact relations are inverted here: the op either states the layout on its
// activation operand as well as on its result (conv/pool state their layout;
// constant projection preserves row prefixes and independently names K/N
// feature coordinates) or only reorders and re-views the
// same axes (elementwise, cast, permute, reshape, squeeze/unsqueeze,
// split/concat, softmax). Two families are deliberately excluded: relations that
// regroup channels (gather's dropped axis, yolo_decode's semantic boundary) and
// other non-invertible semantic boundaries. Those return nullopt,
// and their producer waits for the forward direction instead.
//
// This direction is what makes a fold that merges roles resolvable at all: the
// merge itself has no forward answer (attention heads read as batch and
// channel), but the consumer that reads the merged value states what the merged
// axis is.
std::optional<std::vector<AxisRole>> BackwardRoles(Operation * op, uint32_t operand_index,
                                                   const std::vector<AxisRole> & out_roles) {
    // A restored semantic boundary names only the result, not the flattened
    // matrix input. Its producer retains its own matrix signature.
    if (::paddle::dialect::GetReshapeResultRoles(op)) return std::nullopt;
    const auto operand_dims = DenseDims(op->operand_source(operand_index));
    const auto out_dims     = DenseDims(op->result(0));
    if (out_roles.size() != out_dims.size()) {
        return std::nullopt;
    }
    if (const auto * rule = FindOpRule(op)) {
        return rule->backward ? rule->backward(op, operand_index, operand_dims, out_dims, out_roles) : std::nullopt;
    }
    // A signature op states its activation operand's layout too. Operand 0 is
    // the activation (and operand kResidual is the same-shape residual for
    // fused binary Conv); the rest are weights and per-channel parameters.
    const bool is_conv_residual =
        OpNameView(*op) == "pd_op.conv2d_im2col_mmt4d_with_binary" && operand_index == kResidualOperandIndex;
    if ((operand_index == 0 || is_conv_residual) &&
        static_cast<bool>(op->dyn_cast<::paddle::dialect::AxisRoleInterface>())) {
        return BackwardAlignedRoles(operand_dims, out_dims, out_roles);
    }
    return std::nullopt;
}


}  // namespace

AxisRoleMap RunAxisRoleAnalysis(::pir::Program * program) {
    PADDLE_ENFORCE_NOT_NULL(program, ::common::errors::InvalidArgument("RunAxisRoleAnalysis requires a non-null program"));
    RoleAssignments          map;
    std::vector<Operation *> ops;
    for (auto it = program->block()->begin(); it != program->block()->end(); ++it) {
        auto * op = &(*it);
        if (IsAnalysisSkipped(op)) {
            continue;
        }
        ops.push_back(op);
        // A scalar/constant full is a broadcastable operand (e.g. x * scale, x
        // + bias-as-full): give it all-kSingleton roles so downstream
        // BroadcastRoles can read it instead of hard-erroring on a missing map
        // entry. A 0-d full yields an empty role list (broadcastable to any
        // rank).
        if (OpNameView(*op) == "pd_op.full") {
            map.operations[op] = std::vector<AxisRole>(DenseDims(op->result(0)).size(), AxisRole::kSingleton);
        }
    }

    ConstrainExternalInputs(ops, &map);

    // The roles of a view op are a constraint between its operands and its
    // result, and which end states it is not known in advance: a fold that
    // merges batch into channel has no forward answer, while the residual add
    // that consumes the merged value knows exactly what it is. So propagate in
    // both directions until nothing new appears — the graph is a DAG of bounded
    // rank, so this converges in a handful of sweeps — and write only into
    // slots that are still unknown, which keeps the two directions from
    // overwriting each other.
    std::unordered_map<const Operation *, std::string> deferred;
    std::unordered_map<const Operation *, bool>        from_consumer;
    bool                                               changed = true;
    while (changed) {
        changed = false;
        for (auto * op : ops) {
            if (map.operations.find(op) != map.operations.end() || (!IsSignatureOp(op) && !OperandsReady(op, map))) {
                continue;
            }
            std::string reason;
            auto        roles = ResolveOpRoles(op, map, &reason);
            if (!roles) {
                deferred[op] = std::move(reason);
                continue;
            }
            PADDLE_ENFORCE_EQ(roles->size(), DenseDims(op->result(0)).size(),
                              ::common::errors::InvalidArgument("op '%s' declares %d axis roles for a rank-%d result",
                                                                op->name().c_str(), static_cast<int>(roles->size()),
                                                                static_cast<int>(DenseDims(op->result(0)).size())));
            map.operations[op] = std::move(*roles);
            changed = true;
        }
        for (auto it = ops.rbegin(); it != ops.rend(); ++it) {
            auto *     op    = *it;
            const auto entry = map.operations.find(op);
            if (entry == map.operations.end()) {
                continue;
            }
            for (uint32_t i = 0; i < op->num_operands(); ++i) {
                auto * producer = op->operand_source(i).defining_op();
                if (producer == nullptr || IsAnalysisSkipped(producer) || map.operations.find(producer) != map.operations.end()) {
                    continue;
                }
                auto roles = BackwardRoles(op, i, entry->second);
                if (!roles) {
                    continue;
                }
                // A producer the consumer named must still agree with what the
                // producer's own relation says; a disagreement is a graph whose
                // two ends describe different layouts, and silently keeping
                // either one would tile it wrong.
                if (from_consumer.find(producer) == from_consumer.end() && OperandsReady(producer, map)) {
                    std::string reason;
                    auto        forward = ResolveOpRoles(producer, map, &reason);
                    PADDLE_ENFORCE_EQ(!forward || *forward == *roles, true,
                                      ::common::errors::InvalidArgument(
                                          "op '%s' is named %s by its consumer and %s by its own relation",
                                          producer->name().c_str(), DescribeAxes(DenseDims(producer->result(0)), *roles).c_str(),
                                          forward ? DescribeAxes(DenseDims(producer->result(0)), *forward).c_str() : ""));
                }
                from_consumer[producer] = true;
                map.operations[producer]            = std::move(*roles);
                changed = true;
            }
        }
    }

    for (auto * op : ops) {
        if (map.operations.find(op) != map.operations.end()) {
            continue;
        }
        const auto reason = deferred.find(op);
        if (reason != deferred.end() && !reason->second.empty()) {
            PADDLE_THROW(::common::errors::InvalidArgument("%s", reason->second.c_str()));
        }
        PADDLE_THROW(::common::errors::InvalidArgument("op '%s' has no axis-role resolution", op->name().c_str()));
    }

    return std::move(map.operations);
}

}  // namespace cinn::dialect::ir
