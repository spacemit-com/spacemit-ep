// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/spine_operation_tile_plan.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>

#include "paddle/cinn/lang/builtin.h"
#include "paddle/cinn/hlir/framework/pir/utils.h"
#include "paddle/cinn/hlir/framework/spmd_parallel_interface.h"
#include "paddle/cinn/hlir/framework/spine_tile_strategy.h"
#include "paddle/cinn/hlir/framework/spine_tile_geometry.h"
#include "paddle/common/ddim.h"
#include "paddle/common/enforce.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/builtin_attribute.h"

namespace cinn {
namespace hlir {
namespace framework {
namespace {

std::optional<int64_t> ConstantValue(const ir::Expr & expr) {
    return expr.is_constant() ? std::optional<int64_t>(expr.as_int64()) : std::nullopt;
}

int64_t CeilDiv(int64_t a, int64_t b) {
    PADDLE_ENFORCE_GT(b, 0, ::common::errors::InvalidArgument("tile size must be positive"));
    PADDLE_ENFORCE_GT(a, 0, ::common::errors::InvalidArgument("extent must be positive"));
    return 1 + (a - 1) / b;
}

int64_t ProductTileCount(const std::vector<TileAxisPlan> & tile_axes) {
    int64_t product = 1;
    for (const auto & axis : tile_axes) {
        PADDLE_ENFORCE_GT(axis.tile_count, 0,
                          ::common::errors::InvalidArgument("tile axis count must be positive"));
        PADDLE_ENFORCE_LE(product, std::numeric_limits<int64_t>::max() / axis.tile_count,
                          ::common::errors::InvalidArgument("tile count product overflows int64"));
        product *= axis.tile_count;
    }
    return product;
}

void ValidatePlan(const OperationTilePlan & plan) {
    PADDLE_ENFORCE_NOT_NULL(plan.source_op, ::common::errors::InvalidArgument("source_op must not be null"));
    PADDLE_ENFORCE_GT(plan.output_shape.size(), 0UL,
                      ::common::errors::InvalidArgument("output_shape must not be empty"));
    for (auto extent : plan.output_shape) {
        PADDLE_ENFORCE_GT(extent, 0, ::common::errors::InvalidArgument("output_shape extents must be positive"));
    }
    std::vector<bool> seen(plan.output_shape.size(), false);
    std::size_t       previous_axis = 0;
    bool              have_axis     = false;
    for (const auto & axis : plan.tile_axes) {
        PADDLE_ENFORCE_LT(axis.output_axis, plan.output_shape.size(),
                          ::common::errors::InvalidArgument("tile axis out of range"));
        PADDLE_ENFORCE_EQ(seen[axis.output_axis], false, ::common::errors::InvalidArgument("duplicate tile axis"));
        PADDLE_ENFORCE_EQ(have_axis && axis.output_axis <= previous_axis, false,
                          ::common::errors::InvalidArgument("tile axes must be strictly increasing"));
        seen[axis.output_axis] = true;
        previous_axis          = axis.output_axis;
        have_axis              = true;
        PADDLE_ENFORCE_GT(axis.nominal_tile, 0, ::common::errors::InvalidArgument("nominal tile must be positive"));
        PADDLE_ENFORCE_GT(axis.full_extent, 0, ::common::errors::InvalidArgument("full extent must be positive"));
        PADDLE_ENFORCE_GT(axis.tile_count, 0, ::common::errors::InvalidArgument("tile count must be positive"));
        PADDLE_ENFORCE_EQ(axis.full_extent, plan.output_shape[axis.output_axis],
                          ::common::errors::InvalidArgument("tile axis extent does not match output shape"));
        PADDLE_ENFORCE_EQ(axis.tile_count, CeilDiv(axis.full_extent, axis.nominal_tile),
                          ::common::errors::InvalidArgument("tile axis count does not match ceil-div"));
    }
    PADDLE_ENFORCE_GT(plan.parallel_grid, 0U,
                      ::common::errors::InvalidArgument("parallel_grid must be positive"));
    PADDLE_ENFORCE_GT(plan.parallel_loop_size, 0,
                      ::common::errors::InvalidArgument("parallel_loop_size must be positive"));
    PADDLE_ENFORCE_GT(plan.channel_alignment, 0,
                      ::common::errors::InvalidArgument("channel_alignment must be positive"));
    PADDLE_ENFORCE_EQ(plan.halo_before.empty() || plan.halo_before.size() == plan.output_shape.size(), true,
                      ::common::errors::InvalidArgument("halo_before rank mismatch"));
    PADDLE_ENFORCE_EQ(plan.halo_after.empty() || plan.halo_after.size() == plan.output_shape.size(), true,
                      ::common::errors::InvalidArgument("halo_after rank mismatch"));
    PADDLE_ENFORCE_EQ(plan.tile_count, ProductTileCount(plan.tile_axes),
                      ::common::errors::InvalidArgument("tile_count mismatch"));
    PADDLE_ENFORCE_LE(plan.parallel_loop_size,
                      std::numeric_limits<int64_t>::max() / plan.parallel_grid,
                      ::common::errors::InvalidArgument("worker tile domain overflows int64"));
    PADDLE_ENFORCE_LE(plan.tile_count, static_cast<int64_t>(plan.parallel_grid) * plan.parallel_loop_size,
                      ::common::errors::InvalidArgument("tile plan exceeds the worker tile domain"));
}

std::vector<int64_t> DeriveNominalTiles(const std::vector<int64_t> & shape,
                                        uint32_t                        parallel_grid,
                                        const std::vector<::paddle::dialect::AxisRole> * roles,
                                        const std::vector<int64_t> & full_output_axes = {}) {
    const int64_t        grid = std::max<uint32_t>(1U, parallel_grid);
    std::vector<int64_t> tile = shape;
    std::vector<bool> full(shape.size(), false);
    for (const auto axis : full_output_axes) {
        PADDLE_ENFORCE_EQ(axis >= 0 && static_cast<size_t>(axis) < full.size(), true,
                          ::common::errors::InvalidArgument("full output axis is out of range"));
        PADDLE_ENFORCE_EQ(full[axis], false,
                          ::common::errors::InvalidArgument("duplicate full output axis"));
        full[axis] = true;
    }
    if (tile.empty()) {
        return { 1 };
    }
    const int rank = static_cast<int>(shape.size());
    if (rank == 1) {
        if (!full[0]) tile[0] = CeilDiv(shape[0], grid);
        return tile;
    }

    // Axis priority and slicing live in spine_tile_strategy. Planning delegates
    // to that rule instead of maintaining a second priority implementation.
    if (roles != nullptr && roles->size() == static_cast<std::size_t>(rank)) {
        TileStrategySearchSpace space;
        space.output_shape = shape;
        space.axis_roles   = *roles;
        space.full_output_axes = full_output_axes;
        space.num_threads  = parallel_grid;
        const TileStrategy strategy = SelectTileStrategy(space, /*parallel_loop_size=*/1);
        for (std::size_t axis = 0; axis < strategy.axes.size(); ++axis) {
            tile[axis] = strategy.axes[axis].nominal_tile;
        }
        return tile;
    }

    // Legacy position-based rule (no axis-role information): split the leading
    // rank-1 axes, fall back to the last axis. Kept for the generic pd_op
    // elementwise/reshape ops that carry no static AxisRoleInterface signature;
    // in the NHWC-only spine path their spatial axes coincide with the leading
    // axes, so this is behaviour-preserving.
    int64_t spatial_numel = 1;
    for (int axis = 0; axis < rank - 1; ++axis) {
        if (!full[axis]) spatial_numel *= shape[axis];
    }
    if (spatial_numel > 1) {
        int64_t remaining = grid;
        for (int axis = 0; axis < rank - 1 && remaining > 1; ++axis) {
            if (full[axis]) continue;
            const int64_t partitions = std::min<int64_t>(remaining, shape[axis]);
            if (partitions <= 1) {
                continue;
            }
            tile[axis] = CeilDiv(shape[axis], partitions);
            // Integer division, not CeilDiv: `remaining` is the budget of tiles
            // still allowed, and this axis just consumed `partitions` of it.
            // Rounding up hands the next axis more budget than the grid has, so
            // the product of the per-axis counts can exceed parallel_grid (e.g.
            // grid 8 over [7, 4] would split 7 then 2, yielding 14 tiles for 8
            // workers). Flooring keeps Prod(counts) <= grid, since
            // CeilDiv(extent, CeilDiv(extent, p)) <= p.
            remaining = remaining / partitions;
        }
    } else if (!full[rank - 1]) {
        tile[rank - 1] = CeilDiv(shape[rank - 1], grid);
    }
    return tile;
}

}  // namespace

void WriteOperationTilePlan(::pir::Operation * op, const OperationTilePlan & plan) {
    PADDLE_ENFORCE_EQ(op == plan.source_op, true,
                      ::common::errors::InvalidArgument("tile plan source differs from the frozen operation"));
    const auto nominal = BuildNominalTileShape(plan);
    auto logical = ReadLogicalShape(op->result(0));
    if (logical.empty()) logical.push_back(1);
    PADDLE_ENFORCE_EQ(plan.output_shape == logical, true,
                      ::common::errors::InvalidArgument("frozen tile plan has a stale logical shape"));
    auto * context = op->ir_context();
    std::vector<::pir::Attribute> sizes;
    for (const auto size : nominal) sizes.push_back(::pir::Int64Attribute::get(context, size));
    const auto metadata = ::pir::ArrayAttribute::get(context, {
        ::pir::Int64Attribute::get(context, 1),
        ::pir::Int64Attribute::get(context, plan.parallel_grid),
        ::pir::Int64Attribute::get(context, plan.parallel_loop_size),
        ::pir::Int64Attribute::get(context, static_cast<int64_t>(plan.slicing_order)),
        ::pir::Int64Attribute::get(context, plan.channel_alignment),
        ::pir::ArrayAttribute::get(context, sizes) });
    PADDLE_ENFORCE_EQ(!op->HasAttribute(kOperationTilePlanAttr) || op->attribute(kOperationTilePlanAttr) == metadata,
                      true, ::common::errors::InvalidArgument("cannot overwrite a different frozen operation tile plan"));
    op->set_attribute(kOperationTilePlanAttr, metadata);
}

OperationTilePlan ReadOperationTilePlan(const ::pir::Operation & op) {
    const auto metadata = op.attribute(kOperationTilePlanAttr).dyn_cast<::pir::ArrayAttribute>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(metadata) && metadata.size() == 6, true,
                      ::common::errors::InvalidArgument("missing or malformed frozen operation tile plan"));
    auto integer = [&](size_t index) {
        const auto value = metadata[index].dyn_cast<::pir::Int64Attribute>();
        PADDLE_ENFORCE_EQ(static_cast<bool>(value), true,
                          ::common::errors::InvalidArgument("frozen operation tile plan expects int64 fields"));
        return value.data();
    };
    PADDLE_ENFORCE_EQ(integer(0), 1, ::common::errors::InvalidArgument("unsupported operation tile plan version"));
    const auto grid = integer(1);
    PADDLE_ENFORCE_EQ(grid > 0 && grid <= std::numeric_limits<uint32_t>::max(), true,
                      ::common::errors::InvalidArgument("frozen operation tile grid is out of range"));
    const auto order = integer(3);
    PADDLE_ENFORCE_EQ(order == static_cast<int64_t>(TileSlicingOrder::kSpatialFirst) ||
                          order == static_cast<int64_t>(TileSlicingOrder::kChannelFirst), true,
                      ::common::errors::InvalidArgument("invalid frozen tile slicing order"));
    OperationTilePlan plan;
    plan.source_op = &op;
    plan.parallel_grid = static_cast<uint32_t>(grid);
    plan.parallel_loop_size = integer(2);
    plan.slicing_order = static_cast<TileSlicingOrder>(order);
    plan.channel_alignment = integer(4);
    plan.output_shape = ReadLogicalShape(op.result(0));
    if (plan.output_shape.empty()) plan.output_shape.push_back(1);
    const auto sizes = metadata[5].dyn_cast<::pir::ArrayAttribute>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(sizes) && sizes.size() == plan.output_shape.size(), true,
                      ::common::errors::InvalidArgument("frozen nominal tile rank differs from the logical shape"));
    for (size_t axis = 0; axis < sizes.size(); ++axis) {
        const auto size = sizes[axis].dyn_cast<::pir::Int64Attribute>();
        PADDLE_ENFORCE_EQ(static_cast<bool>(size) && size.data() > 0, true,
                          ::common::errors::InvalidArgument("frozen nominal tile size must be positive int64"));
        const auto full = plan.output_shape[axis];
        PADDLE_ENFORCE_LE(size.data(), full,
                          ::common::errors::InvalidArgument("frozen nominal size exceeds the logical extent"));
        if (size.data() < full) {
            plan.tile_axes.push_back({axis, full, size.data(), 1 + (full - 1) / size.data()});
        }
    }
    plan.tile_count = ProductTileCount(plan.tile_axes);
    ValidatePlan(plan);
    return plan;
}

std::vector<int64_t> BuildNominalTileShape(const std::vector<int64_t> & output_shape, uint32_t parallel_grid) {
    PADDLE_ENFORCE_GT(parallel_grid, 0U, ::common::errors::InvalidArgument("parallel_grid must be positive"));
    std::vector<int64_t> shape = output_shape;
    if (shape.empty()) {
        shape.push_back(1);
    }
    for (const int64_t extent : shape) {
        PADDLE_ENFORCE_GT(extent, 0, ::common::errors::InvalidArgument("output shape extents must be positive"));
    }
    return DeriveNominalTiles(shape, parallel_grid, nullptr);
}

std::vector<int64_t> BuildNominalTileShape(const OperationTilePlan & plan) {
    ValidatePlan(plan);
    std::vector<int64_t> result = plan.output_shape;
    for (const auto & axis : plan.tile_axes) {
        result[axis.output_axis] = axis.nominal_tile;
    }
    return result;
}

int64_t ReadOperationConvGroup(const ::pir::Operation & op) {
    if (!op.HasAttribute("group")) {
        return 1;
    }
    const auto attr = op.attribute("group");
    if (attr.isa<::pir::Int32Attribute>()) {
        return static_cast<int64_t>(attr.dyn_cast<::pir::Int32Attribute>().data());
    }
    if (attr.isa<::pir::Int64Attribute>()) {
        return attr.dyn_cast<::pir::Int64Attribute>().data();
    }
    return 1;
}

int64_t DeriveChannelGroupExtent(const ::pir::Operation &                         op,
                                 const std::vector<int64_t> &                     output_shape,
                                 const std::vector<::paddle::dialect::AxisRole> & roles) {
    const int64_t group = ReadOperationConvGroup(op);
    if (group <= 1) {
        return 0;
    }
    for (std::size_t axis = 0; axis < roles.size() && axis < output_shape.size(); ++axis) {
        if (roles[axis] != ::paddle::dialect::AxisRole::kChannel) {
            continue;
        }
        PADDLE_ENFORCE_EQ(output_shape[axis] % group, 0,
                          ::common::errors::InvalidArgument(
                              "operation '%s' output channels must divide by its group count", op.name().c_str()));
        return output_shape[axis] / group;
    }
    PADDLE_THROW(::common::errors::InvalidArgument(
        "grouped operation '%s' has no channel axis to partition into groups", op.name().c_str()));
}

std::vector<int64_t> OperationAxisAlignments(const ::pir::Operation & op) {
    if (op.name() != "pd_op.matmul_mmt4d" && op.name() != "pd_op.matmul_mmt4d_constant" &&
        op.name() != "pd_op.matmul_mmt4d_constant_with_binary") {
        return {};
    }
    const auto type = op.result(0).type().cast<::pir::DenseTensorType>();
    PADDLE_ENFORCE_GE(type.dims().size(), 2, ::common::errors::InvalidArgument("matmul output rank must be at least two"));
    const auto attr = op.attribute("nb");
    const int64_t nb = attr.isa<::pir::Int32Attribute>() ? attr.dyn_cast<::pir::Int32Attribute>().data() :
                                                       attr.dyn_cast<::pir::Int64Attribute>().data();
    PADDLE_ENFORCE_GT(nb, 0, ::common::errors::InvalidArgument("matmul nb must be positive"));
    std::vector<int64_t> alignments(type.dims().size(), 1);
    alignments.back() = nb;
    return alignments;
}

OperationTilePlan BuildOperationTilePlan(const ::pir::Operation & op,
                                         uint32_t                 num_threads,
                                         const common::Target &   target,
                                         int64_t                  parallel_loop_size,
                                         TileSlicingOrder         slicing_order,
                                         int64_t                  channel_alignment,
                                         const std::vector<::paddle::dialect::AxisRole> * axis_roles) {
    PADDLE_ENFORCE_GT(num_threads, 0U, ::common::errors::InvalidArgument("num_threads must be positive"));
    PADDLE_ENFORCE_GT(parallel_loop_size, 0,
                      ::common::errors::InvalidArgument("parallel_loop_size must be positive"));
    OperationTilePlan plan;
    plan.source_op         = &op;
    plan.parallel_grid     = num_threads;
    plan.parallel_loop_size = parallel_loop_size;
    plan.slicing_order      = slicing_order;
    // The tile plan is single-output-shaped: it tiles the op's canonical output
    // geometry. A multi-output op (pd_op.split, today the only one) is always an
    // atomic data-movement op planned at grid 1 — its sections are not tiled and
    // its plan only needs ONE representative output shape (the section shape).
    // result(0) is that representative; the per-section write-back is driven by
    // the op's own result types at lowering, not by the plan.
    PADDLE_ENFORCE_GE(op.num_results(), 1U,
                      ::common::errors::InvalidArgument("OperationTilePlan requires at least one result"));
    const auto tensor_type = op.result(0).type().dyn_cast<::pir::DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(tensor_type), true,
                      ::common::errors::InvalidArgument("operation result(0) must be a dense tensor"));
    PADDLE_ENFORCE_EQ(::common::contain_unknown_dim(tensor_type.dims()), false,
                      ::common::errors::InvalidArgument("operation output shape must be static"));
    plan.output_shape = ::common::vectorize<int64_t>(tensor_type.dims());
    if (plan.output_shape.empty()) {
        plan.output_shape.push_back(1);
    }
    for (const int64_t extent : plan.output_shape) {
        PADDLE_ENFORCE_GT(extent, 0, ::common::errors::InvalidArgument("operation output shape must be positive"));
    }
    // Logical roles determine slicing priority. Packed matrix N alignment is
    // an independent kernel requirement: its free coordinate can be spatial
    // (pairwise scores) or channel (feature projection).
    std::vector<::paddle::dialect::AxisRole> roles;
    if (axis_roles != nullptr) {
        roles = *axis_roles;
    } else if (auto iface = op.dyn_cast<::paddle::dialect::AxisRoleInterface>()) {
        // OutputRoles is declared non-const for interface uniformity; every
        // implementation is read-only (dyn_cast + read result type / attrs).
        roles = iface.OutputRoles(const_cast<::pir::Operation *>(&op));
    }
    TileStrategySearchSpace strategy_space;
    strategy_space.output_shape = plan.output_shape;
    strategy_space.axis_roles   = roles;
    strategy_space.axis_alignments = OperationAxisAlignments(op);
    strategy_space.full_output_axes =
        GetSpmdParallelInterface(pir::CompatibleInfo::OpName(op))->FullOutputAxes(op);
    strategy_space.num_threads  = num_threads;

    // This plan is built FOR the given k (the caller's enumeration bounds k by
    // the capability's max); the space's own bound must admit exactly that k,
    // not the struct default of 1 — anything else rejected every k > 1 plan at
    // SelectTileStrategy's entry check.
    strategy_space.max_parallel_loop_size = std::max<int64_t>(1, parallel_loop_size);
    if (channel_alignment > 0) {
        strategy_space.channel_alignment = channel_alignment;
    } else if (op.HasAttribute("nb") && op.name() != "pd_op.matmul_mmt4d") {
        const auto nb_attr = op.attribute("nb");
        int64_t    nb      = nb_attr.isa<::pir::Int32Attribute>()
                                 ? static_cast<int64_t>(nb_attr.dyn_cast<::pir::Int32Attribute>().data())
                                 : (nb_attr.isa<::pir::Int64Attribute>()
                                        ? nb_attr.dyn_cast<::pir::Int64Attribute>().data()
                                        : 0);
        if (op.name() == "pd_op.conv2d_gdw" && op.HasAttribute("multiplier")) {
            const auto    m_attr = op.attribute("multiplier");
            const int64_t mult   = m_attr.isa<::pir::Int32Attribute>()
                                       ? static_cast<int64_t>(m_attr.dyn_cast<::pir::Int32Attribute>().data())
                                       : (m_attr.isa<::pir::Int64Attribute>()
                                              ? m_attr.dyn_cast<::pir::Int64Attribute>().data()
                                              : 1);
            PADDLE_ENFORCE_GT(mult, 0, ::common::errors::InvalidArgument("conv2d_gdw multiplier must be positive"));
            PADDLE_ENFORCE_LE(nb, std::numeric_limits<int64_t>::max() / mult,
                              ::common::errors::InvalidArgument("conv2d_gdw channel alignment overflows int64"));
            nb *= mult;
        }
        strategy_space.channel_alignment = std::max<int64_t>(1, nb);
    }
    plan.channel_alignment = strategy_space.channel_alignment;
    // The total tile budget is num_threads * parallel_loop_size: the tile plan
    // splits that many ways. Both paths below derive from that one budget —
    // SelectTileStrategy for role-carrying algorithm ops, the legacy
    // position-based rule for generic elementwise/reshape ops.
    const uint32_t tile_budget = static_cast<uint32_t>(static_cast<int64_t>(num_threads) * parallel_loop_size);
    std::vector<int64_t> nominal_tiles;
    if (roles.empty()) {
        PADDLE_ENFORCE_EQ(strategy_space.axis_alignments.empty(), true,
                          ::common::errors::InvalidArgument("matrix tile planning requires logical axis roles"));
        PADDLE_ENFORCE_EQ(slicing_order, TileSlicingOrder::kSpatialFirst,
                          ::common::errors::InvalidArgument(
                              "channel-first operation plan requires explicit axis roles"));
        nominal_tiles = DeriveNominalTiles(plan.output_shape, tile_budget, nullptr, strategy_space.full_output_axes);
    } else {
        const auto strategy = SelectTileStrategy(strategy_space, parallel_loop_size, slicing_order);
        for (const auto & axis : strategy.axes) nominal_tiles.push_back(axis.nominal_tile);
    }
    for (std::size_t axis = 0; axis < nominal_tiles.size(); ++axis) {
        if (nominal_tiles[axis] >= plan.output_shape[axis]) {
            continue;
        }
        plan.tile_axes.push_back(TileAxisPlan{ axis, plan.output_shape[axis], nominal_tiles[axis],
                                               CeilDiv(plan.output_shape[axis], nominal_tiles[axis]) });
    }
    plan.tile_count = ProductTileCount(plan.tile_axes);
    (void) target;
    ValidatePlan(plan);
    return plan;
}

WorkerBatchRange BuildWorkerBatchRange(const OperationTilePlan & plan, const ir::Expr & worker) {
    ValidatePlan(plan);
    PADDLE_ENFORCE_GT(plan.parallel_loop_size, 0,
                      ::common::errors::InvalidArgument("worker preparation needs a positive tile loop"));
    int64_t batch_tile = plan.output_shape.front();
    int64_t tiles_per_batch = plan.tile_count;
    for (std::size_t i = 0; i < plan.tile_axes.size(); ++i) {
        const auto & axis = plan.tile_axes[i];
        if (axis.output_axis == 0) {
            PADDLE_ENFORCE_EQ(i, 0U,
                              ::common::errors::InvalidArgument("batch must be the slowest tile axis"));
            batch_tile = axis.nominal_tile;
            tiles_per_batch /= axis.tile_count;
        }
    }
    const int64_t k = plan.parallel_loop_size;
    const int64_t batches = plan.output_shape.front();
    WorkerBatchRange range;
    for (int64_t first = 0; first < plan.tile_count; first += k) {
        const int64_t last = std::min(first + k, plan.tile_count) - 1;
        const int64_t begin = first / tiles_per_batch * batch_tile;
        const int64_t end = std::min((last / tiles_per_batch + 1) * batch_tile, batches);
        range.max_extent = std::max(range.max_extent, end - begin);
        range.total_extent += end - begin;
    }
    const auto first = worker * ir::Expr(k);
    const auto last = ir::Min::Make(first + ir::Expr(k), ir::Expr(plan.tile_count)) - ir::Expr(int64_t(1));
    range.begin = lang::FloorDivide(first, ir::Expr(tiles_per_batch)) * ir::Expr(batch_tile);
    range.end = ir::Min::Make((lang::FloorDivide(last, ir::Expr(tiles_per_batch)) + ir::Expr(int64_t(1))) *
                                 ir::Expr(batch_tile), ir::Expr(batches));
    return range;
}

std::vector<ir::Expr> BuildTileCoordinates(const OperationTilePlan & plan, const ir::Expr & tile_id) {
    ValidatePlan(plan);
    std::vector<ir::Expr> coords(plan.tile_axes.size());
    if (const auto id = ConstantValue(tile_id)) {
        int64_t remaining = *id;
        for (std::size_t i = plan.tile_axes.size(); i-- > 0;) {
            const int64_t count = plan.tile_axes[i].tile_count;
            coords[i]           = ir::Expr(remaining % count);
            remaining /= count;
        }
        return coords;
    }
    ir::Expr remaining = tile_id;
    // Tile ids are row-major in declared tile-axis order. Unflatten from the
    // least significant axis so a 2-D grid maps id 6 to coordinates (1, 2).
    for (std::size_t i = plan.tile_axes.size(); i-- > 0;) {
        const auto axis_count = ir::Expr(plan.tile_axes[i].tile_count);
        coords[i]             = remaining % axis_count;
        remaining             = lang::FloorDivide(remaining, axis_count);
    }
    return coords;
}

std::vector<ir::Expr> BuildTileOrigins(const OperationTilePlan & plan, const std::vector<ir::Expr> & tile_coordinates) {
    ValidatePlan(plan);
    PADDLE_ENFORCE_EQ(tile_coordinates.size(), plan.tile_axes.size(),
                      ::common::errors::InvalidArgument("tile coordinate rank mismatch"));
    std::vector<ir::Expr> origins(plan.output_shape.size(), ir::Expr(int64_t(0)));
    for (size_t i = 0; i < plan.tile_axes.size(); ++i) {
        const auto & axis = plan.tile_axes[i];
        if (const auto coordinate = ConstantValue(tile_coordinates[i])) {
            origins[axis.output_axis] = ir::Expr(*coordinate * axis.nominal_tile);
        } else {
            origins[axis.output_axis] = tile_coordinates[i] * ir::Expr(axis.nominal_tile);
        }
    }
    return origins;
}

std::vector<ir::Expr> BuildActualTileExtents(const OperationTilePlan &     plan,
                                             const std::vector<ir::Expr> & tile_origins) {
    ValidatePlan(plan);
    PADDLE_ENFORCE_EQ(tile_origins.size(), plan.output_shape.size(),
                      ::common::errors::InvalidArgument("tile origin rank mismatch"));
    std::vector<ir::Expr> extents;
    extents.reserve(plan.output_shape.size());
    for (auto extent : plan.output_shape) {
        extents.push_back(ir::Expr(extent));
    }
    for (const auto & axis : plan.tile_axes) {
        if (const auto origin = ConstantValue(tile_origins[axis.output_axis])) {
            PADDLE_ENFORCE_GE(*origin, 0, ::common::errors::InvalidArgument("tile origin must not be negative"));
            PADDLE_ENFORCE_LT(*origin, axis.full_extent,
                              ::common::errors::InvalidArgument("tile origin must be inside the output extent"));
            extents[axis.output_axis] = ir::Expr(std::min(axis.nominal_tile, axis.full_extent - *origin));
        } else {
            auto remaining            = ir::Expr(axis.full_extent) - tile_origins[axis.output_axis];
            extents[axis.output_axis] = ir::Min::Make(ir::Expr(axis.nominal_tile), remaining);
        }
    }
    return extents;
}

}  // namespace framework
}  // namespace hlir
}  // namespace cinn
