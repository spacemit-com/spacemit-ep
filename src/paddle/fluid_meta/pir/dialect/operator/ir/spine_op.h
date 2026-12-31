// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// SpacemiT tile-compiler scheduling/algorithm ops in the pd_op (paddle::dialect)
// surface. These are the IR carriers for the group-cluster / prepack redesign:
// instead of passing SpineGroupClusterResult / cross-group-buffer maps between
// passes, the pipeline materializes scheduling decisions as these ops so the PIR
// graph itself is the single source of truth.
//
//   * pd_op.parallel_dispatch       — one SPMD parallel group (region-scoped).
//   * pd_op.extract_tensor          — a group reads a DDR sub-slice.
//   * pd_op.insert_tensor           — a group writes back a DDR sub-slice.
//   * pd_op.module_init             — init-phase computation (constant hoist).
//   * pd_op.conv2d_im2col_mmt4d     — conv2d im2col+mmt4d algorithm family.
//   * pd_op.conv2d_mmt4d_pack_weight— pack a conv2d weight into [nc,kc,nb,kb].
//   * pd_op.matmul_mmt4d_constant   — matmul with a pre-packed constant rhs.
//   * pd_op.matmul_mmt4d            — matmul with a runtime rhs (attention).
//   * pd_op.matmul_mmt4d_pack_weight— pack a matmul rhs into [nc,kc,nb,kb].

#pragma once

#include <cstdint>
#include <vector>

#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/op_base.h"
#include "paddle/pir/include/core/op_trait.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/core/operation_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_type.h"
#include "paddle/pir/include/dialect/shape/interface/infer_symbolic_shape/infer_symbolic_shape.h"

namespace paddle::dialect {

// Epilogue bitmask values aligned with spe_kernel's spe_epilogue_type bit
// positions (thirdparty/spine-kernel/inc/spe_kernel_op_types.h). The EmitC
// lowering emits these as the epilogue_type template argument, so the pass
// layer and the codegen layer share one encoding without including the kernel
// header.
//
//   kNone        = EPILOGUE_TYPE_NONE (1 << 0): plain mmt4d, no bias/activation.
//   kAddBias     = EPILOGUE_TYPE_ADD_BIAS (1 << 3): C = A·B + bias.
//   kRelu        = EPILOGUE_TYPE_MINMAXCLIP (1 << 7): bounds come from operands;
//                  [0, +inf] expresses ReLU, neutral bounds express no clip.
//   kAddBiasRelu = ADD_BIAS | MinMaxClip (8 | 128): bias + operand-defined clip.
struct SpineEpilogue {
    static constexpr int64_t kNone        = 1;
    static constexpr int64_t kDequant     = 2;
    static constexpr int64_t kRequant     = 4;
    static constexpr int64_t kAddBias     = 8;
    static constexpr int64_t kHpDequant   = 16;
    static constexpr int64_t kHpRequant   = 32;
    static constexpr int64_t kHpAddBias   = 64;
    static constexpr int64_t kRelu        = 128;
    static constexpr int64_t kAddBiasRelu = 136;
};

// A single SPMD parallel group. All workers execute the same body under one
// `iter` block argument (= ctx->program_id(0) at lowering). The group's DDR
// inputs/outputs are expressed by subview extract_tensor / insert_tensor ops
// inside the body, so the PIR itself records which per-worker slice each op
// reads/writes. `parallel_tile_sizes` is the canonical per-axis output tile
// (the worker slice shape), used by lowering to unflatten `iter` into per-axis
// tile coordinates and to guard `iter < tile_count`.
class ParallelDispatchOp
    : public pir::Op<ParallelDispatchOp, pir::SideEffectTrait, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;

    static const char * name() { return "pd_op.parallel_dispatch"; }

    static constexpr uint32_t attributes_num = 2;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &           builder,   // NOLINT
                      pir::OperationArgument & argument,  // NOLINT
                      uint32_t                 num_threads);

    /// Build with output results. Each group output is yielded (via cf.yield)
    /// out of the body; one op result per yielded value, types taken from
    /// `output_types`. This is what makes cross-group values flow as top-level
    /// SSA instead of a config-struct side channel.
    static void Build(pir::Builder &                builder,   // NOLINT
                      pir::OperationArgument &      argument,  // NOLINT
                      uint32_t                      num_threads,
                      const std::vector<int64_t> &  parallel_tile_sizes,
                      const std::vector<pir::Type> & output_types);

    pir::Block * body();
    pir::Block * body() const;

    uint32_t num_threads() const;
    std::vector<int64_t> parallel_tile_sizes() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// A group boundary read marker over the complete source logical tensor.
// The result has exactly the source type and aliases its bufferized storage.
// `sizes`/`origin` project the tile-zero read-demand envelope, including halo;
// they do not change the result type, allocation, or available logical domain.
// Lowering instantiates each worker's requests from the frozen group window plan.
class ExtractTensorOp
    : public pir::Op<ExtractTensorOp, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;

    static const char * name() { return "pd_op.extract_tensor"; }

    static constexpr uint32_t attributes_num = 2;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &           builder,   // NOLINT
                      pir::OperationArgument & argument,  // NOLINT
                      pir::Value               source,
                      pir::Value               iter,
                      const std::vector<int64_t> & sizes,
                      const std::vector<int64_t> & origin);

    std::vector<int64_t> sizes() const;
    std::vector<int64_t> origin() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// A side-effecting group boundary write marker. Both `value` and `dest` have
// complete logical tensor types; `sizes`/`origin` describe the write envelope.
// The group window plan's owned/defined regions determine actual worker stores.
// The operation has no result and does not imply a full-tensor copy.
class InsertTensorOp : public pir::Op<InsertTensorOp, pir::SideEffectTrait, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;

    static const char * name() { return "pd_op.insert_tensor"; }

    static constexpr uint32_t attributes_num = 2;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &           builder,   // NOLINT
                      pir::OperationArgument & argument,  // NOLINT
                      pir::Value               dest,
                      pir::Value               iter,
                      pir::Value               value,
                      const std::vector<int64_t> & sizes,
                      const std::vector<int64_t> & origin);

    std::vector<int64_t> sizes() const;
    std::vector<int64_t> origin() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Init-phase computation (prepack of constant weights, dequant, etc.). The
// body holds the hoisted constant-input ops; their results are yielded (via
// cf.yield) to the op's own results, which the main execution flow consumes.
// The yield-op binding follows the builtin GroupOp pattern: one result per
// yielded value, types taken from the yielded operands.
class ModuleInitOp : public pir::Op<ModuleInitOp, pir::SideEffectTrait, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;

    static const char * name() { return "pd_op.module_init"; }

    static constexpr uint32_t      attributes_num  = 0;
    static constexpr const char ** attributes_name = nullptr;

    static void Build(pir::Builder &           builder,   // NOLINT
                      pir::OperationArgument & argument);  // NOLINT

    static void Build(pir::Builder &                builder,   // NOLINT
                      pir::OperationArgument &      argument,  // NOLINT
                      const std::vector<pir::Type> & output_types);

    pir::Block * body();
    pir::Block * body() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Per-output-channel requantization scale: (input_scale * weight_scale) / output_scale.
// Input/output scales are f32 scalars; weight_scale is scalar or f32[channels].
// Always materializes f32[channels], including scalar weight-scale broadcast.
class ColScaleOp : public pir::Op<ColScaleOp, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;
    static const char * name() { return "pd_op.col_scale"; }
    static constexpr uint32_t attributes_num = 1;
    static const char * attributes_name[attributes_num];
    static void Build(pir::Builder & builder, pir::OperationArgument & argument,
                      pir::Value in_scale, pir::Value weight_scale, pir::Value out_scale, int64_t channels);
    int64_t channels() const;
    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

class ColSumColScaleHpOp : public pir::Op<ColSumColScaleHpOp, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;
    static const char * name() { return "pd_op.colsum_colscale_hp"; }
    static constexpr uint32_t attributes_num = 2;
    static const char * attributes_name[attributes_num];
    // Packed i8 weights and logical f32 bias/scales produce logical f16
    // bias/scale vectors. Zero-point correction is folded only here.
    static void Build(pir::Builder & builder, pir::OperationArgument & argument,
                      pir::Value weight, pir::Value bias, pir::Value in_scale,
                      pir::Value weight_scale, pir::Value out_scale,
                      pir::Value in_zp, pir::Value out_zp, int64_t channels,
                      const std::string & weight_format);
    int64_t channels() const;
    std::string weight_format() const;
    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Feature-zero-point correction over packed i8 weights: -feature_zp * sum(W).
// The feature_zp operand is scalar i8; widening precedes negation/multiplication.
// Return s32[nc,nb], reducing every packed axis except nc and nb. Supported
// weight_format strings describe the physical layout explicitly:
// nc_kh_kw_nb, nc_kh_kw_m_nb, nc_kc_nb_kb, nc_kc_kb_nb, nc_kc_kh_kw_nb_kb.
// For nc_kh_kw_m_nb, the output is s32[nc, m*nb] in block-deinterleaved order.
// Packed K/N tails contain zero and contribute zero correction.
class ColSumOp : public pir::Op<ColSumOp, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;

    static const char * name() { return "pd_op.col_sum"; }

    static constexpr uint32_t attributes_num = 1;
    static const char *       attributes_name[attributes_num];
    static void               Build(pir::Builder &           builder,
                                    pir::OperationArgument & argument,
                                    pir::Value               packed_weight,
                                    pir::Value               feature_zp,
                                    const std::string &      weight_format);
    std::string               weight_format() const;
    bool                      InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// im2col + mmt4d algorithm family for conv2d. The weight is already packed to
// [nc,kc,nb,kb] (nc*nb is padded OC storage capacity, while output_channels is
// the exact logical OC; kc*kb covers kh*kw*ic); the inner tile and epilogue are
// carried as attributes so the lowering layer reads them off the op instead of
// a side-channel plan. The conv geometry (data_format/strides/paddings/
// dilations/kernel_size/group) is ALSO carried here: the stage-5
// specialization is what owns the generic pd_op.conv2d → algorithm-op rewrite,
// and those parameters are what the im2col window gather needs at lowering time.
//
// Clip slots are f32 scalars: real-domain bounds for float precision, encoded
// i8 bounds for int8 precision (null means -128/127 in the integer epilogue).
// Operand layout: (input, packed_weight, bias, min, max, pad, scale, col_sum, out_zp).
// `pad` supplies the out-of-image fill in the input dtype. Constant fill rows
// cover channels and ceil(K/KB)*KB entries for pack kernels that read a whole
// reduction row. Default INT8 Conv with DEQUANT can also broadcast a rank-zero
// activation zero point for spatial padding and packing tails. Geometry stays
// in `paddings` (all leading sides, then all trailing sides).
class Conv1dIm2colMmt4dOp
    : public pir::Op<Conv1dIm2colMmt4dOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.conv1d_im2col_mmt4d"; }

    static constexpr uint32_t attributes_num = 13;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &               builder,   // NOLINT
                      pir::OperationArgument &     argument,  // NOLINT
                      pir::Value                   input,
                      pir::Value                   packed_weight,
                      pir::Value                   bias,
                      pir::Value                   min,
                      pir::Value                   max,
                      pir::Value                   pad,
                      const std::vector<int64_t> & output_shape,
                      int64_t                      mb,
                      int64_t                      nb,
                      int64_t                      kb,
                      int64_t                      epilogue,
                      const std::string &          data_format,
                      const std::vector<int64_t> & strides,
                      const std::vector<int64_t> & paddings,
                      const std::vector<int64_t> & dilations,
                      const std::vector<int64_t> & kernel_size,
                      int64_t                      group,
                      bool                         perm_inner,
                      pir::Value                   scale     = {},
                      pir::Value                   col_sum   = {},
                      pir::Value                   out_zp    = {},
                      const std::string &          precision = "float",
                      pir::Type                    output_dtype = {});

    int64_t                mb() const;
    int64_t                nb() const;
    int64_t                kb() const;
    int64_t                epilogue() const;
    std::string            data_format() const;
    std::vector<int64_t>   strides() const;
    std::vector<int64_t>   paddings() const;
    std::vector<int64_t>   dilations() const;
    std::vector<int64_t>   kernel_size() const;
    int64_t                group() const;
    bool                   perm_inner() const;
    int64_t                output_channels() const;

    pir::Value scale() const { return operand_source(6); }

    pir::Value col_sum() const { return operand_source(7); }

    pir::Value out_zp() const { return operand_source(8); }

    std::string precision() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};


class Conv2dIm2colMmt4dOp
    : public pir::Op<Conv2dIm2colMmt4dOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.conv2d_im2col_mmt4d"; }

    static constexpr uint32_t attributes_num = 13;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &               builder,   // NOLINT
                      pir::OperationArgument &     argument,  // NOLINT
                      pir::Value                   input,
                      pir::Value                   packed_weight,
                      pir::Value                   bias,
                      pir::Value                   min,
                      pir::Value                   max,
                      pir::Value                   pad,
                      const std::vector<int64_t> & output_shape,
                      int64_t                      mb,
                      int64_t                      nb,
                      int64_t                      kb,
                      int64_t                      epilogue,
                      const std::string &          data_format,
                      const std::vector<int64_t> & strides,
                      const std::vector<int64_t> & paddings,
                      const std::vector<int64_t> & dilations,
                      const std::vector<int64_t> & kernel_size,
                      int64_t                      group,
                      bool                         perm_inner,
                      pir::Value                   scale     = {},
                      pir::Value                   col_sum   = {},
                      pir::Value                   out_zp    = {},
                      const std::string &          precision = "float",
                      pir::Type                    output_dtype = {});

    int64_t                mb() const;
    int64_t                nb() const;
    int64_t                kb() const;
    int64_t                epilogue() const;
    std::string            data_format() const;
    std::vector<int64_t>   strides() const;
    std::vector<int64_t>   paddings() const;
    std::vector<int64_t>   dilations() const;
    std::vector<int64_t>   kernel_size() const;
    int64_t                group() const;
    bool                   perm_inner() const;
    int64_t                output_channels() const;

    pir::Value scale() const { return operand_source(6); }

    pir::Value col_sum() const { return operand_source(7); }

    pir::Value out_zp() const { return operand_source(8); }

    std::string precision() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};


// Existing nine prepared Conv operands followed by read-only residual, and
// (for INT8) its scale/zp and final scale/zp (null for FP16/FP32). Produces an
// independent SSA output tensor.
class Conv2dIm2colMmt4dWithBinaryOp
    : public pir::
          Op<Conv2dIm2colMmt4dWithBinaryOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.conv2d_im2col_mmt4d_with_binary"; }

    static constexpr uint32_t attributes_num = 14;
    static const char *       attributes_name[attributes_num];
    static constexpr uint32_t kResidual = 9, kResidualScale = 10, kResidualZero = 11;
    static constexpr uint32_t kOutputScale = 12, kOutputZero = 13, kOperandCount = 14;
    static void               Build(pir::Builder &                  builder,
                                    pir::OperationArgument &        argument,
                                    const std::vector<pir::Value> & operands,
                                    const pir::AttributeMap &       attributes,
                                    pir::Type                       result_type);

    int64_t              mb() const;
    int64_t              nb() const;
    int64_t              kb() const;
    int64_t              epilogue() const;
    std::string          data_format() const;
    std::vector<int64_t> strides() const;
    std::vector<int64_t> paddings() const;
    std::vector<int64_t> dilations() const;
    std::vector<int64_t> kernel_size() const;
    int64_t              group() const;
    bool                 perm_inner() const;
    int64_t              output_channels() const;
    std::string          precision() const;
    std::string          binary_type() const;

    pir::Value scale() const { return operand_source(6); }
    pir::Value col_sum() const { return operand_source(7); }
    pir::Value out_zp() const { return operand_source(8); }
    pir::Value residual() const { return operand_source(kResidual); }
    pir::Value residual_scale() const { return operand_source(kResidualScale); }
    pir::Value residual_zero() const { return operand_source(kResidualZero); }
    pir::Value output_scale() const { return operand_source(kOutputScale); }
    pir::Value output_zero() const { return operand_source(kOutputZero); }

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};


class Conv3dIm2colMmt4dOp
    : public pir::Op<Conv3dIm2colMmt4dOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.conv3d_im2col_mmt4d"; }

    static constexpr uint32_t attributes_num = 13;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &               builder,   // NOLINT
                      pir::OperationArgument &     argument,  // NOLINT
                      pir::Value                   input,
                      pir::Value                   packed_weight,
                      pir::Value                   bias,
                      pir::Value                   min,
                      pir::Value                   max,
                      pir::Value                   pad,
                      const std::vector<int64_t> & output_shape,
                      int64_t                      mb,
                      int64_t                      nb,
                      int64_t                      kb,
                      int64_t                      epilogue,
                      const std::string &          data_format,
                      const std::vector<int64_t> & strides,
                      const std::vector<int64_t> & paddings,
                      const std::vector<int64_t> & dilations,
                      const std::vector<int64_t> & kernel_size,
                      int64_t                      group,
                      bool                         perm_inner,
                      pir::Value                   scale     = {},
                      pir::Value                   col_sum   = {},
                      pir::Value                   out_zp    = {},
                      const std::string &          precision = "float",
                      pir::Type                    output_dtype = {});

    int64_t                mb() const;
    int64_t                nb() const;
    int64_t                kb() const;
    int64_t                epilogue() const;
    std::string            data_format() const;
    std::vector<int64_t>   strides() const;
    std::vector<int64_t>   paddings() const;
    std::vector<int64_t>   dilations() const;
    std::vector<int64_t>   kernel_size() const;
    int64_t                group() const;
    bool                   perm_inner() const;
    int64_t                output_channels() const;

    pir::Value scale() const { return operand_source(6); }

    pir::Value col_sum() const { return operand_source(7); }

    pir::Value out_zp() const { return operand_source(8); }

    std::string precision() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Transposed convolution over NHWC features. IOHW weights are packed per group
// and tap; each tile owns an output rectangle. Operands: input, packed_weight,
// optional f32 bias, optional f32 min/max, then optional quantized scale,
// correction and input/output zero points. Float overlap uses f32 state; native
// i8 uses i32 col/state and one final scale/normalized-bias/requantization.
class Conv2dTransposeMmt4dOp
    : public pir::Op<Conv2dTransposeMmt4dOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);
    static const char * name() { return "pd_op.conv2d_transpose_mmt4d"; }
    static constexpr uint32_t attributes_num = 13;
    static const char * attributes_name[attributes_num];
    static void Build(pir::Builder & builder, pir::OperationArgument & argument,
                      pir::Value input, pir::Value packed_weight, pir::Value bias,
                      pir::Value min, pir::Value max, const std::vector<int64_t> & output_shape,
                      int64_t mb, int64_t nb, int64_t kb, bool perm_inner,
                      const std::vector<int64_t> & strides, const std::vector<int64_t> & paddings,
                      const std::vector<int64_t> & dilations, const std::vector<int64_t> & kernel_size,
                      int64_t group, const std::string & matrix_kernel, bool pack_pad_row,
                      pir::Value scale = {}, pir::Value correction = {}, pir::Value input_zp = {}, pir::Value output_zp = {},
                      pir::Type output_dtype = {});
    static constexpr uint32_t kScale = 5, kCorrection = 6, kInputZp = 7, kOutputZp = 8;
    bool quantized() const;
    std::string matrix_kernel() const;
    bool pack_pad_row() const;
    int64_t mb() const;
    int64_t nb() const;
    int64_t kb() const;
    bool perm_inner() const;
    std::string data_format() const;
    std::vector<int64_t> strides() const;
    std::vector<int64_t> paddings() const;
    std::vector<int64_t> dilations() const;
    std::vector<int64_t> kernel_size() const;
    int64_t group() const;
    int64_t output_channels() const;
    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// IOHW -> [G, KH*KW, ceil(OCg/nb), ceil(ICg/kb), nb, kb], or
// [G, KH*KW, nc, kc, kb, nb] when perm_inner. No tap crosses an N block.
class Conv2dTransposeMmt4dPackWeightOp
    : public pir::Op<Conv2dTransposeMmt4dPackWeightOp, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;
    static const char * name() { return "pd_op.conv2d_transpose_mmt4d_pack_weight"; }
    static constexpr uint32_t attributes_num = 4;
    static const char * attributes_name[attributes_num];
    static void Build(pir::Builder & builder, pir::OperationArgument & argument,
                      pir::Value weight, int64_t nb, int64_t kb, bool perm_inner, int64_t group);
    int64_t nb() const;
    int64_t kb() const;
    bool perm_inner() const;
    int64_t group() const;
    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Polyphase (subpixel) 1D floating transposed convolution over NWC features.
// Input grid windows are contracted over K = ceil(kw/sw)*ICg into N = sw*OCg
// output phases and scattered directly into disjoint output cells without
// col2im overlap accumulation. Operands: input, packed_weight, optional f32
// bias, optional f32 min/max.
class Conv1dTransposeSubpixelMmt4dOp
    : public pir::Op<Conv1dTransposeSubpixelMmt4dOp, InferMetaInterface, pir::InferSymbolicShapeInterface,
                     AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);
    static const char * name() { return "pd_op.conv1d_transpose_subpixel_mmt4d"; }
    static constexpr uint32_t attributes_num = 13;
    static const char * attributes_name[attributes_num];
    static void Build(pir::Builder & builder, pir::OperationArgument & argument,
                      pir::Value input, pir::Value packed_weight, pir::Value bias,
                      pir::Value min, pir::Value max, const std::vector<int64_t> & output_shape,
                      int64_t mb, int64_t nb, int64_t kb, bool perm_inner,
                      const std::vector<int64_t> & strides, const std::vector<int64_t> & paddings,
                      const std::vector<int64_t> & dilations, const std::vector<int64_t> & kernel_size,
                      int64_t group, const std::string & matrix_kernel, bool pack_pad_row);
    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// IOW -> [G, ceil(sw*OCg/nb), ceil(ceil(kw/sw)*ICg/kb), nb, kb]
// (or [..., kb, nb] when perm_inner) for polyphase subpixel 1D ConvTranspose.
class Conv1dTransposeSubpixelPackWeightOp
    : public pir::Op<Conv1dTransposeSubpixelPackWeightOp, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;
    static const char * name() { return "pd_op.conv1d_transpose_subpixel_pack_weight"; }
    static constexpr uint32_t attributes_num = 5;
    static const char * attributes_name[attributes_num];
    static void Build(pir::Builder & builder, pir::OperationArgument & argument,
                      pir::Value weight, int64_t nb, int64_t kb, bool perm_inner, int64_t group,
                      const std::vector<int64_t> & strides);
    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Polyphase (subpixel) 2D floating transposed convolution over NHWC features.
// Input grid windows are contracted over K = ceil(kh/sh)*ceil(kw/sw)*ICg into
// N = sh*sw*OCg output phases and scattered directly into disjoint output cells
// without col2im overlap accumulation. Operands: input, packed_weight, optional
// f32 bias, optional f32 min/max.
class Conv2dTransposeSubpixelMmt4dOp
    : public pir::Op<Conv2dTransposeSubpixelMmt4dOp, InferMetaInterface, pir::InferSymbolicShapeInterface,
                     AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);
    static const char * name() { return "pd_op.conv2d_transpose_subpixel_mmt4d"; }
    static constexpr uint32_t attributes_num = 13;
    static const char * attributes_name[attributes_num];
    static void Build(pir::Builder & builder, pir::OperationArgument & argument,
                      pir::Value input, pir::Value packed_weight, pir::Value bias,
                      pir::Value min, pir::Value max, const std::vector<int64_t> & output_shape,
                      int64_t mb, int64_t nb, int64_t kb, bool perm_inner,
                      const std::vector<int64_t> & strides, const std::vector<int64_t> & paddings,
                      const std::vector<int64_t> & dilations, const std::vector<int64_t> & kernel_size,
                      int64_t group, const std::string & matrix_kernel, bool pack_pad_row);
    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// IOHW -> [G, ceil(sh*sw*OCg/nb), ceil(ceil(kh/sh)*ceil(kw/sw)*ICg/kb), nb, kb]
// (or [..., kb, nb] when perm_inner) for polyphase subpixel 2D ConvTranspose.
class Conv2dTransposeSubpixelPackWeightOp
    : public pir::Op<Conv2dTransposeSubpixelPackWeightOp, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;
    static const char * name() { return "pd_op.conv2d_transpose_subpixel_pack_weight"; }
    static constexpr uint32_t attributes_num = 5;
    static const char * attributes_name[attributes_num];
    static void Build(pir::Builder & builder, pir::OperationArgument & argument,
                      pir::Value weight, int64_t nb, int64_t kb, bool perm_inner, int64_t group,
                      const std::vector<int64_t> & strides);
    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

class Conv1dTransposeMmt4dOp
    : public pir::Op<Conv1dTransposeMmt4dOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);
    static const char * name() { return "pd_op.conv1d_transpose_mmt4d"; }
    static constexpr uint32_t attributes_num = 13;
    static const char * attributes_name[attributes_num];
    static void Build(pir::Builder & builder, pir::OperationArgument & argument,
                      pir::Value input, pir::Value packed_weight, pir::Value bias,
                      pir::Value min, pir::Value max, const std::vector<int64_t> & output_shape,
                      int64_t mb, int64_t nb, int64_t kb, bool perm_inner,
                      const std::vector<int64_t> & strides, const std::vector<int64_t> & paddings,
                      const std::vector<int64_t> & dilations, const std::vector<int64_t> & kernel_size,
                      int64_t group, const std::string & matrix_kernel, bool pack_pad_row,
                      pir::Value scale = {}, pir::Value correction = {}, pir::Value input_zp = {}, pir::Value output_zp = {},
                      pir::Type output_dtype = {});
    static constexpr uint32_t kScale = 5, kCorrection = 6, kInputZp = 7, kOutputZp = 8;
    bool quantized() const;
    std::string matrix_kernel() const;
    bool pack_pad_row() const;
    int64_t mb() const;
    int64_t nb() const;
    int64_t kb() const;
    bool perm_inner() const;
    std::string data_format() const;
    std::vector<int64_t> strides() const;
    std::vector<int64_t> paddings() const;
    std::vector<int64_t> dilations() const;
    std::vector<int64_t> kernel_size() const;
    int64_t group() const;
    int64_t output_channels() const;
    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// IOHW -> [G, KH*KW, ceil(OCg/nb), ceil(ICg/kb), nb, kb], or
// [G, KH*KW, nc, kc, kb, nb] when perm_inner. No tap crosses an N block.
class Conv1dTransposeMmt4dPackWeightOp
    : public pir::Op<Conv1dTransposeMmt4dPackWeightOp, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;
    static const char * name() { return "pd_op.conv1d_transpose_mmt4d_pack_weight"; }
    static constexpr uint32_t attributes_num = 4;
    static const char * attributes_name[attributes_num];
    static void Build(pir::Builder & builder, pir::OperationArgument & argument,
                      pir::Value weight, int64_t nb, int64_t kb, bool perm_inner, int64_t group);
    int64_t nb() const;
    int64_t kb() const;
    bool perm_inner() const;
    int64_t group() const;
    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

class Conv3dTransposeMmt4dOp
    : public pir::Op<Conv3dTransposeMmt4dOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);
    static const char * name() { return "pd_op.conv3d_transpose_mmt4d"; }
    static constexpr uint32_t attributes_num = 13;
    static const char * attributes_name[attributes_num];
    static void Build(pir::Builder & builder, pir::OperationArgument & argument,
                      pir::Value input, pir::Value packed_weight, pir::Value bias,
                      pir::Value min, pir::Value max, const std::vector<int64_t> & output_shape,
                      int64_t mb, int64_t nb, int64_t kb, bool perm_inner,
                      const std::vector<int64_t> & strides, const std::vector<int64_t> & paddings,
                      const std::vector<int64_t> & dilations, const std::vector<int64_t> & kernel_size,
                      int64_t group, const std::string & matrix_kernel, bool pack_pad_row,
                      pir::Value scale = {}, pir::Value correction = {}, pir::Value input_zp = {}, pir::Value output_zp = {},
                      pir::Type output_dtype = {});
    static constexpr uint32_t kScale = 5, kCorrection = 6, kInputZp = 7, kOutputZp = 8;
    bool quantized() const;
    std::string matrix_kernel() const;
    bool pack_pad_row() const;
    int64_t mb() const;
    int64_t nb() const;
    int64_t kb() const;
    bool perm_inner() const;
    std::string data_format() const;
    std::vector<int64_t> strides() const;
    std::vector<int64_t> paddings() const;
    std::vector<int64_t> dilations() const;
    std::vector<int64_t> kernel_size() const;
    int64_t group() const;
    int64_t output_channels() const;
    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// IOHW -> [G, KH*KW, ceil(OCg/nb), ceil(ICg/kb), nb, kb], or
// [G, KH*KW, nc, kc, kb, nb] when perm_inner. No tap crosses an N block.
class Conv3dTransposeMmt4dPackWeightOp
    : public pir::Op<Conv3dTransposeMmt4dPackWeightOp, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;
    static const char * name() { return "pd_op.conv3d_transpose_mmt4d_pack_weight"; }
    static constexpr uint32_t attributes_num = 4;
    static const char * attributes_name[attributes_num];
    static void Build(pir::Builder & builder, pir::OperationArgument & argument,
                      pir::Value weight, int64_t nb, int64_t kb, bool perm_inner, int64_t group);
    int64_t nb() const;
    int64_t kb() const;
    bool perm_inner() const;
    int64_t group() const;
    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Expanded im2col + mmt4d algorithm op for int8 NHWC convs whose reduction
// domain has been zero-extended to the target-selected fused-pack shape.
//
// This op consumes the output of `pd_op.permute_expand_single_axis`: the
// activation is already PERMUTED to NHWC, spatially PADDED and channel-aligned
// to 4 with the input zero point. Two consequences make this op's contract
// different from Conv2dIm2colMmt4dOp:
//
//   * `paddings` is always zero (the padding lives in the producer) and is
//     carried only so the lowering can assert exactly that;
//   * `kernel_size` is the EXPANDED `[kh, kw_expand]` pair, because the fused
//     pack's reduction domain is kh * kw_expand * channel_align. On the
//     zero-padded producer the ordinary output-size formula over the expanded
//     kernel reproduces the true conv output, which is what makes the
//     schedule's geometry derivation hold.
//
// The lowering emits `spe_im2col_pack_2d` + `spe_mmt4d_quantize`. That fused
// pack writes a whole aligned output row per call, so the schedule may split
// only the batch and the H axis -- never W, C or K. It is a separate op from
// Conv2dIm2colMmt4dOp precisely because that narrower schedule is part of this
// algorithm's contract, not an attribute of the general one.
//
// Operand layout mirrors Conv2dIm2colMmt4dOp:
// (input, packed_weight, bias, min, max, pad, scale, col_sum, out_zp).
class Conv2dExpandIm2colMmt4dOp
    : public pir::Op<Conv2dExpandIm2colMmt4dOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.conv2d_expand_im2col_mmt4d"; }

    static constexpr uint32_t attributes_num = 11;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &               builder,   // NOLINT
                      pir::OperationArgument &     argument,  // NOLINT
                      pir::Value                   input,
                      pir::Value                   packed_weight,
                      pir::Value                   bias,
                      pir::Value                   min,
                      pir::Value                   max,
                      pir::Value                   pad,
                      const std::vector<int64_t> & output_shape,
                      int64_t                      mb,
                      int64_t                      nb,
                      int64_t                      kb,
                      int64_t                      epilogue,
                      const std::string &          data_format,
                      const std::vector<int64_t> & strides,
                      const std::vector<int64_t> & paddings,
                      const std::vector<int64_t> & dilations,
                      const std::vector<int64_t> & kernel_size,
                      pir::Value                   scale     = {},
                      pir::Value                   col_sum   = {},
                      pir::Value                   out_zp    = {},
                      const std::string &          precision = "float");

    int64_t              mb() const;
    int64_t              nb() const;
    int64_t              kb() const;
    int64_t              epilogue() const;
    std::string          data_format() const;
    std::vector<int64_t> strides() const;
    std::vector<int64_t> paddings() const;
    std::vector<int64_t> dilations() const;
    std::vector<int64_t> kernel_size() const;
    int64_t              output_channels() const;

    pir::Value scale() const { return operand_source(6); }

    pir::Value col_sum() const { return operand_source(7); }

    pir::Value out_zp() const { return operand_source(8); }

    std::string precision() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Direct Conv algorithms keep spatial taps outside the IC/group reduction.
// Packed weights are [G,NC,KC,KW,NB,KB] for 1D and
// [G,NC,KC,KH,KW,NB,KB] for 2D, with KC=ceil(IC/group/KB).
// Target capabilities select the registered block and output/epilogue tuple:
// K1 INT8 uses m8n16k8; K3 INT8 uses m16n32k16, FP16 uses m16n32k8.
// Operand layout: (input, packed_weight, bias, min, max, pad, scale, col_sum, out_zp).
// The pad operand supplies an aligned-channel fill row or a rank-zero activation
// zero point for Default INT8 Direct with DEQUANT. DEQUANT has no out_zp.
// Direct1D retains rank-three activations even when its native dispatch reuses
// a 1xKW Direct2D kernel. See target_capabilities for the exact support list.
class Conv1dDirectOp
    : public pir::Op<Conv1dDirectOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.conv1d_direct"; }

    static constexpr uint32_t attributes_num = 12;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &               builder,   // NOLINT
                      pir::OperationArgument &     argument,  // NOLINT
                      pir::Value                   input,
                      pir::Value                   packed_weight,
                      pir::Value                   bias,
                      pir::Value                   min,
                      pir::Value                   max,
                      pir::Value                   pad,
                      const std::vector<int64_t> & output_shape,
                      int64_t                      mb,
                      int64_t                      nb,
                      int64_t                      kb,
                      int64_t                      epilogue,
                      const std::string &          data_format,
                      const std::vector<int64_t> & strides,
                      const std::vector<int64_t> & paddings,
                      const std::vector<int64_t> & dilations,
                      const std::vector<int64_t> & kernel_size,
                      int64_t                      group,
                      pir::Value                   scale     = {},
                      pir::Value                   col_sum   = {},
                      pir::Value                   out_zp    = {},
                      const std::string &          precision = "float",
                      pir::Type                    output_dtype = {});

    int64_t                mb() const;
    int64_t                nb() const;
    int64_t                kb() const;
    int64_t                epilogue() const;
    std::string            data_format() const;
    std::vector<int64_t>   strides() const;
    std::vector<int64_t>   paddings() const;
    std::vector<int64_t>   dilations() const;
    std::vector<int64_t>   kernel_size() const;
    // Number of conv groups; the group is a PROBLEM PARTITION, not a loop axis
    // -- see the pack-weight op below and doc/tile_compiler/op_strategy.md.
    int64_t                group() const;
    int64_t                output_channels() const;

    pir::Value scale() const { return operand_source(6); }

    pir::Value col_sum() const { return operand_source(7); }

    pir::Value out_zp() const { return operand_source(8); }

    std::string precision() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

class Conv2dDirectOp
    : public pir::Op<Conv2dDirectOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.conv2d_direct"; }

    static constexpr uint32_t attributes_num = 12;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &               builder,   // NOLINT
                      pir::OperationArgument &     argument,  // NOLINT
                      pir::Value                   input,
                      pir::Value                   packed_weight,
                      pir::Value                   bias,
                      pir::Value                   min,
                      pir::Value                   max,
                      pir::Value                   pad,
                      const std::vector<int64_t> & output_shape,
                      int64_t                      mb,
                      int64_t                      nb,
                      int64_t                      kb,
                      int64_t                      epilogue,
                      const std::string &          data_format,
                      const std::vector<int64_t> & strides,
                      const std::vector<int64_t> & paddings,
                      const std::vector<int64_t> & dilations,
                      const std::vector<int64_t> & kernel_size,
                      int64_t                      group,
                      pir::Value                   scale     = {},
                      pir::Value                   col_sum   = {},
                      pir::Value                   out_zp    = {},
                      const std::string &          precision = "float",
                      pir::Type                    output_dtype = {});

    int64_t                mb() const;
    int64_t                nb() const;
    int64_t                kb() const;
    int64_t                epilogue() const;
    std::string            data_format() const;
    std::vector<int64_t>   strides() const;
    std::vector<int64_t>   paddings() const;
    std::vector<int64_t>   dilations() const;
    std::vector<int64_t>   kernel_size() const;
    // Number of conv groups; the group is a PROBLEM PARTITION, not a loop axis
    // -- see the pack-weight op below and doc/tile_compiler/op_strategy.md.
    int64_t                group() const;
    int64_t                output_channels() const;

    pir::Value scale() const { return operand_source(6); }

    pir::Value col_sum() const { return operand_source(7); }

    pir::Value out_zp() const { return operand_source(8); }

    std::string precision() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Depthwise conv2d algorithm op. Unlike the im2col+mmt4d family, depthwise
// conv does not mix channels (group == C_in == C_out), so it has no mmt4d
// blocking and no [nc,kc,nb,kb] weight repacking — the weight is only
// transposed from [IC,KH,KW] to the blocked [NC,KH,KW,NB] layout by
// Conv2dDwPackWeightOp. `mb` is
// the output-W block and `nb` the channel block the lowering tiles over.
// Operand layout: (input, weight, bias, min, max, pad, scale, col_sum, out_zp) — see
// Conv2dIm2colMmt4dOp for the pad fill-value slot semantics.
class Conv2dDwOp : public pir::Op<Conv2dDwOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.conv2d_dw"; }

    static constexpr uint32_t attributes_num = 10;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &               builder,   // NOLINT
                      pir::OperationArgument &     argument,  // NOLINT
                      pir::Value                   input,
                      pir::Value                   weight,
                      pir::Value                   bias,
                      pir::Value                   min,
                      pir::Value                   max,
                      pir::Value                   pad,
                      const std::vector<int64_t> & output_shape,
                      int64_t                      mb,
                      int64_t                      nb,
                      const std::string &          data_format,
                      const std::vector<int64_t> & strides,
                      const std::vector<int64_t> & paddings,
                      const std::vector<int64_t> & dilations,
                      const std::vector<int64_t> & kernel_size,
                      int64_t                      epilogue,
                      pir::Value                   scale     = {},
                      pir::Value                   col_sum   = {},
                      pir::Value                   out_zp    = {},
                      const std::string &          precision = "float");

    int64_t                mb() const;
    int64_t                nb() const;
    std::string            data_format() const;
    std::vector<int64_t>   strides() const;
    std::vector<int64_t>   paddings() const;
    std::vector<int64_t>   dilations() const;
    std::vector<int64_t>   kernel_size() const;
    int64_t                epilogue() const;
    int64_t                output_channels() const;

    pir::Value scale() const { return operand_source(6); }

    pir::Value col_sum() const { return operand_source(7); }

    pir::Value out_zp() const { return operand_source(8); }

    std::string precision() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Transpose a depthwise conv weight from [IC, KH, KW] to the blocked
// [NC, KH, KW, NB] layout (NC = ceil(IC/NB)) spe_conv2d_dw_nc consumes. Pure
// data movement, no cross-channel reduction: each NC block is a contiguous
// [KH, KW, NB] plane, so the conv body stages it with a plain spe_memcpy.
class Conv2dDwPackWeightOp
    : public pir::Op<Conv2dDwPackWeightOp, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;

    static const char * name() { return "pd_op.conv2d_dw_pack_weight"; }

    static constexpr uint32_t attributes_num = 1;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &           builder,   // NOLINT
                      pir::OperationArgument & argument,  // NOLINT
                      pir::Value               weight,
                      int64_t                  nb);

    int64_t nb() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Grouped depthwise conv2d algorithm op (group == C_in, C_out == C_in * M,
// M in {2, 4}, weight.shape[1] == 1). Unlike Conv2dDwOp, each input channel
// drives M output channels; packed weight is [NC, KH, KW, M, NB] with
// NC = ceil(C_in / NB). Deliberately omits the `group` attribute (mirroring
// Conv2dDwOp) so TCM residency and channel blocking follow the packed NC blocks.
// Operand layout: (input, packed_weight, bias, min, max, pad, scale, col_sum, out_zp).
class Conv2dGdwOp
    : public pir::Op<Conv2dGdwOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.conv2d_gdw"; }

    static constexpr uint32_t attributes_num = 11;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &               builder,   // NOLINT
                      pir::OperationArgument &     argument,  // NOLINT
                      pir::Value                   input,
                      pir::Value                   weight,
                      pir::Value                   bias,
                      pir::Value                   min,
                      pir::Value                   max,
                      pir::Value                   pad,
                      const std::vector<int64_t> & output_shape,
                      int64_t                      mb,
                      int64_t                      nb,
                      int64_t                      multiplier,
                      const std::string &          data_format,
                      const std::vector<int64_t> & strides,
                      const std::vector<int64_t> & paddings,
                      const std::vector<int64_t> & dilations,
                      const std::vector<int64_t> & kernel_size,
                      int64_t                      epilogue,
                      pir::Value                   scale     = {},
                      pir::Value                   col_sum   = {},
                      pir::Value                   out_zp    = {},
                      const std::string &          precision = "float");

    int64_t              mb() const;
    int64_t              nb() const;
    int64_t              multiplier() const;
    std::string          data_format() const;
    std::vector<int64_t> strides() const;
    std::vector<int64_t> paddings() const;
    std::vector<int64_t> dilations() const;
    std::vector<int64_t> kernel_size() const;
    int64_t              epilogue() const;
    int64_t              output_channels() const;

    pir::Value scale() const { return operand_source(6); }

    pir::Value col_sum() const { return operand_source(7); }

    pir::Value out_zp() const { return operand_source(8); }

    std::string precision() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Pack a grouped depthwise conv weight from [C_out, 1, KH, KW] (2D) or
// [C_out, 1, KW] (1D) into [NC, KH, KW, multiplier, NB] where
// C_in = C_out / multiplier and NC = ceil(C_in / NB).
class Conv2dGdwPackWeightOp
    : public pir::Op<Conv2dGdwPackWeightOp, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;

    static const char * name() { return "pd_op.conv2d_gdw_pack_weight"; }

    static constexpr uint32_t attributes_num = 2;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &           builder,   // NOLINT
                      pir::OperationArgument & argument,  // NOLINT
                      pir::Value               weight,
                      int64_t                  nb,
                      int64_t                  multiplier);

    int64_t nb() const;
    int64_t multiplier() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Window average pooling, selected directly at import. Stage2 adds `mb`
// (output-W tile), `nb` (channel tile), and immutable padding to the same type. `count_include_pad` (0/1) picks the avg divisor:
// include-pad divides by kh*kw, exclude-pad by the per-position valid tap
// count. `ceil_mode` and `padding_algorithm` remain semantic attributes so
// native execution can refresh geometry when any activation extent changes.
// Operand layout: (input, pad, input_scale, input_zp, out_scale, out_zp).
// Quantization operands are empty for float. Import leaves pad empty; Stage2
// prepares it when C is known. Pad may remain empty for symbolic C;
// row-table kernels use validity masks, and runtime-tap kernels use workspace.
class Pool2DAvgOp : public pir::Op<Pool2DAvgOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.pool2d_avg"; }

    static constexpr uint32_t attributes_num = 11;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &               builder,   // NOLINT
                      pir::OperationArgument &     argument,  // NOLINT
                      pir::Value                   input,
                      pir::Value                   pad,
                      const std::vector<int64_t> & output_shape,
                      int64_t                      mb,
                      int64_t                      nb,
                      const std::vector<int64_t> & kernel_size,
                      const std::vector<int64_t> & strides,
                      const std::vector<int64_t> & paddings,
                      const std::string &          data_format,
                      const std::vector<int64_t> & dilations,
                      int64_t                      count_include_pad,
                      int64_t                      ceil_mode,
                      pir::Value                   input_scale = {},
                      pir::Value                   input_zp    = {},
                      pir::Value                   out_scale   = {},
                      pir::Value                   out_zp      = {},
                      const std::string &          precision   = "float",
                      const std::string &          padding_algorithm = "EXPLICIT");

    int64_t                mb() const;
    int64_t                nb() const;
    std::string            precision() const;
    std::vector<int64_t>   kernel_size() const;
    std::vector<int64_t>   strides() const;
    std::vector<int64_t>   paddings() const;
    std::string            data_format() const;
    std::vector<int64_t>   dilations() const;
    int64_t                count_include_pad() const;
    std::string            padding_algorithm() const;
    int64_t                ceil_mode() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Window max pooling, selected directly at import. `dilations` widens the tap
// footprint ((kh-1)*dh+1); shape inference preserves ceil and padding policy.
// Operand layout matches Pool2DAvgOp; int8 max padding is the lowest i8 value.
class Pool2DMaxOp : public pir::Op<Pool2DMaxOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.pool2d_max"; }

    static constexpr uint32_t attributes_num = 10;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &               builder,   // NOLINT
                      pir::OperationArgument &     argument,  // NOLINT
                      pir::Value                   input,
                      pir::Value                   pad,
                      const std::vector<int64_t> & output_shape,
                      int64_t                      mb,
                      int64_t                      nb,
                      const std::vector<int64_t> & kernel_size,
                      const std::vector<int64_t> & strides,
                      const std::vector<int64_t> & paddings,
                      const std::string &          data_format,
                      const std::vector<int64_t> & dilations,
                      int64_t                      ceil_mode,
                      pir::Value                   input_scale = {},
                      pir::Value                   input_zp    = {},
                      pir::Value                   out_scale   = {},
                      pir::Value                   out_zp      = {},
                      const std::string &          precision   = "float",
                      const std::string &          padding_algorithm = "EXPLICIT");

    int64_t                mb() const;
    int64_t                nb() const;
    std::string            precision() const;
    std::vector<int64_t>   kernel_size() const;
    std::vector<int64_t>   strides() const;
    std::vector<int64_t>   paddings() const;
    std::string            data_format() const;
    std::vector<int64_t>   dilations() const;
    int64_t                ceil_mode() const;
    std::string            padding_algorithm() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Rank-specific local Pool operators share the six-slot window schema.
class Pool1DAvgOp : public pir::Op<Pool1DAvgOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.pool1d_avg"; }

    static constexpr uint32_t attributes_num = 11;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &               builder,   // NOLINT
                      pir::OperationArgument &     argument,  // NOLINT
                      pir::Value                   input,
                      pir::Value                   pad,
                      const std::vector<int64_t> & output_shape,
                      int64_t                      mb,
                      int64_t                      nb,
                      const std::vector<int64_t> & kernel_size,
                      const std::vector<int64_t> & strides,
                      const std::vector<int64_t> & paddings,
                      const std::string &          data_format,
                      const std::vector<int64_t> & dilations,
                      int64_t                      count_include_pad,
                      int64_t                      ceil_mode,
                      pir::Value                   input_scale = {},
                      pir::Value                   input_zp    = {},
                      pir::Value                   out_scale   = {},
                      pir::Value                   out_zp      = {},
                      const std::string &          precision   = "float",
                      const std::string &          padding_algorithm = "EXPLICIT");

    int64_t                mb() const;
    int64_t                nb() const;
    std::string            precision() const;
    std::vector<int64_t>   kernel_size() const;
    std::vector<int64_t>   strides() const;
    std::vector<int64_t>   paddings() const;
    std::string            data_format() const;
    std::vector<int64_t>   dilations() const;
    int64_t                count_include_pad() const;
    std::string            padding_algorithm() const;
    int64_t                ceil_mode() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};


class Pool1DMaxOp : public pir::Op<Pool1DMaxOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.pool1d_max"; }

    static constexpr uint32_t attributes_num = 10;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &               builder,   // NOLINT
                      pir::OperationArgument &     argument,  // NOLINT
                      pir::Value                   input,
                      pir::Value                   pad,
                      const std::vector<int64_t> & output_shape,
                      int64_t                      mb,
                      int64_t                      nb,
                      const std::vector<int64_t> & kernel_size,
                      const std::vector<int64_t> & strides,
                      const std::vector<int64_t> & paddings,
                      const std::string &          data_format,
                      const std::vector<int64_t> & dilations,
                      int64_t                      ceil_mode,
                      pir::Value                   input_scale = {},
                      pir::Value                   input_zp    = {},
                      pir::Value                   out_scale   = {},
                      pir::Value                   out_zp      = {},
                      const std::string &          precision   = "float",
                      const std::string &          padding_algorithm = "EXPLICIT");

    int64_t                mb() const;
    int64_t                nb() const;
    std::string            precision() const;
    std::vector<int64_t>   kernel_size() const;
    std::vector<int64_t>   strides() const;
    std::vector<int64_t>   paddings() const;
    std::string            data_format() const;
    std::vector<int64_t>   dilations() const;
    int64_t                ceil_mode() const;
    std::string            padding_algorithm() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};


class Pool3DAvgOp : public pir::Op<Pool3DAvgOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.pool3d_avg"; }

    static constexpr uint32_t attributes_num = 11;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &               builder,   // NOLINT
                      pir::OperationArgument &     argument,  // NOLINT
                      pir::Value                   input,
                      pir::Value                   pad,
                      const std::vector<int64_t> & output_shape,
                      int64_t                      mb,
                      int64_t                      nb,
                      const std::vector<int64_t> & kernel_size,
                      const std::vector<int64_t> & strides,
                      const std::vector<int64_t> & paddings,
                      const std::string &          data_format,
                      const std::vector<int64_t> & dilations,
                      int64_t                      count_include_pad,
                      int64_t                      ceil_mode,
                      pir::Value                   input_scale = {},
                      pir::Value                   input_zp    = {},
                      pir::Value                   out_scale   = {},
                      pir::Value                   out_zp      = {},
                      const std::string &          precision   = "float",
                      const std::string &          padding_algorithm = "EXPLICIT");

    int64_t                mb() const;
    int64_t                nb() const;
    std::string            precision() const;
    std::vector<int64_t>   kernel_size() const;
    std::vector<int64_t>   strides() const;
    std::vector<int64_t>   paddings() const;
    std::string            data_format() const;
    std::vector<int64_t>   dilations() const;
    int64_t                count_include_pad() const;
    std::string            padding_algorithm() const;
    int64_t                ceil_mode() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};


class Pool3DMaxOp : public pir::Op<Pool3DMaxOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.pool3d_max"; }

    static constexpr uint32_t attributes_num = 10;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &               builder,   // NOLINT
                      pir::OperationArgument &     argument,  // NOLINT
                      pir::Value                   input,
                      pir::Value                   pad,
                      const std::vector<int64_t> & output_shape,
                      int64_t                      mb,
                      int64_t                      nb,
                      const std::vector<int64_t> & kernel_size,
                      const std::vector<int64_t> & strides,
                      const std::vector<int64_t> & paddings,
                      const std::string &          data_format,
                      const std::vector<int64_t> & dilations,
                      int64_t                      ceil_mode,
                      pir::Value                   input_scale = {},
                      pir::Value                   input_zp    = {},
                      pir::Value                   out_scale   = {},
                      pir::Value                   out_zp      = {},
                      const std::string &          precision   = "float",
                      const std::string &          padding_algorithm = "EXPLICIT");

    int64_t                mb() const;
    int64_t                nb() const;
    std::string            precision() const;
    std::vector<int64_t>   kernel_size() const;
    std::vector<int64_t>   strides() const;
    std::vector<int64_t>   paddings() const;
    std::string            data_format() const;
    std::vector<int64_t>   dilations() const;
    int64_t                ceil_mode() const;
    std::string            padding_algorithm() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};


// Global average pooling over the complete spatial product for rank 3/4/5.
// Import selects this type; Stage2 adds the channel tile `nb`. Operand layout
// is (input, input_scale, input_zp, out_scale, out_zp) throughout the pipeline.
class PoolNdGlobalAvgOp : public pir::Op<PoolNdGlobalAvgOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.poolnd_global_avg"; }

    static constexpr uint32_t attributes_num = 3;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &               builder,   // NOLINT
                      pir::OperationArgument &     argument,  // NOLINT
                      pir::Value                   input,
                      const std::vector<int64_t> & output_shape,
                      int64_t                      nb,
                      const std::string &          data_format,
                      pir::Value                   input_scale = {},
                      pir::Value                   input_zp    = {},
                      pir::Value                   out_scale   = {},
                      pir::Value                   out_zp      = {},
                      const std::string &          precision   = "float");

    int64_t                nb() const;
    std::string            precision() const;
    std::string            data_format() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Global max pooling over the complete spatial product for rank 3/4/5.
// The import/Stage2 operand and scheduling contract matches PoolNdGlobalAvgOp.
class PoolNdGlobalMaxOp : public pir::Op<PoolNdGlobalMaxOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.poolnd_global_max"; }

    static constexpr uint32_t attributes_num = 3;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &               builder,   // NOLINT
                      pir::OperationArgument &     argument,  // NOLINT
                      pir::Value                   input,
                      const std::vector<int64_t> & output_shape,
                      int64_t                      nb,
                      const std::string &          data_format,
                      pir::Value                   input_scale = {},
                      pir::Value                   input_zp    = {},
                      pir::Value                   out_scale   = {},
                      pir::Value                   out_zp      = {},
                      const std::string &          precision   = "float");

    int64_t                nb() const;
    std::string            precision() const;
    std::string            data_format() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Pack a conv2d weight [oc,ic,kh,kw] into the mmt4d rhs layout [nc,kc,nb,kb].
class Conv2dMmt4dPackWeightOp
    : public pir::Op<Conv2dMmt4dPackWeightOp, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;

    static const char * name() { return "pd_op.conv2d_mmt4d_pack_weight"; }

    static constexpr uint32_t attributes_num = 6;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &           builder,   // NOLINT
                      pir::OperationArgument & argument,  // NOLINT
                      pir::Value               weight,
                      int64_t                  nb,
                      int64_t                  kb,
                      bool                     perm_inner,
                      int64_t                  ic_expand = 0,
                      int64_t                  kw_expand = 0,
                      int64_t                  group     = 1);

    int64_t nb() const;
    int64_t kb() const;
    bool    perm_inner() const;
    // Zero-extended reduction domain: `ic_expand` input channels and
    // `kw_expand` kernel columns, both held at 0 when the weight needs no
    // expansion (the reduction then uses the weight's own ic/kw). The two are
    // always set together -- see the Build-time check.
    int64_t ic_expand() const;
    int64_t kw_expand() const;
    // Number of conv groups. A grouped conv is `group` INDEPENDENT problems
    // sharing one weight tensor: group g owns output channels
    // [g*ocg, (g+1)*ocg) and reads input channels [g*ic, (g+1)*ic). `ic` here
    // is therefore the PER-GROUP input channel count (the weight's own dim 1)
    // and `nc`/`kc` plus the packed group stride are per group, so the packed
    // shape gains a leading `group` axis.
    int64_t group() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Pack [OC, IC/group, spatial...] into [group, nc, kc, nb, kb], with
// reduction order spatial.../IC. perm_inner swaps the last two axes.
class Conv1dMmt4dPackWeightOp
    : public pir::Op<Conv1dMmt4dPackWeightOp, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;
    static const char * name() { return "pd_op.conv1d_mmt4d_pack_weight"; }
    static constexpr uint32_t attributes_num = 4;
    static const char * attributes_name[attributes_num];
    static void Build(pir::Builder & builder, pir::OperationArgument & argument,
                      pir::Value weight, int64_t nb, int64_t kb, bool perm_inner, int64_t group = 1);
    int64_t nb() const;
    int64_t kb() const;
    bool perm_inner() const;
    int64_t group() const;
    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Pack [OC, IC/group, spatial...] into [group, nc, kc, nb, kb], with
// reduction order spatial.../IC. perm_inner swaps the last two axes.
class Conv3dMmt4dPackWeightOp
    : public pir::Op<Conv3dMmt4dPackWeightOp, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;
    static const char * name() { return "pd_op.conv3d_mmt4d_pack_weight"; }
    static constexpr uint32_t attributes_num = 4;
    static const char * attributes_name[attributes_num];
    static void Build(pir::Builder & builder, pir::OperationArgument & argument,
                      pir::Value weight, int64_t nb, int64_t kb, bool perm_inner, int64_t group = 1);
    int64_t nb() const;
    int64_t kb() const;
    bool perm_inner() const;
    int64_t group() const;
    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Rank-specific external Direct weight preparation keeps KW (and KH in 2D)
// between KC and the inner NB/KB tile, with a leading group dimension.
// Unlike MMT4D packing, spatial taps do not become part of KC.
// Direct1D prepares OIW into [G,NC,KC,KW,NB,KB]; Direct2D prepares
// OIHW into [G,NC,KC,KH,KW,NB,KB].
class Conv1dDirectPackWeightOp
    : public pir::Op<Conv1dDirectPackWeightOp, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;

    static const char * name() { return "pd_op.conv1d_direct_pack_weight"; }

    static constexpr uint32_t attributes_num = 3;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &           builder,   // NOLINT
                      pir::OperationArgument & argument,  // NOLINT
                      pir::Value               weight,
                      int64_t                  nb,
                      int64_t                  kb,
                      int64_t                  group = 1);

    int64_t nb() const;
    int64_t kb() const;
    // See Conv2dMmt4dPackWeightOp::group.
    int64_t group() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

class Conv2dDirectPackWeightOp
    : public pir::Op<Conv2dDirectPackWeightOp, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;

    static const char * name() { return "pd_op.conv2d_direct_pack_weight"; }

    static constexpr uint32_t attributes_num = 3;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &           builder,   // NOLINT
                      pir::OperationArgument & argument,  // NOLINT
                      pir::Value               weight,
                      int64_t                  nb,
                      int64_t                  kb,
                      int64_t                  group = 1);

    int64_t nb() const;
    int64_t kb() const;
    // See Conv2dMmt4dPackWeightOp::group.
    int64_t group() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// mmt4d for matmul with a pre-packed constant rhs [nc,kc,nb,kb].
// Operand layout: (lhs, packed_rhs, bias, min, max, pad, scale, col_sum, out_zp). The `pad` slot is a
// RESERVATION: a 1x1/linear matmul has no spatial window, so the fill value is
// an explicit zero vector covering the rounded K extent; it exists so
// the conv/matmul operand layouts stay uniform for the QDQ zero-point round.
class MatmulMmt4dConstantOp
    : public pir::Op<MatmulMmt4dConstantOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.matmul_mmt4d_constant"; }

    static constexpr uint32_t attributes_num = 8;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &               builder,   // NOLINT
                      pir::OperationArgument &     argument,  // NOLINT
                      pir::Value                   lhs,
                      pir::Value                   packed_rhs,
                      pir::Value                   bias,
                      pir::Value                   min,
                      pir::Value                   max,
                      pir::Value                   pad,
                      const std::vector<int64_t> & output_shape,
                      int64_t                      mb,
                      int64_t                      nb,
                      int64_t                      kb,
                      int64_t                      epilogue,
                      bool                         transB,
                      bool                         perm_inner,
                      pir::Value                   scale     = {},
                      pir::Value                   col_sum   = {},
                      pir::Value                   out_zp    = {},
                      const std::string &          precision = "float",
                      pir::Type                    output_dtype = {},
                      bool                         transA = false);

    int64_t mb() const;
    int64_t nb() const;
    int64_t kb() const;
    int64_t epilogue() const;
    bool    transB() const;
    // Packed-rhs inner-block layout, mirroring Conv2dIm2colMmt4dOp::perm_inner:
    // false -> [nc,kc,nb,kb] (spe_mmt4d), true -> [nc,kc,kb,nb]
    // (spe_mmt4d_transb). Decided by DecideInnerTileMMT4D (kernel availability),
    // independent of `transB`, which describes the ORIGINAL rhs logical layout.
    bool    perm_inner() const;

    pir::Value scale() const { return operand_source(6); }

    pir::Value col_sum() const { return operand_source(7); }

    pir::Value out_zp() const { return operand_source(8); }

    std::string precision() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Existing nine prepared constant-RHS MatMul operands followed by read-only
// residual (exact same shape, no broadcast) and (for INT8) its scale/zp and
// final scale/zp (null for FP16/FP32). Produces an independent SSA output.
class MatmulMmt4dConstantWithBinaryOp
    : public pir::
          Op<MatmulMmt4dConstantWithBinaryOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.matmul_mmt4d_constant_with_binary"; }

    static constexpr uint32_t attributes_num = 9;
    static const char *       attributes_name[attributes_num];
    static constexpr uint32_t kResidual = 9, kResidualScale = 10, kResidualZero = 11;
    static constexpr uint32_t kOutputScale = 12, kOutputZero = 13, kOperandCount = 14;

    static void Build(pir::Builder &                  builder,
                      pir::OperationArgument &        argument,
                      const std::vector<pir::Value> & operands,
                      const pir::AttributeMap &       attributes,
                      pir::Type                       result_type);

    int64_t     mb() const;
    int64_t     nb() const;
    int64_t     kb() const;
    int64_t     epilogue() const;
    bool        transB() const;
    bool        perm_inner() const;
    std::string precision() const;
    std::string binary_type() const;

    pir::Value scale() const { return operand_source(6); }
    pir::Value col_sum() const { return operand_source(7); }
    pir::Value out_zp() const { return operand_source(8); }
    pir::Value residual() const { return operand_source(kResidual); }
    pir::Value residual_scale() const { return operand_source(kResidualScale); }
    pir::Value residual_zero() const { return operand_source(kResidualZero); }
    pir::Value output_scale() const { return operand_source(kOutputScale); }
    pir::Value output_zero() const { return operand_source(kOutputZero); }

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// mmt4d for a matmul whose rhs is a RUNTIME value (attention's QK^T / PV), as
// opposed to MatmulMmt4dConstantOp whose rhs is a pre-packed weight. It carries
// the SAME operand and result contract as pd_op.matmul -- the op exists to mark
// which stage the matmul has reached, not to change what it computes:
//
//   operands: (lhs, rhs, bias, feature_scale, feature_zp, weight_scale,
//              weight_zp, out_scale, out_zp). A real-output INT8 MatMul
//              carries the two input encodings and leaves both output slots empty.
//   result:   the ordinary matmul result, [..., M, N]
//
// The blocking the algorithm will use is decided once, at specialization, and
// carried as attributes so lowering replays it instead of deciding again.
class MatmulMmt4dOp : public pir::Op<MatmulMmt4dOp, InferMetaInterface, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.matmul_mmt4d"; }

    static constexpr uint32_t attributes_num = 8;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &               builder,   // NOLINT
                      pir::OperationArgument &     argument,  // NOLINT
                      pir::Value                   lhs,
                      pir::Value                   rhs,
                      pir::Value                   bias,
                      int64_t                      mb,
                      int64_t                      nb,
                      int64_t                      kb,
                      bool                         transA,
                      bool                         transB,
                      bool                         perm_inner,
                      int64_t                      epilogue,
                      pir::Value                   feature_scale = {},
                      pir::Value                   feature_zp    = {},
                      pir::Value                   weight_scale  = {},
                      pir::Value                   weight_zp     = {},
                      pir::Value                   out_scale     = {},
                      pir::Value                   out_zp        = {},
                      const std::string &          precision     = "float",
                      pir::Type                    output_dtype  = {});

    int64_t mb() const;
    int64_t nb() const;
    int64_t kb() const;
    int64_t epilogue() const;
    bool    transA() const;
    bool    transB() const;
    // Packed-block inner layout the lowering will produce for the runtime rhs:
    // false -> [nc,kc,nb,kb] (spe_mmt4d), true -> [nc,kc,kb,nb]
    // (spe_mmt4d_transb). Decided by DecideInnerTileMMT4D (kernel availability),
    // independent of `transB`, which describes the ORIGINAL rhs layout.
    bool    perm_inner() const;

    std::string precision() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Pack a matmul rhs [k,n] (or [n,k] when transB) into the mmt4d rhs layout:
// [nc,kc,nb,kb] when perm_inner is false, [nc,kc,kb,nb] when it is true.
class MatmulMmt4dPackWeightOp
    : public pir::Op<MatmulMmt4dPackWeightOp, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;

    static const char * name() { return "pd_op.matmul_mmt4d_pack_weight"; }

    static constexpr uint32_t attributes_num = 4;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &           builder,   // NOLINT
                      pir::OperationArgument & argument,  // NOLINT
                      pir::Value               rhs,
                      int64_t                  nb,
                      int64_t                  kb,
                      bool                     transB,
                      bool                     perm_inner);

    int64_t nb() const;
    int64_t kb() const;
    bool    transB() const;
    bool    perm_inner() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Swish activation (pd_op.swish) is a GENERIC pd_op already emitted from
// ops.yaml (see pd_op.h `PD_DEFINE_GENERIC_OP(SwishOp, "swish")`). The frontend
// Swish fusion pass materializes it from the Sigmoid(x) + Mul(x, sigmoid(x))
// pattern; it lowers to spe_unary_2d with spe_unary_op::Swish (alpha == 1).

// Squeeze-and-excitation module fused into a single algorithm op:
//   s  = GlobalAveragePool(x)          // [n,h,w,c] -> [n,1,1,c]
//   h  = Activation0(Conv1x1(s, W0, B0))     //          -> [n,1,1,c0]
//   s2 = Activation1(Conv1x1(h, W1, B1))   //          -> [n,1,1,c1]
//   y  = Mul(s2, x)                    // per-channel scale broadcast over h,w
// Activations independently accept relu/swish/sigmoid, defaulting to swish/sigmoid.
// Operands are [x, W0, B0, W1, B1] with W0 = [c0, c, 1, 1], W1 = [c1, c0, 1, 1]
// (both read as contiguous [out, in] matrices). `c0` / `c1` are the two FC
// output channel counts; `data_format` is always NHWC on the spine path.
class SEModuleOp : public pir::Op<SEModuleOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.se_module"; }

    static constexpr uint32_t attributes_num = 6;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &           builder,   // NOLINT
                      pir::OperationArgument & argument,  // NOLINT
                      pir::Value               input,
                      pir::Value               w0,
                      pir::Value               b0,
                      pir::Value               w1,
                      pir::Value               b1,
                      const std::string &      data_format,
                      int64_t                  c0,
                      int64_t                  c1,
                      pir::Value               feature_scale = pir::Value(),
                      pir::Value               feature_zp    = pir::Value(),
                      pir::Value               gate_scale    = pir::Value(),
                      pir::Value               gate_zp       = pir::Value(),
                      pir::Value               out_scale     = pir::Value(),
                      pir::Value               out_zp        = pir::Value(),
                      const std::string &      precision     = "float",
                      const std::string &      activation0   = "swish",
                      const std::string &      activation1   = "sigmoid");

    std::string data_format() const;
    std::string activation0() const;
    std::string activation1() const;
    int64_t     c0() const;
    int64_t     c1() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Shape- and dtype-preserving bit copy. Constant-fed preparation copies own
// initializer storage in module_init. Runtime output copies materialize
// prepared values into each invocation's caller-owned buffers, using the
// ordinary tile window and physical strides.
class CopyOp : public pir::Op<CopyOp, InferMetaInterface, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.copy"; }

    static constexpr uint32_t      attributes_num  = 0;
    static constexpr const char ** attributes_name = nullptr;

    static void Build(pir::Builder &           builder,   // NOLINT
                      pir::OperationArgument & argument,  // NOLINT
                      pir::Value               input);

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// Single-axis permutation: move input axis `from` to output position `to`,
// leaving every other axis in relative order. This is the canonical
// decomposition step of a general pd_op.transpose. The shared rewrite used by
// the frontend and specialization emits a chain of these, each carrying one
// axis move, so the parallel planner and lowering each see one elementary
// re-layout instead of an arbitrary perm.
//
// Axis semantics (NHWC world): the moved axis is the CHANNEL axis — `from` is
// the channel axis in the INPUT, `to` is the channel axis in the OUTPUT, and
// every other axis is spatial. This single-axis signature is what lets
// RunGroupCluster analyse the op's parallelism (its SpmdParallelInterface
// maps the output tile back through the from<->to correspondence) instead of
// treating a whole transpose as an opaque atomic full-tensor sync.
class PermuteSingleAxisOp
    : public pir::Op<PermuteSingleAxisOp, InferMetaInterface, pir::InferSymbolicShapeInterface, AxisRoleInterface> {
  public:
    using Op::Op;

    static const char * name() { return "pd_op.permute_single_axis"; }

    static constexpr uint32_t attributes_num = 2;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &           builder,   // NOLINT
                      pir::OperationArgument & argument,  // NOLINT
                      pir::Value               input,
                      int64_t                  from,
                      int64_t                  to);

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    int64_t from() const;
    int64_t to() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// NCHW int8 -> padded, channel-aligned NHWC int8, as ONE whole operator
// (pd_op.permute_expand_single_axis). It is the transport that makes an int8
// activation consumable by the IME2 fused im2col pack inside
// pd_op.conv2d_expand_im2col_mmt4d.
//
// One single-axis move (the channel move, `from` -> `to`), then
//     out = [N, H + top + bottom, W + left + right, align_up(C, channel_align)]
// with `paddings` in the OUTPUT (NHWC) layout: [top, left, bottom, right].
// Every padded position -- the out-of-image taps AND the channel lanes the
// alignment adds -- is filled with operand 1's first element (the activation
// zero point).
//
// The `paddings` attribute and the runtime descriptor are two views of one
// fact: the runtime derives pad_h = (out_h - in_h) / 2 and pad_left = pad_h
// from the shapes (see the contrib's contract), and the lowering proves that
// derivation reproduces this attribute before emitting the call. A shape the
// runtime cannot derive is therefore rejected at compile time.
class PermuteExpandSingleAxisOp
    : public pir::Op<PermuteExpandSingleAxisOp, InferMetaInterface, pir::InferSymbolicShapeInterface> {
  public:
    using Op::Op;

    static void InferMeta(::phi::InferMetaContext *) {}
    static std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs);

    static const char * name() { return "pd_op.permute_expand_single_axis"; }

    static constexpr uint32_t attributes_num = 5;
    static const char *       attributes_name[attributes_num];

    static void Build(pir::Builder &           builder,   // NOLINT
                      pir::OperationArgument & argument,  // NOLINT
                      pir::Value               input,
                      pir::Value               fill,
                      int64_t                  from,
                      int64_t                  to,
                      const std::vector<int64_t> & paddings,
                      int64_t                      channel_align,
                      const std::string &          precision);

    int64_t              from() const;
    int64_t              to() const;
    std::vector<int64_t> paddings() const;
    int64_t              channel_align() const;
    std::string          precision() const;

    bool InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context);
};

// --- AxisRoleInterface per-op axis signatures ---------------------------------
// Static-signature ops declare their output-axis roles here. data_format picks
// NCHW vs NHWC; the global pools mark their reduced H/W axes as kReduce; the
// matmul has no layout so its two free axes are both tiled channel axes. The
// per-op signature is declared once on the op type, not copied per instance.

template <>
inline std::vector<AxisRole> OutputRolesImpl<ColScaleOp>(pir::Operation *) {
    return { AxisRole::kChannel };
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<ColSumColScaleHpOp>(pir::Operation *) {
    return { AxisRole::kChannel };
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<Conv2dTransposeMmt4dOp>(pir::Operation *) {
    return { AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kSpatial, AxisRole::kChannel };
}
template <>
inline std::vector<AxisRole> OutputRolesImpl<Conv2dTransposeSubpixelMmt4dOp>(pir::Operation *) {
    return { AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kSpatial, AxisRole::kChannel };
}
template <>
inline std::vector<AxisRole> OutputRolesImpl<Conv1dTransposeSubpixelMmt4dOp>(pir::Operation *) {
    return { AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kChannel };
}
template <>
inline std::vector<AxisRole> OutputRolesImpl<Conv1dTransposeMmt4dOp>(pir::Operation *) {
    return { AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kChannel };
}
template <>
inline std::vector<AxisRole> OutputRolesImpl<Conv3dTransposeMmt4dOp>(pir::Operation *) {
    return { AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kSpatial, AxisRole::kSpatial, AxisRole::kChannel };
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<Conv1dIm2colMmt4dOp>(pir::Operation * op) {
    const auto format = op->dyn_cast<Conv1dIm2colMmt4dOp>().data_format();
    const bool last = format == "NHWC" || format == "NWC" || format == "NDHWC";
    std::vector<AxisRole> roles(3, AxisRole::kSpatial);
    roles[0] = AxisRole::kBatch;
    roles[last ? 2 : 1] = AxisRole::kChannel;
    return roles;
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<Conv3dIm2colMmt4dOp>(pir::Operation * op) {
    const auto format = op->dyn_cast<Conv3dIm2colMmt4dOp>().data_format();
    const bool last = format == "NHWC" || format == "NWC" || format == "NDHWC";
    std::vector<AxisRole> roles(5, AxisRole::kSpatial);
    roles[0] = AxisRole::kBatch;
    roles[last ? 4 : 1] = AxisRole::kChannel;
    return roles;
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<Conv2dIm2colMmt4dOp>(pir::Operation * op) {
    const bool nhwc = op->dyn_cast<Conv2dIm2colMmt4dOp>().data_format() == "NHWC";
    return nhwc ? std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kSpatial, AxisRole::kChannel}
                : std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kChannel, AxisRole::kSpatial, AxisRole::kSpatial};
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<Conv2dIm2colMmt4dWithBinaryOp>(pir::Operation *) {
    return { AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kSpatial, AxisRole::kChannel };
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<Conv2dExpandIm2colMmt4dOp>(pir::Operation * op) {
    const bool nhwc = op->dyn_cast<Conv2dExpandIm2colMmt4dOp>().data_format() == "NHWC";
    return nhwc ? std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kSpatial, AxisRole::kChannel}
                : std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kChannel, AxisRole::kSpatial, AxisRole::kSpatial};
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<Conv1dDirectOp>(pir::Operation * op) {
    const bool nwc = op->dyn_cast<Conv1dDirectOp>().data_format() == "NWC";
    return nwc ? std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kChannel}
               : std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kChannel, AxisRole::kSpatial};
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<Conv2dDirectOp>(pir::Operation * op) {
    const bool nhwc = op->dyn_cast<Conv2dDirectOp>().data_format() == "NHWC";
    return nhwc ? std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kSpatial, AxisRole::kChannel}
                : std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kChannel, AxisRole::kSpatial, AxisRole::kSpatial};
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<Conv2dDwOp>(pir::Operation * op) {
    const bool nhwc = op->dyn_cast<Conv2dDwOp>().data_format() == "NHWC";
    return nhwc ? std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kSpatial, AxisRole::kChannel}
                : std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kChannel, AxisRole::kSpatial, AxisRole::kSpatial};
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<Conv2dGdwOp>(pir::Operation * op) {
    const bool nhwc = op->dyn_cast<Conv2dGdwOp>().data_format() == "NHWC";
    return nhwc ? std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kSpatial, AxisRole::kChannel}
                : std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kChannel, AxisRole::kSpatial, AxisRole::kSpatial};
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<Pool2DAvgOp>(pir::Operation * op) {
    const bool nhwc = op->dyn_cast<Pool2DAvgOp>().data_format() == "NHWC";
    return nhwc ? std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kSpatial, AxisRole::kChannel}
                : std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kChannel, AxisRole::kSpatial, AxisRole::kSpatial};
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<Pool2DMaxOp>(pir::Operation * op) {
    const bool nhwc = op->dyn_cast<Pool2DMaxOp>().data_format() == "NHWC";
    return nhwc ? std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kSpatial, AxisRole::kChannel}
                : std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kChannel, AxisRole::kSpatial, AxisRole::kSpatial};
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<Pool1DAvgOp>(pir::Operation * op) {
    const auto format = op->dyn_cast<Pool1DAvgOp>().data_format();
    const bool last = format == "NWC" || format == "NDHWC";
    std::vector<AxisRole> roles(3, AxisRole::kSpatial);
    roles[0] = AxisRole::kBatch;
    roles[last ? roles.size() - 1 : 1] = AxisRole::kChannel;
    return roles;
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<Pool1DMaxOp>(pir::Operation * op) {
    const auto format = op->dyn_cast<Pool1DMaxOp>().data_format();
    const bool last = format == "NWC" || format == "NDHWC";
    std::vector<AxisRole> roles(3, AxisRole::kSpatial);
    roles[0] = AxisRole::kBatch;
    roles[last ? roles.size() - 1 : 1] = AxisRole::kChannel;
    return roles;
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<Pool3DAvgOp>(pir::Operation * op) {
    const auto format = op->dyn_cast<Pool3DAvgOp>().data_format();
    const bool last = format == "NWC" || format == "NDHWC";
    std::vector<AxisRole> roles(5, AxisRole::kSpatial);
    roles[0] = AxisRole::kBatch;
    roles[last ? roles.size() - 1 : 1] = AxisRole::kChannel;
    return roles;
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<Pool3DMaxOp>(pir::Operation * op) {
    const auto format = op->dyn_cast<Pool3DMaxOp>().data_format();
    const bool last = format == "NWC" || format == "NDHWC";
    std::vector<AxisRole> roles(5, AxisRole::kSpatial);
    roles[0] = AxisRole::kBatch;
    roles[last ? roles.size() - 1 : 1] = AxisRole::kChannel;
    return roles;
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<PoolNdGlobalAvgOp>(pir::Operation * op) {
    const auto type = op->result(0).type().dyn_cast<DenseTensorType>();
    if (!type || type.dims().size() < 3 || type.dims().size() > 5) return {};
    const auto format = op->dyn_cast<PoolNdGlobalAvgOp>().data_format();
    const bool last = format == "NWC" || format == "NHWC" || format == "NDHWC";
    std::vector<AxisRole> roles(type.dims().size(), AxisRole::kReduce);
    roles[0] = AxisRole::kBatch;
    roles[last ? roles.size() - 1 : 1] = AxisRole::kChannel;
    return roles;
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<PoolNdGlobalMaxOp>(pir::Operation * op) {
    const auto type = op->result(0).type().dyn_cast<DenseTensorType>();
    if (!type || type.dims().size() < 3 || type.dims().size() > 5) return {};
    const auto format = op->dyn_cast<PoolNdGlobalMaxOp>().data_format();
    const bool last = format == "NWC" || format == "NHWC" || format == "NDHWC";
    std::vector<AxisRole> roles(type.dims().size(), AxisRole::kReduce);
    roles[0] = AxisRole::kBatch;
    roles[last ? roles.size() - 1 : 1] = AxisRole::kChannel;
    return roles;
}

// Constant-weight projections establish the output feature signature. Runtime
// MatmulMmt4d has no static signature: axis-role analysis inherits its M/N free
// coordinates from the operands, honoring both transpose flags.
template <>
inline std::vector<AxisRole> OutputRolesImpl<MatmulMmt4dConstantOp>(pir::Operation * op) {
    const auto type = op->result(0).type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_NOT_NULL(type, ::common::errors::InvalidArgument("matmul_mmt4d_constant result must be dense"));
    const int64_t rank = static_cast<int64_t>(type.dims().size());
    PADDLE_ENFORCE_GE(rank, 2,
                      ::common::errors::InvalidArgument("matmul_mmt4d_constant result must have at least two axes"));
    std::vector<AxisRole> roles(static_cast<std::size_t>(rank), AxisRole::kBatch);
    roles[static_cast<std::size_t>(rank) - 2] = AxisRole::kSpatial;
    roles[static_cast<std::size_t>(rank) - 1] = AxisRole::kChannel;
    return roles;
}

template <>
inline std::vector<AxisRole> OutputRolesImpl<MatmulMmt4dConstantWithBinaryOp>(pir::Operation * op) {
    const auto type = op->result(0).type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_NOT_NULL(
        type, ::common::errors::InvalidArgument("matmul_mmt4d_constant_with_binary result must be dense"));
    const int64_t rank = static_cast<int64_t>(type.dims().size());
    PADDLE_ENFORCE_GE(
        rank, 2,
        ::common::errors::InvalidArgument("matmul_mmt4d_constant_with_binary result must have at least two axes"));
    std::vector<AxisRole> roles(static_cast<std::size_t>(rank), AxisRole::kBatch);
    roles[static_cast<std::size_t>(rank) - 2] = AxisRole::kSpatial;
    roles[static_cast<std::size_t>(rank) - 1] = AxisRole::kChannel;
    return roles;
}

// SE module scales each channel by a learned factor (GAP -> FC -> Activation0 -> FC ->
// Activation1 -> broadcast mul): it preserves the input's spatial and batch layout,
// so its output-axis roles mirror a conv/pool output (channel last in NHWC).
template <>
inline std::vector<AxisRole> OutputRolesImpl<SEModuleOp>(pir::Operation * op) {
    const bool nhwc = op->dyn_cast<SEModuleOp>().data_format() == "NHWC";
    return nhwc ? std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kSpatial, AxisRole::kSpatial, AxisRole::kChannel}
                : std::vector<AxisRole>{AxisRole::kBatch, AxisRole::kChannel, AxisRole::kSpatial, AxisRole::kSpatial};
}

// PermuteSingleAxis: `to` is where the moved axis lands, and this interface
// can only answer from the operation alone -- it has no operand role map, so it
// cannot know what the MOVED axis meant on the input.
//
// The two callers therefore differ, and deliberately so:
//   * The axis-role analysis pass HAS the operand roles and resolves the true
//     permutation (`PermuteSingleAxisRoles`), which is authoritative.
//   * A caller with no role map (BuildOperationTilePlan) gets this self-
//     contained default: the moved axis is the channel and axis 0 is the batch.
//     That is exact for the NHWC<->NCHW layout transposes this op was built
//     for -- the moved axis IS the channel there -- and is a usable heuristic
//     elsewhere, where the alternative would be no roles at all.
// Returning an empty signature instead would leave the role-less caller with
// nothing to split by, which is what "channel-first operation plan requires
// explicit axis roles" reports.
template <>
inline std::vector<AxisRole> OutputRolesImpl<PermuteSingleAxisOp>(pir::Operation * op) {
    const auto permute = op->dyn_cast<PermuteSingleAxisOp>();
    const auto type    = op->result(0).type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_NOT_NULL(type, ::common::errors::InvalidArgument("permute_single_axis result must be dense"));
    const int64_t rank = static_cast<int64_t>(type.dims().size());
    const int64_t to   = permute.to();
    PADDLE_ENFORCE_EQ(to >= 0 && to < rank, true,
                      ::common::errors::InvalidArgument("permute_single_axis `to` is out of range"));
    std::vector<AxisRole> roles(static_cast<std::size_t>(rank), AxisRole::kSpatial);
    roles[0] = AxisRole::kBatch;
    roles[static_cast<std::size_t>(to)] = AxisRole::kChannel;
    return roles;
}

}  // namespace paddle::dialect

IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::ParallelDispatchOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::ExtractTensorOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::InsertTensorOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::ModuleInitOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dIm2colMmt4dOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv3dIm2colMmt4dOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv1dIm2colMmt4dOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dTransposeMmt4dOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dTransposeSubpixelMmt4dOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv1dTransposeSubpixelMmt4dOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv1dTransposeMmt4dOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv3dTransposeMmt4dOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dTransposeMmt4dPackWeightOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dTransposeSubpixelPackWeightOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv1dTransposeSubpixelPackWeightOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv1dTransposeMmt4dPackWeightOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv3dTransposeMmt4dPackWeightOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dExpandIm2colMmt4dOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv1dDirectOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dDirectOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dDwOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dDwPackWeightOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dGdwOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dGdwPackWeightOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Pool2DAvgOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Pool2DMaxOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::PoolNdGlobalAvgOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::PoolNdGlobalMaxOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dMmt4dPackWeightOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv3dMmt4dPackWeightOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv1dMmt4dPackWeightOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv1dDirectPackWeightOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dDirectPackWeightOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::MatmulMmt4dConstantOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::MatmulMmt4dConstantWithBinaryOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::MatmulMmt4dPackWeightOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::SEModuleOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::CopyOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::MatmulMmt4dOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::PermuteSingleAxisOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::PermuteExpandSingleAxisOp)

IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::ColScaleOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::ColSumOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::ColSumColScaleHpOp)

IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Pool1DAvgOp)

IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Pool1DMaxOp)

IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Pool3DAvgOp)

IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::Pool3DMaxOp)
