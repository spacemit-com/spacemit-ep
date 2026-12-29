// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"

#include <mutex>

#include "paddle/fluid_meta/pir/dialect/operator/ir/control_flow_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/manual_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"

IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::OperatorDialect)

namespace paddle {
namespace dialect {

OperatorDialect::OperatorDialect(::pir::IrContext * context) :
    ::pir::Dialect(name(), context, ::pir::TypeId::get<OperatorDialect>()) {}

void RegisterOperatorDialect() {
    static std::once_flag once;
    std::call_once(once, [] {
        auto * ctx     = ::pir::IrContext::Instance();
        auto * dialect = ctx->GetOrRegisterDialect<OperatorDialect>();
        // The pd_op dialect owns several parametric attributes whose storage
        // must be registered before any generic pd_op Build (e.g. CastOp, whose
        // `dtype` is a DataTypeAttribute) can materialize them. Without this,
        // AttributeManager::get<DataTypeAttribute>() hits an unregistered
        // parametric storage and throws "The input data pointer is null."
        dialect->RegisterAttributes<IntArrayAttribute, DataTypeAttribute, PlaceAttribute, DataLayoutAttribute>();
#define SPACEMIT_REGISTER_PD_OP(ClassName) dialect->RegisterOp<ClassName>();
        SPACEMIT_PD_OP_LIST(SPACEMIT_REGISTER_PD_OP)
#undef SPACEMIT_REGISTER_PD_OP
        dialect->RegisterOp<ExpandOp>();
        dialect->RegisterOp<AssignOut_Op>();
        dialect->RegisterOp<ShapeBroadcastOp>();
        dialect->RegisterOp<WhileOp>();
        dialect->RegisterOp<AssertOp>();
        dialect->RegisterOp<ParallelDispatchOp>();
        dialect->RegisterOp<ExtractTensorOp>();
        dialect->RegisterOp<InsertTensorOp>();
        dialect->RegisterOp<ModuleInitOp>();
        dialect->RegisterOp<ColSumOp>();
        dialect->RegisterOp<ColScaleOp>();
        dialect->RegisterOp<ColSumColScaleHpOp>();
        dialect->RegisterOp<Conv2dIm2colMmt4dOp>();
        dialect->RegisterOp<Conv2dIm2colMmt4dWithBinaryOp>();
        dialect->RegisterOp<Conv3dIm2colMmt4dOp>();
        dialect->RegisterOp<Conv1dIm2colMmt4dOp>();
        dialect->RegisterOp<Conv2dTransposeMmt4dOp>();
        dialect->RegisterOp<Conv1dTransposeMmt4dOp>();
        dialect->RegisterOp<Conv3dTransposeMmt4dOp>();
        dialect->RegisterOp<Conv2dTransposeMmt4dPackWeightOp>();
        dialect->RegisterOp<Conv1dTransposeMmt4dPackWeightOp>();
        dialect->RegisterOp<Conv3dTransposeMmt4dPackWeightOp>();
        dialect->RegisterOp<Conv2dTransposeSubpixelMmt4dOp>();
        dialect->RegisterOp<Conv1dTransposeSubpixelMmt4dOp>();
        dialect->RegisterOp<Conv2dTransposeSubpixelPackWeightOp>();
        dialect->RegisterOp<Conv1dTransposeSubpixelPackWeightOp>();
        dialect->RegisterOp<Conv2dExpandIm2colMmt4dOp>();
        dialect->RegisterOp<Conv1dDirectOp>();
        dialect->RegisterOp<Conv2dDirectOp>();
        dialect->RegisterOp<Conv2dDwOp>();
        dialect->RegisterOp<Conv2dDwPackWeightOp>();
        dialect->RegisterOp<Conv2dGdwOp>();
        dialect->RegisterOp<Conv2dGdwPackWeightOp>();
        dialect->RegisterOp<Pool1DAvgOp>();
        dialect->RegisterOp<Pool1DMaxOp>();
        dialect->RegisterOp<Pool3DAvgOp>();
        dialect->RegisterOp<Pool3DMaxOp>();
        dialect->RegisterOp<Pool2DAvgOp>();
        dialect->RegisterOp<Pool2DMaxOp>();
        dialect->RegisterOp<PoolNdGlobalAvgOp>();
        dialect->RegisterOp<PoolNdGlobalMaxOp>();
        dialect->RegisterOp<Conv2dMmt4dPackWeightOp>();
        dialect->RegisterOp<Conv3dMmt4dPackWeightOp>();
        dialect->RegisterOp<Conv1dMmt4dPackWeightOp>();
        dialect->RegisterOp<Conv1dDirectPackWeightOp>();
        dialect->RegisterOp<Conv2dDirectPackWeightOp>();
        dialect->RegisterOp<MatmulMmt4dConstantOp>();
        dialect->RegisterOp<MatmulMmt4dConstantWithBinaryOp>();
        dialect->RegisterOp<MatmulMmt4dOp>();
        dialect->RegisterOp<MatmulMmt4dPackWeightOp>();
        dialect->RegisterOp<SEModuleOp>();
        dialect->RegisterOp<CopyOp>();
        dialect->RegisterOp<PermuteSingleAxisOp>();
        dialect->RegisterOp<PermuteExpandSingleAxisOp>();
    });
}

void OperatorDialect::PrintAttribute(pir::Attribute attr, std::ostream & os) const {
    if (auto dtype = attr.dyn_cast<DataTypeAttribute>()) {
        os << dtype.data();
    } else if (auto arr = attr.dyn_cast<IntArrayAttribute>()) {
        const auto & data = arr.data().GetData();
        os << "[";
        for (std::size_t i = 0; i < data.size(); ++i) {
            if (i != 0) os << ",";
            os << data[i];
        }
        os << "]";
    } else if (auto place = attr.dyn_cast<PlaceAttribute>()) {
        os << ::phi::AllocationTypeStr(place.data().GetType());
    } else if (auto layout = attr.dyn_cast<DataLayoutAttribute>()) {
        os << layout.data();
    } else {
        PADDLE_THROW(::common::errors::Unimplemented("unknown pd_op attribute in PrintAttribute"));
    }
}

}  // namespace dialect
}  // namespace paddle
