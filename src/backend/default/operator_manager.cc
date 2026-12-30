// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/operator_manager.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/ir_adapter.h"
#include "backend/default/operator_def.h"
#include "core/pointwise_ops.h"
#include <unordered_map>

namespace spacemit::operator_impl {
const SpineTensorInfo & DispatchInputs::SingleOutput() const {
    SPINE_EXPECT(outputs.size() == 1 && item.HasInput(0), "Default dispatch requires one output and data input zero");
    return outputs.front();
}

namespace {
template <auto Create> std::unique_ptr<ComputeDispatch> SingleOutput(const DispatchInputs & args) {
    const auto & output = args.SingleOutput();
    return Create(args.item, args.inputs, output, args.options);
}

// These registrations preserve the first operand's dtype. Other inputs
// (indices, shape vectors or quantization parameters) may have their own types.
template <auto Create> std::unique_ptr<ComputeDispatch> SameTypeOutput(const DispatchInputs & args) {
    const auto & output = args.SingleOutput();
    SPINE_EXPECT(args.inputs.front().dtype == output.dtype, "Default {} requires matching data and result types",
                 args.item.OpType());
    return Create(args.item, args.inputs, output, args.options);
}

template <auto Create> std::unique_ptr<ComputeDispatch> MultipleOutputs(const DispatchInputs & args) {
    return Create(args.item, args.inputs, args.outputs, args.options);
}

// Normalization validates operand slots in its own dispatch.
template <auto Create> std::unique_ptr<ComputeDispatch> Normalization(const DispatchInputs & args) {
    SPINE_EXPECT(args.outputs.size() == 1, "Normalization requires one output");
    return Create(args.item, args.inputs, args.outputs.front(), args.options);
}

std::unique_ptr<ComputeDispatch> SelectCopyDispatch(const DispatchInputs & args) {
    const auto & output = args.SingleOutput();
    SPINE_EXPECT(args.inputs.front().dtype == output.dtype, "Default copy requires matching data and result types");
    return CreatePreparationDispatch(args.item.OpType(), output.dtype);
}

std::unique_ptr<ComputeDispatch> SelectShape64Dispatch(const DispatchInputs & args) {
    SPINE_EXPECT(args.SingleOutput().dtype == core::dtype::kInt64, "Default Shape64 requires an INT64 result");
    return CreateShape64Dispatch();
}

std::unique_ptr<ComputeDispatch> SelectCompareDispatch(const DispatchInputs & args) {
    const auto & output = args.SingleOutput();
    ValidateDataSlots(args.item, 2);
    return CreateCompareDispatch(args.item.OpType(), args.inputs[0], args.inputs[1], output, args.options);
}

std::unique_ptr<ComputeDispatch> SelectWhereDispatch(const DispatchInputs & args) {
    const auto & output = args.SingleOutput();
    ValidateDataSlots(args.item, 3);
    SPINE_EXPECT(args.inputs.size() == 3 && args.inputs[0].dtype == core::dtype::kBool &&
                     args.inputs[1].dtype == output.dtype && args.inputs[2].dtype == output.dtype,
                 "Where requires a BOOL mask and matching data types");
    return CreateWhereDispatch(output, args.options);
}

std::unique_ptr<ComputeDispatch> SelectPermuteDispatch(const DispatchInputs & args) {
    ValidateDataSlots(args.item, 1);
    return SameTypeOutput<CreatePermuteDispatch>(args);
}

std::unordered_map<std::string, OperatorSpec> BuiltinOperators() {
    std::unordered_map<std::string, OperatorSpec> registry{
        { "pd_op.resize1d",                              { &SameTypeOutput<CreateResizeDispatch>, LayoutRule::kChannelsLast }           },
        { "pd_op.resize2d",                              { &SameTypeOutput<CreateResizeDispatch>, LayoutRule::kChannelsLast }           },
        { "pd_op.resize3d",                              { &SameTypeOutput<CreateResizeDispatch>, LayoutRule::kChannelsLast }           },
        { "pd_op.rms_norm",                              { &Normalization<CreateRmsNormDispatch> }                                      },
        { "pd_op.simplified_layer_norm",                 { &MultipleOutputs<CreateSimplifiedLayerNormDispatch> }                        },
        { "pd_op.skip_simplified_layer_norm",            { &MultipleOutputs<CreateSkipSimplifiedLayerNormDispatch> }                    },
        { "pd_op.instance_norm",                         { &Normalization<CreateInstanceNormDispatch> }                                 },
        { "pd_op.batch_norm",                            { &Normalization<CreateBatchNormDispatch> }                                    },
        { "pd_op.group_norm",                            { &Normalization<CreateGroupNormDispatch> }                                    },
        { "pd_op.layer_norm",                            { &Normalization<CreateLayerNormDispatch> }                                    },
        { "pd_op.gather",                                { &SameTypeOutput<CreateGatherDispatch> }                                      },
        { "pd_op.gather_elements",                       { &SameTypeOutput<CreateGatherElementsDispatch> }                              },
        { "pd_op.yolo_decode",                           { &SingleOutput<CreateYoloDecodeDispatch> }                                    },
        { "pd_op.attention",                             { &SingleOutput<CreateAttentionDispatch> }                                     },
        { "pd_op.swin_attention",                        { &SingleOutput<CreateAttentionDispatch> }                                     },
        { "pd_op.mean",                                  { &SameTypeOutput<CreateReduceDispatch> }                                      },
        { "pd_op.reduce_l2",                             { &SameTypeOutput<CreateReduceDispatch> }                                      },
        { "pd_op.sum",                                   { &SameTypeOutput<CreateReduceDispatch> }                                      },
        { "pd_op.max",                                   { &SameTypeOutput<CreateReduceDispatch> }                                      },
        { "pd_op.argmax",                                { &SingleOutput<CreateArgReduceDispatch> }                                     },
        { "pd_op.argmin",                                { &SingleOutput<CreateArgReduceDispatch> }                                     },
        { "pd_op.dynamic_quantize_linear",               { &MultipleOutputs<CreateDynamicQuantizeDispatch> }                            },
        { "pd_op.grid_sample",                           { &SingleOutput<CreateGridSampleDispatch> }                                    },
        { "pd_op.lstm_recurrence",                       { &MultipleOutputs<CreateLstmRecurrenceDispatch> }                             },
        { "pd_op.depth_to_space",                        { &SameTypeOutput<CreateDepthToSpaceDispatch> }                                },
        { "pd_op.rotary_embedding",                      { &SingleOutput<CreateRotaryEmbeddingDispatch> }                               },
        { "pd_op.softmax",                               { &SameTypeOutput<CreateSoftmaxDispatch> }                                     },
        { "pd_op.log_softmax",                           { &SameTypeOutput<CreateSoftmaxDispatch> }                                     },
        { "pd_op.se_module",                             { &SingleOutput<CreateSEModuleDispatch> }                                      },
        { "pd_op.split",                                 { &MultipleOutputs<CreateSplitDispatch> }                                      },
        { "pd_op.concat",                                { &SingleOutput<CreateConcatDispatch> }                                        },
        { "pd_op.slice",                                 { &SameTypeOutput<CreateSliceDispatch> }                                       },
        { "pd_op.equal",                                 { &SelectCompareDispatch }                                                     },
        { "pd_op.greater_than",                          { &SelectCompareDispatch }                                                     },
        { "pd_op.greater_equal",                         { &SelectCompareDispatch }                                                     },
        { "pd_op.less_than",                             { &SelectCompareDispatch }                                                     },
        { "pd_op.less_equal",                            { &SelectCompareDispatch }                                                     },
        { "pd_op.where",                                 { &SelectWhereDispatch }                                                       },
        { "pd_op.sum_n",                                 { &SameTypeOutput<CreateNaryDispatch> }                                        },
        { "pd_op.mean_n",                                { &SameTypeOutput<CreateNaryDispatch> }                                        },
        { "pd_op.max_n",                                 { &SameTypeOutput<CreateNaryDispatch> }                                        },
        { "pd_op.min_n",                                 { &SameTypeOutput<CreateNaryDispatch> }                                        },
        { "pd_op.quantize_linear",                       { &SingleOutput<CreateQuantizeDispatch> }                                      },
        { "pd_op.dequantize_linear",                     { &SingleOutput<CreateDequantizeDispatch> }                                    },
        { "pd_op.cast",                                  { &SingleOutput<CreateCastDispatch> }                                          },
        { "pd_op.pad",                                   { &SameTypeOutput<CreatePadDispatch> }                                         },
        { "pd_op.tile",                                  { &SameTypeOutput<CreateTileDispatch> }                                        },
        { "pd_op.flatten",                               { &SameTypeOutput<CreateViewDispatch> }                                        },
        { "pd_op.reshape",                               { &SameTypeOutput<CreateViewDispatch> }                                        },
        { "pd_op.shape64",                               { &SelectShape64Dispatch }                                                     },
        { "pd_op.squeeze",                               { &SameTypeOutput<CreateViewDispatch> }                                        },
        { "pd_op.unsqueeze",                             { &SameTypeOutput<CreateViewDispatch> }                                        },
        { "pd_op.assign",                                { &SameTypeOutput<CreateViewDispatch> }                                        },
        { "pd_op.permute_single_axis",                   { &SelectPermuteDispatch }                                                     },
        { "pd_op.copy",                                  { &SelectCopyDispatch }                                                        },
        { "pd_op.assign_value",                          { &SelectAssignValueDispatch }                                                 },
        { "pd_op.col_sum",                               { &SingleOutput<CreateColSumDispatch> }                                        },
        { "pd_op.col_scale",                             { &SingleOutput<CreateColScaleDispatch> }                                      },
        { "pd_op.colsum_colscale_hp",                    { &MultipleOutputs<CreateColsumColscaleHpDispatch> }                           },
        { "pd_op.conv1d_transpose_mmt4d",                { &SingleOutput<CreateConvTransposeDispatch>, LayoutRule::kChannelsLast }      },
        { "pd_op.conv1d_transpose_mmt4d_pack_weight",    { &SingleOutput<CreatePreparationPackDispatch> }                               },
        { "pd_op.conv1d_transpose_subpixel_mmt4d",
         { &SingleOutput<CreateConvTransposeSubpixelDispatch>, LayoutRule::kChannelsLast }                                              },
        { "pd_op.conv1d_transpose_subpixel_pack_weight", { &SingleOutput<CreatePreparationPackDispatch> }                               },
        { "pd_op.conv2d_transpose_mmt4d",                { &SingleOutput<CreateConvTransposeDispatch>, LayoutRule::kChannelsLast }      },
        { "pd_op.conv2d_transpose_mmt4d_pack_weight",    { &SingleOutput<CreatePreparationPackDispatch> }                               },
        { "pd_op.conv2d_transpose_subpixel_mmt4d",
         { &SingleOutput<CreateConvTransposeSubpixelDispatch>, LayoutRule::kChannelsLast }                                              },
        { "pd_op.conv2d_transpose_subpixel_pack_weight", { &SingleOutput<CreatePreparationPackDispatch> }                               },
        { "pd_op.conv3d_transpose_mmt4d",                { &SingleOutput<CreateConvTransposeDispatch>, LayoutRule::kChannelsLast }      },
        { "pd_op.conv3d_transpose_mmt4d_pack_weight",    { &SingleOutput<CreatePreparationPackDispatch> }                               },
        { "pd_op.conv1d_mmt4d_pack_weight",              { &SingleOutput<CreatePreparationPackDispatch> }                               },
        { "pd_op.conv3d_mmt4d_pack_weight",              { &SingleOutput<CreatePreparationPackDispatch> }                               },
        { "pd_op.conv1d_im2col_mmt4d",                   { &SingleOutput<CreateConvMmt4dDispatch>, LayoutRule::kChannelsLast }          },
        { "pd_op.conv3d_im2col_mmt4d",                   { &SingleOutput<CreateConvMmt4dDispatch>, LayoutRule::kChannelsLast }          },
        { "pd_op.conv2d_mmt4d_pack_weight",              { &SingleOutput<CreatePreparationPackDispatch> }                               },
        { "pd_op.conv1d_direct_pack_weight",             { &SingleOutput<CreatePreparationPackDispatch> }                               },
        { "pd_op.conv2d_direct_pack_weight",             { &SingleOutput<CreatePreparationPackDispatch> }                               },
        { "pd_op.conv2d_dw_pack_weight",                 { &SingleOutput<CreatePreparationPackDispatch> }                               },
        { "pd_op.conv2d_gdw_pack_weight",                { &SingleOutput<CreatePreparationPackDispatch> }                               },
        { "pd_op.matmul_mmt4d_pack_weight",              { &SingleOutput<CreatePreparationPackDispatch> }                               },
        { "pd_op.deform_conv2d_mmt4d",                   { &SameTypeOutput<CreateDeformConvDispatch>, LayoutRule::kChannelsLast }       },
        { "pd_op.patch_embed_mmt4d",                     { &SingleOutput<CreatePatchEmbedDispatch> }                                    },
        { "pd_op.conv2d_im2col_mmt4d",                   { &SingleOutput<CreateConvMmt4dDispatch>, LayoutRule::kChannelsLast }          },
        { "pd_op.conv2d_im2col_mmt4d_with_binary",
         { &SingleOutput<CreateConvMmt4dDispatch>, LayoutRule::kChannelsLast }                                                          },
        { "pd_op.conv2d_expand_im2col_mmt4d",
         { &SingleOutput<CreateConvExpandMmt4dDispatch>, LayoutRule::kChannelsLast }                                                    },
        { "pd_op.conv1d_direct",                         { &SingleOutput<CreateConv1dDirectDispatch>, LayoutRule::kChannelsLast }       },
        { "pd_op.conv2d_direct",                         { &SingleOutput<CreateConv2dDirectDispatch>, LayoutRule::kChannelsLast }       },
        { "pd_op.conv2d_dw",                             { &SingleOutput<CreateAlgorithmDepthwiseDispatch>, LayoutRule::kChannelsLast } },
        { "pd_op.conv2d_gdw",                            { &SingleOutput<CreateAlgorithmGdwDispatch>, LayoutRule::kChannelsLast }       },
        { "pd_op.matmul_mmt4d",                          { &SingleOutput<CreateMatmulMmt4dDispatch> }                                   },
        { "pd_op.matmul_mmt4d_constant",                 { &SingleOutput<CreateMatmulMmt4dConstantDispatch> }                           },
        { "pd_op.matmul_mmt4d_constant_with_binary",     { &SingleOutput<CreateMatmulMmt4dConstantDispatch> }                           },
        { "pd_op.pool1d_max",                            { &SameTypeOutput<CreatePoolNdWindowDispatch>, LayoutRule::kChannelsLast }     },
        { "pd_op.pool1d_avg",                            { &SameTypeOutput<CreatePoolNdWindowDispatch>, LayoutRule::kChannelsLast }     },
        { "pd_op.pool3d_max",                            { &SameTypeOutput<CreatePoolNdWindowDispatch>, LayoutRule::kChannelsLast }     },
        { "pd_op.pool3d_avg",                            { &SameTypeOutput<CreatePoolNdWindowDispatch>, LayoutRule::kChannelsLast }     },
        { "pd_op.pool2d_max",                            { &SameTypeOutput<CreateAlgorithmPoolDispatch>, LayoutRule::kChannelsLast }    },
        { "pd_op.pool2d_avg",                            { &SameTypeOutput<CreateAlgorithmPoolDispatch>, LayoutRule::kChannelsLast }    },
        { "pd_op.poolnd_global_max",                     { &SameTypeOutput<CreateGlobalPoolDispatch>, LayoutRule::kChannelsLast }       },
        { "pd_op.poolnd_global_avg",                     { &SameTypeOutput<CreateGlobalPoolDispatch>, LayoutRule::kChannelsLast }       },
        { "pd_op.requantize_linear",                     { &SingleOutput<CreateRequantizationDispatch> }                                },
        { "pd_op.permute_expand_single_axis",            { &SingleOutput<CreatePermuteExpandDispatch> }                                 }
    };
    for (const auto & op : core::kPointwiseOps) {
        if (!op.default_elementwise) {
            continue;
        }
        DispatchFactory create = nullptr;
        switch (op.family) {
            case core::PointwiseFamily::kUnary:
                create = &SelectUnaryDispatch;
                break;
            case core::PointwiseFamily::kBinary:
                create = &SelectBinaryDispatch;
                break;
            case core::PointwiseFamily::kLogical:
                create = &SingleOutput<CreateLogicalDispatch>;
                break;
            case core::PointwiseFamily::kBitwise:
                create = &SingleOutput<CreateBitwiseDispatch>;
                break;
            default:
                SPINE_THROW_LOGIC_ERROR("invalid Default pointwise family for {}", op.pir_name);
        }
        const auto inserted = registry.emplace(op.pir_name, OperatorSpec{ create }).second;
        SPINE_EXPECT(inserted, "duplicate Default pointwise registration for {}", op.pir_name);
    }
    return registry;
}

std::unordered_map<std::string, OperatorSpec> & Registry() {
    static auto registry = BuiltinOperators();
    return registry;
}
}  // namespace

bool OperatorManager::Register(const std::string & kind, OperatorSpec spec) {
    if (kind.rfind("pd_op.", 0) != 0 || kind.size() == 6 || !spec.create) {
        SPINE_THROW_INVALID_ARGUMENT("invalid Default operator registration");
    }
    return Registry().emplace(kind, spec).second;
}

bool OperatorManager::Has(const std::string & kind) {
    return Registry().count(kind) != 0;
}

std::unique_ptr<OperatorItem> OperatorManager::CreateOperator(const pir::Operation & op) {
    const IRAdapter ir(op);
    const auto      kind = ir.OpType();
    const auto      it   = Registry().find(kind);
    if (it == Registry().end()) {
        SPINE_THROW_INVALID_ARGUMENT("unsupported Default operator: name={} domain={} version={} kind={}", ir.Name(),
                                     ir.Domain(), ir.Version(), kind);
    }
    return std::unique_ptr<OperatorItem>(new OperatorItem(op, it->second));
}
}  // namespace spacemit::operator_impl
