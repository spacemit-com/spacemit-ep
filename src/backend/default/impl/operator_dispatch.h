// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default/native_kernel.h"

namespace spert {
class Context;
}

namespace spacemit::operator_impl {

class OperatorItem;

// Factories fix kernel selection and immutable configuration only. The caller
// must bind geometry with ReDispatch before querying WorkspaceBytes or running.
// First bind and subsequent binds use the same scheduling path. OperatorItem
// guards the effective target, slot presence and dtypes. Direct low-level
// callers must keep those properties fixed across all binds.
// Tensor inputs (including packed weights and epilogues) belong to the external
// prerun/runtime memory plan. Run receives the owning item's stable descriptor vectors directly.
// Operand/result slots are fixed before dispatch initialization; Run does not
// repeat arity checks. Redispatch caches physical byte layouts; Run reads current
// bases from the same read-only descriptors.
class ComputeDispatch {
  public:
    virtual ~ComputeDispatch() = default;

    void SetBindingsValidated(bool validated) { bindings_validated_ = validated; }

    virtual std::string_view Name() const { return "dispatch"; }

    virtual size_t WorkspaceBytes() const { return 0; }

    virtual void ReDispatch(const OperatorItem &,
                            const std::vector<SpineTensorInfo> &,
                            const SpineTensorInfo &,
                            const NativeKernelOptions &) {
        SPINE_THROW_LOGIC_ERROR("Default dispatch has no single-output implementation");
    }

    virtual void ReDispatch(const OperatorItem &                 item,
                            const std::vector<SpineTensorInfo> & inputs,
                            const std::vector<SpineTensorInfo> & outputs,
                            const NativeKernelOptions &          options) {
        SPINE_EXPECT(outputs.size() == 1, "Default dispatch requires one output");
        ReDispatch(item, inputs, outputs.front(), options);
    }

    virtual void Run(const std::vector<DLTensor *> & inputs,
                     std::vector<DLTensor *> &       outputs,
                     void *                          workspace,
                     int64_t                         worker_id,
                     int64_t                         worker_num,
                     spert::Context *                context) const = 0;

  protected:
    bool bindings_validated_{ false };
};

std::unique_ptr<ComputeDispatch> CreateYoloDecodeDispatch(const OperatorItem &,
                                                          const std::vector<SpineTensorInfo> &,
                                                          const SpineTensorInfo &,
                                                          const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateGridSampleDispatch(const OperatorItem &,
                                                          const std::vector<SpineTensorInfo> &,
                                                          const SpineTensorInfo &,
                                                          const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateCompareDispatch(const std::string &,
                                                       const SpineTensorInfo &,
                                                       const SpineTensorInfo &,
                                                       const SpineTensorInfo &,
                                                       const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateWhereDispatch(const SpineTensorInfo &, const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateResizeDispatch(const OperatorItem &,
                                                      const std::vector<SpineTensorInfo> &,
                                                      const SpineTensorInfo &,
                                                      const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateRmsNormDispatch(const OperatorItem &,
                                                       const std::vector<SpineTensorInfo> &,
                                                       const SpineTensorInfo &,
                                                       const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateSimplifiedLayerNormDispatch(const OperatorItem &,
                                                                   const std::vector<SpineTensorInfo> &,
                                                                   const std::vector<SpineTensorInfo> &,
                                                                   const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateSkipSimplifiedLayerNormDispatch(const OperatorItem &,
                                                                       const std::vector<SpineTensorInfo> &,
                                                                       const std::vector<SpineTensorInfo> &,
                                                                       const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateInstanceNormDispatch(const OperatorItem &,
                                                            const std::vector<SpineTensorInfo> &,
                                                            const SpineTensorInfo &,
                                                            const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateBatchNormDispatch(const OperatorItem &,
                                                         const std::vector<SpineTensorInfo> &,
                                                         const SpineTensorInfo &,
                                                         const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateGroupNormDispatch(const OperatorItem &,
                                                         const std::vector<SpineTensorInfo> &,
                                                         const SpineTensorInfo &,
                                                         const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateLayerNormDispatch(const OperatorItem &,
                                                         const std::vector<SpineTensorInfo> &,
                                                         const SpineTensorInfo &,
                                                         const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateGatherDispatch(const OperatorItem &,
                                                      const std::vector<SpineTensorInfo> &,
                                                      const SpineTensorInfo &,
                                                      const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateGatherElementsDispatch(const OperatorItem &,
                                                              const std::vector<SpineTensorInfo> &,
                                                              const SpineTensorInfo &,
                                                              const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateLogicalDispatch(const OperatorItem &,
                                                       const std::vector<SpineTensorInfo> &,
                                                       const SpineTensorInfo &,
                                                       const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateBitwiseDispatch(const OperatorItem &,
                                                       const std::vector<SpineTensorInfo> &,
                                                       const SpineTensorInfo &,
                                                       const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateNaryDispatch(const OperatorItem &,
                                                    const std::vector<SpineTensorInfo> &,
                                                    const SpineTensorInfo &,
                                                    const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreatePadDispatch(const OperatorItem &,
                                                   const std::vector<SpineTensorInfo> &,
                                                   const SpineTensorInfo &,
                                                   const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateTileDispatch(const OperatorItem &,
                                                    const std::vector<SpineTensorInfo> &,
                                                    const SpineTensorInfo &,
                                                    const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateAttentionDispatch(const OperatorItem &,
                                                         const std::vector<SpineTensorInfo> &,
                                                         const SpineTensorInfo &,
                                                         const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateInt8BinaryDispatch(const OperatorItem &                 item,
                                                          const std::vector<SpineTensorInfo> & inputs,
                                                          const SpineTensorInfo &              output,
                                                          const NativeKernelOptions &          options);
std::unique_ptr<ComputeDispatch> CreateUnaryInt8Dispatch(const OperatorItem &,
                                                         const std::vector<SpineTensorInfo> &,
                                                         const SpineTensorInfo &,
                                                         const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateQuantizeDispatch(const OperatorItem &,
                                                        const std::vector<SpineTensorInfo> &,
                                                        const SpineTensorInfo &,
                                                        const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateDequantizeDispatch(const OperatorItem &,
                                                          const std::vector<SpineTensorInfo> &,
                                                          const SpineTensorInfo &,
                                                          const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateUnaryDispatch(const OperatorItem &,
                                                     const std::vector<SpineTensorInfo> &,
                                                     const SpineTensorInfo &,
                                                     const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateClipDispatch(const OperatorItem &,
                                                    const std::vector<SpineTensorInfo> &,
                                                    const SpineTensorInfo &,
                                                    const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateBinaryDispatch(const std::string &         kind,
                                                      const SpineTensorInfo &     lhs,
                                                      const SpineTensorInfo &     rhs,
                                                      const SpineTensorInfo &     output,
                                                      const NativeKernelOptions & options);
void ValidateBinaryGeometry(const OperatorItem &, const std::vector<SpineTensorInfo> &, const SpineTensorInfo &);
void ValidateDataSlots(const OperatorItem &, size_t count);

std::unique_ptr<ComputeDispatch> CreateConvTransposeDispatch(const OperatorItem &,
                                                             const std::vector<SpineTensorInfo> &,
                                                             const SpineTensorInfo &,
                                                             const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateConvTransposeSubpixelDispatch(const OperatorItem &,
                                                                     const std::vector<SpineTensorInfo> &,
                                                                     const SpineTensorInfo &,
                                                                     const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateDeformConvDispatch(const OperatorItem &,
                                                          const std::vector<SpineTensorInfo> &,
                                                          const SpineTensorInfo &,
                                                          const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreatePatchEmbedDispatch(const OperatorItem &,
                                                          const std::vector<SpineTensorInfo> &,
                                                          const SpineTensorInfo &,
                                                          const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateConvMmt4dDispatch(const OperatorItem &,
                                                         const std::vector<SpineTensorInfo> &,
                                                         const SpineTensorInfo &,
                                                         const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateConvExpandMmt4dDispatch(const OperatorItem &,
                                                               const std::vector<SpineTensorInfo> &,
                                                               const SpineTensorInfo &,
                                                               const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateMatmulMmt4dDispatch(const OperatorItem &,
                                                           const std::vector<SpineTensorInfo> &,
                                                           const SpineTensorInfo &,
                                                           const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateMatmulMmt4dConstantDispatch(const OperatorItem &,
                                                                   const std::vector<SpineTensorInfo> &,
                                                                   const SpineTensorInfo &,
                                                                   const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateConv1dDirectDispatch(const OperatorItem &,
                                                            const std::vector<SpineTensorInfo> &,
                                                            const SpineTensorInfo &,
                                                            const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateConv2dDirectDispatch(const OperatorItem &,
                                                            const std::vector<SpineTensorInfo> &,
                                                            const SpineTensorInfo &,
                                                            const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateAlgorithmDepthwiseDispatch(const OperatorItem &,
                                                                  const std::vector<SpineTensorInfo> &,
                                                                  const SpineTensorInfo &,
                                                                  const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateAlgorithmGdwDispatch(const OperatorItem &,
                                                            const std::vector<SpineTensorInfo> &,
                                                            const SpineTensorInfo &,
                                                            const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateAlgorithmPoolDispatch(const OperatorItem &,
                                                             const std::vector<SpineTensorInfo> &,
                                                             const SpineTensorInfo &,
                                                             const NativeKernelOptions &);

std::unique_ptr<ComputeDispatch> CreateCastDispatch(const OperatorItem &,
                                                    const std::vector<SpineTensorInfo> &,
                                                    const SpineTensorInfo &,
                                                    const NativeKernelOptions &);

std::unique_ptr<ComputeDispatch> CreateConcatDispatch(const OperatorItem &                 item,
                                                      const std::vector<SpineTensorInfo> & inputs,
                                                      const SpineTensorInfo &              output,
                                                      const NativeKernelOptions &          options);

std::unique_ptr<ComputeDispatch> CreateGlobalPoolDispatch(const OperatorItem &,
                                                          const std::vector<SpineTensorInfo> &,
                                                          const SpineTensorInfo &,
                                                          const NativeKernelOptions &);

std::unique_ptr<ComputeDispatch> CreatePermuteExpandDispatch(const OperatorItem &,
                                                             const std::vector<SpineTensorInfo> &,
                                                             const SpineTensorInfo &,
                                                             const NativeKernelOptions &);

std::unique_ptr<ComputeDispatch> CreatePermuteDispatch(const OperatorItem &,
                                                       const std::vector<SpineTensorInfo> &,
                                                       const SpineTensorInfo &,
                                                       const NativeKernelOptions &);

// Concrete row-table implementation; algorithm policy validates eligibility.
// An unsupported dtype returns null so policy retains the ND fallback.
std::unique_ptr<ComputeDispatch> CreatePool2DRowTableDispatch(const OperatorItem &,
                                                              const std::vector<SpineTensorInfo> &,
                                                              const SpineTensorInfo &,
                                                              const NativeKernelOptions &);

// Generic local 1D/2D/3D windows; pointer-table workspace remains caller-owned.
std::unique_ptr<ComputeDispatch> CreatePoolNdWindowDispatch(const OperatorItem &,
                                                            const std::vector<SpineTensorInfo> &,
                                                            const SpineTensorInfo &,
                                                            const NativeKernelOptions &);

std::unique_ptr<ComputeDispatch> CreatePreparationDispatch(const std::string &,
                                                           DLDataType,
                                                           std::vector<uint8_t> literal = {});
std::unique_ptr<ComputeDispatch> CreateColSumDispatch(const OperatorItem &,
                                                      const std::vector<SpineTensorInfo> &,
                                                      const SpineTensorInfo &,
                                                      const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateColScaleDispatch(const OperatorItem &,
                                                        const std::vector<SpineTensorInfo> &,
                                                        const SpineTensorInfo &,
                                                        const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateColsumColscaleHpDispatch(const OperatorItem &,
                                                                const std::vector<SpineTensorInfo> &,
                                                                const std::vector<SpineTensorInfo> &,
                                                                const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreatePreparationPackDispatch(const OperatorItem &,
                                                               const std::vector<SpineTensorInfo> &,
                                                               const SpineTensorInfo &,
                                                               const NativeKernelOptions &);

std::unique_ptr<ComputeDispatch> CreateRequantizationDispatch(const OperatorItem &,
                                                              const std::vector<SpineTensorInfo> &,
                                                              const SpineTensorInfo &,
                                                              const NativeKernelOptions &);

std::unique_ptr<ComputeDispatch> CreateSEModuleDispatch(const OperatorItem &,
                                                        const std::vector<SpineTensorInfo> &,
                                                        const SpineTensorInfo &,
                                                        const NativeKernelOptions &);

std::unique_ptr<ComputeDispatch> CreateSliceDispatch(const OperatorItem &                 item,
                                                     const std::vector<SpineTensorInfo> & inputs,
                                                     const SpineTensorInfo &              output,
                                                     const NativeKernelOptions &          options);

std::unique_ptr<ComputeDispatch> CreateReduceDispatch(const OperatorItem &,
                                                      const std::vector<SpineTensorInfo> &,
                                                      const SpineTensorInfo &,
                                                      const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateArgReduceDispatch(const OperatorItem &,
                                                         const std::vector<SpineTensorInfo> &,
                                                         const SpineTensorInfo &,
                                                         const NativeKernelOptions &);

std::unique_ptr<ComputeDispatch> CreateDynamicQuantizeDispatch(const OperatorItem &,
                                                               const std::vector<SpineTensorInfo> &,
                                                               const std::vector<SpineTensorInfo> &,
                                                               const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateLstmRecurrenceDispatch(const OperatorItem &,
                                                              const std::vector<SpineTensorInfo> &,
                                                              const std::vector<SpineTensorInfo> &,
                                                              const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateDepthToSpaceDispatch(const OperatorItem &,
                                                            const std::vector<SpineTensorInfo> &,
                                                            const SpineTensorInfo &,
                                                            const NativeKernelOptions &);

std::unique_ptr<ComputeDispatch> CreateRotaryEmbeddingDispatch(const OperatorItem &,
                                                               const std::vector<SpineTensorInfo> &,
                                                               const SpineTensorInfo &,
                                                               const NativeKernelOptions &);

std::unique_ptr<ComputeDispatch> CreateSoftmaxDispatch(const OperatorItem &,
                                                       const std::vector<SpineTensorInfo> &,
                                                       const SpineTensorInfo &,
                                                       const NativeKernelOptions &);

std::unique_ptr<ComputeDispatch> CreateSplitDispatch(const OperatorItem &                 item,
                                                     const std::vector<SpineTensorInfo> & inputs,
                                                     const std::vector<SpineTensorInfo> & outputs,
                                                     const NativeKernelOptions &          options);

std::unique_ptr<ComputeDispatch> CreateViewDispatch(const OperatorItem &,
                                                    const std::vector<SpineTensorInfo> &,
                                                    const SpineTensorInfo &,
                                                    const NativeKernelOptions &);
std::unique_ptr<ComputeDispatch> CreateShape64Dispatch();
}  // namespace spacemit::operator_impl
