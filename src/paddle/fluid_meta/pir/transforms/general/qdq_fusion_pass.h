// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <set>
#include <vector>

#include "paddle/fluid_meta/pir/transforms/general/qdq_policy.h"
#include "paddle/pir/include/core/value.h"

#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {

struct TensorDataContext;
class Block;

// Evaluate real-domain dense bias without mutating IR. A direct F32 operand
// is returned unchanged; constant F16 or integer DQ produces owned F32 values.
// False leaves unsupported or nonconstant encodings for the consumer to reject.
// Native Conv additionally folds I16 storage and F16 scales; callers must opt in.
bool EvaluateBias(::pir::Value bias,
                  const TensorDataContext & constants,
                  ::pir::Value * direct,
                  std::vector<float> * folded,
                  bool allow_extended_dq = false);

bool IsQdqConvolution(const ::pir::Operation * op);

// A private FP32-to-FP16 cast can be the DEQUANT kernel's final store.
Operation * DenseRealOutput(Operation * compute, const std::vector<Value> * outputs);
float MaxDynamicActivationScale(const Operation * quantizer);

bool HasPackedMatmulWeight(::pir::Value weight, ::pir::Value zero_point, const TensorDataContext & constants);

// Bound the centered s32 dot separately from the FP32 DEQUANT multiplier.
bool MatmulInt32AccumulationSafe(Value weight, bool transposed, const TensorDataContext & constants);
bool DynamicDenseScaleSafe(double weight_scale, float max_activation_scale);

// Consumer-scoped Conv contract: signed integer payloads, fixed encodings,
// per-tensor activation/output and scalar or symmetric channel weight encoding.
// A null output retains the real result dtype and leaves output slots empty.
bool SupportsConvQdq(const ::pir::Operation * compute,
                     const ::pir::Operation * output,
                     const TensorDataContext & constants,
                     bool extended_real_output = false);

// Distinct execution-consumer pointwise contracts. Default covers every
// registered unary/binary using native quantized kernels or a bounded FP32 QDQ
// bridge. TileCompiler accepts only its implemented quantized lowering family
// and native encoding range. Both require immutable per-tensor F32/I8 encoding
// and F32 real-domain semantics; Clip requires constant bounds.
bool SupportsDefaultPointwiseQdq(const ::pir::Operation * compute,
                                 const ::pir::Operation * output,
                                 const TensorDataContext & constants);
bool SupportsTileCompilerPointwiseQdq(const ::pir::Operation * compute,
                                      const ::pir::Operation * output,
                                      const TensorDataContext & constants);

// Default Mean/Sum use complete centered integer reduction before final Q.
// Max is encoding-preserving transport and never binds encoding operands.
bool SupportsDefaultReductionQdq(const ::pir::Operation * compute,
                                 const ::pir::Operation * output,
                                 const TensorDataContext & constants);

// Default's unpacked MatMul uses immutable per-tensor encodings, including
// nonzero RHS zero point. A vector, batched or empty RHS uses the same
// contract whether it is an initializer or a runtime input.
bool SupportsRuntimeMatmulQdq(const ::pir::Operation * compute,
                              const ::pir::Operation * output,
                              const TensorDataContext & constants);

// Binds one output Q using the same rules as QdqFusionPass. False means no
// graph, output, or initializer mutation. When requested, commit_started marks
// the point after validation; exceptions before it permit caller rollback,
// while commit-phase failures terminate compilation and may have mutated IR.
bool TryFuseQdq(::pir::Operation *          q,
                ::pir::Block &              block,
                std::vector<::pir::Value> * outputs,
                TensorDataContext &       constants,
                bool *                      commit_started = nullptr);

/// Binds QDQ boundaries to ordinary operators with precision=int8 and
/// explicit scale/zero-point operands, preserving output quantization.
class QdqFusionPass : public ::pir::Pass {
  public:
    explicit QdqFusionPass(bool allow_native_requantization = false);
    QdqFusionPass(std::set<QdqBinding> bindings, bool dynamic_matmul,
                  bool allow_native_requantization = false);

  protected:
    void Run(::pir::Operation * op) override;

  private:
    bool allow_native_requantization_;
    bool extended_{false};
    std::set<QdqBinding> bindings_;
    bool dynamic_matmul_{false};
};

// The shared binder also owns bias folding and requantization cleanup.
// An empty extension set with dynamic_matmul enabled binds only existing
// dynamic activations, never falling back to the shared matcher.
std::unique_ptr<::pir::Pass> CreateQdqFusionPass(bool allow_native_requantization = false);
std::unique_ptr<::pir::Pass> CreateExtendedQdqFusionPass(std::set<QdqBinding> bindings,
                                                         bool dynamic_matmul = false,
                                                         bool allow_native_requantization = false);

/// Align Concat inputs to its output encoding and Split outputs to its input
/// encoding using explicit QDQ conversions before ordinary QDQ fusion.
class QdqLegalizePass : public ::pir::Pass {
  public:
    QdqLegalizePass();

  protected:
    void Run(::pir::Operation * op) override;
};

std::unique_ptr<::pir::Pass> CreateQdqLegalizePass();

}  // namespace pir
