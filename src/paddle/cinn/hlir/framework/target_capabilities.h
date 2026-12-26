// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/target_hardware_profile.h"
#include "paddle/cinn/common/target.h"
#include "paddle/pir/include/core/operation.h"
#include "spert_arch_info.h"

namespace cinn::hlir::framework {

/// Compile-time capability bundle for the tile-decision layer.
///
/// The decision code (inner-tile size, algorithm family) depends only on this
/// narrow surface and never on the concrete backend type, so the same decision
/// logic runs against real hardware and the x86 simulator alike. Keeping it a
/// value bundle instead of a polymorphic handle avoids forcing a heap
/// allocation into the per-op decision path while still isolating the decision
/// from the backend ABI.
///
/// The backend-exposed fields (per-core TCM size, arch info) are populated by
/// MakeTargetCapabilities from `spert::backend_info`. Microarchitectural
/// bandwidth, cache-hierarchy, throughput, and cost-weight fields are populated
/// per target (`spacemit-k3`, `spacemit-k1`, `spacemit-k3-x100`) from the shared
/// `spacemit::core::TargetHardwareProfile` table, with K3 defaults preserved for
/// default-constructed test instances.
struct TargetCapabilities {
    int64_t                                 per_core_tcm_bytes{ 384 * 1024 };  // per-core TCM/scratch budget
    ::spacemit::core::TargetHardwareProfile hardware_profile{ ::spacemit::core::kK3HardwareProfile };
    // Convenience mirrors of TileCompiler-consumed hardware_profile fields,
    // kept in sync by ApplyHardwareProfile so tests may override individual knobs.
    double           ddr_bandwidth_bytes_per_sec{ ::spacemit::core::kK3HardwareProfile.ddr_bandwidth_bytes_per_sec };
    double           tcm_bandwidth_bytes_per_sec{ ::spacemit::core::kK3HardwareProfile.tcm_bandwidth_bytes_per_sec };
    double           per_core_flops_per_sec{ ::spacemit::core::kK3HardwareProfile.per_core_flops_per_sec };
    double           per_core_int8_matrix_flops_per_sec{
        ::spacemit::core::kK3HardwareProfile.per_core_int8_matrix_flops_per_sec
    };
    double           per_core_fp16_matrix_flops_per_sec{
        ::spacemit::core::kK3HardwareProfile.per_core_fp16_matrix_flops_per_sec
    };
    double           group_cost_ddr_weight{ ::spacemit::core::kK3HardwareProfile.group_cost_ddr_weight };
    double           group_cost_tcm_weight{ ::spacemit::core::kK3HardwareProfile.group_cost_tcm_weight };
    double           group_cost_compute_weight{ ::spacemit::core::kK3HardwareProfile.group_cost_compute_weight };
    double           group_cost_imbalance_weight{ ::spacemit::core::kK3HardwareProfile.group_cost_imbalance_weight };
    double           group_cost_halo_weight{ ::spacemit::core::kK3HardwareProfile.group_cost_halo_weight };
    int64_t          max_parallel_loop_size{ ::spacemit::core::kK3HardwareProfile.max_parallel_loop_size };
    SpineArchInfoDef arch_info{ 0 };
    uint32_t kernel_capabilities{ backends::NativeSpeKernelCapabilities() };

    void ApplyHardwareProfile(const ::spacemit::core::TargetHardwareProfile & profile) {
        hardware_profile                   = profile;
        ddr_bandwidth_bytes_per_sec        = profile.ddr_bandwidth_bytes_per_sec;
        tcm_bandwidth_bytes_per_sec        = profile.tcm_bandwidth_bytes_per_sec;
        per_core_flops_per_sec             = profile.per_core_flops_per_sec;
        per_core_int8_matrix_flops_per_sec = profile.per_core_int8_matrix_flops_per_sec;
        per_core_fp16_matrix_flops_per_sec = profile.per_core_fp16_matrix_flops_per_sec;
        group_cost_ddr_weight              = profile.group_cost_ddr_weight;
        group_cost_tcm_weight              = profile.group_cost_tcm_weight;
        group_cost_compute_weight          = profile.group_cost_compute_weight;
        group_cost_imbalance_weight        = profile.group_cost_imbalance_weight;
        group_cost_halo_weight             = profile.group_cost_halo_weight;
        max_parallel_loop_size             = profile.max_parallel_loop_size;
    }

    backends::SpeKernelTarget KernelTarget() const { return {arch_info.value, kernel_capabilities}; }

    int64_t VlenBits() const { return VlenBytes() * 8; }

    int64_t VlenBytes() const { return arch_info.fields.vector_info; }

    int64_t PerCoreTcmBytes() const { return per_core_tcm_bytes; }

    bool HasRvv() const { return arch_info.fields.core_ext_info.fields.rvv >= 1; }

    bool HasIme1() const { return arch_info.fields.core_ext_info.fields.ime >= 1; }

    bool HasIme2() const { return arch_info.fields.core_ext_info.fields.ime >= 2; }

    double ComputeFlopsPerSecond(const ::pir::Operation & op) const;

    bool HasVme() const { return arch_info.fields.core_ext_info.fields.vme >= 1; }

    bool HasAme() const { return arch_info.fields.core_ext_info.fields.ame >= 1; }
};

/// The mmt4d blocking and epilogue mode are one kernel decision. Consumers
/// materialize mb/nb/kb and the epilogue on the specialized op without
/// overriding this result or independently deciding HP eligibility.
struct InnerTile {
    int64_t mb{ 8 };
    int64_t nb{ 8 };
    int64_t kb{ 8 };
    // nb kb or kb nb; mb kb or kb mb
    bool    perm_inner{ false };
    // nc kc or kc nc; mc kc or kc mc
    bool    transpose_outer{ false };
    bool    hp_epilogue{ false };
};

// Freeze the matrix family, physical weights and pack contract together before
// constant preparation. Target and dtype select the matrix layout for NONE;
// the schedule checks geometry and aligned scratch capacity separately.
struct ConvTransposeMmt4dConfig {
    InnerTile tile{8, 32, 8, true};
    std::string matrix_kernel{"spe_mmt4d_v2"};
    bool pack_pad_row{false};
};

ConvTransposeMmt4dConfig DecideConvTransposeMmt4d(const TargetCapabilities & caps, ::pir::Type dtype);

enum class Mmt4dAlgorithm { kStandard, kExpandedConv };

/// Select blocking and HP mode together from target, dtype and original op.
/// Conv HP uses total input channels before any physical expansion. Constant
/// INT8 requant MatMul uses its logical K in the scale proof, without the Conv
/// channel limit; other MatMul forms retain ordinary epilogues.
/// Real-output INT8 never uses HP; its result dtype also selects the available
/// DEQUANT matrix block before packing. FP16 DEQUANT uses m16n32k16, including
/// the existing scalar fallback on K1.
/// Direct/depthwise use separate decisions.
/// INT8 HP additionally requires a proved safe constant-scale range; missing
/// proof conservatively selects ordinary precision. For MatMul this proof
/// also establishes constant RHS and safe output-specific scales. Expanded Conv retains its
/// fused-pack geometry even on scalar fallback.
InnerTile DecideInnerTileMMT4D(const TargetCapabilities & caps, ::pir::Operation * op,
                               Mmt4dAlgorithm algorithm = Mmt4dAlgorithm::kStandard,
                               bool int8_hp_scale_safe = false, bool disable_float16_epilogue = false);

// Select blocking and HP mode for fused MMT4D + residual Add (pointwise Conv2D
// or constant-RHS MatMul) across INT8, FP16, and FP32. HP enablement matches
// unfused DecideInnerTileMMT4D: INT8 Conv requires IC<=256 and hp_scale_safe,
// INT8 MatMul requires hp_scale_safe, FP16 Conv requires IC<=256, and FP16
// MatMul/FP32 retain ordinary epilogues.
std::optional<InnerTile> DecideMmt4dAddTile(const TargetCapabilities & caps,
                                            ::pir::Type                dtype,
                                            int64_t                    input_channels,
                                            bool                       matmul,
                                            bool                       hp_scale_safe,
                                            bool                       disable_float16_epilogue);

// Legacy INT8 pointwise Conv + Add entry point forwarding to DecideMmt4dAddTile.
std::optional<InnerTile> DecideConvAddTile(const TargetCapabilities & caps,
                                           int64_t                    input_channels,
                                           bool                       hp_scale_safe,
                                           bool                       disable_float16_epilogue);

/// Direct-convolution Stage-5 algorithm support. Tile and storage width are
/// selected together so the residency check uses the same dtype as the op.
/// Int8 support here describes specialization; it does not enable int8 lower.
struct DirectConvCapability {
    InnerTile tile;
    int64_t   element_bytes;
};

std::optional<DirectConvCapability> QueryDirectConvCapability(const TargetCapabilities & caps,
                                                              ::pir::Type dtype,
                                                              ::pir::Type output_dtype,
                                                              const std::vector<int64_t> & kernel_size,
                                                              const std::vector<int64_t> & strides,
                                                              const std::vector<int64_t> & dilations,
                                                              int64_t group,
                                                              int64_t group_input_channels);

/// Select the packed MV weight layout for FP32/FP16 matrix-vector ops (SE,
/// LSTM recurrence). A 1x1 inner block keeps row-major weights when no packed
/// candidate is available.
InnerTile DecideMvWeightTile(const TargetCapabilities & caps, ::pir::Type weight_dtype);

/// SE uses one MV layout for both FCs. A 1x1 inner block keeps the
/// original row-major weights when the packed candidate is unavailable.
InnerTile DecideSEWeightTile(const TargetCapabilities & caps, ::pir::Type feature_dtype,
                             const std::string & activation0, const std::string & activation1);

/// The channel/space blocking for the NC (depthwise / pooling) kernels: `mb`
/// tiles the output-W axis and `nb` is the channel block. The generic policy
/// uses one vector of elements; algorithm-specific packing/ABI rules can
/// constrain the final block selected by specialization.
struct InnerTileNC {
    int64_t mb{ 8 };
    int64_t nb{ 32 };
};

/// Derive the NC (dwconv / pooling) blocking from target capabilities.
InnerTileNC DecideInnerTileNC(const TargetCapabilities & caps, ::pir::Operation * op);

/// Select window-pool blocking constrained by the exported kernel geometry.
InnerTileNC DecideInnerTilePool2d(const TargetCapabilities & caps, ::pir::Operation * op,
                                  bool average, const std::vector<int64_t> & kernel,
                                  const std::vector<int64_t> & strides,
                                  const std::vector<int64_t> & dilations);

/// Depthwise packs select a channel block by width within the target's LMUL=2 capacity.
InnerTileNC DecideInnerTileDepthwise(const TargetCapabilities & caps, ::pir::Operation * op, int64_t channels);
// Geometry admission shares the published artifact inventory with dispatch.
bool SupportsDepthwiseKernel(const TargetCapabilities & caps, ::pir::Operation * op, int64_t channels,
                              const std::vector<int64_t> & kernel, const std::vector<int64_t> & strides,
                              const std::vector<int64_t> & dilations);

/// Grouped depthwise (M in {2, 4}) packs select an input-channel block within
/// the target's GDW capacity (FP32 max 32, FP16/INT8 max 64 on K3; max 16 on K1).
InnerTileNC DecideInnerTileGdw(const TargetCapabilities & caps, ::pir::Operation * op, int64_t input_channels);
bool SupportsGdwKernel(const TargetCapabilities & caps, ::pir::Operation * op, int64_t input_channels,
                       int64_t multiplier, const std::vector<int64_t> & kernel,
                       const std::vector<int64_t> & strides, const std::vector<int64_t> & dilations);

/// Freeze a capacity-bounded NC column block using the shared Softmax /
/// LogSoftmax float workspace contract for both budget analysis and lower.
int64_t DecideSoftmaxColumnTile(const TargetCapabilities & caps, int64_t reduction_extent, int64_t columns);

/// Build capabilities for a compile-time target. Currently returns the x86
/// simulator mock; wiring `spert::BackendHandle` lands with the real-target
/// plumbing.
TargetCapabilities MakeTargetCapabilities(const common::Target & target);

}  // namespace cinn::hlir::framework
