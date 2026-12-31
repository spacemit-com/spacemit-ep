// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/cinn/hlir/spe/pointwise_execution_policy.h"
#include "paddle/cinn/backends/kernel_abi.h"
#include "paddle/cinn/ir/tensor.h"

namespace cinn::hlir::spe {
std::optional<PointwiseExecutionProfile> ResolvePointwiseExecutionProfile(const Binary2DCall &                  call,
                                                                          const framework::TargetCapabilities & caps) {
    const auto   encoded = call.Encode();
    const auto * kernel  = encoded.As<ir::Call>();
    const auto * abi     = backends::GetKernelAbi(backends::SpeStringAttr(kernel, "spe.name_space", ""), call.kernel);
    if (!abi || !abi->selector || abi->selector(caps.KernelTarget(), kernel).arch != backends::SpeKernelArch::kRvv) {
        return std::nullopt;
    }
    // This is the only calibrated profile, not a dtype-wide staging rule.
    // The equal-shape RVV int8 ADD path uses e8,m2. Its floating-encoding
    // fallback needs a separate final vector to avoid stale-VL tail reads.
    if (call.kernel != "spe_binary_2d_quantize" || backends::SpeStringAttr(kernel, "spe.semantic", "") != "pd_op.add" ||
        caps.arch_info.fields.core_arch_id != SpineCoreArchID::CoreArchA100 || !caps.HasRvv() ||
        caps.VlenBytes() != 128) {
        return std::nullopt;
    }
    for (const char * key : { "spe.lhs_dtype", "spe.rhs_dtype", "spe.out_dtype" }) {
        if (backends::SpeStringAttr(kernel, key, "") != "int8_t") {
            return std::nullopt;
        }
    }
    for (const auto & address : call.addresses) {
        if (!address.tensor.as_tensor() || !address.tensor.as_tensor()->type().is_int(8)) {
            return std::nullopt;
        }
    }
    return PointwiseExecutionProfile{ PointwiseExecutionCost{}, 2 * caps.VlenBytes(), 8 };
}
}  // namespace cinn::hlir::spe
