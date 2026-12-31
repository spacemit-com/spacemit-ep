// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/cinn/hlir/spe/pointwise_call.h"
#include <string_view>
#include "paddle/cinn/backends/kernel_abi.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/cinn/ir/utils/ir_compare.h"

namespace cinn::hlir::spe {
namespace {
bool IsBinary2DKernel(std::string_view name) {
    return name == "spe_binary_2d" || name == "spe_binary_2d_quantize" || name == "spe_logical_binary_2d" ||
           name == "spe_bitwise_binary_2d";
}

bool MatchesBinary2D(const ir::Call & call) {
    const auto   ns         = call.attrs.find("spe.name_space");
    const auto * name_space = ns == call.attrs.end() ? nullptr : std::get_if<std::string>(&ns->second);
    if (!name_space || name_space->empty() || !IsBinary2DKernel(call.name)) return false;
    const auto * abi = backends::GetKernelAbi(*name_space, call.name);
    if (!abi || call.read_args.size() != abi->min_reads || call.write_args.size() != 2) return false;
    // The third address triple is the output. Its write dependency must
    // refer to the same tensor and byte offset as the executable arguments.
    return ir::ir_utils::IRCompare(call.write_args[0], call.read_args[6]) &&
           ir::ir_utils::IRCompare(call.write_args[1], call.read_args[7]);
}
}  // namespace

ir::Expr Binary2DCall::Encode() const {
    std::vector<ir::Expr> reads;
    for (const auto & a : addresses) {
        reads.insert(reads.end(), { a.tensor, a.offset_bytes, a.pitch_bytes });
    }
    for (const auto & r : inputs) {
        reads.insert(reads.end(), { r.rows, r.cols });
    }
    reads.insert(reads.end(), parameters.begin(), parameters.end());
    auto encoded = MakeSpeCall(kernel, std::move(reads), { addresses[2].tensor, addresses[2].offset_bytes }, attrs);
    PADDLE_ENFORCE_EQ(MatchesBinary2D(*encoded.As<ir::Call>()), true,
                      ::common::errors::InvalidArgument("Binary2DCall disagrees with the registered kernel ABI"));
    return encoded;
}

std::optional<Binary2DCall> Binary2DCall::Decode(const ir::Call & call) {
    if (!MatchesBinary2D(call)) return std::nullopt;
    Binary2DCall result;
    result.kernel = call.name;
    result.attrs  = call.attrs;
    size_t slot   = 0;
    for (auto & a : result.addresses) {
        a = { call.read_args[slot], call.read_args[slot + 1], call.read_args[slot + 2] };
        slot += 3;
    }
    for (auto & r : result.inputs) {
        r = { call.read_args[slot], call.read_args[slot + 1] };
        slot += 2;
    }
    result.parameters.assign(call.read_args.begin() + slot, call.read_args.end());
    return result;
}
}  // namespace cinn::hlir::spe
