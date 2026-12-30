// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <string_view>

namespace spacemit::core {

enum class AxisRule { kPreserve, kBroadcast, kSpecial };
enum class PointwiseFamily { kUnary, kBinary, kLogical, kBitwise, kConvert, kCopy };

// A semantic candidate does not prove dtype, encoding or target support.
// Arity excludes Clip bounds, scales, zero points and other parameter slots.
struct PointwiseOpDescriptor {
    std::string_view pir_name;
    PointwiseFamily  family;
    unsigned         data_arity;
    AxisRule         axis_rule;
    bool             default_elementwise;
    bool             tile_elementwise;
    bool             default_qdq;
    bool             tile_qdq;
    bool             native_qdq;
    const char *     opcode;
};

// Project the same spelling onto the emitted enum token and the typed
// enumerator used by dispatch. No PIR or kernel headers are required here.
// Unary columns: PIR suffix, opcode, Tile axis rule, Default, Tile, Default QDQ, Tile QDQ, native QDQ.
// clang-format off
#define SPINE_POINTWISE_UNARY(X)                                                         \
    X(relu,         Relu,        kPreserve, true,  true,  true,  false, true)            \
    X(leaky_relu,   LeakyRelu,   kSpecial,  true,  false, true,  false, true)            \
    X(hard_sigmoid, HardSigmoid, kPreserve, true,  true,  true,  false, true)            \
    X(hard_swish,   HardSwish,   kPreserve, true,  true,  true,  true,  true)            \
    X(sigmoid,      Sigmoid,     kPreserve, true,  true,  true,  true,  true)            \
    X(swish,        Swish,       kPreserve, true,  true,  true,  true,  true)            \
    X(gelu,         GeluErf,     kPreserve, true,  true,  true,  true,  true)            \
    X(elu,          Elu,         kSpecial,  true,  false, true,  false, true)            \
    X(celu,         Celu,        kSpecial,  true,  false, true,  false, false)           \
    X(selu,         Selu,        kSpecial,  true,  false, true,  false, false)           \
    X(clip,         Clip,        kPreserve, true,  true,  true,  true,  true)            \
    X(sqrt,         Sqrt,        kPreserve, true,  true,  true,  false, false)           \
    X(rsqrt,        RSqrt,       kSpecial,  true,  false, true,  false, false)           \
    X(abs,          Abs,         kPreserve, true,  true,  true,  false, true)            \
    X(neg,          Neg,         kPreserve, true,  true,  true,  false, false)           \
    X(log,          Log,         kPreserve, true,  true,  true,  false, false)           \
    X(erf,          Erf,         kPreserve, true,  true,  true,  false, true)            \
    X(reciprocal,   Reciprocal,  kSpecial,  true,  false, true,  false, false)           \
    X(softplus,     Softplus,    kPreserve, true,  true,  true,  false, false)           \
    X(softsign,     Softsign,    kSpecial,  true,  false, true,  false, false)           \
    X(sin,          Sin,         kPreserve, true,  true,  true,  false, false)           \
    X(cos,          Cos,         kPreserve, true,  true,  true,  false, false)           \
    X(tan,          Tan,         kSpecial,  true,  false, true,  false, false)           \
    X(sinh,         Sinh,        kSpecial,  true,  false, true,  false, false)           \
    X(cosh,         Cosh,        kSpecial,  true,  false, true,  false, false)           \
    X(tanh,         Tanh,        kPreserve, true,  true,  true,  false, true)            \
    X(floor,        Floor,       kSpecial,  true,  false, true,  false, false)           \
    X(ceil,             Ceil,            kSpecial,  true,  false, true,  false, false)           \
    X(exp,              Exp,             kPreserve, true,  true,  true,  false, false)           \
    X(round,            Round,           kPreserve, true,  true,  true,  false, false)           \
    X(sign,             Sign,            kPreserve, true,  true,  true,  false, false)           \
    X(mish,             Mish,            kPreserve, true,  true,  true,  false, false)           \
    X(shrink,           Shrink,          kPreserve, true,  true,  true,  false, false)           \
    X(thresholded_relu, ThresholdedRelu, kPreserve, true,  true,  true,  false, false)           \
    X(expm1,            Expm1,           kPreserve, true,  true,  true,  false, false)           \
    X(log1p,            Log1p,           kPreserve, true,  true,  true,  false, false)

// Binary columns: PIR suffix, opcode, Default QDQ, Tile QDQ, native QDQ.
#define SPINE_POINTWISE_BINARY(X)             \
    X(add,      ADD,      true,  true,  true)  \
    X(subtract, SUB,      true,  false, false) \
    X(multiply, MUL,      true,  true,  true)  \
    X(divide,   DIV,      true,  false, false) \
    X(pow,      POW,      true,  false, false) \
    X(mod,      ModFloor, true,  false, false) \
    X(prelu,    PReLU,    true,  false, true)  \
    X(geglu,    GegluErf, false, false, false) \
    X(swiglu,   Swiglu,   false, false, false)

#define SPINE_POINTWISE_LOGICAL(X)         \
    X(logical_not, Not, 1, kPreserve)      \
    X(logical_and, And, 2, kBroadcast)     \
    X(logical_or,  Or,  2, kBroadcast)     \
    X(logical_xor, Xor, 2, kBroadcast)
#define SPINE_POINTWISE_BITWISE(X)                \
    X(bitwise_not,         Not,        1, kPreserve)  \
    X(bitwise_and,         And,        2, kBroadcast) \
    X(bitwise_or,          Or,         2, kBroadcast) \
    X(bitwise_xor,         Xor,        2, kBroadcast) \
    X(bitwise_left_shift,  ShiftLeft,  2, kBroadcast) \
    X(bitwise_right_shift, ShiftRight, 2, kBroadcast)

inline constexpr PointwiseOpDescriptor kPointwiseOps[] = {
#define UNARY_ROW(name, op, rule, def, tile, dq, tq, native) \
    { "pd_op." #name, PointwiseFamily::kUnary, 1, AxisRule::rule, def, tile, dq, tq, native, #op },
    SPINE_POINTWISE_UNARY(UNARY_ROW)
#undef UNARY_ROW
#define BINARY_ROW(name, op, dq, tq, native) \
    { "pd_op." #name, PointwiseFamily::kBinary, 2, AxisRule::kBroadcast, true, true, dq, tq, native, #op },
    SPINE_POINTWISE_BINARY(BINARY_ROW)
#undef BINARY_ROW
#define LOGICAL_ROW(name, op, arity, rule) \
    { "pd_op." #name, PointwiseFamily::kLogical, arity, AxisRule::rule, true, true, false, false, false, #op },
    SPINE_POINTWISE_LOGICAL(LOGICAL_ROW)
#undef LOGICAL_ROW
#define BITWISE_ROW(name, op, arity, rule) \
    { "pd_op." #name, PointwiseFamily::kBitwise, arity, AxisRule::rule, true, true, false, false, false, #op },
    SPINE_POINTWISE_BITWISE(BITWISE_ROW)
#undef BITWISE_ROW
    { "pd_op.quantize_linear",   PointwiseFamily::kConvert, 1, AxisRule::kPreserve, false, true,  false, false, false, "" },
    { "pd_op.dequantize_linear", PointwiseFamily::kConvert, 1, AxisRule::kPreserve, false, true,  false, false, false, "" },
    { "pd_op.requantize_linear", PointwiseFamily::kConvert, 1, AxisRule::kPreserve, false, false, false, false, false, "" },
    { "pd_op.cast",              PointwiseFamily::kConvert, 1, AxisRule::kPreserve, false, false, false, false, false, "" },
    { "pd_op.copy",              PointwiseFamily::kCopy,    1, AxisRule::kPreserve, false, false, false, false, false, "" },
};
// clang-format on

constexpr const PointwiseOpDescriptor * FindPointwise(std::string_view name) {
    for (const auto & op : kPointwiseOps) {
        if (op.pir_name == name) {
            return &op;
        }
    }
    return nullptr;
}

// The family determines the enum type. The GELU and GeGLU tanh variants are
// resolved by the consumer from their attribute or lowered tag, never as a
// second PIR name.
#define SPINE_OPCODE(name, op, ...) \
    if (semantic == "pd_op." #name) \
        return static_cast<int>(Enum::op);

template <typename Enum> constexpr int UnaryOpcode(std::string_view semantic) {
    SPINE_POINTWISE_UNARY(SPINE_OPCODE)
    return static_cast<int>(Enum::UNARY_NONE);
}

template <typename Enum> constexpr int BinaryOpcode(std::string_view semantic) {
    SPINE_POINTWISE_BINARY(SPINE_OPCODE)
    return static_cast<int>(Enum::BINARY_NONE);
}

template <typename Enum> constexpr int LogicalOpcode(std::string_view semantic) {
    SPINE_POINTWISE_LOGICAL(SPINE_OPCODE)
    return -1;
}

template <typename Enum> constexpr int BitwiseOpcode(std::string_view semantic) {
    SPINE_POINTWISE_BITWISE(SPINE_OPCODE)
    return -1;
}

#undef SPINE_OPCODE
#undef SPINE_POINTWISE_UNARY
#undef SPINE_POINTWISE_BINARY
#undef SPINE_POINTWISE_LOGICAL
#undef SPINE_POINTWISE_BITWISE

}  // namespace spacemit::core
