// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/operator_item.h"
#include "spe_kernel_artifacts.h"

#include <cstring>

namespace spacemit::operator_impl::detail {
namespace {
namespace artifacts = cinn::backends;
using U             = sk::spe_unary_op;
using B             = sk::spe_binary_op;
using L             = ext::spe_logical_op;
using BW            = ext::spe_bitwise_op;
using N             = sk::spe_nary_op;
using Ns            = artifacts::SpeKernelNs;

int KernelDType(DLDataType dtype) {
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kFloat32):
            return static_cast<int>(artifacts::SpeKernelDType::kFloat32);
        case core::DTypeKey(core::dtype::kFloat16):
            return static_cast<int>(artifacts::SpeKernelDType::kFloat16);
        case core::DTypeKey(core::dtype::kFloat64):
            return static_cast<int>(artifacts::SpeKernelDType::kFloat64);
        case core::DTypeKey(core::dtype::kInt8):
            return static_cast<int>(artifacts::SpeKernelDType::kInt8);
        case core::DTypeKey(core::dtype::kUInt8):
            return static_cast<int>(artifacts::SpeKernelDType::kUInt8);
        case core::DTypeKey(core::dtype::kBool):
            return static_cast<int>(artifacts::SpeKernelDType::kBool);
        case core::DTypeKey(core::dtype::kInt16):
            return static_cast<int>(artifacts::SpeKernelDType::kInt16);
        case core::DTypeKey(core::dtype::kUInt16):
            return static_cast<int>(artifacts::SpeKernelDType::kUInt16);
        case core::DTypeKey(core::dtype::kInt32):
            return static_cast<int>(artifacts::SpeKernelDType::kInt32);
        case core::DTypeKey(core::dtype::kUInt32):
            return static_cast<int>(artifacts::SpeKernelDType::kUInt32);
        case core::DTypeKey(core::dtype::kInt64):
            return static_cast<int>(artifacts::SpeKernelDType::kInt64);
        case core::DTypeKey(core::dtype::kUInt64):
            return static_cast<int>(artifacts::SpeKernelDType::kUInt64);
        default:
            SPINE_THROW_INVALID_ARGUMENT("unsupported Default pointwise dtype");
    }
}

#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
#define SPINE_2D_KERNEL(scope, kernel, ...) \
    (ns.arch == artifacts::SpeKernelArch::kRvv ? &scope::rvv::kernel<__VA_ARGS__> : &scope::scalar::kernel<__VA_ARGS__>)
#else
#define SPINE_2D_KERNEL(scope, kernel, ...) &scope::scalar::kernel<__VA_ARGS__>
#endif

template <typename I, typename O> Quantize2DFunction QuantizeKernel(Ns ns, DLDataType division) {
    UNUSED_PARAMETER(ns);
    if (division == core::dtype::kFloat16) {
        return SPINE_2D_KERNEL(sk, spe_quantize_2d, I, O, _spe_fp16_);
    }
    if (division == core::dtype::kFloat32) {
        return SPINE_2D_KERNEL(sk, spe_quantize_2d, I, O, float);
    }
    return SPINE_2D_KERNEL(sk, spe_quantize_2d, I, O);
}

template <typename T> Unary2DFunction UnaryKernel(Ns ns, U op) {
    UNUSED_PARAMETER(ns);
    switch (op) {
        case U::Relu:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Relu);
        case U::LeakyRelu:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::LeakyRelu);
        case U::Tanh:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Tanh);
        case U::Sigmoid:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Sigmoid);
        case U::HardSigmoid:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::HardSigmoid);
        case U::Swish:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Swish);
        case U::HardSwish:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::HardSwish);
        case U::Elu:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Elu);
        case U::Selu:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Selu);
        case U::GeluTanh:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::GeluTanh);
        case U::GeluErf:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::GeluErf);
        case U::Exp:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Exp);
        case U::Round:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Round);
        case U::Sign:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Sign);
        case U::Mish:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Mish);
        case U::Shrink:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Shrink);
        case U::ThresholdedRelu:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::ThresholdedRelu);
        case U::Sqrt:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Sqrt);
        case U::Reciprocal:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Reciprocal);
        case U::RSqrt:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::RSqrt);
        case U::Abs:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Abs);
        case U::Neg:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Neg);
        case U::Log:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Log);
        case U::Sin:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Sin);
        case U::Cos:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Cos);
        case U::Erf:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Erf);
        case U::Celu:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Celu);
        case U::Softplus:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Softplus);
        case U::Softsign:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Softsign);
        case U::Tan:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Tan);
        case U::Sinh:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Sinh);
        case U::Cosh:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Cosh);
        case U::Floor:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Floor);
        case U::Ceil:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Ceil);
        case U::Expm1:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Expm1);
        case U::Log1p:
            return SPINE_2D_KERNEL(sk, spe_unary_2d, T, T, U::Log1p);
        default:
            SPINE_THROW_INVALID_ARGUMENT("unavailable Default unary 2D instance");
    }
}

template <typename T> Binary2DFunction BinaryKernel(Ns ns, B op) {
    UNUSED_PARAMETER(ns);
    if constexpr (std::is_integral_v<T>) {
        if constexpr (std::is_same_v<T, int32_t> || std::is_same_v<T, int64_t>) {
            switch (op) {
                case B::ADD:
                    return SPINE_2D_KERNEL(sk, spe_binary_2d, T, T, T, B::ADD);
                case B::SUB:
                    return SPINE_2D_KERNEL(sk, spe_binary_2d, T, T, T, B::SUB);
                case B::MUL:
                    return SPINE_2D_KERNEL(sk, spe_binary_2d, T, T, T, B::MUL);
                case B::DIV:
                    return SPINE_2D_KERNEL(sk, spe_binary_2d, T, T, T, B::DIV);
                case B::POW:
                    return &sk::scalar::spe_binary_2d<T, T, T, B::POW>;
                case B::ModFloor:
                    return SPINE_2D_KERNEL(sk, spe_binary_2d, T, T, T, B::ModFloor);
                case B::ModTrunc:
                    return SPINE_2D_KERNEL(sk, spe_binary_2d, T, T, T, B::ModTrunc);
                default:
                    SPINE_THROW_INVALID_ARGUMENT("unavailable Default integer binary 2D instance");
            }
        } else {
            switch (op) {
                case B::ModFloor:
                    return SPINE_2D_KERNEL(sk, spe_binary_2d, T, T, T, B::ModFloor);
                case B::ModTrunc:
                    return SPINE_2D_KERNEL(sk, spe_binary_2d, T, T, T, B::ModTrunc);
                default:
                    SPINE_THROW_INVALID_ARGUMENT("unavailable Default integer binary 2D instance");
            }
        }
    } else {
        switch (op) {
            case B::ADD:
                return SPINE_2D_KERNEL(sk, spe_binary_2d, T, T, T, B::ADD);
            case B::SUB:
                return SPINE_2D_KERNEL(sk, spe_binary_2d, T, T, T, B::SUB);
            case B::MUL:
                return SPINE_2D_KERNEL(sk, spe_binary_2d, T, T, T, B::MUL);
            case B::MUL_ADD:
                return SPINE_2D_KERNEL(sk, spe_binary_2d, T, T, T, B::MUL_ADD);
            case B::DIV:
                return SPINE_2D_KERNEL(sk, spe_binary_2d, T, T, T, B::DIV);
            case B::POW:
                return SPINE_2D_KERNEL(sk, spe_binary_2d, T, T, T, B::POW);
            case B::ModTrunc:
                return SPINE_2D_KERNEL(sk, spe_binary_2d, T, T, T, B::ModTrunc);
            case B::PReLU:
                return SPINE_2D_KERNEL(sk, spe_binary_2d, T, T, T, B::PReLU);
            case B::GegluErf:
                return SPINE_2D_KERNEL(sk, spe_binary_2d, T, T, T, B::GegluErf);
            case B::GegluTanh:
                return SPINE_2D_KERNEL(sk, spe_binary_2d, T, T, T, B::GegluTanh);
            case B::Swiglu:
                return SPINE_2D_KERNEL(sk, spe_binary_2d, T, T, T, B::Swiglu);
            default:
                SPINE_THROW_INVALID_ARGUMENT("unavailable Default binary 2D instance");
        }
    }
}

template <typename I> Cast2DFunction SelectCastFrom(Ns ns, DLDataType output) {
    UNUSED_PARAMETER(ns);
    switch (core::DTypeKey(output)) {
        case core::DTypeKey(core::dtype::kBool):
            return SPINE_2D_KERNEL(sk, spe_cast_2d, I, bool);
        case core::DTypeKey(core::dtype::kInt8):
            return SPINE_2D_KERNEL(sk, spe_cast_2d, I, int8_t);
        case core::DTypeKey(core::dtype::kUInt8):
            return SPINE_2D_KERNEL(sk, spe_cast_2d, I, uint8_t);
        case core::DTypeKey(core::dtype::kInt16):
            return SPINE_2D_KERNEL(sk, spe_cast_2d, I, int16_t);
        case core::DTypeKey(core::dtype::kUInt16):
            return SPINE_2D_KERNEL(sk, spe_cast_2d, I, uint16_t);
        case core::DTypeKey(core::dtype::kInt32):
            return SPINE_2D_KERNEL(sk, spe_cast_2d, I, int32_t);
        case core::DTypeKey(core::dtype::kUInt32):
            return SPINE_2D_KERNEL(sk, spe_cast_2d, I, uint32_t);
        case core::DTypeKey(core::dtype::kInt64):
            return SPINE_2D_KERNEL(sk, spe_cast_2d, I, int64_t);
        case core::DTypeKey(core::dtype::kUInt64):
            return SPINE_2D_KERNEL(sk, spe_cast_2d, I, uint64_t);
        case core::DTypeKey(core::dtype::kFloat16):
            return SPINE_2D_KERNEL(sk, spe_cast_2d, I, _spe_fp16_);
        case core::DTypeKey(core::dtype::kFloat32):
            return SPINE_2D_KERNEL(sk, spe_cast_2d, I, float);
        case core::DTypeKey(core::dtype::kFloat64):
            return SPINE_2D_KERNEL(sk, spe_cast_2d, I, double);
        default:
            SPINE_THROW_INVALID_ARGUMENT("unavailable Default cast 2D output dtype");
    }
}

template <typename T, bool UseRvv>
void RunClip2D(void *       in,
               int64_t      in_offset,
               int64_t      in_stride,
               void *       out,
               int64_t      out_offset,
               int64_t      out_stride,
               int64_t      x0,
               int64_t      x1,
               const void * min_ptr,
               const void * max_ptr) {
    T minimum{};
    T maximum{};
    std::memcpy(&minimum, min_ptr, sizeof(T));
    std::memcpy(&maximum, max_ptr, sizeof(T));
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
    if constexpr (UseRvv) {
        sk::rvv::spe_clip_2d<T>(in, in_offset, in_stride, out, out_offset, out_stride, x0, x1, minimum, maximum);
        return;
    }
#endif
    sk::scalar::spe_clip_2d<T>(in, in_offset, in_stride, out, out_offset, out_stride, x0, x1, minimum, maximum);
}

template <typename T> Clip2DFunction ClipKernel(Ns ns) {
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
    if (ns.arch == artifacts::SpeKernelArch::kRvv) {
        return &RunClip2D<T, true>;
    }
#else
    UNUSED_PARAMETER(ns);
#endif
    return &RunClip2D<T, false>;
}

template <typename T> BitwiseBinary2DFunction BitwiseBinaryKernel(Ns ns, BW op) {
    UNUSED_PARAMETER(ns);
    switch (op) {
        case BW::And:
            return SPINE_2D_KERNEL(ext, spe_bitwise_binary_2d, T, BW::And);
        case BW::Or:
            return SPINE_2D_KERNEL(ext, spe_bitwise_binary_2d, T, BW::Or);
        case BW::Xor:
            return SPINE_2D_KERNEL(ext, spe_bitwise_binary_2d, T, BW::Xor);
        case BW::ShiftLeft:
            if constexpr (std::is_unsigned_v<T>) {
                return SPINE_2D_KERNEL(ext, spe_bitwise_binary_2d, T, BW::ShiftLeft);
            }
            break;
        case BW::ShiftRight:
            if constexpr (std::is_unsigned_v<T>) {
                return SPINE_2D_KERNEL(ext, spe_bitwise_binary_2d, T, BW::ShiftRight);
            }
            break;
        default:
            break;
    }
    SPINE_THROW_INVALID_ARGUMENT("unavailable Default bitwise binary 2D op");
}

template <typename T> Nary2DFunction NaryKernel(Ns ns, N op) {
    UNUSED_PARAMETER(ns);
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, _spe_fp16_>) {
        switch (op) {
            case N::Sum:
                return SPINE_2D_KERNEL(ext, spe_nary_2d, T, N::Sum);
            case N::Mean:
                return SPINE_2D_KERNEL(ext, spe_nary_2d, T, N::Mean);
            case N::Max:
                return SPINE_2D_KERNEL(ext, spe_nary_2d, T, N::Max);
            case N::Min:
                return SPINE_2D_KERNEL(ext, spe_nary_2d, T, N::Min);
            default:
                SPINE_THROW_INVALID_ARGUMENT("unavailable Default floating n-ary 2D op");
        }
    } else {
        switch (op) {
            case N::Max:
                return SPINE_2D_KERNEL(ext, spe_nary_2d, T, N::Max);
            case N::Min:
                return SPINE_2D_KERNEL(ext, spe_nary_2d, T, N::Min);
            default:
                SPINE_THROW_INVALID_ARGUMENT("unavailable Default integer n-ary 2D op");
        }
    }
}
}  // namespace

sk::spe_binary_op BinaryOperation(std::string_view kind) {
    const auto op = static_cast<sk::spe_binary_op>(artifacts::SpeKernelBinaryOpId(kind));
    if (op == sk::spe_binary_op::BINARY_NONE) {
        SPINE_THROW_INVALID_ARGUMENT("unsupported native binary operation: {}", kind);
    }
    return op;
}

sk::spe_nary_op NaryOperation(std::string_view kind) {
    const auto op = static_cast<sk::spe_nary_op>(artifacts::SpeKernelNaryOpId(kind));
    if (op == sk::spe_nary_op::NARY_NONE) {
        SPINE_THROW_INVALID_ARGUMENT("unsupported native n-ary operation: {}", kind);
    }
    return op;
}

Unary2DFunction SelectUnary2D(uint64_t arch, DLDataType dtype, U op) {
    const auto ns = artifacts::SelectSpeUnary2DNs(arch, KernelDType(dtype), KernelDType(dtype), static_cast<int>(op));
    if (dtype == core::dtype::kFloat32) {
        return UnaryKernel<float>(ns, op);
    }
    if (dtype == core::dtype::kFloat16) {
        return UnaryKernel<_spe_fp16_>(ns, op);
    }
    if (op == U::Abs) {
        UNUSED_PARAMETER(ns);
        switch (core::DTypeKey(dtype)) {
            case core::DTypeKey(core::dtype::kFloat64):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, double, double, U::Abs);
            case core::DTypeKey(core::dtype::kInt8):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, int8_t, int8_t, U::Abs);
            case core::DTypeKey(core::dtype::kUInt8):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, uint8_t, uint8_t, U::Abs);
            case core::DTypeKey(core::dtype::kInt16):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, int16_t, int16_t, U::Abs);
            case core::DTypeKey(core::dtype::kUInt16):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, uint16_t, uint16_t, U::Abs);
            case core::DTypeKey(core::dtype::kInt32):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, int32_t, int32_t, U::Abs);
            case core::DTypeKey(core::dtype::kUInt32):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, uint32_t, uint32_t, U::Abs);
            case core::DTypeKey(core::dtype::kInt64):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, int64_t, int64_t, U::Abs);
            case core::DTypeKey(core::dtype::kUInt64):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, uint64_t, uint64_t, U::Abs);
            default:
                break;
        }
    }
    if (op == U::Sign) {
        UNUSED_PARAMETER(ns);
        switch (core::DTypeKey(dtype)) {
            case core::DTypeKey(core::dtype::kInt8):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, int8_t, int8_t, U::Sign);
            case core::DTypeKey(core::dtype::kUInt8):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, uint8_t, uint8_t, U::Sign);
            case core::DTypeKey(core::dtype::kInt16):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, int16_t, int16_t, U::Sign);
            case core::DTypeKey(core::dtype::kUInt16):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, uint16_t, uint16_t, U::Sign);
            case core::DTypeKey(core::dtype::kInt32):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, int32_t, int32_t, U::Sign);
            case core::DTypeKey(core::dtype::kUInt32):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, uint32_t, uint32_t, U::Sign);
            case core::DTypeKey(core::dtype::kInt64):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, int64_t, int64_t, U::Sign);
            case core::DTypeKey(core::dtype::kUInt64):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, uint64_t, uint64_t, U::Sign);
            default:
                break;
        }
    }
    if (op == U::Shrink) {
        UNUSED_PARAMETER(ns);
        switch (core::DTypeKey(dtype)) {
            case core::DTypeKey(core::dtype::kInt8):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, int8_t, int8_t, U::Shrink);
            case core::DTypeKey(core::dtype::kUInt8):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, uint8_t, uint8_t, U::Shrink);
            case core::DTypeKey(core::dtype::kInt16):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, int16_t, int16_t, U::Shrink);
            case core::DTypeKey(core::dtype::kUInt16):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, uint16_t, uint16_t, U::Shrink);
            case core::DTypeKey(core::dtype::kInt32):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, int32_t, int32_t, U::Shrink);
            case core::DTypeKey(core::dtype::kUInt32):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, uint32_t, uint32_t, U::Shrink);
            case core::DTypeKey(core::dtype::kInt64):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, int64_t, int64_t, U::Shrink);
            case core::DTypeKey(core::dtype::kUInt64):
                return SPINE_2D_KERNEL(sk, spe_unary_2d, uint64_t, uint64_t, U::Shrink);
            default:
                break;
        }
    }
    SPINE_THROW_INVALID_ARGUMENT("Default unary kernel unavailable for dtype");
}

UnaryInt8_2DFunction SelectUnaryInt8_2D(uint64_t arch, U op) {
    const auto ns = artifacts::SelectSpeUnary2DQuantizeNs(arch, KernelDType(core::dtype::kInt8),
                                                          KernelDType(core::dtype::kInt8), static_cast<int>(op));
    UNUSED_PARAMETER(ns);
    switch (op) {
        case U::Relu:
            return SPINE_2D_KERNEL(sk, spe_unary_2d_quantize, int8_t, int8_t, U::Relu);
        case U::LeakyRelu:
            return SPINE_2D_KERNEL(sk, spe_unary_2d_quantize, int8_t, int8_t, U::LeakyRelu);
        case U::Tanh:
            return SPINE_2D_KERNEL(sk, spe_unary_2d_quantize, int8_t, int8_t, U::Tanh);
        case U::Sigmoid:
            return SPINE_2D_KERNEL(sk, spe_unary_2d_quantize, int8_t, int8_t, U::Sigmoid);
        case U::Clip:
            return SPINE_2D_KERNEL(sk, spe_unary_2d_quantize, int8_t, int8_t, U::Clip);
        case U::HardSigmoid:
            return SPINE_2D_KERNEL(sk, spe_unary_2d_quantize, int8_t, int8_t, U::HardSigmoid);
        case U::Swish:
            return SPINE_2D_KERNEL(sk, spe_unary_2d_quantize, int8_t, int8_t, U::Swish);
        case U::HardSwish:
            return SPINE_2D_KERNEL(sk, spe_unary_2d_quantize, int8_t, int8_t, U::HardSwish);
        case U::Elu:
            return SPINE_2D_KERNEL(sk, spe_unary_2d_quantize, int8_t, int8_t, U::Elu);
        case U::GeluTanh:
            return SPINE_2D_KERNEL(sk, spe_unary_2d_quantize, int8_t, int8_t, U::GeluTanh);
        case U::GeluErf:
            return SPINE_2D_KERNEL(sk, spe_unary_2d_quantize, int8_t, int8_t, U::GeluErf);
        case U::Abs:
            return SPINE_2D_KERNEL(sk, spe_unary_2d_quantize, int8_t, int8_t, U::Abs);
        case U::Erf:
            return SPINE_2D_KERNEL(sk, spe_unary_2d_quantize, int8_t, int8_t, U::Erf);
        default:
            SPINE_THROW_INVALID_ARGUMENT("unavailable Default INT8 unary 2D instance");
    }
}

Binary2DFunction SelectBinary2D(uint64_t arch, DLDataType dtype, B op) {
    const int  type = KernelDType(dtype);
    const auto ns   = artifacts::SelectSpeBinary2DNs(arch, type, type, type, static_cast<int>(op));
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kFloat32):
            return BinaryKernel<float>(ns, op);
        case core::DTypeKey(core::dtype::kFloat16):
            return BinaryKernel<_spe_fp16_>(ns, op);
        case core::DTypeKey(core::dtype::kInt8):
            return BinaryKernel<int8_t>(ns, op);
        case core::DTypeKey(core::dtype::kUInt8):
            return BinaryKernel<uint8_t>(ns, op);
        case core::DTypeKey(core::dtype::kInt16):
            return BinaryKernel<int16_t>(ns, op);
        case core::DTypeKey(core::dtype::kUInt16):
            return BinaryKernel<uint16_t>(ns, op);
        case core::DTypeKey(core::dtype::kInt32):
            return BinaryKernel<int32_t>(ns, op);
        case core::DTypeKey(core::dtype::kUInt32):
            return BinaryKernel<uint32_t>(ns, op);
        case core::DTypeKey(core::dtype::kInt64):
            return BinaryKernel<int64_t>(ns, op);
        case core::DTypeKey(core::dtype::kUInt64):
            return BinaryKernel<uint64_t>(ns, op);
        default:
            SPINE_THROW_INVALID_ARGUMENT("unavailable Default binary 2D dtype");
    }
}

BinaryInt8_2DFunction SelectBinaryInt8_2D(uint64_t arch, B op) {
    const int  type = KernelDType(core::dtype::kInt8);
    const auto ns   = artifacts::SelectSpeBinary2DQuantizeNs(arch, type, type, type, static_cast<int>(op));
    UNUSED_PARAMETER(ns);
    switch (op) {
        case B::ADD:
            return SPINE_2D_KERNEL(sk, spe_binary_2d_quantize, int8_t, int8_t, int8_t, B::ADD);
        case B::MUL:
            return SPINE_2D_KERNEL(sk, spe_binary_2d_quantize, int8_t, int8_t, int8_t, B::MUL);
        case B::PReLU:
            return SPINE_2D_KERNEL(sk, spe_binary_2d_quantize, int8_t, int8_t, int8_t, B::PReLU);
        default:
            SPINE_THROW_INVALID_ARGUMENT("unavailable Default INT8 binary 2D instance");
    }
}

Cast2DFunction SelectCast2D(uint64_t arch, DLDataType input, DLDataType output) {
    const auto ns = artifacts::SelectSpeCast2DNs(arch, KernelDType(input), KernelDType(output));
    switch (core::DTypeKey(input)) {
        case core::DTypeKey(core::dtype::kBool):
            return SelectCastFrom<bool>(ns, output);
        case core::DTypeKey(core::dtype::kInt8):
            return SelectCastFrom<int8_t>(ns, output);
        case core::DTypeKey(core::dtype::kUInt8):
            return SelectCastFrom<uint8_t>(ns, output);
        case core::DTypeKey(core::dtype::kInt16):
            return SelectCastFrom<int16_t>(ns, output);
        case core::DTypeKey(core::dtype::kUInt16):
            return SelectCastFrom<uint16_t>(ns, output);
        case core::DTypeKey(core::dtype::kInt32):
            return SelectCastFrom<int32_t>(ns, output);
        case core::DTypeKey(core::dtype::kUInt32):
            return SelectCastFrom<uint32_t>(ns, output);
        case core::DTypeKey(core::dtype::kInt64):
            return SelectCastFrom<int64_t>(ns, output);
        case core::DTypeKey(core::dtype::kUInt64):
            return SelectCastFrom<uint64_t>(ns, output);
        case core::DTypeKey(core::dtype::kFloat16):
            return SelectCastFrom<_spe_fp16_>(ns, output);
        case core::DTypeKey(core::dtype::kFloat32):
            return SelectCastFrom<float>(ns, output);
        case core::DTypeKey(core::dtype::kFloat64):
            return SelectCastFrom<double>(ns, output);
        default:
            SPINE_THROW_INVALID_ARGUMENT("unavailable Default cast 2D input dtype");
    }
}

Clip2DFunction SelectClip2D(uint64_t arch, DLDataType dtype) {
    const auto ns = artifacts::SelectSpeClip2DNs(arch, KernelDType(dtype));
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kInt8):
            return ClipKernel<int8_t>(ns);
        case core::DTypeKey(core::dtype::kUInt8):
            return ClipKernel<uint8_t>(ns);
        case core::DTypeKey(core::dtype::kInt16):
            return ClipKernel<int16_t>(ns);
        case core::DTypeKey(core::dtype::kUInt16):
            return ClipKernel<uint16_t>(ns);
        case core::DTypeKey(core::dtype::kInt32):
            return ClipKernel<int32_t>(ns);
        case core::DTypeKey(core::dtype::kUInt32):
            return ClipKernel<uint32_t>(ns);
        case core::DTypeKey(core::dtype::kInt64):
            return ClipKernel<int64_t>(ns);
        case core::DTypeKey(core::dtype::kUInt64):
            return ClipKernel<uint64_t>(ns);
        case core::DTypeKey(core::dtype::kFloat16):
            return ClipKernel<_spe_fp16_>(ns);
        case core::DTypeKey(core::dtype::kFloat32):
            return ClipKernel<float>(ns);
        case core::DTypeKey(core::dtype::kFloat64):
            return ClipKernel<double>(ns);
        default:
            SPINE_THROW_INVALID_ARGUMENT("unavailable Default clip 2D dtype");
    }
}

LogicalUnary2DFunction SelectLogicalUnary2D(uint64_t arch, L op) {
    const auto ns = artifacts::SelectSpeLogicalUnary2DNs(arch, static_cast<int>(op));
    UNUSED_PARAMETER(ns);
    if (op == L::Not) {
        return SPINE_2D_KERNEL(ext, spe_logical_unary_2d, L::Not);
    }
    SPINE_THROW_INVALID_ARGUMENT("unavailable Default logical unary 2D op");
}

LogicalBinary2DFunction SelectLogicalBinary2D(uint64_t arch, L op) {
    const auto ns = artifacts::SelectSpeLogicalBinary2DNs(arch, static_cast<int>(op));
    UNUSED_PARAMETER(ns);
    switch (op) {
        case L::And:
            return SPINE_2D_KERNEL(ext, spe_logical_binary_2d, L::And);
        case L::Or:
            return SPINE_2D_KERNEL(ext, spe_logical_binary_2d, L::Or);
        case L::Xor:
            return SPINE_2D_KERNEL(ext, spe_logical_binary_2d, L::Xor);
        default:
            SPINE_THROW_INVALID_ARGUMENT("unavailable Default logical binary 2D op");
    }
}

BitwiseUnary2DFunction SelectBitwiseUnary2D(uint64_t arch, DLDataType dtype, BW op) {
    const auto ns = artifacts::SelectSpeBitwiseUnary2DNs(arch, KernelDType(dtype), static_cast<int>(op));
    UNUSED_PARAMETER(ns);
    SPINE_EXPECT(op == BW::Not, "unavailable Default bitwise unary 2D op");
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kInt8):
            return SPINE_2D_KERNEL(ext, spe_bitwise_unary_2d, int8_t, BW::Not);
        case core::DTypeKey(core::dtype::kUInt8):
            return SPINE_2D_KERNEL(ext, spe_bitwise_unary_2d, uint8_t, BW::Not);
        case core::DTypeKey(core::dtype::kInt16):
            return SPINE_2D_KERNEL(ext, spe_bitwise_unary_2d, int16_t, BW::Not);
        case core::DTypeKey(core::dtype::kUInt16):
            return SPINE_2D_KERNEL(ext, spe_bitwise_unary_2d, uint16_t, BW::Not);
        case core::DTypeKey(core::dtype::kInt32):
            return SPINE_2D_KERNEL(ext, spe_bitwise_unary_2d, int32_t, BW::Not);
        case core::DTypeKey(core::dtype::kUInt32):
            return SPINE_2D_KERNEL(ext, spe_bitwise_unary_2d, uint32_t, BW::Not);
        case core::DTypeKey(core::dtype::kInt64):
            return SPINE_2D_KERNEL(ext, spe_bitwise_unary_2d, int64_t, BW::Not);
        case core::DTypeKey(core::dtype::kUInt64):
            return SPINE_2D_KERNEL(ext, spe_bitwise_unary_2d, uint64_t, BW::Not);
        default:
            SPINE_THROW_INVALID_ARGUMENT("unavailable Default bitwise unary 2D dtype");
    }
}

BitwiseBinary2DFunction SelectBitwiseBinary2D(uint64_t arch, DLDataType dtype, BW op) {
    const auto ns = artifacts::SelectSpeBitwiseBinary2DNs(arch, KernelDType(dtype), static_cast<int>(op));
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kInt8):
            return BitwiseBinaryKernel<int8_t>(ns, op);
        case core::DTypeKey(core::dtype::kUInt8):
            return BitwiseBinaryKernel<uint8_t>(ns, op);
        case core::DTypeKey(core::dtype::kInt16):
            return BitwiseBinaryKernel<int16_t>(ns, op);
        case core::DTypeKey(core::dtype::kUInt16):
            return BitwiseBinaryKernel<uint16_t>(ns, op);
        case core::DTypeKey(core::dtype::kInt32):
            return BitwiseBinaryKernel<int32_t>(ns, op);
        case core::DTypeKey(core::dtype::kUInt32):
            return BitwiseBinaryKernel<uint32_t>(ns, op);
        case core::DTypeKey(core::dtype::kInt64):
            return BitwiseBinaryKernel<int64_t>(ns, op);
        case core::DTypeKey(core::dtype::kUInt64):
            return BitwiseBinaryKernel<uint64_t>(ns, op);
        default:
            SPINE_THROW_INVALID_ARGUMENT("unavailable Default bitwise binary 2D dtype");
    }
}

Nary2DFunction SelectNary2D(uint64_t arch, DLDataType dtype, N op) {
    const auto ns = artifacts::SelectSpeNary2DNs(arch, KernelDType(dtype), static_cast<int>(op));
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kFloat32):
            return NaryKernel<float>(ns, op);
        case core::DTypeKey(core::dtype::kFloat16):
            return NaryKernel<_spe_fp16_>(ns, op);
        case core::DTypeKey(core::dtype::kInt8):
            return NaryKernel<int8_t>(ns, op);
        case core::DTypeKey(core::dtype::kUInt8):
            return NaryKernel<uint8_t>(ns, op);
        case core::DTypeKey(core::dtype::kInt16):
            return NaryKernel<int16_t>(ns, op);
        case core::DTypeKey(core::dtype::kUInt16):
            return NaryKernel<uint16_t>(ns, op);
        case core::DTypeKey(core::dtype::kInt32):
            return NaryKernel<int32_t>(ns, op);
        case core::DTypeKey(core::dtype::kUInt32):
            return NaryKernel<uint32_t>(ns, op);
        case core::DTypeKey(core::dtype::kInt64):
            return NaryKernel<int64_t>(ns, op);
        case core::DTypeKey(core::dtype::kUInt64):
            return NaryKernel<uint64_t>(ns, op);
        default:
            SPINE_THROW_INVALID_ARGUMENT("unavailable Default n-ary 2D dtype");
    }
}

DLDataType QuantizeDivisionDtype(const OperatorItem & item) {
    const auto dtype = item.GetStringAttribute("quantize_dtype", "");
    if (dtype.empty()) {
        return core::dtype::kUndefined;  // Existing F32 reciprocal arithmetic.
    }
    if (dtype == "float16") {
        return core::dtype::kFloat16;
    }
    SPINE_EXPECT(dtype == "float32", "unsupported Quantize division dtype: {}", dtype);
    return core::dtype::kFloat32;
}

Quantize2DFunction SelectQuantize2D(uint64_t arch, DLDataType input, DLDataType output, DLDataType division) {
    const auto ns =
        division == core::dtype::kUndefined ?
            artifacts::SelectSpeQuantize2DNs(arch, KernelDType(input), KernelDType(output)) :
            artifacts::SelectSpeQuantize2DNs(arch, KernelDType(input), KernelDType(output), KernelDType(division));
    UNUSED_PARAMETER(ns);
    if (input == core::dtype::kFloat32 && output == core::dtype::kInt8) {
        return QuantizeKernel<float, int8_t>(ns, division);
    }
    if (input == core::dtype::kFloat32 && output == core::dtype::kUInt8) {
        return QuantizeKernel<float, uint8_t>(ns, division);
    }
    if (input == core::dtype::kFloat16 && output == core::dtype::kInt8) {
        return QuantizeKernel<_spe_fp16_, int8_t>(ns, division);
    }
    if (input == core::dtype::kFloat16 && output == core::dtype::kUInt8) {
        return QuantizeKernel<_spe_fp16_, uint8_t>(ns, division);
    }
    SPINE_THROW_INVALID_ARGUMENT("unavailable Default quantize 2D instance");
}

Dequantize2DFunction SelectDequantize2D(uint64_t arch, DLDataType input, DLDataType output) {
    const auto ns = artifacts::SelectSpeDequantize2DNs(arch, KernelDType(input), KernelDType(output));
    UNUSED_PARAMETER(ns);
    if (input == core::dtype::kInt8 && output == core::dtype::kFloat32) {
        return SPINE_2D_KERNEL(sk, spe_dequantize_2d, int8_t, float);
    }
    if (input == core::dtype::kUInt8 && output == core::dtype::kFloat32) {
        return SPINE_2D_KERNEL(sk, spe_dequantize_2d, uint8_t, float);
    }
    if (input == core::dtype::kInt16 && output == core::dtype::kFloat32) {
        return SPINE_2D_KERNEL(sk, spe_dequantize_2d, int16_t, float);
    }
    if (input == core::dtype::kInt32 && output == core::dtype::kFloat32) {
        return SPINE_2D_KERNEL(sk, spe_dequantize_2d, int32_t, float);
    }
    if (input == core::dtype::kInt8 && output == core::dtype::kFloat16) {
        return SPINE_2D_KERNEL(sk, spe_dequantize_2d, int8_t, _spe_fp16_);
    }
    if (input == core::dtype::kUInt8 && output == core::dtype::kFloat16) {
        return SPINE_2D_KERNEL(sk, spe_dequantize_2d, uint8_t, _spe_fp16_);
    }
    SPINE_THROW_INVALID_ARGUMENT("unavailable Default dequantize 2D instance");
}

#undef SPINE_2D_KERNEL
}  // namespace spacemit::operator_impl::detail
