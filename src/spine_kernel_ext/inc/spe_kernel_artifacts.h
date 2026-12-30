// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <typeindex>

namespace cinn {
namespace backends {

// Artifact inventory is distinct from the hardware profile: an x86 compiler
// may select a device library without linking or executing its implementations.
inline constexpr uint32_t kSpeKernelRvv  = 1U;
inline constexpr uint32_t kSpeKernelIme1 = 2U;
inline constexpr uint32_t kSpeKernelIme2 = 4U;
uint32_t                  NativeSpeKernelCapabilities();

struct SpeKernelTarget {
    uint64_t arch{ 0 };
    uint32_t capabilities{ NativeSpeKernelCapabilities() };
    SpeKernelTarget() = default;

    // Existing native callers keep their compiled-library capability filtering.
    SpeKernelTarget(uint64_t value) : arch(value) {}

    SpeKernelTarget(uint64_t value, uint32_t caps) : arch(value), capabilities(caps) {}
};

enum class SpeKernelScope : uint8_t {
    kSpeKernel = 0,
    kSpeKernelExt,
};

enum class SpeKernelArch : uint8_t {
    kScalar = 0,
    kRvv,
    kIme1,
    kIme2,
};

struct SpeKernelNs {
    SpeKernelScope scope{ SpeKernelScope::kSpeKernel };
    SpeKernelArch  arch{ SpeKernelArch::kScalar };
};

enum class SpeKernelDType : int {
    kUnknown = 0,
    kInt8,
    kUInt8,
    kInt32,
    kInt64,
    kFloat16,
    kFloat32,
    kFloat64,
    kInt16,
    kBool,
    kUInt16,
    kUInt32,
    kUInt64,
};

// ND valid-tap reductions: exact dtype inventory, geometry remains external.
SpeKernelNs SelectSpePoolNdMaxNcNs(SpeKernelTarget target, int dtype);
SpeKernelNs SelectSpePoolNdAvgNcNs(SpeKernelTarget target, int dtype);
SpeKernelNs SelectSpePoolNdAvgQuantizeNcNs(SpeKernelTarget target, int dtype);

int         SpeKernelDTypeId(std::string_view dtype);
int         SpeKernelUnaryOpId(std::string_view semantic);
int         SpeKernelBinaryOpId(std::string_view semantic);
int         SpeKernelReduceOpId(std::string_view semantic);
int         SpeKernelLogicalOpId(std::string_view semantic);
int         SpeKernelBitwiseOpId(std::string_view semantic);
int         SpeKernelNaryOpId(std::string_view semantic);
std::string SpeNs(SpeKernelNs ns);

// Exact supported ext 2D instances; unsupported dtype/op tuples throw.
bool        SupportsSpeUnary2D(int in_dtype, int out_dtype, int op);
bool        SupportsSpeBinary2D(int lhs_dtype, int rhs_dtype, int out_dtype, int op);
bool        SupportsSpeNary2D(int dtype, int op);
bool        SupportsSpeBinary2DQuantize(int lhs_dtype, int rhs_dtype, int out_dtype, int op);
bool        SupportsSpeQuantize2D(int in_dtype, int out_dtype);
SpeKernelNs SelectSpeUnary2DNs(SpeKernelTarget arch, int in_dtype, int out_dtype, int op);
SpeKernelNs SelectSpeBinary2DNs(SpeKernelTarget arch, int lhs_dtype, int rhs_dtype, int out_dtype, int op);
SpeKernelNs SelectSpeNary2DNs(SpeKernelTarget arch, int dtype, int op);
SpeKernelNs SelectSpeCast2DNs(SpeKernelTarget arch, int in_dtype, int out_dtype);
SpeKernelNs SelectSpeClip2DNs(SpeKernelTarget arch, int dtype);
SpeKernelNs SelectSpeLogicalUnary2DNs(SpeKernelTarget arch, int op);
SpeKernelNs SelectSpeLogicalBinary2DNs(SpeKernelTarget arch, int op);
SpeKernelNs SelectSpeBitwiseUnary2DNs(SpeKernelTarget arch, int dtype, int op);
SpeKernelNs SelectSpeBitwiseBinary2DNs(SpeKernelTarget arch, int dtype, int op);
SpeKernelNs SelectSpeUnary2DQuantizeNs(SpeKernelTarget arch, int in_dtype, int out_dtype, int op);
SpeKernelNs SelectSpeBinary2DQuantizeNs(SpeKernelTarget arch, int lhs_dtype, int rhs_dtype, int out_dtype, int op);
SpeKernelNs SelectSpeQuantize2DNs(SpeKernelTarget arch, int in_dtype, int out_dtype);
SpeKernelNs SelectSpeQuantize2DNs(SpeKernelTarget arch, int in_dtype, int out_dtype, int division_dtype);
SpeKernelNs SelectSpeDequantize2DNs(SpeKernelTarget arch, int in_dtype, int out_dtype);
SpeKernelNs SelectSpeRequantize2DNs(SpeKernelTarget arch, int in_dtype, int out_dtype);

// ConvTranspose kernels: exact scalar/RVV instances, runtime VL.
bool        IsSpeCol2im2dNcSpecialized(int in_dtype, int out_dtype, int kh, int kw, int sh, int sw);
SpeKernelNs SelectSpeCol2im2dNcNs(SpeKernelTarget arch, int in_dtype, int out_dtype, int kh, int kw, int sh, int sw);
SpeKernelNs SelectSpeCol2im2dNcCommonNs(SpeKernelTarget arch, int in_dtype, int out_dtype);
// Read-only inventory checks for specialization. A selector's scalar
// namespace fallback alone does not imply that a template was instantiated.
bool        SupportsSpeConv2dTransposeMmt4dPackWeight(int dtype, int nb, int kb, bool perm_inner);
bool        SupportsSpeConv2dMmt4dPackWeight(int dtype, int nb, int kb, bool perm_inner, bool expanded = false);
bool        SupportsSpeConv2dDirectPackWeight(int dtype, int nb, int kb);
bool        SupportsSpeConv2dDirectPack(int dtype, int mb, int kb);
bool        SupportsSpeConv2dDwPackWeight(int dtype);
bool        SupportsSpeConv2dGdwPackWeight(int dtype);
bool        SupportsSpePack(SpeKernelTarget target, int bytes, int mb, int nb, bool perm_inner, bool perm_outer);
bool        SupportsSpePackSlide(int bytes, int mb, int nb);
bool        SupportsSpeMmt4d(SpeKernelTarget target,
                             int             dtype,
                             int             out,
                             int             mb,
                             int             nb,
                             int             kb,
                             bool            perm_inner,
                             uint64_t        epilogue);
bool        SupportsSpeMmt4dAdd(SpeKernelTarget target,
                                int             dtype,
                                int             out,
                                int             mb,
                                int             nb,
                                int             kb,
                                bool            perm_inner,
                                uint64_t        epilogue);
bool        SupportsSpeDirectConv2d(SpeKernelTarget target,
                                    int             dtype,
                                    int             out,
                                    int             mb,
                                    int             nb,
                                    int             kb,
                                    int             kh,
                                    int             kw,
                                    int             sh,
                                    int             sw,
                                    uint64_t        epilogue);
bool        SupportsSpePool2dNcV2(bool     average,
                                  int      dtype,
                                  int64_t  nb,
                                  int64_t  kh,
                                  int64_t  kw,
                                  int64_t  sh,
                                  int64_t  sw,
                                  int64_t  dh,
                                  int64_t  dw,
                                  uint64_t epilogue);
bool        SupportsSpeMv(int lhs, int rhs, int out, uint64_t epilogue, int nb, int kb, bool perm_inner);

SpeKernelNs SelectSpeConv2dTransposeMmt4dPackWeightNs(SpeKernelTarget arch, int dtype, int nb, int kb, bool perm_inner);
SpeKernelNs SelectSpeConv2dTransposeFinalizeNs(SpeKernelTarget arch, int dtype);
SpeKernelNs SelectSpeConv2dTransposeFinalizeQuantizeNs(SpeKernelTarget arch);

SpeKernelNs SelectSpeConv2dMmt4dPackWeightNs(SpeKernelTarget arch, int dtype, int nb, int kb, bool perm_inner);
SpeKernelNs SelectSpeConv2dExpandMmt4dPackWeightNs(SpeKernelTarget arch, int dtype, int nb, int kb, bool perm_inner);
SpeKernelNs SelectSpeConv2dDirectPackWeightNs(SpeKernelTarget arch, int dtype, int nb, int kb);
SpeKernelNs SelectSpeConv2dDirectPackNs(SpeKernelTarget arch, int dtype, int mb, int kb);
SpeKernelNs SelectSpeDirectConv2dNs(SpeKernelTarget arch, int dtype);
SpeKernelNs SelectSpeConv2dDwPackWeightNs(SpeKernelTarget arch, int dtype);
SpeKernelNs SelectSpeConv2dGdwPackWeightNs(SpeKernelTarget arch, int dtype);
SpeKernelNs SelectSpeIm2col2dNcNs(SpeKernelTarget arch, int dtype, int kh, int kw, int sh, int sw);
// Fixed-geometry ABI is valid only for an explicit scalar instantiation.
// Other convolution geometries must use the runtime-geometry common ABI.
bool        IsSpeIm2col2dNcSpecialized(int dtype, int kh, int kw, int sh, int sw);
// Runtime-geometry im2col: dtype-keyed only (the geometry is a runtime
// argument). RVV where the target carries it; the kernel picks its body from the
// runtime geometry (patch extraction is 1.49-1.95x faster, the rest ~10% behind
// the reference -- doc/benchmark.md).
SpeKernelNs SelectSpeIm2col2dNcCommonNs(SpeKernelTarget arch, int dtype);
// Exact {1,2,4,8}-byte x {INT32,INT64} Gather instances; RVV when target capabilities allow.
SpeKernelNs SelectSpeDeformIm2colPack2dNs(SpeKernelTarget target, int dtype, int mb, int kb, int64_t channels);
SpeKernelNs SelectSpeGatherNs(SpeKernelTarget target, int element_bytes, int index_dtype);
SpeKernelNs SelectSpeWhere1dNs(SpeKernelTarget target, int element_bytes);
SpeKernelNs SelectSpeTileCpyNcNs(SpeKernelTarget arch, int dtype, int rank);
SpeKernelNs SelectSpeResize1dLinearNcNs(SpeKernelTarget arch, int dtype, int nb, int coordinate_mode);
SpeKernelNs SelectSpeResize1dNearestNcNs(SpeKernelTarget arch,
                                         int             dtype,
                                         int             nb,
                                         int             coordinate_mode,
                                         int             nearest_mode);
SpeKernelNs SelectSpeResize3dLinearNcNs(SpeKernelTarget arch, int dtype, int nb, int coordinate_mode);
SpeKernelNs SelectSpeResize3dNearestNcNs(SpeKernelTarget arch,
                                         int             dtype,
                                         int             nb,
                                         int             coordinate_mode,
                                         int             nearest_mode);
SpeKernelNs SelectSpeResize2dLinearNcNs(SpeKernelTarget arch, int dtype, int nb, int coordinate_mode);
SpeKernelNs SelectSpeResize2dNearestNcNs(SpeKernelTarget arch,
                                         int             dtype,
                                         int             nb,
                                         int             coordinate_mode,
                                         int             nearest_mode);
// Row-table DWConv stages weight blocks of these widths on both scalar and RVV.
inline constexpr std::array<int, 4> kDepthwiseChannelBlocks = { 16, 32, 64, 128 };

constexpr bool IsDepthwiseChannelBlock(int64_t nb) {
    for (int block : kDepthwiseChannelBlocks) {
        if (nb == block) {
            return true;
        }
    }
    return false;
}

constexpr int64_t DepthwiseLmul2Capacity(int64_t vlen_bits, int element_bits) {
    const int64_t lanes = 2 * vlen_bits / element_bits;
    const int     limit = kDepthwiseChannelBlocks.back();
    return lanes < limit ? lanes : limit;
}

// The inventory check is target-independent. The selector also enforces the target's LMUL=2 capacity.
bool SupportsSpeConv2dDwNcV2(int dtype, int nb, int kh, int kw, int sh, int sw, int dh, int dw, uint64_t epilogue_type);
bool SupportsSpeConv2dDwNcCommon(int      dtype,
                                 int      nb,
                                 int      kh,
                                 int      kw,
                                 int      sh,
                                 int      sw,
                                 int      dh,
                                 int      dw,
                                 uint64_t epilogue_type);
SpeKernelNs SelectSpeConv2dDwNcV2Ns(SpeKernelTarget arch,
                                    int             dtype,
                                    int             nb,
                                    int             kh,
                                    int             kw,
                                    int             sh,
                                    int             sw,
                                    int             dh,
                                    int             dw,
                                    uint64_t        epilogue_type);
SpeKernelNs SelectSpeConv2dDwNcCommonNs(SpeKernelTarget arch, int dtype, int nb, uint64_t epilogue_type);

// Grouped depthwise (channel_multiplier in {2, 4}) input-channel blocks.
// FP32 stays within {16, 32}; FP16 and INT8 cover {16, 32, 64}.
inline constexpr std::array<int, 3> kGdwChannelBlocks = { 16, 32, 64 };

constexpr bool IsGdwChannelBlock(int64_t nb) {
    for (int block : kGdwChannelBlocks) {
        if (nb == block) {
            return true;
        }
    }
    return false;
}

constexpr bool IsGdwMultiplier(int64_t mult) {
    return mult == 2 || mult == 4;
}

constexpr int64_t GdwChannelCapacity(int64_t vlen_bits, int element_bits) {
    const int64_t limit = element_bits == 32 ? 32 : 64;
    const int64_t lanes = vlen_bits / 16;
    return lanes < limit ? lanes : limit;
}

bool        SupportsSpeConv2dGdwNc(int dtype, int nb, int mult, uint64_t epilogue_type);
SpeKernelNs SelectSpeConv2dGdwNcNs(SpeKernelTarget arch, int dtype, int nb, int mult, uint64_t epilogue_type);
SpeKernelNs SelectSpePool2dAvgNcV2Ns(SpeKernelTarget arch,
                                     int             dtype,
                                     int             nb,
                                     int             kh,
                                     int             kw,
                                     int             sh,
                                     int             sw,
                                     int             dh,
                                     int             dw,
                                     uint64_t        epilogue_type);
SpeKernelNs SelectSpePool2dMaxNcV2Ns(SpeKernelTarget arch,
                                     int             dtype,
                                     int             nb,
                                     int             kh,
                                     int             kw,
                                     int             sh,
                                     int             sw,
                                     int             dh,
                                     int             dw,
                                     uint64_t        epilogue_type);
/// With perm_inner=false, `nb`/`kb` select the weight layout (1/1 row-major,
/// 32/8 the mmt4d-style packed layout); the packed layout only matches the ime2
/// artifacts and falls back to the scalar reference implementation.
// perm_inner=true selects [nc,kc,kb,nb]: FP32 16x8, FP16 32x8, RVV/scalar.
SpeKernelNs
SelectSpeMvNs(SpeKernelTarget arch, int lhs, int rhs, int out, uint64_t epilogue_type, int nb, int kb, bool perm_inner);

SpeKernelNs SelectSpeMemcpyNs(SpeKernelTarget arch);
SpeKernelNs SelectSpeMemcpy2dNs(SpeKernelTarget arch, int bytes);
/// Fused int8->int8 requantization boundary. The kernel's offsets and strides
/// are ELEMENT counts (see doc/tile_compiler/spe_kernel.md), unlike the
/// byte-based spe_memcpy2d family above.
SpeKernelNs SelectSpeMemcpy2dQuantizeNs(SpeKernelTarget arch, int in_dtype);
SpeKernelNs SelectSpeFillNNs(SpeKernelTarget arch, int bytes);
SpeKernelNs SelectSpePermuteNs(SpeKernelTarget arch, int bytes);
// Direct callers default to the established contiguous-K contract. ABI
// dispatch passes the actual proof; only stride-capable instances may
// accelerate a strided or unknown inner view.
SpeKernelNs SelectSpePackNs(SpeKernelTarget arch,
                            int             bytes,
                            int             mb,
                            int             nb,
                            bool            perm_inner,
                            bool            perm_outer,
                            bool            contiguous_inner = true);

// Fused 2D im2col + lhs pack for the int8 expanded convolution
// (pd_op.conv2d_expand_im2col_mmt4d). `mb`/`nb` are the PACKED A tile's inner
// block: mb is the consumer mmt4d's M block and nb its K block (the pack's
// scalar reference sets kb = nb). `kw` is the EXPANDED kernel width, so the
// narrow 8x8 packs cover 3x4/6x6/7x8; wide 16x16 and 32x16 packs
// cover 3x4/6x8/7x8. Architecture selection follows the exported tuple.
SpeKernelNs SelectSpeIm2colPack2dNs(SpeKernelTarget arch,
                                    int             bytes,
                                    int             mb,
                                    int             nb,
                                    int             kh,
                                    int             kw,
                                    int             sh,
                                    int             sw,
                                    int             dh,
                                    int             dw);
SpeKernelNs SelectSpeMmt4dNs(SpeKernelTarget arch,
                             int             lhs_dtype,
                             int             rhs_dtype,
                             int             out_dtype,
                             int             mb,
                             int             nb,
                             int             kb,
                             bool            perm_inner,
                             uint64_t        epilogue_type);
SpeKernelNs SelectSpeMmt4dAddNs(SpeKernelTarget arch,
                                int             lhs_dtype,
                                int             rhs_dtype,
                                int             out_dtype,
                                int             mb,
                                int             nb,
                                int             kb,
                                bool            perm_inner,
                                uint64_t        epilogue_type);
SpeKernelNs SelectSpeMmt4dAddQuantizeNs(SpeKernelTarget arch,
                                        int             lhs_dtype,
                                        int             rhs_dtype,
                                        int             out_dtype,
                                        int             mb,
                                        int             nb,
                                        int             kb,
                                        uint64_t        epilogue_type);
SpeKernelNs SelectSpeUnaryNs(SpeKernelTarget arch, int in_dtype, int out_dtype, int op);
SpeKernelNs SelectSpeBinaryNs(SpeKernelTarget arch,
                              int             lhs_dtype,
                              int             rhs_dtype,
                              int             out_dtype,
                              int             op,
                              bool            vector_scalar);
SpeKernelNs SelectSpeReduceMaxCnNs(SpeKernelTarget arch, int in_dtype, int out_dtype, uint64_t epilogue_type);
SpeKernelNs SelectSpeReduceAvgCnNs(SpeKernelTarget arch, int in_dtype, int out_dtype, uint64_t epilogue_type);
SpeKernelNs SelectSpeReduceSumCnNs(SpeKernelTarget arch, int in_dtype, int out_dtype, uint64_t epilogue_type);
SpeKernelNs SelectSpeReduceMaxNcNs(SpeKernelTarget arch, int in_dtype, int out_dtype, uint64_t epilogue_type);
// Row-wise LayerNorm: dtype-keyed only (geometry is runtime).
SpeKernelNs SelectSpeRmsNormNcNs(SpeKernelTarget arch, int in_dtype, int out_dtype);
SpeKernelNs SelectSpeSimplifiedLayerNormNcNs(SpeKernelTarget arch, int in_dtype, int out_dtype);
SpeKernelNs SelectSpeSkipSimplifiedLayerNormNcNs(SpeKernelTarget arch, int in_dtype, int out_dtype);
SpeKernelNs SelectSpeInstanceNormNcNs(SpeKernelTarget arch, int dtype);
SpeKernelNs SelectSpeBatchNormSpatialNs(SpeKernelTarget arch, int dtype);
SpeKernelNs SelectSpeInstanceNormSpatialNs(SpeKernelTarget arch, int dtype);
SpeKernelNs SelectSpeGroupNormSpatialNs(SpeKernelTarget arch, int dtype);
SpeKernelNs SelectSpeGroupNormNcNs(SpeKernelTarget arch, int dtype);
SpeKernelNs SelectSpeLayernormNcNs(SpeKernelTarget arch, int dtype);
SpeKernelNs SelectSpeLayernormQuantizeNcNs(SpeKernelTarget arch, int dtype);
SpeKernelNs SelectSpeReduceAvgNcNs(SpeKernelTarget arch, int in_dtype, int out_dtype, uint64_t epilogue_type);
SpeKernelNs SelectSpeReduceSumNcNs(SpeKernelTarget arch, int in_dtype, int out_dtype, uint64_t epilogue_type);
SpeKernelNs SelectSpeReduceNcExtNs(SpeKernelTarget arch, int in_dtype, int out_dtype, int op);
SpeKernelNs SelectSpeReduceCnExtNs(SpeKernelTarget arch, int in_dtype, int out_dtype, int op);
SpeKernelNs SelectSpeSoftmaxNcNs(SpeKernelTarget arch, int dtype);
SpeKernelNs SelectSpeSoftmaxCnNs(SpeKernelTarget arch, int dtype);
// Extension Softmax NC/CN share an exact FP16/FP32 inventory.
SpeKernelNs SelectSpeSoftmaxExtNs(SpeKernelTarget arch, int dtype);
SpeKernelNs SelectSpeLogSoftmaxNcNs(SpeKernelTarget arch, int dtype);
SpeKernelNs SelectSpeLogSoftmaxCnNs(SpeKernelTarget arch, int dtype);
SpeKernelNs SelectSpeCastNs(SpeKernelTarget arch, int in_dtype, int out_dtype);

// QDQ extensions preserve round-to-nearest-even before adding output zp.
SpeKernelNs SelectSpeQuantizeNs(SpeKernelTarget arch, int in_dtype, int out_dtype);
// Public i8 ADD/MUL: contiguous vector/vector or vector/scalar ABI.
SpeKernelNs SelectSpeBinaryQuantizeNs(SpeKernelTarget arch,
                                      int             lhs_dtype,
                                      int             rhs_dtype,
                                      int             out_dtype,
                                      int             op,
                                      bool            vector_scalar);
SpeKernelNs SelectSpeUnaryQuantizeNs(SpeKernelTarget arch, int in_dtype, int out_dtype, int op);
SpeKernelNs SelectSpeColScaleNs(SpeKernelTarget arch, int in_dtype, int out_dtype);
SpeKernelNs SelectSpeColsumNs(SpeKernelTarget arch, int dtype);
SpeKernelNs SelectSpeColsumColscaleHpNs(SpeKernelTarget arch, int in_dtype, int out_dtype);
SpeKernelNs SelectSpeReduceQuantizeCnNs(SpeKernelTarget arch, int in_dtype, int out_dtype, int op);
SpeKernelNs SelectSpeReduceQuantizeNcNs(SpeKernelTarget arch, int in_dtype, int out_dtype, int op);
SpeKernelNs SelectSpePool2dAvgQuantizeNcV2Ns(SpeKernelTarget arch,
                                             int             dtype,
                                             int             nb,
                                             int             kh,
                                             int             kw,
                                             int             sh,
                                             int             sw,
                                             int             dh,
                                             int             dw,
                                             uint64_t        epilogue_type);
SpeKernelNs SelectSpeMmt4dQuantizeNs(SpeKernelTarget arch,
                                     int             lhs_dtype,
                                     int             rhs_dtype,
                                     int             out_dtype,
                                     int             mb,
                                     int             nb,
                                     int             kb,
                                     uint64_t        epilogue_type);
SpeKernelNs SelectSpeDirectConv2dQuantizeNs(SpeKernelTarget arch,
                                            int             dtype,
                                            int             out_dtype,
                                            int             mb,
                                            int             nb,
                                            int             kb,
                                            int             kh,
                                            int             kw,
                                            int             sh,
                                            int             sw,
                                            int             epilogue);

// Dense K-blocking / Split-K extension kernel inventory selectors.
SpeKernelNs SelectSpeMmt4dKChunkAccNs(SpeKernelTarget arch, int dtype, int mb, int nb, int kb, bool perm_inner);
SpeKernelNs SelectSpeDirectConv2dKChunkAccNs(SpeKernelTarget arch,
                                             int             dtype,
                                             int             mb,
                                             int             nb,
                                             int             kb,
                                             int             kh,
                                             int             kw,
                                             int             sh,
                                             int             sw);
SpeKernelNs SelectSpeDenseEpilogueFinalizeNs(SpeKernelTarget arch,
                                             std::type_index acc_type,
                                             std::type_index out_type,
                                             uint64_t        epilogue);
SpeKernelNs SelectSpeIm2colPackKSlice2dNs(SpeKernelTarget arch, int dtype, int mb, int kb);
SpeKernelNs SelectSpeIm2colPackKSlice3dNs(SpeKernelTarget arch, int dtype, int mb, int kb);

// FlashAttention micro-kernel inventory selectors.
SpeKernelNs SelectSpeFlashOnlineSoftmaxF16Ns(SpeKernelTarget arch);
SpeKernelNs SelectSpeFlashAccRescaleF32Ns(SpeKernelTarget arch, std::type_index acc_type);
SpeKernelNs SelectSpeFlashAccFinalizeF16Ns(SpeKernelTarget arch, std::type_index acc_type);
SpeKernelNs SelectSpeFlashPackVF16Ns(SpeKernelTarget arch);
SpeKernelNs SelectSpeFlashPvAccNs(SpeKernelTarget arch, std::type_index acc_type);

// Init/Prepare run on the host (GP) cores, which lack the IME1/IME2 instructions
// the forward tiles use. Derive a host-safe arch (drop the IME bits, report the
// GP rvv vector width) so init-side weight packing selects a scalar/rvv kernel
// instead of an ime1/ime2 one.
uint64_t HostArch(uint64_t arch);

void InitSpeKernelContext();

// Which arch specializations this libspacemit_core.so actually carries, as the
// comma-separated token list the EPC manifest records. Informational: it exists
// so a deployment can compare what a bundle was built against with what it has,
// not so anything can refuse on it (design U3). Declared here rather than
// reconstructed from preprocessor state at each call site, because the macro
// that knows the answer is private to this library's build.
std::string SpeKernelArtifactsCaps();

}  // namespace backends
}  // namespace cinn
