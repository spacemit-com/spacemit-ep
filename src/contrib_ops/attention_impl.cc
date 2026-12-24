// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "contrib_ops/attention.h"
#include "contrib_ops/tensor_layout.h"
#include "contrib_ops/whole_operator_workspace.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <locale>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include "core/core.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_cxx_helper.h"
#include "spe_kernel_cxx_v2.h"

namespace mlir::speir::speoperator::attention_detail {

namespace {
namespace sk = mlir::speir::spekernel;

[[noreturn]] void Fail(const char * reason) {
    std::fprintf(stderr, "AttentionForward: %s\n", reason);
    std::abort();
}

struct Scratch {
    size_t  k{}, v{}, kv{}, q{}, a{}, scores{}, p{}, softmax{}, pad{}, bytes{};
    int64_t rows{};
    bool    overflow{};
};

const char * Parse(const char * text, Attributes * out) {
    if (!text) {
        return "missing attributes";
    }
    std::istringstream entries(text);
    std::string        entry;
    unsigned           seen     = 0;
    int64_t            kv_heads = 0;
    while (std::getline(entries, entry, ';')) {
        const auto split = entry.find('=');
        if (split == std::string::npos) {
            return "malformed attribute";
        }
        const auto         key = entry.substr(0, split), value = entry.substr(split + 1);
        unsigned           bit = 0;
        std::istringstream number(value);
        number.imbue(std::locale::classic());
        number >> std::noskipws;
        if (key == "q_num_heads" || key == "kv_num_heads") {
            bit          = key == "q_num_heads" ? 1 : 32;
            auto & heads = key == "q_num_heads" ? out->heads : kv_heads;
            if (!(number >> heads) || !number.eof() || heads <= 0) {
                return "invalid head count";
            }
        } else if (key == "q_scale" || key == "k_scale" || key == "v_scale" || key == "qk_scale") {
            bit          = key == "q_scale" ? 2 : key == "k_scale" ? 4 : key == "v_scale" ? 8 : 16;
            // Parse through double so finite subnormal FP32 attributes do not
            // trip the stream's float-underflow failure path.
            double scale = 0;
            if (!(number >> scale) || !number.eof() || !std::isfinite(scale) ||
                std::abs(scale) > std::numeric_limits<float>::max()) {
                return "invalid scale";
            }
            float & target = key == "q_scale" ? out->q_scale :
                             key == "k_scale" ? out->k_scale :
                             key == "v_scale" ? out->v_scale :
                                                out->qk_scale;
            target         = static_cast<float>(scale);
        } else {
            return "unknown attribute";
        }
        if (seen & bit) {
            return "duplicate attribute";
        }
        seen |= bit;
    }
    if (!(seen & 1)) {
        return "missing required attribute";
    }
    if ((seen & 32) && kv_heads != out->heads) {
        return "unequal Q/KV head counts are unsupported";
    }
    return nullptr;
}

template <typename T, int MB, int NB, bool Transposed> Kernels LookupAttentionKernels(uint64_t arch) {
    constexpr int KB = 8;
    using RhsTile    = std::conditional_t<Transposed, Tile2D_T<NB, KB>, Tile2D<NB, KB>>;
    Kernels result;
    result.mb     = MB;
    result.nb     = NB;
    result.kb     = KB;
    result.gemm   = sk::get_spe_mmt4d_function_v2<ConstPackedPtr<T, Tile2D<MB, KB>>, ConstPackedPtr<T, RhsTile>,
                                                  PackedPtr<T, Tile2D<1, 1>>>(arch, EPILOGUE_TYPE_NONE);
    result.pack_a = sk::get_spe_pack_function_v2<ConstPackedPtr<T, Tile2D<1, 1>>, PackedPtr<T, Tile2D<MB, KB>>>(arch);
    result.pack_k = sk::get_spe_pack_function_v2<ConstPackedPtr<T, Tile2D<1, 1>>, PackedPtr<T, RhsTile>>(arch);
    // K is [N,K]. Packing V from [K,N] exchanges both the inner and outer block axes.
    result.pack_v = sk::get_spe_pack_function_v2<
        ConstPackedPtr<T, Tile2D<1, 1>>,
        PackedPtr<T, std::conditional_t<Transposed, Tile2D<KB, NB>, Tile2D_T<KB, NB>>, ColMajor>>(arch);
    if (Transposed && !result.pack_v) {
        result.pack_v        = result.pack_k;
        result.value_nk_view = true;
    }
    result.copy    = sk::get_spe_memcpy2d_function(arch, sizeof(T));
    result.softmax = sk::get_spe_softmax_nc_function(arch, typeid(T));
    result.scale   = sk::get_spe_binary_function(arch, typeid(T), typeid(T), typeid(T), sk::spe_binary_op::MUL, true);
    // The score and mask buffers contain native _Float16 or float elements.
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, _Float16>) {
        result.add_mask =
            sk::get_spe_binary_function(arch, typeid(T), typeid(T), typeid(T), sk::spe_binary_op::ADD, false);
    }
    return result;
}

template <typename T> Kernels ResolveAttentionKernels(uint64_t arch, int64_t vector_bits) {
    namespace inventory = cinn::backends;
    const int  fp16     = static_cast<int>(inventory::SpeKernelDType::kFloat16);
    const bool ime2     = std::is_same_v<T, _spe_fp16_> &&
                      inventory::SelectSpeMmt4dNs(arch, fp16, fp16, fp16, 16, 32, 8, false, EPILOGUE_TYPE_NONE).arch ==
                          inventory::SpeKernelArch::kIme2;
    const auto complete = [](const Kernels & k) {
        return k.gemm && k.pack_a && k.pack_k && k.pack_v && k.copy && k.softmax && k.scale;
    };
    auto preferred = ime2                ? LookupAttentionKernels<T, 16, 32, false>(arch) :
                     vector_bits == 1024 ? LookupAttentionKernels<T, 8, 32, true>(arch) :
                                           LookupAttentionKernels<T, 8, 16, true>(arch);
    if (!complete(preferred) && (ime2 || vector_bits == 1024)) {
        // The common transposed block can be available even if the wide candidate is incomplete.
        auto common = LookupAttentionKernels<T, 8, 16, true>(arch);
        if (complete(common)) {
            return common;
        }
    }
    return preferred;
}

static_assert(std::is_trivially_copyable_v<Context>);

const char * Validate(const DLTensor *   inputs,
                      int64_t            input_size,
                      const DLTensor *   outputs,
                      int64_t            output_size,
                      const Attributes & attributes,
                      bool               swin,
                      int64_t (&pitches)[4][4],
                      int64_t (&mask_pitches)[2][4]) {
    if (!inputs || !outputs || (swin ? input_size != 5 : (input_size != 3 && input_size != 4)) || output_size != 1) {
        return "Attention requires 3/4 inputs; SwinAttention requires 5 inputs; each requires one output";
    }
    const auto rank = inputs[0].ndim;
    if ((rank != 3 && rank != 4) || (input_size > 3 && rank != 4)) {
        return "expected rank three or four";
    }
    const auto dtype = inputs[0].dtype;
    if (dtype != ::spacemit::core::dtype::kFloat16 && dtype != ::spacemit::core::dtype::kFloat32) {
        return "unsupported dtype";
    }
    for (int i = 0; i < 4; ++i) {
        const auto & value = i < 3 ? inputs[i] : outputs[0];
        if (value.ndim != rank || value.dtype != dtype || value.data ||
            !tensor_detail::ReadByteStrides(value, pitches[i], i == 3)) {
            return "invalid descriptor or byte span";
        }
        const auto & expected = i < 2 ? inputs[0] : inputs[2];
        for (int32_t axis = 0; axis < rank; ++axis) {
            if (value.shape[axis] != expected.shape[axis] ||
                (axis < rank - 1 && value.shape[axis] != inputs[0].shape[axis])) {
                return "inconsistent shapes";
            }
        }
    }
    for (int64_t i = 3; i < input_size; ++i) {
        const auto & mask = inputs[i];
        if (mask.dtype != dtype || mask.data || !tensor_detail::ReadByteStrides(mask, mask_pitches[i - 3])) {
            return "invalid mask descriptor or byte span";
        }
        const int64_t score_shape[]{ inputs[0].shape[0], attributes.heads, inputs[0].shape[2], inputs[0].shape[2] };
        for (int32_t axis = 0; axis < mask.ndim; ++axis) {
            if (mask.shape[axis] != 1 && mask.shape[axis] != score_shape[4 - mask.ndim + axis]) {
                return "mask cannot broadcast to attention scores";
            }
        }
    }
    if ((rank == 3 && (inputs[0].shape[2] % attributes.heads != 0 || inputs[2].shape[2] % attributes.heads != 0)) ||
        (rank == 4 && inputs[0].shape[1] != attributes.heads)) {
        return "head count disagrees with shape";
    }
    return nullptr;
}

int64_t Offset(const Context & c, int operand, int64_t b, int64_t h, int64_t s, int64_t d) {
    const auto * stride = c.strides_bytes[operand];
    const auto   depth  = operand < 2 ? c.qk_dimension : c.value_dimension;
    return c.rank == 3 ? b * stride[0] + s * stride[1] + (h * depth + d) * stride[2] :
                         b * stride[0] + h * stride[1] + s * stride[2] + d * stride[3];
}

template <typename T> float Load(const DLTensor & value, int64_t offset) {
    T element;
    std::memcpy(&element, static_cast<const char *>(value.data) + offset, sizeof(T));
    return static_cast<float>(element);
}

template <typename T> void Store(const DLTensor & value, int64_t offset, float result) {
    const T element = static_cast<T>(result);
    std::memcpy(static_cast<char *>(value.data) + offset, &element, sizeof(T));
}

// Each Add stores a same-dtype score before the next arithmetic stage.
template <typename T>
T ApplyMasks(const Context & c, const DLTensor * inputs, T score, int64_t b, int64_t h, int64_t q, int64_t k) {
    const int64_t point[]{ b, h, q, k };
    for (int64_t mask = 0; mask < c.mask_count; ++mask) {
        int64_t offset = 0;
        for (int axis = 0; axis < 4; ++axis) {
            offset += point[axis] * c.broadcast_strides_bytes[mask][axis];
        }
        score = static_cast<T>(float(score) + Load<T>(inputs[3 + mask], offset));
    }
    return score;
}

template <typename T>
float Score(const Context & c, const DLTensor * inputs, int64_t b, int64_t h, int64_t q, int64_t k) {
    const float qs = static_cast<T>(c.attributes.q_scale), ks = static_cast<T>(c.attributes.k_scale);
    const float ss  = static_cast<T>(c.attributes.qk_scale);
    float       sum = 0;
    for (int64_t d = 0; d < c.qk_dimension; ++d) {
        const T query = static_cast<T>(Load<T>(inputs[0], Offset(c, 0, b, h, q, d)) * qs);
        const T key   = static_cast<T>(Load<T>(inputs[1], Offset(c, 1, b, h, k, d)) * ks);
        sum += float(query) * float(key);
    }
    return ApplyMasks<T>(c, inputs, static_cast<T>(float(static_cast<T>(sum)) * ss), b, h, q, k);
}

// No allocation is needed even if a worker has no shared memory. A row-sized
// buffer avoids repeated dot products when it is available.
template <typename T>
void Reference(const Context &                 c,
               const DLTensor *                inputs,
               const DLTensor &                output,
               int64_t                         begin,
               int64_t                         end,
               const spert::SharedBufferView & shared) {
    T * row = shared.data && shared.size / sizeof(T) >= static_cast<uint64_t>(c.sequence) &&
                      reinterpret_cast<uintptr_t>(shared.data) % alignof(T) == 0 ?
                  static_cast<T *>(shared.data) :
                  nullptr;
    for (int64_t task = begin; task < end; ++task) {
        const int64_t q = task % c.sequence, head = task / c.sequence;
        const int64_t b = head / c.attributes.heads, h = head % c.attributes.heads;
        float         maximum = -std::numeric_limits<float>::infinity();
        for (int64_t k = 0; k < c.sequence; ++k) {
            const float score = Score<T>(c, inputs, b, h, q, k);
            if (row) {
                row[k] = static_cast<T>(score);
            }
            maximum = std::isnan(score) ? score : std::max(maximum, score);
        }
        float denominator = 0;
        for (int64_t k = 0; k < c.sequence; ++k) {
            denominator += std::exp((row ? float(row[k]) : Score<T>(c, inputs, b, h, q, k)) - maximum);
        }
        if (row) {
            for (int64_t k = 0; k < c.sequence; ++k) {
                row[k] = static_cast<T>(std::exp(float(row[k]) - maximum) / denominator);
            }
        }
        for (int64_t d = 0; d < c.value_dimension; ++d) {
            float sum = 0;
            for (int64_t k = 0; k < c.sequence; ++k) {
                const float probability =
                    row ? float(row[k]) :
                          float(static_cast<T>(std::exp(Score<T>(c, inputs, b, h, q, k) - maximum) / denominator));
                const T value = static_cast<T>(Load<T>(inputs[2], Offset(c, 2, b, h, k, d)) *
                                               float(static_cast<T>(c.attributes.v_scale)));
                sum += probability * float(value);
            }
            Store<T>(output, Offset(c, 3, b, h, q, d), sum);
        }
    }
}

int64_t CeilDiv(int64_t value, int64_t block) {
    return value / block + (value % block != 0);
}

// Each region is aligned and capacity-checked using the same offsets execution
// consumes. No separate optimistic scratch estimate can diverge from allocation.
bool AddRegion(size_t capacity, size_t * cursor, size_t * offset, std::initializer_list<uint64_t> factors) {
    size_t bytes = 1;
    for (uint64_t factor : factors) {
        if (factor > capacity || bytes > capacity / factor) {
            return false;
        }
        bytes *= factor;
    }
    constexpr size_t alignment = workspace_detail::kAlignment;
    const size_t     padding   = (alignment - *cursor % alignment) % alignment;
    if (padding > capacity - *cursor) {
        return false;
    }
    *cursor += padding;
    *offset = *cursor;
    if (bytes > capacity - *cursor) {
        return false;
    }
    *cursor += bytes;
    return true;
}

bool CanPack(const Context & c) {
    const auto & k = *c.kernels;
    if (!k.gemm || !k.pack_a || !k.pack_k || !k.pack_v || !k.copy || !k.softmax || !k.scale) {
        return false;
    }
    const uint64_t element = c.dtype == ::spacemit::core::dtype::kFloat16 ? 2 : 4;
    // Native pack kernels require contiguous matrix columns and positive rows.
    // General signed/broadcast views remain supported by Reference.
    for (int i = 0; i < 4; ++i) {
        if (c.strides_bytes[i][c.rank - 1] != static_cast<int64_t>(element) ||
            c.strides_bytes[i][c.rank == 3 ? 1 : 2] <= 0) {
            return false;
        }
    }
    if (c.strides_bytes[3][c.rank == 3 ? 1 : 2] > std::numeric_limits<int64_t>::max() / k.mb) {
        return false;
    }
    return true;
}

template <typename T> Scratch Plan(const Context & c, int64_t row_limit, size_t capacity) {
    Scratch plan;
    if (!CanPack(c) || row_limit <= 0) {
        return plan;
    }
    const auto &       k       = *c.kernels;
    constexpr uint64_t element = sizeof(T);
    const bool         stage_q = static_cast<T>(c.attributes.q_scale) != T(1);
    const bool stage_kv = static_cast<T>(c.attributes.k_scale) != T(1) || static_cast<T>(c.attributes.v_scale) != T(1);
    const uint64_t dc = CeilDiv(c.qk_dimension, k.kb), sc = CeilDiv(c.sequence, k.kb);
    const uint64_t sn = CeilDiv(c.sequence, k.nb), dn = CeilDiv(c.value_dimension, k.nb);
    for (int64_t rows = std::min(c.sequence, row_limit);; rows = std::max<int64_t>(1, rows / 2)) {
        Scratch        trial;
        size_t         cursor = 0;
        const uint64_t mc     = CeilDiv(rows, k.mb);
        if (AddRegion(capacity, &cursor, &trial.k, { sn, dc, uint64_t(k.nb), uint64_t(k.kb), element }) &&
            AddRegion(capacity, &cursor, &trial.v, { dn, sc, uint64_t(k.nb), uint64_t(k.kb), element }) &&
            (!stage_kv ||
             AddRegion(capacity, &cursor, &trial.kv,
                       { uint64_t(c.sequence), uint64_t(std::max(c.qk_dimension, c.value_dimension)), element })) &&
            (!stage_q ||
             AddRegion(capacity, &cursor, &trial.q, { uint64_t(rows), uint64_t(c.qk_dimension), element })) &&
            AddRegion(capacity, &cursor, &trial.a, { mc, dc, uint64_t(k.mb), uint64_t(k.kb), element }) &&
            AddRegion(capacity, &cursor, &trial.scores, { uint64_t(rows), uint64_t(c.sequence), element }) &&
            AddRegion(capacity, &cursor, &trial.p, { mc, sc, uint64_t(k.mb), uint64_t(k.kb), element }) &&
            AddRegion(capacity, &cursor, &trial.softmax, { uint64_t(c.sequence) + 8, sizeof(float) }) &&
            AddRegion(capacity, &cursor, &trial.pad, { std::max(dc, sc), uint64_t(k.kb), element })) {
            trial.rows  = rows;
            trial.bytes = cursor;
            return trial;
        }
        if (rows == 1) {
            // A real limited buffer can be too small. Failure even with the
            // maximum representable extent is a query overflow, not a reason
            // to silently change an otherwise supported packed operation.
            plan.overflow = capacity == workspace_detail::kLimit;
            return plan;
        }
    }
}

template <typename T>
void AddScoreMasks(const Context &  c,
                   const DLTensor * inputs,
                   T *              scores,
                   int64_t          b,
                   int64_t          h,
                   int64_t          q,
                   int64_t          rows) {
    constexpr int64_t element = sizeof(T);
    // Store each Add in the score dtype before applying the next mask.
    for (int64_t i = 0; i < c.mask_count; ++i) {
        const auto & mask    = inputs[3 + i];
        const auto * strides = c.broadcast_strides_bytes[i];
        const bool   contiguous =
            c.kernels->add_mask && strides[3] == element && reinterpret_cast<uintptr_t>(mask.data) % alignof(T) == 0;
        const auto group_rows  = contiguous && strides[2] == c.sequence * element ? rows : 1;
        const auto count       = group_rows * c.sequence;
        const auto head_offset = b * strides[0] + h * strides[1];
        for (int64_t row = 0; row < rows; row += group_rows) {
            auto *     dst    = scores + row * c.sequence;
            const auto offset = head_offset + (q + row) * strides[2];
            if (contiguous) {
                c.kernels->add_mask(dst, 0, element, static_cast<char *>(mask.data) + offset, 0, element, dst, 0,
                                    element, count, count, count);
            } else {
                for (int64_t col = 0; col < c.sequence; ++col) {
                    dst[col] = static_cast<T>(float(dst[col]) + Load<T>(mask, offset + col * strides[3]));
                }
            }
        }
    }
}

template <typename T> void Scale(const Kernels & k, T * data, T factor, int64_t count) {
    if (factor != T(1)) {
        k.scale(data, 0, sizeof(T), &factor, 0, sizeof(T), data, 0, sizeof(T), count, 1, count);
    }
}

// Pack a logical submatrix before applying any physical padding. Scaling must
// not touch pad lanes, even when narrowing an FP32 factor to FP16 overflows.
template <typename T>
void PackInput(const Context &  c,
               const DLTensor * inputs,
               int              operand,
               int64_t          b,
               int64_t          h,
               int64_t          row,
               int64_t          col,
               int64_t          rows,
               int64_t          cols,
               void *           staged,
               void *           packed,
               void *           pad) {
    const auto &  k       = *c.kernels;
    const int64_t element = sizeof(T);
    const auto &  a       = c.attributes;
    const T       scale   = static_cast<T>(operand == 0 ? a.q_scale : operand == 1 ? a.k_scale : a.v_scale);
    void *        src     = static_cast<char *>(inputs[operand].data) + Offset(c, operand, b, h, row, col);
    int64_t       pitch   = c.strides_bytes[operand][c.rank == 3 ? 1 : 2];
    if (scale != T(1)) {
        k.copy(src, 0, pitch, staged, 0, cols * element, rows, cols);
        Scale(k, static_cast<T *>(staged), scale, rows * cols);
        src   = staged;
        pitch = cols * element;
    }
    const bool             value = operand == 2;
    const int64_t          block = operand == 0 ? k.mb : k.nb;
    const int64_t          nc = CeilDiv(value ? cols : rows, block), kc = CeilDiv(value ? rows : cols, k.kb);
    const int64_t          bytes = block * k.kb * element;
    std::array<int64_t, 2> stride{ pitch, element }, shape{ rows, cols };
    if (value && k.value_nk_view) {
        std::swap(stride[0], stride[1]);
        std::swap(shape[0], shape[1]);
    }
    const auto & pack = operand == 0 ? k.pack_a : value ? k.pack_v : k.pack_k;
    pack(src, 0, stride, packed, 0, { kc * bytes, bytes }, shape, { nc, kc, block, k.kb }, pad);
}

template <typename T>
void NormalizeAndPack(const Context &  c,
                      const DLTensor * inputs,
                      T *              scores,
                      int64_t          b,
                      int64_t          h,
                      int64_t          q,
                      int64_t          rows,
                      void *           scratch,
                      void *           packed,
                      void *           pad) {
    const auto &  k       = *c.kernels;
    const int64_t element = sizeof(T), stride = c.sequence * element;
    const int64_t sc = CeilDiv(c.sequence, k.kb), ab = k.mb * k.kb * element;
    Scale(k, scores, static_cast<T>(c.attributes.qk_scale), rows * c.sequence);
    AddScoreMasks(c, inputs, scores, b, h, q, rows);
    k.softmax(scores, 0, stride, scores, 0, stride, rows, c.sequence, scratch);
    k.pack_a(scores, 0, { stride, element }, packed, 0, { sc * ab, ab }, { rows, c.sequence },
             { CeilDiv(rows, k.mb), sc, k.mb, k.kb }, pad);
}

template <typename T>
void Packed(const Context &                 c,
            const DLTensor *                inputs,
            const DLTensor &                output,
            int64_t                         begin,
            int64_t                         end,
            const spert::SharedBufferView & shared,
            const Scratch &                 p) {
    const auto &  k       = *c.kernels;
    auto *        base    = static_cast<char *>(shared.data);
    const int64_t element = sizeof(T), dc = CeilDiv(c.qk_dimension, k.kb), sc = CeilDiv(c.sequence, k.kb);
    const int64_t ab = k.mb * k.kb * element, bb = k.nb * k.kb * element;
    const int     row_axis = c.rank == 3 ? 1 : 2;
    // IME2 pack substitutes an entire pad row for absent source rows, unlike
    // scalar pack which only reads one pad element. Reserve the longest padded
    // reduction row so tail packing never reads past a stack scalar. V's
    // transposed pack consumes a scalar pad; its NK fallback has row width S,
    // so independent value width does not enlarge this padding allocation.
    void *        pad      = base + p.pad;
    std::memset(pad, 0, std::max(dc, sc) * k.kb * element);
    sk::spe_epilogue_params_t<float> epilogue{};
    int64_t                          previous_head = -1;
    for (int64_t task = begin; task < end;) {
        const int64_t q = task % c.sequence, head = task / c.sequence;
        const int64_t b = head / c.attributes.heads, h = head % c.attributes.heads;
        const int64_t rows = std::min({ p.rows, c.sequence - q, end - task });
        if (head != previous_head) {
            PackInput<T>(c, inputs, 1, b, h, 0, 0, c.sequence, c.qk_dimension, base + p.kv, base + p.k, pad);
            PackInput<T>(c, inputs, 2, b, h, 0, 0, c.sequence, c.value_dimension, base + p.kv, base + p.v, pad);
            previous_head = head;
        }
        PackInput<T>(c, inputs, 0, b, h, q, 0, rows, c.qk_dimension, base + p.q, base + p.a, pad);
        const int64_t score_row = c.sequence * element;
        k.gemm(base + p.a, 0, { dc * ab, ab }, base + p.k, 0, { dc * bb, bb }, base + p.scores, 0,
               { k.mb * score_row, score_row }, rows, c.sequence, dc * k.kb, 0, 0, &epilogue);
        auto * scores = reinterpret_cast<T *>(base + p.scores);
        NormalizeAndPack(c, inputs, scores, b, h, q, rows, base + p.softmax, base + p.p, pad);
        const int64_t out_row = c.strides_bytes[3][row_axis];
        k.gemm(base + p.p, 0, { sc * ab, ab }, base + p.v, 0, { sc * bb, bb }, output.data, Offset(c, 3, b, h, q, 0),
               { k.mb * out_row, out_row }, rows, c.value_dimension, sc * k.kb, 0, 0, &epilogue);
        task += rows;
    }
}

const char * ConfigureAttention(const DLTensor *   inputs,
                                int64_t            input_size,
                                const DLTensor *   outputs,
                                int64_t            output_size,
                                const Attributes & parsed,
                                bool               swin,
                                const Kernels &    kernels,
                                Context *          result) {
    Context c{};
    if (parsed.heads <= 0) {
        return "invalid head count";
    }
    if (const char * error =
            Validate(inputs, input_size, outputs, output_size, parsed, swin, c.strides_bytes, c.mask_strides_bytes)) {
        return error;
    }
    c.attributes      = parsed;
    c.rank            = inputs[0].ndim;
    c.dtype           = inputs[0].dtype;
    c.batch           = inputs[0].shape[0];
    c.sequence        = inputs[0].shape[c.rank == 3 ? 1 : 2];
    c.qk_dimension    = c.rank == 3 ? inputs[0].shape[2] / parsed.heads : inputs[0].shape[3];
    c.value_dimension = c.rank == 3 ? inputs[2].shape[2] / parsed.heads : inputs[2].shape[3];
    for (int i = 0; i < 4; ++i) {
        const auto & value = i < 3 ? inputs[i] : outputs[0];
        std::copy_n(value.shape, c.rank, c.shapes[i]);
    }
    c.mask_count = input_size - 3;
    for (int64_t mask = 0; mask < c.mask_count; ++mask) {
        const auto & value = inputs[3 + mask];
        c.mask_ranks[mask] = value.ndim;
        for (int64_t axis = 0; axis < value.ndim; ++axis) {
            c.mask_shapes[mask][axis] = value.shape[axis];
            c.broadcast_strides_bytes[mask][4 - value.ndim + axis] =
                value.shape[axis] == 1 ? 0 : c.mask_strides_bytes[mask][axis];
        }
    }
    c.kernels = &kernels;
    *result   = c;
    return nullptr;
}

Scratch PlanAttention(const Context & c, int64_t row_limit, size_t budget = 0) {
    const size_t capacity = budget ? std::min(budget, workspace_detail::kLimit) : workspace_detail::kLimit;
    return c.dtype == ::spacemit::core::dtype::kFloat16 ? Plan<_Float16>(c, row_limit, capacity) :
                                                          Plan<float>(c, row_limit, capacity);
}

size_t AttentionWorkspaceBytes(const Context & c) {
    const auto plan = PlanAttention(c, std::min(c.sequence, c.kernels->mb));
    if (plan.overflow) {
        return 0;
    }
    size_t       result = 0;
    // A complete row also accelerates Reference for valid non-packable views.
    const size_t bytes =
        plan.rows ? plan.bytes : size_t(c.sequence) * (c.dtype == ::spacemit::core::dtype::kFloat16 ? 2 : 4);
    return workspace_detail::Align(bytes, &result) ? result : 0;
}
}  // namespace

// Keep the independent schedule if a whole head fits. Otherwise QK and PV
// can reuse the same local memory on opposite sides of the grid barrier.
CooperativePlan PlanCooperative(const Context & c, int64_t workers, size_t capacity) {
    if (workers <= 1 || !capacity || !CanPack(c) || PlanAttention(c, c.sequence, capacity).rows) {
        return {};
    }
    const auto &   k  = *c.kernels;
    const uint64_t mb = k.mb, nb = k.nb, kb = k.kb;
    const uint64_t element = ::spacemit::core::DTypeBytes(c.dtype);
    const uint64_t dc = CeilDiv(c.qk_dimension, k.kb), sc = CeilDiv(c.sequence, k.kb);
    const int64_t  key_blocks = CeilDiv(c.sequence, k.nb);
    if (key_blocks < workers) {
        return {};
    }
    const uint64_t shard = CeilDiv(key_blocks, workers);
    const uint64_t dn    = CeilDiv(c.value_dimension, k.nb);
    const size_t   limit = workspace_detail::kLimit;
    capacity             = std::min(capacity, limit);
    CooperativePlan plan;
    size_t          cursor = 0, unused = 0;
    if (!AddRegion(capacity, &cursor, &unused, { shard, dc, nb, kb, element }) ||
        !workspace_detail::Align(cursor, &plan.packed_q)) {
        return {};
    }
    // V scaling fits in one V panel and K scaling in the packed K footprint.
    // Once normalized scores are packed, V can overwrite the score tile and
    // softmax scratch. Only the packed probabilities survive into the PV phase.
    size_t panel = 0;
    if (!AddRegion(capacity, &panel, &unused, { sc, nb, kb, element })) {
        return {};
    }
    const bool    stage_q    = c.dtype == ::spacemit::core::dtype::kFloat16 ?
                                   static_cast<_Float16>(c.attributes.q_scale) != _Float16(1) :
                                   c.attributes.q_scale != 1;
    const int64_t max_blocks = (capacity - panel) / (sc * kb * mb * element);
    // Each worker owns an integral number of M blocks except at the sequence tail.
    for (int64_t blocks = std::min(max_blocks, CeilDiv(CeilDiv(c.sequence, k.mb), workers)); blocks > 0;
         blocks         = blocks == 1 ? 0 : CeilDiv(blocks, 2)) {
        const int64_t rows = std::min(c.sequence, blocks * workers * k.mb);
        size_t        qk = plan.packed_q, pv = 0;
        if (!AddRegion(capacity, &qk, &unused, { uint64_t(CeilDiv(rows, k.mb)), dc, mb, kb, element }) ||
            (stage_q &&
             !AddRegion(capacity, &qk, &plan.staged_q, { uint64_t(rows), uint64_t(c.qk_dimension), element })) ||
            !AddRegion(capacity, &pv, &unused, { uint64_t(blocks), mb, uint64_t(c.sequence), element }) ||
            !AddRegion(capacity, &pv, &plan.softmax, { uint64_t(c.sequence) + 8, sizeof(float) })) {
            continue;
        }
        pv = std::max(pv, panel);
        if (!AddRegion(capacity, &pv, &plan.packed_p, { uint64_t(blocks), sc, mb, kb, element })) {
            continue;
        }
        plan.local_bytes = std::max(qk, pv);
        // A private copy of the packed K shard survives sync even for an
        // oversubscribed grid. Reserve separate storage for a missing TCM view.
        size_t scratch = plan.packed_q, shared = 0;
        if (!AddRegion(limit, &scratch, &unused, { plan.local_bytes }) ||
            !AddRegion(limit, &scratch, &plan.pad, { std::max(dc, sc), kb, element }) ||
            !workspace_detail::Align(scratch, &plan.worker_bytes) ||
            !AddRegion(limit, &shared, &unused, { dn, sc, nb, kb, element }) ||
            !AddRegion(limit, &shared, &plan.scores, { uint64_t(rows), uint64_t(c.sequence), element }) ||
            !workspace_detail::Align(shared, &plan.shared_bytes)) {
            return {};
        }
        plan.rows = rows;
        return plan;
    }
    return {};
}

// The function objects are process-lifetime registry results, never members of the allocator-owned POD site context.
static const Kernels & ResolveKernels(DLDataType dtype, uint64_t arch, int64_t vector_bits) {
    // Map nodes are never erased: prepared POD sites borrow stable immutable
    // kernel tuples, including when distinct executor targets coexist.
    using Key = std::tuple<uint64_t, int64_t, uint32_t>;
    static std::mutex                 mutex;
    static std::map<Key, Kernels>     registry;
    const std::lock_guard<std::mutex> lock(mutex);
    const Key                         key{ arch, vector_bits, ::spacemit::core::DTypeKey(dtype) };
    const auto                        found = registry.find(key);
    if (found != registry.end()) {
        return found->second;
    }
    auto kernels = dtype == ::spacemit::core::dtype::kFloat16 ? ResolveAttentionKernels<_spe_fp16_>(arch, vector_bits) :
                                                                ResolveAttentionKernels<float>(arch, vector_bits);
    return registry.emplace(key, std::move(kernels)).first->second;
}

Selection Select(const Attributes & attributes, DLDataType dtype, uint64_t arch, int64_t vector_bits, bool swin) {
    return { attributes, dtype, &ResolveKernels(dtype, arch, vector_bits), swin };
}

const char * PreparePlan(const DLTensor *                      inputs,
                         int64_t                               input_size,
                         const DLTensor *                      outputs,
                         int64_t                               output_size,
                         const char *                          attributes,
                         bool                                  swin,
                         uint64_t                              arch,
                         int64_t                               vector_bits,
                         bool                                  plan_workspace,
                         workspace_detail::Prepared<Context> * result) {
    if (!inputs || input_size <= 0 || vector_bits <= 0) {
        return "invalid attention input or target";
    }
    Attributes parsed{};
    if (const char * error = Parse(attributes, &parsed)) {
        return error;
    }
    return BindPlan(Select(parsed, inputs[0].dtype, arch, vector_bits, swin), inputs, input_size, outputs, output_size,
                    plan_workspace, result);
}

const char * BindPlan(const Selection &                     selection,
                      const DLTensor *                      inputs,
                      int64_t                               input_size,
                      const DLTensor *                      outputs,
                      int64_t                               output_size,
                      bool                                  plan_workspace,
                      workspace_detail::Prepared<Context> * result) {
    if (!result || !inputs || input_size <= 0 || !selection.kernels || inputs[0].dtype != selection.dtype) {
        return "invalid selection or prepared result";
    }
    Context context{};
    if (const char * error = ConfigureAttention(inputs, input_size, outputs, output_size, selection.attributes,
                                                selection.swin, *selection.kernels, &context)) {
        return error;
    }
    const size_t bytes = plan_workspace ? AttentionWorkspaceBytes(context) : 0;
    if (plan_workspace && !bytes) {
        return "attention workspace overflow";
    }
    result->context      = context;
    result->worker_bytes = bytes;
    return nullptr;
}

int32_t Prepare(SpineCompilerRuntimeContext * runtime,
                int64_t                       site,
                const DLTensor *              inputs,
                int64_t                       input_size,
                const DLTensor *              outputs,
                int64_t                       output_size,
                const char *                  attributes,
                bool                          swin) {
    if (!workspace_detail::ValidSiteSlot(runtime, site)) {
        return -1;
    }
    workspace_detail::Prepared<Context> prepared{};
    if (const char * error = PreparePlan(inputs, input_size, outputs, output_size, attributes, swin,
                                         workspace_detail::DefaultBackendArch(), spert::backend_info().vlen * 8,
                                         runtime->num_threads != 0, &prepared)) {
        std::fprintf(stderr, "AttentionPrepare: %s\n", error);
        return -1;
    }
    return workspace_detail::Prepare(runtime, site, prepared.context, prepared.worker_bytes);
}

static bool ValidateForward(const Context &  c,
                            const DLTensor * inputs,
                            int64_t          input_size,
                            const DLTensor * outputs,
                            int64_t          output_size,
                            int64_t          id,
                            int64_t          workers) {
    if (!c.kernels || c.mask_count < 0 || c.mask_count > 2) {
        Fail("invalid prepared context");
    }
    if (!inputs || !outputs || input_size != 3 + c.mask_count || output_size != 1) {
        Fail("Attention requires 3/4 inputs; SwinAttention requires 5 inputs; each requires one output");
    }
    // Prepare already verified shape relationships, mask broadcast and output
    // non-overlap. Forward checks only live bases, pointer bounds and exact
    // metadata equality against the prepared snapshot.
    for (int i = 0; i < 4; ++i) {
        const auto & value = i < 3 ? inputs[i] : outputs[0];
        int64_t      pitches[4]{};
        if (!value.data || value.ndim != c.rank || value.dtype != c.dtype ||
            !tensor_detail::ReadByteStrides(value, pitches) ||
            !std::equal(value.shape, value.shape + c.rank, c.shapes[i]) ||
            !std::equal(pitches, pitches + c.rank, c.strides_bytes[i])) {
            Fail("live metadata differs from Prepare");
        }
    }
    for (int64_t mask = 0; mask < c.mask_count; ++mask) {
        const auto & value = inputs[3 + mask];
        int64_t      pitches[4]{};
        if (!value.data || value.ndim != c.mask_ranks[mask] || value.dtype != c.dtype ||
            !tensor_detail::ReadByteStrides(value, pitches) ||
            !std::equal(value.shape, value.shape + value.ndim, c.mask_shapes[mask]) ||
            !std::equal(pitches, pitches + value.ndim, c.mask_strides_bytes[mask])) {
            Fail("live mask metadata differs from Prepare");
        }
    }
    if (workers <= 0 || id < 0 || id >= workers) {
        Fail("invalid worker grid");
    }
    bool          aligned = true;
    const int64_t element = c.dtype == ::spacemit::core::dtype::kFloat16 ? 2 : 4;
    for (int i = 0; i < 4; ++i) {
        const auto & value = i < 3 ? inputs[i] : outputs[0];
        aligned &= reinterpret_cast<uintptr_t>(value.data) % element == 0;
    }
    return aligned;
}

void Forward(const Context &         c,
             const DLTensor *        inputs,
             int64_t                 input_size,
             const DLTensor *        outputs,
             int64_t                 output_size,
             int64_t                 id,
             int64_t                 workers,
             spert::SharedBufferView shared,
             spert::SharedBufferView external) {
    const bool aligned      = ValidateForward(c, inputs, input_size, outputs, output_size, id, workers);
    // Consecutive output rows keep K/V packing local to a head. Workers sharing
    // a head duplicate its pack, but never synchronize or share temporary storage.
    const auto [begin, end] = workspace_detail::PartitionWork(c.batch * c.attributes.heads * c.sequence, id, workers);
    Scratch    plan{};
    const auto packed_view = [&](spert::SharedBufferView view, int64_t rows) {
        return aligned && view.data && workspace_detail::AlignPadding(reinterpret_cast<uintptr_t>(view.data)) == 0 ?
                   PlanAttention(c, rows, view.size) :
                   Scratch{};
    };
    if (shared.size) {
        plan = packed_view(shared, c.sequence);
    }
    if (!plan.rows && external.size) {
        const auto fallback = packed_view(external, std::min(c.sequence, c.kernels->mb));
        if (fallback.rows) {
            plan   = fallback;
            shared = external;
        }
    }
    if (!plan.rows && external.size > shared.size) {
        shared = external;
    }
    if (c.dtype == ::spacemit::core::dtype::kFloat16) {
        if (plan.rows) {
            Packed<_Float16>(c, inputs, outputs[0], begin, end, shared, plan);
        } else {
            Reference<_Float16>(c, inputs, outputs[0], begin, end, shared);
        }
    } else {
        if (plan.rows) {
            Packed<float>(c, inputs, outputs[0], begin, end, shared, plan);
        } else {
            Reference<float>(c, inputs, outputs[0], begin, end, shared);
        }
    }
}

namespace {
template <typename T>
void Cooperative(const Context &         c,
                 const CooperativePlan & plan,
                 const DLTensor *        inputs,
                 const DLTensor &        output,
                 spert::Context &        worker,
                 char *                  shared,
                 char *                  local) {
    const auto &  k  = *c.kernels;
    const int64_t id = worker.program_id(), workers = worker.grid_dim();
    const int64_t element = sizeof(T), dc = CeilDiv(c.qk_dimension, k.kb), sc = CeilDiv(c.sequence, k.kb);
    const int64_t ab = k.mb * k.kb * element, bb = k.nb * k.kb * element;
    const int64_t score_row = c.sequence * element, out_row = c.strides_bytes[3][c.rank == 3 ? 1 : 2];
    const auto    keys  = workspace_detail::PartitionWork(CeilDiv(c.sequence, k.nb), id, workers);
    const int64_t first = keys.begin * k.nb, cols = std::min(c.sequence, keys.end * k.nb) - first;
    const int64_t key_bytes   = (keys.end - keys.begin) * dc * bb;
    const int64_t panel_bytes = sc * bb;
    const int64_t panels      = CeilDiv(c.value_dimension, k.nb);
    // IME2 needs at least two panels per call to use its full-width pack loop.
    // Budget the largest sequence shard so all tiles agree, even with uneven splits or no local TCM.
    const bool    shard_v = std::is_same_v<T, _Float16> && k.mb == 16 && k.nb == 32 && k.kb == 8 && !k.value_nk_view &&
                         c.attributes.v_scale == 1.f && c.value_dimension >= 2 * k.nb &&
                         c.strides_bytes[2][c.rank == 3 ? 1 : 2] / element >= c.value_dimension &&
                         plan.local_bytes / bb / panels >= static_cast<size_t>(CeilDiv(sc, workers));
    const auto values  = workspace_detail::PartitionWork(sc, id, workers);
    auto *     scores  = reinterpret_cast<T *>(shared + plan.scores);
    // A grid may have more tiles than resident workers. Never hold a
    // blocking shared allocation while another tile needs it to reach sync.
    const auto scratch = [&]() {
        const auto view = workspace_detail::AlignView(worker.shared_buffer());
        return view.size >= plan.local_bytes ? static_cast<char *>(view.data) : local + plan.packed_q;
    };
    void * pad = local + plan.pad;
    std::memset(pad, 0, std::max(dc, sc) * k.kb * element);
    sk::spe_epilogue_params_t<float> epilogue{};
    for (int64_t head = 0; head < c.batch * c.attributes.heads; ++head) {
        const int64_t b = head / c.attributes.heads, h = head % c.attributes.heads;
        if (shard_v) {
            const int64_t row    = values.begin * k.kb;
            const int64_t rows   = std::min(c.sequence, values.end * k.kb) - row;
            const int64_t bytes  = (values.end - values.begin) * bb;
            auto *        packed = scratch();
            PackInput<T>(c, inputs, 2, b, h, row, 0, rows, c.value_dimension, nullptr, packed, pad);
            // Copy complete blocks including the padding of the last sequence and value tiles.
            k.copy(packed, 0, bytes, shared, values.begin * bb, panel_bytes, panels, bytes / element);
        } else {
            for (int64_t panel = id; panel < panels; panel += workers) {
                const int64_t d = panel * k.nb;
                PackInput<T>(c, inputs, 2, b, h, 0, d, c.sequence, std::min(k.nb, c.value_dimension - d), scratch(),
                             shared + panel * panel_bytes, pad);
            }
        }
        PackInput<T>(c, inputs, 1, b, h, first, 0, cols, c.qk_dimension, scratch(), local, pad);
        for (int64_t q = 0; q < c.sequence;) {
            const int64_t rows = std::min(plan.rows, c.sequence - q);
            auto *        tile = scratch();
            k.copy(local, 0, key_bytes, tile, 0, key_bytes, 1, key_bytes / element);
            PackInput<T>(c, inputs, 0, b, h, q, 0, rows, c.qk_dimension, tile + plan.staged_q, tile + plan.packed_q,
                         pad);
            k.gemm(tile + plan.packed_q, 0, { dc * ab, ab }, tile, 0, { dc * bb, bb }, scores + first, 0,
                   { k.mb * score_row, score_row }, rows, cols, dc * k.kb, 0, 0, &epilogue);
            // Publish the V panels and every column of these rows before normalization.
            if (worker.sync() != spert::Status::Ok) {
                Fail("cooperative QK synchronization failed");
            }
            const auto    slice = workspace_detail::PartitionWork(rows, id, workers);
            const int64_t count = slice.end - slice.begin;
            if (count) {
                auto * panel    = scratch();
                auto * packed_p = panel + plan.packed_p;
                k.copy(scores + slice.begin * c.sequence, 0, score_row, panel, 0, score_row, 1, count * c.sequence);
                NormalizeAndPack(c, inputs, reinterpret_cast<T *>(panel), b, h, q + slice.begin, count,
                                 panel + plan.softmax, packed_p, pad);
                for (int64_t d = 0; d < c.value_dimension; d += k.nb) {
                    k.copy(shared, d / k.nb * panel_bytes, panel_bytes, panel, 0, panel_bytes, 1,
                           panel_bytes / element);
                    k.gemm(packed_p, 0, { sc * ab, ab }, panel, 0, { panel_bytes, bb }, output.data,
                           Offset(c, 3, b, h, q + slice.begin, d), { k.mb * out_row, out_row }, count,
                           std::min(k.nb, c.value_dimension - d), sc * k.kb, 0, 0, &epilogue);
                }
            }
            // Even workers without tail rows must wait before scores or V can be overwritten.
            if (worker.sync() != spert::Status::Ok) {
                Fail("cooperative PV synchronization failed");
            }
            q += rows;
        }
    }
}
}  // namespace

void ForwardCooperative(const Context &         c,
                        const CooperativePlan & plan,
                        const DLTensor *        inputs,
                        int64_t                 input_size,
                        const DLTensor *        output,
                        spert::Context &        worker,
                        void *                  shared,
                        void *                  local) {
    const int64_t id = worker.program_id(), workers = worker.grid_dim();
    if (!ValidateForward(c, inputs, input_size, output, 1, id, workers)) {
        Forward(c, inputs, input_size, output, 1, id, workers, {}, { local, plan.worker_bytes });
        return;
    }
    auto run = c.dtype == ::spacemit::core::dtype::kFloat16 ? Cooperative<_Float16> : Cooperative<float>;
    run(c, plan, inputs, *output, worker, static_cast<char *>(shared), static_cast<char *>(local));
}

void Forward(spert::Context * worker,
             void *           operator_ctx,
             const DLTensor * inputs,
             int64_t          input_size,
             const DLTensor * outputs,
             int64_t          output_size,
             bool             swin) {
    const workspace_detail::Site<Context> * site = nullptr;
    int64_t                                 id = 0, workers = 0;
    if (const char * error = workspace_detail::ValidateSiteForward(worker, operator_ctx, &site, &id, &workers)) {
        Fail(error);
    }
    if (swin != (site->context.mask_count == 2)) {
        Fail("prepared context has the wrong attention variant");
    }
    Forward(site->context, inputs, input_size, outputs, output_size, id, workers, worker->shared_buffer(),
            workspace_detail::Worker(*site, id));
}
}  // namespace mlir::speir::speoperator::attention_detail
