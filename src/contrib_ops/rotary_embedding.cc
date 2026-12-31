// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "contrib_ops/rotary_embedding.h"
#include "contrib_ops/tensor_layout.h"
#include "contrib_ops/whole_operator_workspace.h"
#include "spacemit_epc_core.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <locale>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>

#include "core/core.h"
#include "spe_kernel_cxx_helper.h"

namespace mlir::speir::speoperator {

namespace {
namespace sk = mlir::speir::spekernel;
using namespace rotary_embedding_detail;

[[noreturn]] void Fail(const char * reason) {
    std::fprintf(stderr, "RotaryEmbeddingForward: %s\n", reason);
    std::abort();
}

const char * Parse(const char * text, Attributes * attributes) {
    if (!text) {
        return "missing attributes";
    }
    std::istringstream entries(text);
    std::string        entry;
    unsigned           seen = 0;
    while (std::getline(entries, entry, ';')) {
        const auto split = entry.find('=');
        if (split == std::string::npos) {
            return "malformed attribute";
        }
        const auto key    = entry.substr(0, split);
        int64_t *  target = nullptr;
        unsigned   bit    = 0;
        if (key == "num_heads") {
            target = &attributes->heads;
            bit    = 1;
        } else if (key == "interleaved") {
            target = &attributes->interleaved;
            bit    = 2;
        } else if (key == "rotary_embedding_dim") {
            target = &attributes->rotary;
            bit    = 4;
        } else {
            return "unknown attribute";
        }
        if (seen & bit) {
            return "duplicate attribute";
        }
        seen |= bit;
        std::istringstream number(entry.substr(split + 1));
        number.imbue(std::locale::classic());
        number >> std::noskipws;
        if (!(number >> *target) || !number.eof() || *target < 0) {
            return "invalid integer attribute";
        }
    }
    return attributes->interleaved > 1 ? "interleaved must be zero or one" : nullptr;
}

const char * Validate(const DLTensor *   inputs,
                      int64_t            input_size,
                      const DLTensor *   outputs,
                      int64_t            output_size,
                      const Attributes & attributes,
                      Geometry *         geometry,
                      int64_t (&pitches)[4][4]) {
    if (!inputs || !outputs || input_size != 3 || output_size != 1) {
        return "expected three inputs and one output";
    }
    const int64_t rank = inputs[0].ndim;
    if (rank != 3 && rank != 4) {
        return "expected rank three or four data";
    }
    const auto dtype = inputs[0].dtype;
    if (dtype != ::spacemit::core::dtype::kFloat16 && dtype != ::spacemit::core::dtype::kFloat32) {
        return "unsupported dtype";
    }
    for (int operand = 0; operand < 4; ++operand) {
        const auto & value         = operand < 3 ? inputs[operand] : outputs[0];
        const auto   expected_rank = operand == 1 || operand == 2 ? 3 : rank;
        if (value.ndim != expected_rank || value.dtype != dtype || value.data ||
            !tensor_detail::ReadByteStrides(value, pitches[operand], operand == 3)) {
            return "invalid descriptor or byte span";
        }
    }
    const auto * shape = inputs[0].shape;
    geometry->batch    = shape[0];
    geometry->heads    = rank == 3 ? attributes.heads : shape[1];
    geometry->sequence = shape[rank == 3 ? 1 : 2];
    if (geometry->heads <= 0 || (rank == 3 && shape[2] % geometry->heads) ||
        (rank == 4 && attributes.heads && attributes.heads != geometry->heads)) {
        return "head count disagrees with shape";
    }
    geometry->dimension = rank == 3 ? shape[2] / geometry->heads : shape[3];
    geometry->rotary    = attributes.rotary ? attributes.rotary : geometry->dimension;
    if (geometry->rotary <= 0 || geometry->rotary > geometry->dimension || geometry->rotary % 2) {
        return "invalid rotary dimension";
    }
    for (int i = 1; i < 3; ++i) {
        if (inputs[i].shape[0] != geometry->batch || inputs[i].shape[1] != geometry->sequence ||
            inputs[i].shape[2] != geometry->rotary / 2) {
            return "cache shape must be batch, sequence, half rotary";
        }
    }
    if (!std::equal(shape, shape + rank, outputs[0].shape)) {
        return "output shape disagrees with input";
    }
    return nullptr;
}

Kernels SelectKernels(DLDataType dtype, uint64_t arch) {
    const bool   half = dtype == ::spacemit::core::dtype::kFloat16;
    // The SPE registry uses its software FP16 type on hosts and native half on devices.
    const auto & type = half ? typeid(_spe_fp16_) : typeid(float);
    return Kernels{ half ? pointwise::SelectBinary<_spe_fp16_, sk::spe_binary_op::MUL>(arch) :
                           pointwise::SelectBinary<float, sk::spe_binary_op::MUL>(arch),
                    half ? pointwise::SelectBinary<_spe_fp16_, sk::spe_binary_op::ADD>(arch) :
                           pointwise::SelectBinary<float, sk::spe_binary_op::ADD>(arch),
                    half ? pointwise::SelectBinary<_spe_fp16_, sk::spe_binary_op::SUB>(arch) :
                           pointwise::SelectBinary<float, sk::spe_binary_op::SUB>(arch),
                    sk::get_spe_permute_3d_function(arch, half ? sizeof(_Float16) : sizeof(float)),
                    sk::get_spe_memcpy_function(arch),
                    spekernel_ext::get_spe_rotary_non_interleaved_function(arch, type) };
}

struct WorkspacePlan {
    int64_t rows{};
    size_t  plane_bytes{}, bytes{};
};

WorkspacePlan PlanWorkspace(const Context & context, int64_t row_limit, size_t byte_budget = 0) {
    WorkspacePlan  plan{};
    const uint64_t element = context.dtype == ::spacemit::core::dtype::kFloat16 ? 2 : 4;
    if (row_limit <= 0 || context.geometry.sequence <= 0 || context.geometry.rotary <= 0 ||
        uint64_t(context.geometry.rotary / 2) > workspace_detail::kLimit / element) {
        return plan;
    }
    const uint64_t half_bytes = uint64_t(context.geometry.rotary / 2) * element;
    const size_t   alignment  = workspace_detail::kAlignment;
    const size_t   planes =
        context.strides_bytes[1][1] == int64_t(half_bytes) && context.strides_bytes[2][1] == int64_t(half_bytes) ? 5 :
                                                                                                                     7;
    if (!half_bytes) {
        return plan;
    }
    const size_t budget = byte_budget ? std::min(byte_budget, workspace_detail::kLimit) : workspace_detail::kLimit;
    const size_t plane_budget = budget / planes / alignment * alignment;
    plan.rows = std::min<uint64_t>(std::min(context.geometry.sequence, row_limit), plane_budget / half_bytes);
    if (!plan.rows || !workspace_detail::Align(size_t(plan.rows) * half_bytes, &plan.plane_bytes)) {
        return {};
    }
    plan.bytes = planes * plan.plane_bytes;
    return plan;
}

size_t WorkspaceBytes(const Context & context, int64_t row_limit, size_t preferred_budget = 0) {
    auto plan = PlanWorkspace(context, row_limit, preferred_budget);
    if (!plan.rows) {
        plan = PlanWorkspace(context, 1);
    }
    return plan.bytes;
}

static_assert(std::is_trivially_copyable_v<Context>);

int64_t DataOffset(const Context & context, int operand, int64_t b, int64_t h, int64_t s, int64_t d) {
    const auto * stride = context.strides_bytes[operand];
    return context.ranks[operand] == 3 ?
               b * stride[0] + s * stride[1] + (h * context.geometry.dimension + d) * stride[2] :
               b * stride[0] + h * stride[1] + s * stride[2] + d * stride[3];
}

int64_t CacheOffset(const Context & context, int operand, int64_t b, int64_t s, int64_t p) {
    const auto * stride = context.strides_bytes[operand];
    return b * stride[0] + s * stride[1] + p * stride[2];
}

template <typename T> T Load(const DLTensor & tensor, int64_t offset) {
    T result;
    sk::scalar::spe_memcpy(&result, static_cast<const char *>(tensor.data) + offset, sizeof(T));
    return result;
}

template <typename T> void Store(const DLTensor & tensor, int64_t offset, T value) {
    sk::scalar::spe_memcpy(static_cast<char *>(tensor.data) + offset, &value, sizeof(T));
}

// Volatile enforces the same materialized product boundary as separate MUL and
// ADD/SUB kernels, including when the compiler permits FP32 FMA contraction.
template <typename T> T Product(T a, T b) {
    volatile T product = static_cast<T>(float(a) * float(b));
    return product;
}

template <typename T>
void ExecuteScalar(const Context &          context,
                   const DLTensor * const * inputs,
                   const DLTensor &         output,
                   int64_t                  begin,
                   int64_t                  end) {
    const auto &  g    = context.geometry;
    const int64_t half = g.rotary / 2;
    for (int64_t row = begin; row < end; ++row) {
        const int64_t s = row % g.sequence, h = (row / g.sequence) % g.heads, b = row / g.sequence / g.heads;
        for (int64_t p = 0; p < half; ++p) {
            const int64_t i  = context.attributes.interleaved ? 2 * p : p;
            const int64_t j  = context.attributes.interleaved ? 2 * p + 1 : p + half;
            const T       a  = Load<T>(*inputs[0], DataOffset(context, 0, b, h, s, i));
            const T       z  = Load<T>(*inputs[0], DataOffset(context, 0, b, h, s, j));
            const T       c  = Load<T>(*inputs[1], CacheOffset(context, 1, b, s, p));
            const T       t  = Load<T>(*inputs[2], CacheOffset(context, 2, b, s, p));
            const T       ac = Product(a, c), zs = Product(z, t), zc = Product(z, c), as = Product(a, t);
            Store(output, DataOffset(context, 3, b, h, s, i), T(float(ac) - float(zs)));
            Store(output, DataOffset(context, 3, b, h, s, j), T(float(zc) + float(as)));
        }
        for (int64_t d = g.rotary; d < g.dimension; ++d) {
            Store(output, DataOffset(context, 3, b, h, s, d), Load<T>(*inputs[0], DataOffset(context, 0, b, h, s, d)));
        }
    }
}

template <typename T>
void Execute(const Context &          context,
             const DLTensor * const * inputs,
             const DLTensor &         output,
             int64_t                  begin,
             int64_t                  end,
             spert::SharedBufferView  shared) {
    if (begin == end) {
        return;
    }
    const auto &      g             = context.geometry;
    const auto &      kernels       = *context.kernels;
    constexpr int64_t element_bytes = sizeof(T);
    const int64_t     half          = g.rotary / 2;
    const int64_t     half_bytes    = half * element_bytes;

    // Direct fused non-interleaved kernel: zero scratch planes, zero memcpy,
    // bit-exact staged product rounding, and rank-3 (b, s, h) cache reuse.
    if (!context.attributes.interleaved && kernels.rotary_non_interleaved) {
        bool direct = true;
        for (int operand = 0; direct && operand < 4; ++operand) {
            const auto & value = operand < 3 ? *inputs[operand] : output;
            direct &= reinterpret_cast<uintptr_t>(value.data) % element_bytes == 0;
            direct &= context.strides_bytes[operand][context.ranks[operand] - 1] == element_bytes;
        }
        if (!direct) {
            ExecuteScalar<T>(context, inputs, output, begin, end);
            return;
        }
        const int64_t tail_bytes = (g.dimension - g.rotary) * element_bytes;
        if (context.ranks[0] == 3) {
            const int64_t head_stride = g.dimension * element_bytes;
            for (int64_t row = begin; row < end;) {
                const int64_t h     = row % g.heads;
                const int64_t s     = (row / g.heads) % g.sequence;
                const int64_t b     = row / g.heads / g.sequence;
                const int64_t count = std::min(end - row, g.heads - h);
                const auto *  src   = static_cast<const char *>(inputs[0]->data) + DataOffset(context, 0, b, h, s, 0);
                auto *        dst   = static_cast<char *>(output.data) + DataOffset(context, 3, b, h, s, 0);
                const auto *  cos   = static_cast<const char *>(inputs[1]->data) + CacheOffset(context, 1, b, s, 0);
                const auto *  sin   = static_cast<const char *>(inputs[2]->data) + CacheOffset(context, 2, b, s, 0);
                kernels.rotary_non_interleaved(src, cos, sin, dst, count, head_stride, head_stride, 0, 0, half,
                                               tail_bytes);
                row += count;
            }
        } else {
            const int64_t src_s_stride = context.strides_bytes[0][2];
            const int64_t dst_s_stride = context.strides_bytes[3][2];
            const int64_t cos_s_stride = context.strides_bytes[1][1];
            const int64_t sin_s_stride = context.strides_bytes[2][1];
            for (int64_t row = begin; row < end;) {
                const int64_t s     = row % g.sequence;
                const int64_t h     = (row / g.sequence) % g.heads;
                const int64_t b     = row / g.sequence / g.heads;
                const int64_t count = std::min(end - row, g.sequence - s);
                const auto *  src   = static_cast<const char *>(inputs[0]->data) + DataOffset(context, 0, b, h, s, 0);
                auto *        dst   = static_cast<char *>(output.data) + DataOffset(context, 3, b, h, s, 0);
                const auto *  cos   = static_cast<const char *>(inputs[1]->data) + CacheOffset(context, 1, b, s, 0);
                const auto *  sin   = static_cast<const char *>(inputs[2]->data) + CacheOffset(context, 2, b, s, 0);
                kernels.rotary_non_interleaved(src, cos, sin, dst, count, src_s_stride, dst_s_stride, cos_s_stride,
                                               sin_s_stride, half, tail_bytes);
                row += count;
            }
        }
        return;
    }

    const bool dense_cache = context.strides_bytes[1][1] == half_bytes && context.strides_bytes[2][1] == half_bytes;
    const auto aligned     = workspace_detail::AlignView(shared);
    bool       packed      = aligned.data && kernels.multiply && kernels.add && kernels.subtract && kernels.copy &&
                  (!context.attributes.interleaved || kernels.permute);
    // Registry fallbacks use typed loads: byte-strided and unaligned descriptors
    // must keep using the byte-safe scalar memcpy kernel. Outer negative/broadcast
    // strides are valid for the packed path as well.
    for (int operand = 0; packed && operand < 4; ++operand) {
        const auto & value = operand < 3 ? *inputs[operand] : output;
        packed &= reinterpret_cast<uintptr_t>(value.data) % element_bytes == 0;
        // The prepared snapshot is also used for addressing. Native callers
        // normalize irrelevant unit-axis pitches when validating the layout.
        packed &= context.strides_bytes[operand][context.ranks[operand] - 1] == element_bytes;
    }
    WorkspacePlan plan{};
    if (packed) {
        plan = PlanWorkspace(context, std::min(g.sequence, end - begin), aligned.size);
    }
    const int64_t capacity    = plan.rows;
    const int64_t plane_bytes = plan.plane_bytes;
    if (capacity == 0) {
        ExecuteScalar<T>(context, inputs, output, begin, end);
        return;
    }

    auto *        real                   = static_cast<char *>(aligned.data);
    auto *        result_real            = real + plane_bytes;
    auto *        imag                   = result_real + plane_bytes;
    auto *        tmp0                   = imag + plane_bytes;
    auto *        tmp1                   = tmp0 + plane_bytes;
    // Pack spans real -> imag with a two-plane stride; unpack spans result_real
    // -> imag with a one-plane stride. No real-result copy back is necessary.
    const int64_t input_sequence_stride  = context.strides_bytes[0][context.ranks[0] - 2];
    const int64_t output_sequence_stride = context.strides_bytes[3][context.ranks[3] - 2];
    const int64_t tail_bytes             = (g.dimension - g.rotary) * element_bytes;
    for (int64_t row = begin; row < end;) {
        const int64_t s = row % g.sequence, h = (row / g.sequence) % g.heads, b = row / g.sequence / g.heads;
        const int64_t rows     = std::min({ capacity, end - row, g.sequence - s });
        const int64_t elements = rows * half;
        auto *        src      = static_cast<char *>(inputs[0]->data) + DataOffset(context, 0, b, h, s, 0);
        auto *        dst      = static_cast<char *>(output.data) + DataOffset(context, 3, b, h, s, 0);
        auto *        cos      = static_cast<char *>(inputs[1]->data) + CacheOffset(context, 1, b, s, 0);
        auto *        sin      = static_cast<char *>(inputs[2]->data) + CacheOffset(context, 2, b, s, 0);
        if (context.attributes.interleaved) {
            kernels.permute(src, 0, { input_sequence_stride, 2 * element_bytes, element_bytes }, real, 0,
                            { 2 * plane_bytes, half_bytes, element_bytes }, { rows, half, 2 }, { 2, rows, half },
                            { 2, 0, 1 });
        } else {
            for (int64_t i = 0; i < rows; ++i) {
                kernels.copy(real + i * half_bytes, src + i * input_sequence_stride, half_bytes);
                kernels.copy(imag + i * half_bytes, src + i * input_sequence_stride + half_bytes, half_bytes);
            }
        }
        if (!dense_cache) {
            auto * packed_cos = tmp1 + plane_bytes;
            auto * packed_sin = packed_cos + plane_bytes;
            for (int64_t i = 0; i < rows; ++i) {
                kernels.copy(packed_cos + i * half_bytes, cos + i * context.strides_bytes[1][1], half_bytes);
                kernels.copy(packed_sin + i * half_bytes, sin + i * context.strides_bytes[2][1], half_bytes);
            }
            cos = packed_cos;
            sin = packed_sin;
        }
        const auto binary = [&](const pointwise::Binary & kernel, void * a, void * z, void * result) {
            kernel(a, 0, element_bytes, z, 0, element_bytes, result, 0, element_bytes, 1, elements, 1, elements);
        };
        binary(kernels.multiply, real, cos, tmp0);
        binary(kernels.multiply, imag, sin, tmp1);
        binary(kernels.subtract, tmp0, tmp1, result_real);
        binary(kernels.multiply, imag, cos, tmp0);
        binary(kernels.multiply, real, sin, tmp1);
        binary(kernels.add, tmp0, tmp1, imag);
        if (context.attributes.interleaved) {
            kernels.permute(result_real, 0, { plane_bytes, half_bytes, element_bytes }, dst, 0,
                            { output_sequence_stride, 2 * element_bytes, element_bytes }, { 2, rows, half },
                            { rows, half, 2 }, { 1, 2, 0 });
        } else {
            for (int64_t i = 0; i < rows; ++i) {
                kernels.copy(dst + i * output_sequence_stride, result_real + i * half_bytes, half_bytes);
                kernels.copy(dst + i * output_sequence_stride + half_bytes, imag + i * half_bytes, half_bytes);
            }
        }
        if (tail_bytes > 0) {
            for (int64_t i = 0; i < rows; ++i) {
                kernels.copy(dst + i * output_sequence_stride + g.rotary * element_bytes,
                             src + i * input_sequence_stride + g.rotary * element_bytes, tail_bytes);
            }
        }
        row += rows;
    }
}

const char * Configure(const DLTensor *   inputs,
                       int64_t            input_size,
                       const DLTensor *   outputs,
                       int64_t            output_size,
                       const Attributes & attributes,
                       Context *          context) {
    if (const auto * error = Validate(inputs, input_size, outputs, output_size, attributes, &context->geometry,
                                      context->strides_bytes)) {
        return error;
    }
    context->dtype      = inputs[0].dtype;
    context->attributes = attributes;
    for (int operand = 0; operand < 4; ++operand) {
        const auto & value      = operand < 3 ? inputs[operand] : outputs[0];
        context->ranks[operand] = value.ndim;
        std::copy_n(value.shape, value.ndim, context->shapes[operand]);
    }
    return nullptr;
}
}  // namespace

namespace rotary_embedding_detail {
// Registry function objects live for the process; allocator-owned site state
// contains only a pointer, so releasing it never requires a C++ destructor.
static const Kernels & ResolveKernels(DLDataType dtype, uint64_t arch) {
    static std::mutex                                       mutex;
    static std::map<std::pair<uint32_t, uint64_t>, Kernels> cache;
    const auto                  key = std::make_pair(::spacemit::core::DTypeKey(dtype), arch);
    std::lock_guard<std::mutex> lock(mutex);
    if (auto found = cache.find(key); found != cache.end()) {
        return found->second;
    }
    return cache.emplace(key, SelectKernels(dtype, arch)).first->second;
}

Selection Select(const Attributes & attributes, DLDataType dtype, uint64_t arch) {
    return { attributes, dtype, &ResolveKernels(dtype, arch) };
}

const char * PreparePlan(const DLTensor *                      inputs,
                         int64_t                               input_size,
                         const DLTensor *                      outputs,
                         int64_t                               output_size,
                         const Attributes &                    attributes,
                         uint64_t                              arch,
                         uint32_t                              workers,
                         size_t                                preferred_budget,
                         workspace_detail::Prepared<Context> * result) {
    if (!inputs || input_size <= 0) {
        return "invalid rotary input";
    }
    return BindPlan(Select(attributes, inputs[0].dtype, arch), inputs, input_size, outputs, output_size, workers,
                    preferred_budget, result);
}

const char * BindPlan(const Selection &                     selection,
                      const DLTensor *                      inputs,
                      int64_t                               input_size,
                      const DLTensor *                      outputs,
                      int64_t                               output_size,
                      uint32_t                              workers,
                      size_t                                preferred_budget,
                      workspace_detail::Prepared<Context> * result) {
    if (!result || !inputs || input_size <= 0 || !selection.kernels || inputs[0].dtype != selection.dtype) {
        return "invalid selection or prepared result";
    }
    Context context{};
    if (const char * error = Configure(inputs, input_size, outputs, output_size, selection.attributes, &context)) {
        return error;
    }
    context.kernels = selection.kernels;
    size_t bytes    = 0;
    if (workers && (context.attributes.interleaved || !context.kernels->rotary_non_interleaved)) {
        const int64_t total     = context.geometry.batch * context.geometry.heads * context.geometry.sequence;
        const int64_t row_limit = std::min(context.geometry.sequence, total / workers + (total % workers != 0));
        bytes                   = WorkspaceBytes(context, row_limit, preferred_budget);
        if (!bytes) {
            return "rotary workspace overflow";
        }
    }
    result->context      = context;
    result->worker_bytes = bytes;
    return nullptr;
}

bool CanUseScratch(const Context & context, size_t aligned_bytes) {
    return aligned_bytes > 0 && PlanWorkspace(context, 1, aligned_bytes).rows > 0;
}

void Forward(const Context &          context,
             const DLTensor * const * inputs,
             const DLTensor &         output,
             int64_t                  begin,
             int64_t                  end,
             spert::SharedBufferView  scratch) {
    if (context.dtype == ::spacemit::core::dtype::kFloat16) {
        Execute<_Float16>(context, inputs, output, begin, end, scratch);
    } else {
        Execute<float>(context, inputs, output, begin, end, scratch);
    }
}
}  // namespace rotary_embedding_detail

int32_t RotaryEmbeddingPrepare(SpineCompilerRuntimeContext * runtime,
                               int64_t                       site,
                               const DLTensor *              inputs,
                               int64_t                       input_size,
                               const DLTensor *              outputs,
                               int64_t                       output_size,
                               const char *                  attributes) {
    if (!workspace_detail::ValidSiteSlot(runtime, site)) {
        return -1;
    }
    Attributes parsed{};
    if (const char * error = Parse(attributes, &parsed)) {
        std::fprintf(stderr, "RotaryEmbeddingPrepare: %s\n", error);
        return -1;
    }
    workspace_detail::Prepared<Context> prepared{};
    if (const char * error = rotary_embedding_detail::PreparePlan(inputs, input_size, outputs, output_size, parsed,
                                                                  workspace_detail::DefaultBackendArch(),
                                                                  runtime->num_threads, 0, &prepared)) {
        std::fprintf(stderr, "RotaryEmbeddingPrepare: %s\n", error);
        return -1;
    }
    return workspace_detail::Prepare(runtime, site, prepared.context, prepared.worker_bytes);
}

void RotaryEmbeddingForward(spert::Context * worker,
                            void *           operator_ctx,
                            const DLTensor * inputs,
                            int64_t          input_size,
                            const DLTensor * outputs,
                            int64_t          output_size) {
    const workspace_detail::Site<Context> * site = nullptr;
    int64_t                                 id = 0, workers = 0;
    if (const char * error = workspace_detail::ValidateSiteForward(worker, operator_ctx, &site, &id, &workers)) {
        Fail(error);
    }
    const auto & context = site->context;
    if (!context.kernels) {
        Fail("invalid prepared context");
    }
    if (!inputs || !outputs || input_size != 3 || output_size != 1) {
        Fail("expected three inputs and one output");
    }
    // Prepare already checked geometry, overflow and output non-overlap. Only
    // live bases may change; require the complete prepared metadata here.
    for (int operand = 0; operand < 4; ++operand) {
        const auto & value = operand < 3 ? inputs[operand] : outputs[0];
        int64_t      pitches[4]{};
        if (!value.data || value.ndim != context.ranks[operand] || value.dtype != context.dtype ||
            !tensor_detail::ReadByteStrides(value, pitches) ||
            !std::equal(value.shape, value.shape + value.ndim, context.shapes[operand]) ||
            !std::equal(pitches, pitches + value.ndim, context.strides_bytes[operand])) {
            Fail("live metadata differs from Prepare");
        }
    }
    const auto & geometry = context.geometry;
    const auto [begin, end] =
        workspace_detail::PartitionWork(geometry.batch * geometry.heads * geometry.sequence, id, workers);
    const DLTensor * views[]{ &inputs[0], &inputs[1], &inputs[2] };
    auto             shared   = workspace_detail::AlignView(worker->shared_buffer());
    const auto       external = workspace_detail::Worker(*site, id);
    // Both choices use the same exact plane planner. Prefer actual TCM whenever
    // it holds a complete row; otherwise borrow this worker's external slice.
    if ((!shared.data || !PlanWorkspace(context, 1, shared.size).rows) && external.data) {
        shared = external;
    }
    rotary_embedding_detail::Forward(context, views, outputs[0], begin, end, shared);
}
}  // namespace mlir::speir::speoperator
