// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <string_view>

#include "contrib_ops/tensor_layout.h"
#include "spert.hpp"
#include "triton_kernel/kernel_library.h"
#include "utils/utils.h"

namespace spacemit::triton_kernel {
// Private ABI between the generated registry and the launcher. The registry
// expands tensor arguments into (rank, descriptor) pairs in DSL argument order.
struct MemRef {
    void *  base, *data;
    int64_t offset, size, stride;
};

struct RowCall {
    int64_t         context;
    MemRef *        views;
    int32_t         length;
    const int32_t * pitches;
    int32_t         rows;
};

struct StageCall {
    int64_t         context;
    MemRef *        views;
    const int32_t * scalars;
};

struct StageKernel {
    std::string_view name, element_types;
    size_t           pointers, scalars;
    void (*invoke)(StageCall);
};

struct RowKernel {
    std::string_view op, name, views;
    int              bits;
    int64_t          width;
    size_t           shared_bytes;
    void (*invoke)(RowCall);
    int64_t rows       = 1;
    int64_t min_length = 1, max_length = INT32_MAX;
    bool    balanced_workers = false;
};
}  // namespace spacemit::triton_kernel

#include <triton_registry.h>

namespace spacemit::triton_kernel {
#ifdef SPACEMIT_TRITON_HAS_STAGES
template <size_t N, size_t M> class Stage {
  public:
    Stage(std::string_view name, std::string_view element_types) {
        for (const auto & candidate : kStages) {
            if (candidate.name == name && candidate.element_types == element_types && candidate.pointers == N &&
                candidate.scalars == M) {
                kernel_ = &candidate;
                break;
            }
        }
    }

    explicit operator bool() const { return kernel_ != nullptr; }

    static MemRef Buffer(void * data, int64_t elements) { return { data, data, 0, elements, 1 }; }

    template <class T, size_t Size> static MemRef Buffer(T (&data)[Size]) { return Buffer(data, Size); }

    void Run(spert::Context & context, std::array<MemRef, N> views, const std::array<int32_t, M> & scalars) const {
        kernel_->invoke({ reinterpret_cast<int64_t>(&context), views.data(), scalars.data() });
    }

  private:
    const StageKernel * kernel_{};
};
#endif

// One program writes a tile of rows for one channel group. 's' ports see the
// entire sequence for that group, 'r' and 'o' see the current row tile.
// Store only geometry across calls. The executor can rebind every address.
template <size_t N> class RowPlan {
  public:
    using Ports = std::array<const DLTensor *, N>;

    void Bind(std::string_view op,
              const Ports &    ports,
              int64_t          groups,
              size_t           shared_bytes,
              int64_t          workers = 1,
              std::string_view entry   = {}) {
        kernel_        = nullptr;
        const auto & t = *ports.back();
        if (groups <= 0 || workers <= 0 || t.ndim != 3 || !t.shape || t.shape[2] % groups != 0 ||
            t.dtype.code != kDLFloat || t.dtype.lanes != 1) {
            return;
        }
        const auto width = t.shape[2] / groups;
        for (const auto & candidate : kRegistry) {
            if ((!entry.empty() && candidate.name != entry) || candidate.op != op || candidate.bits != t.dtype.bits ||
                candidate.width != width || candidate.views.size() != N || candidate.shared_bytes > shared_bytes ||
                t.shape[1] < candidate.min_length || t.shape[1] > candidate.max_length) {
                continue;
            }
            const int64_t bytes = candidate.bits / 8;
            std::copy_n(t.shape, 3, shape_);
            for (size_t i = 0; i < N; ++i) {
                if (!Validate(*ports[i], t.dtype, strides_[i], i == N - 1)) {
                    return;
                }
                const auto pitch = strides_[i][1] / bytes;
                // The DSL multiplies row indices by element pitches in signed i32.
                if (strides_[i][2] != bytes || pitch <= 0 || pitch > INT32_MAX ||
                    shape_[1] - 1 > (INT32_MAX - width) / pitch) {
                    return;
                }
                pitches_[i] = static_cast<int32_t>(pitch);
            }
            // Each full-sequence tile should have a worker and an equal share of work.
            // Tensor validation above bounds the product by the logical element count.
            const auto tasks = shape_[0] * ((shape_[1] - 1) / candidate.rows + 1) * groups;
            if (candidate.balanced_workers && (tasks < workers || tasks % workers != 0)) {
                continue;
            }
            groups_ = groups;
            dtype_  = t.dtype;
            kernel_ = &candidate;
            return;
        }
    }

    explicit operator bool() const { return kernel_ != nullptr; }

    std::string_view Name() const { return kernel_->name; }

    void ValidateBindings(const Ports & ports) const {
        const int64_t bytes = kernel_->bits / 8;
        for (size_t i = 0; i < N; ++i) {
            const auto & t = *ports[i];
            int64_t      live[3]{};
            SPINE_EXPECT(t.data && reinterpret_cast<uintptr_t>(t.data) % bytes == 0 &&
                             Validate(t, dtype_, live, false) && std::equal(live, live + 3, strides_[i]),
                         "Invalid live binding for {} on port {}", Name(), i);
        }
    }

    void Run(const Ports & ports, spert::Context * context, int64_t worker, int64_t workers) const {
        SPINE_EXPECT(kernel_ && context && worker >= 0 && worker < workers, "Invalid Triton row launch");
        ValidateBindings(ports);
        const int64_t         bytes  = kernel_->bits / 8;
        const auto            length = shape_[1];
        const auto            tiles  = (length - 1) / kernel_->rows + 1;
        const auto            tasks  = shape_[0] * tiles * groups_;
        std::array<MemRef, N> views{};
        for (auto task = worker; task < tasks; task += workers) {
            const auto row   = task % tiles * kernel_->rows;
            const auto group = task / tiles % groups_;
            const auto batch = task / tiles / groups_;
            const auto valid = std::min(kernel_->rows, length - row);
            for (size_t i = 0; i < N; ++i) {
                const bool sequence = kernel_->views[i] == 's';
                const auto offset =
                    batch * strides_[i][0] + (sequence ? 0 : row * strides_[i][1]) + group * kernel_->width * bytes;
                auto *     data = static_cast<uint8_t *>(ports[i]->data) + offset;
                const auto span = kernel_->width + ((sequence ? length : valid) - 1) * pitches_[i];
                views[i]        = { data, data, 0, span, 1 };
            }
            kernel_->invoke({ reinterpret_cast<int64_t>(context), views.data(), static_cast<int32_t>(length),
                              pitches_.data(), static_cast<int32_t>(valid) });
        }
    }

  private:
    bool Validate(const DLTensor & t, DLDataType dtype, int64_t (&strides)[3], bool output) const {
        using mlir::speir::speoperator::tensor_detail::ReadByteStrides;
        return t.ndim == 3 && t.dtype == dtype && ReadByteStrides(t, strides, output) &&
               std::equal(t.shape, t.shape + 3, shape_);
    }

    const RowKernel *      kernel_{};
    DLDataType             dtype_{};
    int64_t                groups_{}, shape_[3]{}, strides_[N][3]{};
    std::array<int32_t, N> pitches_{};
};

// Compact elementwise operators can view equal-sized contiguous tensors as
// full vector blocks. Their dispatch owns the original layout and alias checks.
template <size_t N> class CompactPlan {
  public:
    using Ports = typename RowPlan<N>::Ports;

    void Bind(std::string_view op, DLDataType dtype, int64_t count, size_t shared_bytes, std::string_view entry = {}) {
        plan_ = {};
        if (count <= 0 || dtype.code != kDLFloat || dtype.lanes != 1) {
            return;
        }
        for (const auto & candidate : kRegistry) {
            if ((!entry.empty() && candidate.name != entry) || candidate.op != op || candidate.bits != dtype.bits ||
                candidate.views.size() != N || candidate.views.back() != 'o' ||
                candidate.views.substr(0, N - 1).find_first_not_of('r') != std::string_view::npos ||
                count % candidate.width != 0 || candidate.shared_bytes > shared_bytes) {
                continue;
            }
            shape_     = { 1, count / candidate.width, candidate.width };
            auto  view = core::MakeTensor(nullptr, dtype, shape_.size(), shape_.data());
            Ports ports;
            ports.fill(&view);
            plan_.Bind(op, ports, 1, shared_bytes, 1, candidate.name);
            return;
        }
    }

    explicit operator bool() const { return static_cast<bool>(plan_); }

    std::string_view Name() const { return plan_.Name(); }

    void Run(const Ports & ports, spert::Context * context, int64_t worker, int64_t workers) const {
        std::array<DLTensor, N> blocks;
        Ports                   views;
        for (size_t i = 0; i < N; ++i) {
            SPINE_EXPECT(core::IsHostTensor(*ports[i]), "Invalid host tensor for {}", Name());
            blocks[i] = core::MakeTensor(ports[i]->data, ports[i]->dtype, shape_.size(), shape_.data());
            views[i]  = &blocks[i];
        }
        plan_.Run(views, context, worker, workers);
    }

  private:
    std::array<int64_t, 3> shape_{};
    RowPlan<N>             plan_;
};
}  // namespace spacemit::triton_kernel
