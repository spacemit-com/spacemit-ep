// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/operator_item.h"
#include "core/core.h"
#include "spe_kernel_artifacts.h"

#include <array>

namespace spacemit::operator_impl {
namespace {

namespace ext                 = mlir::speir::spekernel_ext;
namespace sk                  = mlir::speir::spekernel;
namespace artifacts           = cinn::backends;
namespace dtype               = core::dtype;
constexpr int64_t kFloatBytes = sizeof(float);
constexpr int64_t kHalfBytes  = sizeof(_spe_fp16_);
using Mv                      = decltype(&ext::scalar::spe_mv<float, float, float, 1, 1, EPILOGUE_TYPE_NONE, false>);

// Operand slots of pd_op.lstm_recurrence.
enum Slot : size_t { kXw = 0, kR = 1, kBias = 2, kInitialH = 3, kInitialC = 4, kInputSlots = 5 };

template <typename T, int NB, int KB> Mv SelectRowOrImeMv(artifacts::SpeKernelArch selected) {
#ifdef SPINE_OPERATOR_IMPL_HAS_IME2
    if constexpr (std::is_same_v<T, _spe_fp16_>) {
        if (selected == artifacts::SpeKernelArch::kIme2) {
            return ext::ime2::spe_mv<T, T, T, NB, KB, EPILOGUE_TYPE_NONE, false>;
        }
    }
#endif
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
    if constexpr (NB == 1 && KB == 1) {
        if (selected == artifacts::SpeKernelArch::kRvv) {
            return ext::rvv::spe_mv<T, T, T, NB, KB, EPILOGUE_TYPE_NONE, false>;
        }
    }
#endif
    SPINE_EXPECT(selected == artifacts::SpeKernelArch::kScalar, "Default LSTM recurrence MV artifact unavailable");
    return ext::scalar::spe_mv<T, T, T, NB, KB, EPILOGUE_TYPE_NONE, false>;
}

template <typename T> Mv SelectPermutedMv(artifacts::SpeKernelArch selected) {
    constexpr int NB = std::is_same_v<T, float> ? 16 : 32;
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
    if (selected == artifacts::SpeKernelArch::kRvv) {
        return ext::rvv::spe_mv<T, T, T, NB, 8, EPILOGUE_TYPE_NONE, true>;
    }
#endif
    SPINE_EXPECT(selected == artifacts::SpeKernelArch::kScalar,
                 "Default LSTM recurrence permuted MV artifact unavailable");
    return ext::scalar::spe_mv<T, T, T, NB, 8, EPILOGUE_TYPE_NONE, true>;
}

Mv SelectMv(uint64_t arch, DLDataType r_dtype, bool packed, int64_t nb, int64_t kb, bool perm_inner) {
    const int  id = static_cast<int>(r_dtype == dtype::kFloat16 ? artifacts::SpeKernelDType::kFloat16 :
                                                                  artifacts::SpeKernelDType::kFloat32);
    const auto selected =
        artifacts::SelectSpeMvNs(arch, id, id, id, EPILOGUE_TYPE_NONE, packed ? nb : 1, packed ? kb : 1, perm_inner)
            .arch;
    if (r_dtype == dtype::kFloat32) {
        return packed ? SelectPermutedMv<float>(selected) : SelectRowOrImeMv<float, 1, 1>(selected);
    }
    return perm_inner ? SelectPermutedMv<_spe_fp16_>(selected) :
           packed     ? SelectRowOrImeMv<_spe_fp16_, 32, 8>(selected) :
                        SelectRowOrImeMv<_spe_fp16_, 1, 1>(selected);
}

int64_t ResolveHiddenWidth(const std::vector<SpineTensorInfo> & inputs, bool packed) {
    if (packed) {
        const auto & xw_shape = inputs.at(kXw).shape;
        return xw_shape.size() == 3 && xw_shape[2] > 0 && xw_shape[2] % 4 == 0 ? xw_shape[2] / 4 : 0;
    }
    const auto & r_shape = inputs.at(kR).shape;
    return r_shape.size() == 2 ? r_shape[1] : 0;
}

int64_t Reserve(int64_t & bytes, int64_t count, int64_t width = kFloatBytes) {
    const auto offset = bytes;
    bytes             = detail::Add(bytes, detail::Align(detail::Multiply(count, width)));
    return offset;
}

void Sync(int64_t workers, spert::Context * context) {
    if (workers > 1) {
        SPINE_EXPECT(context && context->sync() == spert::Status::Ok,
                     "Default LSTM recurrence worker synchronization failed");
    }
}

// Computes only the recurrence of an LSTM. The input projection X*W is a separate
// matmul that already produced `xw`, so this dispatch reads no X and no W and
// prepares no data. Each step adds R*h to the matching xw row, applies both bias
// halves as part of the gate epilogue, and updates the cell and hidden state.
//
// The hidden state stays FP32 for DynamicQuantizeLSTM too. ORT re-quantizes it to
// UINT8 at every step, so results differ from ORT by a rounding-level amount
// (about 3e-4 in DefaultDynamicQuantizeLstm); that deviation is accepted in
// exchange for dropping three barriers per step and the extra workspace.
class SpineLstmRecurrenceDispatch final : public ComputeDispatch {
  public:
    SpineLstmRecurrenceDispatch(const OperatorItem &                 item,
                                const std::vector<SpineTensorInfo> & inputs,
                                const NativeKernelOptions &          options) :
        io_half_(inputs[kXw].dtype == dtype::kFloat16),
        r_half_(inputs[kR].dtype == dtype::kFloat16),
        r_bytes_(r_half_ ? kHalfBytes : kFloatBytes),
        packed_(inputs.at(kR).shape.size() == 5),
        nb_(packed_ ? (r_half_ ? 32 : 16) : 1),
        kb_(packed_ ? 8 : 1),
        perm_inner_(packed_ && inputs[kR].shape[3] == kb_),
        hidden_width_(ResolveHiddenWidth(inputs, packed_)),
        gate_width_(detail::Multiply(hidden_width_, 4)),
        nc_(packed_ && hidden_width_ > 0 ? detail::CeilDivide(hidden_width_, nb_) : 0),
        kc_(packed_ && hidden_width_ > 0 ? detail::CeilDivide(hidden_width_, kb_) : 0),
        block_bytes_(packed_ ? detail::Multiply(detail::Multiply(detail::Multiply(kc_, nb_), kb_), r_bytes_) : 0),
        has_bias_(inputs.size() > kBias && item.HasInput(kBias)),
        copy_(sk::get_spe_memcpy_function(options.arch)),
        fill_(sk::get_spe_fill_n_function(options.arch, kFloatBytes)),
        sigmoid_(detail::SelectUnary2D(options.arch, dtype::kFloat32, sk::spe_unary_op::Sigmoid)),
        tanh_(detail::SelectUnary2D(options.arch, dtype::kFloat32, sk::spe_unary_op::Tanh)),
        add_(detail::SelectBinary2D(options.arch, dtype::kFloat32, sk::spe_binary_op::ADD)),
        multiply_(detail::SelectBinary2D(options.arch, dtype::kFloat32, sk::spe_binary_op::MUL)) {
        if (packed_) {
            SPINE_EXPECT(hidden_width_ > 0, "Default LSTM recurrence requires positive hidden_size for packed R");
            SPINE_EXPECT(perm_inner_ || r_half_, "Default LSTM recurrence packed FP32 R requires the permuted layout");
            const core::SpineDims expected_r{ 4, nc_, kc_, perm_inner_ ? kb_ : nb_, perm_inner_ ? nb_ : kb_ };
            SPINE_EXPECT(inputs[kR].shape == expected_r,
                         "Default LSTM recurrence requires a [4,nc,kc,inner0,inner1] packed recurrent weight");
        } else {
            SPINE_EXPECT(inputs.at(kR).shape.size() == 2 && hidden_width_ > 0 && inputs[kR].shape[0] == gate_width_,
                         "Default LSTM recurrence requires a [4H,H] recurrent weight");
        }
        mv_ = SelectMv(options.arch, inputs[kR].dtype, packed_, nb_, kb_, perm_inner_);
        SPINE_EXPECT(copy_ && fill_ && sigmoid_ && tanh_ && add_ && multiply_,
                     "Default LSTM recurrence helper kernel unavailable");
        if (io_half_ || r_half_) {
            f16_to_f32_ = detail::SelectCast2D(options.arch, dtype::kFloat16, dtype::kFloat32);
            f32_to_f16_ = detail::SelectCast2D(options.arch, dtype::kFloat32, dtype::kFloat16);
            SPINE_EXPECT(f16_to_f32_ && f32_to_f16_, "Default LSTM recurrence FP16 cast kernel unavailable");
        }
    }

    std::string_view Name() const override { return "lstm_recurrence"; }

    size_t WorkspaceBytes() const override { return workspace_bytes_; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const std::vector<SpineTensorInfo> & outputs,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs[kXw].shape.size() == 3 && inputs[kR].shape.size() == (packed_ ? 5U : 2U),
                     "Default LSTM recurrence requires rank-3 XW and rank-2 or packed rank-5 R");
        sequences_ = inputs[kXw].shape[0];
        batch_     = inputs[kXw].shape[1];
        const core::SpineDims expected_r =
            packed_ ? core::SpineDims{ 4, nc_, kc_, perm_inner_ ? kb_ : nb_, perm_inner_ ? nb_ : kb_ } :
                      core::SpineDims{ gate_width_, hidden_width_ };
        SPINE_EXPECT(
            sequences_ >= 0 && batch_ >= 0 && inputs[kXw].shape[2] == gate_width_ && inputs[kR].shape == expected_r,
            "Default LSTM recurrence xw/r shape mismatch");
        workers_       = options.workers;
        input_layouts_ = {};
        for (size_t slot = 0; slot < inputs.size(); ++slot) {
            if (item.HasInput(slot)) {
                input_layouts_[slot] = detail::Layout(inputs[slot]);
            }
        }
        SPINE_EXPECT(input_layouts_[kR].Compact(), "Default LSTM recurrence requires a compact canonical R matrix");

        SPINE_EXPECT(!has_bias_ || (inputs[kBias].shape == (core::SpineDims{ 1, detail::Multiply(gate_width_, 2) }) &&
                                    input_layouts_[kBias].Compact()),
                     "Default LSTM recurrence bias must be compact FP32 [1,8H]");
        const core::SpineDims state_shape{ 1, batch_, hidden_width_ };
        for (size_t slot : { kInitialH, kInitialC }) {
            SPINE_EXPECT(slot >= inputs.size() || !item.HasInput(slot) || inputs[slot].shape == state_shape,
                         "Default LSTM recurrence initial state shape mismatch");
        }
        for (size_t slot = 0; slot < outputs.size(); ++slot) {
            const auto shape = slot == 0 ? core::SpineDims{ sequences_, 1, batch_, hidden_width_ } : state_shape;
            SPINE_EXPECT(outputs[slot].shape == shape, "Default LSTM recurrence output shape mismatch");
            output_layouts_[slot] = detail::Layout(outputs[slot]);
        }

        const auto state_count = detail::Multiply(batch_, hidden_width_);
        int64_t    bytes       = 0;
        hidden_offset_         = Reserve(bytes, state_count);
        cell_offset_           = Reserve(bytes, state_count);
        // One xw row (gate pre-activations) and the R*h result per worker, plus
        // small FP16 staging buffers for h and R*h when R is FP16.
        int64_t worker_bytes   = detail::Align(detail::Multiply(detail::Multiply(gate_width_, 2), kFloatBytes));
        h_half_offset_         = r_half_ ? Reserve(worker_bytes, hidden_width_, kHalfBytes) : 0;
        mv_half_offset_        = r_half_ ? Reserve(worker_bytes, gate_width_, kHalfBytes) : 0;
        worker_bytes_          = worker_bytes;
        worker_offset_         = Reserve(bytes, workers_, worker_bytes_);
        tcm_budget_            = options.shared_mem_bytes;
        // Splitting hidden columns across workers needs a second hidden buffer: step
        // t reads one and writes the other, so no worker overwrites a value another
        // worker still reads in that step. Batch-row splits update in place.
        hidden_next_offset_    = Reserve(bytes, batch_ < workers_ ? state_count : 0);
        workspace_bytes_       = static_cast<size_t>(bytes);
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker, worker_num, workers_);
        if (batch_ == 0) {
            return;
        }
        SPINE_EXPECT(workspace, "Default LSTM recurrence requires external workspace");
        // Each worker owns a rectangle of batch rows x hidden columns. Whole batch
        // rows need no cross-worker traffic; when there are fewer rows than workers
        // the hidden columns (and with them the matching R rows) are split instead,
        // at the price of one barrier per step to publish the new hidden state.
        const bool gate_split  = batch_ < worker_num;
        const auto b0          = gate_split ? 0 : detail::PartitionStart(batch_, worker, worker_num);
        const auto b1          = gate_split ? batch_ : detail::PartitionStart(batch_, worker + 1, worker_num);
        const auto block_start = packed_ ? (gate_split ? detail::PartitionStart(nc_, worker, worker_num) : 0) : 0;
        const auto block_end   = packed_ ? (gate_split ? detail::PartitionStart(nc_, worker + 1, worker_num) : nc_) : 0;
        const auto j0          = packed_    ? std::min(hidden_width_, block_start * nb_) :
                                 gate_split ? detail::PartitionStart(hidden_width_, worker, worker_num) :
                                              0;
        const auto j1          = packed_    ? std::min(hidden_width_, block_end * nb_) :
                                 gate_split ? detail::PartitionStart(hidden_width_, worker + 1, worker_num) :
                                              hidden_width_;
        const bool owns        = b0 < b1 && j0 < j1;
        auto *     base        = static_cast<uint8_t *>(workspace);
        const auto at          = [&](int64_t offset) {
            return reinterpret_cast<float *>(base + offset);
        };
        // Row splits update hidden in place (hidden[1] aliases hidden[0]); column
        // splits alternate between two buffers.
        float *    hidden[2] = { at(hidden_offset_), gate_split ? at(hidden_next_offset_) : at(hidden_offset_) };
        auto *     cell      = at(cell_offset_);
        const auto each_row  = [&](auto && fn) {
            if (!owns) {
                return;
            }
            for (int64_t batch = b0; batch < b1; ++batch) {
                fn(batch * hidden_width_ + j0, batch * hidden_width_ + j1);
            }
        };
        const auto init_state = [&](size_t slot, float * state) {
            auto * bound = slot < inputs.size() ? detail::BufferData(inputs[slot]) : nullptr;
            float  zero  = 0.0f;
            each_row([&](int64_t begin, int64_t end) {
                if (bound && sequences_) {
                    ReadRange(bound, input_layouts_[slot], state, begin, end);
                } else {
                    fill_(state + begin, end - begin, &zero);
                }
            });
        };
        init_state(kInitialH, hidden[0]);
        init_state(kInitialC, cell);

        if (sequences_ != 0) {
            auto *     xw              = detail::BufferData(inputs[kXw]);
            auto *     r               = static_cast<uint8_t *>(detail::BufferData(inputs[kR]));
            const auto row_bytes       = static_cast<size_t>(hidden_width_) * static_cast<size_t>(r_bytes_);
            const auto gate_blocks     = block_end - block_start;
            const auto slice_bytes     = static_cast<size_t>(gate_blocks) * static_cast<size_t>(block_bytes_);
            auto *     scratch         = at(worker_offset_ + worker * worker_bytes_);
            // A barrier may resume this tile on another physical worker. Borrow
            // TCM only for an uninterrupted slice, and keep shared state in DDR.
            const bool synchronizes    = worker_num > 1 && gate_split;
            uint8_t *  cached_r        = nullptr;
            const auto prepare_scratch = [&] {
                scratch  = at(worker_offset_ + worker * worker_bytes_);
                cached_r = nullptr;
                if (!owns || !context || tcm_budget_ < static_cast<size_t>(worker_bytes_)) {
                    return;
                }
                const auto shared   = context->shared_buffer();
                const auto capacity = std::min(tcm_budget_, shared.size);
                if (!shared.data || reinterpret_cast<uintptr_t>(shared.data) % SPINE_CACHE_LINE != 0 ||
                    capacity < static_cast<size_t>(worker_bytes_)) {
                    return;
                }
                scratch = static_cast<float *>(shared.data);
                // Reuse R across batch rows, or across time only without barriers.
                if (b1 - b0 > 1 || (!synchronizes && sequences_ > 1)) {
                    if (packed_) {
                        if (static_cast<size_t>(4 * gate_blocks) <=
                            (capacity - worker_bytes_) / static_cast<size_t>(block_bytes_)) {
                            cached_r   = reinterpret_cast<uint8_t *>(scratch) + worker_bytes_;
                            auto * dst = cached_r;
                            for (int64_t gate = 0; gate < 4; ++gate) {
                                copy_(dst, r + (gate * nc_ + block_start) * block_bytes_,
                                      static_cast<int64_t>(slice_bytes));
                                dst += slice_bytes;
                            }
                        }
                    } else {
                        const auto owned_rows = 4 * (j1 - j0);
                        if (static_cast<size_t>(owned_rows) <= (capacity - worker_bytes_) / row_bytes) {
                            cached_r   = reinterpret_cast<uint8_t *>(scratch) + worker_bytes_;
                            auto * dst = cached_r;
                            ForEachGateSpan(j0, j1, [&](int64_t begin, int64_t count) {
                                copy_(dst, r + begin * row_bytes, static_cast<int64_t>(count * row_bytes));
                                dst += count * row_bytes;
                            });
                        }
                    }
                }
            };
            if (!synchronizes) {
                prepare_scratch();
            }
            const auto * bias = has_bias_ ? static_cast<const float *>(detail::BufferData(inputs[kBias])) : nullptr;

            for (int64_t time = 0; time < sequences_; ++time) {
                auto * previous = hidden[time & 1];
                auto * next     = hidden[(time + 1) & 1];
                // Publishes the state written by the previous step (or the initial
                // state) before any worker reads all of it.
                if (gate_split) {
                    Sync(worker_num, context);
                }
                if (!owns) {
                    continue;
                }
                // Reacquire after every barrier.
                if (synchronizes) {
                    prepare_scratch();
                }
                auto * scratch_bytes   = reinterpret_cast<uint8_t *>(scratch);
                auto * gates           = scratch;
                auto * recurrent_gates = gates + gate_width_;
                auto * h_half          = r_half_ ? scratch_bytes + h_half_offset_ : nullptr;
                auto * mv_half = r_half_ ? reinterpret_cast<_spe_fp16_ *>(scratch_bytes + mv_half_offset_) : nullptr;
                for (int64_t batch = b0; batch < b1; ++batch) {
                    const auto row    = time * batch_ + batch;
                    const auto offset = batch * hidden_width_;
                    ReadGates(xw, row, j0, j1, gates);
                    auto *     input   = previous + offset;
                    auto *     next_r  = cached_r;
                    const auto project = [&](void * vec, void * out_buf, auto && post) {
                        if (packed_) {
                            const auto count = j1 - j0;
                            for (int64_t gate = 0; gate < 4; ++gate) {
                                const auto begin = gate * hidden_width_ + j0;
                                auto *     w_ptr = next_r ? next_r : r + (gate * nc_ + block_start) * block_bytes_;
                                mv_(vec, w_ptr, nullptr, static_cast<uint8_t *>(out_buf) + begin * r_bytes_,
                                    hidden_width_, count, nullptr);
                                post(begin, count);
                                if (next_r) {
                                    next_r += slice_bytes;
                                }
                            }
                        } else {
                            ForEachGateSpan(j0, j1, [&](int64_t begin, int64_t count) {
                                mv_(vec, next_r ? next_r : r + begin * row_bytes, nullptr,
                                    static_cast<uint8_t *>(out_buf) + begin * r_bytes_, hidden_width_, count, nullptr);
                                post(begin, count);
                                if (next_r) {
                                    next_r += count * row_bytes;
                                }
                            });
                        }
                    };
                    if (r_half_) {
                        f32_to_f16_(input, 0, hidden_width_ * kFloatBytes, h_half, 0, hidden_width_ * kHalfBytes, 1,
                                    hidden_width_);
                        project(h_half, mv_half, [&](int64_t begin, int64_t count) {
                            f16_to_f32_(mv_half + begin, 0, count * kHalfBytes, recurrent_gates + begin, 0,
                                        count * kFloatBytes, 1, count);
                        });
                    } else {
                        project(input, recurrent_gates, [](int64_t, int64_t) {});
                    }
                    UpdateGates(gates, recurrent_gates, bias, next + offset, cell + offset, j0, j1);
                    StoreRow(next + offset + j0, detail::BufferData(outputs[0]), output_layouts_[0],
                             row * hidden_width_ + j0, j1 - j0);
                }
            }
        }

        auto * final_hidden = hidden[sequences_ & 1];
        each_row([&](int64_t begin, int64_t end) {
            StoreRow(final_hidden + begin, detail::BufferData(outputs[1]), output_layouts_[1], begin, end - begin);
            StoreRow(cell + begin, detail::BufferData(outputs[2]), output_layouts_[2], begin, end - begin);
        });
    }

  private:
    // Calls fn(begin, count) for the gate-row ranges owned by hidden columns
    // [j0, j1): one range over all 4H gate rows when the columns are the full
    // width, otherwise one range per gate. `begin` indexes gate rows and so
    // doubles as the row index into the row-major [4H, H] recurrent matrix.
    template <typename Fn> void ForEachGateSpan(int64_t j0, int64_t j1, Fn && fn) const {
        if (j1 - j0 == hidden_width_) {
            fn(int64_t(0), gate_width_);
            return;
        }
        for (int64_t gate = 0; gate < 4; ++gate) {
            fn(gate * hidden_width_ + j0, j1 - j0);
        }
    }

    // Copies the owned part of one xw row into FP32 scratch. xw is an input and
    // must stay unchanged.
    void ReadGates(void * xw, int64_t row, int64_t j0, int64_t j1, float * gates) const {
        ForEachGateSpan(j0, j1, [&](int64_t begin, int64_t count) {
            const auto   offset = input_layouts_[kXw].Offset(row * gate_width_ + begin);
            const auto * source = static_cast<const uint8_t *>(xw) + offset;
            if (io_half_) {
                f16_to_f32_(const_cast<uint8_t *>(source), 0, count * input_layouts_[kXw].element_bytes, gates + begin,
                            0, count * kFloatBytes, 1, count);
            } else {
                copy_(gates + begin, source, count * kFloatBytes);
            }
        });
    }

    void ReadRange(void * source, const TensorLayout & layout, float * target, int64_t begin, int64_t end) const {
        for (auto pos = begin; pos < end;) {
            const auto length = layout.Run(pos, end);
            const auto offset = layout.Offset(pos);
            if (io_half_) {
                f16_to_f32_(source, offset, length * layout.element_bytes, target + pos, 0, length * kFloatBytes, 1,
                            length);
            } else {
                const auto * data = static_cast<const uint8_t *>(source) + offset;
                copy_(target + pos, data, length * kFloatBytes);
            }
            pos += length;
        }
    }

    // Stores `count` FP32 values starting at flat element `index` of the output.
    void StoreRow(float * source, void * target, const TensorLayout & layout, int64_t index, int64_t count) const {
        if (!target) {
            return;
        }
        const auto offset = layout.Offset(index);
        if (io_half_) {
            f32_to_f16_(source, 0, count * kFloatBytes, target, offset, count * layout.element_bytes, 1, count);
        } else {
            copy_(static_cast<uint8_t *>(target) + offset, source, count * kFloatBytes);
        }
    }

    // Updates hidden columns [j0, j1) of one batch row. `gates` holds the xw row
    // and receives the activated gates; `h` and `c` point at the row. The ONNX
    // bias is [Wb | Rb]; both halves belong to the same gate pre-activation.
    void UpdateGates(float *       gates,
                     float *       projection,
                     const float * bias,
                     float *       h,
                     float *       c,
                     int64_t       j0,
                     int64_t       j1) const {
        const auto count     = j1 - j0;
        // Use the same four gate rectangles as MV, preserving the original
        // addition order. Projection scratch is dead after the first addition
        // and can hold Wb + Rb without another allocation.
        const auto rows      = count == hidden_width_ ? 1 : 4;
        const auto cols      = count == hidden_width_ ? gate_width_ : count;
        const auto stride    = (rows == 1 ? gate_width_ : hidden_width_) * kFloatBytes;
        const auto add_gates = [&](const float * lhs, const float * rhs, float * out) {
            add_(const_cast<float *>(lhs) + j0, 0, stride, const_cast<float *>(rhs) + j0, 0, stride, out + j0, 0,
                 stride, rows, cols, rows, cols);
        };
        add_gates(gates, projection, gates);
        if (bias) {
            add_gates(bias, bias + gate_width_, projection);
            add_gates(gates, projection, gates);
        }
        // Gates i, o and f are consecutive rows of width H; each row's owned
        // columns are the same [j0, j1).
        const auto activate = [](detail::Unary2DFunction kernel, sk::spe_unary_op op, float * input, float * output,
                                 int64_t rows, int64_t cols, int64_t stride) {
            sk::spe_unary_config config{};
            config.op = op;
            kernel(input, 0, stride, output, 0, stride, rows, cols, &config);
        };
        const auto row_stride = hidden_width_ * kFloatBytes;
        auto *     candidate  = gates + 3 * hidden_width_;
        if (count == hidden_width_) {
            // Full width: the three sigmoid gates are one contiguous run.
            activate(sigmoid_, sk::spe_unary_op::Sigmoid, gates, gates, 1, 3 * count, 3 * count * kFloatBytes);
        } else {
            activate(sigmoid_, sk::spe_unary_op::Sigmoid, gates + j0, gates + j0, 3, count, row_stride);
        }
        activate(tanh_, sk::spe_unary_op::Tanh, candidate + j0, candidate + j0, 1, count, count * kFloatBytes);
        for (int64_t j = j0; j < j1; ++j) {
            // ONNX orders the gates as input, output, forget, and cell.
            c[j] = gates[2 * hidden_width_ + j] * c[j] + gates[j] * candidate[j];
        }
        activate(tanh_, sk::spe_unary_op::Tanh, c + j0, h + j0, 1, count, count * kFloatBytes);
        const auto pitch = count * kFloatBytes;
        multiply_(h + j0, 0, pitch, gates + hidden_width_ + j0, 0, pitch, h + j0, 0, pitch, 1, count, 1, count);
    }

    const bool                            io_half_, r_half_;
    const int64_t                         r_bytes_;
    const bool                            packed_;
    const int64_t                         nb_, kb_;
    const bool                            perm_inner_;
    const int64_t                         hidden_width_, gate_width_;
    const int64_t                         nc_, kc_, block_bytes_;
    const bool                            has_bias_;
    Mv                                    mv_{ nullptr };
    const sk::spe_memcpy_function_def     copy_;
    const sk::spe_fill_n_function_def     fill_;
    const detail::Unary2DFunction         sigmoid_, tanh_;
    const detail::Binary2DFunction        add_, multiply_;
    detail::Cast2DFunction                f16_to_f32_{ nullptr }, f32_to_f16_{ nullptr };
    std::array<TensorLayout, kInputSlots> input_layouts_;
    std::array<TensorLayout, 3>           output_layouts_;
    int64_t                               sequences_{ 0 }, batch_{ 0 }, workers_{ 0 };
    int64_t hidden_offset_{ 0 }, hidden_next_offset_{ 0 }, cell_offset_{ 0 }, worker_offset_{ 0 }, worker_bytes_{ 0 };
    int64_t h_half_offset_{ 0 }, mv_half_offset_{ 0 };
    size_t  tcm_budget_{ 0 };
    size_t  workspace_bytes_{ 0 };
};

}  // namespace

std::unique_ptr<ComputeDispatch> CreateLstmRecurrenceDispatch(const OperatorItem &                 item,
                                                              const std::vector<SpineTensorInfo> & inputs,
                                                              const std::vector<SpineTensorInfo> & outputs,
                                                              const NativeKernelOptions &          options) {
    SPINE_EXPECT(inputs.size() >= 2 && inputs.size() <= kInputSlots && outputs.size() == 3 && item.HasInput(kXw) &&
                     item.HasInput(kR),
                 "Default LSTM recurrence requires XW, R and three output slots");
    const auto io        = inputs[kXw].dtype;
    const auto recurrent = inputs[kR].dtype;
    SPINE_EXPECT((io == dtype::kFloat32 || io == dtype::kFloat16) &&
                     (recurrent == dtype::kFloat32 || recurrent == dtype::kFloat16),
                 "Default LSTM recurrence I/O or R dtype is unsupported");
    SPINE_EXPECT(!item.HasInput(kBias) || inputs.at(kBias).dtype == dtype::kFloat32,
                 "Default LSTM recurrence requires an FP32 bias");
    for (size_t slot : { kInitialH, kInitialC }) {
        SPINE_EXPECT(!item.HasInput(slot) || inputs.at(slot).dtype == io,
                     "Default LSTM recurrence initial state dtype mismatch");
    }
    for (const auto & output : outputs) {
        SPINE_EXPECT(output.dtype == io, "Default LSTM recurrence output dtype mismatch");
    }
    return std::make_unique<SpineLstmRecurrenceDispatch>(item, inputs, options);
}
}  // namespace spacemit::operator_impl
