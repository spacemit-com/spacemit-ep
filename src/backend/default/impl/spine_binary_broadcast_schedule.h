// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/impl/native_kernel_utils.h"

namespace spacemit::operator_impl::detail {
// Element-based geometry for the byte-pitch binary 2D ABI. Runtime tensors
// retain actual independent input/output pitches in element units.
class BinaryBroadcastSchedule {
  public:
    struct Rectangle {
        int64_t rows, cols;
        int64_t lhs_offset, rhs_offset;
        int64_t lhs_rows, lhs_cols, rhs_rows, rhs_cols;
        int64_t lhs_pitch, rhs_pitch;
        int64_t output_offset, output_pitch;
    };

    void Schedule(const core::SpineDims & lhs, const core::SpineDims & rhs, const core::SpineDims & output) {
        ScheduleTensors(SpineTensorInfo{ core::dtype::kInt8, lhs }, SpineTensorInfo{ core::dtype::kInt8, rhs },
                        SpineTensorInfo{ core::dtype::kInt8, output });
    }

    void ScheduleTensors(const SpineTensorInfo & a_spec,
                         const SpineTensorInfo & b_spec,
                         const SpineTensorInfo & out_spec) {
        const auto & lhs      = a_spec.shape;
        const auto & rhs      = b_spec.shape;
        const auto & output   = out_spec.shape;
        const auto   a_layout = Layout(a_spec), b_layout = Layout(b_spec), out_layout = Layout(out_spec);
        Product(lhs);
        Product(rhs);
        count_            = Product(output);
        const size_t rank = std::max(lhs.size(), rhs.size());
        if (output.size() != rank) {
            SPINE_THROW_INVALID_ARGUMENT("native binary output rank mismatch");
        }
        shape_ = output;
        lhs_stride_.assign(rank, 0);
        rhs_stride_.assign(rank, 0);
        output_stride_.resize(rank);
        for (size_t d = rank; d-- > 0;) {
            const int64_t a = d >= rank - lhs.size() ? lhs[d - (rank - lhs.size())] : 1;
            const int64_t b = d >= rank - rhs.size() ? rhs[d - (rank - rhs.size())] : 1;
            if ((a != b && a != 1 && b != 1) || output[d] != (a == 1 ? b : a)) {
                SPINE_THROW_INVALID_ARGUMENT("invalid native binary broadcast shape");
            }
            lhs_stride_[d]    = a == 1 ? 0 : a_layout.strides[d - (rank - lhs.size())] / a_layout.element_bytes;
            rhs_stride_[d]    = b == 1 ? 0 : b_layout.strides[d - (rank - rhs.size())] / b_layout.element_bytes;
            output_stride_[d] = out_layout.strides[d] / out_layout.element_bytes;
        }
        inner_ = 1;
        if (!count_) {
            return;
        }
        for (size_t d = rank; d-- > 0;) {
            if (shape_[d] == 1) {
                // Removing the declared singleton C axis can expose a padded
                // W/H axis as a noncontiguous native column dimension.
                bool removable = true;
                if (d + 1 == shape_.size()) {
                    for (size_t previous = d; previous-- > 0;) {
                        if (shape_[previous] == 1) {
                            continue;
                        }
                        removable = (lhs_stride_[previous] == 0 || lhs_stride_[previous] == 1) &&
                                    (rhs_stride_[previous] == 0 || rhs_stride_[previous] == 1) &&
                                    output_stride_[previous] == 1;
                        break;
                    }
                }
                if (removable) {
                    Erase(d);
                }
            } else if (d + 1 < shape_.size() && lhs_stride_[d] == Multiply(lhs_stride_[d + 1], shape_[d + 1]) &&
                       rhs_stride_[d] == Multiply(rhs_stride_[d + 1], shape_[d + 1]) &&
                       output_stride_[d] == Multiply(output_stride_[d + 1], shape_[d + 1])) {
                // Both operands must be contiguous across the boundary, or
                // broadcast across both axes. A row scalar alone is insufficient.
                shape_[d]         = Multiply(shape_[d], shape_[d + 1]);
                lhs_stride_[d]    = lhs_stride_[d + 1];
                rhs_stride_[d]    = rhs_stride_[d + 1];
                output_stride_[d] = output_stride_[d + 1];
                Erase(d + 1);
            }
        }
        inner_ = shape_.empty() ? 1 : shape_.back();
    }

    int64_t Count() const { return count_; }

    int64_t WorkerStart(int64_t worker, int64_t workers, bool preserve_rhs_broadcast) const {
        if (!preserve_rhs_broadcast || inner_ < 2 || rhs_stride_.back() != 0 || lhs_stride_.back() != 1) {
            return PartitionStart(count_, worker, workers);
        }
        // A one-column slice loses the distinction between a row scalar and a vector.
        // Split each row into pairs, with an odd tail included in the last pair.
        const auto pairs = inner_ / 2;
        const auto group = PartitionStart((count_ / inner_) * pairs, worker, workers);
        return (group / pairs) * inner_ + (group % pairs) * 2;
    }

    // A physical output rectangle never crosses an incompatible broadcast
    // boundary. The optional capacity also bounds every FP32 bridge buffer.
    Rectangle Slice(int64_t begin, int64_t end, int64_t capacity = INT64_MAX) const {
        const size_t  rank   = shape_.size();
        const int64_t column = begin % inner_;
        int64_t       row    = begin / inner_;
        Rectangle     result{};
        result.cols = std::min({ end - begin, inner_ - column, capacity });
        result.rows = 1;
        if (column == 0 && result.cols == inner_ && rank >= 2) {
            result.rows = std::min((end - begin) / inner_, shape_[rank - 2] - row % shape_[rank - 2]);
        }
        result.rows           = std::min(result.rows, capacity / result.cols);
        const bool lhs_scalar = rank == 0 || lhs_stride_.back() == 0;
        const bool rhs_scalar = rank == 0 || rhs_stride_.back() == 0;
        result.lhs_offset     = lhs_scalar ? 0 : column;
        result.rhs_offset     = rhs_scalar ? 0 : column;
        result.output_offset  = column;
        for (size_t d = rank ? rank - 1 : 0; d-- > 0;) {
            const int64_t coordinate = row % shape_[d];
            row /= shape_[d];
            result.lhs_offset += coordinate * lhs_stride_[d];
            result.rhs_offset += coordinate * rhs_stride_[d];
            result.output_offset += coordinate * output_stride_[d];
        }
        result.lhs_cols           = lhs_scalar ? 1 : result.cols;
        result.rhs_cols           = rhs_scalar ? 1 : result.cols;
        const bool lhs_row_scalar = rank < 2 || lhs_stride_[rank - 2] == 0;
        const bool rhs_row_scalar = rank < 2 || rhs_stride_[rank - 2] == 0;
        result.lhs_rows           = lhs_row_scalar ? 1 : result.rows;
        result.rhs_rows           = rhs_row_scalar ? 1 : result.rows;
        result.lhs_pitch          = lhs_row_scalar ? result.lhs_cols : lhs_stride_[rank - 2];
        result.rhs_pitch          = rhs_row_scalar ? result.rhs_cols : rhs_stride_[rank - 2];
        result.output_pitch       = rank < 2 ? result.cols : output_stride_[rank - 2];
        return result;
    }

  private:
    void Erase(size_t axis) {
        shape_.erase(shape_.begin() + axis);
        lhs_stride_.erase(lhs_stride_.begin() + axis);
        rhs_stride_.erase(rhs_stride_.begin() + axis);
        output_stride_.erase(output_stride_.begin() + axis);
    }

    core::SpineDims shape_, lhs_stride_, rhs_stride_, output_stride_;
    int64_t         count_{ 0 }, inner_{ 1 };
};
}  // namespace spacemit::operator_impl::detail
