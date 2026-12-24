// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_packed_kernels.h"
#include "backend/default/operator_item.h"
#include "paddle/common/conv_transpose_geometry.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"

namespace spacemit::operator_impl {
namespace {
namespace sk        = mlir::speir::spekernel;
namespace ext       = mlir::speir::spekernel_ext;
namespace artifacts = cinn::backends;
using detail::Add;
using detail::Align;
using detail::CeilDivide;
using detail::Multiply;

// Each worker owns a disjoint output slice. Overlapping taps accumulate into
// the slice before its epilogue runs.
template <typename T, typename Output = T> class ConvTransposeDispatch final : public ComputeDispatch {
    static constexpr bool kInteger    = std::is_same_v<T, int8_t>;
    static constexpr bool kRequantize = std::is_same_v<Output, int8_t>;
    using Col                         = std::conditional_t<kInteger, int32_t, T>;
    using Acc                         = std::conditional_t<kInteger, int32_t, float>;
    using Col2im                      = decltype(&ext::scalar::spe_col2im_2d_nc_common<Col, Acc>);
    using Finalize                    = decltype(&ext::scalar::spe_conv2d_transpose_finalize<T>);
    using Quantize                    = decltype(&ext::scalar::spe_conv2d_transpose_finalize_quantize);

  public:
    ConvTransposeDispatch(const OperatorItem &                 item,
                          const std::vector<SpineTensorInfo> & inputs,
                          const SpineTensorInfo &              output,
                          const NativeKernelOptions &          options) :
        kind_(item.OpType()),
        mb_(item.GetIntAttribute("mb")),
        nb_(item.GetIntAttribute("nb")),
        kb_(item.GetIntAttribute("kb")),
        groups_(item.GetIntAttribute("group")),
        perm_inner_(item.GetBoolAttribute("perm_inner")),
        kernel_(item.GetIntsAttribute("kernel_size")),
        strides_(item.GetIntsAttribute("strides")),
        dilations_(item.GetIntsAttribute("dilations")),
        pads_(item.GetIntsAttribute("paddings")),
        logical_weight_(item.GetIntsAttribute("logical_weight_shape")),
        output_padding_(item.GetIntsAttribute("output_padding")),
        output_size_(item.GetIntsAttribute("output_size")),
        algorithm_(item.GetStringAttribute("padding_algorithm", "NOTSET")),
        format_(item.GetStringAttribute("data_format")),
        rank_(kernel_.size()) {
        SPINE_EXPECT(inputs.size() == 9 && item.HasInput(0) && item.HasInput(1) && item.IsConstantInput(1),
                     "ConvTranspose requires the prepared nine-slot algorithm contract");
        const bool half      = std::is_same_v<T, _spe_fp16_>;
        const bool wide_tile = nb_ == 32 && mb_ == (half || kInteger ? 16 : 8) && kb_ == (kInteger ? 16 : 8) &&
                               perm_inner_ == std::is_same_v<T, float>;
        const bool narrow_tile = mb_ == 8 && nb_ == 16 && kb_ == 8 && perm_inner_ == !kInteger;
        SPINE_EXPECT((wide_tile || narrow_tile) && item.GetBoolAttribute("pack_pad_row") == !perm_inner_ &&
                         item.GetStringAttribute("matrix_kernel") == MatrixKernel(),
                     "ConvTranspose matrix and packed storage contract disagree");
        for (size_t i = 0; i < inputs.size(); ++i) {
            present_[i] = item.HasInput(i);
            if (i > 0 && present_[i]) {
                parameter_shapes_[i]       = inputs[i].shape;
                const bool frame_parameter = kInteger && !kRequantize && i >= 5 && i <= 7;
                SPINE_EXPECT(i == 2 || frame_parameter || item.IsConstantInput(i),
                             "ConvTranspose metadata must be prepared");
            }
        }
        if constexpr (kInteger) {
            SPINE_EXPECT(
                present_[5] && present_[6] && present_[7] && present_[8] == kRequantize && !present_[3] && !present_[4],
                "INT8 ConvTranspose requires scale, correction, input zp and an output zp for I8 results");
        } else {
            SPINE_EXPECT(!present_[5] && !present_[6] && !present_[7] && !present_[8],
                         "floating ConvTranspose cannot consume integer metadata");
        }
        SPINE_EXPECT(rank_ >= 1 && rank_ <= 3 && strides_.size() == rank_ && dilations_.size() == rank_ &&
                         logical_weight_.size() == rank_ + 2 && groups_ > 0,
                     "ConvTranspose invalid spatial attributes");
        kh_ = rank_ >= 2 ? kernel_[rank_ - 2] : 1;
        kw_ = kernel_.back();
        kd_ = rank_ == 3 ? kernel_[0] : 1;
        sh_ = rank_ >= 2 ? strides_[rank_ - 2] : 1;
        sw_ = strides_.back();
        dh_ = rank_ >= 2 ? dilations_[rank_ - 2] : 1;
        dw_ = dilations_.back();
        SPINE_EXPECT(logical_weight_[0] > 0 && logical_weight_[0] % groups_ == 0 && logical_weight_[1] > 0,
                     "ConvTranspose logical channel/group mismatch");
        icg_  = logical_weight_[0] / groups_;
        ocg_  = logical_weight_[1];
        nc_   = CeilDivide(ocg_, nb_);
        kc_   = CeilDivide(icg_, kb_);
        taps_ = detail::Product(kernel_);
        SPINE_EXPECT(inputs[1].shape == (core::SpineDims{ groups_, taps_, nc_, kc_, perm_inner_ ? kb_ : nb_,
                                                          perm_inner_ ? nb_ : kb_ }),
                     "ConvTranspose packed weight layout mismatch");
        SPINE_EXPECT(!present_[2] || inputs[2].shape == core::SpineDims{ Multiply(ocg_, groups_) },
                     "ConvTranspose bias must cover global channels");
        if constexpr (kInteger) {
            SPINE_EXPECT(inputs[5].shape == core::SpineDims{ ocg_ } &&
                             inputs[6].shape == (core::SpineDims{ Multiply(Multiply(groups_, taps_), nc_), nb_ }),
                         "ConvTranspose quantization metadata layout mismatch");
        }
        a_block_ = Multiply(Multiply(mb_, kb_), int64_t(sizeof(T)));
        a_bytes_ = Multiply(kc_, a_block_);
        b_block_ = Multiply(Multiply(nb_, kb_), int64_t(sizeof(T)));
        b_row_   = Multiply(kc_, b_block_);
        matrix_ =
            detail::SelectMmt4dKernel(options.arch, inputs[0].dtype, kInteger ? core::dtype::kInt32 : output.dtype, mb_,
                                      nb_, kb_, perm_inner_, EPILOGUE_TYPE_NONE);
        pack_     = sk::get_spe_pack_function_v2(options.arch, detail::PackTileLayout(inputs[0].dtype, mb_, kb_));
        fill_pad_ = sk::get_spe_fill_n_function(options.arch, sizeof(T));
        fill_acc_ = sk::get_spe_fill_n_function(options.arch, sizeof(Acc));
        SPINE_EXPECT(matrix_ && pack_ && fill_pad_ && fill_acc_, "ConvTranspose public matrix/pack/fill unavailable");
        const auto col_dtype = static_cast<int>(kInteger ? artifacts::SpeKernelDType::kInt32 :
                                                half     ? artifacts::SpeKernelDType::kFloat16 :
                                                           artifacts::SpeKernelDType::kFloat32);
        const auto acc_dtype =
            static_cast<int>(kInteger ? artifacts::SpeKernelDType::kInt32 : artifacts::SpeKernelDType::kFloat32);
        const auto col_ns = artifacts::SelectSpeCol2im2dNcCommonNs(options.arch, col_dtype, acc_dtype);
        col2im_           = ext::scalar::spe_col2im_2d_nc_common<Col, Acc>;
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
        if (col_ns.arch == artifacts::SpeKernelArch::kRvv) {
            col2im_ = ext::rvv::spe_col2im_2d_nc_common<Col, Acc>;
        }
#endif
        if constexpr (kRequantize) {
            const auto ns = artifacts::SelectSpeConv2dTransposeFinalizeQuantizeNs(options.arch);
            quantize_     = ext::scalar::spe_conv2d_transpose_finalize_quantize;
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
            if (ns.arch == artifacts::SpeKernelArch::kRvv) {
                quantize_ = ext::rvv::spe_conv2d_transpose_finalize_quantize;
            }
#endif
        } else if constexpr (!kInteger) {
            const auto ns = artifacts::SelectSpeConv2dTransposeFinalizeNs(options.arch, col_dtype);
            finalize_     = ext::scalar::spe_conv2d_transpose_finalize<T>;
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
            if (ns.arch == artifacts::SpeKernelArch::kRvv) {
                finalize_ = ext::rvv::spe_conv2d_transpose_finalize<T>;
            }
#endif
        }
    }

    std::string_view Name() const override {
        return kInteger ? "conv_transpose_nd_mmt4d_int8" : "conv_transpose_nd_mmt4d";
    }

    size_t WorkspaceBytes() const override { return Multiply(worker_bytes_, workers_); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(kind_ == item.OpType() && item.GetIntsAttribute("kernel_size") == kernel_ &&
                         item.GetIntsAttribute("strides") == strides_ &&
                         item.GetIntsAttribute("dilations") == dilations_ &&
                         item.GetIntsAttribute("paddings") == pads_ && item.GetIntAttribute("group") == groups_ &&
                         item.GetIntAttribute("mb") == mb_ && item.GetIntAttribute("nb") == nb_ &&
                         item.GetIntAttribute("kb") == kb_ && item.GetBoolAttribute("perm_inner") == perm_inner_ &&
                         item.GetBoolAttribute("pack_pad_row") == !perm_inner_ &&
                         item.GetStringAttribute("matrix_kernel") == MatrixKernel() &&
                         item.GetIntsAttribute("logical_weight_shape") == logical_weight_ &&
                         item.GetIntsAttribute("output_padding") == output_padding_ &&
                         item.GetIntsAttribute("output_size") == output_size_ &&
                         item.GetStringAttribute("padding_algorithm", "NOTSET") == algorithm_ &&
                         item.GetStringAttribute("data_format") == format_ && inputs.size() == present_.size(),
                     "ConvTranspose redispatch changes immutable selection");
        for (size_t i = 1; i < inputs.size(); ++i) {
            if (present_[i]) {
                SPINE_EXPECT(inputs[i].shape == parameter_shapes_[i], "ConvTranspose prepared operand changed");
                SPINE_EXPECT(detail::Layout(inputs[i]).Compact(), "ConvTranspose parameters must be contiguous");
            }
        }
        SPINE_EXPECT(inputs[0].shape.size() == rank_ + 2 && output.shape.size() == rank_ + 2,
                     "ConvTranspose activation rank mismatch");
        ::common::ConvTransposeGeometry geometry;
        SPINE_EXPECT(
            ::common::ResolveConvTransposeGeometry(inputs[0].shape, logical_weight_, strides_, dilations_, pads_,
                                                   output_padding_, output_size_, groups_, algorithm_, &geometry) &&
                geometry.output_shape == output.shape,
            "ConvTranspose output geometry mismatch");
        resolved_pads_ = std::move(geometry.pads);
        SPINE_EXPECT(kernel_ == geometry.kernel, "ConvTranspose logical and specialized kernels disagree");
        input_       = detail::Layout(inputs[0]);
        output_      = detail::Layout(output);
        hi_          = rank_ >= 2 ? inputs[0].shape[rank_ - 1] : 1;
        wi_          = inputs[0].shape[rank_];
        ho_          = rank_ >= 2 ? output.shape[rank_ - 1] : 1;
        wo_          = output.shape[rank_];
        di_          = rank_ == 3 ? inputs[0].shape[1] : 1;
        dout_        = rank_ == 3 ? output.shape[1] : 1;
        ph_          = rank_ >= 2 ? resolved_pads_[rank_ - 2] : 0;
        pw_          = resolved_pads_[rank_ - 1];
        // With kernel == stride and zero resolved pads, an exactly scaled
        // output extent rules out dilation gaps and uncovered output cells.
        disjoint_2d_ = kInteger && rank_ == 2 && kh_ == sh_ && kw_ == sw_ && ho_ == hi_ * sh_ && wo_ == wi_ * sw_ &&
                       std::all_of(resolved_pads_.begin(), resolved_pads_.end(), [](int64_t pad) { return pad == 0; });
        col_offset_ = Align(a_bytes_);
        acc_offset_ = Align(Add(col_offset_, Multiply(Multiply(mb_, nb_), int64_t(sizeof(Col)))));
        pad_offset_ =
            disjoint_2d_ ? acc_offset_ : Align(Add(acc_offset_, Multiply(Multiply(mb_, nb_), int64_t(sizeof(Acc)))));
        worker_bytes_                   = Align(Add(pad_offset_, Multiply(Multiply(kc_, kb_), int64_t(sizeof(T)))));
        width_tiles_                    = CeilDivide(disjoint_2d_ ? wi_ : wo_, mb_);
        const auto jobs_per_batch_group = disjoint_2d_ ? hi_ : Multiply(Multiply(dout_, ho_), nc_);
        jobs_    = Multiply(Multiply(Multiply(output.shape.front(), groups_), width_tiles_), jobs_per_batch_group);
        workers_ = options.workers;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        SPINE_EXPECT(worker_num == workers_ && workspace, "ConvTranspose workspace/worker mismatch");
        const auto * x      = static_cast<const uint8_t *>(detail::BufferData(inputs[0]));
        const auto * weight = static_cast<const uint8_t *>(detail::BufferData(inputs[1]));
        auto *       y      = static_cast<uint8_t *>(detail::BufferData(outputs[0]));
        SPINE_EXPECT(x && weight && y, "ConvTranspose requires bound data");
        auto * scratch = static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_;
        auto * col     = reinterpret_cast<Col *>(scratch + col_offset_);
        auto * acc     = reinterpret_cast<Acc *>(scratch + acc_offset_);
        auto * pad     = reinterpret_cast<T *>(scratch + pad_offset_);
        T      zero{};
        if constexpr (kInteger) {
            zero = *static_cast<const int8_t *>(detail::BufferData(inputs[7]));
        }
        fill_pad_(pad, kc_ * kb_, &zero);
        const auto * bias       = static_cast<const float *>(detail::BufferData(inputs[2]));
        auto *       correction = static_cast<int32_t *>(detail::BufferData(inputs[6]));
        const auto * scale      = static_cast<const float *>(detail::BufferData(inputs[5]));
        const int8_t output_zp  = kRequantize ? *static_cast<const int8_t *>(detail::BufferData(inputs[8])) : 0;
        if constexpr (kInteger) {
            if (disjoint_2d_) {
                RunDisjoint2d(x, weight, y, scratch, bias, correction, scale, output_zp, worker_id, worker_num);
                return;
            }
        }
        const float min = present_[3] ? *static_cast<const float *>(detail::BufferData(inputs[3])) :
                                        -std::numeric_limits<float>::infinity();
        const float max = present_[4] ? *static_cast<const float *>(detail::BufferData(inputs[4])) :
                                        std::numeric_limits<float>::infinity();
        SPINE_EXPECT(!std::isnan(min) && !std::isnan(max) && min <= max, "ConvTranspose invalid clip range");
        for (int64_t job = worker_id; job < jobs_; job += worker_num) {
            auto       coordinate = job;
            const auto ni         = coordinate % nc_;
            coordinate /= nc_;
            const auto ow = (coordinate % width_tiles_) * mb_;
            coordinate /= width_tiles_;
            const auto oh = coordinate % ho_;
            coordinate /= ho_;
            const auto od = coordinate % dout_;
            coordinate /= dout_;
            const auto group   = coordinate % groups_;
            const auto batch   = coordinate / groups_;
            const auto columns = std::min(nb_, ocg_ - ni * nb_);
            const auto width   = std::min(mb_, wo_ - ow);
            Acc        accumulator_zero{};
            fill_acc_(acc, mb_ * nb_, &accumulator_zero);
            for (int64_t kd = 0; kd < kd_; ++kd) {
                const auto depth = rank_ == 3 ? od + resolved_pads_[0] - kd * dilations_[0] : 0;
                const auto sd    = rank_ == 3 ? strides_[0] : 1;
                if (depth < 0 || depth % sd || depth / sd >= di_) {
                    continue;
                }
                const auto id = depth / sd;
                for (int64_t kh = 0; kh < kh_; ++kh) {
                    const auto height = oh + ph_ - kh * dh_;
                    if (height < 0 || height % sh_ || height / sh_ >= hi_) {
                        continue;
                    }
                    const auto ih = height / sh_;
                    for (int64_t kw = 0; kw < kw_; ++kw) {
                        const auto start = ow + pw_ - kw * dw_;
                        const auto end   = ow + width - 1 + pw_ - kw * dw_;
                        if (end < 0) {
                            continue;
                        }
                        const auto iw   = start <= 0 ? 0 : CeilDivide(start, sw_);
                        const auto last = std::min(wi_ - 1, end / sw_);
                        if (iw > last) {
                            continue;
                        }
                        const auto rows = last - iw + 1;
                        const auto tap  = (kd * kh_ + kh) * kw_ + kw;
                        int64_t    offset =
                            batch * input_.strides[0] + group * icg_ * int64_t(sizeof(T)) + iw * input_.strides[rank_];
                        if (rank_ >= 2) {
                            offset += ih * input_.strides[rank_ - 1];
                        }
                        if (rank_ == 3) {
                            offset += id * input_.strides[1];
                        }
                        pack_(const_cast<uint8_t *>(x), offset, { input_.strides[rank_], int64_t(sizeof(T)) }, scratch,
                              0, { a_bytes_, a_block_ }, { rows, icg_ }, { 1, kc_, mb_, kb_ }, pad);
                        RunMatrix(scratch, weight, col, (group * taps_ + tap) * nc_ + ni, rows, columns, correction);
                        col2im_(col, acc, { hi_, wi_ }, { ih, iw }, { 1, rows }, { rows * nb_, nb_, nb_ },
                                kh * kw_ + kw, 1, { oh, ow }, { 1, width }, { width * nb_, nb_ }, columns, kh_, kw_,
                                sh_, sw_, dh_, dw_, ph_, pw_);
                    }
                }
            }
            const auto channel = group * ocg_ + ni * nb_;
            int64_t    offset =
                batch * output_.strides[0] + ow * output_.strides[rank_] + channel * int64_t(sizeof(Output));
            if (rank_ >= 2) {
                offset += oh * output_.strides[rank_ - 1];
            }
            if (rank_ == 3) {
                offset += od * output_.strides[1];
            }
            auto *     destination = reinterpret_cast<Output *>(y + offset);
            const auto pitch       = output_.strides[rank_] / int64_t(sizeof(Output));
            if constexpr (kInteger) {
                StoreIntegerTile(acc, bias ? bias + channel : nullptr, scale + ni * nb_, destination, width, pitch,
                                 columns, output_zp);
            } else {
                finalize_(acc, bias ? bias + channel : nullptr, destination, { 1, width }, { width * nb_, nb_ },
                          { width * pitch, pitch }, columns, min, max);
            }
        }
    }

  private:
    void StoreIntegerTile(const int32_t * acc,
                          const float *   bias,
                          const float *   scale,
                          Output *        destination,
                          int64_t         rows,
                          int64_t         pitch,
                          int64_t         channels,
                          int8_t          output_zp) const {
        if constexpr (kRequantize) {
            quantize_(acc, bias, scale, destination, { 1, rows }, { 0, nb_ }, { 0, pitch }, channels, output_zp);
        } else {
            for (int64_t row = 0; row < rows; ++row) {
                for (int64_t c = 0; c < channels; ++c) {
                    // Keep the scale multiply and the real bias addition in F32 before the final store.
                    volatile float product       = static_cast<float>(acc[row * nb_ + c]) * scale[c];
                    destination[row * pitch + c] = static_cast<Output>(bias ? product + bias[c] : product);
                }
            }
        }
    }

    std::string_view MatrixKernel() const {
        if constexpr (kInteger) {
            return "spe_mmt4d_quantize_v2";
        }
        return "spe_mmt4d_v2";
    }

    void RunMatrix(uint8_t *       packed,
                   const uint8_t * weight,
                   Col *           col,
                   int64_t         panel,
                   int64_t         rows,
                   int64_t         columns,
                   int32_t *       correction) const {
        sk::spe_epilogue_params_t<float> ep{};
        if constexpr (kInteger) {
            ep.parameters.MMT4D.cols_sum          = correction + panel * nb_;
            ep.parameters.MMT4D.cols_sum_stride_0 = nb_ * int64_t(sizeof(int32_t));
            ep.parameters.MMT4D.cols_sum_stride_1 = int64_t(sizeof(int32_t));
        }
        auto * rhs = const_cast<uint8_t *>(weight + panel * b_row_);
        matrix_(packed, 0, { a_bytes_, a_block_ }, rhs, 0, { b_row_, b_block_ }, col, 0,
                { mb_ * nb_ * int64_t(sizeof(Col)), nb_ * int64_t(sizeof(Col)) }, rows, columns, icg_, 0, 0, &ep);
    }

    void RunDisjoint2d(const uint8_t * x,
                       const uint8_t * weight,
                       uint8_t *       y,
                       uint8_t *       scratch,
                       const float *   bias,
                       int32_t *       correction,
                       const float *   scale,
                       int8_t          zp,
                       int64_t         worker_id,
                       int64_t         worker_num) const {
        auto * col = reinterpret_cast<int32_t *>(scratch + col_offset_);
        auto * pad = reinterpret_cast<int8_t *>(scratch + pad_offset_);
        for (int64_t job = worker_id; job < jobs_; job += worker_num) {
            const auto iw     = (job % width_tiles_) * mb_;
            const auto stripe = job / width_tiles_;
            const auto ih     = stripe % hi_;
            const auto group  = (stripe / hi_) % groups_;
            const auto batch  = (stripe / hi_) / groups_;
            const auto rows   = std::min(mb_, wi_ - iw);
            const auto offset =
                batch * input_.strides[0] + ih * input_.strides[1] + iw * input_.strides[2] + group * icg_;
            pack_(const_cast<uint8_t *>(x), offset, { input_.strides[2], 1 }, scratch, 0, { a_bytes_, a_block_ },
                  { rows, icg_ }, { 1, kc_, mb_, kb_ }, pad);

            // The taps of each input pixel cover its own output cell, so all
            // phases reuse the packed input tile and write directly to output.
            auto * cell = y + batch * output_.strides[0] + (sh_ * ih) * output_.strides[1] +
                          (sw_ * iw) * output_.strides[2] + group * ocg_ * int64_t(sizeof(Output));
            const auto pitch = (rows > 1 ? sw_ : 1) * (output_.strides[2] / int64_t(sizeof(Output)));
            for (int64_t tap = 0; tap < taps_; ++tap) {
                auto * phase = cell + (tap / kw_) * output_.strides[1] + (tap % kw_) * output_.strides[2];
                for (int64_t ni = 0; ni < nc_; ++ni) {
                    const auto channel = ni * nb_;
                    const auto columns = std::min(nb_, ocg_ - channel);
                    RunMatrix(scratch, weight, col, (group * taps_ + tap) * nc_ + ni, rows, columns, correction);
                    StoreIntegerTile(col, bias ? bias + group * ocg_ + channel : nullptr, scale + channel,
                                     reinterpret_cast<Output *>(phase) + channel, rows, pitch, columns, zp);
                }
            }
        }
    }

    const std::string              kind_;
    std::array<core::SpineDims, 9> parameter_shapes_;
    std::array<bool, 9>            present_{};
    const int64_t                  mb_, nb_, kb_, groups_;
    const bool                     perm_inner_;
    const core::SpineDims          kernel_, strides_, dilations_, pads_, logical_weight_, output_padding_, output_size_;
    const std::string              algorithm_, format_;
    const size_t                   rank_;
    int64_t                        kh_, kw_, kd_, sh_, sw_, dh_, dw_;
    int64_t                        icg_, ocg_, nc_, kc_, taps_;
    int64_t                        a_block_, a_bytes_, b_block_, b_row_;
    sk::spe_pack_function_def      pack_{};
    sk::spe_fill_n_function_def    fill_pad_{}, fill_acc_{};
    sk::spe_mmt4d_function_def     matrix_{};
    Col2im                         col2im_{};
    Finalize                       finalize_{};
    Quantize                       quantize_{};

    TensorLayout    input_, output_;
    core::SpineDims resolved_pads_;
    bool            disjoint_2d_{};
    int64_t         workers_{ 0 };
    int64_t         hi_{}, wi_{}, ho_{}, wo_{}, di_{}, dout_{}, ph_{}, pw_{};
    int64_t         col_offset_{}, acc_offset_{}, pad_offset_{}, worker_bytes_{}, width_tiles_{}, jobs_{};
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateConvTransposeDispatch(const OperatorItem &                 item,
                                                             const std::vector<SpineTensorInfo> & inputs,
                                                             const SpineTensorInfo &              output,
                                                             const NativeKernelOptions &          options) {
    SPINE_EXPECT(inputs.size() == 9 && inputs[1].dtype == inputs[0].dtype,
                 "ConvTranspose requires matching input and weight types");
    SPINE_EXPECT(!item.HasInput(2) || inputs[2].dtype == core::dtype::kFloat32, "ConvTranspose bias must be FP32");
    for (size_t slot : { size_t(3), size_t(4) }) {
        SPINE_EXPECT(!item.HasInput(slot) ||
                         (inputs[slot].dtype == core::dtype::kFloat32 && detail::Product(inputs[slot].shape) == 1),
                     "ConvTranspose clip bounds must be FP32 scalars");
    }
    const auto dtype = inputs[0].dtype;
    if (dtype == core::dtype::kInt8) {
        SPINE_EXPECT(inputs[5].dtype == core::dtype::kFloat32 && inputs[6].dtype == core::dtype::kInt32,
                     "ConvTranspose requires FP32 scale and INT32 correction");
        for (size_t slot : { size_t(7), size_t(8) }) {
            SPINE_EXPECT(!item.HasInput(slot) ||
                             (inputs[slot].dtype == core::dtype::kInt8 && detail::Product(inputs[slot].shape) == 1),
                         "ConvTranspose zero point must be an INT8 scalar");
        }
        if (output.dtype == core::dtype::kFloat32) {
            return std::make_unique<ConvTransposeDispatch<int8_t, float>>(item, inputs, output, options);
        }
        if (output.dtype == core::dtype::kFloat16) {
            return std::make_unique<ConvTransposeDispatch<int8_t, _spe_fp16_>>(item, inputs, output, options);
        }
        if (output.dtype == core::dtype::kInt8) {
            return std::make_unique<ConvTransposeDispatch<int8_t>>(item, inputs, output, options);
        }
    }
    if (dtype == output.dtype && dtype == core::dtype::kFloat32) {
        return std::make_unique<ConvTransposeDispatch<float>>(item, inputs, output, options);
    }
    if (dtype == output.dtype && dtype == core::dtype::kFloat16) {
        return std::make_unique<ConvTransposeDispatch<_spe_fp16_>>(item, inputs, output, options);
    }
    SPINE_THROW_INVALID_ARGUMENT("Default ConvTranspose requires FP32, FP16 or INT8");
}
}  // namespace spacemit::operator_impl
