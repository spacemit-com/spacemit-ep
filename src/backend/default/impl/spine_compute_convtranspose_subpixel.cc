// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_packed_kernels.h"
#include "backend/default/impl/spine_strided_im2col.h"
#include "backend/default/operator_item.h"
#include "core/target_hardware_profile.h"
#include "paddle/common/conv_transpose_geometry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace spacemit::operator_impl {
namespace {
namespace sk = mlir::speir::spekernel;
using detail::Add;
using detail::Align;
using detail::CeilDivide;
using detail::Multiply;

// Polyphase (subpixel) 1D/2D floating transposed convolution:
// For oh + ph = sh * gy + py (0 <= py < sh), every phase py shares the same
// input window ih in [gy - (kh_sub - 1), gy], with kh_tap = sh * (kh_sub - 1 - r) + py.
// Contracting K = kh_sub * kw_sub * ICg into N = sh * sw * OCg lets mmt4d compute
// all sh * sw output phases with fused FP32 bias + clip epilogue and write directly
// into disjoint output cells without col2im overlap accumulation. 1D is treated as
// the degenerate H = 1, kh = 1, sh = 1, ph = 0 case over NWC tensors.
template <typename T> class ConvTransposeSubpixelDispatch final : public ComputeDispatch {
  public:
    ConvTransposeSubpixelDispatch(const OperatorItem &                 item,
                                  const std::vector<SpineTensorInfo> & inputs,
                                  const SpineTensorInfo &              output,
                                  const NativeKernelOptions &          options) :
        kind_(item.OpType()),
        rank_(kind_ == "pd_op.conv1d_transpose_subpixel_mmt4d" ? 1U : 2U),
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
        format_(item.GetStringAttribute("data_format")) {
        SPINE_EXPECT(
            kind_ == "pd_op.conv1d_transpose_subpixel_mmt4d" || kind_ == "pd_op.conv2d_transpose_subpixel_mmt4d",
            "ConvTransposeSubpixel unexpected op kind");
        SPINE_EXPECT(inputs.size() == 5 && item.HasInput(0) && item.HasInput(1) && item.IsConstantInput(1),
                     "ConvTransposeSubpixel requires the prepared five-slot floating contract");
        const bool half        = std::is_same_v<T, _spe_fp16_>;
        const bool wide_tile   = nb_ == 32 && mb_ == (half ? 16 : 8) && kb_ == 8 && perm_inner_ == !half;
        const bool narrow_tile = mb_ == 8 && nb_ == 16 && kb_ == 8 && perm_inner_;
        SPINE_EXPECT((wide_tile || narrow_tile) && item.GetBoolAttribute("pack_pad_row") == !perm_inner_ &&
                         item.GetStringAttribute("matrix_kernel") == "spe_mmt4d_v2" &&
                         format_ == (rank_ == 1U ? "NWC" : "NHWC"),
                     "ConvTransposeSubpixel matrix and packed storage contract disagree");
        for (size_t i = 0; i < inputs.size(); ++i) {
            present_[i] = item.HasInput(i);
            if (i > 0 && present_[i]) {
                parameter_shapes_[i] = inputs[i].shape;
                SPINE_EXPECT(i == 2 || item.IsConstantInput(i), "ConvTransposeSubpixel metadata must be prepared");
            }
        }
        SPINE_EXPECT(kernel_.size() == rank_ && strides_.size() == rank_ && dilations_ == core::SpineDims(rank_, 1) &&
                         logical_weight_.size() == rank_ + 2 && groups_ > 0,
                     "ConvTransposeSubpixel invalid upsampling rank/attributes");
        kh_ = rank_ == 2U ? kernel_[0] : 1;
        kw_ = kernel_.back();
        sh_ = rank_ == 2U ? strides_[0] : 1;
        sw_ = strides_.back();
        SPINE_EXPECT(sh_ >= 1 && sw_ >= 1 && sh_ * sw_ > 1 && kh_ >= sh_ && kw_ >= sw_,
                     "ConvTransposeSubpixel invalid upsampling kernel/stride");
        kh_sub_ = CeilDivide(kh_, sh_);
        kw_sub_ = CeilDivide(kw_, sw_);
        SPINE_EXPECT(logical_weight_[0] > 0 && logical_weight_[0] % groups_ == 0 && logical_weight_[1] > 0,
                     "ConvTransposeSubpixel logical channel/group mismatch");
        icg_    = logical_weight_[0] / groups_;
        ocg_    = logical_weight_[1];
        n_sub_  = Multiply(Multiply(sh_, sw_), ocg_);
        k_sub_  = Multiply(Multiply(kh_sub_, kw_sub_), icg_);
        nc_sub_ = CeilDivide(n_sub_, nb_);
        kc_sub_ = CeilDivide(k_sub_, kb_);
        SPINE_EXPECT(inputs[1].shape == (core::SpineDims{ groups_, nc_sub_, kc_sub_, perm_inner_ ? kb_ : nb_,
                                                          perm_inner_ ? nb_ : kb_ }),
                     "ConvTransposeSubpixel packed weight layout mismatch");
        SPINE_EXPECT(!present_[2] || inputs[2].shape == core::SpineDims{ Multiply(ocg_, groups_) },
                     "ConvTransposeSubpixel bias must cover global channels");

        a_block_ = Multiply(Multiply(mb_, kb_), int64_t(sizeof(T)));
        a_bytes_ = Multiply(kc_sub_, a_block_);
        b_block_ = Multiply(Multiply(nb_, kb_), int64_t(sizeof(T)));
        b_row_   = Multiply(kc_sub_, b_block_);
        b_group_ = Multiply(nc_sub_, b_row_);

        matrix_    = detail::SelectMmt4dKernel(options.arch, inputs[0].dtype, output.dtype, mb_, nb_, kb_, perm_inner_,
                                               EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
        pack_      = sk::get_spe_pack_function_v2(options.arch, detail::PackTileLayout(inputs[0].dtype, mb_, kb_));
        fill_pad_  = sk::get_spe_fill_n_function(options.arch, sizeof(T));
        fill_bias_ = sk::get_spe_fill_n_function(options.arch, sizeof(float));
        memcpy_    = sk::get_spe_memcpy_function(options.arch);
        memcpy2d_  = sk::get_spe_memcpy2d_function(options.arch, sizeof(T));
        SPINE_EXPECT(matrix_ && pack_ && fill_pad_ && fill_bias_ && memcpy_ && memcpy2d_,
                     "ConvTransposeSubpixel matrix/pack/fill/copy unavailable");

        sub_config_.kernel    = rank_ == 1U ? core::SpineDims{ kw_sub_ } : core::SpineDims{ kh_sub_, kw_sub_ };
        sub_config_.strides   = core::SpineDims(rank_, 1);
        sub_config_.dilations = core::SpineDims(rank_, 1);
        sub_config_.groups    = groups_;
        sub_config_.mb        = mb_;
        sub_config_.nb        = nb_;
        sub_config_.kb        = kb_;
        im2col_.Initialize(inputs[0].dtype, options.arch, sub_config_);
    }

    std::string_view Name() const override {
        return rank_ == 1U ? "conv_transpose_1d_subpixel_mmt4d" : "conv_transpose_2d_subpixel_mmt4d";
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
                         item.GetStringAttribute("matrix_kernel") == "spe_mmt4d_v2" &&
                         item.GetIntsAttribute("logical_weight_shape") == logical_weight_ &&
                         item.GetIntsAttribute("output_padding") == output_padding_ &&
                         item.GetIntsAttribute("output_size") == output_size_ &&
                         item.GetStringAttribute("padding_algorithm", "NOTSET") == algorithm_ &&
                         item.GetStringAttribute("data_format") == format_ && inputs.size() == present_.size(),
                     "ConvTransposeSubpixel redispatch changes immutable selection");
        for (size_t i = 1; i < inputs.size(); ++i) {
            if (present_[i]) {
                SPINE_EXPECT(inputs[i].shape == parameter_shapes_[i], "ConvTransposeSubpixel operand changed");
                SPINE_EXPECT(detail::Layout(inputs[i]).Compact(), "ConvTransposeSubpixel parameters must be compact");
            }
        }
        SPINE_EXPECT(inputs[0].shape.size() == rank_ + 2 && output.shape.size() == rank_ + 2,
                     "ConvTransposeSubpixel activation rank mismatch");
        ::common::ConvTransposeGeometry geometry;
        SPINE_EXPECT(
            ::common::ResolveConvTransposeGeometry(inputs[0].shape, logical_weight_, strides_, dilations_, pads_,
                                                   output_padding_, output_size_, groups_, algorithm_, &geometry) &&
                geometry.output_shape == output.shape,
            "ConvTransposeSubpixel output geometry mismatch");
        SPINE_EXPECT(kernel_ == geometry.kernel, "ConvTransposeSubpixel kernel mismatch");
        input_  = detail::Layout(inputs[0]);
        output_ = detail::Layout(output);
        hi_     = rank_ == 2U ? inputs[0].shape[1] : 1;
        wi_     = inputs[0].shape[rank_];
        ho_     = rank_ == 2U ? output.shape[1] : 1;
        wo_     = output.shape[rank_];
        ph_     = rank_ == 2U ? geometry.pads[0] : 0;
        pw_     = geometry.pads[rank_ - 1];
        gy_min_ = ph_ / sh_;
        gx_min_ = pw_ / sw_;
        SPINE_EXPECT(ph_ >= 0 && pw_ >= 0 && gy_min_ <= kh_sub_ - 1 && gx_min_ <= kw_sub_ - 1,
                     "ConvTransposeSubpixel requires pad < stride * ceil(kernel / stride)");
        pad_top_sub_  = (kh_sub_ - 1) - gy_min_;
        pad_left_sub_ = (kw_sub_ - 1) - gx_min_;
        sub_paddings_ =
            rank_ == 1U ? core::SpineDims{ pad_left_sub_, 0 } : core::SpineDims{ pad_top_sub_, pad_left_sub_, 0, 0 };
        gh_ = rank_ == 1U ? 1 : (ho_ > 0 ? ((ho_ - 1 + ph_) / sh_) - gy_min_ + 1 : 0);
        gw_ = wo_ > 0 ? ((wo_ - 1 + pw_) / sw_) - gx_min_ + 1 : 0;
        direct_pack_ =
            kh_sub_ == 1 && kw_sub_ == 1 && pad_top_sub_ == 0 && pad_left_sub_ == 0 && gh_ <= hi_ && gw_ <= wi_;

        // Worker DDR fallback scratch layout: [packed_a | im2col_buf (if needed) | out_tile | pad_row | bias_all]
        const int64_t a_aligned      = Align(a_bytes_);
        const int64_t im2col_aligned = direct_pack_ ? 0 : Align(Multiply(Multiply(mb_, k_sub_), int64_t(sizeof(T))));
        const int64_t out_aligned    = Align(Multiply(Multiply(mb_, nb_), int64_t(sizeof(T))));
        const int64_t pad_aligned    = Align(Multiply(Multiply(kc_sub_, kb_), int64_t(sizeof(T))));
        const int64_t bias_aligned   = Align(Multiply(Multiply(nc_sub_, nb_), int64_t(sizeof(float))));
        im2col_offset_               = a_aligned;
        out_offset_                  = Add(im2col_offset_, im2col_aligned);
        pad_offset_                  = Add(out_offset_, out_aligned);
        bias_offset_                 = Add(pad_offset_, pad_aligned);
        worker_bytes_                = Add(bias_offset_, bias_aligned);

        gx_tiles_          = CeilDivide(gw_, mb_);
        spatial_per_group_ = Multiply(Multiply(output.shape[0], gh_), gx_tiles_);
        jobs_              = Multiply(groups_, spatial_per_group_);
        workers_           = options.workers;

        // Plan optional per-worker TCM staging (matching PlaceDenseStorage policy):
        // stage hot A/out/bias/pad tiles first, stage whole-group packed B only on
        // dedicated hardware TCM targets when reused across multiple spatial tiles,
        // and place im2col_buf if remaining capacity allows.
        SPINE_EXPECT(options.shared_mem_bytes <= static_cast<size_t>(INT64_MAX),
                     "ConvTransposeSubpixel TCM capacity overflow");
        const int64_t          tcm_capacity = static_cast<int64_t>(options.shared_mem_bytes);
        const SpineArchInfoDef arch{ options.arch };
        const bool use_hw_tcm = ::spacemit::core::GetTargetHardwareProfile(arch.fields.core_arch_id).has_hardware_tcm;
        tcm_a_offset_ = tcm_im2col_offset_ = tcm_out_offset_ = tcm_pad_offset_ = tcm_bias_offset_ = tcm_b_offset_ = -1;
        tcm_required_bytes_                                                                                       = 0;
        if (jobs_ > 0 && tcm_capacity > 0) {
            int64_t offset   = 0;
            auto    try_slot = [&](int64_t bytes) -> int64_t {
                if (bytes <= 0 || bytes > tcm_capacity - offset) {
                    return -1;
                }
                const int64_t pos = offset;
                offset            = Add(offset, bytes);
                return pos;
            };
            tcm_a_offset_                 = try_slot(a_aligned);
            tcm_out_offset_               = try_slot(out_aligned);
            tcm_bias_offset_              = try_slot(bias_aligned);
            tcm_pad_offset_               = try_slot(pad_aligned);
            const int64_t b_group_aligned = Align(b_group_);
            if (use_hw_tcm && spatial_per_group_ > workers_) {
                tcm_b_offset_ = try_slot(b_group_aligned);
            }
            if (im2col_aligned > 0) {
                tcm_im2col_offset_ = try_slot(im2col_aligned);
            }
            tcm_required_bytes_ = offset;
        }
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        SPINE_EXPECT(worker_num == workers_, "ConvTransposeSubpixel worker mismatch");
        if (jobs_ == 0) {
            return;
        }
        const int64_t job_begin = detail::PartitionStart(jobs_, worker_id, worker_num);
        const int64_t job_end   = detail::PartitionStart(jobs_, worker_id + 1, worker_num);
        if (job_begin == job_end) {
            return;
        }
        const auto * x      = static_cast<const uint8_t *>(detail::BufferData(inputs[0]));
        const auto * weight = static_cast<const uint8_t *>(detail::BufferData(inputs[1]));
        auto *       y      = static_cast<uint8_t *>(detail::BufferData(outputs[0]));
        SPINE_EXPECT(x && weight && y, "ConvTransposeSubpixel requires bound data");
        const auto * bias = present_[2] ? static_cast<const float *>(detail::BufferData(inputs[2])) : nullptr;
        const float  min  = present_[3] ? *static_cast<const float *>(detail::BufferData(inputs[3])) :
                                          -std::numeric_limits<float>::infinity();
        const float  max  = present_[4] ? *static_cast<const float *>(detail::BufferData(inputs[4])) :
                                          std::numeric_limits<float>::infinity();
        SPINE_EXPECT(!std::isnan(min) && !std::isnan(max) && min <= max, "ConvTransposeSubpixel invalid clip bounds");

        auto *     shared  = context ? static_cast<uint8_t *>(context->shared_buffer().data) : nullptr;
        const bool use_tcm = shared && tcm_required_bytes_ > 0 &&
                             context->shared_buffer().size >= static_cast<size_t>(tcm_required_bytes_) &&
                             reinterpret_cast<uintptr_t>(shared) % SPINE_CACHE_LINE == 0;
        const bool need_ddr_scratch = !use_tcm || tcm_a_offset_ < 0 || (!direct_pack_ && tcm_im2col_offset_ < 0) ||
                                      tcm_out_offset_ < 0 || tcm_pad_offset_ < 0 || tcm_bias_offset_ < 0;
        SPINE_EXPECT(!need_ddr_scratch || workspace, "ConvTransposeSubpixel requires workspace");
        auto * scratch = workspace ? static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_ : nullptr;

        auto * packed_a   = use_tcm && tcm_a_offset_ >= 0 ? shared + tcm_a_offset_ : scratch;
        auto * im2col_buf = direct_pack_ ? nullptr :
                                           (use_tcm && tcm_im2col_offset_ >= 0 ? shared + tcm_im2col_offset_ :
                                                                                 scratch + im2col_offset_);
        auto * out_tile =
            reinterpret_cast<T *>(use_tcm && tcm_out_offset_ >= 0 ? shared + tcm_out_offset_ : scratch + out_offset_);
        auto * pad_row =
            reinterpret_cast<T *>(use_tcm && tcm_pad_offset_ >= 0 ? shared + tcm_pad_offset_ : scratch + pad_offset_);
        auto * bias_all = reinterpret_cast<float *>(use_tcm && tcm_bias_offset_ >= 0 ? shared + tcm_bias_offset_ :
                                                                                       scratch + bias_offset_);
        auto * b_tcm    = use_tcm && tcm_b_offset_ >= 0 ? shared + tcm_b_offset_ : nullptr;

        T zero{};
        fill_pad_(pad_row, kc_sub_ * kb_, &zero);
        if (!bias) {
            float zero_f32 = 0.0f;
            fill_bias_(bias_all, nc_sub_ * nb_, &zero_f32);
        }

        const core::SpineDims grid_shape        = rank_ == 1U ? core::SpineDims{ gw_ } : core::SpineDims{ gh_, gw_ };
        const int64_t         im2col_row_stride = k_sub_ * int64_t(sizeof(T));
        const int64_t         out_tile_stride_0 = mb_ * nb_ * int64_t(sizeof(T));
        const int64_t         out_tile_stride_1 = nb_ * int64_t(sizeof(T));
        const int64_t         in_h_stride       = rank_ == 2U ? input_.strides[1] : 0;
        const int64_t         in_w_stride       = input_.strides[rank_];
        const int64_t         out_h_stride      = rank_ == 2U ? output_.strides[1] : 0;
        const int64_t         out_w_stride      = output_.strides[rank_];
        const int64_t         ow_step           = sw_ * out_w_stride;
        int64_t               loaded_group      = -1;

        for (int64_t job = job_begin; job < job_end; ++job) {
            auto       coord = job;
            const auto gx_t  = coord % gx_tiles_;
            coord /= gx_tiles_;
            const auto gy_local = coord % gh_;
            coord /= gh_;
            const auto batch    = coord % output_.shape[0];
            const auto group    = coord / output_.shape[0];
            const auto gx_local = gx_t * mb_;
            const auto rows     = std::min(mb_, gw_ - gx_local);
            const auto gy       = gy_min_ + gy_local;
            const auto gx0      = gx_min_ + gx_local;

            if (group != loaded_group) {
                if (b_tcm) {
                    memcpy_(b_tcm, weight + group * b_group_, b_group_);
                }
                if (bias) {
                    const float * b_group = bias + group * ocg_;
                    for (int64_t ni = 0; ni < nc_sub_; ++ni) {
                        const int64_t col_begin = ni * nb_;
                        const int64_t cols      = std::min(nb_, n_sub_ - col_begin);
                        float *       dst_bias  = bias_all + ni * nb_;
                        for (int64_t c = 0; c < cols; ++c) {
                            dst_bias[c] = b_group[(col_begin + c) % ocg_];
                        }
                        for (int64_t c = cols; c < nb_; ++c) {
                            dst_bias[c] = 0.0f;
                        }
                    }
                }
                loaded_group = group;
            }

            // 1. Gather sub-kernel window and pack A once; reuse packed_a across all nc_sub panels.
            auto * x_bg = const_cast<uint8_t *>(x + batch * input_.strides[0] + group * icg_ * int64_t(sizeof(T)));
            if (direct_pack_) {
                const int64_t x_off = gy * in_h_stride + gx0 * in_w_stride;
                pack_(x_bg, x_off, { in_w_stride, int64_t(sizeof(T)) }, packed_a, 0, { a_bytes_, a_block_ },
                      { rows, k_sub_ }, { 1, kc_sub_, mb_, kb_ }, pad_row);
            } else {
                im2col_.Run(x_bg, input_, grid_shape, sub_config_, sub_paddings_, icg_, gy_local * gw_ + gx_local, rows,
                            im2col_buf, pad_row, /*scalar_pad=*/false);
                pack_(im2col_buf, 0, { im2col_row_stride, int64_t(sizeof(T)) }, packed_a, 0, { a_bytes_, a_block_ },
                      { rows, k_sub_ }, { 1, kc_sub_, mb_, kb_ }, pad_row);
            }

            // 2. Contract against each packed N-panel and scatter disjoint (py, px) output slices.
            const uint8_t * w_group = b_tcm ? b_tcm : (weight + group * b_group_);
            for (int64_t ni = 0; ni < nc_sub_; ++ni) {
                const int64_t                    col_begin = ni * nb_;
                const int64_t                    cols      = std::min(nb_, n_sub_ - col_begin);
                sk::spe_epilogue_params_t<float> ep{};
                ep.parameters.AddBias.bias           = bias_all + ni * nb_;
                ep.parameters.AddBias.bias_stride_0  = nb_ * int64_t(sizeof(float));
                ep.parameters.AddBias.bias_stride_1  = int64_t(sizeof(float));
                ep.parameters.MinMaxClip.f_min_value = min;
                ep.parameters.MinMaxClip.f_max_value = max;

                auto * rhs = const_cast<uint8_t *>(w_group + ni * b_row_);
                matrix_(packed_a, 0, { a_bytes_, a_block_ }, rhs, 0, { b_row_, b_block_ }, out_tile, 0,
                        { out_tile_stride_0, out_tile_stride_1 }, rows, cols, k_sub_, 0, 0, &ep);

                int64_t cur = col_begin;
                while (cur < col_begin + cols) {
                    const int64_t phase   = cur / ocg_;
                    const int64_t c_start = cur % ocg_;
                    const int64_t c_len   = std::min(col_begin + cols - cur, ocg_ - c_start);
                    const int64_t py      = phase / sw_;
                    const int64_t px      = phase % sw_;
                    const int64_t oh      = sh_ * gy + py - ph_;
                    if (oh >= 0 && oh < ho_) {
                        const int64_t ow_first = sw_ * gx0 + px - pw_;
                        const int64_t ow_last  = sw_ * (gx0 + rows - 1) + px - pw_;
                        const int64_t r_begin  = ow_first < 0 ? CeilDivide(-ow_first, sw_) : 0;
                        const int64_t r_end    = ow_last >= wo_ ? rows - CeilDivide(ow_last - (wo_ - 1), sw_) : rows;
                        if (r_begin < r_end) {
                            const int64_t src_off = (r_begin * nb_ + (cur - col_begin)) * int64_t(sizeof(T));
                            const int64_t dst_off = batch * output_.strides[0] + oh * out_h_stride +
                                                    (ow_first + r_begin * sw_) * out_w_stride +
                                                    (group * ocg_ + c_start) * int64_t(sizeof(T));
                            memcpy2d_(out_tile, src_off, out_tile_stride_1, y, dst_off, ow_step, r_end - r_begin,
                                      c_len);
                        }
                    }
                    cur += c_len;
                }
            }
        }
    }

  private:
    const std::string              kind_;
    const size_t                   rank_;
    std::array<core::SpineDims, 5> parameter_shapes_;
    std::array<bool, 5>            present_{};
    const int64_t                  mb_, nb_, kb_, groups_;
    const bool                     perm_inner_;
    const core::SpineDims          kernel_, strides_, dilations_, pads_, logical_weight_, output_padding_, output_size_;
    const std::string              algorithm_, format_;
    int64_t                        kh_, kw_, sh_, sw_, kh_sub_, kw_sub_;
    int64_t                        icg_, ocg_, n_sub_, k_sub_, nc_sub_, kc_sub_;
    int64_t                        a_block_, a_bytes_, b_block_, b_row_, b_group_;
    ConvKernelConfig               sub_config_{};
    detail::StridedIm2col          im2col_{};
    sk::spe_pack_function_def      pack_{};
    sk::spe_fill_n_function_def    fill_pad_{};
    sk::spe_fill_n_function_def    fill_bias_{};
    sk::spe_memcpy_function_def    memcpy_{};
    sk::spe_memcpy2d_function_def  memcpy2d_{};
    sk::spe_mmt4d_function_def     matrix_{};

    TensorLayout    input_, output_;
    core::SpineDims sub_paddings_;
    bool            direct_pack_{ false };
    int64_t         workers_{ 0 };
    int64_t         hi_{}, wi_{}, ho_{}, wo_{}, ph_{}, pw_{};
    int64_t         gy_min_{}, gx_min_{}, pad_top_sub_{}, pad_left_sub_{}, gh_{}, gw_{};
    int64_t         im2col_offset_{}, out_offset_{}, pad_offset_{}, bias_offset_{}, worker_bytes_{};
    int64_t         gx_tiles_{}, spatial_per_group_{}, jobs_{};
    int64_t         tcm_a_offset_{ -1 }, tcm_im2col_offset_{ -1 }, tcm_out_offset_{ -1 };
    int64_t         tcm_pad_offset_{ -1 }, tcm_bias_offset_{ -1 }, tcm_b_offset_{ -1 }, tcm_required_bytes_{ 0 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateConvTransposeSubpixelDispatch(const OperatorItem &                 item,
                                                                     const std::vector<SpineTensorInfo> & inputs,
                                                                     const SpineTensorInfo &              output,
                                                                     const NativeKernelOptions &          options) {
    SPINE_EXPECT(inputs.size() == 5 && inputs[1].dtype == inputs[0].dtype && output.dtype == inputs[0].dtype,
                 "ConvTransposeSubpixel requires matching floating input, weight and output types");
    SPINE_EXPECT(!item.HasInput(2) || inputs[2].dtype == core::dtype::kFloat32,
                 "ConvTransposeSubpixel bias must be FP32");
    for (size_t slot : { size_t(3), size_t(4) }) {
        SPINE_EXPECT(!item.HasInput(slot) ||
                         (inputs[slot].dtype == core::dtype::kFloat32 && detail::Product(inputs[slot].shape) == 1),
                     "ConvTransposeSubpixel clip bounds must be FP32 scalars");
    }
    if (inputs[0].dtype == core::dtype::kFloat32) {
        return std::make_unique<ConvTransposeSubpixelDispatch<float>>(item, inputs, output, options);
    }
    if (inputs[0].dtype == core::dtype::kFloat16) {
        return std::make_unique<ConvTransposeSubpixelDispatch<_spe_fp16_>>(item, inputs, output, options);
    }
    SPINE_THROW_INVALID_ARGUMENT("Default ConvTransposeSubpixel requires FP32 or FP16");
}
}  // namespace spacemit::operator_impl
