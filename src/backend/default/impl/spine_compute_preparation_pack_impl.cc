// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_packed_kernels.h"
#include "backend/default/operator_item.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"

namespace spacemit::operator_impl {
namespace {
namespace kernels = mlir::speir::spekernel_ext;
namespace ext     = mlir::speir::spekernel_ext::scalar;
namespace sk      = mlir::speir::spekernel;
using core::SpineDims;

class SpinePreparationPackDispatch final : public ComputeDispatch {
  public:
    SpinePreparationPackDispatch(const OperatorItem & item, DLDataType dtype, uint64_t arch) :
        kind_(item.OpType()),
        name_(kind_.substr(6)),
        dtype_(dtype),
        nb_(item.GetIntAttribute("nb")),
        kb_(item.GetIntAttribute("kb", 1)),
        multiplier_(item.GetIntAttribute("multiplier", 1)),
        bytes_(core::DTypeBytes(dtype)),
        ic_expand_(item.GetIntAttribute("ic_expand", 0)),
        kw_expand_(item.GetIntAttribute("kw_expand", 0)),
        perm_(item.GetBoolAttribute("perm_inner", false)),
        trans_(item.GetBoolAttribute("transB", false)) {
        SPINE_EXPECT(nb_ > 0 && kb_ > 0, "Default pack tile dimensions must be positive");
        SelectKernel(detail::PreparationArch(arch));
    }

    std::string_view Name() const override { return name_; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs.size() == 1 && item.HasInput(0), "Default weight packing requires one input");
        const auto & weight = inputs.front();
        SPINE_EXPECT(nb_ == item.GetIntAttribute("nb") && kb_ == item.GetIntAttribute("kb", 1) &&
                         multiplier_ == item.GetIntAttribute("multiplier", 1) &&
                         perm_ == item.GetBoolAttribute("perm_inner", false) &&
                         trans_ == item.GetBoolAttribute("transB", false) &&
                         ic_expand_ == item.GetIntAttribute("ic_expand", 0) &&
                         kw_expand_ == item.GetIntAttribute("kw_expand", 0),
                     "Default weight packing redispatch changes kernel identity");
        for (auto extent : weight.shape) {
            SPINE_EXPECT(extent > 0, "Default weight packing requires positive extents");
        }
        input_bytes_  = TensorBytes(weight);
        output_bytes_ = TensorBytes(output);
        workers_      = options.workers;
        SpineDims expected;
        if (kind_ == "pd_op.matmul_mmt4d_pack_weight") {
            SPINE_EXPECT(weight.shape.size() == 2, "Default matmul pack requires a rank-two rhs");
            n_       = weight.shape[trans_ ? 0 : 1];
            k_       = weight.shape[trans_ ? 1 : 0];
            nc_      = detail::CeilDivide(n_, nb_);
            kc_      = detail::CeilDivide(k_, kb_);
            expected = { nc_, kc_, perm_ ? kb_ : nb_, perm_ ? nb_ : kb_ };
        } else if (kind_ == "pd_op.conv1d_transpose_subpixel_pack_weight" ||
                   kind_ == "pd_op.conv2d_transpose_subpixel_pack_weight") {
            const size_t spatial = kind_ == "pd_op.conv1d_transpose_subpixel_pack_weight" ? 1U : 2U;
            SPINE_EXPECT(weight.shape.size() == spatial + 2, "ConvTransposeSubpixel pack requires IOW/IOHW weight");
            const auto strides = item.GetIntsAttribute("strides");
            SPINE_EXPECT(strides.size() == spatial, "ConvTransposeSubpixel pack stride rank mismatch");
            groups_ = item.GetIntAttribute("group", 1);
            ic_     = weight.shape[0];
            oc_     = weight.shape[1];
            kh_     = spatial == 2U ? weight.shape[2] : 1;
            kw_     = spatial == 2U ? weight.shape[3] : weight.shape[2];
            sh_     = spatial == 2U ? strides[0] : 1;
            sw_     = spatial == 2U ? strides[1] : strides[0];
            SPINE_EXPECT(
                groups_ > 0 && ic_ % groups_ == 0 && sh_ >= 1 && sw_ >= 1 && sh_ * sw_ > 1 && kh_ >= sh_ && kw_ >= sw_,
                "ConvTransposeSubpixel packed geometry is invalid");
            const int64_t kh_sub = detail::CeilDivide(kh_, sh_);
            const int64_t kw_sub = detail::CeilDivide(kw_, sw_);
            nc_                  = detail::CeilDivide(detail::Multiply(detail::Multiply(sh_, sw_), oc_), nb_);
            kc_      = detail::CeilDivide(detail::Multiply(detail::Multiply(kh_sub, kw_sub), ic_ / groups_), kb_);
            expected = { groups_, nc_, kc_, perm_ ? kb_ : nb_, perm_ ? nb_ : kb_ };
        } else if (IsTranspose()) {
            const size_t spatial = kind_ == "pd_op.conv1d_transpose_mmt4d_pack_weight" ? 1 :
                                   kind_ == "pd_op.conv3d_transpose_mmt4d_pack_weight" ? 3 :
                                                                                         2;
            SPINE_EXPECT(weight.shape.size() == spatial + 2, "ConvTranspose pack requires IO[spatial]");
            groups_ = item.GetIntAttribute("group", 1);
            ic_     = weight.shape[0];
            oc_     = detail::Multiply(weight.shape[1], groups_);
            SPINE_EXPECT(groups_ > 0 && ic_ % groups_ == 0, "ConvTranspose packed groups are invalid");
            kh_      = detail::Product(SpineDims(weight.shape.begin() + 2, weight.shape.end() - 1));
            kw_      = weight.shape.back();
            nc_      = detail::CeilDivide(weight.shape[1], nb_);
            kc_      = detail::CeilDivide(ic_ / groups_, kb_);
            expected = { groups_, detail::Multiply(kh_, kw_), nc_, kc_, perm_ ? kb_ : nb_, perm_ ? nb_ : kb_ };
        } else if (kind_ == "pd_op.conv2d_dw_pack_weight") {
            SPINE_EXPECT(weight.shape.size() == 3 || (weight.shape.size() == 4 && weight.shape[1] == 1),
                         "Default depthwise pack requires [C,KH,KW] or [C,1,KH,KW]");
            oc_      = weight.shape[0];
            kh_      = weight.shape[weight.shape.size() - 2];
            kw_      = weight.shape.back();
            expected = { detail::CeilDivide(oc_, nb_), kh_, kw_, nb_ };
        } else if (kind_ == "pd_op.conv2d_gdw_pack_weight") {
            SPINE_EXPECT(multiplier_ == 2 || multiplier_ == 4,
                         "Default grouped depthwise pack multiplier must be 2 or 4");
            SPINE_EXPECT((weight.shape.size() == 3 || weight.shape.size() == 4) && weight.shape[1] == 1 &&
                             weight.shape[0] % multiplier_ == 0,
                         "Default grouped depthwise pack requires [OC,1,KH,KW] or [OC,1,KW] with OC divisible by M");
            oc_      = weight.shape[0];
            ic_      = oc_ / multiplier_;
            kh_      = weight.shape.size() == 4 ? weight.shape[2] : 1;
            kw_      = weight.shape.back();
            expected = { detail::CeilDivide(ic_, nb_), kh_, kw_, multiplier_, nb_ };
        } else {
            const size_t spatial =
                (kind_ == "pd_op.conv1d_mmt4d_pack_weight" || kind_ == "pd_op.conv1d_direct_pack_weight") ? 1 :
                kind_ == "pd_op.conv3d_mmt4d_pack_weight"                                                 ? 3 :
                                                                                                            2;
            SPINE_EXPECT(weight.shape.size() == spatial + 2, "Default conv pack requires OI[spatial]");
            oc_     = weight.shape[0];
            ic_     = weight.shape[1];
            // Flatten the spatial prefix only. The existing OIHW pack then
            // preserves exactly the ND reduction order [spatial..., IC].
            kh_     = detail::Product(SpineDims(weight.shape.begin() + 2, weight.shape.end() - 1));
            kw_     = weight.shape.back();
            groups_ = item.GetIntAttribute("group", 1);
            SPINE_EXPECT(groups_ > 0 && oc_ % groups_ == 0, "Default invalid packed weight groups");
            nc_ = detail::CeilDivide(oc_ / groups_, nb_);
            if (kind_ == "pd_op.conv1d_direct_pack_weight" || kind_ == "pd_op.conv2d_direct_pack_weight") {
                SPINE_EXPECT(!perm_, "Default direct pack has fixed NB/KB order");
                kc_      = detail::CeilDivide(ic_, kb_);
                expected = spatial == 1 ? SpineDims{ groups_, nc_, kc_, kw_, nb_, kb_ } :
                                          SpineDims{ groups_, nc_, kc_, kh_, kw_, nb_, kb_ };
            } else {
                SPINE_EXPECT(kind_ == "pd_op.conv1d_mmt4d_pack_weight" || kind_ == "pd_op.conv2d_mmt4d_pack_weight" ||
                                 kind_ == "pd_op.conv3d_mmt4d_pack_weight",
                             "Default unknown weight packing operation");
                SPINE_EXPECT(
                    (ic_expand_ == 0 && kw_expand_ == 0) ||
                        (spatial == 2 && groups_ == 1 && ic_expand_ >= ic_ && ic_expand_ <= 64 && kw_expand_ >= kw_),
                    "Default invalid expanded weight geometry");
                kc_      = detail::CeilDivide(detail::Multiply(detail::Multiply(ic_expand_ ? ic_expand_ : ic_, kh_),
                                                          kw_expand_ ? kw_expand_ : kw_),
                                              kb_);
                expected = { groups_, nc_, kc_, perm_ ? kb_ : nb_, perm_ ? nb_ : kb_ };
            }
        }
        SPINE_EXPECT(output.shape == expected, "Default packed weight shape disagrees with its algorithm");
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        UNUSED_PARAMETER(workspace);
        UNUSED_PARAMETER(context);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        if (worker_id != 0) {
            return;
        }
        SPINE_EXPECT(detail::BufferData(inputs[0]) && detail::BufferData(outputs[0]) &&
                         detail::BufferData(inputs[0]) != detail::BufferData(outputs[0]),
                     "Default weight packing requires distinct input/output buffers");
        const auto src = reinterpret_cast<uintptr_t>(detail::BufferData(inputs[0])),
                   dst = reinterpret_cast<uintptr_t>(detail::BufferData(outputs[0]));
        SPINE_EXPECT(src <= dst ? dst - src >= input_bytes_ : src - dst >= output_bytes_,
                     "Default packed weight destination overlaps source");
        function_(detail::BufferData(inputs[0]), detail::BufferData(outputs[0]));
    }

  private:
    bool IsTranspose() const {
        return kind_ == "pd_op.conv1d_transpose_mmt4d_pack_weight" ||
               kind_ == "pd_op.conv2d_transpose_mmt4d_pack_weight" ||
               kind_ == "pd_op.conv3d_transpose_mmt4d_pack_weight";
    }

    template <typename T, size_t NB, size_t KB, bool Perm> void SelectTranspose(uint64_t arch) {
        using namespace cinn::backends;
        const int  dtype = static_cast<int>(std::is_same_v<T, float>  ? SpeKernelDType::kFloat32 :
                                            std::is_same_v<T, int8_t> ? SpeKernelDType::kInt8 :
                                                                        SpeKernelDType::kFloat16);
        const auto ns    = SelectSpeConv2dTransposeMmt4dPackWeightNs(arch, dtype, NB, KB, Perm);
        auto       kernel =
            mlir::speir::spekernel_ext::scalar::spe_conv2d_transpose_mmt4d_pack_weight<kernels::Panel<T, NB, KB, Perm>>;
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
        if (ns.arch == SpeKernelArch::kRvv) {
            kernel = mlir::speir::spekernel_ext::rvv::spe_conv2d_transpose_mmt4d_pack_weight<
                kernels::Panel<T, NB, KB, Perm>>;
        }
#endif
        SPINE_EXPECT(ns.arch == SpeKernelArch::kScalar || ns.arch == SpeKernelArch::kRvv,
                     "ConvTranspose preparation artifact unavailable");
        function_ = [this, kernel](void * input, void * output) {
            kernel(static_cast<const T *>(input), kernels::Panel<T, NB, KB, Perm>::from_raw(output), ic_, oc_, kh_, kw_,
                   groups_);
        };
    }

    template <typename T> void SelectTransposeSubpixel(uint64_t arch) {
        auto fill = sk::get_spe_fill_n_function(arch, sizeof(T));
        SPINE_EXPECT(fill, "ConvTransposeSubpixel fill kernel unavailable");
        function_ = [this, fill](void * input, void * output) {
            const auto *  src     = static_cast<const T *>(input);
            auto *        dst     = static_cast<T *>(output);
            const int64_t icg     = ic_ / groups_;
            const int64_t ocg     = oc_;
            const int64_t kh_sub  = detail::CeilDivide(kh_, sh_);
            const int64_t kw_sub  = detail::CeilDivide(kw_, sw_);
            const int64_t tile_el = nb_ * kb_;
            T             zero{};
            fill(dst, static_cast<int64_t>(output_bytes_ / sizeof(T)), &zero);
            for (int64_t g = 0; g < groups_; ++g) {
                for (int64_t py = 0; py < sh_; ++py) {
                    for (int64_t px = 0; px < sw_; ++px) {
                        const int64_t phase_n = (py * sw_ + px) * ocg;
                        for (int64_t oc = 0; oc < ocg; ++oc) {
                            const int64_t n    = phase_n + oc;
                            const int64_t ni   = n / nb_;
                            const int64_t nb_i = n % nb_;
                            for (int64_t r = 0; r < kh_sub; ++r) {
                                const int64_t kh_tap = sh_ * ((kh_sub - 1) - r) + py;
                                if (kh_tap >= kh_) {
                                    continue;
                                }
                                for (int64_t c = 0; c < kw_sub; ++c) {
                                    const int64_t kw_tap = sw_ * ((kw_sub - 1) - c) + px;
                                    if (kw_tap >= kw_) {
                                        continue;
                                    }
                                    const int64_t tap_k = (r * kw_sub + c) * icg;
                                    for (int64_t ic = 0; ic < icg; ++ic) {
                                        const int64_t k    = tap_k + ic;
                                        const int64_t ki   = k / kb_;
                                        const int64_t kb_i = k % kb_;
                                        const int64_t src_idx =
                                            ((((g * icg + ic) * ocg + oc) * kh_) + kh_tap) * kw_ + kw_tap;
                                        const int64_t inner   = perm_ ? (kb_i * nb_ + nb_i) : (nb_i * kb_ + kb_i);
                                        const int64_t dst_idx = ((g * nc_ + ni) * kc_ + ki) * tile_el + inner;
                                        dst[dst_idx]          = src[src_idx];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };
    }

    template <typename T, size_t NB, size_t KB, bool Perm> void SelectConv() {
        function_ = [this](void * input, void * output) {
            ext::spe_conv2d_mmt4d_pack_weight<kernels::Panel<T, NB, KB, Perm>>(
                static_cast<const T *>(input), kernels::Panel<T, NB, KB, Perm>::from_raw(output), ic_, kh_, kw_, oc_,
                groups_, 0, nc_, nullptr);
        };
    }

    template <typename T, size_t NB, size_t KB> void SelectDirect() {
        function_ = [this](void * input, void * output) {
            ext::spe_direct_conv2d_pack_weight<kernels::Panel<T, NB, KB>>(static_cast<const T *>(input),
                                                                          kernels::Panel<T, NB, KB>::from_raw(output),
                                                                          oc_, ic_, kh_, kw_, groups_, 0, nc_, nullptr);
        };
    }

    template <typename T> void SelectDepthwise() {
        function_ = [this](void * input, void * output) {
            sk::scalar::spe_conv2d_dw_pack_weight<T>(input, output, oc_, kh_, kw_, nb_);
        };
    }

    template <typename T> void SelectGdw() {
        function_ = [this](void * input, void * output) {
            sk::scalar::spe_conv2d_gdw_pack_weight<T>(input, output, ic_, kh_, kw_, nb_, multiplier_);
        };
    }

    void SelectKernel(uint64_t arch) {
        if (kind_ == "pd_op.matmul_mmt4d_pack_weight") {
            auto pack = sk::get_spe_pack_function_v2(arch, detail::PackTileLayout(dtype_, nb_, kb_, perm_));
            SPINE_EXPECT(pack, "Default matmul weight pack kernel unavailable");
            function_ = [this, pack](void * input, void * output) {
                const uint64_t pad         = 0;
                const int64_t  block_bytes = detail::Multiply(detail::Multiply(nb_, kb_), bytes_);
                pack(input, 0,
                     trans_ ? std::array<int64_t, 2>{ detail::Multiply(k_, bytes_), bytes_ } :
                              std::array<int64_t, 2>{ bytes_, detail::Multiply(n_, bytes_) },
                     output, 0, { detail::Multiply(kc_, block_bytes), block_bytes }, { n_, k_ }, { nc_, kc_, nb_, kb_ },
                     const_cast<uint64_t *>(&pad));
            };
        } else if (kind_ == "pd_op.conv1d_transpose_subpixel_pack_weight" ||
                   kind_ == "pd_op.conv2d_transpose_subpixel_pack_weight") {
            if (dtype_ == core::dtype::kFloat32) {
                SelectTransposeSubpixel<float>(arch);
            } else if (dtype_ == core::dtype::kFloat16) {
                SelectTransposeSubpixel<_spe_fp16_>(arch);
            }
        } else if (IsTranspose()) {
            if (nb_ == 16 && kb_ == 8 && dtype_ == core::dtype::kFloat32 && perm_) {
                SelectTranspose<float, 16, 8, true>(arch);
            } else if (nb_ == 16 && kb_ == 8 && dtype_ == core::dtype::kFloat16 && perm_) {
                SelectTranspose<_spe_fp16_, 16, 8, true>(arch);
            } else if (nb_ == 32 && kb_ == 8 && dtype_ == core::dtype::kFloat32 && perm_) {
                SelectTranspose<float, 32, 8, true>(arch);
            } else if (nb_ == 32 && kb_ == 8 && dtype_ == core::dtype::kFloat16 && !perm_) {
                SelectTranspose<_spe_fp16_, 32, 8, false>(arch);
            } else if (nb_ == 32 && kb_ == 16 && dtype_ == core::dtype::kInt8 && !perm_) {
                SelectTranspose<int8_t, 32, 16, false>(arch);
            } else if (nb_ == 16 && kb_ == 8 && dtype_ == core::dtype::kInt8 && !perm_) {
                SelectTranspose<int8_t, 16, 8, false>(arch);
            }
        } else if (kind_ == "pd_op.conv2d_dw_pack_weight") {
            if (dtype_ == core::dtype::kFloat32) {
                SelectDepthwise<float>();
            } else if (dtype_ == core::dtype::kFloat16) {
                SelectDepthwise<_spe_fp16_>();
            } else {
                SelectDepthwise<int8_t>();
            }
        } else if (kind_ == "pd_op.conv2d_gdw_pack_weight") {
            if (dtype_ == core::dtype::kFloat32) {
                SelectGdw<float>();
            } else if (dtype_ == core::dtype::kFloat16) {
                SelectGdw<_spe_fp16_>();
            } else {
                SelectGdw<int8_t>();
            }
        } else if (kind_ == "pd_op.conv1d_direct_pack_weight" || kind_ == "pd_op.conv2d_direct_pack_weight") {
            if (nb_ == 32 && kb_ == 8 && dtype_ == core::dtype::kFloat16) {
                SelectDirect<_spe_fp16_, 32, 8>();
            } else if (nb_ == 32 && kb_ == 16 && dtype_ == core::dtype::kInt8) {
                SelectDirect<int8_t, 32, 16>();
            } else if (nb_ == 16 && kb_ == 8 && dtype_ == core::dtype::kInt8) {
                SelectDirect<int8_t, 16, 8>();
            }
        } else if (ic_expand_) {
            if (dtype_ == core::dtype::kInt8 && nb_ == 16 && kb_ == 8 && !perm_) {
                function_ = [this](void * input, void * output) {
                    ext::spe_conv2d_expand_mmt4d_pack_weight<kernels::Panel<int8_t, 16, 8>>(
                        static_cast<const int8_t *>(input), kernels::Panel<int8_t, 16, 8>::from_raw(output), ic_,
                        ic_expand_, kh_, kw_, kw_expand_, oc_, 0, nc_, nullptr);
                };
            } else if (dtype_ == core::dtype::kInt8 && nb_ == 32 && kb_ == 16 && !perm_) {
                function_ = [this](void * input, void * output) {
                    ext::spe_conv2d_expand_mmt4d_pack_weight<kernels::Panel<int8_t, 32, 16>>(
                        static_cast<const int8_t *>(input), kernels::Panel<int8_t, 32, 16>::from_raw(output), ic_,
                        ic_expand_, kh_, kw_, kw_expand_, oc_, 0, nc_, nullptr);
                };
            }
        } else if (nb_ == 1 && kb_ == 1 && dtype_ == core::dtype::kFloat32 && !perm_) {
            SelectConv<float, 1, 1, false>();
        } else if (nb_ == 16 && kb_ == 8) {
            if (dtype_ == core::dtype::kFloat32 && perm_) {
                SelectConv<float, 16, 8, true>();
            } else if (dtype_ == core::dtype::kFloat16 && perm_) {
                SelectConv<_spe_fp16_, 16, 8, true>();
            } else if (dtype_ == core::dtype::kInt8 && !perm_) {
                SelectConv<int8_t, 16, 8, false>();
            }
        } else if (nb_ == 32) {
            if (dtype_ == core::dtype::kFloat32 && kb_ == 8 && perm_) {
                SelectConv<float, 32, 8, true>();
            } else if (dtype_ == core::dtype::kFloat16 && kb_ == 8 && perm_) {
                SelectConv<_spe_fp16_, 32, 8, true>();
            } else if (dtype_ == core::dtype::kFloat16 && kb_ == 8 && !perm_) {
                SelectConv<_spe_fp16_, 32, 8, false>();
            } else if (dtype_ == core::dtype::kInt8 && kb_ == 8 && perm_) {
                SelectConv<int8_t, 32, 8, true>();
            } else if (dtype_ == core::dtype::kInt8 && kb_ == 8 && !perm_) {
                SelectConv<int8_t, 32, 8, false>();
            } else if (dtype_ == core::dtype::kInt8 && kb_ == 16 && perm_) {
                SelectConv<int8_t, 32, 16, true>();
            } else if (dtype_ == core::dtype::kInt8 && kb_ == 16 && !perm_) {
                SelectConv<int8_t, 32, 16, false>();
            }
        }
        SPINE_EXPECT(function_, "Default weight packing tuple has no registered common-core kernel");
    }

    const std::string                   kind_, name_;
    const DLDataType                    dtype_;
    const int64_t                       nb_, kb_, multiplier_, bytes_, ic_expand_, kw_expand_;
    const bool                          perm_, trans_;
    std::function<void(void *, void *)> function_;
    int64_t workers_{ 1 }, oc_{ 0 }, ic_{ 0 }, kh_{ 0 }, kw_{ 0 }, sh_{ 1 }, sw_{ 1 }, groups_{ 1 }, nc_{ 0 }, kc_{ 0 },
        n_{ 0 }, k_{ 0 };
    size_t input_bytes_{ 0 }, output_bytes_{ 0 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreatePreparationPackDispatch(const OperatorItem &                 item,
                                                               const std::vector<SpineTensorInfo> & inputs,
                                                               const SpineTensorInfo &              output,
                                                               const NativeKernelOptions &          options) {
    SPINE_EXPECT(inputs.size() == 1 && item.HasInput(0), "Default weight packing requires one input");
    SPINE_EXPECT(output.dtype == core::dtype::kFloat32 || output.dtype == core::dtype::kFloat16 ||
                     output.dtype == core::dtype::kInt8,
                 "Default weight packing dtype is unsupported");
    SPINE_EXPECT(inputs.front().dtype == output.dtype, "Default weight pack input and output types must match");
    return std::make_unique<SpinePreparationPackDispatch>(item, inputs.front().dtype, options.arch);
}
}  // namespace spacemit::operator_impl
