// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "contrib_ops/deform_conv2d.h"
#include "spe_kernel_artifacts.h"

namespace mlir::speir::speoperator::deform_conv2d {
namespace {
namespace artifacts = cinn::backends;

template <typename T, int MB, auto Kernel>
void PackTile(const void *                        x,
              const void *                        offsets,
              const spekernel_ext::DeformPack2D & geometry,
              int64_t                             first,
              int64_t                             rows,
              void *                              a) {
    Kernel(static_cast<const T *>(x), static_cast<const T *>(offsets), geometry, first, rows,
           spekernel_ext::Panel<T, MB, 8>::from_raw(a));
}

template <typename T, int MB> Pack Select(artifacts::SpeKernelArch arch) {
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
    if (arch == artifacts::SpeKernelArch::kRvv) {
        return PackTile<T, MB, spekernel_ext::rvv::spe_deform_im2col_pack_2d<spekernel_ext::Panel<T, MB, 8>>>;
    }
#endif
    return arch == artifacts::SpeKernelArch::kScalar ?
               PackTile<T, MB, spekernel_ext::scalar::spe_deform_im2col_pack_2d<spekernel_ext::Panel<T, MB, 8>>> :
               nullptr;
}
}  // namespace

Pack SelectPack(uint64_t arch, DLDataType dtype, int64_t mb, int64_t kb, int64_t channels) {
    const bool half = dtype == ::spacemit::core::dtype::kFloat16;
    if ((!half && dtype != ::spacemit::core::dtype::kFloat32) || kb != 8 || (mb != 8 && mb != 16)) {
        return nullptr;
    }
    const auto type = half ? artifacts::SpeKernelDType::kFloat16 : artifacts::SpeKernelDType::kFloat32;
    const auto ns   = artifacts::SelectSpeDeformIm2colPack2dNs(arch, static_cast<int>(type), mb, kb, channels);
    if (!half) {
        return Select<float, 8>(ns.arch);
    }
    return mb == 16 ? Select<_spe_fp16_, 16>(ns.arch) : Select<_spe_fp16_, 8>(ns.arch);
}

void Forward(const Plan &            p,
             const void *            x,
             void *                  weights,
             const void *            offsets,
             float *                 bias,
             void *                  output,
             int64_t                 worker,
             int64_t                 workers,
             spert::SharedBufferView shared,
             void *                  workspace) {
    const auto range = workspace_detail::PartitionWork(p.tasks, worker, workers);
    if (range.begin == range.end) {
        return;
    }
    const auto local = workspace_detail::AlignView(shared);
    auto *     a     = local.size >= static_cast<size_t>(p.worker_bytes) ?
                           static_cast<uint8_t *>(local.data) :
                           static_cast<uint8_t *>(workspace) + worker * p.worker_bytes;
    if (p.n % p.nb) {
        auto * padded = reinterpret_cast<float *>(a + p.a_bytes);
        std::copy_n(bias, p.n, padded);
        std::fill_n(padded + p.n, p.nb - p.n % p.nb, 0.f);
        bias = padded;
    }
    spekernel::spe_epilogue_params_t<float> ep{};
    ep.parameters.AddBias.bias           = bias;
    ep.parameters.AddBias.bias_stride_0  = p.nb * sizeof(float);
    ep.parameters.AddBias.bias_stride_1  = sizeof(float);
    ep.parameters.MinMaxClip.f_min_value = -std::numeric_limits<float>::infinity();
    ep.parameters.MinMaxClip.f_max_value = std::numeric_limits<float>::infinity();

    // One worker owns every output channel of its pixels. A remains valid
    // through the entire N loop inside MMT4D, with no cross-worker barriers.
    for (auto task = range.begin; task < range.end; ++task) {
        const auto   batch = task / p.blocks_per_image;
        const auto * image = static_cast<const uint8_t *>(x) + batch * p.x_batch;
        const auto * delta = static_cast<const uint8_t *>(offsets) + batch * p.offset_batch;
        auto         first = (task % p.blocks_per_image) * p.mb;
        const auto   end   = first + std::min(p.mb, p.image_pixels - first);
        while (first < end) {
            const auto row = first / p.geometry.ow, col = first % p.geometry.ow;
            // A single matrix call can only span pixels of uniform pitch.
            const auto rows = p.flat_output ? end - first : std::min(end - first, p.geometry.ow - col);
            p.pack(image, delta, p.geometry, first, rows, a);
            p.matrix(a, 0, p.a_stride, weights, 0, p.b_stride, output,
                     batch * p.y_batch + row * p.y_row + col * p.y_pixel, p.y_stride, rows, p.n, p.k, 0, 0, &ep);
            first += rows;
        }
    }
}
}  // namespace mlir::speir::speoperator::deform_conv2d
