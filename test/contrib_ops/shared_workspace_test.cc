// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "contrib_ops/attention.h"
#include "contrib_ops/grid_sample.h"
#include "contrib_ops/patch_embed.h"
#include "contrib_ops/permute_expand_single_axis.h"
#include "contrib_ops/rotary_embedding.h"
#include "contrib_ops/whole_operator_workspace.h"
#include "contrib_ops/yolo_decode.h"
#include "spacemit_ep_core.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_decl.h"
#include "spert.hpp"
#include "spert_arch_info.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <map>
#include <vector>

namespace {
namespace whole     = mlir::speir::speoperator;
namespace attention = whole::attention_detail;
namespace rotary    = whole::rotary_embedding_detail;
namespace grid      = whole::grid_sample_detail;
namespace workspace = whole::workspace_detail;

// Deliberately only naturally aligned hooks prove that the owned site's slack
// aligns scratch independently of malloc's stronger incidental alignment.
struct Owner {
    struct Block {
        uint8_t * raw;
        size_t    bytes;
    };

    std::map<void *, Block>                  blocks;
    std::map<int64_t, Block>                 managed_blocks;
    std::map<int64_t, void *>                managed_ptrs;
    std::vector<void *>                      slots;
    void *&                                  slot;
    bool                                     fail{};
    bool                                     fail_managed{};
    int                                      allocations{}, frees{}, managed_allocations{};
    mlir::speir::SpineCompilerRuntimeContext runtime{};

    explicit Owner(uint32_t workers, int64_t site_count = 1) :
        slots(static_cast<size_t>(std::max<int64_t>(1, site_count)), nullptr),
        slot(slots[0]) {
        runtime.executor_handle            = reinterpret_cast<int64_t>(this);
        runtime.num_threads                = workers;
        runtime.contrib_operator_ctx       = site_count > 0 ? slots.data() : nullptr;
        runtime.contrib_operator_ctx_count = site_count;
        runtime.alloc_with_id_fn           = [](int64_t handle, int64_t id, int64_t bytes, int64_t) noexcept -> void * {
            auto & owner = *reinterpret_cast<Owner *>(handle);
            ++owner.managed_allocations;
            if (owner.fail_managed || id < 0 || bytes <= 0) {
                return nullptr;
            }
            if (auto found = owner.managed_blocks.find(id); found != owner.managed_blocks.end()) {
                if (found->second.bytes == size_t(bytes)) {
                    return owner.managed_ptrs[id];
                }
                auto * old_ptr = static_cast<uint8_t *>(owner.managed_ptrs[id]);
                EXPECT_TRUE(std::all_of(old_ptr - 64, old_ptr, [](auto v) { return v == 0xa5; }));
                EXPECT_TRUE(std::all_of(old_ptr + found->second.bytes, old_ptr + found->second.bytes + 64,
                                                  [](auto v) { return v == 0xa5; }));
                std::free(found->second.raw);
                owner.managed_blocks.erase(found);
                owner.managed_ptrs.erase(id);
            }
            auto * raw = static_cast<uint8_t *>(std::malloc(size_t(bytes) + 256));
            if (!raw) {
                return nullptr;
            }
            auto * data = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(raw + 64) + 63) / 64 * 64 + 16);
            std::memset(data - 64, 0xa5, size_t(bytes) + 128);
            try {
                owner.managed_blocks.emplace(id, Block{ raw, size_t(bytes) });
                owner.managed_ptrs.emplace(id, data);
            } catch (...) {
                std::free(raw);
                return nullptr;
            }
            return data;
        };
        runtime.free_with_id_fn = [](int64_t, int64_t, void *) noexcept {
        };
        runtime.alloc_fn = [](int64_t handle, int64_t bytes, int64_t) noexcept -> void * {
            auto & owner = *reinterpret_cast<Owner *>(handle);
            ++owner.allocations;
            if (owner.fail) {
                return nullptr;
            }
            auto * raw = static_cast<uint8_t *>(std::malloc(size_t(bytes) + 256));
            if (!raw) {
                return nullptr;
            }
            auto * data = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(raw + 64) + 63) / 64 * 64 + 16);
            std::memset(data - 64, 0xa5, size_t(bytes) + 128);
            try {
                owner.blocks.emplace(data, Block{ raw, size_t(bytes) });
            } catch (...) {
                std::free(raw);
                return nullptr;
            }
            return data;
        };
        runtime.free_fn = [](int64_t handle, void * data, int64_t) noexcept {
            auto & owner = *reinterpret_cast<Owner *>(handle);
            auto   found = owner.blocks.find(data);
            if (found == owner.blocks.end()) {
                ADD_FAILURE() << "unowned or repeated site release";
                return;
            }
            auto * bytes = static_cast<uint8_t *>(data);
            EXPECT_TRUE(std::all_of(bytes - 64, bytes, [](auto v) { return v == 0xa5; }));
            EXPECT_TRUE(std::all_of(bytes + found->second.bytes, bytes + found->second.bytes + 64,
                                    [](auto v) { return v == 0xa5; }));
            std::free(found->second.raw);
            owner.blocks.erase(found);
            ++owner.frees;
        };
    }

    ~Owner() {
        for (void * entry : slots) {
            if (entry) {
                runtime.free_fn(runtime.executor_handle, entry, 0);
            }
        }
        for (const auto & [id, block] : managed_blocks) {
            auto * bytes = static_cast<uint8_t *>(managed_ptrs.at(id));
            EXPECT_TRUE(std::all_of(bytes - 64, bytes, [](auto v) { return v == 0xa5; }));
            EXPECT_TRUE(std::all_of(bytes + block.bytes, bytes + block.bytes + 64, [](auto v) { return v == 0xa5; }));
            std::free(block.raw);
        }
        EXPECT_TRUE(blocks.empty());
    }
};

// Kernel selection describes backend compute cores. Even an explicit no-TCM
// invocation must execute on those real workers, rather than the host thread.
template <typename Function> bool LaunchWorkers(spert::Stream & stream, uint32_t workers, Function function) {
    auto future = stream.launch(spert::Grid{ workers }, function);
    return future.valid() && future.sync() == spert::Status::Ok;
}

template <typename T> constexpr DLDataType Dtype() {
    return sizeof(T) == 2 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
}

TEST(SharedGridSample, UsesEachDescriptorsStridesAndPreservesOutputHoles) {
    int64_t            x_shape[]{ 1, 1, 3, 2 }, grid_shape[]{ 1, 1, 2, 2 }, y_shape[]{ 1, 1, 2, 2 };
    int64_t            x_step[]{ 10, 10, -1, 5 }, grid_step[]{ 8, 8, 1, 3 }, y_step[]{ 9, 9, 5, 2 };
    DLTensor           inputs[]{ ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 4, x_shape, x_step),
                                 ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 4, grid_shape, grid_step) };
    auto               output  = ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 4, y_shape, y_step);
    constexpr uint32_t workers = 3;
    Owner              owner(workers);
    ASSERT_EQ(whole::GridSamplePrepare(&owner.runtime, 0, inputs, 2, &output, 1,
                                       "align_corners=true;data_format=NHWC;mode=bilinear;padding_mode=zeros"),
              0);

    float                x[]{ 3, 2, 1, 0, 0, 13, 12, 11 };
    float                coords[]{ 0, -1, 42, 0, 0 };
    std::array<float, 8> values;
    values.fill(-99);
    inputs[0].data = x + 2;  // Logical column zero of a reversed row.
    inputs[1].data = coords;
    output.data    = values.data();
    spert::Stream stream(spert::default_backend(), workers);
    ASSERT_TRUE(stream.valid());
    ASSERT_TRUE(LaunchWorkers(stream, workers, [&](spert::Context * worker) {
        whole::GridSampleForward(worker, owner.slot, inputs, 2, &output, 1);
    }));
    const std::array<float, 8> expected{ 2, -99, 12, -99, -99, 1, -99, 11 };
    EXPECT_EQ(values, expected);

    // Reuse the same sampling state after an incompatible grid is rejected.
    grid::Context state{};
    const auto    selection = grid::Select({ "bilinear", "zeros", "NHWC", true }, inputs[0].dtype, inputs[1].dtype);
    ASSERT_EQ(grid::BindPlan(selection, inputs[0], inputs[1], output, state), nullptr);
    auto invalid  = inputs[1];
    invalid.dtype = ::spacemit::core::dtype::kFloat16;
    ASSERT_NE(grid::BindPlan(selection, inputs[0], invalid, output, state), nullptr);
    values.fill(-99);
    grid::Forward(state, inputs[0].data, inputs[1].data, values.data(), 0, 1);
    EXPECT_EQ(values, expected);
}

std::string Inventory(const attention::Context & context) {
    const auto & k = *context.kernels;
    return "mb=" + std::to_string(k.mb) + " nb=" + std::to_string(k.nb) + " gemm=" + std::to_string(bool(k.gemm)) +
           " pack_a=" + std::to_string(bool(k.pack_a)) + " pack_k=" + std::to_string(bool(k.pack_k)) +
           " pack_v=" + std::to_string(bool(k.pack_v)) + " softmax=" + std::to_string(bool(k.softmax)) +
           " scale=" + std::to_string(bool(k.scale)) + " copy=" + std::to_string(bool(k.copy));
}

TEST(SharedAttentionWorkspace, KernelBlockPlanKeepsLargeKvPackedWithoutQuadraticScores) {
    for (int64_t vector_bits : { 128, 1024 }) {
        SCOPED_TRACE(vector_bits);
        int64_t  shape[]{ 2, 4, 512, 64 }, strides[]{ 4 * 512 * 64, 512 * 64, 64, 1 };
        DLTensor view = ::spacemit::core::MakeTensor(nullptr, ::spacemit::core::dtype::kFloat16, 4, shape, strides);
        DLTensor inputs[]{ view, view, view };
        workspace::Prepared<attention::Context> prepared{};
        ASSERT_EQ(attention::PreparePlan(inputs, 3, &view, 1, "q_num_heads=4", false, 0, vector_bits, true, &prepared),
                  nullptr);
        ASSERT_GT(prepared.worker_bytes, size_t(128 * 1024)) << Inventory(prepared.context);
        EXPECT_EQ(prepared.worker_bytes % workspace::kAlignment, 0u);
        const size_t original = prepared.worker_bytes;
        shape[2] *= 2;
        strides[0] *= 2;
        strides[1] *= 2;
        workspace::Prepared<attention::Context> doubled{};
        ASSERT_EQ(attention::PreparePlan(inputs, 3, &view, 1, "q_num_heads=4", false, 0, vector_bits, true, &doubled),
                  nullptr);
        EXPECT_LT(doubled.worker_bytes, original * 3) << "doubling sequence must not create a full score matrix";
    }
}

TEST(SharedAttentionWorkspace, CooperativeValuePackingPreservesHeadOrderAndTail) {
    // More logical tiles than resident workers, a partial K block and a one-row final query group.
    constexpr int64_t workers = 4, heads = 2, sequence = 129, depth = 8;
    spert::Stream     stream(spert::default_backend(), 1);
    ASSERT_TRUE(stream.valid());
    const auto info  = spert::backend_info();
    const auto arch  = workspace::DefaultBackendArch();
    const auto check = [&](int64_t width, bool packed, float scale) {
        SCOPED_TRACE(::testing::Message() << "Dv=" << width << " packed=" << packed << " scale=" << scale);
        const auto shape = [&](int64_t d) {
            return packed ? std::vector<int64_t>{ 1, sequence, heads * d } :
                            std::vector<int64_t>{ 1, heads, sequence, d };
        };
        auto       qshape = shape(depth), vshape = shape(width);
        const auto view = [](auto & shape) {
            return ::spacemit::core::MakeTensor(nullptr, Dtype<_Float16>(), shape.size(), shape.data());
        };
        DLTensor   inputs[]{ view(qshape), view(qshape), view(vshape) }, output = view(vshape);
        auto       selection = attention::Select({ heads, 1, 1, scale, 1 }, output.dtype, arch, info.vlen * 8, false);
        auto       kernels   = *selection.kernels;
        const auto pack      = kernels.pack_v;
        ASSERT_TRUE(pack);
        std::atomic<int> wide_calls{ 0 };
        kernels.pack_v = [&](void * src, auto off, auto & strides, void * dst, auto out_off, auto & pitches,
                             auto & size, auto & blocks, void * pad) {
            if (size[1] == width && size[0] < sequence && !kernels.value_nk_view) {
                ++wide_calls;
            }
            pack(src, off, strides, dst, out_off, pitches, size, blocks, pad);
        };
        selection.kernels = &kernels;
        workspace::Prepared<attention::Context> prepared{};
        ASSERT_EQ(attention::BindPlan(selection, inputs, 3, &output, 1, true, &prepared), nullptr);
        const auto plan = attention::PlanCooperative(prepared.context, workers, 16 * 1024);
        ASSERT_GT(plan.rows, 0) << Inventory(prepared.context);
        const auto softmax_elements = mlir::speir::spekernel::SoftmaxWorkspaceElements(false, plan.rows, sequence);
        EXPECT_GE(plan.packed_p, plan.softmax + softmax_elements * sizeof(float));
        // An unwritten row or column of padding must not look like a valid packed zero.
        std::vector<uint8_t> memory(plan.shared_bytes + workers * plan.worker_bytes + workspace::kAlignment, 0xa5);
        auto *               base = memory.data() + workspace::AlignPadding(reinterpret_cast<uintptr_t>(memory.data()));
        std::vector<_Float16> zeros(heads * sequence * depth), v(heads * sequence * width), y(v.size() + 2, -99);
        const auto            index = [&](int64_t h, int64_t s, int64_t d) {
            return ((packed ? s * heads + h : h * sequence + s) * width + d);
        };
        for (int64_t h = 0; h < heads; ++h) {
            for (int64_t s = 0; s < sequence; ++s) {
                for (int64_t d = 0; d < width; ++d) {
                    // The row-dependent part sums to zero but makes incorrect shard offsets observable.
                    v[index(h, s, d)] =
                        _Float16((h * 3 + d % 7 + (s == sequence - 1 ? 64 : 0)) * .125f + (s - sequence / 2) / 256.f);
                }
            }
        }
        inputs[0].data = inputs[1].data = zeros.data();
        inputs[2].data                  = v.data();
        output.data                     = y.data() + 1;
        ASSERT_TRUE(LaunchWorkers(stream, workers, [&](spert::Context * ctx) {
            attention::ForwardCooperative(prepared.context, plan, inputs, 3, &output, *ctx, base,
                                          base + plan.shared_bytes + ctx->program_id() * plan.worker_bytes);
        }));
        const bool wide = kernels.mb == 16 && kernels.nb == 32 && width >= 64 && width <= 160 && scale == 1;
        EXPECT_EQ(wide_calls.load(), wide ? workers * heads : 0);
        EXPECT_EQ(float(y.front()), -99);
        EXPECT_EQ(float(y.back()), -99);
        if (wide) {
            // The last head remains in shared V in [panel, sequence block, 32, 8] order.
            // Uniform scores alone cannot distinguish a permutation of rows.
            constexpr auto blocks = (sequence + 7) / 8;
            for (int64_t d = 0; d < (width + 31) / 32 * 32; ++d) {
                for (int64_t s = 0; s < blocks * 8; ++s) {
                    const int64_t offset   = ((d / 32 * blocks + s / 8) * 32 + d % 32) * 8 + s % 8;
                    _Float16      expected = d < width && s < sequence ? v[index(heads - 1, s, d)] : _Float16(0);
                    ASSERT_EQ(std::memcmp(base + offset * sizeof(expected), &expected, sizeof(expected)), 0)
                        << "row " << s << " column " << d;
                }
            }
        }
        // Zero Q/K give uniform probabilities. The last value row must contribute exactly once.
        for (int64_t h = 0; h < heads; ++h) {
            for (int64_t s = 0; s < sequence; ++s) {
                for (int64_t d = 0; d < width; ++d) {
                    const auto expected = (h * 3 + d % 7 + 64.f / sequence) * .125f * scale;
                    ASSERT_NEAR(float(y[1 + index(h, s, d)]), expected, .002);
                }
            }
        }
    };
    check(72, true, 1);
    check(64, false, 1);
    check(63, true, 1);
    // At most 5 sequence blocks per shard. Five panels fit (12800 of 13056 bytes);
    // six would fit only on the shorter shards, so every worker must use the fallback.
    check(97, false, 1);
    check(128, true, 1);
    check(160, false, 1);
    check(161, false, 1);
    check(72, false, .5f);
}

TEST(SharedAttentionWorkspace, PackedExtentOverflowFailsInsteadOfSilentlyUsingReference) {
    const int64_t sequence = std::numeric_limits<ptrdiff_t>::max() / 128;
    int64_t       shape[]{ 1, 1, sequence, 64 }, strides[]{ sequence * 64, sequence * 64, 64, 1 };
    DLTensor      view = ::spacemit::core::MakeTensor(nullptr, ::spacemit::core::dtype::kFloat16, 4, shape, strides),
             inputs[]{ view, view, view };
    workspace::Prepared<attention::Context> prepared{};
    EXPECT_NE(attention::PreparePlan(inputs, 3, &view, 1, "q_num_heads=1", false, 0, 128, true, &prepared), nullptr);
    Owner owner(2);
    EXPECT_EQ(whole::AttentionPrepare(&owner.runtime, 0, inputs, 3, &view, 1, "q_num_heads=1"), -1);
    EXPECT_EQ(owner.slot, nullptr);
    EXPECT_EQ(owner.allocations, 0);
}

template <typename T> void CheckAttention(uint32_t capacity, bool reverse_mask_rows = false) {
    constexpr int64_t             B = 2, H = 2, S = 17, D = 5;
    int64_t                       shape[]{ B, H, S, D }, strides[]{ H * S * D, S * D, D, 1 };
    int64_t                       mask_shape[]{ S, S }, mask_strides[]{ reverse_mask_rows ? -S : S, 1 };
    std::array<std::vector<T>, 3> data;
    for (int operand = 0; operand < 3; ++operand) {
        data[operand].resize(B * H * S * D);
        for (size_t i = 0; i < data[operand].size(); ++i) {
            data[operand][i] = T(float(int((i * 7 + operand * 3) % 23) - 11) * .05f);
        }
    }
    std::vector<T> output(B * H * S * D + 2, T(-999)), masks(S * S);
    for (int64_t q = 0; q < S; ++q) {
        for (int64_t k = 0; k < S; ++k) {
            masks[q * S + k] = T(-2048.f + float((q + k) % 3));
        }
    }
    T                       scalar = T(2048);
    std::array<DLTensor, 5> inputs;
    for (int i = 0; i < 3; ++i) {
        inputs[i] = ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 4, shape, strides);
    }
    inputs[3]       = ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 0, nullptr, nullptr);
    inputs[4]       = ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 2, mask_shape, mask_strides);
    DLTensor result = ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 4, shape, strides);
    Owner    owner(capacity);
    ASSERT_EQ(whole::SwinAttentionPrepare(&owner.runtime, 0, inputs.data(), 5, &result, 1,
                                          "q_num_heads=2;q_scale=0.75;k_scale=1.25;v_scale=-0.5;qk_scale=0.25"),
              0);
    ASSERT_EQ(whole::BindContribOperatorWorkspace(&owner.runtime, 6000), 0);
    const auto & site = *static_cast<workspace::Site<attention::Context> *>(owner.slot);
    if (capacity) {
        ASSERT_GT(site.header.worker_bytes, size_t(S) * sizeof(T)) << Inventory(site.context);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(workspace::Worker(site, 0).data) % workspace::kAlignment, 0u);
        EXPECT_EQ(site.header.allocation_bytes, sizeof(workspace::Site<attention::Context>));
    }
    for (int i = 0; i < 3; ++i) {
        inputs[i].data = data[i].data();
    }
    inputs[3].data                 = &scalar;
    inputs[4].data                 = masks.data() + (reverse_mask_rows ? (S - 1) * S : 0);
    result.data                    = output.data() + 1;
    const auto         original    = data;
    const int          allocations = owner.allocations, frees = owner.frees;
    constexpr uint32_t workers = 3;
    {
        spert::Stream stream(spert::default_backend(), workers);
        ASSERT_TRUE(stream.valid());
        for (bool public_wrapper : { true, false }) {
            SCOPED_TRACE(public_wrapper ? "public wrapper with actual worker TCM" : "private executor without TCM");
            std::fill(output.begin(), output.end(), T(-999));
            if (public_wrapper) {
                ASSERT_TRUE(LaunchWorkers(stream, workers, [&](spert::Context * worker) {
                    whole::SwinAttentionForward(worker, owner.slot, inputs.data(), 5, &result, 1);
                }));
            } else {
                // Each launch activates only one row owner. A neighbour's slice must
                // remain untouched; concurrent legitimate writes cannot mask a spill.
                for (uint32_t id = 0; id < workers; ++id) {
                    std::vector<uint8_t> other;
                    if (capacity && id + 1 < workers) {
                        const auto view = workspace::Worker(site, id + 1);
                        other.assign(static_cast<uint8_t *>(view.data), static_cast<uint8_t *>(view.data) + view.size);
                    }
                    ASSERT_TRUE(LaunchWorkers(stream, workers, [&](spert::Context * worker) {
                        if (worker->program_id(0) != id) {
                            return;
                        }
                        attention::Forward(site.context, inputs.data(), 5, &result, 1, id, workers, {},
                                           workspace::Worker(site, id));
                    }));
                    if (!other.empty()) {
                        EXPECT_EQ(std::memcmp(workspace::Worker(site, id + 1).data, other.data(), other.size()), 0)
                            << "a worker must not modify the next worker's scratch slice";
                    }
                }
            }
            EXPECT_EQ(owner.allocations, allocations);
            EXPECT_EQ(owner.frees, frees);
            EXPECT_EQ(data, original);
            EXPECT_EQ(float(output.front()), -999);
            EXPECT_EQ(float(output.back()), -999);
            for (int64_t head = 0; head < B * H; ++head) {
                for (int64_t q = 0; q < S; ++q) {
                    const int64_t        mask_row = reverse_mask_rows ? S - 1 - q : q;
                    std::array<float, S> scores{};
                    float                maximum = -INFINITY;
                    for (int64_t k = 0; k < S; ++k) {
                        float dot = 0;
                        for (int64_t d = 0; d < D; ++d) {
                            dot += float(T(float(data[0][(head * S + q) * D + d]) * float(T(.75f)))) *
                                   float(T(float(data[1][(head * S + k) * D + d]) * float(T(1.25f))));
                        }
                        T score   = T(float(T(dot)) * float(T(.25f)));
                        score     = T(float(score) + float(scalar));
                        score     = T(float(score) + float(masks[mask_row * S + k]));
                        scores[k] = float(score);
                        maximum   = std::max(maximum, scores[k]);
                    }
                    float sum = 0;
                    for (auto & score : scores) {
                        score = std::exp(score - maximum);
                        sum += score;
                    }
                    for (int64_t d = 0; d < D; ++d) {
                        float value = 0;
                        for (int64_t k = 0; k < S; ++k) {
                            value += float(T(scores[k] / sum)) *
                                     float(T(float(data[2][(head * S + k) * D + d]) * float(T(-.5f))));
                        }
                        EXPECT_NEAR(float(output[1 + (head * S + q) * D + d]), float(T(value)),
                                    sizeof(T) == 2 ? .002f : 2e-4f);
                    }
                }
            }
        }
    }
}

template <typename T> void CheckAttentionCapacityDeath(uint32_t capacity, bool reverse_mask_rows = false) {
    constexpr int64_t             B = 2, H = 2, S = 17, D = 5;
    int64_t                       shape[]{ B, H, S, D }, strides[]{ H * S * D, S * D, D, 1 };
    int64_t                       mask_shape[]{ S, S }, mask_strides[]{ reverse_mask_rows ? -S : S, 1 };
    std::array<std::vector<T>, 3> data;
    for (int operand = 0; operand < 3; ++operand) {
        data[operand].resize(B * H * S * D, T(0));
    }
    std::vector<T>          output(B * H * S * D, T(0)), masks(S * S, T(0));
    T                       scalar = T(0);
    std::array<DLTensor, 5> inputs;
    for (int i = 0; i < 3; ++i) {
        inputs[i] = ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 4, shape, strides);
    }
    inputs[3]       = ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 0, nullptr, nullptr);
    inputs[4]       = ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 2, mask_shape, mask_strides);
    DLTensor result = ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 4, shape, strides);
    Owner    owner(capacity);
    ASSERT_EQ(whole::SwinAttentionPrepare(&owner.runtime, 0, inputs.data(), 5, &result, 1,
                                          "q_num_heads=2;q_scale=0.75;k_scale=1.25;v_scale=-0.5;qk_scale=0.25"),
              0);
    ASSERT_EQ(whole::BindContribOperatorWorkspace(&owner.runtime, 6000), 0);
    for (int i = 0; i < 3; ++i) {
        inputs[i].data = data[i].data();
    }
    inputs[3].data = &scalar;
    inputs[4].data = masks.data() + (reverse_mask_rows ? (S - 1) * S : 0);
    result.data    = output.data();
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_DEATH(
        {
            spert::Stream stream(spert::default_backend(), 1);
            LaunchWorkers(stream, capacity + 1, [&](spert::Context * worker) {
                whole::SwinAttentionForward(worker, owner.slot, inputs.data(), 5, &result, 1);
            });
        },
        "prepared capacity");
}

TEST(SharedAttentionWorkspace, NoTcmPackedWorkersRetainOrderedMaskAndScaleBoundaries) {
    CheckAttention<float>(3);
    CheckAttention<_Float16>(3);
}

TEST(SharedAttentionWorkspace, ExceedingPreparedCapacityAborts_Full) {
    CheckAttentionCapacityDeath<float>(3);
    CheckAttentionCapacityDeath<_Float16>(3);
}

TEST(SharedAttentionWorkspace, ConsecutiveQueriesReadMaskRowsInReverseStorageOrder) {
    CheckAttention<float>(3, true);
    CheckAttention<_Float16>(3, true);
}

TEST(SharedAttentionWorkspace, ReverseMaskExceedingPreparedCapacityAborts_Full) {
    CheckAttentionCapacityDeath<float>(3, true);
    CheckAttentionCapacityDeath<_Float16>(3, true);
}

TEST(SharedAttentionWorkspace, UnspecifiedWorkerCapacityRetainsLegacyReference) {
    CheckAttention<float>(0);
}

TEST(SharedAttentionWorkspace, FailedPreparePreservesPublishedMetadataAndReusesMetadataBlock) {
    int64_t  shape[]{ 1, 1, 17, 8 }, strides[]{ 17 * 8, 17 * 8, 8, 1 };
    DLTensor view = ::spacemit::core::MakeTensor(nullptr, ::spacemit::core::dtype::kFloat32, 4, shape, strides),
             inputs[]{ view, view, view };
    Owner owner(2);
    auto  prepare = [&] {
        return whole::AttentionPrepare(&owner.runtime, 0, inputs, 3, &view, 1, "q_num_heads=1");
    };
    owner.fail = true;
    EXPECT_EQ(prepare(), -2);
    EXPECT_EQ(owner.slot, nullptr);
    owner.fail = false;
    ASSERT_EQ(prepare(), 0);
    ASSERT_EQ(whole::BindContribOperatorWorkspace(&owner.runtime, 6000), 0);
    void *       old        = owner.slot;
    const size_t small_pool = owner.managed_blocks.at(6000).bytes;
    EXPECT_EQ(owner.allocations, 2);
    EXPECT_EQ(owner.blocks.size(), 1u);

    // Growing sequence reuses the fixed-size site metadata block in place and
    // grows only the shared workspace when BindContribOperatorWorkspace runs.
    shape[2]   = 129;
    strides[0] = strides[1] = 129 * 8;
    ASSERT_EQ(prepare(), 0);
    EXPECT_EQ(owner.slot, old);
    EXPECT_EQ(owner.allocations, 2);
    EXPECT_EQ(owner.frees, 0);
    EXPECT_FALSE(workspace::IsWorkspaceReady(*static_cast<workspace::Site<attention::Context> *>(old)));

    owner.fail_managed = true;
    EXPECT_EQ(whole::BindContribOperatorWorkspace(&owner.runtime, 6000), -2);
    owner.fail_managed = false;
    ASSERT_EQ(whole::BindContribOperatorWorkspace(&owner.runtime, 6000), 0);
    EXPECT_GT(owner.managed_blocks.at(6000).bytes, small_pool);

    // Invalid metadata leaves the previously published site untouched.
    shape[3] = 0;
    EXPECT_EQ(prepare(), -1);
    EXPECT_EQ(owner.slot, old);
    EXPECT_EQ(static_cast<workspace::Site<attention::Context> *>(old)->context.sequence, 129);
}

TEST(SharedRotaryWorkspace, PlannerUsesBoundedMultipleRowsAndAllCachePlanes) {
    int64_t  shape[]{ 2, 2, 19, 64 }, strides[]{ 2 * 19 * 64, 19 * 64, 64, 1 };
    int64_t  cache_shape[]{ 2, 19, 32 }, cache_strides[]{ 19 * 32, 32, 1 };
    DLTensor data  = ::spacemit::core::MakeTensor(nullptr, ::spacemit::core::dtype::kFloat16, 4, shape, strides);
    DLTensor cache = ::spacemit::core::MakeTensor(nullptr, ::spacemit::core::dtype::kFloat16, 3, cache_shape,
                                                  cache_strides),
             inputs[]{ data, cache, cache };
    // total = 2 * 2 * 19 = 76; workers = 6 -> row_limit = ceil(76 / 6) = 13; half_bytes = 32 * 2 = 64.
    workspace::Prepared<rotary::Context> dense{}, limited{}, min_row{}, gathered{};
    ASSERT_EQ(rotary::PreparePlan(inputs, 3, &data, 1, { 2, 1, 0 }, 0, 6, 0, &dense), nullptr);
    EXPECT_EQ(dense.worker_bytes, size_t(5 * 13 * 64));
    ASSERT_EQ(rotary::PreparePlan(inputs, 3, &data, 1, { 2, 1, 0 }, 0, 6, dense.worker_bytes / 2, &limited), nullptr);
    EXPECT_GT(limited.worker_bytes, size_t(5 * 64));
    EXPECT_LT(limited.worker_bytes, dense.worker_bytes);
    ASSERT_EQ(rotary::PreparePlan(inputs, 3, &data, 1, { 2, 1, 0 }, 0, 6, 1, &min_row), nullptr);
    EXPECT_EQ(min_row.worker_bytes, size_t(5 * 64)) << "preferred budget retains one complete row";
    cache_strides[1] += 8;
    cache_strides[0] = 19 * cache_strides[1];
    ASSERT_EQ(rotary::PreparePlan(inputs, 3, &data, 1, { 2, 1, 0 }, 0, 6, 0, &gathered), nullptr);
    EXPECT_EQ(gathered.worker_bytes, size_t(7 * 13 * 64));
}

template <typename T> void CheckRotaryExternal(uint32_t capacity) {
    constexpr int64_t B = 2, H = 2, S = 7, D = 12, R = 8;
    int64_t           shape[]{ B, H, S, D }, strides[]{ H * S * D, S * D, D, 1 };
    int64_t           cache_shape[]{ B, S, R / 2 }, cache_strides[]{ S * 8, 8, 1 };
    std::vector<T>    x(B * H * S * D), cos(B * S * 8, T(-999)), sin(cos), y(x.size() + 2, T(-999));
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = T(float(int(i % 37) - 18) * .125f);
    }
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t s = 0; s < S; ++s) {
            for (int64_t p = 0; p < R / 2; ++p) {
                cos[(b * S + s) * 8 + p] = T(std::cos(float((b * S + s) * R + p) * .03f));
                sin[(b * S + s) * 8 + p] = T(std::sin(float((b * S + s) * R + p) * .03f));
            }
        }
    }
    DLTensor inputs[]{ ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 4, shape, strides),
                       ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 3, cache_shape, cache_strides),
                       ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 3, cache_shape, cache_strides) };
    DLTensor output = ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 4, shape, strides);
    Owner    owner(capacity);
    ASSERT_EQ(whole::RotaryEmbeddingPrepare(&owner.runtime, 0, inputs, 3, &output, 1,
                                            "num_heads=2;interleaved=1;rotary_embedding_dim=8"),
              0);
    ASSERT_EQ(whole::BindContribOperatorWorkspace(&owner.runtime, 6000), 0);
    const auto & site = *static_cast<workspace::Site<rotary::Context> *>(owner.slot);
    ASSERT_TRUE(site.context.kernels->multiply);
    ASSERT_TRUE(site.context.kernels->add);
    ASSERT_TRUE(site.context.kernels->subtract);
    ASSERT_TRUE(site.context.kernels->permute);
    if (capacity) {
        EXPECT_GE(site.header.worker_bytes, size_t(7) * workspace::kAlignment);
    }
    inputs[0].data                 = x.data();
    inputs[1].data                 = cos.data();
    inputs[2].data                 = sin.data();
    output.data                    = y.data() + 1;
    const int          allocations = owner.allocations, frees = owner.frees;
    constexpr uint32_t workers = 3;
    spert::Stream      stream(spert::default_backend(), workers);
    ASSERT_TRUE(stream.valid());
    for (bool public_wrapper : { true, false }) {
        SCOPED_TRACE(public_wrapper ? "public wrapper with actual worker TCM" : "private executor without TCM");
        std::fill(y.begin(), y.end(), T(-999));
        ASSERT_TRUE(LaunchWorkers(stream, workers, [&](spert::Context * worker) {
            if (public_wrapper) {
                whole::RotaryEmbeddingForward(worker, owner.slot, inputs, 3, &output, 1);
            } else {
                const int64_t total = B * H * S, id = worker->program_id(0);
                const int64_t quotient = total / workers, remainder = total % workers;
                const int64_t begin = id * quotient + std::min(id, remainder);
                const int64_t end   = begin + quotient + (id < remainder);
                DLTensor *    views[]{ &inputs[0], &inputs[1], &inputs[2] };
                rotary::Forward(site.context, views, output, begin, end, workspace::Worker(site, id));
            }
        }));
        EXPECT_EQ(owner.allocations, allocations);
        EXPECT_EQ(owner.frees, frees);
        for (int64_t b = 0; b < B; ++b) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t s = 0; s < S; ++s) {
                    const auto offset = ((b * H + h) * S + s) * D;
                    for (int64_t p = 0; p < R / 2; ++p) {
                        const float    c = float(cos[(b * S + s) * 8 + p]), t = float(sin[(b * S + s) * 8 + p]);
                        volatile float ac = float(T(float(x[offset + 2 * p]) * c));
                        volatile float zs = float(T(float(x[offset + 2 * p + 1]) * t));
                        volatile float zc = float(T(float(x[offset + 2 * p + 1]) * c));
                        volatile float as = float(T(float(x[offset + 2 * p]) * t));
                        EXPECT_FLOAT_EQ(float(y[1 + offset + 2 * p]), float(T(ac - zs)));
                        EXPECT_FLOAT_EQ(float(y[1 + offset + 2 * p + 1]), float(T(zc + as)));
                    }
                    for (int64_t d = R; d < D; ++d) {
                        EXPECT_FLOAT_EQ(y[1 + offset + d], x[offset + d]);
                    }
                }
            }
        }
        EXPECT_EQ(y.front(), -999);
        EXPECT_EQ(y.back(), -999);
    }
}

TEST(SharedRotaryWorkspace, NoTcmExternalChunksRespectCachePitchHeadsAndSuffix) {
    CheckRotaryExternal<float>(3);
    CheckRotaryExternal<_Float16>(3);
}

TEST(SharedRotaryWorkspace, UnspecifiedWorkerCapacityRetainsLegacyScalar) {
    CheckRotaryExternal<_Float16>(0);
}

template <typename T> auto RawBits(T value) {
    if constexpr (sizeof(T) == sizeof(uint16_t)) {
        uint16_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    } else {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    }
}

template <typename T>
void CheckRotaryNonInterleaved(int64_t  B,
                               int64_t  H,
                               int64_t  S,
                               int64_t  D,
                               int64_t  R,
                               bool     rank_four,
                               int64_t  src_row_mult,
                               int64_t  cache_pitch_extra,
                               uint32_t workers) {
    const int64_t half        = R / 2;
    const int64_t cache_pitch = half + cache_pitch_extra;
    int64_t       shape[4]{}, src_strides[4]{}, dst_strides[4]{};
    int64_t       ndim      = rank_four ? 4 : 3;
    int64_t       src_elems = 0, dst_elems = 0;
    if (rank_four) {
        shape[0]              = B;
        shape[1]              = H;
        shape[2]              = S;
        shape[3]              = D;
        const int64_t s_pitch = D * src_row_mult;
        src_strides[3]        = 1;
        src_strides[2]        = s_pitch;
        src_strides[1]        = S * s_pitch;
        src_strides[0]        = H * S * s_pitch;
        dst_strides[3]        = 1;
        dst_strides[2]        = D;
        dst_strides[1]        = S * D;
        dst_strides[0]        = H * S * D;
        src_elems             = B * H * S * s_pitch;
        dst_elems             = B * H * S * D;
    } else {
        const int64_t hd      = H * D;
        const int64_t s_pitch = hd * src_row_mult;
        shape[0]              = B;
        shape[1]              = S;
        shape[2]              = hd;
        src_strides[2]        = 1;
        src_strides[1]        = s_pitch;
        src_strides[0]        = S * s_pitch;
        dst_strides[2]        = 1;
        dst_strides[1]        = hd;
        dst_strides[0]        = S * hd;
        src_elems             = B * S * s_pitch;
        dst_elems             = B * S * hd;
    }
    int64_t cache_shape[]{ B, S, half }, cache_strides[]{ S * cache_pitch, cache_pitch, 1 };

    std::vector<T> x(static_cast<size_t>(src_elems), T(-77.f));
    std::vector<T> cos(static_cast<size_t>(B * S * cache_pitch), T(-99.f));
    std::vector<T> sin(static_cast<size_t>(B * S * cache_pitch), T(-99.f));
    std::vector<T> y(static_cast<size_t>(dst_elems) + 2, T(-999.f));

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t s = 0; s < S; ++s) {
                for (int64_t d = 0; d < D; ++d) {
                    const int64_t off = rank_four ? b * src_strides[0] + h * src_strides[1] + s * src_strides[2] + d :
                                                    b * src_strides[0] + s * src_strides[1] + h * D + d;
                    x[static_cast<size_t>(off)] =
                        T(float(int((b * 53 + h * 19 + s * 11 + d * 7) % 37) - 18) * 0.125f + (d % 3) * 0.007f);
                }
            }
        }
    }
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t s = 0; s < S; ++s) {
            for (int64_t p = 0; p < half; ++p) {
                const float angle                                       = float((b * S + s) * half + p) * 0.031f - 0.7f;
                cos[static_cast<size_t>((b * S + s) * cache_pitch + p)] = T(std::cos(angle));
                sin[static_cast<size_t>((b * S + s) * cache_pitch + p)] = T(std::sin(angle));
            }
        }
    }

    DLTensor          inputs[]{ ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), ndim, shape, src_strides),
                                ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 3, cache_shape, cache_strides),
                                ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 3, cache_shape, cache_strides) };
    DLTensor          output = ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), ndim, shape, dst_strides);
    Owner             owner(workers);
    const std::string attrs =
        "num_heads=" + std::to_string(H) + ";interleaved=0;rotary_embedding_dim=" + std::to_string(R);
    ASSERT_EQ(whole::RotaryEmbeddingPrepare(&owner.runtime, 0, inputs, 3, &output, 1, attrs.c_str()), 0);
    ASSERT_EQ(whole::BindContribOperatorWorkspace(&owner.runtime, 6001), 0);
    const auto & site = *static_cast<workspace::Site<rotary::Context> *>(owner.slot);
    EXPECT_EQ(site.header.worker_bytes, 0u);
    ASSERT_NE(site.context.kernels->rotary_non_interleaved, nullptr);

    inputs[0].data = x.data();
    inputs[1].data = cos.data();
    inputs[2].data = sin.data();
    output.data    = y.data() + 1;

    spert::Stream stream(spert::default_backend(), workers);
    ASSERT_TRUE(stream.valid());
    ASSERT_TRUE(LaunchWorkers(stream, workers, [&](spert::Context * worker) {
        whole::RotaryEmbeddingForward(worker, owner.slot, inputs, 3, &output, 1);
    }));

    EXPECT_EQ(RawBits(y.front()), RawBits(T(-999.f)));
    EXPECT_EQ(RawBits(y.back()), RawBits(T(-999.f)));
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t s = 0; s < S; ++s) {
                const int64_t src_base = rank_four ? b * src_strides[0] + h * src_strides[1] + s * src_strides[2] :
                                                     b * src_strides[0] + s * src_strides[1] + h * D;
                const int64_t dst_base = rank_four ? b * dst_strides[0] + h * dst_strides[1] + s * dst_strides[2] :
                                                     b * dst_strides[0] + s * dst_strides[1] + h * D;
                for (int64_t p = 0; p < half; ++p) {
                    const float    c  = float(cos[static_cast<size_t>((b * S + s) * cache_pitch + p)]);
                    const float    t  = float(sin[static_cast<size_t>((b * S + s) * cache_pitch + p)]);
                    const float    a  = float(x[static_cast<size_t>(src_base + p)]);
                    const float    z  = float(x[static_cast<size_t>(src_base + half + p)]);
                    volatile float ac = float(T(a * c));
                    volatile float zs = float(T(z * t));
                    volatile float zc = float(T(z * c));
                    volatile float as = float(T(a * t));
                    ASSERT_EQ(RawBits(y[static_cast<size_t>(1 + dst_base + p)]), RawBits(T(ac - zs)));
                    ASSERT_EQ(RawBits(y[static_cast<size_t>(1 + dst_base + half + p)]), RawBits(T(zc + as)));
                }
                for (int64_t d = R; d < D; ++d) {
                    ASSERT_EQ(RawBits(y[static_cast<size_t>(1 + dst_base + d)]),
                              RawBits(x[static_cast<size_t>(src_base + d)]));
                }
            }
        }
    }
}

TEST(SharedRotaryWorkspace, NonInterleavedZeroWorkspaceBitExactAcrossRanksAndStridedQkv) {
    // Small asymmetric geometry S=5, H=3, D=10 with tail rotary=6 and pitched cache/input.
    for (bool rank_four : { false, true }) {
        CheckRotaryNonInterleaved<float>(2, 3, 5, 10, 6, rank_four, 3, 3, 4);
        CheckRotaryNonInterleaved<_Float16>(2, 3, 5, 10, 6, rank_four, 3, 3, 4);
    }
    // Vision-transformer scale S=2304, H=16, D=72 rank-3 with 3*H*D QKV row pitch across 1/4/8 workers.
    for (uint32_t workers : { 1u, 4u, 8u }) {
        CheckRotaryNonInterleaved<float>(1, 16, 2304, 72, 72, /*rank_four=*/false, /*src_row_mult=*/3, 0, workers);
        CheckRotaryNonInterleaved<_Float16>(1, 16, 2304, 72, 72, /*rank_four=*/false, /*src_row_mult=*/3, 0, workers);
    }
}

TEST(SharedContribWorkspace, MultiOpSitesShareMaxSizedPoolWithFixedWorkerStride) {
    constexpr uint32_t workers      = 3;
    constexpr int64_t  kWorkspaceId = 6000;
    Owner              owner(workers, 4);

    // Site 0: small FP32 Attention.
    constexpr int64_t B0 = 1, H0 = 2, S0 = 17, D0 = 8;
    int64_t           attn0_shape[]{ B0, H0, S0, D0 }, attn0_strides[]{ H0 * S0 * D0, S0 * D0, D0, 1 };
    DLTensor          attn0_view = ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 4, attn0_shape, attn0_strides);
    DLTensor          attn0_inputs[]{ attn0_view, attn0_view, attn0_view };
    ASSERT_EQ(whole::AttentionPrepare(&owner.runtime, 0, attn0_inputs, 3, &attn0_view, 1, "q_num_heads=2"), 0);

    // Site 1: larger FP32 Attention (drives the shared max per-worker demand).
    constexpr int64_t B1 = 1, H1 = 2, S1 = 129, D1 = 16;
    int64_t           attn1_shape[]{ B1, H1, S1, D1 }, attn1_strides[]{ H1 * S1 * D1, S1 * D1, D1, 1 };
    DLTensor          attn1_view = ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 4, attn1_shape, attn1_strides);
    DLTensor          attn1_inputs[]{ attn1_view, attn1_view, attn1_view };
    ASSERT_EQ(whole::AttentionPrepare(&owner.runtime, 1, attn1_inputs, 3, &attn1_view, 1, "q_num_heads=2"), 0);

    // Site 2: FP32 RotaryEmbedding (different contrib op sharing the same workspace pool).
    constexpr int64_t BR = 2, HR = 2, SR = 7, DR = 12, RR = 8;
    int64_t           rot_shape[]{ BR, HR, SR, DR }, rot_strides[]{ HR * SR * DR, SR * DR, DR, 1 };
    int64_t           cache_shape[]{ BR, SR, RR / 2 }, cache_strides[]{ SR * (RR / 2), RR / 2, 1 };
    DLTensor          rot_inputs[]{ ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 4, rot_shape, rot_strides),
                                    ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 3, cache_shape, cache_strides),
                                    ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 3, cache_shape, cache_strides) };
    DLTensor          rot_output = ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 4, rot_shape, rot_strides);
    ASSERT_EQ(whole::RotaryEmbeddingPrepare(&owner.runtime, 2, rot_inputs, 3, &rot_output, 1,
                                            "num_heads=2;interleaved=1;rotary_embedding_dim=8"),
              0);

    // Site 3: GridSample (zero external workspace demand).
    int64_t  gs_x_shape[]{ 1, 1, 3, 2 }, gs_g_shape[]{ 1, 1, 2, 2 }, gs_y_shape[]{ 1, 1, 2, 2 };
    int64_t  gs_x_step[]{ 6, 6, 2, 1 }, gs_g_step[]{ 4, 4, 2, 1 }, gs_y_step[]{ 4, 4, 2, 1 };
    DLTensor gs_inputs[]{ ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 4, gs_x_shape, gs_x_step),
                          ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 4, gs_g_shape, gs_g_step) };
    DLTensor gs_output = ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 4, gs_y_shape, gs_y_step);
    ASSERT_EQ(whole::GridSamplePrepare(&owner.runtime, 3, gs_inputs, 2, &gs_output, 1,
                                       "align_corners=true;data_format=NHWC;mode=bilinear;padding_mode=zeros"),
              0);

    const auto & site0 = *static_cast<workspace::Site<attention::Context> *>(owner.slots[0]);
    const auto & site1 = *static_cast<workspace::Site<attention::Context> *>(owner.slots[1]);
    const auto & site2 = *static_cast<workspace::Site<rotary::Context> *>(owner.slots[2]);
    const auto & site3 = *static_cast<workspace::Site<grid::Context> *>(owner.slots[3]);

    // Each site owns metadata only (no per-site inline scratch).
    EXPECT_EQ(site0.header.allocation_bytes, sizeof(workspace::Site<attention::Context>));
    EXPECT_EQ(site1.header.allocation_bytes, sizeof(workspace::Site<attention::Context>));
    EXPECT_EQ(site2.header.allocation_bytes, sizeof(workspace::Site<rotary::Context>));
    EXPECT_EQ(site3.header.allocation_bytes, sizeof(workspace::Site<grid::Context>));
    EXPECT_FALSE(workspace::IsWorkspaceReady(site0));
    EXPECT_FALSE(workspace::IsWorkspaceReady(site2));
    EXPECT_TRUE(workspace::IsWorkspaceReady(site3));
    EXPECT_EQ(owner.managed_allocations, 0);

    // Bind once: allocates a single shared pool sized to workers * max(worker_bytes) + slack.
    ASSERT_EQ(whole::BindContribOperatorWorkspace(&owner.runtime, kWorkspaceId), 0);
    ASSERT_EQ(owner.managed_allocations, 1);
    ASSERT_EQ(owner.managed_blocks.count(kWorkspaceId), 1u);

    const size_t max_bytes =
        std::max({ site0.header.worker_bytes, site1.header.worker_bytes, site2.header.worker_bytes });
    const size_t sum_bytes = site0.header.worker_bytes + site1.header.worker_bytes + site2.header.worker_bytes;
    EXPECT_GT(site1.header.worker_bytes, site0.header.worker_bytes);
    EXPECT_GT(site2.header.worker_bytes, 0u);
    EXPECT_EQ(site3.header.worker_bytes, 0u);
    EXPECT_EQ(owner.managed_blocks.at(kWorkspaceId).bytes, size_t(workers) * max_bytes + workspace::kAlignment - 1);
    EXPECT_LT(owner.managed_blocks.at(kWorkspaceId).bytes, size_t(workers) * sum_bytes);

    // All workspace-using sites share the exact same aligned base and uniform stride.
    ASSERT_NE(site0.header.workspace_base, nullptr);
    EXPECT_EQ(site1.header.workspace_base, site0.header.workspace_base);
    EXPECT_EQ(site2.header.workspace_base, site0.header.workspace_base);
    EXPECT_EQ(site3.header.workspace_base, nullptr);
    EXPECT_EQ(site0.header.workspace_stride, max_bytes);
    EXPECT_EQ(site1.header.workspace_stride, max_bytes);
    EXPECT_EQ(site2.header.workspace_stride, max_bytes);
    EXPECT_EQ(site3.header.workspace_stride, 0u);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(site0.header.workspace_base) % workspace::kAlignment, 0u);
    EXPECT_TRUE(workspace::IsWorkspaceReady(site0));
    EXPECT_TRUE(workspace::IsWorkspaceReady(site1));
    EXPECT_TRUE(workspace::IsWorkspaceReady(site2));

    // Across heterogeneous ops, worker id uses the exact same base + id * stride
    // while seeing its own site's planned worker_bytes capacity.
    for (uint32_t id = 0; id < workers; ++id) {
        const auto v0 = workspace::Worker(site0, id);
        const auto v1 = workspace::Worker(site1, id);
        const auto v2 = workspace::Worker(site2, id);
        EXPECT_EQ(v0.data, v1.data);
        EXPECT_EQ(v0.data, v2.data);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(v0.data) % workspace::kAlignment, 0u);
        EXPECT_EQ(v0.size, site0.header.worker_bytes);
        EXPECT_EQ(v1.size, site1.header.worker_bytes);
        EXPECT_EQ(v2.size, site2.header.worker_bytes);
        if (id + 1 < workers) {
            const auto next = workspace::Worker(site1, id + 1);
            EXPECT_EQ(static_cast<uint8_t *>(next.data) - static_cast<uint8_t *>(v0.data), ptrdiff_t(max_bytes));
        }
    }

    // Execute Attention (site 0) and Rotary (site 2) without TCM to verify real
    // computation and per-worker slice isolation in the shared workspace.
    std::vector<float> qkv(B0 * H0 * S0 * D0), attn_out(qkv.size(), -999.f);
    for (size_t i = 0; i < qkv.size(); ++i) {
        qkv[i] = float(int(i % 19) - 9) * .05f;
    }
    attn0_inputs[0].data = attn0_inputs[1].data = attn0_inputs[2].data = qkv.data();
    attn0_view.data                                                    = attn_out.data();

    std::vector<float> rx(BR * HR * SR * DR), rcos(BR * SR * (RR / 2)), rsin(rcos.size()), ry(rx.size(), -999.f);
    for (size_t i = 0; i < rx.size(); ++i) {
        rx[i] = float(int(i % 29) - 14) * .125f;
    }
    for (size_t i = 0; i < rcos.size(); ++i) {
        rcos[i] = std::cos(float(i) * .03f);
        rsin[i] = std::sin(float(i) * .03f);
    }
    rot_inputs[0].data = rx.data();
    rot_inputs[1].data = rcos.data();
    rot_inputs[2].data = rsin.data();
    rot_output.data    = ry.data();

    spert::Stream stream(spert::default_backend(), workers);
    ASSERT_TRUE(stream.valid());
    ASSERT_TRUE(LaunchWorkers(stream, workers, [&](spert::Context * worker) {
        whole::AttentionForward(worker, owner.slots[0], attn0_inputs, 3, &attn0_view, 1);
        whole::RotaryEmbeddingForward(worker, owner.slots[2], rot_inputs, 3, &rot_output, 1);
    }));
    // Verify outputs were written and non-trivial (no NaN, no sentinel left).
    for (float v : attn_out) {
        ASSERT_TRUE(std::isfinite(v));
        EXPECT_NE(v, -999.f);
    }
    for (int64_t b = 0; b < BR; ++b) {
        for (int64_t h = 0; h < HR; ++h) {
            for (int64_t s = 0; s < SR; ++s) {
                const auto base = ((b * HR + h) * SR + s) * DR;
                for (int64_t p = 0; p < RR / 2; ++p) {
                    const float c = rcos[(b * SR + s) * (RR / 2) + p], t = rsin[(b * SR + s) * (RR / 2) + p];
                    EXPECT_FLOAT_EQ(ry[base + 2 * p], rx[base + 2 * p] * c - rx[base + 2 * p + 1] * t);
                    EXPECT_FLOAT_EQ(ry[base + 2 * p + 1], rx[base + 2 * p + 1] * c + rx[base + 2 * p] * t);
                }
                for (int64_t d = RR; d < DR; ++d) {
                    EXPECT_FLOAT_EQ(ry[base + d], rx[base + d]);
                }
            }
        }
    }
}

TEST(SharedContribWorkspace, PermuteExpandKeepsIndependentGeometryAfterRebind) {
    namespace expand      = whole::permute_expand_detail;
    constexpr auto  dtype = ::spacemit::core::dtype::kInt8;
    int64_t         src_shape[]{ 1, 2, 1, 2 }, dst_shape[]{ 1, 1, 2, 4 }, pitches[]{ 10, 10, 6, 1 };
    DLTensor        inputs[]{ ::spacemit::core::MakeTensor(nullptr, dtype, 4, src_shape),
                              ::spacemit::core::MakeTensor(nullptr, dtype, 0, nullptr) };
    auto            result = ::spacemit::core::MakeTensor(nullptr, dtype, 4, dst_shape);
    expand::Context plan{};
    ASSERT_EQ(expand::BindPlan(expand::Select(), inputs, 2, &result, 1, plan), nullptr);
    // Keep the dense state alive after the temporary selection expires and a
    // different row mapping is bound. Each launch must use its current fill.
    const auto dense = plan;
    result.strides   = pitches;
    ASSERT_EQ(expand::BindPlan(expand::Select(), inputs, 2, &result, 1, plan), nullptr);
    int8_t                 data[]{ 1, 2, 3, 4 }, fill = -5;
    std::array<int8_t, 10> output{};
    inputs[0].data = data;
    inputs[1].data = &fill;
    result.data    = output.data();
    spert::Stream stream(spert::default_backend(), 1);
    ASSERT_TRUE(stream.valid());
    const auto run = [&](const expand::Context & state) {
        return LaunchWorkers(stream, 1, [&](spert::Context *) { expand::Forward(state, inputs, 2, &result, 1, 0, 1); });
    };
    ASSERT_TRUE(run(plan));
    EXPECT_EQ(output, (std::array<int8_t, 10>{ 1, 3, -5, -5, 0, 0, 2, 4, -5, -5 }));
    result.strides = nullptr;
    fill           = 7;
    output.fill(0);
    ASSERT_TRUE(run(dense));
    EXPECT_EQ(output, (std::array<int8_t, 10>{ 1, 3, 7, 7, 2, 4, 7, 7, 0, 0 }));
}

TEST(SharedContribWorkspace, YoloDecodePlanSurvivesFailedBindAndMatchesSite) {
    namespace yolo   = whole::yolo_decode_detail;
    const auto dtype = Dtype<float>();
    int64_t    raw_shape[]{ 1, 2, 3 }, weight_shape[]{ 1, 1, 1, 1 }, offset_shape[]{ 1, 1, 1 };
    int64_t    scalar[]{ 1 }, scales[]{ 1, 2 }, output_shape[]{ 1, 3, 2 };
    using ::spacemit::core::MakeTensor;
    DLTensor      inputs[]{ MakeTensor(nullptr, dtype, 3, raw_shape),    MakeTensor(nullptr, dtype, 4, weight_shape),
                            MakeTensor(nullptr, dtype, 3, offset_shape), MakeTensor(nullptr, dtype, 3, offset_shape),
                            MakeTensor(nullptr, dtype, 1, scalar),       MakeTensor(nullptr, dtype, 2, scales) };
    auto          output = MakeTensor(nullptr, dtype, 3, output_shape);
    yolo::Context state{};
    ASSERT_EQ(yolo::BindPlan(yolo::Select(dtype, true), inputs, 6, &output, 1, state), nullptr);
    // A rejected NCW layout must leave the valid NWC plan ready for execution.
    ASSERT_NE(yolo::BindPlan(yolo::Select(dtype, false), inputs, 6, &output, 1, state), nullptr);
    Owner owner(2);
    ASSERT_EQ(whole::YoloDecodePrepare(&owner.runtime, 0, inputs, 6, &output, 1, "data_format=NWC"), 0);
    ASSERT_EQ(whole::BindContribOperatorWorkspace(&owner.runtime, 6000), 0);
    EXPECT_EQ(owner.managed_allocations, 0);

    float raw[]{ 5, 6, 0, 7, 8, 0 }, weight = 1, left = 1, right = 9, divisor = 2, scale[]{ 1, 2 };
    inputs[0].data = raw;
    inputs[1].data = &weight;
    inputs[2].data = &left;
    inputs[3].data = &right;
    inputs[4].data = &divisor;
    inputs[5].data = scale;
    std::array<float, 6> direct{}, through_site{};
    output.data   = direct.data();
    auto via_site = output;
    via_site.data = through_site.data();
    spert::Stream stream(spert::default_backend(), 2);
    ASSERT_TRUE(stream.valid());
    ASSERT_TRUE(LaunchWorkers(stream, 2, [&](spert::Context * worker) {
        yolo::Forward(state, inputs, 6, &output, 1, worker->program_id(0), 2, worker->shared_buffer());
        whole::YoloDecodeForward(worker, owner.slot, inputs, 6, &via_site, 1);
    }));
    // With one bin per side each projection is one. The unscaled endpoints are 0 and 10.
    EXPECT_EQ(direct, (std::array<float, 6>{ 5, 10, 10, 20, .5f, .5f }));
    EXPECT_EQ(through_site, direct);
}

TEST(SharedContribWorkspace, ZeroWorkspaceSitesSkipSharedAllocation) {
    Owner    owner(3, 1);
    int64_t  x_shape[]{ 1, 1, 3, 2 }, g_shape[]{ 1, 1, 2, 2 }, y_shape[]{ 1, 1, 2, 2 };
    int64_t  x_step[]{ 6, 6, 2, 1 }, g_step[]{ 4, 4, 2, 1 }, y_step[]{ 4, 4, 2, 1 };
    DLTensor inputs[]{ ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 4, x_shape, x_step),
                       ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 4, g_shape, g_step) };
    DLTensor output = ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 4, y_shape, y_step);
    ASSERT_EQ(whole::GridSamplePrepare(&owner.runtime, 0, inputs, 2, &output, 1,
                                       "align_corners=true;data_format=NHWC;mode=bilinear;padding_mode=zeros"),
              0);
    ASSERT_EQ(whole::BindContribOperatorWorkspace(&owner.runtime, 6000), 0);
    EXPECT_EQ(owner.managed_allocations, 0);
    EXPECT_TRUE(owner.managed_blocks.empty());
}

TEST(SharedContribWorkspace, BindValidatesIncompleteAllocationAndThreadErrors) {
    int64_t  shape[]{ 1, 1, 17, 8 }, strides[]{ 17 * 8, 17 * 8, 8, 1 };
    DLTensor view = ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 4, shape, strides);
    DLTensor inputs[]{ view, view, view };
    Owner    owner(2, 2);
    ASSERT_EQ(whole::AttentionPrepare(&owner.runtime, 0, inputs, 3, &view, 1, "q_num_heads=1"), 0);
    // Site 1 still null -> BindContribOperatorWorkspace rejects incomplete table.
    EXPECT_EQ(whole::BindContribOperatorWorkspace(&owner.runtime, 6000), -1);
    ASSERT_EQ(whole::AttentionPrepare(&owner.runtime, 1, inputs, 3, &view, 1, "q_num_heads=1"), 0);

    // Allocation failure returns -2 without binding sites.
    owner.fail_managed = true;
    EXPECT_EQ(whole::BindContribOperatorWorkspace(&owner.runtime, 6000), -2);
    const auto & site0 = *static_cast<workspace::Site<attention::Context> *>(owner.slots[0]);
    EXPECT_EQ(site0.header.workspace_base, nullptr);
    EXPECT_FALSE(workspace::IsWorkspaceReady(site0));

    // Mismatched runtime.num_threads vs prepared site workers is rejected.
    owner.fail_managed        = false;
    owner.runtime.num_threads = 4;
    EXPECT_EQ(whole::BindContribOperatorWorkspace(&owner.runtime, 6000), -1);
    owner.runtime.num_threads = 2;
    ASSERT_EQ(whole::BindContribOperatorWorkspace(&owner.runtime, 6000), 0);
    EXPECT_TRUE(workspace::IsWorkspaceReady(site0));
}

TEST(SharedContribWorkspace, UnboundSharedSiteFailsLoud_Full) {
    int64_t  shape[]{ 1, 1, 17, 8 }, strides[]{ 17 * 8, 17 * 8, 8, 1 };
    DLTensor view = ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 4, shape, strides);
    DLTensor inputs[]{ view, view, view };
    Owner    owner(2, 1);
    ASSERT_EQ(whole::AttentionPrepare(&owner.runtime, 0, inputs, 3, &view, 1, "q_num_heads=1"), 0);

    // Calling Forward before BindContribOperatorWorkspace must abort loudly.
    std::vector<float> data(17 * 8, 0.f), out(17 * 8, 0.f);
    inputs[0].data = inputs[1].data = inputs[2].data = data.data();
    view.data                                        = out.data();
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_DEATH(
        {
            spert::Stream stream(spert::default_backend(), 1);
            LaunchWorkers(stream, 2, [&](spert::Context * worker) {
                whole::AttentionForward(worker, owner.slots[0], inputs, 3, &view, 1);
            });
        },
        "shared workspace is not bound");
}

TEST(SharedContribWorkspace, UnifiedPreparePlansReturnConsistentContextAndWorkspace) {
    int64_t  shape[]{ 1, 2, 19, 16 }, strides[]{ 2 * 19 * 16, 19 * 16, 16, 1 };
    DLTensor view = ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 4, shape, strides);
    DLTensor attn_inputs[]{ view, view, view };
    workspace::Prepared<attention::Context> attn_plan{};
    ASSERT_EQ(attention::PreparePlan(attn_inputs, 3, &view, 1, "q_num_heads=2", false, 0, 128, true, &attn_plan),
              nullptr);
    EXPECT_GT(attn_plan.worker_bytes, 0u);
    EXPECT_EQ(attn_plan.worker_bytes % workspace::kAlignment, 0u);
    EXPECT_NE(attn_plan.context.kernels, nullptr);

    workspace::Prepared<attention::Context> attn_no_ws{};
    // The temporary selection expires before either plan is inspected.
    ASSERT_EQ(attention::BindPlan(attention::Select({ 2 }, view.dtype, 0, 128, false), attn_inputs, 3, &view, 1, false,
                                  &attn_no_ws),
              nullptr);
    EXPECT_EQ(attn_no_ws.context.kernels, attn_plan.context.kernels);
    EXPECT_EQ(attn_no_ws.context.attributes.heads, attn_plan.context.attributes.heads);
    EXPECT_EQ(attn_no_ws.worker_bytes, 0u);

    int64_t  cache_shape[]{ 1, 19, 8 }, cache_strides[]{ 19 * 8, 8, 1 };
    DLTensor cache = ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 3, cache_shape, cache_strides);
    DLTensor rot_inputs[]{ view, cache, cache };
    workspace::Prepared<rotary::Context> rot_plan{};
    ASSERT_EQ(rotary::PreparePlan(rot_inputs, 3, &view, 1, { 2, 1, 0 }, 0, 3, 0, &rot_plan), nullptr);
    EXPECT_NE(rot_plan.context.kernels, nullptr);
    EXPECT_GT(rot_plan.worker_bytes, 0u);
    workspace::Prepared<rotary::Context> rot_no_ws{};
    ASSERT_EQ(rotary::BindPlan(rotary::Select({ 2, 1, 0 }, view.dtype, 0), rot_inputs, 3, &view, 1, 0, 0, &rot_no_ws),
              nullptr);
    EXPECT_EQ(rot_no_ws.context.kernels, rot_plan.context.kernels);
    EXPECT_EQ(rot_no_ws.context.geometry.sequence, rot_plan.context.geometry.sequence);
    EXPECT_EQ(rot_no_ws.worker_bytes, 0u);
}

TEST(SharedAttentionWorkspace, EpcFlashAttentionSingleWorkerTcmIsolationAndRebind) {
    if (cinn::backends::NativeSpeKernelCapabilities() != 0) {
        const auto       info = spert::backend_info(spert::default_backend());
        SpineArchInfoDef arch_info{};
        SpineCoreInfo::GetSpineCoreArchInfo(arch_info, static_cast<SpineCoreArchID>(info.core_arch_id));
        if (!(arch_info.fields.core_ext_info.fields.ime & 2U) || info.vlen != 128) {
            GTEST_SKIP() << "Requires host x86_64 or K3 IME2 target";
        }
    }
    SpineArchInfoDef k3_info{};
    k3_info.fields.core_ext_info.fields.rvv = 1U;
    k3_info.fields.core_ext_info.fields.ime = 2U;
    k3_info.fields.vector_info              = 128U;
    const uint64_t k3_arch                  = k3_info.value;

    constexpr int64_t B = 1, H = 4, S = 288, Dq = 64, Dv = 72;
    constexpr int64_t kWorkers = 4;
    constexpr size_t  kTcmSize = 64 * 1024;
    int64_t           qshape[]{ B, H, S, Dq }, vshape[]{ B, H, S, Dv };
    DLTensor          qv = ::spacemit::core::MakeTensor(nullptr, Dtype<_Float16>(), 4, qshape);
    DLTensor          kv = qv;
    DLTensor          vv = ::spacemit::core::MakeTensor(nullptr, Dtype<_Float16>(), 4, vshape);
    DLTensor          yv = vv;
    DLTensor          inputs[]{ qv, kv, vv };

    workspace::Prepared<attention::Context> prepared{};
    ASSERT_EQ(attention::PreparePlan(inputs, 3, &yv, 1, "q_num_heads=4;qk_scale=0.125;v_scale=-0.5", false, k3_arch,
                                     1024, true, &prepared),
              nullptr);
    const auto flash_plan = attention::PlanFlash(prepared.context, kWorkers, kTcmSize);
    ASSERT_GT(flash_plan.br, 0);
    ASSERT_LE(flash_plan.bytes, kTcmSize);

    std::vector<_Float16> q_buf(B * H * S * Dq), k_buf(q_buf.size()), v_buf(B * H * S * Dv);
    for (size_t i = 0; i < q_buf.size(); ++i) {
        q_buf[i] = _Float16(float(int((i * 7 + i / 11) % 23) - 11) * .0625f);
        k_buf[i] = _Float16(float(int((i * 13 + i / 5) % 23) - 11) * .0625f);
    }
    for (size_t i = 0; i < v_buf.size(); ++i) {
        v_buf[i] = _Float16(float(int((i * 5 + i / 9) % 29) - 14) * .0625f);
    }
    std::vector<_Float16> y_buf(B * H * S * Dv + 2, _Float16(-99.f));
    std::vector<_Float16> y_buf2(B * H * S * Dv + 2, _Float16(-99.f));

    // Guarded TCM buffer (64 B canary before/after) + guarded external DDR buffer that MUST NOT be touched by Flash.
    std::vector<uint8_t> tcm_raw(kTcmSize + 256, 0xa5);
    auto * tcm_base = tcm_raw.data() + 64 + workspace::AlignPadding(reinterpret_cast<uintptr_t>(tcm_raw.data() + 64));
    std::vector<uint8_t> ext_raw(prepared.worker_bytes + 256, 0x5a);
    auto * ext_base = ext_raw.data() + 64 + workspace::AlignPadding(reinterpret_cast<uintptr_t>(ext_raw.data() + 64));

    inputs[0].data = q_buf.data();
    inputs[1].data = k_buf.data();
    inputs[2].data = v_buf.data();
    yv.data        = y_buf.data() + 1;

    spert::Stream stream(spert::default_backend(), 1);
    ASSERT_TRUE(stream.valid());
    // Invoke each EPC worker independently (zero sync, zero cross-worker memory sharing!).
    for (int64_t id = 0; id < kWorkers; ++id) {
        ASSERT_TRUE(LaunchWorkers(stream, 1, [&](spert::Context *) {
            attention::Forward(prepared.context, inputs, 3, &yv, 1, id, kWorkers, { tcm_base, kTcmSize },
                               { ext_base, prepared.worker_bytes });
        }));
        EXPECT_TRUE(std::all_of(tcm_base - 64, tcm_base, [](uint8_t b) { return b == 0xa5; }));
        EXPECT_TRUE(std::all_of(tcm_base + kTcmSize, tcm_base + kTcmSize + 64, [](uint8_t b) { return b == 0xa5; }));
        // Flash ran purely in TCM -> external DDR scratch remains 100% untouched!
        EXPECT_TRUE(std::all_of(ext_raw.begin(), ext_raw.end(), [](uint8_t b) { return b == 0x5a; }));
    }
    EXPECT_EQ(float(y_buf.front()), -99.f);
    EXPECT_EQ(float(y_buf.back()), -99.f);

    // Same shape with rebound output address and shrunk TCM (4 KiB -> safe fallback to external DDR!).
    yv.data = y_buf2.data() + 1;
    for (int64_t id = 0; id < kWorkers; ++id) {
        ASSERT_TRUE(LaunchWorkers(stream, 1, [&](spert::Context *) {
            attention::Forward(prepared.context, inputs, 3, &yv, 1, id, kWorkers, { tcm_base, 4 * 1024 },
                               { ext_base, prepared.worker_bytes });
        }));
    }
    EXPECT_EQ(float(y_buf2.front()), -99.f);
    EXPECT_EQ(float(y_buf2.back()), -99.f);

    // Flash output (TCM) and fallback Packed output (DDR) must match closely across all elements.
    for (size_t i = 0; i < B * H * S * Dv; ++i) {
        EXPECT_NEAR(float(y_buf[1 + i]), float(y_buf2[1 + i]), 0.002f) << "idx=" << i;
    }

    // Mixed per-worker TCM capacities in EPC Forward (0 B, 48 KiB Flash, 64 KiB Flash, 4 KiB fallback):
    // prove worker ownership is 100% disjoint and complete across every output element.
    {
        const size_t                       total_elems = static_cast<size_t>(B * H * S * Dv);
        constexpr uint16_t                 kSentinel   = 0x7eff;
        const std::array<size_t, kWorkers> tcm_sizes   = { 0, 48 * 1024, kTcmSize, 4 * 1024 };
        std::vector<int>                   write_count(total_elems, 0);
        std::vector<uint16_t>              combined(total_elems, kSentinel);
        for (int64_t id = 0; id < kWorkers; ++id) {
            std::vector<uint16_t> worker_out(total_elems, kSentinel);
            yv.data = worker_out.data();
            ASSERT_TRUE(LaunchWorkers(stream, 1, [&](spert::Context *) {
                attention::Forward(prepared.context, inputs, 3, &yv, 1, id, kWorkers,
                                   { tcm_sizes[id] ? tcm_base : nullptr, tcm_sizes[id] },
                                   { ext_base, prepared.worker_bytes });
            }));
            for (size_t i = 0; i < total_elems; ++i) {
                if (worker_out[i] != kSentinel) {
                    write_count[i] += 1;
                    combined[i] = worker_out[i];
                }
            }
        }
        for (size_t i = 0; i < total_elems; ++i) {
            ASSERT_EQ(write_count[i], 1) << "EPC mixed-TCM ownership violation at elem " << i;
            _Float16 got{};
            std::memcpy(&got, &combined[i], sizeof(_Float16));
            EXPECT_NEAR(float(got), float(y_buf2[1 + i]), 0.002f) << "mixed idx=" << i;
        }
    }

    // SwinAttention with two staged masks (+2048 scalar + reverse-row-stride -2048 mask) in EPC Flash mode!
    {
        constexpr int64_t     SwS = 289, SwD = 64, SwH = 2;
        int64_t               sw_shape[]{ 1, SwH, SwS, SwD };
        int64_t               m1_shape[]{ SwS, SwS }, m1_strides[]{ -SwS, 1 };
        std::vector<_Float16> sq(SwH * SwS * SwD), sk(sq.size()), sv(sq.size());
        for (size_t i = 0; i < sq.size(); ++i) {
            sq[i] = _Float16(float(int((i * 7 + i / 5) % 19) - 9) * .0625f);
            sk[i] = _Float16(float(int((i * 11 + i / 3) % 19) - 9) * .0625f);
            sv[i] = _Float16(float(int((i * 5 + i / 7) % 23) - 11) * .0625f);
        }
        _Float16              m0_scalar = _Float16(2048.f);
        std::vector<_Float16> m1_buf(SwS * SwS);
        for (int64_t q = 0; q < SwS; ++q) {
            for (int64_t k = 0; k < SwS; ++k) {
                m1_buf[q * SwS + k] = _Float16(-2048.f + float((q + k) % 3) * 0.5f);
            }
        }
        DLTensor sw_view = ::spacemit::core::MakeTensor(nullptr, Dtype<_Float16>(), 4, sw_shape);
        DLTensor sw_ins[]{
            sw_view,
            sw_view,
            sw_view,
            ::spacemit::core::MakeTensor(nullptr, Dtype<_Float16>(), 0, nullptr),
            ::spacemit::core::MakeTensor(nullptr, Dtype<_Float16>(), 2, m1_shape, m1_strides),
        };
        workspace::Prepared<attention::Context> sw_prep{};
        ASSERT_EQ(attention::PreparePlan(sw_ins, 5, &sw_view, 1, "q_num_heads=2;qk_scale=0.125", true, k3_arch, 1024,
                                         true, &sw_prep),
                  nullptr);
        ASSERT_GT(attention::PlanFlash(sw_prep.context, kWorkers, 48 * 1024).br, 0);

        std::vector<_Float16> sy_flash(sq.size(), _Float16(-99.f)), sy_packed(sq.size(), _Float16(-99.f));
        std::vector<uint8_t>  sw_ext(sw_prep.worker_bytes + 256, 0x5a);
        auto *                sw_ext_base =
            sw_ext.data() + 64 + workspace::AlignPadding(reinterpret_cast<uintptr_t>(sw_ext.data() + 64));
        sw_ins[0].data = sq.data();
        sw_ins[1].data = sk.data();
        sw_ins[2].data = sv.data();
        sw_ins[3].data = &m0_scalar;
        sw_ins[4].data = m1_buf.data() + (SwS - 1) * SwS;

        sw_view.data = sy_flash.data();
        for (int64_t id = 0; id < kWorkers; ++id) {
            ASSERT_TRUE(LaunchWorkers(stream, 1, [&](spert::Context *) {
                attention::Forward(sw_prep.context, sw_ins, 5, &sw_view, 1, id, kWorkers, { tcm_base, 48 * 1024 },
                                   { sw_ext_base, sw_prep.worker_bytes });
            }));
        }
        EXPECT_TRUE(std::all_of(sw_ext.begin(), sw_ext.end(), [](uint8_t b) { return b == 0x5a; }));

        sw_view.data = sy_packed.data();
        for (int64_t id = 0; id < kWorkers; ++id) {
            ASSERT_TRUE(LaunchWorkers(stream, 1, [&](spert::Context *) {
                attention::Forward(sw_prep.context, sw_ins, 5, &sw_view, 1, id, kWorkers, {},
                                   { sw_ext_base, sw_prep.worker_bytes });
            }));
        }
        for (size_t i = 0; i < sy_flash.size(); ++i) {
            EXPECT_NEAR(float(sy_flash[i]), float(sy_packed[i]), 0.002f) << "swin idx=" << i;
        }
    }
}

TEST(SharedContribWorkspace, PatchEmbedWholeOperatorPrepareBindAndForward) {
    using ::spacemit::core::MakeTensor;
    constexpr int64_t kN = 1, kIc = 3, kH = 8, kW = 8, kP = 4, kOc = 16;
    constexpr int64_t kMb = 8, kNb = 16, kKb = 8;
    constexpr int64_t kK  = kIc * kP * kP;
    constexpr int64_t kNc = (kOc + kNb - 1) / kNb;
    constexpr int64_t kKc = (kK + kKb - 1) / kKb;

    int64_t x_shape[]{ kN, kIc, kH, kW };
    int64_t w_shape[]{ kNc, kKc, kKb, kNb };
    int64_t oc_shape[]{ kOc };
    int64_t p_shape[]{ kKc * kKb };
    int64_t y_shape[]{ kN, 4, kOc };

    DLTensor meta_in[]{
        MakeTensor(nullptr, Dtype<float>(), 4, x_shape),
        MakeTensor(nullptr, Dtype<float>(), 4, w_shape),
        MakeTensor(nullptr, Dtype<float>(), 1, oc_shape),
        MakeTensor(nullptr, Dtype<float>(), 1, p_shape),
    };
    DLTensor meta_out = MakeTensor(nullptr, Dtype<float>(), 3, y_shape);

    const std::string ep_str      = std::to_string(EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    const std::string valid_attrs = "data_format=NCHW;epilogue=" + ep_str +
                                    ";has_residual=false;kb=8;logical_weight_shape=16,3,4,4;mb=8;"
                                    "merge_factors=;nb=16;norm_bias=;norm_scale=;out_dtype=undefined;output_format=NLC;"
                                    "perm_inner=true;precision=float";
    const std::string bad_prec_attrs = "data_format=NCHW;epilogue=" + ep_str +
                                       ";has_residual=false;kb=8;logical_weight_shape=16,3,4,4;mb=8;"
                                       "merge_factors=;nb=16;output_format=NLC;perm_inner=true;precision=int8";
    const std::string obsolete_lut_attrs = "data_format=NCHW;epilogue=" + ep_str +
                                           ";has_lut=false;has_residual=false;kb=8;logical_weight_shape=16,3,4,4;mb=8;"
                                           "merge_factors=;nb=16;output_format=NLC;perm_inner=true;precision=float";
    const std::string bad_norm_len_attrs =
        "data_format=NCHW;epilogue=" + ep_str +
        ";has_residual=false;kb=8;logical_weight_shape=16,3,4,4;mb=8;"
        "merge_factors=;nb=16;norm_bias=0.0;norm_scale=0.1,0.2;output_format=NLC;perm_inner=true;precision=float";

    Owner owner(2);
    // Reject unknown/obsolete attribute, mismatched precision, and mismatched norm_scale/norm_bias lengths.
    EXPECT_EQ(whole::PatchEmbedPrepare(&owner.runtime, 0, meta_in, 4, &meta_out, 1, "unknown=1"), -1);
    EXPECT_EQ(whole::PatchEmbedPrepare(&owner.runtime, 0, meta_in, 4, &meta_out, 1, bad_prec_attrs.c_str()), -1);
    EXPECT_EQ(whole::PatchEmbedPrepare(&owner.runtime, 0, meta_in, 4, &meta_out, 1, obsolete_lut_attrs.c_str()), -1);
    EXPECT_EQ(whole::PatchEmbedPrepare(&owner.runtime, 0, meta_in, 4, &meta_out, 1, bad_norm_len_attrs.c_str()), -1);

    ASSERT_EQ(whole::PatchEmbedPrepare(&owner.runtime, 0, meta_in, 4, &meta_out, 1, valid_attrs.c_str()), 0);
    ASSERT_EQ(whole::BindContribOperatorWorkspace(&owner.runtime, 6000), 0);

    std::vector<float> x(kN * kIc * kH * kW, 1.0f);
    std::vector<float> w(kNc * kKc * kNb * kKb, 0.0f);
    for (int64_t o = 0; o < kOc; ++o) {
        for (int64_t kk = 0; kk < kK; ++kk) {
            w[static_cast<size_t>((((o / kNb) * kKc + (kk / kKb)) * kKb + (kk % kKb)) * kNb + (o % kNb))] =
                0.25f * static_cast<float>(o + 1);
        }
    }
    std::vector<float> bias(kOc, 0.5f);
    std::vector<float> pad(kKc * kKb, 0.0f);
    std::vector<float> y(kN * 4 * kOc, -99.0f);

    DLTensor live_in[]{
        MakeTensor(x.data(), Dtype<float>(), 4, x_shape),
        MakeTensor(w.data(), Dtype<float>(), 4, w_shape),
        MakeTensor(bias.data(), Dtype<float>(), 1, oc_shape),
        MakeTensor(pad.data(), Dtype<float>(), 1, p_shape),
    };
    DLTensor live_out = MakeTensor(y.data(), Dtype<float>(), 3, y_shape);

    {
        spert::Stream stream(spert::default_backend(), 2);
        ASSERT_TRUE(stream.valid());
        ASSERT_TRUE(LaunchWorkers(stream, 2, [&](spert::Context * worker) {
            whole::PatchEmbedForward(worker, owner.slot, live_in, 4, &live_out, 1);
        }));
    }

    for (int64_t tok = 0; tok < 4; ++tok) {
        for (int64_t o = 0; o < kOc; ++o) {
            const float expected = static_cast<float>(kK) * 0.25f * static_cast<float>(o + 1) + 0.5f;
            EXPECT_NEAR(y[static_cast<size_t>(tok * kOc + o)], expected, 1e-4f) << "tok=" << tok << " o=" << o;
        }
    }

    // Reject num_threads == 0 during Prepare (prevents unbound zero-worker workspace UB).
    Owner zero_owner(0);
    EXPECT_EQ(whole::PatchEmbedPrepare(&zero_owner.runtime, 0, meta_in, 4, &meta_out, 1, valid_attrs.c_str()), -1);

    // 2-worker partition (64 tokens -> m_blocks=8, m_threads=2, n_threads=1) succeeds on Grid(2)
    // and fails fast on a smaller live Grid(1) rather than leaving tokens 32..63 unwritten.
    {
        constexpr int64_t kH2 = 32, kW2 = 32, kOc2 = 48, kTok2 = (kH2 / kP) * (kW2 / kP);
        constexpr int64_t kNc2 = (kOc2 + kNb - 1) / kNb;
        int64_t           x2_shape[]{ kN, kIc, kH2, kW2 };
        int64_t           w2_shape[]{ kNc2, kKc, kKb, kNb };
        int64_t           oc2_shape[]{ kOc2 };
        int64_t           y2_shape[]{ kN, kTok2, kOc2 };

        DLTensor meta_in2[]{
            MakeTensor(nullptr, Dtype<float>(), 4, x2_shape),
            MakeTensor(nullptr, Dtype<float>(), 4, w2_shape),
            MakeTensor(nullptr, Dtype<float>(), 1, oc2_shape),
            MakeTensor(nullptr, Dtype<float>(), 1, p_shape),
        };
        DLTensor          meta_out2 = MakeTensor(nullptr, Dtype<float>(), 3, y2_shape);
        const std::string attrs2 =
            "data_format=NCHW;epilogue=" + ep_str +
            ";has_residual=false;kb=8;logical_weight_shape=48,3,4,4;mb=8;"
            "merge_factors=;nb=16;out_dtype=undefined;output_format=NLC;perm_inner=true;precision=float";

        Owner owner2(2);
        ASSERT_EQ(whole::PatchEmbedPrepare(&owner2.runtime, 0, meta_in2, 4, &meta_out2, 1, attrs2.c_str()), 0);
        ASSERT_EQ(whole::BindContribOperatorWorkspace(&owner2.runtime, 6000), 0);

        std::vector<float> x2(kN * kIc * kH2 * kW2, 1.0f);
        std::vector<float> w2(kNc2 * kKc * kNb * kKb, 1.0f);
        std::vector<float> b2(kOc2, 0.0f);
        std::vector<float> y2(kN * kTok2 * kOc2, -99.0f);
        DLTensor           live_in2[]{
            MakeTensor(x2.data(), Dtype<float>(), 4, x2_shape),
            MakeTensor(w2.data(), Dtype<float>(), 4, w2_shape),
            MakeTensor(b2.data(), Dtype<float>(), 1, oc2_shape),
            MakeTensor(pad.data(), Dtype<float>(), 1, p_shape),
        };
        DLTensor live_out2 = MakeTensor(y2.data(), Dtype<float>(), 3, y2_shape);

        {
            spert::Stream stream2(spert::default_backend(), 2);
            ASSERT_TRUE(stream2.valid());
            ASSERT_TRUE(LaunchWorkers(stream2, 2, [&](spert::Context * worker) {
                whole::PatchEmbedForward(worker, owner2.slot, live_in2, 4, &live_out2, 1);
            }));
        }
        for (float v : y2) {
            EXPECT_NEAR(v, static_cast<float>(kK), 1e-4f);
        }

        GTEST_FLAG_SET(death_test_style, "threadsafe");
        EXPECT_DEATH(
            {
                spert::Stream s1(spert::default_backend(), 1);
                LaunchWorkers(s1, 1, [&](spert::Context * worker) {
                    whole::PatchEmbedForward(worker, owner2.slot, live_in2, 4, &live_out2, 1);
                });
            },
            "smaller than prepared partition");
    }

    // UINT8 NHWC input with per-channel norm_scale/norm_bias attributes through PatchEmbedPrepare + Forward.
    {
        int64_t  u8_shape[]{ kN, kH, kW, kIc };
        int64_t  u8_w_shape[]{ 1, kNc, kKc, kKb, kNb };
        DLTensor u8_meta_in[]{
            MakeTensor(nullptr, ::spacemit::core::dtype::kUInt8, 4, u8_shape),
            MakeTensor(nullptr, Dtype<float>(), 5, u8_w_shape),
            MakeTensor(nullptr, Dtype<float>(), 1, oc_shape),
            MakeTensor(nullptr, Dtype<float>(), 1, p_shape),
        };
        const std::string u8_attrs = "data_format=NHWC;epilogue=" + ep_str +
                                     ";has_residual=false;kb=8;logical_weight_shape=16,3,4,4;mb=8;"
                                     "merge_factors=;nb=16;norm_bias=-1.0,-0.5,0.25;norm_scale=0.0625,0.125,0.25;"
                                     "out_dtype=undefined;output_format=NLC;perm_inner=true;precision=float";
        Owner u8_owner(2);
        ASSERT_EQ(whole::PatchEmbedPrepare(&u8_owner.runtime, 0, u8_meta_in, 4, &meta_out, 1, u8_attrs.c_str()), 0);
        ASSERT_EQ(whole::BindContribOperatorWorkspace(&u8_owner.runtime, 6001), 0);

        std::vector<uint8_t> x_u8(kN * kH * kW * kIc);
        for (size_t i = 0; i < x_u8.size(); ++i) {
            x_u8[i] = static_cast<uint8_t>((i % 3 == 0) ? 32 : (i % 3 == 1 ? 12 : 4));
        }
        // Per-channel normalized values: ch0: 32*0.0625 - 1 = 1.0, ch1: 12*0.125 - 0.5 = 1.0, ch2: 4*0.25 + 0.25 = 1.25.
        // Sum over 4*4 patch: 16 * (1.0 + 1.0 + 1.25) = 52.0.
        std::vector<float> y_u8(kN * 4 * kOc, -99.0f);
        DLTensor           u8_live_in[]{
            MakeTensor(x_u8.data(), ::spacemit::core::dtype::kUInt8, 4, u8_shape),
            MakeTensor(w.data(), Dtype<float>(), 5, u8_w_shape),
            MakeTensor(bias.data(), Dtype<float>(), 1, oc_shape),
            MakeTensor(pad.data(), Dtype<float>(), 1, p_shape),
        };
        DLTensor u8_live_out = MakeTensor(y_u8.data(), Dtype<float>(), 3, y_shape);

        spert::Stream stream_u8(spert::default_backend(), 2);
        ASSERT_TRUE(stream_u8.valid());
        ASSERT_TRUE(LaunchWorkers(stream_u8, 2, [&](spert::Context * worker) {
            whole::PatchEmbedForward(worker, u8_owner.slot, u8_live_in, 4, &u8_live_out, 1);
        }));
        for (int64_t tok = 0; tok < 4; ++tok) {
            for (int64_t o = 0; o < kOc; ++o) {
                const float expected = 52.0f * 0.25f * static_cast<float>(o + 1) + 0.5f;
                EXPECT_NEAR(y_u8[static_cast<size_t>(tok * kOc + o)], expected, 1e-4f)
                    << "u8 tok=" << tok << " o=" << o;
            }
        }
    }
}

}  // namespace
