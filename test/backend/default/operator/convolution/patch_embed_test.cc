// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_manager.h"
#include "contrib_ops/patch_embed.h"
#include "core/core.h"
#include "operator_test_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/patch_embed_utils.h"
#include "pir_item_fixture.h"
#include "spe_kernel_ext.h"
#include "spert_arch_info.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace spacemit::test {
namespace {

// Decode a linear token index within an image into patch-grid coordinates (gy, gx)
// matching the recursive merge_factors = [fh0, fw0, fh1, fw1, ...] order.
std::pair<int64_t, int64_t> DecodeTokenGrid(int64_t                      token_in_img,
                                            int64_t                      gh,
                                            int64_t                      gw,
                                            const std::vector<int64_t> & merge_factors) {
    if (merge_factors.empty()) {
        return { token_in_img / gw, token_in_img % gw };
    }
    const size_t depth = merge_factors.size() / 2;
    int64_t      mh    = 1;
    int64_t      mw    = 1;
    for (size_t i = 0; i < depth; ++i) {
        mh *= merge_factors[2 * i];
        mw *= merge_factors[2 * i + 1];
    }
    const int64_t block_size = mh * mw;
    const int64_t gw_outer   = gw / mw;
    const int64_t outer_idx  = token_in_img / block_size;
    int64_t       rem        = token_in_img % block_size;
    int64_t       gy         = (outer_idx / gw_outer) * mh;
    int64_t       gx         = (outer_idx % gw_outer) * mw;
    int64_t       rem_h      = mh;
    int64_t       rem_w      = mw;
    for (size_t i = 0; i < depth; ++i) {
        const int64_t fh = merge_factors[2 * i];
        const int64_t fw = merge_factors[2 * i + 1];
        rem_h /= fh;
        rem_w /= fw;
        const int64_t cell = rem_h * rem_w;
        const int64_t sub  = rem / cell;
        rem %= cell;
        gy += (sub / fw) * rem_h;
        gx += (sub % fw) * rem_w;
    }
    (void) gh;
    return { gy, gx };
}

// Independent FP64 reference oracle directly from raw image values, OIHW/OITHW
// weights, optional LUT, bias, and optional residual.
std::vector<double> ReferencePatchEmbed(const std::vector<double> &  x,
                                        int64_t                      n,
                                        int64_t                      h,
                                        int64_t                      w,
                                        int64_t                      ic,
                                        bool                         nhwc,
                                        const std::vector<double> &  weight_oihw,
                                        int64_t                      oc,
                                        int64_t                      ph,
                                        int64_t                      pw,
                                        const std::vector<double> &  bias,
                                        const std::vector<int64_t> & merge_factors = {},
                                        const std::vector<double> &  residual      = {}) {
    const int64_t       gh               = h / ph;
    const int64_t       gw               = w / pw;
    const int64_t       tokens_per_image = gh * gw;
    const int64_t       total_tokens     = n * tokens_per_image;
    std::vector<double> out(static_cast<size_t>(total_tokens * oc), 0.0);

    for (int64_t b = 0; b < n; ++b) {
        for (int64_t t = 0; t < tokens_per_image; ++t) {
            const auto [gy, gx] = DecodeTokenGrid(t, gh, gw, merge_factors);
            const int64_t m     = b * tokens_per_image + t;
            for (int64_t o = 0; o < oc; ++o) {
                double acc = bias.empty() ? 0.0 : bias[static_cast<size_t>(o)];
                for (int64_t c = 0; c < ic; ++c) {
                    for (int64_t kh = 0; kh < ph; ++kh) {
                        for (int64_t kw = 0; kw < pw; ++kw) {
                            const int64_t ih    = gy * ph + kh;
                            const int64_t iw    = gx * pw + kw;
                            const size_t  x_idx = nhwc ? static_cast<size_t>((((b * h + ih) * w + iw) * ic) + c) :
                                                         static_cast<size_t>((((b * ic + c) * h + ih) * w) + iw);
                            const size_t  w_idx = static_cast<size_t>((((o * ic + c) * ph + kh) * pw) + kw);
                            acc += x[x_idx] * weight_oihw[w_idx];
                        }
                    }
                }
                const size_t out_idx = static_cast<size_t>(m * oc + o);
                if (!residual.empty()) {
                    acc += residual[out_idx];
                }
                out[out_idx] = acc;
            }
        }
    }
    return out;
}

std::vector<double> DeterministicU8(size_t count, uint32_t seed) {
    std::vector<double> vals(count);
    for (size_t i = 0; i < count; ++i) {
        vals[i] = static_cast<double>((i * 37U + seed * 17U) % 256U);
    }
    return vals;
}

std::vector<double> DeterministicFloat(size_t count, double scale, int offset) {
    std::vector<double> vals(count);
    for (size_t i = 0; i < count; ++i) {
        const int centered = static_cast<int>((i * 13U + static_cast<size_t>(offset)) % 23U) - 11;
        vals[i]            = static_cast<double>(centered) * scale;
    }
    return vals;
}

// Guarded non-compact pitched tensor for contract verification.
struct PitchedTensor {
    static constexpr size_t  kGuard  = 64;
    static constexpr uint8_t kPoison = 0xA5;

    DType                dtype;
    Dims                 shape;
    Dims                 elem_strides;
    std::vector<uint8_t> storage;
    std::vector<bool>    logical;
    DLTensor             view{};

    PitchedTensor(DType dt, Dims dims, int64_t gap) : dtype(dt), shape(std::move(dims)) {
        const int64_t bytes = core::DTypeBytes(dtype);
        elem_strides.resize(shape.size());
        int64_t span_elems = 1;
        for (size_t axis = shape.size(); axis-- > 0;) {
            elem_strides[axis] = axis + 1 == shape.size() ? 1 : span_elems + gap + static_cast<int64_t>(axis);
            span_elems += (shape[axis] - 1) * elem_strides[axis];
        }
        const size_t span_bytes = static_cast<size_t>(span_elems * bytes);
        storage.assign(kGuard + span_bytes + kGuard, kPoison);
        logical.assign(span_bytes, false);
        const int64_t total = core::ShapeSize(shape);
        for (int64_t i = 0; i < total; ++i) {
            const int64_t off = ByteOffset(i);
            for (int64_t b = 0; b < bytes; ++b) {
                logical[static_cast<size_t>(off + b)] = true;
            }
        }
        view = core::MakeTensor(storage.data() + kGuard, dtype, shape.size(), shape.data(), elem_strides.data());
    }

    int64_t ByteOffset(int64_t linear) const {
        const int64_t bytes = core::DTypeBytes(dtype);
        int64_t       off   = 0;
        for (size_t axis = shape.size(); axis-- > 0;) {
            off += (linear % shape[axis]) * elem_strides[axis] * bytes;
            linear /= shape[axis];
        }
        return off;
    }

    void Fill(const std::vector<double> & values) {
        const int64_t total = core::ShapeSize(shape);
        ASSERT_EQ(static_cast<int64_t>(values.size()), total);
        uint8_t * base = storage.data() + kGuard;
        for (int64_t i = 0; i < total; ++i) {
            const int64_t off = ByteOffset(i);
            if (dtype == core::dtype::kFloat32) {
                const float v = static_cast<float>(values[static_cast<size_t>(i)]);
                std::memcpy(base + off, &v, sizeof(v));
            } else if (dtype == core::dtype::kFloat16) {
                const _spe_fp16_ v = static_cast<_spe_fp16_>(static_cast<float>(values[static_cast<size_t>(i)]));
                std::memcpy(base + off, &v, sizeof(v));
            } else if (dtype == core::dtype::kUInt8) {
                base[off] = static_cast<uint8_t>(values[static_cast<size_t>(i)]);
            } else if (dtype == core::dtype::kInt8) {
                const int8_t v = static_cast<int8_t>(values[static_cast<size_t>(i)]);
                std::memcpy(base + off, &v, sizeof(v));
            } else {
                FAIL() << "unsupported dtype in PitchedTensor::Fill";
            }
        }
    }

    std::vector<double> ReadLogical() const {
        const int64_t       total = core::ShapeSize(shape);
        std::vector<double> out(static_cast<size_t>(total));
        const uint8_t *     base = storage.data() + kGuard;
        for (int64_t i = 0; i < total; ++i) {
            const int64_t off = ByteOffset(i);
            if (dtype == core::dtype::kFloat32) {
                float v;
                std::memcpy(&v, base + off, sizeof(v));
                out[static_cast<size_t>(i)] = v;
            } else if (dtype == core::dtype::kFloat16) {
                _spe_fp16_ v;
                std::memcpy(&v, base + off, sizeof(v));
                out[static_cast<size_t>(i)] = static_cast<float>(v);
            } else if (dtype == core::dtype::kInt8) {
                int8_t v;
                std::memcpy(&v, base + off, sizeof(v));
                out[static_cast<size_t>(i)] = static_cast<double>(v);
            } else {
                out[static_cast<size_t>(i)] = base[off];
            }
        }
        return out;
    }

    void ExpectGuardsIntact() const {
        for (size_t i = 0; i < storage.size(); ++i) {
            if (i < kGuard || i - kGuard >= logical.size() || !logical[i - kGuard]) {
                ASSERT_EQ(storage[i], kPoison) << "corrupted guard/gap byte at " << i;
            }
        }
    }
};

}  // namespace

TEST(OperatorPatchEmbed, MiniCpmDynamicU8ZOrderSequenceAndRejectsInvalidShape) {
    using namespace core::dtype;
    constexpr int64_t kOc    = 37;  // exercises oc % nb != 0 tail bias
    const auto        w_vals = DeterministicFloat(static_cast<size_t>(kOc * 3 * 14 * 14), 0.015, 3);
    const auto        b_vals = DeterministicFloat(static_cast<size_t>(kOc), 0.05, 1);

    auto make_graph = [&]() -> std::pair<std::unique_ptr<framework::SpineGraph>, TensorMap> {
        GraphBuilder b("minicpm_dynamic");
        TensorMap    init;

        b.AddInput("x", { 1, core::kSpineDynamicDim, core::kSpineDynamicDim, 3 }, kUInt8);
        AddInitializer(b, init, "sub_c", kFloat16, {}, { 127.5 });
        AddInitializer(b, init, "div_c", kFloat16, {}, { 127.5 });
        AddInitializer(b, init, "w4d", kFloat16, { kOc, 3, 14, 14 }, w_vals);
        AddInitializer(b, init, "bias", kFloat16, { kOc }, b_vals);
        AddInitializer(b, init, "s0", kInt64, { 4 }, { -1, 56, 0, 3 });
        AddInitializer(b, init, "s1", kInt64, { 7 }, { 0, 4, 14, -1, 4, 14, 3 });
        AddInitializer(b, init, "s2", kInt64, { 6 }, { -1, 2, 2, 2, 2, 588 });
        AddInitializer(b, init, "s3", kInt64, { 2 }, { -1, 588 });
        AddInitializer(b, init, "ws", kInt64, { 2 }, { kOc, 588 });

        b.AddTensor("xf", { 1, -1, -1, 3 }, kFloat16);
        b.AddTensor("xs", { 1, -1, -1, 3 }, kFloat16);
        b.AddTensor("xd", { 1, -1, -1, 3 }, kFloat16);
        b.AddTensor("r0", { -1, 56, -1, 3 }, kFloat16);
        b.AddTensor("r1", { -1, 4, 14, -1, 4, 14, 3 }, kFloat16);
        b.AddTensor("t1", { -1, -1, 4, 4, 3, 14, 14 }, kFloat16);
        b.AddTensor("r2", { -1, 2, 2, 2, 2, 588 }, kFloat16);
        b.AddTensor("t2", { -1, 2, 2, 2, 2, 588 }, kFloat16);
        b.AddTensor("r3", { -1, 588 }, kFloat16);
        b.AddTensor("w2d", { kOc, 588 }, kFloat16);
        b.AddOutput("y", { -1, kOc }, kFloat16);

        b.AddNode("cast", "Cast", { "x" }, { "xf" })
            .AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16));
        b.AddNode("sub", "Sub", { "xf", "sub_c" }, { "xs" });
        b.AddNode("div", "Div", { "xs", "div_c" }, { "xd" });
        b.AddNode("rs0", "Reshape", { "xd", "s0" }, { "r0" });
        b.AddNode("rs1", "Reshape", { "r0", "s1" }, { "r1" });
        b.AddNode("tr1", "Transpose", { "r1" }, { "t1" }).AddAttribute("perm", Dims{ 0, 3, 1, 4, 6, 2, 5 });
        b.AddNode("rs2", "Reshape", { "t1", "s2" }, { "r2" });
        b.AddNode("tr2", "Transpose", { "r2" }, { "t2" }).AddAttribute("perm", Dims{ 0, 1, 3, 2, 4, 5 });
        b.AddNode("rs3", "Reshape", { "t2", "s3" }, { "r3" });
        b.AddNode("wrs", "Reshape", { "w4d", "ws" }, { "w2d" });
        b.AddNode("gemm", "Gemm", { "r3", "w2d", "bias" }, { "y" }).AddAttribute("transB", 1);
        return { b.Build(), std::move(init) };
    };

    auto [graph1, init] = make_graph();
    const std::vector<std::pair<int64_t, int64_t>> shapes{
        { 56,  56  },
        { 112, 56  },
        { 56,  112 },
        { 56,  56  },
    };
    std::vector<TensorMap>           batches;
    std::vector<std::vector<double>> refs;
    std::vector<Dims>                out_shapes;
    for (size_t s = 0; s < shapes.size(); ++s) {
        const auto [h, w] = shapes[s];
        const auto u8     = DeterministicU8(static_cast<size_t>(h * w * 3), static_cast<uint32_t>(s + 1));
        batches.push_back({
            { "x", MakeTensor(kUInt8, { 1, h, w, 3 }, u8) }
        });

        std::vector<double> norm(u8.size());
        for (size_t i = 0; i < u8.size(); ++i) {
            norm[i] = static_cast<double>(
                static_cast<float>(static_cast<_spe_fp16_>(static_cast<float>((u8[i] - 127.5) / 127.5))));
        }
        const auto w_q = Values(init.at("w4d"));
        const auto b_q = Values(init.at("bias"));
        refs.push_back(ReferencePatchEmbed(norm, 1, h, w, 3, /*nhwc=*/true, w_q, kOc, 14, 14, b_q, { 2, 2, 2, 2 }));
        out_shapes.push_back({ (h / 14) * (w / 14), kOc });
    }

    const auto results = RunGraphSequence(std::move(graph1), batches, init, /*workers=*/4, "patch_embed_mmt4d");
    ASSERT_EQ(results.size(), shapes.size());
    for (size_t s = 0; s < shapes.size(); ++s) {
        ExpectTensorNear(results[s].at("y"), kFloat16, out_shapes[s], refs[s], /*atol=*/3e-2, /*rtol=*/1e-2);
    }

    // Invalid dynamic shape not divisible by patch_size * merge_factors (50 % 56 != 0) must throw.
    auto [graph2, init2] = make_graph();
    const TensorMap bad{
        { "x", MakeTensor(kUInt8, { 1, 50, 56, 3 }, DeterministicU8(50 * 56 * 3, 9)) }
    };
    EXPECT_THROW(RunGraph(std::move(graph2), bad, init2, /*workers=*/2), std::exception);
}

TEST(OperatorPatchEmbed, QwenU8TemporalRepeatWithFusedResidual) {
    using namespace core::dtype;
    constexpr int64_t kH = 32, kW = 64, kOc = 35, kL = (kH / 16) * (kW / 16);
    GraphBuilder      b("qwen_residual");
    TensorMap         init;

    b.AddInput("x", { 1, kH, kW, 3 }, kUInt8);
    b.AddInput("pos", { kL, kOc }, kFloat16);
    AddInitializer(b, init, "sub_c", kFloat16, {}, { 127.5 });
    AddInitializer(b, init, "div_c", kFloat16, {}, { 127.5 });

    // Distinct weights in t=0 and t=1 slices so temporal folding is verified.
    const auto          w5d = DeterministicFloat(static_cast<size_t>(kOc * 3 * 2 * 16 * 16), 0.01, 5);
    std::vector<double> w_folded(static_cast<size_t>(kOc * 3 * 16 * 16), 0.0);
    for (int64_t o = 0; o < kOc; ++o) {
        for (int64_t c = 0; c < 3; ++c) {
            for (int64_t a = 0; a < 256; ++a) {
                const float w0 = static_cast<float>(static_cast<_spe_fp16_>(
                    static_cast<float>(w5d[static_cast<size_t>((((o * 3 + c) * 2 + 0) * 256) + a)])));
                const float w1 = static_cast<float>(static_cast<_spe_fp16_>(
                    static_cast<float>(w5d[static_cast<size_t>((((o * 3 + c) * 2 + 1) * 256) + a)])));
                w_folded[static_cast<size_t>((o * 3 + c) * 256 + a)] =
                    static_cast<float>(static_cast<_spe_fp16_>(w0 + w1));
            }
        }
    }
    const auto b_vals = DeterministicFloat(static_cast<size_t>(kOc), 0.03, 7);
    AddInitializer(b, init, "w2d", kFloat16, { kOc, 1536 }, w5d);
    AddInitializer(b, init, "bias", kFloat16, { kOc }, b_vals);
    AddInitializer(b, init, "s0", kInt64, { 4 }, { -1, 32, 0, 3 });
    AddInitializer(b, init, "s1", kInt64, { 7 }, { 0, 2, 16, -1, 2, 16, 3 });
    AddInitializer(b, init, "s2", kInt64, { 2 }, { -1, 256 });
    AddInitializer(b, init, "s3", kInt64, { 2 }, { -1, 1536 });

    b.AddTensor("xf", { 1, kH, kW, 3 }, kFloat16);
    b.AddTensor("xs", { 1, kH, kW, 3 }, kFloat16);
    b.AddTensor("xd", { 1, kH, kW, 3 }, kFloat16);
    b.AddTensor("r0", { 1, 32, kW, 3 }, kFloat16);
    b.AddTensor("r1", { 1, 2, 16, 2, 2, 16, 3 }, kFloat16);
    b.AddTensor("t1", { 1, 2, 2, 2, 3, 16, 16 }, kFloat16);
    b.AddTensor("r2", { 24, 256 }, kFloat16);
    b.AddTensor("cat", { 24, 512 }, kFloat16);
    b.AddTensor("r3", { kL, 1536 }, kFloat16);
    b.AddTensor("mm", { kL, kOc }, kFloat16);
    b.AddOutput("y", { kL, kOc }, kFloat16);

    b.AddNode("cast", "Cast", { "x" }, { "xf" }).AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16));
    b.AddNode("sub", "Sub", { "xf", "sub_c" }, { "xs" });
    b.AddNode("div", "Div", { "xs", "div_c" }, { "xd" });
    b.AddNode("rs0", "Reshape", { "xd", "s0" }, { "r0" });
    b.AddNode("rs1", "Reshape", { "r0", "s1" }, { "r1" });
    b.AddNode("tr1", "Transpose", { "r1" }, { "t1" }).AddAttribute("perm", Dims{ 0, 3, 1, 4, 6, 2, 5 });
    b.AddNode("rs2", "Reshape", { "t1", "s2" }, { "r2" });
    b.AddNode("cat_t", "Concat", { "r2", "r2" }, { "cat" }).AddAttribute("axis", 1);
    b.AddNode("rs3", "Reshape", { "cat", "s3" }, { "r3" });
    b.AddNode("gemm", "Gemm", { "r3", "w2d", "bias" }, { "mm" }).AddAttribute("transB", 1);
    b.AddNode("add_pos", "Add", { "mm", "pos" }, { "y" });

    const auto u8  = DeterministicU8(static_cast<size_t>(kH * kW * 3), 4);
    const auto pos = DeterministicFloat(static_cast<size_t>(kL * kOc), 0.1, 2);
    TensorMap  frame{
         { "x",   MakeTensor(kUInt8,   { 1, kH, kW, 3 }, u8)  },
         { "pos", MakeTensor(kFloat16, { kL, kOc },      pos) },
    };
    const auto result = RunGraph(b.Build(), frame, init, /*workers=*/4, "patch_embed_mmt4d_with_binary");

    // Compute reference directly from the UNFOLDED repeated-input MatMul
    // (sum_t x * w_t in FP16 input / FP32 accum) to prove true fusion equivalence.
    std::vector<double> norm(u8.size());
    for (size_t i = 0; i < u8.size(); ++i) {
        const float uf = static_cast<float>(static_cast<_spe_fp16_>(static_cast<float>(u8[i])));
        const float s  = static_cast<float>(static_cast<_spe_fp16_>(uf - 127.5f));
        norm[i]        = static_cast<double>(static_cast<float>(static_cast<_spe_fp16_>(s / 127.5f)));
    }
    const auto          w_q   = Values(init.at("w2d"));
    const auto          b_q   = Values(init.at("bias"));
    const auto          pos_q = Values(frame.at("pos"));
    std::vector<double> ref(static_cast<size_t>(kL * kOc), 0.0);
    for (int64_t t_idx = 0; t_idx < kL; ++t_idx) {
        const auto [gy, gx] = DecodeTokenGrid(t_idx, kH / 16, kW / 16, { 2, 2 });
        for (int64_t o = 0; o < kOc; ++o) {
            double acc = b_q[static_cast<size_t>(o)];
            for (int64_t c = 0; c < 3; ++c) {
                for (int64_t trep = 0; trep < 2; ++trep) {
                    for (int64_t kh = 0; kh < 16; ++kh) {
                        for (int64_t kw = 0; kw < 16; ++kw) {
                            const size_t x_idx = static_cast<size_t>(((gy * 16 + kh) * kW + (gx * 16 + kw)) * 3 + c);
                            const size_t w_idx = static_cast<size_t>(o * 1536 + ((c * 2 + trep) * 16 + kh) * 16 + kw);
                            acc += norm[x_idx] * w_q[w_idx];
                        }
                    }
                }
            }
            ref[static_cast<size_t>(t_idx * kOc + o)] = acc + pos_q[static_cast<size_t>(t_idx * kOc + o)];
        }
    }
    ExpectTensorNear(result.at("y"), kFloat16, { kL, kOc }, ref, /*atol=*/5e-2, /*rtol=*/1e-2);
}

TEST(OperatorPatchEmbed, PerChannelRgbNormFp16AndFp32) {
    using namespace core::dtype;
    constexpr int64_t kH = 16, kW = 32, kOc = 20;
    for (DType dtype : { kFloat32, kFloat16 }) {
        SCOPED_TRACE(core::DTypeName(dtype));
        GraphBuilder b("per_channel_lut");
        TensorMap    init;
        b.AddInput("x", { 1, kH, kW, 3 }, kUInt8);
        AddInitializer(b, init, "mean", dtype, { 1, 1, 1, 3 }, { 123.675, 116.28, 103.53 });
        AddInitializer(b, init, "inv_std", dtype, { 1, 1, 1, 3 }, { 1.0 / 58.395, 1.0 / 57.12, 1.0 / 57.375 });
        const auto w_vals = DeterministicFloat(static_cast<size_t>(kOc * 3 * 8 * 8), 0.02, 11);
        const auto b_vals = DeterministicFloat(static_cast<size_t>(kOc), 0.04, 5);
        AddInitializer(b, init, "w", dtype, { kOc, 3, 8, 8 }, w_vals);
        AddInitializer(b, init, "bias", dtype, { kOc }, b_vals);
        AddInitializer(b, init, "rshape", kInt64, { 3 }, { 1, 8, kOc });

        b.AddTensor("xf", { 1, kH, kW, 3 }, dtype);
        b.AddTensor("xs", { 1, kH, kW, 3 }, dtype);
        b.AddTensor("xm", { 1, kH, kW, 3 }, dtype);
        b.AddTensor("cn", { 1, 2, 4, kOc }, dtype);
        b.AddOutput("y", { 1, 8, kOc }, dtype);

        b.AddNode("cast", "Cast", { "x" }, { "xf" }).AddAttribute("to", ToOnnxDType(dtype));
        b.AddNode("sub", "Sub", { "xf", "mean" }, { "xs" });
        b.AddNode("mul", "Mul", { "xs", "inv_std" }, { "xm" });
        auto & conv     = b.AddNode("conv", "Conv", { "xm", "w", "bias" }, { "cn" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ 8, 8 });
        conv.AddAttribute("strides", Dims{ 8, 8 });
        b.AddNode("rs", "Reshape", { "cn", "rshape" }, { "y" });

        const auto u8 = DeterministicU8(static_cast<size_t>(kH * kW * 3), 6);
        TensorMap  frame{
             { "x", MakeTensor(kUInt8, { 1, kH, kW, 3 }, u8) }
        };
        const auto res = RunGraph(b.Build(), frame, init, /*workers=*/3, "patch_embed_mmt4d");

        const auto          means = Values(init.at("mean"));
        const auto          invs  = Values(init.at("inv_std"));
        std::vector<double> norm(u8.size());
        for (size_t i = 0; i < u8.size(); ++i) {
            const size_t c = i % 3;
            if (dtype == kFloat16) {
                const float uf = static_cast<float>(static_cast<_spe_fp16_>(static_cast<float>(u8[i])));
                const float s  = static_cast<float>(static_cast<_spe_fp16_>(uf - static_cast<float>(means[c])));
                norm[i] =
                    static_cast<double>(static_cast<float>(static_cast<_spe_fp16_>(s * static_cast<float>(invs[c]))));
            } else {
                norm[i] = (u8[i] - means[c]) * invs[c];
            }
        }
        const auto ref = ReferencePatchEmbed(norm, 1, kH, kW, 3, /*nhwc=*/true, Values(init.at("w")), kOc, 8, 8,
                                             Values(init.at("bias")));
        ExpectTensorNear(res.at("y"), dtype, { 1, 8, kOc }, ref, dtype == kFloat16 ? 3e-2 : 1e-4,
                         dtype == kFloat16 ? 1e-2 : 1e-4);
    }
}

TEST(OperatorPatchEmbed, VitNchwFp32AndFusedCastFp16MultiWorker2DSplit) {
    using namespace core::dtype;
    constexpr int64_t kH = 64, kW = 64, kOc = 70;  // oc=70 -> non-multiple of nb, m_blocks=1..2 < 2*workers(8)
    for (DType out_dtype : { kFloat32, kFloat16 }) {
        SCOPED_TRACE(core::DTypeName(out_dtype));
        GraphBuilder b("vit_nchw");
        TensorMap    init;
        b.AddInput("x", { 1, 3, kH, kW }, kFloat32);
        const auto w_vals = DeterministicFloat(static_cast<size_t>(kOc * 3 * 16 * 16), 0.012, 9);
        const auto b_vals = DeterministicFloat(static_cast<size_t>(kOc), 0.05, 3);
        AddInitializer(b, init, "w", out_dtype, { kOc, 3, 16, 16 }, w_vals);
        AddInitializer(b, init, "bias", out_dtype, { kOc }, b_vals);
        AddInitializer(b, init, "rshape", kInt64, { 3 }, { 1, kOc, 16 });

        std::string cur = "x";
        if (out_dtype == kFloat16) {
            b.AddTensor("x16", { 1, 3, kH, kW }, kFloat16);
            b.AddNode("cast", "Cast", { "x" }, { "x16" }).AddAttribute("to", ToOnnxDType(kFloat16));
            cur = "x16";
        }
        b.AddTensor("x_nhwc", { 1, kH, kW, 3 }, out_dtype);
        b.AddTensor("c_nhwc", { 1, 4, 4, kOc }, out_dtype);
        b.AddTensor("c_nchw", { 1, kOc, 4, 4 }, out_dtype);
        b.AddTensor("c_flat", { 1, kOc, 16 }, out_dtype);
        b.AddOutput("y", { 1, 16, kOc }, out_dtype);

        b.AddNode("t_in", "Transpose", { cur }, { "x_nhwc" }).AddAttribute("perm", Dims{ 0, 2, 3, 1 });
        auto & conv     = b.AddNode("conv", "Conv", { "x_nhwc", "w", "bias" }, { "c_nhwc" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ 16, 16 });
        conv.AddAttribute("strides", Dims{ 16, 16 });
        b.AddNode("t_out0", "Transpose", { "c_nhwc" }, { "c_nchw" }).AddAttribute("perm", Dims{ 0, 3, 1, 2 });
        b.AddNode("r_out", "Reshape", { "c_nchw", "rshape" }, { "c_flat" });
        b.AddNode("t_out1", "Transpose", { "c_flat" }, { "y" }).AddAttribute("perm", Dims{ 0, 2, 1 });

        const auto x_vals = DeterministicFloat(static_cast<size_t>(3 * kH * kW), 0.1, 4);
        TensorMap  frame{
             { "x", MakeTensor(kFloat32, { 1, 3, kH, kW }, x_vals) }
        };
        const auto res = RunGraph(b.Build(), frame, init, /*workers=*/8, "patch_embed_mmt4d");

        std::vector<double> x_cmp = x_vals;
        if (out_dtype == kFloat16) {
            for (double & v : x_cmp) {
                v = static_cast<float>(static_cast<_spe_fp16_>(static_cast<float>(v)));
            }
        }
        const auto ref = ReferencePatchEmbed(x_cmp, 1, kH, kW, 3, /*nhwc=*/false, Values(init.at("w")), kOc, 16, 16,
                                             Values(init.at("bias")));
        ExpectTensorNear(res.at("y"), out_dtype, { 1, 16, kOc }, ref, out_dtype == kFloat16 ? 4e-2 : 1e-4,
                         out_dtype == kFloat16 ? 1e-2 : 1e-4);
    }
}

TEST(OperatorPatchEmbed, SwinBatchedNchwFp32AndFp16) {
    using namespace core::dtype;
    constexpr int64_t kN = 2, kH = 32, kW = 32, kOc = 24;
    for (DType out_dtype : { kFloat32, kFloat16 }) {
        SCOPED_TRACE(core::DTypeName(out_dtype));
        GraphBuilder b("swin_batched");
        TensorMap    init;
        b.AddInput("x", { kN, 3, kH, kW }, kFloat32);
        AddInitializer(b, init, "w", out_dtype, { kOc, 3, 4, 4 },
                       DeterministicFloat(static_cast<size_t>(kOc * 3 * 4 * 4), 0.03, 2));
        AddInitializer(b, init, "bias", out_dtype, { kOc }, DeterministicFloat(static_cast<size_t>(kOc), 0.05, 8));
        AddInitializer(b, init, "rshape", kInt64, { 3 }, { kN, 64, kOc });

        std::string cur = "x";
        if (out_dtype == kFloat16) {
            b.AddTensor("x16", { kN, 3, kH, kW }, kFloat16);
            b.AddNode("cast", "Cast", { "x" }, { "x16" }).AddAttribute("to", ToOnnxDType(kFloat16));
            cur = "x16";
        }
        b.AddTensor("x_nhwc", { kN, kH, kW, 3 }, out_dtype);
        b.AddTensor("c_nhwc", { kN, 8, 8, kOc }, out_dtype);
        b.AddOutput("y", { kN, 64, kOc }, out_dtype);

        b.AddNode("t_in", "Transpose", { cur }, { "x_nhwc" }).AddAttribute("perm", Dims{ 0, 2, 3, 1 });
        auto & conv     = b.AddNode("conv", "Conv", { "x_nhwc", "w", "bias" }, { "c_nhwc" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ 4, 4 });
        conv.AddAttribute("strides", Dims{ 4, 4 });
        b.AddNode("r_out", "Reshape", { "c_nhwc", "rshape" }, { "y" });

        const auto x_vals = DeterministicFloat(static_cast<size_t>(kN * 3 * kH * kW), 0.1, 6);
        TensorMap  frame{
             { "x", MakeTensor(kFloat32, { kN, 3, kH, kW }, x_vals) }
        };
        const auto res = RunGraph(b.Build(), frame, init, /*workers=*/4, "patch_embed_mmt4d");

        std::vector<double> x_cmp = x_vals;
        if (out_dtype == kFloat16) {
            for (double & v : x_cmp) {
                v = static_cast<float>(static_cast<_spe_fp16_>(static_cast<float>(v)));
            }
        }
        const auto ref = ReferencePatchEmbed(x_cmp, kN, kH, kW, 3, /*nhwc=*/false, Values(init.at("w")), kOc, 4, 4,
                                             Values(init.at("bias")));
        ExpectTensorNear(res.at("y"), out_dtype, { kN, 64, kOc }, ref, out_dtype == kFloat16 ? 2e-2 : 1e-4,
                         out_dtype == kFloat16 ? 1e-2 : 1e-4);
    }
}

TEST(OperatorPatchEmbed, PitchedNonCompactViewsAndGuardsIntact) {
    using namespace core::dtype;
    namespace pe = mlir::speir::speoperator::patch_embed_detail;

    // Directly exercise pitched x, residual, and output views across a batch/height
    // boundary mid-M-block (N=2, H=8, W=8, P=4 -> gh=2, gw=2, 4 tokens/image, 8 total).
    constexpr int64_t kN = 2, kH = 8, kW = 8, kIc = 3, kOc = 20, kP = 4;
    const auto        backend = spert::backend_info(spert::default_backend());
    SpineArchInfoDef  arch_info{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch_info, static_cast<SpineCoreArchID>(backend.core_arch_id));
    const uint64_t arch = arch_info.value;
    const int64_t  mb   = 8;
    const int64_t  nb   = 16;
    const int64_t  kb   = 8;
    const bool     perm = true;  // FP32 RVV/scalar uses perm_inner=true

    // Prepare logical OIHW weight [kOc, kIc, kP, kP] and pack into NHWC HWC-order
    // MMT4D layout [1, nc, kc, kb, nb] (perm_inner=true) directly in C++.
    const auto         w_vals = DeterministicFloat(static_cast<size_t>(kOc * kIc * kP * kP), 0.05, 3);
    const auto         b_vals = DeterministicFloat(static_cast<size_t>(kOc), 0.1, 1);
    std::vector<float> b_f32(b_vals.begin(), b_vals.end());
    const int64_t      k  = kIc * kP * kP;
    const int64_t      nc = (kOc + nb - 1) / nb;
    const int64_t      kc = (k + kb - 1) / kb;
    std::vector<float> w_packed(static_cast<size_t>(nc * kc * kb * nb), 0.0f);
    std::vector<float> pad_f32(static_cast<size_t>(kc * kb), 0.0f);
    for (int64_t o = 0; o < kOc; ++o) {
        const int64_t n_blk = o / nb;
        const int64_t n_in  = o % nb;
        for (int64_t kh = 0; kh < kP; ++kh) {
            for (int64_t kw = 0; kw < kP; ++kw) {
                for (int64_t c = 0; c < kIc; ++c) {
                    const int64_t kk    = (kh * kP + kw) * kIc + c;
                    const int64_t k_blk = kk / kb;
                    const int64_t k_in  = kk % kb;
                    const size_t  src   = static_cast<size_t>((((o * kIc + c) * kP + kh) * kP) + kw);
                    const size_t  dst   = static_cast<size_t>((((n_blk * kc + k_blk) * kb + k_in) * nb) + n_in);
                    w_packed[dst]       = static_cast<float>(w_vals[src]);
                }
            }
        }
    }

    // Pitched x [N, H, W, C] (u8), pitched residual [N, 2, 2, Oc] (f32), pitched out [N, 2, 2, Oc] (f32).
    PitchedTensor x_buf(kUInt8, { kN, kH, kW, kIc }, /*gap=*/5);
    PitchedTensor res_buf(kFloat32, { kN, 2, 2, kOc }, /*gap=*/7);
    PitchedTensor out_buf(kFloat32, { kN, 2, 2, kOc }, /*gap=*/9);
    const auto    u8_vals  = DeterministicU8(static_cast<size_t>(kN * kH * kW * kIc), 12);
    const auto    res_vals = DeterministicFloat(static_cast<size_t>(kN * 2 * 2 * kOc), 0.2, 4);
    x_buf.Fill(u8_vals);
    res_buf.Fill(res_vals);

    std::array<int64_t, 5> w_shape{ 1, nc, kc, kb, nb };
    std::array<int64_t, 1> b_shape{ kOc };
    std::array<int64_t, 1> p_shape{ kc * kb };
    DLTensor               w_t   = core::MakeTensor(w_packed.data(), kFloat32, 5, w_shape.data());
    DLTensor               b_t   = core::MakeTensor(b_f32.data(), kFloat32, 1, b_shape.data());
    DLTensor               pad_t = core::MakeTensor(pad_f32.data(), kFloat32, 1, p_shape.data());

    pe::Attributes attrs{};
    attrs.ph            = kP;
    attrs.pw            = kP;
    attrs.ic            = kIc;
    attrs.oc            = kOc;
    attrs.mb            = mb;
    attrs.nb            = nb;
    attrs.kb            = kb;
    attrs.perm_inner    = perm;
    attrs.nhwc          = true;
    attrs.norm_count    = 1;
    attrs.norm_scale[0] = 1.0f / 127.5f;
    attrs.norm_bias[0]  = -1.0f;
    attrs.has_residual  = true;
    attrs.output_kind   = 2;  // NHWC 4D output -> forces pitch splits across gh and batch rows inside an M-block!
    attrs.epilogue      = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;

    pe::Selection sel{};
    ASSERT_EQ(pe::Select(attrs, kFloat32, kFloat32, arch, &sel), nullptr);
    const std::array<DLTensor, 5> in_descs{ x_buf.view, w_t, b_t, pad_t, res_buf.view };
    mlir::speir::speoperator::workspace_detail::Prepared<pe::Context> prep{};
    ASSERT_EQ(pe::BindPlan(sel, in_descs.data(), in_descs.size(), out_buf.view, /*workers=*/2, &prep), nullptr);

    // Test real concurrent execution.
    std::vector<uint8_t>            ws(prep.worker_bytes * 2, 0);
    const std::array<DLTensor *, 5> in_ptrs{ &x_buf.view, &w_t, &b_t, &pad_t, &res_buf.view };
    std::vector<std::thread>        threads;
    for (int64_t wid = 0; wid < 2; ++wid) {
        threads.emplace_back([&, wid]() {
            pe::Forward(prep.context, in_ptrs.data(), out_buf.view, wid, 2, spert::SharedBufferView{},
                        ws.data() + static_cast<size_t>(wid) * prep.worker_bytes);
        });
    }
    for (auto & th : threads) {
        th.join();
    }

    x_buf.ExpectGuardsIntact();
    res_buf.ExpectGuardsIntact();
    out_buf.ExpectGuardsIntact();

    std::vector<double> norm(u8_vals.size());
    for (size_t i = 0; i < u8_vals.size(); ++i) {
        norm[i] = (u8_vals[i] - 127.5) / 127.5;
    }
    const auto ref =
        ReferencePatchEmbed(norm, kN, kH, kW, kIc, /*nhwc=*/true, w_vals, kOc, kP, kP, b_vals, {}, res_vals);
    const auto actual = out_buf.ReadLogical();
    ASSERT_EQ(actual.size(), ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        EXPECT_NEAR(actual[i], ref[i], 1e-4) << "at index " << i;
    }
}

TEST(OperatorPatchEmbed, DynamicConvNonDivisibleFallbackPreservesBehavior) {
    using namespace core::dtype;
    GraphBuilder b("dyn_conv_trunc");
    TensorMap    init;
    b.AddInput("x", { 1, core::kSpineDynamicDim, core::kSpineDynamicDim, 3 }, kFloat32);
    AddInitializer(b, init, "w", kFloat32, { 16, 3, 2, 2 }, DeterministicFloat(16 * 3 * 4, 0.05, 1));
    AddInitializer(b, init, "rshape", kInt64, { 3 }, { 0, -1, 16 });
    b.AddTensor("c", { 1, -1, -1, 16 }, kFloat32);
    b.AddOutput("y", { 1, -1, 16 }, kFloat32);
    auto & conv     = b.AddNode("conv", "Conv", { "x", "w" }, { "c" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("kernel_shape", Dims{ 2, 2 });
    conv.AddAttribute("strides", Dims{ 2, 2 });
    b.AddNode("rs", "Reshape", { "c", "rshape" }, { "y" });

    // Execute 4x4 -> 5x4 -> 4x4: 5x4 must legally truncate to 2x2=4 tokens via unfused Conv!
    std::vector<TensorMap> batches{
        { { "x", MakeTensor(kFloat32, { 1, 4, 4, 3 }, DeterministicFloat(4 * 4 * 3, 0.1, 1)) } },
        { { "x", MakeTensor(kFloat32, { 1, 5, 4, 3 }, DeterministicFloat(5 * 4 * 3, 0.1, 2)) } },
        { { "x", MakeTensor(kFloat32, { 1, 4, 4, 3 }, DeterministicFloat(4 * 4 * 3, 0.1, 3)) } },
    };
    const auto results = RunGraphSequence(b.Build(), batches, init, /*workers=*/2);
    ASSERT_EQ(results.size(), 3U);
    EXPECT_EQ(results[0].at("y").shape, (Dims{ 1, 4, 16 }));
    EXPECT_EQ(results[1].at("y").shape, (Dims{ 1, 4, 16 }));
    EXPECT_EQ(results[2].at("y").shape, (Dims{ 1, 4, 16 }));
}

TEST(OperatorPatchEmbed, ResidualAliasSingletonStrideTcmAndOverflowContracts) {
    using namespace core::dtype;
    namespace pe = mlir::speir::speoperator::patch_embed_detail;

    const auto       backend = spert::backend_info(spert::default_backend());
    SpineArchInfoDef arch_info{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch_info, static_cast<SpineCoreArchID>(backend.core_arch_id));
    const uint64_t arch = arch_info.value;
    const int64_t  mb = 8, nb = 16, kb = 8;

    // 1. BindPlan overflow protection on extreme K descriptor (without allocating memory).
    {
        pe::Attributes attrs{};
        attrs.ph          = 1;
        attrs.pw          = 1;
        attrs.ic          = (int64_t{ 1 } << 58);
        attrs.oc          = 16;
        attrs.mb          = mb;
        attrs.nb          = nb;
        attrs.kb          = kb;
        attrs.perm_inner  = true;
        attrs.nhwc        = true;
        attrs.output_kind = 1;
        pe::Selection sel{};
        ASSERT_EQ(pe::Select(attrs, kFloat32, kFloat32, arch, &sel), nullptr);

        std::array<int64_t, 4>  xs{ 1, 1, 1, attrs.ic };
        const int64_t           kc = (attrs.ic - 1) / kb + 1;
        std::array<int64_t, 5>  ws{ 1, 1, kc, kb, nb };
        std::array<int64_t, 1>  bs{ attrs.oc };
        std::array<int64_t, 1>  ps{ 8 };
        std::array<int64_t, 2>  ys{ 1, attrs.oc };
        std::array<DLTensor, 4> ins{
            core::MakeTensor(nullptr, kFloat32, 4, xs.data()),
            core::MakeTensor(nullptr, kFloat32, 5, ws.data()),
            core::MakeTensor(nullptr, kFloat32, 1, bs.data()),
            core::MakeTensor(nullptr, kFloat32, 1, ps.data()),
        };
        DLTensor out = core::MakeTensor(nullptr, kFloat32, 2, ys.data());
        mlir::speir::speoperator::workspace_detail::Prepared<pe::Context> prep{};
        EXPECT_NE(pe::BindPlan(sel, ins.data(), 4, out, 1, &prep), nullptr);
    }

    // 2. Singleton axis compact stride ([2, 1, Oc] with arbitrary stride S on axis 1) +
    //    Concurrent multi-worker execution with TCM shared_buffer (NM + a_cache path!).
    {
        constexpr int64_t  kN = 2, kH = 4, kW = 4, kIc = 3, kOc = 16, kP = 4;
        const auto         w_vals = DeterministicFloat(static_cast<size_t>(kOc * kIc * kP * kP), 0.05, 4);
        const auto         b_vals = DeterministicFloat(static_cast<size_t>(kOc), 0.1, 2);
        const auto         x_vals = DeterministicFloat(static_cast<size_t>(kN * kH * kW * kIc), 0.2, 1);
        std::vector<float> x_f32(x_vals.begin(), x_vals.end());
        std::vector<float> b_f32(b_vals.begin(), b_vals.end());
        const int64_t      k  = kIc * kP * kP;
        const int64_t      nc = 1;
        const int64_t      kc = (k + kb - 1) / kb;
        std::vector<float> w_packed(static_cast<size_t>(nc * kc * kb * nb), 0.0f);
        std::vector<float> pad_f32(static_cast<size_t>(kc * kb), 0.0f);
        for (int64_t o = 0; o < kOc; ++o) {
            for (int64_t kh = 0; kh < kP; ++kh) {
                for (int64_t kw = 0; kw < kP; ++kw) {
                    for (int64_t c = 0; c < kIc; ++c) {
                        const int64_t kk = (kh * kP + kw) * kIc + c;
                        w_packed[static_cast<size_t>(((kk / kb) * kb + (kk % kb)) * nb + o)] =
                            static_cast<float>(w_vals[static_cast<size_t>((((o * kIc + c) * kP + kh) * kP) + kw)]);
                    }
                }
            }
        }

        // Compact [2, 1, 16] with singleton axis-1 stride = 999 (must advance by 16, NOT 999!).
        std::vector<float>     out_data(static_cast<size_t>(kN * kOc), -99.0f);
        std::array<int64_t, 4> xs{ kN, kH, kW, kIc };
        std::array<int64_t, 5> ws{ 1, nc, kc, kb, nb };
        std::array<int64_t, 1> bs{ kOc };
        std::array<int64_t, 1> ps{ kc * kb };
        std::array<int64_t, 3> ys{ kN, 1, kOc };
        std::array<int64_t, 3> y_strides{ kOc, 999, 1 };

        DLTensor x_t   = core::MakeTensor(x_f32.data(), kFloat32, 4, xs.data());
        DLTensor w_t   = core::MakeTensor(w_packed.data(), kFloat32, 5, ws.data());
        DLTensor b_t   = core::MakeTensor(b_f32.data(), kFloat32, 1, bs.data());
        DLTensor pad_t = core::MakeTensor(pad_f32.data(), kFloat32, 1, ps.data());
        DLTensor y_t   = core::MakeTensor(out_data.data(), kFloat32, 3, ys.data(), y_strides.data());

        pe::Attributes attrs{};
        attrs.ph          = kP;
        attrs.pw          = kP;
        attrs.ic          = kIc;
        attrs.oc          = kOc;
        attrs.mb          = mb;
        attrs.nb          = nb;
        attrs.kb          = kb;
        attrs.perm_inner  = true;
        attrs.nhwc        = true;
        attrs.output_kind = 0;  // NLC [2, 1, 16]
        attrs.epilogue    = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
        pe::Selection sel{};
        ASSERT_EQ(pe::Select(attrs, kFloat32, kFloat32, arch, &sel), nullptr);
        std::array<DLTensor, 4>                                           ins{ x_t, w_t, b_t, pad_t };
        mlir::speir::speoperator::workspace_detail::Prepared<pe::Context> prep{};
        ASSERT_EQ(pe::BindPlan(sel, ins.data(), 4, y_t, 1, &prep, /*shared_mem_bytes=*/384U * 1024U), nullptr);
        EXPECT_TRUE(prep.context.out_view.compact);
        EXPECT_EQ(prep.context.out_view.row_stride, kOc * static_cast<int64_t>(sizeof(float)));

        std::vector<uint8_t>            ws_buf(prep.worker_bytes, 0);
        std::vector<uint8_t>            tcm_buf(384U * 1024U + 64U, 0);
        const std::array<DLTensor *, 4> ptrs{ &x_t, &w_t, &b_t, &pad_t };
        pe::Forward(prep.context, ptrs.data(), y_t, 0, 1, spert::SharedBufferView{ tcm_buf.data() + 16U, 384U * 1024U },
                    ws_buf.data());

        const auto ref = ReferencePatchEmbed(x_vals, kN, kH, kW, kIc, /*nhwc=*/true, w_vals, kOc, kP, kP, b_vals);
        for (size_t i = 0; i < ref.size(); ++i) {
            EXPECT_NEAR(out_data[i], ref[i], 1e-4) << "singleton stride mismatch at " << i;
        }
    }

    // 3. Default SpinePatchEmbedDispatch residual partial-overlap MUST throw, exact in-place MUST pass.
    {
        constexpr int64_t kH = 16, kW = 16, kIc = 3, kOc = 16, kP = 4;  // 16 tokens ([16, 16])
        const int64_t     k  = kIc * kP * kP;
        const int64_t     kc = (k + kb - 1) / kb;

        const auto         x_vals = DeterministicFloat(static_cast<size_t>(kH * kW * kIc), 0.1, 1);
        const auto         w_vals = DeterministicFloat(static_cast<size_t>(kOc * kIc * kP * kP), 0.05, 2);
        const auto         b_vals = DeterministicFloat(static_cast<size_t>(kOc), 0.1, 3);
        const auto         r_vals = DeterministicFloat(static_cast<size_t>(16 * kOc), 0.2, 4);
        std::vector<float> x_f32(x_vals.begin(), x_vals.end());
        std::vector<float> b_f32(b_vals.begin(), b_vals.end());
        std::vector<float> pad_f32(static_cast<size_t>(kc * kb), 0.0f);
        std::vector<float> w_packed(static_cast<size_t>(kc * kb * nb), 0.0f);
        for (int64_t o = 0; o < kOc; ++o) {
            for (int64_t kh = 0; kh < kP; ++kh) {
                for (int64_t kw = 0; kw < kP; ++kw) {
                    for (int64_t c = 0; c < kIc; ++c) {
                        const int64_t kk = (kh * kP + kw) * kIc + c;
                        w_packed[static_cast<size_t>(((kk / kb) * kb + (kk % kb)) * nb + o)] =
                            static_cast<float>(w_vals[static_cast<size_t>((((o * kIc + c) * kP + kh) * kP) + kw)]);
                    }
                }
            }
        }
        std::array<int64_t, 4> xs{ 1, kH, kW, kIc };
        std::array<int64_t, 5> ws{ 1, 1, kc, kb, nb };
        std::array<int64_t, 1> bs{ kOc };
        std::array<int64_t, 1> ps{ kc * kb };
        std::array<int64_t, 2> ys{ 16, kOc };
        DLTensor               x_t   = core::MakeTensor(x_f32.data(), kFloat32, 4, xs.data());
        DLTensor               w_t   = core::MakeTensor(w_packed.data(), kFloat32, 5, ws.data());
        DLTensor               b_t   = core::MakeTensor(b_f32.data(), kFloat32, 1, bs.data());
        DLTensor               pad_t = core::MakeTensor(pad_f32.data(), kFloat32, 1, ps.data());
        std::vector<float>     dummy_r(static_cast<size_t>(16 * kOc), 0.0f);
        std::vector<float>     dummy_y(static_cast<size_t>(16 * kOc), 0.0f);
        DLTensor               r_dummy = core::MakeTensor(dummy_r.data(), kFloat32, 2, ys.data());
        DLTensor               y_dummy = core::MakeTensor(dummy_y.data(), kFloat32, 2, ys.data());

        PirItems fx;
        auto *   ctx    = pir::IrContext::Instance();
        auto     mk_arr = [&](const std::vector<int64_t> & vals) {
            std::vector<pir::Attribute> elems;
            for (int64_t v : vals) {
                elems.push_back(pir::Int64Attribute::get(ctx, v));
            }
            return pir::ArrayAttribute::get(ctx, elems);
        };
        pir::AttributeMap op_attrs{
            { "logical_weight_shape", mk_arr({ kOc, kIc, kP, kP }) },
            { "merge_factors", mk_arr({}) },
            { "data_format", pir::StrAttribute::get(ctx, "NHWC") },
            { "output_format", pir::StrAttribute::get(ctx, "LC") },
            { "mb", pir::Int64Attribute::get(ctx, mb) },
            { "nb", pir::Int64Attribute::get(ctx, nb) },
            { "kb", pir::Int64Attribute::get(ctx, kb) },
            { "perm_inner", pir::BoolAttribute::get(ctx, true) },
            { "epilogue", pir::Int64Attribute::get(ctx, int64_t(EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)) },
            { "precision", pir::StrAttribute::get(ctx, "float") },
            { "has_residual", pir::BoolAttribute::get(ctx, true) },
        };
        auto item = fx.Wire("pd_op.patch_embed_mmt4d",
                            { &x_t, &w_t, &b_t, &pad_t, &r_dummy, nullptr, nullptr, nullptr, nullptr, nullptr },
                            { &y_dummy }, { 1, 2, 3 }, op_attrs);

        std::vector<framework::SpineTensorInfo> infos(10);
        infos[0] = framework::SpineTensorInfo(kFloat32, { 1, kH, kW, kIc });
        infos[1] = framework::SpineTensorInfo(kFloat32, { 1, 1, kc, kb, nb });
        infos[2] = framework::SpineTensorInfo(kFloat32, { kOc });
        infos[3] = framework::SpineTensorInfo(kFloat32, { kc * kb });
        infos[4] = framework::SpineTensorInfo(kFloat32, { 16, kOc });
        const framework::SpineTensorInfo out_info(kFloat32, { 16, kOc });

        operator_impl::NativeKernelOptions opts{};
        opts.arch             = arch;
        opts.workers          = 1;
        opts.shared_mem_bytes = 384U * 1024U;
        auto dispatch         = operator_impl::CreatePatchEmbedDispatch(*item, infos, out_info, opts);
        dispatch->ReDispatch(*item, infos, out_info, opts);
        std::vector<uint8_t> ws_buf(dispatch->WorkspaceBytes(), 0);

        // 3a. Partial overlap (output shifted by 8 rows inside residual buffer) MUST throw.
        std::vector<float>      overlap_buf(static_cast<size_t>(24 * kOc), 0.0f);
        DLTensor                r_part = core::MakeTensor(overlap_buf.data(), kFloat32, 2, ys.data());
        DLTensor                y_part = core::MakeTensor(overlap_buf.data() + 8 * kOc, kFloat32, 2, ys.data());
        std::vector<DLTensor *> ins_part{
            &x_t, &w_t, &b_t, &pad_t, &r_part, nullptr, nullptr, nullptr, nullptr, nullptr
        };
        std::vector<DLTensor *> outs_part{ &y_part };
        EXPECT_THROW(dispatch->Run(ins_part, outs_part, ws_buf.data(), 0, 1, nullptr), std::exception);

        // 3b. Exact same-base/shape/stride in-place alias MUST succeed and match reference.
        std::vector<float>      inplace_buf(r_vals.begin(), r_vals.end());
        DLTensor                r_same = core::MakeTensor(inplace_buf.data(), kFloat32, 2, ys.data());
        DLTensor                y_same = core::MakeTensor(inplace_buf.data(), kFloat32, 2, ys.data());
        std::vector<DLTensor *> ins_same{
            &x_t, &w_t, &b_t, &pad_t, &r_same, nullptr, nullptr, nullptr, nullptr, nullptr
        };
        std::vector<DLTensor *> outs_same{ &y_same };
        ASSERT_NO_THROW(dispatch->Run(ins_same, outs_same, ws_buf.data(), 0, 1, nullptr));
        const auto ref =
            ReferencePatchEmbed(x_vals, 1, kH, kW, kIc, /*nhwc=*/true, w_vals, kOc, kP, kP, b_vals, {}, r_vals);
        for (size_t i = 0; i < ref.size(); ++i) {
            EXPECT_NEAR(inplace_buf[i], ref[i], 1e-4) << "in-place residual mismatch at " << i;
        }
    }
}

namespace {

int8_t RefQuantizeF32ToI8(float v, float scale, int8_t zp) {
    float n = v * (1.0f / scale);
    if (std::isnan(n)) {
        n = 0.0f;
    }
    double r = static_cast<double>(std::nearbyintf(n)) + static_cast<double>(zp);
    r        = std::clamp(r, -128.0, 127.0);
    return static_cast<int8_t>(r);
}

std::vector<double> ReferenceInt8PatchEmbed(const std::vector<int8_t> & x_q,
                                            int64_t                     n,
                                            int64_t                     h,
                                            int64_t                     w,
                                            int64_t                     ic,
                                            bool                        nhwc,
                                            float                       x_scale,
                                            int8_t                      x_zp,
                                            const std::vector<int8_t> & w_q,
                                            const std::vector<float> &  w_scale,
                                            int64_t                     oc,
                                            int64_t                     ph,
                                            int64_t                     pw,
                                            const std::vector<float> &  bias,
                                            bool                        requant,
                                            float                       out_scale,
                                            int8_t                      out_zp,
                                            const std::vector<double> & residual = {}) {
    const int64_t       hp = h / ph;
    const int64_t       wp = w / pw;
    std::vector<double> out(static_cast<size_t>(n * hp * wp * oc), 0.0);
    for (int64_t bi = 0; bi < n; ++bi) {
        for (int64_t r = 0; r < hp; ++r) {
            for (int64_t c = 0; c < wp; ++c) {
                const int64_t tok = (bi * hp + r) * wp + c;
                for (int64_t o = 0; o < oc; ++o) {
                    int64_t acc = 0;
                    for (int64_t ch = 0; ch < ic; ++ch) {
                        for (int64_t kh = 0; kh < ph; ++kh) {
                            for (int64_t kw = 0; kw < pw; ++kw) {
                                const int64_t ih = r * ph + kh;
                                const int64_t iw = c * pw + kw;
                                const size_t  xi = nhwc ? static_cast<size_t>(((bi * h + ih) * w + iw) * ic + ch) :
                                                          static_cast<size_t>(((bi * ic + ch) * h + ih) * w + iw);
                                const size_t  wi = static_cast<size_t>(((o * ic + ch) * ph + kh) * pw + kw);
                                acc += static_cast<int64_t>(x_q[xi] - x_zp) * static_cast<int64_t>(w_q[wi]);
                            }
                        }
                    }
                    const float ws = w_scale.size() == 1 ? w_scale[0] : w_scale[static_cast<size_t>(o)];
                    const float real =
                        static_cast<float>(acc) * (x_scale * ws) + (bias.empty() ? 0.0f : bias[static_cast<size_t>(o)]);
                    if (requant) {
                        out[static_cast<size_t>(tok * oc + o)] =
                            static_cast<double>(RefQuantizeF32ToI8(real, out_scale, out_zp));
                    } else {
                        const double res_v = residual.empty() ? 0.0 : residual[static_cast<size_t>(tok * oc + o)];
                        out[static_cast<size_t>(tok * oc + o)] = static_cast<double>(real) + res_v;
                    }
                }
            }
        }
    }
    return out;
}

}  // namespace

TEST(OperatorPatchEmbed, Int8VitRequantAndSwinRealOutputDequantWithResidual) {
    using namespace core::dtype;

    // 1. ViT-style INT8 Requant: Q(f32->i8, non-zero x_zp) -> DQ -> Transpose[0,2,3,1] -> Conv(16x16 s16) -> Q -> Reshape.
    // Includes NaN & extreme values in input x and non-multiple-of-32 Oc=40 (tail channel test).
    {
        constexpr int64_t kH = 32, kW = 32, kIc = 3, kP = 16, kOc = 40;
        constexpr float   kXs = 0.025f, kOs = 0.08f;
        constexpr int8_t  kXz = -17, kOz = 9;

        GraphBuilder b("vit_int8_e2e");
        TensorMap    init;
        b.AddInput("x", { 1, kIc, kH, kW }, kFloat32);
        AddInitializer(b, init, "xs", kFloat32, { 1 }, { kXs });
        AddInitializer(b, init, "xz", kInt8, { 1 }, { kXz });

        std::vector<int8_t> w_q(static_cast<size_t>(kOc * kIc * kP * kP));
        std::vector<double> w_q_d(w_q.size());
        for (size_t i = 0; i < w_q.size(); ++i) {
            w_q[i]   = static_cast<int8_t>(static_cast<int>((i * 29 + 7) % 19) - 9);
            w_q_d[i] = static_cast<double>(w_q[i]);
        }
        std::vector<float>  ws_f(kOc), bias_f(kOc);
        std::vector<double> ws_d(kOc), bias_d(kOc), wz_d(kOc, 0.0);
        for (int64_t o = 0; o < kOc; ++o) {
            ws_f[static_cast<size_t>(o)]   = 0.008f + 0.001f * static_cast<float>(o % 7);
            ws_d[static_cast<size_t>(o)]   = ws_f[static_cast<size_t>(o)];
            bias_f[static_cast<size_t>(o)] = 0.05f * static_cast<float>((o % 11) - 5);
            bias_d[static_cast<size_t>(o)] = bias_f[static_cast<size_t>(o)];
        }
        AddInitializer(b, init, "w_q", kInt8, { kOc, kIc, kP, kP }, w_q_d);
        AddInitializer(b, init, "ws", kFloat32, { kOc }, ws_d);
        AddInitializer(b, init, "wz", kInt8, { kOc }, wz_d);
        AddInitializer(b, init, "bias", kFloat32, { kOc }, bias_d);
        AddInitializer(b, init, "os", kFloat32, { 1 }, { kOs });
        AddInitializer(b, init, "oz", kInt8, { 1 }, { kOz });
        AddInitializer(b, init, "rshape", kInt64, { 3 }, { 1, 4, kOc });

        b.AddTensor("xq", { 1, kIc, kH, kW }, kInt8);
        b.AddTensor("xdq", { 1, kIc, kH, kW }, kFloat32);
        b.AddTensor("xt", { 1, kH, kW, kIc }, kFloat32);
        b.AddTensor("wdq", { kOc, kIc, kP, kP }, kFloat32);
        b.AddTensor("c_out", { 1, 2, 2, kOc }, kFloat32);
        b.AddTensor("c_q", { 1, 2, 2, kOc }, kInt8);
        b.AddOutput("y", { 1, 4, kOc }, kInt8);

        b.AddNode("q_in", "QuantizeLinear", { "x", "xs", "xz" }, { "xq" });
        b.AddNode("dq_in", "DequantizeLinear", { "xq", "xs", "xz" }, { "xdq" });
        b.AddNode("t_in", "Transpose", { "xdq" }, { "xt" }).AddAttribute("perm", Dims{ 0, 2, 3, 1 });
        b.AddNode("dq_w", "DequantizeLinear", { "w_q", "ws", "wz" }, { "wdq" }).AddAttribute("axis", 0);
        auto & conv     = b.AddNode("conv", "Conv", { "xt", "wdq", "bias" }, { "c_out" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ kP, kP });
        conv.AddAttribute("strides", Dims{ kP, kP });
        b.AddNode("q_out", "QuantizeLinear", { "c_out", "os", "oz" }, { "c_q" });
        b.AddNode("rs", "Reshape", { "c_q", "rshape" }, { "y" });

        auto x_vals = DeterministicFloat(static_cast<size_t>(kIc * kH * kW), 0.4, 5);
        x_vals[0]   = std::numeric_limits<double>::quiet_NaN();
        x_vals[17]  = 100.0;
        x_vals[33]  = -100.0;
        TensorMap frame{
            { "x", MakeTensor(kFloat32, { 1, kIc, kH, kW }, x_vals) }
        };
        const auto res = RunGraph(b.Build(), frame, init, /*workers=*/4, "patch_embed_mmt4d");

        std::vector<int8_t> x_q_ref(x_vals.size());
        for (size_t i = 0; i < x_vals.size(); ++i) {
            x_q_ref[i] = RefQuantizeF32ToI8(static_cast<float>(x_vals[i]), kXs, kXz);
        }
        const auto ref = ReferenceInt8PatchEmbed(x_q_ref, 1, kH, kW, kIc, /*nhwc=*/false, kXs, kXz, w_q, ws_f, kOc, kP,
                                                 kP, bias_f, /*requant=*/true, kOs, kOz);
        // Allow <= 1 LSB for K3 HP binary16 rounding (scalar/non-HP is exact 0 diff).
        ExpectTensorNear(res.at("y"), kInt8, { 1, 4, kOc }, ref, 1.0, 0.0);
    }

    // 2. Swin-style INT8 Real-Output Dequant (Transpose -> Q order) + fused FP32 residual Add.
    {
        constexpr int64_t kN = 2, kH = 16, kW = 16, kIc = 3, kP = 4, kOc = 36;
        constexpr float   kXs = 0.03f;
        constexpr int8_t  kXz = 11;

        GraphBuilder b("swin_int8_dequant_e2e");
        TensorMap    init;
        b.AddInput("x", { kN, kIc, kH, kW }, kFloat32);
        b.AddInput("pos", { kN, 16, kOc }, kFloat32);
        AddInitializer(b, init, "xs", kFloat32, { 1 }, { kXs });
        AddInitializer(b, init, "xz", kInt8, { 1 }, { kXz });

        std::vector<int8_t> w_q(static_cast<size_t>(kOc * kIc * kP * kP));
        std::vector<double> w_q_d(w_q.size());
        for (size_t i = 0; i < w_q.size(); ++i) {
            w_q[i]   = static_cast<int8_t>(static_cast<int>((i * 17 + 3) % 15) - 7);
            w_q_d[i] = static_cast<double>(w_q[i]);
        }
        std::vector<float>  ws_f(kOc), bias_f(kOc);
        std::vector<double> ws_d(kOc), bias_d(kOc), wz_d(kOc, 0.0);
        for (int64_t o = 0; o < kOc; ++o) {
            ws_f[static_cast<size_t>(o)]   = 0.01f + 0.002f * static_cast<float>(o % 5);
            ws_d[static_cast<size_t>(o)]   = ws_f[static_cast<size_t>(o)];
            bias_f[static_cast<size_t>(o)] = 0.04f * static_cast<float>((o % 9) - 4);
            bias_d[static_cast<size_t>(o)] = bias_f[static_cast<size_t>(o)];
        }
        AddInitializer(b, init, "w_q", kInt8, { kOc, kIc, kP, kP }, w_q_d);
        AddInitializer(b, init, "ws", kFloat32, { kOc }, ws_d);
        AddInitializer(b, init, "wz", kInt8, { kOc }, wz_d);
        AddInitializer(b, init, "bias", kFloat32, { kOc }, bias_d);
        AddInitializer(b, init, "rshape", kInt64, { 3 }, { kN, 16, kOc });

        b.AddTensor("xt", { kN, kH, kW, kIc }, kFloat32);
        b.AddTensor("xq", { kN, kH, kW, kIc }, kInt8);
        b.AddTensor("xdq", { kN, kH, kW, kIc }, kFloat32);
        b.AddTensor("wdq", { kOc, kIc, kP, kP }, kFloat32);
        b.AddTensor("c_out", { kN, 4, 4, kOc }, kFloat32);
        b.AddTensor("tok", { kN, 16, kOc }, kFloat32);
        b.AddOutput("y", { kN, 16, kOc }, kFloat32);

        b.AddNode("t_in", "Transpose", { "x" }, { "xt" }).AddAttribute("perm", Dims{ 0, 2, 3, 1 });
        b.AddNode("q_in", "QuantizeLinear", { "xt", "xs", "xz" }, { "xq" });
        b.AddNode("dq_in", "DequantizeLinear", { "xq", "xs", "xz" }, { "xdq" });
        b.AddNode("dq_w", "DequantizeLinear", { "w_q", "ws", "wz" }, { "wdq" }).AddAttribute("axis", 0);
        auto & conv     = b.AddNode("conv", "Conv", { "xdq", "wdq", "bias" }, { "c_out" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ kP, kP });
        conv.AddAttribute("strides", Dims{ kP, kP });
        b.AddNode("rs", "Reshape", { "c_out", "rshape" }, { "tok" });
        b.AddNode("add", "Add", { "tok", "pos" }, { "y" });

        const auto x_vals   = DeterministicFloat(static_cast<size_t>(kN * kIc * kH * kW), 0.3, 9);
        const auto pos_vals = DeterministicFloat(static_cast<size_t>(kN * 16 * kOc), 0.2, 4);
        TensorMap  frame{
             { "x",   MakeTensor(kFloat32, { kN, kIc, kH, kW }, x_vals)   },
             { "pos", MakeTensor(kFloat32, { kN, 16, kOc },     pos_vals) },
        };
        const auto res = RunGraph(b.Build(), frame, init, /*workers=*/4, "patch_embed_mmt4d_with_binary");

        std::vector<int8_t> x_q_ref(x_vals.size());
        for (size_t i = 0; i < x_vals.size(); ++i) {
            x_q_ref[i] = RefQuantizeF32ToI8(static_cast<float>(x_vals[i]), kXs, kXz);
        }
        const auto ref = ReferenceInt8PatchEmbed(x_q_ref, kN, kH, kW, kIc, /*nhwc=*/false, kXs, kXz, w_q, ws_f, kOc, kP,
                                                 kP, bias_f, /*requant=*/false, 1.0f, 0, pos_vals);
        // Allow small FP16 HP bias/scale rounding tolerance on K3 HP targets.
        ExpectTensorNear(res.at("y"), kFloat32, { kN, 16, kOc }, ref, 2e-2, 1e-2);
    }
}

TEST(OperatorPatchEmbed, Int8DirectInputF16QuantPitchedAndNegativeRuntimeContracts) {
    using namespace core::dtype;
    namespace pe = mlir::speir::speoperator::patch_embed_detail;

    const auto       backend = spert::backend_info(spert::default_backend());
    SpineArchInfoDef arch_info{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch_info, static_cast<SpineCoreArchID>(backend.core_arch_id));
    const uint64_t arch = arch_info.value;

    // 1. Direct INT8 NHWC input (no fused input quant, x_scale/x_zp null) + pitched output view.
    constexpr int64_t kN = 2, kH = 8, kW = 8, kIc = 3, kP = 4, kOc = 20;
    const int64_t     mb = 8, nb = 16, kb = 8;
    const int64_t     k   = kIc * kP * kP;
    const int64_t     nc  = (kOc + nb - 1) / nb;
    const int64_t     kc  = (k + kb - 1) / kb;
    constexpr float   kXs = 0.04f, kOs = 0.1f;
    constexpr int8_t  kXz = -5, kOz = 3;

    std::vector<int8_t> w_q(static_cast<size_t>(kOc * k));
    for (size_t i = 0; i < w_q.size(); ++i) {
        w_q[i] = static_cast<int8_t>(static_cast<int>((i * 13 + 5) % 15) - 7);
    }
    std::vector<int8_t>  w_packed(static_cast<size_t>(nc * kc * nb * kb), 0);
    std::vector<int32_t> col_sum(static_cast<size_t>(nc * nb), 0);
    for (int64_t o = 0; o < kOc; ++o) {
        const int64_t n_blk = o / nb;
        const int64_t n_in  = o % nb;
        int32_t       wsum  = 0;
        for (int64_t kh = 0; kh < kP; ++kh) {
            for (int64_t kw = 0; kw < kP; ++kw) {
                for (int64_t c = 0; c < kIc; ++c) {
                    const int64_t kk    = (kh * kP + kw) * kIc + c;
                    const int64_t k_blk = kk / kb;
                    const int64_t k_in  = kk % kb;
                    const size_t  src   = static_cast<size_t>((((o * kIc + c) * kP + kh) * kP) + kw);
                    const size_t  dst   = static_cast<size_t>((((n_blk * kc + k_blk) * nb + n_in) * kb) + k_in);
                    w_packed[dst]       = w_q[src];
                    wsum += static_cast<int32_t>(w_q[src]);
                }
            }
        }
        col_sum[static_cast<size_t>(o)] = -static_cast<int32_t>(kXz) * wsum;
    }
    std::vector<float> ws_f(kOc, 0.02f), q_scale(kOc), bias_f(kOc), bias_norm(kOc);
    for (int64_t o = 0; o < kOc; ++o) {
        ws_f[static_cast<size_t>(o)]      = 0.015f + 0.001f * static_cast<float>(o % 5);
        q_scale[static_cast<size_t>(o)]   = (kXs * ws_f[static_cast<size_t>(o)]) / kOs;
        bias_f[static_cast<size_t>(o)]    = 0.08f * static_cast<float>((o % 7) - 3);
        bias_norm[static_cast<size_t>(o)] = bias_f[static_cast<size_t>(o)] / kOs;
    }
    std::vector<int8_t> pad_i8(static_cast<size_t>(kc * kb), kXz);
    int8_t              oz_val = kOz;

    std::vector<double> x_i8_d(static_cast<size_t>(kN * kH * kW * kIc));
    std::vector<int8_t> x_i8(x_i8_d.size());
    for (size_t i = 0; i < x_i8.size(); ++i) {
        x_i8[i]   = static_cast<int8_t>(static_cast<int>((i * 31 + 11) % 41) - 20);
        x_i8_d[i] = static_cast<double>(x_i8[i]);
    }
    PitchedTensor x_buf(kInt8, { kN, kH, kW, kIc }, /*gap=*/5);
    PitchedTensor out_buf(kInt8, { kN, 2, 2, kOc }, /*gap=*/7);
    x_buf.Fill(x_i8_d);

    std::array<int64_t, 5> w_shape{ 1, nc, kc, nb, kb };
    std::array<int64_t, 1> b_shape{ kOc };
    std::array<int64_t, 1> p_shape{ kc * kb };
    std::array<int64_t, 2> cs_shape{ nc, nb };
    std::array<int64_t, 1> s1_shape{ 1 };
    DLTensor               w_t   = core::MakeTensor(w_packed.data(), kInt8, 5, w_shape.data());
    DLTensor               b_t   = core::MakeTensor(bias_norm.data(), kFloat32, 1, b_shape.data());
    DLTensor               pad_t = core::MakeTensor(pad_i8.data(), kInt8, 1, p_shape.data());
    DLTensor               qs_t  = core::MakeTensor(q_scale.data(), kFloat32, 1, b_shape.data());
    DLTensor               cs_t  = core::MakeTensor(col_sum.data(), kInt32, 2, cs_shape.data());
    DLTensor               oz_t  = core::MakeTensor(&oz_val, kInt8, 1, s1_shape.data());

    pe::Attributes attrs{};
    attrs.ph          = kP;
    attrs.pw          = kP;
    attrs.ic          = kIc;
    attrs.oc          = kOc;
    attrs.mb          = mb;
    attrs.nb          = nb;
    attrs.kb          = kb;
    attrs.nhwc        = true;
    attrs.output_kind = 2;  // NHWC 4D pitched output
    attrs.epilogue    = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;

    pe::Selection sel{};
    ASSERT_EQ(pe::Select(attrs, kInt8, kInt8, arch, &sel), nullptr);
    const std::array<DLTensor, 7> in_descs{ x_buf.view, w_t, b_t, pad_t, qs_t, cs_t, oz_t };
    mlir::speir::speoperator::workspace_detail::Prepared<pe::Context> prep{};
    ASSERT_EQ(pe::BindPlan(sel, in_descs.data(), in_descs.size(), out_buf.view, /*workers=*/2, &prep, 384U * 1024U),
              nullptr);
    std::vector<uint8_t>            ws(prep.worker_bytes * 2, 0);
    const std::array<DLTensor *, 7> in_ptrs{ &x_buf.view, &w_t, &b_t, &pad_t, &qs_t, &cs_t, &oz_t };
    for (int64_t wid = 0; wid < 2; ++wid) {
        pe::Forward(prep.context, in_ptrs.data(), out_buf.view, wid, 2, spert::SharedBufferView{},
                    ws.data() + static_cast<size_t>(wid) * prep.worker_bytes);
    }
    x_buf.ExpectGuardsIntact();
    out_buf.ExpectGuardsIntact();

    const auto ref    = ReferenceInt8PatchEmbed(x_i8, kN, kH, kW, kIc, /*nhwc=*/true, kXs, kXz, w_q, ws_f, kOc, kP, kP,
                                                bias_f, /*requant=*/true, kOs, kOz);
    const auto actual = out_buf.ReadLogical();
    ASSERT_EQ(actual.size(), ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        EXPECT_NEAR(actual[i], ref[i], 1.0) << "direct INT8 pitched mismatch at " << i;
    }

    // 2. Fused FP16 -> INT8 -> FP16 dequant path via SpinePatchEmbedDispatch + invalid x_scale <= 0 throw.
    {
        std::vector<_spe_fp16_> x_f16(x_i8.size());
        std::vector<int8_t>     x_q_from_f16(x_i8.size());
        for (size_t i = 0; i < x_f16.size(); ++i) {
            const float f   = static_cast<float>(static_cast<int>(i % 23) - 11) * 0.07f;
            x_f16[i]        = static_cast<_spe_fp16_>(f);
            x_q_from_f16[i] = RefQuantizeF32ToI8(static_cast<float>(x_f16[i]), kXs, kXz);
        }
        std::vector<float> deq_scale(kOc);
        for (int64_t o = 0; o < kOc; ++o) {
            deq_scale[static_cast<size_t>(o)] = kXs * ws_f[static_cast<size_t>(o)];
        }
        std::vector<_spe_fp16_> y_f16(static_cast<size_t>(kN * 4 * kOc), static_cast<_spe_fp16_>(0.0f));
        float                   xs_good = kXs;
        float                   xs_bad  = 0.0f;
        int8_t                  xz_val  = kXz;

        std::array<int64_t, 4> xs_dims{ kN, kH, kW, kIc };
        std::array<int64_t, 3> ys_dims{ kN, 4, kOc };
        DLTensor               x_f16_t   = core::MakeTensor(x_f16.data(), kFloat16, 4, xs_dims.data());
        DLTensor               b_deq_t   = core::MakeTensor(bias_f.data(), kFloat32, 1, b_shape.data());
        DLTensor               ds_t      = core::MakeTensor(deq_scale.data(), kFloat32, 1, b_shape.data());
        DLTensor               xs_good_t = core::MakeTensor(&xs_good, kFloat32, 1, s1_shape.data());
        DLTensor               xs_bad_t  = core::MakeTensor(&xs_bad, kFloat32, 1, s1_shape.data());
        DLTensor               xz_t      = core::MakeTensor(&xz_val, kInt8, 1, s1_shape.data());
        DLTensor               y_f16_t   = core::MakeTensor(y_f16.data(), kFloat16, 3, ys_dims.data());

        PirItems fx;
        auto *   ctx    = pir::IrContext::Instance();
        auto     mk_arr = [&](const std::vector<int64_t> & vals) {
            std::vector<pir::Attribute> elems;
            for (int64_t v : vals) {
                elems.push_back(pir::Int64Attribute::get(ctx, v));
            }
            return pir::ArrayAttribute::get(ctx, elems);
        };
        pir::AttributeMap op_attrs{
            { "logical_weight_shape", mk_arr({ kOc, kIc, kP, kP }) },
            { "merge_factors", mk_arr({}) },
            { "data_format", pir::StrAttribute::get(ctx, "NHWC") },
            { "output_format", pir::StrAttribute::get(ctx, "NLC") },
            { "mb", pir::Int64Attribute::get(ctx, mb) },
            { "nb", pir::Int64Attribute::get(ctx, nb) },
            { "kb", pir::Int64Attribute::get(ctx, kb) },
            { "perm_inner", pir::BoolAttribute::get(ctx, false) },
            { "epilogue", pir::Int64Attribute::get(ctx, int64_t(EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)) },
            { "precision", pir::StrAttribute::get(ctx, "int8") },
            { "has_residual", pir::BoolAttribute::get(ctx, false) },
        };
        auto item = fx.Wire("pd_op.patch_embed_mmt4d",
                            { &x_f16_t, &w_t, &b_deq_t, &pad_t, nullptr, &ds_t, &cs_t, nullptr, &xs_good_t, &xz_t },
                            { &y_f16_t }, { 1, 2, 3, 5, 6, 8, 9 }, op_attrs);

        std::vector<framework::SpineTensorInfo> infos(10);
        infos[0] = framework::SpineTensorInfo(kFloat16, { kN, kH, kW, kIc });
        infos[1] = framework::SpineTensorInfo(kInt8, { 1, nc, kc, nb, kb });
        infos[2] = framework::SpineTensorInfo(kFloat32, { kOc });
        infos[3] = framework::SpineTensorInfo(kInt8, { kc * kb });
        infos[5] = framework::SpineTensorInfo(kFloat32, { kOc });
        infos[6] = framework::SpineTensorInfo(kInt32, { nc, nb });
        infos[8] = framework::SpineTensorInfo(kFloat32, { 1 });
        infos[9] = framework::SpineTensorInfo(kInt8, { 1 });
        const framework::SpineTensorInfo out_info(kFloat16, { kN, 4, kOc });

        operator_impl::NativeKernelOptions opts{};
        opts.arch             = arch;
        opts.workers          = 2;
        opts.shared_mem_bytes = 384U * 1024U;
        auto dispatch         = operator_impl::CreatePatchEmbedDispatch(*item, infos, out_info, opts);
        dispatch->ReDispatch(*item, infos, out_info, opts);
        std::vector<uint8_t> ws_buf(dispatch->WorkspaceBytes(), 0);

        // Non-positive runtime x_scale MUST throw.
        std::vector<DLTensor *> bad_ins{ &x_f16_t, &w_t,  &b_deq_t, &pad_t,    nullptr,
                                         &ds_t,    &cs_t, nullptr,  &xs_bad_t, &xz_t };
        std::vector<DLTensor *> outs{ &y_f16_t };
        EXPECT_THROW(dispatch->Run(bad_ins, outs, ws_buf.data(), 0, 2, nullptr), std::exception);

        // Valid FP16 -> INT8 -> FP16 dequant run matches reference.
        std::vector<DLTensor *> good_ins{ &x_f16_t, &w_t,  &b_deq_t, &pad_t,     nullptr,
                                          &ds_t,    &cs_t, nullptr,  &xs_good_t, &xz_t };
        for (int64_t wid = 0; wid < 2; ++wid) {
            ASSERT_NO_THROW(dispatch->Run(good_ins, outs, ws_buf.data(), wid, 2, nullptr));
        }
        const auto ref = ReferenceInt8PatchEmbed(x_q_from_f16, kN, kH, kW, kIc, /*nhwc=*/true, kXs, kXz, w_q, ws_f, kOc,
                                                 kP, kP, bias_f, /*requant=*/false, 1.0f, 0);
        for (size_t i = 0; i < ref.size(); ++i) {
            EXPECT_NEAR(static_cast<float>(y_f16[i]), ref[i], 2e-2) << "FP16->INT8->FP16 mismatch at " << i;
        }
    }
}

TEST(OperatorPatchEmbed, Int8DirectPackMultiPanelRoundingSpeQuantizeAndContracts) {
    namespace pe             = mlir::speir::speoperator::patch_embed_detail;
    namespace sk_ext         = mlir::speir::spekernel_ext::scalar;
    const auto       backend = spert::backend_info(spert::default_backend());
    SpineArchInfoDef arch_info{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch_info, static_cast<SpineCoreArchID>(backend.core_arch_id));
    const uint64_t arch   = arch_info.value;
    const auto     kInt8  = core::dtype::kInt8;
    const auto     kInt32 = core::dtype::kInt32;
    const auto     kF32   = core::dtype::kFloat32;

    // 1. Multi-panel cross-image direct-pack equivalence (4x4 plane & 16x16 line)
    //    vs generic path + single-worker & multi-worker + TCM/DDR fallback + guard pages.
    auto check_direct_vs_generic = [&](int64_t p, pe::PackMode expected_mode) {
        constexpr int64_t kN  = 2;
        constexpr int64_t kHp = 3;
        constexpr int64_t kWp = 11;  // 2 * 3 * 11 = 66 tokens (> 4 panels for mb=16, > 8 panels for mb=8)
        constexpr int64_t kIc = 3;
        constexpr int64_t kOc = 33;  // non-multiple of nb (tail OC)
        const int64_t     kH  = kHp * p;
        const int64_t     kW  = kWp * p;
        const int64_t     kK  = kIc * p * p;

        int64_t        mb = 16, nb = 32, kb = 16;
        pe::Attributes probe_attrs{};
        probe_attrs.ph       = p;
        probe_attrs.pw       = p;
        probe_attrs.ic       = kIc;
        probe_attrs.oc       = kOc;
        probe_attrs.mb       = mb;
        probe_attrs.nb       = nb;
        probe_attrs.kb       = kb;
        probe_attrs.nhwc     = false;
        probe_attrs.epilogue = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;
        pe::Selection probe_sel{};
        if (pe::Select(probe_attrs, kInt8, kInt8, arch, &probe_sel) != nullptr) {
            mb = 8;
            nb = 16;
            kb = 8;
            if (expected_mode == pe::PackMode::kDirectNchwF32ToI8Line) {
                expected_mode = (p == kb) ? pe::PackMode::kDirectNchwF32ToI8Line : pe::PackMode::kGeneric;
            } else {
                expected_mode =
                    (p * p == kb && p == 4) ? pe::PackMode::kDirectNchwF32ToI8Plane : pe::PackMode::kGeneric;
            }
        }
        const int64_t nc = (kOc + nb - 1) / nb;
        const int64_t kc = (kK + kb - 1) / kb;

        constexpr float  kXs = 1.0f / 7.0f;  // tests double-reciprocal precision
        constexpr int8_t kXz = -13;
        constexpr float  kOs = 0.045f;
        constexpr int8_t kOz = 9;

        std::vector<float> x_nchw(static_cast<size_t>(kN * kIc * kH * kW));
        for (size_t i = 0; i < x_nchw.size(); ++i) {
            x_nchw[i] = static_cast<float>(static_cast<int>((i * 29 + 7) % 101) - 50) * 0.125f;
        }
        x_nchw[0]                     = std::numeric_limits<float>::quiet_NaN();
        x_nchw[1]                     = std::numeric_limits<float>::infinity();
        x_nchw[2]                     = -std::numeric_limits<float>::infinity();
        x_nchw[3]                     = 0.5f * kXs;
        x_nchw[x_nchw.size() / 2 + 5] = 1.5f * kXs;

        std::vector<int8_t>  w_packed(static_cast<size_t>(nc * kc * nb * kb), 0);
        std::vector<int32_t> col_sum(static_cast<size_t>(nc * nb), 0);
        for (int64_t o = 0; o < kOc; ++o) {
            int32_t wsum = 0;
            for (int64_t kk = 0; kk < kK; ++kk) {
                const int8_t wv = static_cast<int8_t>(static_cast<int>(((o * 17 + kk * 13) % 15) - 7));
                w_packed[static_cast<size_t>((((o / nb) * kc + (kk / kb)) * nb + (o % nb)) * kb + (kk % kb))] = wv;
                wsum += static_cast<int32_t>(wv);
            }
            col_sum[static_cast<size_t>(o)] = -static_cast<int32_t>(kXz) * wsum;
        }
        std::vector<float> q_scale(kOc), bias_norm(kOc);
        for (int64_t o = 0; o < kOc; ++o) {
            q_scale[static_cast<size_t>(o)]   = (kXs * (0.01f + 0.0005f * static_cast<float>(o % 7))) / kOs;
            bias_norm[static_cast<size_t>(o)] = (0.05f * static_cast<float>((o % 9) - 4)) / kOs;
        }
        std::vector<int8_t> pad_i8(1, kXz);  // 1-element pad verified safe for spe_pack_v2
        float               xs_v = kXs;
        int8_t              xz_v = kXz, oz_v = kOz;

        std::array<int64_t, 4> x_dims{ kN, kIc, kH, kW };
        std::array<int64_t, 4> w_dims{ nc, kc, nb, kb };
        std::array<int64_t, 1> oc_dims{ kOc };
        std::array<int64_t, 1> p1_dims{ 1 };
        std::array<int64_t, 2> cs_dims{ nc, nb };
        std::array<int64_t, 3> y_dims{ kN, kHp * kWp, kOc };
        DLTensor               x_t   = core::MakeTensor(x_nchw.data(), kF32, 4, x_dims.data());
        DLTensor               w_t   = core::MakeTensor(w_packed.data(), kInt8, 4, w_dims.data());
        DLTensor               b_t   = core::MakeTensor(bias_norm.data(), kF32, 1, oc_dims.data());
        DLTensor               pad_t = core::MakeTensor(pad_i8.data(), kInt8, 1, p1_dims.data());
        DLTensor               qs_t  = core::MakeTensor(q_scale.data(), kF32, 1, oc_dims.data());
        DLTensor               cs_t  = core::MakeTensor(col_sum.data(), kInt32, 2, cs_dims.data());
        DLTensor               oz_t  = core::MakeTensor(&oz_v, kInt8, 1, p1_dims.data());
        DLTensor               xs_t  = core::MakeTensor(&xs_v, kF32, 1, p1_dims.data());
        DLTensor               xz_t  = core::MakeTensor(&xz_v, kInt8, 1, p1_dims.data());

        // Reference via pitched NCHW (forces generic gather + spe_pack_v2 because compact_io == false).
        PitchedTensor       x_pitched(kF32, { kN, kIc, kH, kW }, /*gap=*/3);
        PitchedTensor       y_pitched(kInt8, { kN, kHp * kWp, kOc }, /*gap=*/5);
        std::vector<double> x_dbl(x_nchw.begin(), x_nchw.end());
        x_pitched.Fill(x_dbl);

        pe::Attributes attrs{};
        attrs.ph          = p;
        attrs.pw          = p;
        attrs.ic          = kIc;
        attrs.oc          = kOc;
        attrs.mb          = mb;
        attrs.nb          = nb;
        attrs.kb          = kb;
        attrs.nhwc        = false;
        attrs.output_kind = 0;
        attrs.epilogue    = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;

        pe::Selection sel{};
        ASSERT_EQ(pe::Select(attrs, kInt8, kInt8, arch, &sel), nullptr);

        spert::Stream cc_stream(spert::default_backend(), 1);
        ASSERT_TRUE(cc_stream.valid());
        auto run_on_cc = [&](auto && fn) {
            auto f = cc_stream.launch(spert::Grid(1), [&](spert::Context *) { fn(); });
            ASSERT_TRUE(f.valid() && f.sync() == spert::Status::Ok);
        };

        // Generic run (pitched I/O -> PackMode::kGeneric).
        const std::array<DLTensor, 9> gen_descs{ x_pitched.view, w_t, b_t, pad_t, qs_t, cs_t, oz_t, xs_t, xz_t };
        mlir::speir::speoperator::workspace_detail::Prepared<pe::Context> gen_prep{};
        ASSERT_EQ(pe::BindPlan(sel, gen_descs.data(), gen_descs.size(), y_pitched.view, /*workers=*/1, &gen_prep, 0),
                  nullptr);
        EXPECT_EQ(gen_prep.context.pack_mode, pe::PackMode::kGeneric);
        std::vector<uint8_t>            gen_ws(gen_prep.worker_bytes, 0);
        const std::array<DLTensor *, 9> gen_ptrs{
            &x_pitched.view, &w_t, &b_t, &pad_t, &qs_t, &cs_t, &oz_t, &xs_t, &xz_t
        };
        run_on_cc([&]() {
            pe::Forward(gen_prep.context, gen_ptrs.data(), y_pitched.view, 0, 1, spert::SharedBufferView{},
                        gen_ws.data());
        });
        x_pitched.ExpectGuardsIntact();
        y_pitched.ExpectGuardsIntact();
        const auto gen_out = y_pitched.ReadLogical();

        // Direct run across 1 worker (multi-panel single thread) and 4 workers, with and without TCM.
        for (int64_t workers : { int64_t(1), int64_t(4) }) {
            for (size_t tcm_sz : { size_t(0), size_t(384U * 1024U) }) {
                std::vector<int8_t>           y_dir(static_cast<size_t>(kN * kHp * kWp * kOc), 0);
                DLTensor                      y_t = core::MakeTensor(y_dir.data(), kInt8, 3, y_dims.data());
                const std::array<DLTensor, 9> dir_descs{ x_t, w_t, b_t, pad_t, qs_t, cs_t, oz_t, xs_t, xz_t };
                mlir::speir::speoperator::workspace_detail::Prepared<pe::Context> dir_prep{};
                ASSERT_EQ(pe::BindPlan(sel, dir_descs.data(), dir_descs.size(), y_t, workers, &dir_prep, tcm_sz),
                          nullptr);
                EXPECT_EQ(dir_prep.context.pack_mode, expected_mode);
                std::vector<uint8_t>            dir_ws(dir_prep.worker_bytes * static_cast<size_t>(workers), 0);
                std::vector<uint8_t>            fake_tcm(tcm_sz, 0);
                const std::array<DLTensor *, 9> dir_ptrs{ &x_t, &w_t, &b_t, &pad_t, &qs_t, &cs_t, &oz_t, &xs_t, &xz_t };
                run_on_cc([&]() {
                    for (int64_t wid = 0; wid < workers; ++wid) {
                        spert::SharedBufferView sv = tcm_sz ?
                                                         spert::SharedBufferView{ fake_tcm.data(), fake_tcm.size() } :
                                                         spert::SharedBufferView{};
                        pe::Forward(dir_prep.context, dir_ptrs.data(), y_t, wid, workers, sv,
                                    dir_ws.data() + static_cast<size_t>(wid) * dir_prep.worker_bytes);
                    }
                });
                ASSERT_EQ(y_dir.size(), gen_out.size());
                for (size_t i = 0; i < y_dir.size(); ++i) {
                    EXPECT_EQ(static_cast<int>(y_dir[i]), static_cast<int>(gen_out[i]))
                        << "direct vs generic mismatch p=" << p << " workers=" << workers << " tcm=" << tcm_sz
                        << " idx=" << i;
                }
            }
        }
    };
    check_direct_vs_generic(4, pe::PackMode::kDirectNchwF32ToI8Plane);
    check_direct_vs_generic(16, pe::PackMode::kDirectNchwF32ToI8Line);

    // 2. Bit-exact match against actual spe_quantize_2d + FE_UPWARD invariance
    //    (contiguous vs pitched) + K=9 tail-K with 1-element pad + in-place residual alias.
    {
        constexpr int64_t kN = 1, kH = 3, kW = 2, kIc = 3, kPh = 3, kPw = 1, kOc = 9;
        constexpr int64_t kK  = kIc * kPh * kPw;  // K=9 (tail K for both kb=8 and kb=16)
        constexpr float   kXs = 7.0f;             // tests 45.5f * float(1.0 / 7.0) == spe_quantize_2d
        constexpr int8_t  kXz = -128;             // extreme zp

        std::vector<float> x_vals{
            0.5f * kXs,
            1.5f * kXs,
            -0.5f * kXs,
            -1.5f * kXs,
            45.5f,
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
            2.5f * kXs,
            3.5f * kXs,
            -2.5f * kXs,
            10000.0f,
            -10000.0f,
            0.0f,
            -0.0f,
            7.0f * 127.0f,
            7.0f * 255.0f,
            7.0f * 128.0f,
        };
        ASSERT_EQ(x_vals.size(), static_cast<size_t>(kN * kH * kW * kIc));

        // Ground-truth quantized inputs from actual spe_quantize_2d (under default FE_TONEAREST).
        std::vector<int8_t> expected_q(x_vals.size(), 0);
        sk_ext::spe_quantize_2d<float, int8_t>(x_vals.data(), 0, static_cast<int64_t>(x_vals.size()), expected_q.data(),
                                               0, static_cast<int64_t>(x_vals.size()), 1,
                                               static_cast<int64_t>(x_vals.size()), kXs, kXz);

        int64_t              mb = 8, nb = 16, kb = 8;
        const int64_t        nc = (kOc + nb - 1) / nb;
        const int64_t        kc = (kK + kb - 1) / kb;
        std::vector<int8_t>  w_packed(static_cast<size_t>(nc * kc * nb * kb), 0);
        std::vector<int32_t> col_sum(static_cast<size_t>(nc * nb), 0);
        for (int64_t o = 0; o < kOc; ++o) {
            w_packed[static_cast<size_t>((((o / nb) * kc + (o / kb)) * nb + (o % nb)) * kb + (o % kb))] = 1;
            col_sum[static_cast<size_t>(o)] = -static_cast<int32_t>(kXz) * 1;
        }
        std::vector<float>  scale_one(kOc, 1.0f), bias_zero(kOc, 0.0f);
        std::vector<int8_t> pad_one(1, kXz);
        float               xs_v = kXs;
        int8_t              xz_v = kXz;

        std::array<int64_t, 5> w_dims{ 1, nc, kc, nb, kb };
        std::array<int64_t, 1> oc_dims{ kOc };
        std::array<int64_t, 1> p1_dims{ 1 };
        std::array<int64_t, 2> cs_dims{ nc, nb };
        DLTensor               w_t   = core::MakeTensor(w_packed.data(), kInt8, 5, w_dims.data());
        DLTensor               b_t   = core::MakeTensor(bias_zero.data(), kF32, 1, oc_dims.data());
        DLTensor               pad_t = core::MakeTensor(pad_one.data(), kInt8, 1, p1_dims.data());
        DLTensor               ds_t  = core::MakeTensor(scale_one.data(), kF32, 1, oc_dims.data());
        DLTensor               cs_t  = core::MakeTensor(col_sum.data(), kInt32, 2, cs_dims.data());
        DLTensor               xs_t  = core::MakeTensor(&xs_v, kF32, 1, p1_dims.data());
        DLTensor               xz_t  = core::MakeTensor(&xz_v, kInt8, 1, p1_dims.data());

        // First verify bit-exact parity with spe_quantize_2d under default FE_TONEAREST (scale=7.0).
        pe::Attributes attrs{};
        attrs.ph           = kPh;
        attrs.pw           = kPw;
        attrs.ic           = kIc;
        attrs.oc           = kOc;
        attrs.mb           = mb;
        attrs.nb           = nb;
        attrs.kb           = kb;
        attrs.nhwc         = true;
        attrs.has_residual = true;
        attrs.output_kind  = 0;  // NLC [1, 2, 9]
        attrs.epilogue     = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT;

        pe::Selection sel{};
        ASSERT_EQ(pe::Select(attrs, kInt8, kF32, arch, &sel), nullptr);

        PitchedTensor       x_pit(kF32, { kN, kH, kW, kIc }, /*gap=*/3);
        std::vector<double> x_d(x_vals.begin(), x_vals.end());
        x_pit.Fill(x_d);
        std::vector<float>     y_buf(static_cast<size_t>(2 * kOc), 0.25f);
        std::array<int64_t, 3> y_dims{ kN, 2, kOc };
        DLTensor               y_t = core::MakeTensor(y_buf.data(), kF32, 3, y_dims.data());

        spert::Stream cc_stream2(spert::default_backend(), 1);
        ASSERT_TRUE(cc_stream2.valid());
        auto run_on_cc2 = [&](auto && fn) {
            auto f = cc_stream2.launch(spert::Grid(1), [&](spert::Context *) { fn(); });
            ASSERT_TRUE(f.valid() && f.sync() == spert::Status::Ok);
        };

        const std::array<DLTensor, 9> descs{ x_pit.view, w_t, b_t, pad_t, y_t, ds_t, cs_t, xs_t, xz_t };
        mlir::speir::speoperator::workspace_detail::Prepared<pe::Context> prep{};
        ASSERT_EQ(pe::BindPlan(sel, descs.data(), descs.size(), y_t, /*workers=*/1, &prep, 0), nullptr);
        std::vector<uint8_t>            ws(prep.worker_bytes, 0);
        const std::array<DLTensor *, 9> ptrs{ &x_pit.view, &w_t, &b_t, &pad_t, &y_t, &ds_t, &cs_t, &xs_t, &xz_t };
        run_on_cc2([&]() { pe::Forward(prep.context, ptrs.data(), y_t, 0, 1, spert::SharedBufferView{}, ws.data()); });

        x_pit.ExpectGuardsIntact();
        for (int64_t tok = 0; tok < 2; ++tok) {
            for (int64_t o = 0; o < kOc; ++o) {
                const int64_t kh  = o / kIc;
                const int64_t ch  = o % kIc;
                const size_t  idx = static_cast<size_t>((kh * kW + tok) * kIc + ch);
                const float   exp = static_cast<float>(static_cast<int32_t>(expected_q[idx]) - kXz) + 0.25f;
                EXPECT_FLOAT_EQ(y_buf[static_cast<size_t>(tok * kOc + o)], exp)
                    << "spe_quantize_2d parity failed at tok=" << tok << " o=" << o;
            }
        }

        // Next verify ties-to-even invariance under FE_UPWARD with exact scale=1.0 on pitched scalar path.
        std::vector<float> half_ties{
            0.5f,  1.5f, -0.5f, -1.5f, 2.5f,  -2.5f, 3.5f, -3.5f, 0.0f,
            -0.0f, 4.5f, -4.5f, 5.5f,  -5.5f, 6.5f,  7.5f, 8.5f,  9.5f,
        };
        std::vector<int8_t> expected_ties(half_ties.size(), 0);
        sk_ext::spe_quantize_2d<float, int8_t>(half_ties.data(), 0, static_cast<int64_t>(half_ties.size()),
                                               expected_ties.data(), 0, static_cast<int64_t>(half_ties.size()), 1,
                                               static_cast<int64_t>(half_ties.size()), 1.0f, kXz);
        xs_v = 1.0f;
        std::vector<double> half_d(half_ties.begin(), half_ties.end());
        x_pit.Fill(half_d);
        std::fill(y_buf.begin(), y_buf.end(), 0.0f);
        int set_rm_rc = -1;
        run_on_cc2([&]() {
            const int saved_rm = std::fegetround();
            set_rm_rc          = std::fesetround(FE_UPWARD);
            pe::Forward(prep.context, ptrs.data(), y_t, 0, 1, spert::SharedBufferView{}, ws.data());
            std::fesetround(saved_rm);
        });
        ASSERT_EQ(set_rm_rc, 0);
        for (int64_t tok = 0; tok < 2; ++tok) {
            for (int64_t o = 0; o < kOc; ++o) {
                const int64_t kh  = o / kIc;
                const int64_t ch  = o % kIc;
                const size_t  idx = static_cast<size_t>((kh * kW + tok) * kIc + ch);
                const float   exp = static_cast<float>(static_cast<int32_t>(expected_ties[idx]) - kXz);
                EXPECT_FLOAT_EQ(y_buf[static_cast<size_t>(tok * kOc + o)], exp)
                    << "FE_UPWARD ties-to-even mismatch at tok=" << tok << " o=" << o;
            }
        }
    }

    // 3. PIR vs BindPlan/Select ABI alignment:
    //    - 0-D channel vector rejected by ValidatePatchEmbedMmt4d.
    //    - Float precision with quantized epilogue rejected by both ValidatePatchEmbedMmt4d and Select.
    {
        auto * ctx    = pir::IrContext::Instance();
        auto   f32    = pir::Float32Type::get(ctx);
        auto   i8     = pir::Int8Type::get(ctx);
        auto   i32    = pir::Int32Type::get(ctx);
        auto   make_t = [&](pir::Type dt, const std::vector<int64_t> & d) -> pir::Type {
            return pir::DenseTensorType::get(ctx, dt, ::common::make_ddim(d));
        };
        auto mk_arr = [&](const std::vector<int64_t> & vals) {
            std::vector<pir::Attribute> elems;
            for (int64_t v : vals) {
                elems.push_back(pir::Int64Attribute::get(ctx, v));
            }
            return pir::ArrayAttribute::get(ctx, elems);
        };

        pir::AttributeMap float_bad_ep{
            { "logical_weight_shape", mk_arr({ 1, 3, 2, 2 }) },
            { "merge_factors", mk_arr({}) },
            { "data_format", pir::StrAttribute::get(ctx, "NHWC") },
            { "output_format", pir::StrAttribute::get(ctx, "NLC") },
            { "mb", pir::Int64Attribute::get(ctx, 8) },
            { "nb", pir::Int64Attribute::get(ctx, 8) },
            { "kb", pir::Int64Attribute::get(ctx, 8) },
            { "perm_inner", pir::BoolAttribute::get(ctx, false) },
            { "epilogue", pir::Int64Attribute::get(ctx, int64_t(EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)) },
            { "precision", pir::StrAttribute::get(ctx, "float") },
            { "has_residual", pir::BoolAttribute::get(ctx, false) },
        };
        std::vector<pir::Type> float_ins(10);
        float_ins[0] = make_t(f32, { 1, 2, 2, 3 });
        float_ins[1] = make_t(f32, { 1, 1, 2, 8, 8 });
        float_ins[2] = make_t(f32, { 1 });
        float_ins[3] = make_t(f32, { 16 });
        EXPECT_THROW(paddle::dialect::ValidatePatchEmbedMmt4d(float_ins, float_bad_ep, true), std::exception);

        pe::Attributes bad_sel_attrs{};
        bad_sel_attrs.ph       = 2;
        bad_sel_attrs.pw       = 2;
        bad_sel_attrs.ic       = 3;
        bad_sel_attrs.oc       = 1;
        bad_sel_attrs.mb       = 8;
        bad_sel_attrs.nb       = 8;
        bad_sel_attrs.kb       = 8;
        bad_sel_attrs.epilogue = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;
        pe::Selection bad_sel{};
        EXPECT_NE(pe::Select(bad_sel_attrs, kF32, kF32, arch, &bad_sel), nullptr);

        pir::AttributeMap int8_0d_attrs{
            { "logical_weight_shape", mk_arr({ 1, 3, 2, 2 }) },
            { "merge_factors", mk_arr({}) },
            { "data_format", pir::StrAttribute::get(ctx, "NHWC") },
            { "output_format", pir::StrAttribute::get(ctx, "NLC") },
            { "mb", pir::Int64Attribute::get(ctx, 8) },
            { "nb", pir::Int64Attribute::get(ctx, 8) },
            { "kb", pir::Int64Attribute::get(ctx, 8) },
            { "perm_inner", pir::BoolAttribute::get(ctx, false) },
            { "epilogue", pir::Int64Attribute::get(ctx, int64_t(EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)) },
            { "precision", pir::StrAttribute::get(ctx, "int8") },
            { "has_residual", pir::BoolAttribute::get(ctx, false) },
        };
        std::vector<pir::Type> int8_ins(10);
        int8_ins[0] = make_t(i8, { 1, 2, 2, 3 });
        int8_ins[1] = make_t(i8, { 1, 1, 2, 8, 8 });
        int8_ins[2] = make_t(f32, {});  // 0-D scalar bias!
        int8_ins[3] = make_t(i8, { 16 });
        int8_ins[5] = make_t(f32, { 1 });
        int8_ins[6] = make_t(i32, { 1 });
        EXPECT_THROW(paddle::dialect::ValidatePatchEmbedMmt4d(int8_ins, int8_0d_attrs, true), std::exception);
    }
}

TEST(OperatorPatchEmbed, ReducedTcmRuntimeFallbackAndFullWorkerAPin) {
    namespace pe      = mlir::speir::speoperator::patch_embed_detail;
    namespace ws_det  = mlir::speir::speoperator::workspace_detail;
    constexpr auto kF = ::spacemit::core::dtype::kFloat32;

    SpineArchInfoDef k3_arch{};
    SpineCoreInfo::GetSpineCoreArchInfo(k3_arch, SpineCoreArchID::CoreArchA100);
    // Select on host/target default arch for execution, and test TCM planning on a TCM-enabled selection.
    const auto       backend = spert::backend_info(spert::default_backend());
    SpineArchInfoDef run_arch{};
    SpineCoreInfo::GetSpineCoreArchInfo(run_arch, static_cast<SpineCoreArchID>(backend.core_arch_id));

    constexpr int64_t kH = 32, kW = 32, kIc = 3, kP = 4, kOc = 48;
    constexpr int64_t kMb = 8, kNb = 16, kKb = 8;
    constexpr int64_t kK  = kIc * kP * kP;
    constexpr int64_t kNc = kOc / kNb;
    constexpr int64_t kKc = (kK + kKb - 1) / kKb;

    pe::Attributes attrs{};
    attrs.ph          = kP;
    attrs.pw          = kP;
    attrs.ic          = kIc;
    attrs.oc          = kOc;
    attrs.mb          = kMb;
    attrs.nb          = kNb;
    attrs.kb          = kKb;
    attrs.perm_inner  = true;
    attrs.nhwc        = false;
    attrs.output_kind = 0;
    attrs.epilogue    = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;

    pe::Selection sel{};
    ASSERT_EQ(pe::Select(attrs, kF, kF, run_arch.value, &sel), nullptr);
    sel.use_hw_tcm = true;  // Exercise TCM layout & runtime shrinking deterministically on x86 and K3.

    std::vector<float> x(static_cast<size_t>(kIc * kH * kW));
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.125f;
    }
    std::vector<float> w_packed(static_cast<size_t>(kNc * kKc * kKb * kNb));
    for (size_t i = 0; i < w_packed.size(); ++i) {
        w_packed[i] = static_cast<float>(static_cast<int>((i * 7) % 13) - 6) * 0.0625f;
    }
    std::vector<float> bias(kOc, 0.25f);
    std::vector<float> pad(kK, 0.0f);
    std::vector<float> y_ref(static_cast<size_t>((kH / kP) * (kW / kP) * kOc), 0.0f);

    int64_t  x_shape[4] = { 1, kIc, kH, kW };
    int64_t  w_shape[4] = { kNc, kKc, kKb, kNb };
    int64_t  b_shape[1] = { kOc };
    int64_t  p_shape[1] = { kK };
    int64_t  y_shape[3] = { 1, (kH / kP) * (kW / kP), kOc };
    DLTensor ins[4]     = {
        DLTensor{ x.data(),        DLDevice{ kDLCPU, 0 }, 4, kF, x_shape, nullptr, 0 },
        DLTensor{ w_packed.data(), DLDevice{ kDLCPU, 0 }, 4, kF, w_shape, nullptr, 0 },
        DLTensor{ bias.data(),     DLDevice{ kDLCPU, 0 }, 1, kF, b_shape, nullptr, 0 },
        DLTensor{ pad.data(),      DLDevice{ kDLCPU, 0 }, 1, kF, p_shape, nullptr, 0 },
    };
    const DLTensor * ins_p[4] = { &ins[0], &ins[1], &ins[2], &ins[3] };
    DLTensor         out_ref{
        y_ref.data(), DLDevice{ kDLCPU, 0 },
         3, kF, y_shape, nullptr, 0
    };

    spert::Stream cc_stream(spert::default_backend(), 1);
    ASSERT_TRUE(cc_stream.valid());
    auto run_on_cc = [&](auto && fn) {
        auto f = cc_stream.launch(spert::Grid(1), [&](spert::Context *) { fn(); });
        ASSERT_TRUE(f.valid() && f.sync() == spert::Status::Ok);
    };

    // 1. Reference DDR-only plan.
    ws_det::Prepared<pe::Context> ddr_prep{};
    ASSERT_EQ(pe::BindPlan(sel, ins, 4, out_ref, /*workers=*/2, &ddr_prep, /*shared_mem_bytes=*/0), nullptr);
    std::vector<uint8_t> ddr_ws(2U * ddr_prep.worker_bytes, 0);
    run_on_cc([&]() {
        for (int64_t tid = 0; tid < 2; ++tid) {
            pe::Forward(ddr_prep.context, ins_p, out_ref, tid, 2, { nullptr, 0 },
                        ddr_ws.data() + static_cast<size_t>(tid) * ddr_prep.worker_bytes);
        }
    });

    // 2. Plan with full TCM (stages fixed + A + >=2 B blocks), then execute under reduced runtime shared buffers:
    //    (a) full TCM, (b) shrunk to 1 B block, (c) shrunk to fixed + A only (B streamed from DDR).
    ws_det::Prepared<pe::Context> full_prep{};
    ASSERT_EQ(pe::BindPlan(sel, ins, 4, out_ref, /*workers=*/2, &full_prep, /*shared_mem_bytes=*/128U * 1024U),
              nullptr);
    ASSERT_TRUE(full_prep.context.stage_a_in_tcm);
    ASSERT_TRUE(full_prep.context.stage_b_in_tcm);
    ASSERT_GT(full_prep.context.tcm_b_offset, 0U);
    ASSERT_GT(full_prep.context.n_tile_blocks, 1);

    const size_t tcm_sizes[3] = {
        full_prep.context.tcm_bytes + 64U,
        full_prep.context.tcm_b_offset + static_cast<size_t>(full_prep.context.b_row_bytes) + 64U,
        full_prep.context.tcm_b_offset + 64U,
    };
    for (size_t sz : tcm_sizes) {
        std::vector<float> y_got(y_ref.size(), -99.0f);
        DLTensor           out_got{
            y_got.data(), DLDevice{ kDLCPU, 0 },
             3, kF, y_shape, nullptr, 0
        };
        std::vector<uint8_t> ws(2U * full_prep.worker_bytes, 0);
        std::vector<uint8_t> tcm(sz, 0);
        run_on_cc([&]() {
            for (int64_t tid = 0; tid < 2; ++tid) {
                pe::Forward(full_prep.context, ins_p, out_got, tid, 2, { tcm.data(), tcm.size() },
                            ws.data() + static_cast<size_t>(tid) * full_prep.worker_bytes);
            }
        });
        EXPECT_EQ(y_got, y_ref);
    }

    // 3. Budget where full worker A fits in TCM but full worker A + 2 B blocks does not -> pins A, streams B.
    const size_t                  fixed_and_a = full_prep.context.tcm_b_offset;
    const size_t                  a_only_cap  = fixed_and_a + static_cast<size_t>(full_prep.context.b_row_bytes) + 128U;
    ws_det::Prepared<pe::Context> pin_a_prep{};
    ASSERT_EQ(pe::BindPlan(sel, ins, 4, out_ref, /*workers=*/2, &pin_a_prep, a_only_cap), nullptr);
    EXPECT_TRUE(pin_a_prep.context.stage_a_in_tcm);
    EXPECT_FALSE(pin_a_prep.context.stage_b_in_tcm);
    EXPECT_FALSE(pin_a_prep.context.use_a_cache);
    EXPECT_EQ(pin_a_prep.context.m_tile_blocks, 4);
    EXPECT_EQ(pin_a_prep.context.n_tile_blocks, kNc);

    std::vector<float> y_pin_a(y_ref.size(), -99.0f);
    DLTensor           out_pin_a{
        y_pin_a.data(), DLDevice{ kDLCPU, 0 },
         3, kF, y_shape, nullptr, 0
    };
    std::vector<uint8_t> ws_pin_a(2U * pin_a_prep.worker_bytes, 0);
    std::vector<uint8_t> tcm_pin_a(pin_a_prep.context.tcm_bytes + 64U, 0);
    run_on_cc([&]() {
        for (int64_t tid = 0; tid < 2; ++tid) {
            pe::Forward(pin_a_prep.context, ins_p, out_pin_a, tid, 2, { tcm_pin_a.data(), tcm_pin_a.size() },
                        ws_pin_a.data() + static_cast<size_t>(tid) * pin_a_prep.worker_bytes);
        }
    });
    EXPECT_EQ(y_pin_a, y_ref);
}

TEST(OperatorPatchEmbed, Uint8NormFp16SubnormalFallbackAndNchwPerChannel) {
    using namespace core::dtype;
    namespace pe     = mlir::speir::speoperator::patch_embed_detail;
    namespace ws_det = mlir::speir::speoperator::workspace_detail;

    const auto       backend = spert::backend_info(spert::default_backend());
    SpineArchInfoDef arch_info{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch_info, static_cast<SpineCoreArchID>(backend.core_arch_id));
    const uint64_t arch = arch_info.value;

    // Exercise both:
    //  (a) subnormal FP16 scale (1e-6f -> forces FP32-FMA->FP16 fallback, use_fp16_norm_fma == false)
    //  (b) normal FP16 per-channel RGB scale on NCHW layout (use_fp16_norm_fma == true)
    constexpr int64_t kH = 8, kW = 8, kIc = 3, kP = 4, kOc = 16;
    int64_t           mb = 16, nb = 32, kb = 8;
    bool              perm = false;
    pe::Attributes    probe{};
    probe.ph          = kP;
    probe.pw          = kP;
    probe.ic          = kIc;
    probe.oc          = kOc;
    probe.mb          = mb;
    probe.nb          = nb;
    probe.kb          = kb;
    probe.perm_inner  = perm;
    probe.nhwc        = false;
    probe.output_kind = 0;
    probe.epilogue    = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
    pe::Selection probe_sel{};
    if (pe::Select(probe, kFloat16, kFloat16, arch, &probe_sel) != nullptr) {
        mb   = 8;
        nb   = 16;
        kb   = 8;
        perm = true;
    }

    const int64_t k  = kIc * kP * kP;
    const int64_t nc = (kOc + nb - 1) / nb;
    const int64_t kc = (k + kb - 1) / kb;

    const auto           w_vals = DeterministicFloat(static_cast<size_t>(kOc * kIc * kP * kP), 0.05, 5);
    const auto           b_vals = DeterministicFloat(static_cast<size_t>(kOc), 0.1, 2);
    const auto           u8_d   = DeterministicU8(static_cast<size_t>(kIc * kH * kW), 17);
    std::vector<uint8_t> u8(u8_d.size());
    for (size_t i = 0; i < u8.size(); ++i) {
        u8[i] = static_cast<uint8_t>(u8_d[i]);
    }
    std::vector<float>      b_f32(b_vals.begin(), b_vals.end());
    std::vector<_spe_fp16_> pad_f16(static_cast<size_t>(kc * kb), static_cast<_spe_fp16_>(0.0f));
    std::vector<_spe_fp16_> w_packed(static_cast<size_t>(nc * kc * nb * kb), static_cast<_spe_fp16_>(0.0f));
    for (int64_t o = 0; o < kOc; ++o) {
        const int64_t n_blk = o / nb;
        const int64_t n_in  = o % nb;
        for (int64_t c = 0; c < kIc; ++c) {
            for (int64_t kh = 0; kh < kP; ++kh) {
                for (int64_t kw = 0; kw < kP; ++kw) {
                    const int64_t kk    = (c * kP + kh) * kP + kw;
                    const int64_t k_blk = kk / kb;
                    const int64_t k_in  = kk % kb;
                    const size_t  src   = static_cast<size_t>((((o * kIc + c) * kP + kh) * kP) + kw);
                    const size_t  dst   = perm ? static_cast<size_t>((((n_blk * kc + k_blk) * kb + k_in) * nb) + n_in) :
                                                 static_cast<size_t>((((n_blk * kc + k_blk) * nb + n_in) * kb) + k_in);
                    w_packed[dst]       = static_cast<_spe_fp16_>(static_cast<float>(w_vals[src]));
                }
            }
        }
    }

    spert::Stream cc_stream(spert::default_backend(), 1);
    ASSERT_TRUE(cc_stream.valid());
    auto run_on_cc = [&](auto && fn) {
        auto f = cc_stream.launch(spert::Grid(1), [&](spert::Context *) { fn(); });
        ASSERT_TRUE(f.valid() && f.sync() == spert::Status::Ok);
    };

    for (bool subnormal_scale : { false, true }) {
        SCOPED_TRACE(subnormal_scale ? "subnormal_fp32_fallback" : "normal_fp16_fma");
        pe::Attributes attrs{};
        attrs.ph          = kP;
        attrs.pw          = kP;
        attrs.ic          = kIc;
        attrs.oc          = kOc;
        attrs.mb          = mb;
        attrs.nb          = nb;
        attrs.kb          = kb;
        attrs.perm_inner  = perm;
        attrs.nhwc        = false;
        attrs.output_kind = 0;
        attrs.epilogue    = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
        attrs.norm_count  = 3;
        if (subnormal_scale) {
            attrs.norm_scale[0] = 1e-6f;
            attrs.norm_scale[1] = 2e-6f;
            attrs.norm_scale[2] = 3e-6f;
            attrs.norm_bias[0]  = 0.5f;
            attrs.norm_bias[1]  = -0.25f;
            attrs.norm_bias[2]  = 0.75f;
        } else {
            attrs.norm_scale[0] = 1.0f / 58.395f;
            attrs.norm_scale[1] = 1.0f / 57.12f;
            attrs.norm_scale[2] = 1.0f / 57.375f;
            attrs.norm_bias[0]  = -123.675f / 58.395f;
            attrs.norm_bias[1]  = -116.28f / 57.12f;
            attrs.norm_bias[2]  = -103.53f / 57.375f;
        }

        pe::Selection sel{};
        ASSERT_EQ(pe::Select(attrs, kFloat16, kFloat16, arch, &sel), nullptr);

        std::array<int64_t, 4>  x_dims{ 1, kIc, kH, kW };
        std::array<int64_t, 4>  w_dims{ nc, kc, perm ? kb : nb, perm ? nb : kb };
        std::array<int64_t, 1>  oc_dims{ kOc };
        std::array<int64_t, 1>  p_dims{ kc * kb };
        std::array<int64_t, 3>  y_dims{ 1, 4, kOc };
        std::vector<_spe_fp16_> y_got(static_cast<size_t>(4 * kOc), static_cast<_spe_fp16_>(0.0f));

        DLTensor ins[4]{
            core::MakeTensor(u8.data(), kUInt8, 4, x_dims.data()),
            core::MakeTensor(w_packed.data(), kFloat16, 4, w_dims.data()),
            core::MakeTensor(b_f32.data(), kFloat32, 1, oc_dims.data()),
            core::MakeTensor(pad_f16.data(), kFloat16, 1, p_dims.data()),
        };
        const DLTensor * ins_p[4]{ &ins[0], &ins[1], &ins[2], &ins[3] };
        DLTensor         y_t = core::MakeTensor(y_got.data(), kFloat16, 3, y_dims.data());

        ws_det::Prepared<pe::Context> prep{};
        ASSERT_EQ(pe::BindPlan(sel, ins, 4, y_t, /*workers=*/1, &prep, 0), nullptr);
        EXPECT_EQ(prep.context.use_fp16_norm_fma, !subnormal_scale);

        std::vector<uint8_t> ws(prep.worker_bytes, 0);
        run_on_cc([&]() { pe::Forward(prep.context, ins_p, y_t, 0, 1, spert::SharedBufferView{}, ws.data()); });

        std::vector<double> norm_x(u8.size());
        for (int64_t c = 0; c < kIc; ++c) {
            for (int64_t i = 0; i < kH * kW; ++i) {
                const size_t idx = static_cast<size_t>(c * kH * kW + i);
                norm_x[idx]      = static_cast<double>(u8[idx]) * static_cast<double>(attrs.norm_scale[c]) +
                              static_cast<double>(attrs.norm_bias[c]);
            }
        }
        const auto ref = ReferencePatchEmbed(norm_x, 1, kH, kW, kIc, /*nhwc=*/false, w_vals, kOc, kP, kP, b_vals);
        for (size_t i = 0; i < ref.size(); ++i) {
            EXPECT_NEAR(static_cast<float>(y_got[i]), ref[i], 3e-2) << "idx=" << i;
        }
    }
}

}  // namespace spacemit::test
