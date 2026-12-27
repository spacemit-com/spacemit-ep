// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "optimizer_test_utils.h"
#include "paddle/cinn/backends/codegen_c_spine_ir.h"
#include "paddle/cinn/backends/kernel_abi.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/cinn/ir/ir.h"
#include "paddle/cinn/ir/lowered_func.h"
#include "paddle/cinn/ir/module.h"
#include "spe_kernel_op_types.h"

namespace spacemit::optimizer_test {
namespace {

using cinn::backends::CodeGenCSpine;
using cinn::backends::GetKernelAbi;
using cinn::backends::KernelAbi;
using cinn::backends::MakeTemplate;
using cinn::backends::SpineEmitCRequest;
namespace ir = cinn::ir;

ir::Expr MakeRawCall(const std::string & name, std::map<std::string, ir::attr_t> attrs) {
    return ir::Call::Make(cinn::common::Void(), name, {}, {}, ir::CallType::CINN, ir::FunctionRef(), 0,
                          std::move(attrs));
}

template <typename Fn> void ExpectThrowsContaining(Fn && fn, const std::string & needle) {
    try {
        fn();
        FAIL() << "Expected exception containing: " << needle;
    } catch (const std::exception & ex) {
        EXPECT_NE(std::string(ex.what()).find(needle), std::string::npos)
            << "Actual error: " << ex.what() << "\nExpected substring: " << needle;
    }
}

struct EntryCase {
    std::string                       name_space;
    std::string                       func_name;
    bool                              expect_null_maker;
    std::map<std::string, ir::attr_t> default_extra_attrs;
    std::string                       default_expected;
    std::map<std::string, ir::attr_t> explicit_extra_attrs;
    std::string                       explicit_expected;
};

std::map<std::string, ir::attr_t> BaseExplicitAttrs(const std::string &               name_space,
                                                    const std::string &               func_name,
                                                    std::map<std::string, ir::attr_t> extra) {
    std::map<std::string, ir::attr_t> attrs = {
        { "spe.name_space",      name_space                                         },
        { "spe.func_name",       func_name                                          },
        { "spe.dtype",           std::string("_spe_fp16_")                          },
        { "spe.lhs_dtype",       std::string("int8_t")                              },
        { "spe.rhs_dtype",       std::string("uint8_t")                             },
        { "spe.out_dtype",       std::string("int64_t")                             },
        { "spe.mb",              32                                                 },
        { "spe.nb",              17                                                 },
        { "spe.kb",              19                                                 },
        { "spe.kh",              5                                                  },
        { "spe.kw",              7                                                  },
        { "spe.sh",              2                                                  },
        { "spe.sw",              3                                                  },
        { "spe.dh",              4                                                  },
        { "spe.dw",              6                                                  },
        { "spe.mult",            8                                                  },
        { "spe.perm_inner",      1                                                  },
        { "spe.perm_outer",      1                                                  },
        { "spe.vector_scalar",   1                                                  },
        { "spe.element_bytes",   2                                                  },
        { "spe.index_dtype",     std::string("int32_t")                             },
        { "spe.coordinate_mode", 1                                                  },
        { "spe.nearest_mode",    1                                                  },
        { "spe.epilogue_type",   static_cast<int>(EPILOGUE_TYPE_MINMAXCLIP_REQUANT) },
    };
    for (auto & [k, v] : extra) {
        attrs[k] = std::move(v);
    }
    return attrs;
}

std::vector<EntryCase> AllRegisteredCases() {
    const std::map<std::string, ir::attr_t> epi_none = {
        { "spe.epilogue_type", static_cast<int>(EPILOGUE_TYPE_NONE) }
    };
    const std::map<std::string, ir::attr_t> sem_logical_def = {
        { "spe.semantic", std::string("pd_op.logical_not") }
    };
    const std::map<std::string, ir::attr_t> sem_logical_exp = {
        { "spe.semantic", std::string("pd_op.logical_xor") }
    };
    const std::map<std::string, ir::attr_t> sem_bitwise_def = {
        { "spe.semantic", std::string("pd_op.bitwise_not") }
    };
    const std::map<std::string, ir::attr_t> sem_bitwise_exp = {
        { "spe.semantic", std::string("pd_op.bitwise_right_shift") }
    };
    const std::map<std::string, ir::attr_t> sem_unary_exp = {
        { "spe.semantic", std::string("pd_op.gelu_tanh") }
    };
    const std::map<std::string, ir::attr_t> sem_binary_exp = {
        { "spe.semantic", std::string("pd_op.geglu_tanh") }
    };
    const std::map<std::string, ir::attr_t> sem_reduce_def = {
        { "spe.semantic", std::string("pd_op.sum") }
    };
    const std::map<std::string, ir::attr_t> sem_reduce_exp = {
        { "spe.semantic", std::string("pd_op.mean") }
    };

    const std::string kMvDef =
        "mlir::speir::ConstPackedPtr<float, mlir::speir::Tile2D<1, 1>>, "
        "mlir::speir::ConstPackedPtr<float, mlir::speir::Tile2D<1, 1>>, float, EPILOGUE_TYPE_NONE";
    const std::string kMvExp =
        "mlir::speir::ConstPackedPtr<int8_t, mlir::speir::Tile2D<1, 1>>, "
        "mlir::speir::ConstPackedPtr<uint8_t, mlir::speir::Tile2D_T<17, 19>>, int64_t, "
        "EPILOGUE_TYPE_MINMAXCLIP_REQUANT";
    const std::string kWinDef = "float, 1, 1, 1, 1, 1, 1, 1, EPILOGUE_TYPE_NONE";
    const std::string kWinExp = "_spe_fp16_, 17, 5, 7, 2, 3, 4, 6, EPILOGUE_TYPE_MINMAXCLIP_REQUANT";
    const std::string kMmtDef =
        "mlir::speir::ConstPackedPtr<float, mlir::speir::Tile2D<16, 1>>, "
        "mlir::speir::ConstPackedPtr<float, mlir::speir::Tile2D<1, 1>>, "
        "mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP";
    const std::string kMmtExp =
        "mlir::speir::ConstPackedPtr<int8_t, mlir::speir::Tile2D<32, 19>>, "
        "mlir::speir::ConstPackedPtr<uint8_t, mlir::speir::Tile2D_T<17, 19>>, "
        "mlir::speir::PackedPtr<int64_t, mlir::speir::Tile2D<1, 1>>, EPILOGUE_TYPE_MINMAXCLIP_REQUANT";
    const std::string kDirDef =
        "mlir::speir::ConstPackedPtr<float, mlir::speir::Tile2D<16, 1>>, mlir::speir::ConstPackedPtr<float, "
        "mlir::speir::Tile2D<1, 1>>, mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>>, 1, 3, 3, 1, 1, 1, 1, "
        "EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP";
    const std::string kDirExp =
        "mlir::speir::ConstPackedPtr<int8_t, mlir::speir::Tile2D<32, 19>>, mlir::speir::ConstPackedPtr<uint8_t, "
        "mlir::speir::Tile2D<17, 19>>, mlir::speir::PackedPtr<int64_t, mlir::speir::Tile2D<1, 1>>, 1, 5, 7, 2, 3, 1, "
        "1, EPILOGUE_TYPE_MINMAXCLIP_REQUANT";
    const std::string kPackWDef = "mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>>";
    const std::string kPackWExp = "mlir::speir::PackedPtr<_spe_fp16_, mlir::speir::Tile2D_T<17, 19>>";

    return {
        // spekernel_ext entries (ordered to mirror kEntries)
        { "spekernel_ext", "spe_conv2d_transpose_finalize_quantize", true,  {},              "",                                       {},              ""                                               },
        { "spekernel_ext",
         "spe_col2im_2d_nc",                                         false,
         {},
         "float, float, 1, 1, 1, 1",                                                                                                   {},
         "_spe_fp16_, int64_t, 5, 7, 2, 3"                                                                                                                                                               },
        { "spekernel_ext", "spe_col2im_2d_nc_common",                false, {},              "float, float",                           {},              "_spe_fp16_, int64_t"                            },
        { "spekernel_ext", "spe_conv2d_transpose_mmt4d_pack_weight", false, {},              kPackWDef,                                {},              kPackWExp                                        },
        { "spekernel_ext", "spe_conv2d_transpose_finalize",          false, {},              "float",                                  {},              "_spe_fp16_"                                     },
        { "spekernel_ext", "spe_cast_2d",                            false, {},              "float, float",                           {},              "_spe_fp16_, int64_t"                            },
        { "spekernel_ext", "spe_clip_2d",                            false, {},              "float",                                  {},              "_spe_fp16_"                                     },
        { "spekernel_ext", "spe_logical_unary_2d",                   false, sem_logical_def,
         "mlir::speir::spekernel_ext::spe_logical_op::Not",                                                                            sem_logical_exp,
         "mlir::speir::spekernel_ext::spe_logical_op::Xor"                                                                                                                                               },
        { "spekernel_ext", "spe_logical_binary_2d",                  false, sem_logical_def,
         "mlir::speir::spekernel_ext::spe_logical_op::Not",                                                                            sem_logical_exp,
         "mlir::speir::spekernel_ext::spe_logical_op::Xor"                                                                                                                                               },
        { "spekernel_ext", "spe_bitwise_unary_2d",                   false, sem_bitwise_def,
         "float, mlir::speir::spekernel_ext::spe_bitwise_op::Not",                                                                     sem_bitwise_exp,
         "_spe_fp16_, mlir::speir::spekernel_ext::spe_bitwise_op::ShiftRight"                                                                                                                            },
        { "spekernel_ext", "spe_bitwise_binary_2d",                  false, sem_bitwise_def,
         "float, mlir::speir::spekernel_ext::spe_bitwise_op::Not",                                                                     sem_bitwise_exp,
         "_spe_fp16_, mlir::speir::spekernel_ext::spe_bitwise_op::ShiftRight"                                                                                                                            },
        { "spekernel_ext",
         "spe_unary_2d",                                             false,
         {},
         "float, float, spe_unary_op::UNARY_NONE",                                                                                     sem_unary_exp,
         "_spe_fp16_, int64_t, spe_unary_op::GeluTanh"                                                                                                                                                   },
        { "spekernel_ext",
         "spe_binary_2d",                                            false,
         {},
         "float, float, float, spe_binary_op::BINARY_NONE",                                                                            sem_binary_exp,
         "int8_t, uint8_t, int64_t, spe_binary_op::GegluTanh"                                                                                                                                            },
        { "spekernel_ext",
         "spe_unary_2d_quantize",                                    false,
         {},
         "float, float, spe_unary_op::UNARY_NONE",                                                                                     sem_unary_exp,
         "_spe_fp16_, int64_t, spe_unary_op::GeluTanh"                                                                                                                                                   },
        { "spekernel_ext",
         "spe_binary_2d_quantize",                                   false,
         {},
         "float, float, float, spe_binary_op::BINARY_NONE",                                                                            sem_binary_exp,
         "int8_t, uint8_t, int64_t, spe_binary_op::GegluTanh"                                                                                                                                            },
        { "spekernel_ext", "spe_quantize_2d",                        false, {},              "float, float",                           {},              "_spe_fp16_, int64_t"                            },
        { "spekernel_ext", "spe_dequantize_2d",                      false, {},              "float, float",                           {},              "_spe_fp16_, int64_t"                            },
        { "spekernel_ext", "spe_requantize_2d",                      false, {},              "float, float",                           {},              "_spe_fp16_, int64_t"                            },
        { "spekernel_ext", "spe_layernorm_quantize_nc",              false, {},              "float",                                  {},              "_spe_fp16_"                                     },
        { "spekernel_ext", "spe_layernorm_nc",                       false, {},              "float",                                  {},              "_spe_fp16_"                                     },

        // spekernel core entries
        { "spekernel",     "spe_memcpy",                             false, {},              "",                                       {},              ""                                               },
        { "spekernel",     "spe_memcpy2d",                           false, {},              "4",                                      {},              "2"                                              },
        { "spekernel",     "spe_memcpy2d_quantize",                  false, {},              "float",                                  {},              "_spe_fp16_"                                     },
        { "spekernel",     "spe_fill_n",                             false, {},              "4",                                      {},              "2"                                              },
        { "spekernel",     "spe_cast",                               false, {},              "float, float",                           {},              "_spe_fp16_, int64_t"                            },
        { "spekernel",     "spe_permute",                            false, {},              "4",                                      {},              "2"                                              },
        { "spekernel",
         "spe_pack_v2",                                              false,
         {},
         "mlir::speir::ConstPackedPtr<std::array<std::byte, 4>, mlir::speir::Tile2D<1, 1>>, "
          "mlir::speir::PackedPtr<std::array<std::byte, 4>, mlir::speir::Tile2D<1, 1>, mlir::speir::RowMajor>",                        {},
         "mlir::speir::ConstPackedPtr<std::array<std::byte, 2>, mlir::speir::Tile2D<1, 1>>, "
          "mlir::speir::PackedPtr<std::array<std::byte, 2>, mlir::speir::Tile2D_T<32, 19>, mlir::speir::ColMajor>"                                                                                       },
        { "spekernel",
         "spe_im2col_pack_2d_v2",                                    false,
         {},
         "mlir::speir::ConstPackedPtr<std::array<std::byte, 4>, mlir::speir::Tile2D<1, 1>>, "
          "mlir::speir::PackedPtr<std::array<std::byte, 4>, mlir::speir::Tile2D<16, 16>>, 1, 1, 1, 1, 1, 1",                           {},
         "mlir::speir::ConstPackedPtr<std::array<std::byte, 2>, mlir::speir::Tile2D<1, 1>>, "
          "mlir::speir::PackedPtr<std::array<std::byte, 2>, mlir::speir::Tile2D<32, 17>>, 5, 7, 2, 3, 4, 6"                                                                                              },
        { "spekernel",
         "spe_binary",                                               false,
         {},
         "float, float, float, spe_binary_op::BINARY_NONE, false",                                                                     sem_binary_exp,
         "_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::GegluTanh, true"                                                                                                                            },
        { "spekernel",
         "spe_unary",                                                false,
         {},
         "float, float, spe_unary_op::UNARY_NONE",                                                                                     sem_unary_exp,
         "_spe_fp16_, _spe_fp16_, spe_unary_op::GeluTanh"                                                                                                                                                },
        { "spekernel",
         "spe_reduce_avg_cn",                                        false,
         {},
         "float, float, EPILOGUE_TYPE_MINMAXCLIP",                                                                                     {},
         "_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP"                                                                                                                                              },
        { "spekernel",
         "spe_reduce_sum_cn",                                        false,
         {},
         "float, float, EPILOGUE_TYPE_MINMAXCLIP",                                                                                     {},
         "_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP"                                                                                                                                              },
        { "spekernel",
         "spe_reduce_max_cn",                                        false,
         {},
         "float, float, EPILOGUE_TYPE_NONE",                                                                                           {},
         "_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_NONE"                                                                                                                                                    },
        { "spekernel",
         "spe_reduce_avg_nc",                                        false,
         {},
         "float, float, EPILOGUE_TYPE_MINMAXCLIP",                                                                                     {},
         "_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP"                                                                                                                                              },
        { "spekernel",
         "spe_reduce_sum_nc",                                        false,
         {},
         "float, float, EPILOGUE_TYPE_MINMAXCLIP",                                                                                     {},
         "_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP"                                                                                                                                              },
        { "spekernel",
         "spe_reduce_max_nc",                                        false,
         {},
         "float, float, EPILOGUE_TYPE_NONE",                                                                                           {},
         "_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_NONE"                                                                                                                                                    },
        { "spekernel_ext", "spe_log_softmax_nc",                     false, {},              "float",                                  {},              "_spe_fp16_"                                     },
        { "spekernel_ext", "spe_log_softmax_cn",                     false, {},              "float",                                  {},              "_spe_fp16_"                                     },
        { "spekernel",     "spe_softmax_nc",                         false, {},              "float",                                  {},              "_spe_fp16_"                                     },
        { "spekernel",     "spe_softmax_cn",                         false, {},              "float",                                  {},              "_spe_fp16_"                                     },
        { "spekernel_ext", "spe_softmax_nc",                         false, {},              "float",                                  {},              "_spe_fp16_"                                     },
        { "spekernel_ext", "spe_softmax_cn",                         false, {},              "float",                                  {},              "_spe_fp16_"                                     },
        { "spekernel",     "spe_mmt4d_v2",                           false, {},              kMmtDef,                                  {},              kMmtExp                                          },
        { "spekernel",     "spe_mmt4d_add_v2",                       false, {},              kMmtDef,                                  {},              kMmtExp                                          },
        { "spekernel",     "spe_direct_conv2d_v2",                   false, {},              kDirDef,                                  {},              kDirExp                                          },
        { "spekernel",     "spe_mmt4d_quantize_v2",                  false, {},              kMmtDef,                                  {},              kMmtExp                                          },
        { "spekernel",     "spe_mmt4d_add_quantize_v2",              false, {},              kMmtDef,                                  {},              kMmtExp                                          },
        { "spekernel",     "spe_direct_conv2d_quantize_v2",          false, {},              kDirDef,                                  {},              kDirExp                                          },
        { "spekernel",     "spe_quantize",                           false, {},              "float, float",                           {},              "_spe_fp16_, int64_t"                            },
        { "spekernel",
         "spe_quantize_with_scale_type",                             false,
         {},
         "float, float, float",                                                                                                        {},
         "_spe_fp16_, float, int64_t"                                                                                                                                                                    },
        { "spekernel",     "spe_dequantize",                         false, {},              "float, float",                           {},              "_spe_fp16_, int64_t"                            },
        { "spekernel",
         "spe_binary_quantize",                                      false,
         {},
         "float, float, float, spe_binary_op::BINARY_NONE, false",                                                                     sem_binary_exp,
         "int8_t, uint8_t, int64_t, spe_binary_op::GegluTanh, true"                                                                                                                                      },
        { "spekernel",
         "spe_unary_quantize",                                       false,
         {},
         "float, float, spe_unary_op::UNARY_NONE",                                                                                     sem_unary_exp,
         "_spe_fp16_, int64_t, spe_unary_op::GeluTanh"                                                                                                                                                   },

        // Remaining spekernel_ext entries
        { "spekernel_ext", "spe_colsum_colscale_hp",                 false, {},              "float, float",                           {},              "_spe_fp16_, int64_t"                            },
        { "spekernel_ext", "spe_col_scale",                          false, {},              "float, float",                           {},              "_spe_fp16_, int64_t"                            },
        { "spekernel_ext", "spe_colsum",                             false, {},              "float, int32_t",                         {},              "_spe_fp16_, int64_t"                            },
        { "spekernel_ext", "spe_pool2d_avg_quantize_nc",             false, epi_none,        kWinDef,                                  {},              kWinExp                                          },
        { "spekernel_ext",
         "spe_direct_conv2d_pack",                                   false,
         {},
         "mlir::speir::PackedPtr<float, mlir::speir::Tile2D<16, 8>>",                                                                  {},
         "mlir::speir::PackedPtr<_spe_fp16_, mlir::speir::Tile2D<32, 19>>"                                                                                                                               },
        { "spekernel_ext", "spe_im2col_2d_nc",                       false, {},              "float, 1, 1, 1, 1",                      {},              "_spe_fp16_, 5, 7, 2, 3"                         },
        { "spekernel_ext", "spe_im2col_2d_nc_common",                false, {},              "float",                                  {},              "_spe_fp16_"                                     },
        { "spekernel_ext", "spe_conv2d_dw_nc",                       false, epi_none,        kWinDef,                                  {},              kWinExp                                          },
        { "spekernel_ext",
         "spe_conv2d_dw_nc_common",                                  false,
         epi_none,                                                                           "float, 1, EPILOGUE_TYPE_NONE",
         {},
         "_spe_fp16_, 17, EPILOGUE_TYPE_MINMAXCLIP_REQUANT"                                                                                                                                              },
        { "spekernel_ext",
         "spe_conv2d_gdw_nc",                                        false,
         epi_none,                                                                           "float, 16, 2, EPILOGUE_TYPE_NONE",
         {},
         "_spe_fp16_, 17, 8, EPILOGUE_TYPE_MINMAXCLIP_REQUANT"                                                                                                                                           },
        { "spekernel_ext", "spe_pool2d_avg_nc",                      false, epi_none,        kWinDef,                                  {},              kWinExp                                          },
        { "spekernel_ext", "spe_pool2d_max_nc",                      false, epi_none,        kWinDef,                                  {},              kWinExp                                          },
        { "spekernel_ext", "spe_mv_v2",                              false, epi_none,        kMvDef,                                   {},              kMvExp                                           },
        { "spekernel_ext", "spe_reduce_nc",                          false, sem_reduce_def,  "float, float, spe_reduce_op::ReduceSum",
         sem_reduce_exp,                                                                                                                                "_spe_fp16_, int64_t, spe_reduce_op::ReduceMean" },
        { "spekernel_ext", "spe_reduce_cn",                          false, sem_reduce_def,  "float, float, spe_reduce_op::ReduceSum",
         sem_reduce_exp,                                                                                                                                "_spe_fp16_, int64_t, spe_reduce_op::ReduceMean" },
        { "spekernel_ext", "spe_reduce_quantize_nc",                 false, sem_reduce_def,  "float, float, spe_reduce_op::ReduceSum",
         sem_reduce_exp,                                                                                                                                "_spe_fp16_, int64_t, spe_reduce_op::ReduceMean" },
        { "spekernel_ext", "spe_reduce_quantize_cn",                 false, sem_reduce_def,  "float, float, spe_reduce_op::ReduceSum",
         sem_reduce_exp,                                                                                                                                "_spe_fp16_, int64_t, spe_reduce_op::ReduceMean" },
        { "spekernel_ext",
         "spe_unary",                                                false,
         {},
         "float, float, spe_unary_op::UNARY_NONE",                                                                                     sem_unary_exp,
         "_spe_fp16_, _spe_fp16_, spe_unary_op::GeluTanh"                                                                                                                                                },
        { "spekernel_ext", "spe_gather",                             false, {},              "0, ",                                    {},              "2, int32_t"                                     },
        { "spekernel_ext",
         "spe_resize2d_linear_nc",                                   false,
         {},
         "float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC",                               {},
         "_spe_fp16_, 17, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL"                                                                                             },
        { "spekernel_ext",
         "spe_resize2d_nearest_nc",                                  false,
         {},
         "float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, "
          "mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR",                                                 {},
         "_spe_fp16_, 17, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, "
          "mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR"                                                                                                       },
        { "spekernel_ext", "spe_conv2d_mmt4d_pack_weight",           false, {},              kPackWDef,                                {},              kPackWExp                                        },
        { "spekernel_ext", "spe_conv2d_expand_mmt4d_pack_weight",    false, {},              kPackWDef,                                {},              kPackWExp                                        },
        { "spekernel_ext",
         "spe_direct_conv2d_pack_weight",                            false,
         {},
         "mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>>",                                                                   {},
         "mlir::speir::PackedPtr<_spe_fp16_, mlir::speir::Tile2D<17, 19>>"                                                                                                                               },
        { "spekernel_ext", "spe_conv2d_dw_pack_weight",              false, {},              "float",                                  {},              "_spe_fp16_"                                     },
        { "spekernel_ext", "spe_conv2d_gdw_pack_weight",             false, {},              "float",                                  {},              "_spe_fp16_"                                     },
    };
}

std::string EmitSingleCallForwardSource(const std::string &               name_space,
                                        const std::string &               func_name,
                                        std::map<std::string, ir::attr_t> attrs) {
    const KernelAbi * abi = GetKernelAbi(name_space, func_name);
    EXPECT_NE(abi, nullptr) << name_space << "::" << func_name;
    attrs["spe.name_space"] = name_space;
    std::vector<ir::Expr> reads(abi->min_reads, ir::Expr(int64_t{ 0 }));
    ir::Expr              call = cinn::hlir::spe::MakeSpeCall(func_name, std::move(reads), {}, std::move(attrs));
    ir::Expr              loop = ir::For::Make(ir::Var("tile_id"), ir::Expr(0), ir::Expr(1), ir::ForType::Parallel,
                                               ir::DeviceAPI::Host, ir::Block::Make({ call }));
    ir::Module::Builder   builder("kernel_abi_codegen_test", DefaultTestTarget());
    builder.AddFunctionWithoutOptim(ir::_LoweredFunc_::Make("forward", {}, loop));
    SpineEmitCRequest request{};
    request.region_id           = 1;
    request.grid_size           = 1;
    request.arch                = 0;
    request.kernel_capabilities = 0;  // Deterministic scalar dispatch across x86/K1/K3.
    CodeGenCSpine cg(DefaultTestTarget());
    return cg.CompileSpine(builder.Build(), request).forward_source;
}

TEST(KernelAbiTemplateTest, AllRegisteredEntriesMatchTemplatesAndCrossNamespaceLookup) {
    const auto cases = AllRegisteredCases();
    ASSERT_EQ(cases.size(), 79u);
    std::set<std::pair<std::string, std::string>> seen;

    for (const auto & item : cases) {
        ASSERT_TRUE(seen.emplace(item.name_space, item.func_name).second)
            << "Duplicate test case: " << item.name_space << "::" << item.func_name;
        const KernelAbi * abi = GetKernelAbi(item.name_space, item.func_name);
        ASSERT_NE(abi, nullptr) << item.name_space << "::" << item.func_name;
        EXPECT_EQ(abi->name_space, item.name_space);
        EXPECT_EQ(abi->func_name, item.func_name);
        EXPECT_NE(abi->selector, nullptr) << item.name_space << "::" << item.func_name;
        EXPECT_LE(abi->min_reads, abi->max_reads) << item.name_space << "::" << item.func_name;
        if (item.expect_null_maker) {
            EXPECT_EQ(abi->template_maker, nullptr) << item.name_space << "::" << item.func_name;
        } else {
            EXPECT_NE(abi->template_maker, nullptr) << item.name_space << "::" << item.func_name;
        }

        // Default attributes.
        std::map<std::string, ir::attr_t> def_attrs = item.default_extra_attrs;
        def_attrs["spe.name_space"]                 = item.name_space;
        def_attrs["spe.func_name"]                  = item.func_name;
        const ir::Expr    def_expr                  = MakeRawCall(item.func_name, std::move(def_attrs));
        const ir::Call *  def_call                  = def_expr.As<ir::Call>();
        const std::string def_direct                = abi->template_maker ? abi->template_maker(def_call) : "";
        const std::string def_make                  = MakeTemplate(def_call);
        EXPECT_EQ(def_direct, item.default_expected) << "default direct: " << item.name_space << "::" << item.func_name;
        EXPECT_EQ(def_make, item.default_expected)
            << "default MakeTemplate: " << item.name_space << "::" << item.func_name;

        // Explicit distinct non-default attributes.
        const ir::Expr exp_expr =
            MakeRawCall(item.func_name, BaseExplicitAttrs(item.name_space, item.func_name, item.explicit_extra_attrs));
        const ir::Call *  exp_call   = exp_expr.As<ir::Call>();
        const std::string exp_direct = abi->template_maker ? abi->template_maker(exp_call) : "";
        const std::string exp_make   = MakeTemplate(exp_call);
        EXPECT_EQ(exp_direct, item.explicit_expected)
            << "explicit direct: " << item.name_space << "::" << item.func_name;
        EXPECT_EQ(exp_make, item.explicit_expected)
            << "explicit MakeTemplate: " << item.name_space << "::" << item.func_name;
    }

    // Same-name cross-namespace entries remain distinct rows with matching templates.
    for (const char * name : { "spe_unary", "spe_softmax_nc", "spe_softmax_cn" }) {
        const KernelAbi * core = GetKernelAbi("spekernel", name);
        const KernelAbi * ext  = GetKernelAbi("spekernel_ext", name);
        ASSERT_NE(core, nullptr) << name;
        ASSERT_NE(ext, nullptr) << name;
        EXPECT_NE(core, ext) << name;
        EXPECT_EQ(core->name_space, "spekernel");
        EXPECT_EQ(ext->name_space, "spekernel_ext");
        if (std::string(name) != "spe_unary") {
            EXPECT_NE(core->selector, ext->selector) << name;
        }
        EXPECT_NE(GetKernelAbi(name), nullptr) << name;
    }
    EXPECT_EQ(GetKernelAbi("spekernel", "no_such_kernel"), nullptr);
    EXPECT_EQ(GetKernelAbi("no_such_kernel"), nullptr);
    ExpectThrowsContaining([] { (void) GetKernelAbi("", "spe_cast"); }, "SPE registry namespace must not be empty");
    ExpectThrowsContaining([] { (void) GetKernelAbi("spekernel", ""); },
                           "SPE registry function name must not be empty");
}

TEST(KernelAbiTemplateTest, SubtleDefaultsEmptyOverridesAndEpilogueAsymmetry) {
    // spe_cast defaults out_dtype to "float", NOT dtype; explicit "" stays "".
    {
        const KernelAbi * abi = GetKernelAbi("spekernel", "spe_cast");
        ASSERT_NE(abi, nullptr);
        const ir::Expr absent = MakeRawCall(
            "spe_cast", {
                            { "spe.name_space", std::string("spekernel") },
                            { "spe.dtype",      std::string("int8_t")    }
        });
        const ir::Expr empty = MakeRawCall("spe_cast", {
                                                           { "spe.name_space", std::string("spekernel") },
                                                           { "spe.dtype",      std::string("int8_t")    },
                                                           { "spe.out_dtype",  std::string("")          }
        });
        const ir::Expr expl  = MakeRawCall("spe_cast", {
                                                          { "spe.name_space", std::string("spekernel") },
                                                          { "spe.dtype",      std::string("int8_t")    },
                                                          { "spe.out_dtype",  std::string("double")    }
        });
        EXPECT_EQ(abi->template_maker(absent.As<ir::Call>()), "int8_t, float");
        EXPECT_EQ(MakeTemplate(absent.As<ir::Call>()), "int8_t, float");
        EXPECT_EQ(abi->template_maker(empty.As<ir::Call>()), "int8_t, ");
        EXPECT_EQ(MakeTemplate(empty.As<ir::Call>()), "int8_t, ");
        EXPECT_EQ(abi->template_maker(expl.As<ir::Call>()), "int8_t, double");
    }

    // spe_colsum defaults out_dtype to "int32_t", NOT dtype; explicit "" stays "".
    {
        const KernelAbi * abi = GetKernelAbi("spekernel_ext", "spe_colsum");
        ASSERT_NE(abi, nullptr);
        const ir::Expr absent = MakeRawCall("spe_colsum", {
                                                              { "spe.name_space", std::string("spekernel_ext") },
                                                              { "spe.dtype",      std::string("int8_t")        }
        });
        const ir::Expr empty  = MakeRawCall("spe_colsum", {
                                                             { "spe.name_space", std::string("spekernel_ext") },
                                                             { "spe.dtype",      std::string("int8_t")        },
                                                             { "spe.out_dtype",  std::string("")              }
        });
        const ir::Expr expl   = MakeRawCall("spe_colsum", {
                                                            { "spe.name_space", std::string("spekernel_ext") },
                                                            { "spe.dtype",      std::string("int8_t")        },
                                                            { "spe.out_dtype",  std::string("int64_t")       }
        });
        EXPECT_EQ(abi->template_maker(absent.As<ir::Call>()), "int8_t, int32_t");
        EXPECT_EQ(MakeTemplate(absent.As<ir::Call>()), "int8_t, int32_t");
        EXPECT_EQ(abi->template_maker(empty.As<ir::Call>()), "int8_t, ");
        EXPECT_EQ(MakeTemplate(empty.As<ir::Call>()), "int8_t, ");
        EXPECT_EQ(abi->template_maker(expl.As<ir::Call>()), "int8_t, int64_t");
    }

    // Contrast: spe_cast_2d inherits out_dtype from dtype when absent.
    {
        const ir::Expr absent = MakeRawCall("spe_cast_2d", {
                                                               { "spe.name_space", std::string("spekernel_ext") },
                                                               { "spe.dtype",      std::string("int8_t")        }
        });
        EXPECT_EQ(MakeTemplate(absent.As<ir::Call>()), "int8_t, int8_t");
    }

    // spe_unary ignores out_dtype, whereas spe_unary_2d / spe_unary_2d_quantize / spe_unary_quantize honor it.
    {
        const ir::Expr u = MakeRawCall("spe_unary", {
                                                        { "spe.name_space", std::string("spekernel")  },
                                                        { "spe.dtype",      std::string("float")      },
                                                        { "spe.out_dtype",  std::string("int8_t")     },
                                                        { "spe.semantic",   std::string("pd_op.relu") }
        });
        EXPECT_EQ(MakeTemplate(u.As<ir::Call>()), "float, float, spe_unary_op::Relu");
        for (const auto & [ns, fn] : std::vector<std::pair<std::string, std::string>>{
                 { "spekernel_ext", "spe_unary_2d"          },
                 { "spekernel_ext", "spe_unary_2d_quantize" },
                 { "spekernel",     "spe_unary_quantize"    }
        }) {
            const ir::Expr q = MakeRawCall(fn, {
                                                   { "spe.name_space", ns                        },
                                                   { "spe.dtype",      std::string("float")      },
                                                   { "spe.out_dtype",  std::string("int8_t")     },
                                                   { "spe.semantic",   std::string("pd_op.relu") }
            });
            EXPECT_EQ(MakeTemplate(q.As<ir::Call>()), "float, int8_t, spe_unary_op::Relu") << ns << "::" << fn;
        }
    }

    // spe_binary ignores lhs_dtype/rhs_dtype/out_dtype, whereas spe_binary_quantize honors them.
    {
        const ir::Expr b = MakeRawCall("spe_binary", {
                                                         { "spe.name_space",    std::string("spekernel") },
                                                         { "spe.dtype",         std::string("float")     },
                                                         { "spe.lhs_dtype",     std::string("int8_t")    },
                                                         { "spe.rhs_dtype",     std::string("uint8_t")   },
                                                         { "spe.out_dtype",     std::string("int32_t")   },
                                                         { "spe.semantic",      std::string("pd_op.add") },
                                                         { "spe.vector_scalar", 1                        }
        });
        EXPECT_EQ(MakeTemplate(b.As<ir::Call>()), "float, float, float, spe_binary_op::ADD, true");
        const ir::Expr bq = MakeRawCall("spe_binary_quantize", {
                                                                   { "spe.name_space",    std::string("spekernel") },
                                                                   { "spe.dtype",         std::string("float")     },
                                                                   { "spe.lhs_dtype",     std::string("int8_t")    },
                                                                   { "spe.rhs_dtype",     std::string("uint8_t")   },
                                                                   { "spe.out_dtype",     std::string("int32_t")   },
                                                                   { "spe.semantic",      std::string("pd_op.add") },
                                                                   { "spe.vector_scalar", 1                        }
        });
        EXPECT_EQ(MakeTemplate(bq.As<ir::Call>()), "int8_t, uint8_t, int32_t, spe_binary_op::ADD, true");
    }

    // Core reduce ops ignore out_dtype, whereas ext reduce ops honor it.
    for (const char * fn : { "spe_reduce_avg_cn", "spe_reduce_sum_cn", "spe_reduce_avg_nc", "spe_reduce_sum_nc" }) {
        const ir::Expr r = MakeRawCall(fn, {
                                               { "spe.name_space", std::string("spekernel")  },
                                               { "spe.dtype",      std::string("_spe_fp16_") },
                                               { "spe.out_dtype",  std::string("int32_t")    }
        });
        EXPECT_EQ(MakeTemplate(r.As<ir::Call>()), "_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP") << fn;
    }
    for (const char * fn : { "spe_reduce_max_cn", "spe_reduce_max_nc" }) {
        const ir::Expr r = MakeRawCall(fn, {
                                               { "spe.name_space", std::string("spekernel")  },
                                               { "spe.dtype",      std::string("_spe_fp16_") },
                                               { "spe.out_dtype",  std::string("int32_t")    }
        });
        EXPECT_EQ(MakeTemplate(r.As<ir::Call>()), "_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_NONE") << fn;
    }
    for (const char * fn : { "spe_reduce_nc", "spe_reduce_cn", "spe_reduce_quantize_nc", "spe_reduce_quantize_cn" }) {
        const ir::Expr r = MakeRawCall(fn, {
                                               { "spe.name_space", std::string("spekernel_ext") },
                                               { "spe.dtype",      std::string("int8_t")        },
                                               { "spe.out_dtype",  std::string("int32_t")       },
                                               { "spe.semantic",   std::string("pd_op.min")     }
        });
        EXPECT_EQ(MakeTemplate(r.As<ir::Call>()), "int8_t, int32_t, spe_reduce_op::ReduceMin") << fn;
    }

    // EpilogueToken fallback asymmetry: absent spe.epilogue_type throws (fallback=0) on window/dw/gdw/mv,
    // while succeeding with EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP on mmt4d/direct_conv2d.
    for (const char * fn : { "spe_pool2d_avg_quantize_nc", "spe_pool2d_avg_nc", "spe_pool2d_max_nc", "spe_conv2d_dw_nc",
                             "spe_conv2d_dw_nc_common", "spe_conv2d_gdw_nc", "spe_mv_v2" }) {
        const ir::Expr call = MakeRawCall(fn, {
                                                  { "spe.name_space", std::string("spekernel_ext") }
        });
        ExpectThrowsContaining([&] { (void) MakeTemplate(call.As<ir::Call>()); }, "unsupported SPE epilogue type 0");
    }
    for (const char * fn : { "spe_mmt4d_v2", "spe_mmt4d_add_v2", "spe_mmt4d_quantize_v2", "spe_mmt4d_add_quantize_v2",
                             "spe_direct_conv2d_v2", "spe_direct_conv2d_quantize_v2" }) {
        const ir::Expr call = MakeRawCall(fn, {
                                                  { "spe.name_space", std::string("spekernel") }
        });
        EXPECT_NE(MakeTemplate(call.As<ir::Call>()).find("EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP"), std::string::npos) << fn;
    }

    // All 9 supported epilogue tokens map cleanly; unsupported values throw.
    const std::vector<std::pair<int, std::string>> epilogues = {
        { static_cast<int>(EPILOGUE_TYPE_NONE),                           "EPILOGUE_TYPE_NONE"                        },
        { static_cast<int>(EPILOGUE_TYPE_MINMAXCLIP),                     "EPILOGUE_TYPE_MINMAXCLIP"                  },
        { static_cast<int>(EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),            "EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP"         },
        { static_cast<int>(EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP),         "EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP"      },
        { static_cast<int>(EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT),    "EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT" },
        { static_cast<int>(EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),    "EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT" },
        { static_cast<int>(EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT),
         "EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT"                                                               },
        { static_cast<int>(EPILOGUE_TYPE_MINMAXCLIP_REQUANT),             "EPILOGUE_TYPE_MINMAXCLIP_REQUANT"          },
        { static_cast<int>(EPILOGUE_TYPE_MINMAXCLIP_DEQUANT),             "EPILOGUE_TYPE_MINMAXCLIP_DEQUANT"          },
    };
    for (const auto & [code, token] : epilogues) {
        const ir::Expr call =
            MakeRawCall("spe_conv2d_dw_nc_common",
                        {
                            { "spe.name_space",    std::string("spekernel_ext") },
                            { "spe.epilogue_type", code                         }
        });
        EXPECT_EQ(MakeTemplate(call.As<ir::Call>()), "float, 1, " + token);
    }
    {
        const ir::Expr bad_coord =
            MakeRawCall("spe_resize2d_linear_nc",
                        {
                            { "spe.name_space",      std::string("spekernel_ext") },
                            { "spe.coordinate_mode", 9                            }
        });
        ExpectThrowsContaining([&] { (void) MakeTemplate(bad_coord.As<ir::Call>()); },
                               "unsupported SPE coordinate mode");
        const ir::Expr bad_nearest =
            MakeRawCall("spe_resize2d_nearest_nc",
                        {
                            { "spe.name_space",   std::string("spekernel_ext") },
                            { "spe.nearest_mode", 9                            }
        });
        ExpectThrowsContaining([&] { (void) MakeTemplate(bad_nearest.As<ir::Call>()); },
                               "unsupported SPE nearest mode");
    }
}

TEST(KernelAbiTemplateTest, ReadTemplateContextValidationAndErrorOrdering) {
    // Non-string rejection for all four context keys.
    for (const char * key : { "spe.dtype", "spe.lhs_dtype", "spe.rhs_dtype", "spe.out_dtype" }) {
        const ir::Expr call =
            MakeRawCall("spe_clip_2d", {
                                           { "spe.name_space", std::string("spekernel_ext") },
                                           { key,              123                          }
        });
        ExpectThrowsContaining([&] { (void) MakeTemplate(call.As<ir::Call>()); },
                               std::string("SPE attr ") + key + " must be string");
    }

    // Non-dtype template makers still validate spe.dtype via SpeElementBytes.
    const std::vector<std::tuple<std::string, std::string, std::map<std::string, ir::attr_t>>> non_dtype_cases = {
        { "spekernel_ext", "spe_logical_unary_2d",  { { "spe.semantic", std::string("pd_op.logical_not") } } },
        { "spekernel_ext", "spe_logical_binary_2d", { { "spe.semantic", std::string("pd_op.logical_and") } } },
        { "spekernel_ext", "spe_gather",            {}                                                       },
        { "spekernel",     "spe_fill_n",            {}                                                       },
        { "spekernel",     "spe_memcpy",            {}                                                       },
        { "spekernel_ext", "spe_clip_2d",           {}                                                       },
    };
    for (const auto & [ns, fn, extra] : non_dtype_cases) {
        auto attrs              = extra;
        attrs["spe.name_space"] = ns;
        attrs["spe.dtype"]      = std::string("bad_dtype");
        const ir::Expr    call  = MakeRawCall(fn, std::move(attrs));
        const KernelAbi * abi   = GetKernelAbi(ns, fn);
        ASSERT_NE(abi, nullptr);
        ASSERT_NE(abi->template_maker, nullptr);
        ExpectThrowsContaining([&] { (void) abi->template_maker(call.As<ir::Call>()); }, "unsupported SPE dtype");
        ExpectThrowsContaining([&] { (void) MakeTemplate(call.As<ir::Call>()); }, "unsupported SPE dtype");
    }

    // Ordering: ReadTemplateContext runs before op-specific semantic lookup; string attr checks run before
    // SpeElementBytes.
    {
        const ir::Expr both_bad =
            MakeRawCall("spe_logical_unary_2d", {
                                                    { "spe.name_space", std::string("spekernel_ext")          },
                                                    { "spe.dtype",      std::string("bad_dtype")              },
                                                    { "spe.semantic",   std::string("pd_op.not_a_logical_op") }
        });
        const KernelAbi * abi = GetKernelAbi("spekernel_ext", "spe_logical_unary_2d");
        ASSERT_NE(abi, nullptr);
        ExpectThrowsContaining([&] { (void) abi->template_maker(both_bad.As<ir::Call>()); }, "unsupported SPE dtype");
        ExpectThrowsContaining([&] { (void) MakeTemplate(both_bad.As<ir::Call>()); }, "unsupported SPE dtype");
    }
    {
        const ir::Expr bad_out_and_dtype =
            MakeRawCall("spe_clip_2d", {
                                           { "spe.name_space", std::string("spekernel_ext") },
                                           { "spe.dtype",      std::string("bad_dtype")     },
                                           { "spe.out_dtype",  42                           }
        });
        ExpectThrowsContaining([&] { (void) MakeTemplate(bad_out_and_dtype.As<ir::Call>()); },
                               "SPE attr spe.out_dtype must be string");
    }
    {
        const ir::Expr bad_log = MakeRawCall(
            "spe_logical_unary_2d",
            {
                { "spe.name_space", std::string("spekernel_ext") },
                { "spe.semantic",   std::string("pd_op.relu")    }
        });
        ExpectThrowsContaining([&] { (void) MakeTemplate(bad_log.As<ir::Call>()); }, "unsupported SPE logical op");
        const ir::Expr bad_bit = MakeRawCall(
            "spe_bitwise_unary_2d",
            {
                { "spe.name_space", std::string("spekernel_ext") },
                { "spe.semantic",   std::string("pd_op.relu")    }
        });
        ExpectThrowsContaining([&] { (void) MakeTemplate(bad_bit.As<ir::Call>()); }, "unsupported SPE bitwise op");
        const ir::Expr bad_red = MakeRawCall("spe_reduce_nc", {
                                                                  { "spe.name_space", std::string("spekernel_ext") },
                                                                  { "spe.semantic",   std::string("pd_op.relu")    }
        });
        ExpectThrowsContaining([&] { (void) MakeTemplate(bad_red.As<ir::Call>()); }, "unsupported SPE reduce op");
    }
}

TEST(KernelAbiTemplateTest, EmptyTemplateAsymmetry) {
    // 1. spekernel::spe_memcpy keeps a non-null template_maker that validates ReadTemplateContext and returns "".
    const KernelAbi * memcpy_abi = GetKernelAbi("spekernel", "spe_memcpy");
    ASSERT_NE(memcpy_abi, nullptr);
    ASSERT_NE(memcpy_abi->template_maker, nullptr);
    const ir::Expr memcpy_ok = MakeRawCall("spe_memcpy", {
                                                             { "spe.name_space", std::string("spekernel") }
    });
    EXPECT_EQ(memcpy_abi->template_maker(memcpy_ok.As<ir::Call>()), "");
    EXPECT_EQ(MakeTemplate(memcpy_ok.As<ir::Call>()), "");
    const ir::Expr memcpy_bad = MakeRawCall(
        "spe_memcpy", {
                          { "spe.name_space", std::string("spekernel") },
                          { "spe.dtype",      std::string("bad_dtype") }
    });
    ExpectThrowsContaining([&] { (void) memcpy_abi->template_maker(memcpy_bad.As<ir::Call>()); },
                           "unsupported SPE dtype");
    ExpectThrowsContaining([&] { (void) MakeTemplate(memcpy_bad.As<ir::Call>()); }, "unsupported SPE dtype");

    // 2. spekernel_ext::spe_conv2d_transpose_finalize_quantize keeps template_maker == nullptr,
    //    so direct/EmitSpeKernel skips template_maker while MakeTemplate falls through and validates context.
    const KernelAbi * tfq_abi = GetKernelAbi("spekernel_ext", "spe_conv2d_transpose_finalize_quantize");
    ASSERT_NE(tfq_abi, nullptr);
    EXPECT_EQ(tfq_abi->template_maker, nullptr);
    const ir::Expr tfq_ok =
        MakeRawCall("spe_conv2d_transpose_finalize_quantize", {
                                                                  { "spe.name_space", std::string("spekernel_ext") }
    });
    EXPECT_EQ(MakeTemplate(tfq_ok.As<ir::Call>()), "");
    const ir::Expr tfq_bad = MakeRawCall(
        "spe_conv2d_transpose_finalize_quantize",
        {
            { "spe.name_space", std::string("spekernel_ext") },
            { "spe.dtype",      std::string("bad_dtype")     }
    });
    ExpectThrowsContaining([&] { (void) MakeTemplate(tfq_bad.As<ir::Call>()); }, "unsupported SPE dtype");
}

TEST(KernelAbiTemplateTest, MakeTemplateCompatibilityFallbackAndErrorPrecedence) {
    // Absent spe.name_space falls back by op->name.
    {
        const ir::Expr call = MakeRawCall("spe_cast", {
                                                          { "spe.dtype", std::string("int8_t") }
        });
        EXPECT_EQ(MakeTemplate(call.As<ir::Call>()), "int8_t, float");
    }
    // Empty spe.name_space with spe.func_name overriding op->name.
    {
        const ir::Expr call = MakeRawCall("ignored_name", {
                                                              { "spe.name_space",    std::string("")           },
                                                              { "spe.func_name",     std::string("spe_fill_n") },
                                                              { "spe.element_bytes", 8                         }
        });
        EXPECT_EQ(MakeTemplate(call.As<ir::Call>()), "8");
    }
    // Mismatched / unknown spe.name_space still resolves registered func_name via compatibility fallback.
    {
        const ir::Expr call = MakeRawCall(
            "spe_cast", {
                            { "spe.name_space", std::string("unknown_ns") },
                            { "spe.dtype",      std::string("int8_t")     }
        });
        EXPECT_EQ(MakeTemplate(call.As<ir::Call>()), "int8_t, float");
    }
    // Unregistered func_name returns "" on valid dtype and throws on invalid dtype.
    {
        const ir::Expr ok  = MakeRawCall("unregistered_kernel", {
                                                                   { "spe.name_space", std::string("spekernel") }
        });
        const ir::Expr bad = MakeRawCall("unregistered_kernel", {
                                                                    { "spe.dtype", std::string("bad_dtype") }
        });
        EXPECT_EQ(MakeTemplate(ok.As<ir::Call>()), "");
        ExpectThrowsContaining([&] { (void) MakeTemplate(bad.As<ir::Call>()); }, "unsupported SPE dtype");
    }
    // Empty scope + empty fn returns "" on valid dtype and validates dtype.
    {
        const ir::Expr ok = MakeRawCall("", {
                                                { "spe.name_space", std::string("") }
        });
        const ir::Expr bad =
            MakeRawCall("", {
                                { "spe.name_space", std::string("")          },
                                { "spe.dtype",      std::string("bad_dtype") }
        });
        EXPECT_EQ(MakeTemplate(ok.As<ir::Call>()), "");
        ExpectThrowsContaining([&] { (void) MakeTemplate(bad.As<ir::Call>()); }, "unsupported SPE dtype");
    }
    // Non-string spe.name_space throws.
    {
        const ir::Expr call = MakeRawCall("spe_cast", {
                                                          { "spe.name_space", 7 }
        });
        ExpectThrowsContaining([&] { (void) MakeTemplate(call.As<ir::Call>()); },
                               "SPE attr spe.name_space must be string");
    }
    // Non-string spe.func_name throws both with absent/empty scope and with non-empty scope.
    {
        const ir::Expr no_scope = MakeRawCall("spe_cast", {
                                                              { "spe.func_name", 7 }
        });
        ExpectThrowsContaining([&] { (void) MakeTemplate(no_scope.As<ir::Call>()); },
                               "SPE attr spe.func_name must be string");
        const ir::Expr with_scope =
            MakeRawCall("spe_cast", {
                                        { "spe.name_space", std::string("spekernel") },
                                        { "spe.func_name",  7                        }
        });
        ExpectThrowsContaining([&] { (void) MakeTemplate(with_scope.As<ir::Call>()); },
                               "SPE attr spe.func_name must be string");
    }
    // Non-empty scope + empty fn + bad dtype throws empty function name BEFORE dtype check.
    {
        const ir::Expr call = MakeRawCall(
            "", {
                    { "spe.name_space", std::string("spekernel") },
                    { "spe.dtype",      std::string("bad_dtype") }
        });
        ExpectThrowsContaining([&] { (void) MakeTemplate(call.As<ir::Call>()); },
                               "SPE registry function name must not be empty");
    }
}

TEST(KernelAbiTemplateTest, CodeGenCSpineEmitsTemplatesAndPreservesEmptyTemplateAsymmetry) {
    // Parameterized templates: spe_cast (with "float" out_dtype default), spe_mmt4d, spe_resize2d_nearest_nc.
    {
        const std::string src = EmitSingleCallForwardSource("spekernel", "spe_cast",
                                                            {
                                                                { "spe.dtype", std::string("int8_t") }
        });
        EXPECT_NE(src.find("mlir::speir::spekernel::scalar::spe_cast<int8_t, float>("), std::string::npos) << src;
    }
    {
        const std::string src = EmitSingleCallForwardSource(
            "spekernel", "spe_mmt4d_v2",
            {
                { "spe.dtype", std::string("float") },
                { "spe.mb",    16                   },
                { "spe.nb",    16                   },
                { "spe.kb",    8                    }
        });
        EXPECT_NE(src.find("mlir::speir::spekernel::scalar::spe_mmt4d_v2<"
                           "mlir::speir::ConstPackedPtr<float, mlir::speir::Tile2D<16, 8>>, "
                           "mlir::speir::ConstPackedPtr<float, mlir::speir::Tile2D<16, 8>>, "
                           "mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>>, "
                           "EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>("),
                  std::string::npos)
            << src;
    }
    {
        const std::string src = EmitSingleCallForwardSource("spekernel_ext", "spe_resize2d_nearest_nc",
                                                            {
                                                                { "spe.dtype",           std::string("float") },
                                                                { "spe.nb",              32                   },
                                                                { "spe.coordinate_mode", 1                    },
                                                                { "spe.nearest_mode",    1                    }
        });
        EXPECT_NE(src.find("mlir::speir::spekernel_ext::scalar::spe_resize2d_nearest_nc<float, 32, "
                           "mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, "
                           "mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>("),
                  std::string::npos)
            << src;
    }

    // Same-name cross-namespace codegen: spe_softmax_nc in spekernel vs spekernel_ext.
    {
        const std::string core_src = EmitSingleCallForwardSource("spekernel", "spe_softmax_nc",
                                                                 {
                                                                     { "spe.dtype", std::string("float") }
        });
        const std::string ext_src  = EmitSingleCallForwardSource("spekernel_ext", "spe_softmax_nc",
                                                                 {
                                                                    { "spe.dtype", std::string("float") }
        });
        EXPECT_NE(core_src.find("mlir::speir::spekernel::scalar::spe_softmax_nc<float>("), std::string::npos)
            << core_src;
        EXPECT_NE(ext_src.find("mlir::speir::spekernel_ext::scalar::spe_softmax_nc<float>("), std::string::npos)
            << ext_src;
    }
    {
        const std::string src = EmitSingleCallForwardSource(
            "spekernel", "spe_unary",
            {
                { "spe.dtype",    std::string("float")      },
                { "spe.semantic", std::string("pd_op.relu") }
        });
        EXPECT_NE(src.find("mlir::speir::spekernel::scalar::spe_unary<float, float, spe_unary_op::Relu>("),
                  std::string::npos)
            << src;
    }

    // Empty-template asymmetry through real CodeGenCSpine::EmitSpeKernel:
    // - spe_memcpy emits no <> on valid dtype, and rejects invalid spe.dtype.
    {
        const std::string src = EmitSingleCallForwardSource("spekernel", "spe_memcpy",
                                                            {
                                                                { "spe.dtype", std::string("float") }
        });
        EXPECT_NE(src.find("mlir::speir::spekernel::scalar::spe_memcpy("), std::string::npos) << src;
        EXPECT_EQ(src.find("spe_memcpy<"), std::string::npos) << src;
        ExpectThrowsContaining(
            [] {
                (void) EmitSingleCallForwardSource("spekernel", "spe_memcpy",
                                                   {
                                                       { "spe.dtype", std::string("bad_dtype") }
                });
            },
            "unsupported SPE dtype");
    }
    // - spe_conv2d_transpose_finalize_quantize has template_maker == nullptr: emits no <> even with invalid spe.dtype.
    {
        const std::string src_ok =
            EmitSingleCallForwardSource("spekernel_ext", "spe_conv2d_transpose_finalize_quantize", {});
        const std::string src_bad =
            EmitSingleCallForwardSource("spekernel_ext", "spe_conv2d_transpose_finalize_quantize",
                                        {
                                            { "spe.dtype", std::string("bad_dtype") }
        });
        EXPECT_NE(src_ok.find("mlir::speir::spekernel_ext::scalar::spe_conv2d_transpose_finalize_quantize("),
                  std::string::npos)
            << src_ok;
        EXPECT_EQ(src_ok.find("spe_conv2d_transpose_finalize_quantize<"), std::string::npos) << src_ok;
        EXPECT_NE(src_bad.find("mlir::speir::spekernel_ext::scalar::spe_conv2d_transpose_finalize_quantize("),
                  std::string::npos)
            << src_bad;
        EXPECT_EQ(src_bad.find("spe_conv2d_transpose_finalize_quantize<"), std::string::npos) << src_bad;
    }
}

TEST(KernelAbiTemplateTest, DirectTemplateMakerUsesResolvedEntryWithoutFuncNameRedispatch) {
    // Structural dispatch proof: a resolved KernelAbi::template_maker must render its bound kernel's template
    // without re-dispatching on op->name or spe.func_name.
    const KernelAbi * cast_abi = GetKernelAbi("spekernel", "spe_cast");
    ASSERT_NE(cast_abi, nullptr);
    ASSERT_NE(cast_abi->template_maker, nullptr);
    const ir::Expr call = MakeRawCall("spe_fill_n", {
                                                        { "spe.func_name",     std::string("spe_fill_n") },
                                                        { "spe.dtype",         std::string("int8_t")     },
                                                        { "spe.element_bytes", 8                         }
    });
    EXPECT_EQ(cast_abi->template_maker(call.As<ir::Call>()), "int8_t, float");
    // MakeTemplate still dispatches on spe.func_name when called as the legacy entry point.
    EXPECT_EQ(MakeTemplate(call.As<ir::Call>()), "8");
}

}  // namespace
}  // namespace spacemit::optimizer_test
