// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "utils/utils.h"

namespace spacemit::operator_impl {
struct SpineDefaultExecutorOptions {
    static constexpr int64_t kDefaultShapeBucketSize = 5;
    bool                     disable_float16_epilogue{ false };
    int64_t                  dense_accuracy_level{ 1 };
    int64_t                  shape_bucket_size{ kDefaultShapeBucketSize };
    bool                     use_triton{ false };
};
}  // namespace spacemit::operator_impl
