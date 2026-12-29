# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
import triton
import triton.language as tl
from spacemit_triton_aot import pointwise


@triton.jit
def spine_triton_relu_f16(x, out, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    value = tl.load(x + i)
    tl.store(out + i, tl.where(value < 0.0, 0.0, value))


KERNELS = [
    pointwise("pd_op.relu", spine_triton_relu_f16, dtype="fp16", block_size=256, allow_inplace=True),
]
