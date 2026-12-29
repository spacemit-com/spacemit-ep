# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Test-only second signature for exercising archive composition."""
import triton
import triton.language as tl
from spacemit_triton_aot import pointwise


@triton.jit
def spine_test_copy(x, y):
    d = tl.arange(0, 32)
    tl.store(y + d, tl.load(x + d))


KERNELS = [
    pointwise("pd_op.copy", spine_test_copy, dtype="fp32", block_size=32),
]
