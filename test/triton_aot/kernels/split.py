# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
import triton
import triton.language.extra.smt_rvisa as sr
from triton.language.extra.smt_rvisa import call as raw_call
from spacemit_triton_aot import whole

f32 = sr.f32


@sr.raw_kernel
def split_raw(x: sr.mem(f32), first: sr.mem(f32, out=True), last: sr.mem(f32, out=True),
              first_size: sr.index, last_size: sr.index):
    for i in sr.range(0, first_size, 1):
        sr.sstore(first, i, sr.sload(x, i, dtype=f32))
    for i in sr.range(0, last_size, 1):
        sr.sstore(last, i, sr.sload(x, first_size + i, dtype=f32))


@triton.jit
def spine_triton_split2_f32(x, first, last, first_size, last_size):
    raw_call(split_raw, outputs=[], inputs=[x, first, last, first_size, last_size])


KERNELS = [
    whole("pd_op.split", spine_triton_split2_f32, dtype="fp32", inputs=1, outputs=2,
          scalars=[(1, -1), (2, -1)], attributes=dict(axis=(0, 0))),
]
