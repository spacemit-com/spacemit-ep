# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
import triton
import triton.language.extra.smt_rvisa as sr
from triton.language.extra.smt_rvisa import call as raw_call
from spacemit_triton_aot import last_axis

f32 = sr.f32


@sr.raw_kernel
def sum_raw(x: sr.mem(f32), out: sr.mem(f32, out=True)):
    sr.vconfig(-1, 1)
    row = sr.vload(x, 0, dtype=f32)
    sr.sstore(out, 0, sr.vreduce_sum(row))


@triton.jit
def spine_triton_reduce_sum64_f32(x, out):
    raw_call(sum_raw, outputs=[], inputs=[x, out])


KERNELS = [
    last_axis("pd_op.sum", spine_triton_reduce_sum64_f32, dtype="fp32", width=64),
]
