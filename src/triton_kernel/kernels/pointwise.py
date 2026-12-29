# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
import triton
import triton.language.extra.smt_rvisa as sr
from triton.language.extra.smt_rvisa import call as raw_call
from spacemit_triton_aot import pointwise

f16 = sr.f16
f32 = sr.f32
ADD_BLOCK = 256
GELU_BLOCK = 1024


@sr.raw_kernel
def add_raw(x: sr.mem(f16), y: sr.mem(f16), out: sr.mem(f16, out=True)):
    sr.vconfig(-1, 1)
    for offset in sr.range(0, ADD_BLOCK, 64):
        a = sr.vload(x, offset, dtype=f16)
        b = sr.vload(y, offset, dtype=f16)
        sr.vstore(out, offset, a + b)


@sr.raw_kernel
def gelu_raw(x: sr.mem(f16), out: sr.mem(f16, out=True)):
    sr.vconfig(-1, 1)
    for offset in sr.range(0, GELU_BLOCK, 64):
        z = sr.cast(sr.vload(x, offset, dtype=f16), f32)
        magnitude = sr.abs(z)
        # Fit Phi(-|z|) on [0, 4], with |z| as the least-squares weight.
        # Outside that interval the magnitude of the GELU correction is below 1.27e-4.
        t = sr.vmin(magnitude, 4.0) * 0.5 - 1.0
        poly = (0.0032890151088 * t - 0.0041893633136) * t - 0.014570516789
        poly = (poly * t + 0.029912267677) * t + 0.012686241475
        poly = (poly * t - 0.086380222459) * t + 0.072621537804
        poly = (poly * t + 0.071960054846) * t - 0.21603463148
        poly = (poly * t + 0.21596734496) * t - 0.10797972427
        poly = poly * t + 0.022750078794
        tail = sr.select(magnitude < 4.0, poly, 0.0)
        cdf = sr.select(z < 0.0, tail, 1.0 - tail)
        sr.vstore(out, offset, sr.cast(z * cdf, f16))


@triton.jit
def spine_triton_add_f16(x, y, out):
    raw_call(add_raw, outputs=[], inputs=[x, y, out])


@triton.jit
def spine_triton_gelu_f16(x, out):
    raw_call(gelu_raw, outputs=[], inputs=[x, out])


KERNELS = [
    pointwise("pd_op.add", spine_triton_add_f16, dtype="fp16", block_size=ADD_BLOCK, allow_inplace=True),
    pointwise("pd_op.gelu", spine_triton_gelu_f16, dtype="fp16", block_size=GELU_BLOCK,
              allow_inplace=True, attributes=dict(approximate=("none", "none"))),
]
