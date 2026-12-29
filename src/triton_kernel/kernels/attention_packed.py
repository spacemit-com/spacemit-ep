# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
import triton
import triton.language.extra.smt_rvisa as sr
from triton.language.extra.smt_rvisa import call as raw_call
from spacemit_triton_aot import PipelineSchedule as S, pipeline, stage

f16 = sr.f16
f32 = sr.f32


@sr.raw_kernel
def packed_qk_raw(q: sr.mem(f16), k: sr.mem(f16), s: sr.mem(f32, out=True), blocks: sr.index):
    # Packed Q and K have 2 and 4 IME2 cubes per depth tile.
    sr.vconfig(-1, 1)
    for cb in sr.range(0, blocks, 1):
        acc = sr.vzero(f32, group=8)
        for kc in sr.range(0, 8, 1):
            a = sr.vload(q, kc * 128, group=2)
            b = sr.vload(k, cb * 2048 + kc * 256, group=4)
            acc = sr.vmadot(acc, a, b)
        c1 = sr.vpack(acc, 8)
        c2 = sr.vpack(c1, 16)
        score = sr.vshape(c2, (16, 32))
        sr.vstore(s, cb * 512, score, shape=(16, 32))


@sr.raw_kernel
def packed_pv_raw(p: sr.mem(f16), v: sr.mem(f16), o: sr.mem(f32, out=True), depth_tiles: sr.index):
    sr.vconfig(-1, 1)
    for cb in sr.range(0, 2, 1):
        acc = sr.vzero(f32, group=8)
        for kc in sr.range(0, depth_tiles, 1):
            a = sr.vload(p, kc * 128, group=2)
            b = sr.vload(v, cb * depth_tiles * 256 + kc * 256, group=4)
            acc = sr.vmadot(acc, a, b)
        c1 = sr.vpack(acc, 8)
        c2 = sr.vpack(c1, 16)
        result = sr.vshape(c2, (16, 32))
        sr.vstore(o, cb * 512, result, shape=(16, 32))


@triton.jit
def attention_qk(q, k, s, blocks):
    raw_call(packed_qk_raw, outputs=[], inputs=[q, k, s, blocks])


@triton.jit
def attention_pv(p, v, o, depth_tiles):
    raw_call(packed_pv_raw, outputs=[], inputs=[p, v, o, depth_tiles])


@sr.raw_kernel
def packed_softmax_raw(s: sr.mem(f32), p: sr.mem(f16, out=True), inv: sr.mem(f32, out=True), blocks: sr.index):
    sr.vconfig(-1, 1)
    for row in sr.range(0, 16, 1):
        top = sr.vload(s, row * 256, dtype=f32)
        for block in sr.range(1, blocks, 1):
            scores = sr.vload(s, row * 256 + block * 64, dtype=f32)
            top = sr.vmax(top, scores)
        highest = sr.vreduce_max(top)
        total = sr.vzero(f32)
        for block in sr.range(0, blocks, 1):
            centered = (sr.vload(s, row * 256 + block * 64, dtype=f32) - highest) * 0.125
            weight = sr.cast(sr.vexp(centered), f16)
            sr.vstore(p, row * 256 + block * 64, weight)
            # Normalize the same weights consumed by the value product.
            total = total + sr.cast(weight, f32)
        sr.sstore(inv, row, 1.0 / sr.vreduce_sum(total))


@sr.raw_kernel
def finish_raw(dense: sr.mem(f32), inv: sr.mem(f32), out: sr.mem(f16, out=True),
               rows: sr.index, pitch: sr.index):
    sr.vconfig(-1, 1)
    for row in sr.range(0, rows, 1):
        x = sr.vload(dense, row * 64, dtype=f32)
        scale = sr.sload(inv, row, dtype=f32)
        sr.vstore(out, row * pitch, sr.cast(x * scale, f16))


@triton.jit
def attention_softmax(s, p, inv, blocks):
    raw_call(packed_softmax_raw, outputs=[], inputs=[s, p, inv, blocks])


@triton.jit
def attention_finish(dense, inv, out, rows, pitch):
    raw_call(finish_raw, outputs=[], inputs=[dense, inv, out, rows, pitch])


PIPELINE_ATTRIBUTES = dict(q_scale=(1., .125), k_scale=(1., 1.), v_scale=(1., 1.), qk_scale=(1., 1.))
PIPELINE_SCRATCH = dict(
    k=("fp16", 256 * 64), v=("fp16", 256 * 64), q=("fp16", 16 * 64),
    probabilities=("fp16", 16 * 256), packed_p=("fp16", 16 * 256), pad=("fp16", 256),
    tile=("fp32", 16 * 256), dense=("fp32", 16 * 256), inverse=("fp32", 16))

# The schedule describes layout conversion and stage order. Arithmetic remains in Triton stages.
PIPELINE_SCHEDULE = [
    S.let("key_tiles", "ceildiv(length, 32)"),
    S.let("value_tiles", "ceildiv(length, 8)"),
    S.let("softmax_blocks", "ceildiv(length, 64)"),
    S.fill(("pad", 0, 256), 0),
    S.pack("row", 32, 8, ("input", 1, 0), ("k", 0, 16384),
           ("pitch(1) * 2", 2), (4096, 512), ("length", 64), ("key_tiles", 8, 32, 8), "pad"),
    S.pack("column_transpose", 8, 32, ("input", 2, 0), ("v", 0, 16384),
           ("pitch(2) * 2", 2), ("value_tiles * 512", 512), ("length", 64), (2, "value_tiles", 32, 8), "pad"),
    S.loop("row", "length", 16, [
        S.let("rows", "min(16, length - row)"),
        S.pack("row", 16, 8, ("input", 0, "row"), ("q", 0, 1024),
               ("pitch(0) * 2", 2), (2048, 256), ("rows", 64), (1, 8, 16, 8), "pad"),
        S.call(attention_qk, [("q", 0, 1024), ("k", 0, 16384), ("tile", 0, 4096)],
               ["key_tiles"]),
        S.loop("r", 16, 1, [
            S.loop("t", "key_tiles", 1, [
                S.copy(("dense", "r * 256 + t * 32", 32), ("tile", "(t * 16 + r) * 32", 32)),
            ]),
            S.fill(("dense", "r * 256 + length", "softmax_blocks * 64 - length"), "-inf"),
        ]),
        S.call(attention_softmax,
               [("dense", 0, 4096), ("probabilities", 0, 4096), ("inverse", 0, 16)], ["softmax_blocks"]),
        S.pack("row", 16, 8, ("probabilities", 0, 4096), ("packed_p", 0, 4096),
               (512, 2), ("value_tiles * 256", 256), ("rows", "length"), (1, "value_tiles", 16, 8), "pad"),
        S.call(attention_pv, [("packed_p", 0, 4096), ("v", 0, 16384), ("tile", 0, 4096)],
               ["value_tiles"]),
        S.loop("r", "rows", 1, [
            S.copy(("dense", "r * 64", 32), ("tile", "r * 32", 32)),
            S.copy(("dense", "r * 64 + 32", 32), ("tile", "(16 + r) * 32", 32)),
        ]),
        S.call(attention_finish,
               [("dense", 0, 4096), ("inverse", 0, 16),
                ("output", 0, "row", "(rows - 1) * pitch(3) + 64")], ["rows", "pitch(3)"]),
    ]),
]

KERNELS = [
    pipeline(attention_qk, "pd_op.attention", name="spine_triton_attention_packed_f16",
             dtype="fp16", stage_dtype=("fp16", "fp16", "fp32"), scalar_names=("blocks",), inputs=3, outputs=1,
             groups="q_num_heads", equal_groups="kv_num_heads", width=64, length=(160, 256),
             scratch=PIPELINE_SCRATCH, schedule=PIPELINE_SCHEDULE, attributes=PIPELINE_ATTRIBUTES, priority=100),
    stage(attention_softmax, dtype=("fp32", "fp16", "fp32"), scalar_names=("blocks",)),
    stage(attention_pv, dtype=("fp16", "fp16", "fp32"), scalar_names=("depth_tiles",)),
    stage(attention_finish, dtype=("fp32", "fp32", "fp16"), scalar_names=("rows", "pitch")),
]
