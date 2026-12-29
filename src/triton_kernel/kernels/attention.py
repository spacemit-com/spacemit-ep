# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
import triton
import triton.language as tl
from spacemit_triton_aot import grouped_rows


@triton.jit
def spine_triton_attention_f16(q, k, v, out, length, rows, q_pitch, k_pitch, v_pitch, out_pitch):
    r = tl.arange(0, 16)
    n = tl.arange(0, 32)
    d = tl.arange(0, 64)
    query = tl.load(q + r[:, None] * q_pitch + d[None, :], r[:, None] < rows, 0)
    high = tl.full((16,), -float("inf"), tl.float32)
    denom = tl.full((16,), 0.0, tl.float32)
    numer = tl.full((16, 64), 0.0, tl.float32)
    for block in range(tl.cdiv(length, 32)):
        j = block * 32 + n
        key = tl.load(k + j[None, :] * k_pitch + d[:, None], j[None, :] < length, 0)
        # Keep the dot product wide until the Attention scale has been applied.
        score = tl.dot(query, key, out_dtype=tl.float32) * 0.125
        score = tl.where(j[None, :] < length, score, -float("inf"))
        new_high = tl.maximum(high, tl.max(score, 1))
        scale = tl.exp(high - new_high)
        weight = tl.exp(score - new_high[:, None])
        value = tl.load(v + j[:, None] * v_pitch + d[None, :], j[:, None] < length, 0)
        contribution = tl.dot(weight.to(tl.float16), value, out_dtype=tl.float32)
        numer = numer * scale[:, None] + contribution
        denom = denom * scale + tl.sum(weight, 1)
        high = new_high
    tl.store(out + r[:, None] * out_pitch + d[None, :], numer / denom[:, None], r[:, None] < rows)


@triton.jit
def spine_triton_attention_full_kv_f16(q, k, v, out, length, rows, q_pitch, k_pitch, v_pitch, out_pitch):
    i = tl.arange(0, 16)
    j = tl.arange(0, 256)
    d = tl.arange(0, 64)
    # One invocation covers a head. Load K/V once for all Q blocks.
    key = tl.load(k + j[None, :] * k_pitch + d[:, None], j[None, :] < length, 0)
    value = tl.load(v + j[:, None] * v_pitch + d[None, :], j[:, None] < length, 0)
    for block in range(tl.cdiv(rows, 16)):
        r = block * 16 + i
        query = tl.load(q + r[:, None] * q_pitch + d[None, :], r[:, None] < rows, 0)
        score = tl.dot(query, key, out_dtype=tl.float32) * 0.125
        score = tl.where(j[None, :] < length, score, -float("inf"))
        weight = tl.exp(score - tl.max(score, 1)[:, None])
        normalizer = tl.sum(weight, 1)
        result = tl.dot(weight.to(tl.float16), value, out_dtype=tl.float32) / normalizer[:, None]
        tl.store(out + r[:, None] * out_pitch + d[None, :], result, r[:, None] < rows)


ATTRIBUTES = dict(q_scale=(1., .125), k_scale=(1., 1.), v_scale=(1., 1.), qk_scale=(1., 1.))

KERNELS = [
    grouped_rows("pd_op.attention", spine_triton_attention_f16, dtype="fp16", block_size=64, rows=16,
                 inputs=("q", "k", "v"), output="out", sequence=("k", "v"),
                 groups="q_num_heads", equal_groups="kv_num_heads", attributes=ATTRIBUTES),
    grouped_rows("pd_op.attention", spine_triton_attention_full_kv_f16, dtype="fp16", block_size=64, rows=256,
                 inputs=("q", "k", "v"), output="out", sequence=("k", "v"),
                 length_range=(160, 256), balanced_workers=True,
                 groups="q_num_heads", equal_groups="kv_num_heads", attributes=ATTRIBUTES, priority=10),
]
