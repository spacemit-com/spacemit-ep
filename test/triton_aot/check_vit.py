# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Verify five ViT-B/16 runner outputs and completed Default dispatch events."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(actual, reference):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise ValueError("Output shape or dtype mismatch")
    a, b = (x.ravel().astype(np.float64) for x in (actual, reference))
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Non-finite logits")
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    cosine = np.dot(a, b) / norm if norm else 0
    if cosine < 0.999 and not np.allclose(a, b, atol=1e-3, rtol=1e-3):
        raise ValueError(f"FP16 tolerance exceeded (cosine {cosine})")
    return cosine, np.max(np.abs(a - b))


def check(run, model, workers, triton, baseline=None, pointwise=False, attention_entry=None):
    trace, = run.glob("trace*.json")
    session = [event["args"] for event in json.loads(trace.read_text())
               if event["cat"] == "Session" and "dispatches" in event["args"]]
    if len(session) != 5:
        raise ValueError(f"Expected 5 completed partitions, found {len(session)}")
    entries = ("spine_triton_attention_f16", "spine_triton_attention_full_kv_f16",
               "spine_triton_attention_packed_f16")
    for args in session:
        names = args["dispatches"].split(",")
        counts = (sum(names.count(entry) for entry in entries),
                  names.count("attention") + names.count("attention_cooperative"))
        if int(args["workers"]) != workers or counts != ((12, 0) if triton else (0, 12)):
            raise ValueError(f"Unexpected Attention counts {counts} or worker count {args['workers']}")
        if attention_entry and names.count(attention_entry) != 12:
            raise ValueError(f"Expected 12 completions of {attention_entry}")
        pointwise_counts = (names.count("spine_triton_add_f16"), names.count("spine_triton_gelu_f16"))
        if pointwise_counts != ((25, 12) if pointwise else (0, 0)):
            raise ValueError(f"Unexpected Add/GELU counts {pointwise_counts}")
    results = []
    for i in range(5):
        file = Path(f"test_case_{i}/output_0.npy")
        actual = np.load(run / "results" / file)
        golden = np.load(model / file)
        row = list(compare(actual, golden))
        if np.argmax(actual) != np.argmax(golden):
            raise ValueError(f"Top-1 mismatch for {file}")
        if baseline:
            row.extend(compare(actual, np.load(baseline / "results" / file)))
        results.append(row)
    metrics = np.array(results)
    print(run, "5/5", "min cosine", metrics[:, 0].min(), "max error", metrics[:, 1].max(), "top-1 matches", len(results))
    if baseline:
        print("vs native", metrics[:, 2].min(), metrics[:, 3].max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--triton", action="store_true", help="Require all 12 layers to use Triton")
    parser.add_argument("--attention-entry", help="Require a specific Triton Attention variant")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--pointwise", action="store_true", help="Require 25 Triton Add and 12 Triton GELU nodes")
    args = parser.parse_args()
    check(args.run, args.model, args.workers, args.triton, args.baseline, args.pointwise, args.attention_entry)
