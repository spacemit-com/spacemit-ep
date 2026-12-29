# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Host tests for package validation and code generation. No Triton installation required."""
import json
from pathlib import Path
import runpy
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
exporter = runpy.run_path(str(ROOT / "tools/triton_aot/export.py"))
registration = runpy.run_path(str(ROOT / "tools/triton_aot/spacemit_triton_aot.py"))


class RegistryTest(unittest.TestCase):
    def test_registration_helpers(self):
        pointwise = registration["pointwise"]
        grouped_rows = registration["grouped_rows"]
        relu = SimpleNamespace(__name__="relu", arg_names=["x", "result", "BLOCK"], constexprs=[2])
        desc = pointwise("pd_op.relu", relu, dtype="fp16", block_size=256)
        spec = exporter["describe"](**desc)
        self.assertEqual(spec["args"], {"x": "row", "result": "output"})
        self.assertEqual(spec["signature"], {"x": "*fp16", "result": "*fp16"})
        self.assertEqual(spec["constexprs"], {"BLOCK": spec["width"]})
        self.assertEqual(spec["operator"]["alias"], "disjoint")
        inplace = pointwise("pd_op.relu", relu, dtype="fp16", block_size=256, allow_inplace=True)
        self.assertEqual(exporter["describe"](**inplace)["operator"]["alias"], "exact")
        with self.assertRaisesRegex(ValueError, "positive integer block_size"):
            pointwise("pd_op.relu", relu, dtype="fp16", block_size=True)
        with self.assertRaisesRegex(ValueError, "trailing tl.constexpr"):
            pointwise("pd_op.relu", SimpleNamespace(arg_names=relu.arg_names, constexprs=[0]),
                      dtype="fp16", block_size=256)

        reduction = SimpleNamespace(__name__="reduce", arg_names=["row", "result"])
        desc = registration["last_axis"]("pd_op.sum", reduction, dtype="fp32", width=64)
        spec = exporter["describe_stage"](**desc)
        self.assertEqual(spec["signature"], {"row": "*fp32", "result": "*fp32"})
        self.assertEqual((spec["operator"]["axis"], spec["operator"]["keepdim"]), ("axis", "keepdim"))

        split = SimpleNamespace(__name__="split", arg_names=["x", "first", "second", "n_first"])
        whole = registration["whole"]
        desc = whole("pd_op.split", split, dtype=("fp32", "fp32", "fp16"), inputs=1, outputs=2,
                     scalars=[(1, -1)], attributes={"axis": (0, 0)})
        spec = exporter["describe_stage"](**desc)
        self.assertEqual(spec["signature"], {"x": "*fp32", "first": "*fp32", "second": "*fp16", "n_first": "i32"})
        self.assertEqual(spec["operator"]["scalars"], [(1, -1)])
        self.assertEqual(spec["operator"]["attributes"], {"axis": (0, 0)})
        with self.assertRaisesRegex(ValueError, "declared i32 scalars"):
            whole("pd_op.split", split, dtype="fp32", inputs=1, outputs=2)

        attention = SimpleNamespace(__name__="attention", arg_names=["q", "k", "v", "out", "length", "rows",
                                                                        "q_pitch", "k_pitch", "v_pitch", "out_pitch"])
        grouped = grouped_rows("pd_op.attention", attention, dtype="fp16", block_size=64, rows=16,
                               inputs=("q", "k", "v"), output="out", sequence=("k", "v"),
                               groups="q_num_heads", equal_groups="kv_num_heads")
        self.assertEqual(exporter["describe"](**grouped)["operator"]["kind"], "grouped_rows")

    def test_pipeline_resolves_kernel_references(self):
        call = registration["PipelineSchedule"].call
        qk = SimpleNamespace(__name__="attention_qk", arg_names=["q", "k", "score", "blocks"])
        finish = SimpleNamespace(__name__="attention_finish", arg_names=["score", "out"])
        score = ("score", 0, 64)
        qk_buffers = [("input", 0, 0), ("input", 1, 0), score]
        blocks = ["ceildiv(length, 32)"]
        steps = [
            call(qk, qk_buffers, blocks),
            call(finish, [score, ("output", 0, 0)]),
        ]
        plan = registration["pipeline"](
            qk, "pd_op.attention", name="packed_attention", dtype="fp16",
            stage_dtype=("fp16", "fp16", "fp32"), scalar_names=("blocks",), inputs=2, outputs=1,
            groups="q_num_heads", equal_groups="kv_num_heads", width=64, length=(160, 256),
            scratch={"score": ("fp32", 64)}, schedule=steps)
        self.assertEqual(plan["signature"], {"q": "*fp16", "k": "*fp16", "score": "*fp32", "blocks": "i32"})
        last = registration["stage"](finish, dtype=("fp32", "fp16"))
        specs = [exporter["describe_stage"](**desc) for desc in (plan, last)]
        entry, = exporter["operator_entries"](specs)
        self.assertIn('BindHeadPipeline<2, 1, 16>(args, "packed_attention"', entry.factory)
        self.assertIn("triton_kernel::Kernels().attention_qk(", entry.factory)
        self.assertIn("triton_kernel::Kernels().attention_finish(", entry.factory)
        with self.assertRaisesRegex(ValueError, "Unknown pipeline stage attention_finish"):
            exporter["operator_entries"](specs[:1])
        steps[0] = call("attention.qk.16x32x8", qk_buffers, blocks)
        with self.assertRaisesRegex(ValueError, r"Unknown pipeline stage attention\.qk\.16x32x8"):
            exporter["operator_entries"](specs)

    def test_distinct_signatures(self):
        specs = []
        for name, bindings, params in (
            ("copy_row", dict(x="row", y="output"), "i64,ptr,i64,ptr"),
            ("reduce_rows", dict(x="sequence", n="length", step="pitch:x", y="output"),
             "i64,ptr,i32,i32,i64,ptr"),
        ):
            fn = SimpleNamespace(__name__=name, arg_names=list(bindings))
            spec = exporter["describe"](fn, name, "fp32", 32, bindings)
            types = f"i64,{params},i32,i32,i32".split(",")
            signature = ", ".join(f"{t} %{i}" for i, t in enumerate(types))
            exporter["check_entry"](f"define void @{name}({signature})", spec)
            specs.append(spec)
        header = exporter["registry"](specs)
        self.assertIn("copy_row(call.context, 0, &call.views[0], 0, &call.views[1]", header)
        self.assertIn("call.length, call.pitches[0], 0, &call.views[1]", header)
        with self.assertRaises(ValueError):
            exporter["check_entry"]("define void @reduce_rows(i64 %0)", specs[1])
        with self.assertRaises(ValueError):
            exporter["describe"](fn, name, "fp32", 32, dict(bindings, step="pitch:missing"))


    def test_stage(self):
        signature = dict(a="*fp16", length="i32", out="*fp32")
        fn = SimpleNamespace(__name__="stage_entry", arg_names=list(signature))
        desc = exporter["describe_stage"](fn, "test.stage", signature)
        args = "i64 %0, i64 %1, ptr %2, i32 %3, i64 %4, ptr %5, i32 %6, i32 %7, i32 %8"
        exporter["check_entry"](f"define void @stage_entry({args})", desc)
        header = exporter["registry"]([desc])
        self.assertIn('{"test.stage", "fp16,fp32", 2, 1', header)
        self.assertIn("stage_entry(call.context, 0, &call.views[0], call.scalars[0], 0, &call.views[1], 1, 1, 1)",
                      header)
        self.assertIn("std::array<RowKernel, 0> kRegistry", header)
        with self.assertRaisesRegex(ValueError, "Duplicate stage"):
            exporter["check_variant"](desc, {**desc, "entry": "another_entry"})
        with self.assertRaisesRegex(ValueError, "Invalid AOT stage signature"):
            exporter["describe_stage"](fn, "test.stage", dict(signature, out="*i32"))

    def test_row_tile(self):
        bindings = dict(x="row", y="output", count="rows", stride="pitch:x")
        fn = SimpleNamespace(__name__="tile", arg_names=list(bindings))
        spec = exporter["describe"](fn, "test.tile", "fp16", 64, bindings, rows=16)
        abi = ["i64", "i64", "ptr", "i64", "ptr", "i32", "i32", "i32", "i32", "i32"]
        args = ", ".join(f"{t} %{i}" for i, t in enumerate(abi))
        exporter["check_entry"](f"define void @tile({args})", spec)
        header = exporter["registry"]([spec])
        self.assertIn("call.rows, call.pitches[0]", header)
        self.assertIn("}, 16}", header)
        with self.assertRaises(ValueError):
            exporter["describe"](fn, "test.tile", "fp16", 64, dict(bindings, count="length"), rows=16)


    def test_length_dispatch(self):
        bindings = dict(x="row", y="output", count="rows", length="length")
        def spec(name, **options):
            fn = SimpleNamespace(__name__=name, arg_names=list(bindings))
            desc = exporter["describe"](fn, "test.tile", "fp16", 64, bindings, **options)
            args = "i64 %0, i64 %1, ptr %2, i64 %3, ptr %4, i32 %5, i32 %6, i32 %7, i32 %8, i32 %9"
            exporter["check_entry"](f"define void @{name}({args})", desc)
            return desc
        generic = spec("generic", rows=16)
        bounded = spec("bounded", rows=256, length_range=(160, 256), balanced_workers=True)
        exporter["check_variant"](bounded, generic)
        header = exporter["registry"]([generic, bounded])
        self.assertLess(header.index("void bounded("), header.index("void generic("))
        self.assertIn("}, 256, 160, 256, true}", header)
        with self.assertRaises(ValueError):
            exporter["check_variant"](bounded, spec("overlap", length_range=(128, 160)))


    def test_operator_plans(self):
        pointwise_args = dict(x="row", out="output")
        pointwise = SimpleNamespace(__name__="my_gelu", arg_names=list(pointwise_args))
        plan = dict(kind="pointwise", attributes=dict(approximate=("none", "none")))
        unary = exporter["describe"](pointwise, "pd_op.gelu", "fp16", 256, pointwise_args, operator=plan)
        exporter["check_entry"](
            "define void @my_gelu(i64 %0, i64 %1, ptr %2, i64 %3, ptr %4, i32 %5, i32 %6, i32 %7)", unary)
        header = exporter["registry"]([unary])
        self.assertIn('GetStringAttribute("approximate", "none") == "none"', header)
        self.assertIn('BindPointwise<2>(args, "my_gelu", false)', header)
        entry = exporter["operator_entries"]([unary])[0]
        self.assertEqual((entry.op, entry.name, entry.priority), ("pd_op.gelu", "my_gelu", 0))
        with self.assertRaisesRegex(ValueError, "distinct priorities"):
            exporter["registry"]([unary, {**unary, "entry": "other_gelu"}])

        sig = dict(x="*fp16", y="*fp32", out="*fp32", count="i32")
        stage = SimpleNamespace(__name__="my_stage", arg_names=list(sig))
        whole = dict(kind="whole", op="pd_op.split", inputs=2, outputs=1, scalars=[(2, -1)])
        spec = exporter["describe_stage"](stage, "test.whole", sig, operator=whole)
        exporter["check_entry"](
            "define void @my_stage(i64 %0, i64 %1, ptr %2, i64 %3, ptr %4, i64 %5, ptr %6,"
            " i32 %7, i32 %8, i32 %9, i32 %10)", spec)
        self.assertIn('BindWhole<3, 1>(args, "my_stage", "test.whole", "fp16,fp32,fp32", 2, {{{2, -1}}})',
                      exporter["registry"]([spec]))
        with self.assertRaisesRegex(ValueError, "Invalid whole-tensor scalar binding"):
            exporter["describe_stage"](stage, "test.whole", sig, operator=dict(whole, scalars=[(3, -1)]))

    def test_operator_plan_validation_errors(self):
        pointwise_args = dict(x="row", out="output")
        kernel = SimpleNamespace(__name__="relu", arg_names=list(pointwise_args))
        minimum = -(2**63)
        desc = registration["pointwise"]("pd_op.relu", kernel, dtype="fp16", block_size=256,
                                         attributes={"sentinel": (minimum, minimum)})
        spec = exporter["describe"](**desc)
        self.assertEqual(spec["operator"]["attributes"]["sentinel"], (minimum, minimum))
        exporter["check_entry"](
            "define void @relu(i64 %0, i64 %1, ptr %2, i64 %3, ptr %4, i32 %5, i32 %6, i32 %7)", spec)
        header = exporter["registry"]([spec])
        self.assertIn("GetIntAttribute(\"sentinel\", (-9223372036854775807LL - 1)) == "
                      "(-9223372036854775807LL - 1)", header)

        sig = dict(x="*fp16", out="*fp16", count="i32")
        stage = SimpleNamespace(__name__="split", arg_names=list(sig))
        whole = dict(kind="whole", op="pd_op.split", inputs=1, outputs=1, scalars=[(0, -1)])
        with self.assertRaisesRegex(ValueError, "scalars must be"):
            exporter["describe_stage"](stage, "test.split", sig,
                                       operator=dict(whole, scalars=[(0,)]))

        pipeline = dict(kind="pipeline", op="pd_op.copy", name="copy_rows", inputs=1, outputs=1,
                        groups="heads", equal_groups="out_heads", dtype="fp16", length=(1, 16), width=64,
                        scratch={"tmp": ("fp16", 64)}, schedule=[("copy", ("output", 0, 0),
                                                                    ("input", 0, 0))])
        copy = SimpleNamespace(__name__="copy", arg_names=["x", "out"])
        copy_sig = {"x": "*fp16", "out": "*fp16"}
        copy.arg_names = list(copy_sig)
        with self.assertRaisesRegex(ValueError, "pair of integers"):
            exporter["describe_stage"](copy, "test.copy", copy_sig, operator=dict(pipeline, length=None))

        spec = exporter["describe_stage"](copy, "test.copy", copy_sig,
                                          operator=dict(pipeline, schedule=[None]))
        exporter["check_entry"](
            "define void @copy(i64 %0, i64 %1, ptr %2, i64 %3, ptr %4, i32 %5, i32 %6, i32 %7)", spec)
        with self.assertRaisesRegex(ValueError, "Invalid schedule step"):
            exporter["registry"]([spec])

    def test_row_candidates_with_same_geometry(self):
        def candidate(name, approximate, priority):
            kernel = SimpleNamespace(__name__=name, arg_names=["x", "out"])
            desc = registration["pointwise"]("pd_op.gelu", kernel, dtype="fp16", block_size=256,
                                             attributes={"approximate": ("none", approximate)}, priority=priority)
            spec = exporter["describe"](**desc)
            spec["source"] = "gelu.py"
            exporter["check_entry"](
                f"define void @{name}(i64 %0, i64 %1, ptr %2, i64 %3, ptr %4, i32 %5, i32 %6, i32 %7)", spec)
            return spec

        erf, tanh = candidate("gelu_erf", "none", 10), candidate("gelu_tanh", "tanh", 20)
        exporter["check_variant"](tanh, erf)
        header = exporter["registry"]([erf, tanh])
        self.assertLess(header.index('BindPointwise<2>(args, "gelu_tanh"'),
                        header.index('BindPointwise<2>(args, "gelu_erf"'))
        self.assertIn('"gelu.py:gelu_tanh"', header)
        with self.assertRaisesRegex(ValueError, "Duplicate entry"):
            exporter["check_variant"](erf, erf)
        with self.assertRaisesRegex(ValueError, "distinct priorities"):
            exporter["registry"]([erf, candidate("gelu_other", "tanh", 10)])
        legacy = {key: value for key, value in tanh.items() if key != "operator"}
        with self.assertRaisesRegex(ValueError, "Duplicate unrestricted dispatch"):
            exporter["check_variant"](legacy, erf)

    def test_pipeline_checks_stage_signature_and_expressions(self):
        sig = dict(x="*fp32", out="*fp32")
        fn = SimpleNamespace(__name__="copy", arg_names=list(sig))
        plan = dict(kind="pipeline", op="pd_op.copy", name="copy_rows", inputs=1, outputs=1, groups="heads",
                    equal_groups="out_heads", dtype="fp32", length=(1, 16), width=64,
                    scratch=dict(tmp=("fp32", 64)),
                    schedule=[("call", "test.copy", [("input", 0, 0), ("output", 0, 0)], [])])
        spec = exporter["describe_stage"](fn, "test.copy", sig, operator=plan)
        exporter["check_entry"](
            "define void @copy(i64 %0, i64 %1, ptr %2, i64 %3, ptr %4, i32 %5, i32 %6, i32 %7)", spec)
        header = exporter["registry"]([spec])
        self.assertIn('BindHeadPipeline<1, 1, 32>', header)
        self.assertIn('triton_kernel::Kernels().copy(', header)
        plan["schedule"] = [("call", "test.copy", [("input", 0, "pitch(2)"), ("output", 0, 0)], [])]
        with self.assertRaisesRegex(ValueError, "Unsupported schedule expression"):
            exporter["registry"]([{**spec, "operator": {**spec["operator"], "schedule": plan["schedule"]}}])


class PackageTest(unittest.TestCase):
    def test_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.30)
project(import_test NONE)
set(CMAKE_SYSTEM_PROCESSOR riscv64)
include("{ROOT}/src/triton_kernel/import_aot.cmake")
spacemit_import_triton("${{CMAKE_CURRENT_SOURCE_DIR}}")
""")

            def configure(error=None):
                result = subprocess.run(["cmake", "-S", tmp, "-B", root / "build"],
                                        capture_output=True, text=True)
                if error:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(error, result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)

            configure("Incomplete Triton AOT package")
            files = {}
            for name in ("triton_registry.h", "libspacemit_triton.a"):
                (root / name).write_text("fixture")
                files[name] = exporter["digest"](root / name)
            manifest = dict(files=files, version=1, target="spacemit-a100", kernels=[{}])
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            configure("Unsupported or empty")
            path.write_text(json.dumps({**manifest, "version": 5}))
            configure()
            for version in (1, 2, 3, 4, 6):
                path.write_text(json.dumps({**manifest, "version": version}))
                configure("Unsupported or empty")
            for key, value in (("target", "wrong"), ("kernels", [])):
                path.write_text(json.dumps({**manifest, key: value}))
                configure("Unsupported or empty")
            path.write_text(json.dumps({**manifest, "version": 5}))
            for name in files:
                (root / name).write_text("stale")
                configure("checksum mismatch")
                (root / name).write_text("fixture")


if __name__ == "__main__":
    unittest.main()
