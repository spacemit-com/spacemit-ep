# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Host tests for the replacement library. No installed Triton or EP required."""
import ctypes
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[2] / "tools/triton_aot"
with patch.object(sys, "path", [str(TOOLS), *sys.path]):
    cli = runpy.run_path(str(TOOLS / "triton_cli"))


class CliTest(unittest.TestCase):
    def setUp(self):
        self.spec = dict(entry="copy_tile", signature={"x": "*fp16", "out": "*fp16"},
                         args={"x": "row", "out": "output"}, width=32, shared_bytes=0, undefined=[],
                         operator=dict(kind="pointwise", priority=0, attributes={}, alias="disjoint"))
        self.manifest = dict(version=5, target="spacemit-a100", kernels=[self.spec])

    def test_contract_allows_code_changes_only(self):
        check = cli["check_base"]
        check([dict(self.spec, source="copy.py", source_sha256="changed", sha256="new")],
              self.manifest, "spacemit-a100")
        for diff in (dict(shared_bytes=16), dict(width=64), dict(entry="unknown"),
                     dict(signature={"out": "*fp16", "x": "*fp16"}),
                     dict(operator=dict(self.spec["operator"], alias="exact"))):
            with self.subTest(diff=diff), self.assertRaisesRegex(ValueError, "incompatible"):
                check([dict(self.spec, **diff)], self.manifest, "spacemit-a100")
        for diff in (dict(version=4), dict(target="other")):
            with self.assertRaisesRegex(ValueError, "same K3 target"):
                check([self.spec], dict(self.manifest, **diff), "spacemit-a100")

    def test_publish_and_failed_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "output dir" / "kernels.so"
            base = Path(directory) / "manifest.json"
            base.write_text(json.dumps(self.manifest))
            spec = self.spec.copy()

            def compile_stub(sources, tmp):
                obj = tmp / "copy.o"
                subprocess.run(["cc", "-x", "c", "-c", "-fPIC", "-o", obj, "-"],
                               input="int copy_tile(void) { return 42; }", text=True, check=True)
                return [spec], [obj], "spacemit-a100", "fixture"

            build = cli["build"]
            with patch.dict(build.__globals__, compile_kernels=compile_stub):
                build([], dest, base)
                lib = ctypes.CDLL(str(dest))
                self.assertEqual(lib.copy_tile(), 42)
                names = (ctypes.c_char_p * 3).in_dll(lib, "spacemit_triton_v1")
                self.assertEqual(list(names), [b"copy_tile", cli["kernel_contract"](spec).encode(), None])
                original = dest.read_bytes()
                spec["width"] = 64
                with self.assertRaisesRegex(ValueError, "incompatible"):
                    build([], dest, base)
                self.assertEqual(dest.read_bytes(), original)
                spec["entry"] = "missing"
                with self.assertRaisesRegex(ValueError, "Missing shared library exports"):
                    build([], dest)
                self.assertEqual(dest.read_bytes(), original)
                self.assertEqual(list(dest.parent.iterdir()), [dest])

    def test_runtime_linkage(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory)
            script = prefix / "tools/triton_aot/triton_cli"
            package = prefix / "lib"
            external = prefix / "external"
            package.mkdir()
            external.mkdir()
            dest = prefix / "replace.so"
            spec = dict(self.spec, undefined=["spine_malloc"])

            def compile_stub(sources, tmp):
                obj = tmp / "copy.o"
                subprocess.run(["cc", "-x", "c", "-c", "-fPIC", "-o", obj, "-"],
                               input="extern int spine_malloc(void); int copy_tile(void) { return spine_malloc(); }",
                               text=True, check=True)
                return [spec], [obj], "spacemit-a100", "fixture"

            def runtime(path, symbol):
                subprocess.run(["cc", "-x", "c", "-shared", "-fPIC", f"-Wl,-soname,{path.name}", "-o", path, "-"],
                               input=f"int {symbol}(void) {{ return 42; }}", text=True, check=True)

            build = cli["build"]
            with patch.dict(build.__globals__, __file__=str(script), compile_kernels=compile_stub), \
                    patch.dict(os.environ, LD_LIBRARY_PATH=str(external)):
                # The external runtime must work when the installed core only consumes SpeRT.
                runtime(package / "libspacemit_core.so.2", "unrelated")
                runtime(external / "libspert.so.1", "spine_malloc")
                build([], dest)
                linked = subprocess.check_output(["readelf", "-d", dest], text=True)
                self.assertIn("[libspert.so.1]", linked)
                self.assertNotIn(str(prefix), linked)
                original = dest.read_bytes()

                # An incompatible packaged runtime must fail without publishing a new file.
                runtime(package / "libspert.so.1", "unrelated")
                with self.assertRaisesRegex(ValueError, "Cannot link kernels with SpeRT"):
                    build([], dest)
                self.assertEqual(dest.read_bytes(), original)

                (package / "libspert.so.1").unlink()
                runtime(package / "libspacemit_core.so.2", "spine_malloc")
                build([], dest)
                linked = subprocess.check_output(["readelf", "-d", dest], text=True)
                self.assertIn("[libspacemit_core.so.2]", linked)
                self.assertNotIn("libspert", linked)

    def test_help_without_triton(self):
        result = subprocess.run([sys.executable, "-S", TOOLS / "triton_cli", "--help"], check=True,
                                capture_output=True, text=True)
        self.assertIn("SPACEMIT_EP_TRITON_LIBRARY", result.stdout)
        self.assertNotIn("--spert", result.stdout)


if __name__ == "__main__":
    unittest.main()
