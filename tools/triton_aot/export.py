# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Build a private K3 AOT archive and a matching typed kernel registry."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import tempfile
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from operator_registry import cpp_string, operator_entries, operator_plan


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(kernel, op, dtype, width, args, rows=1, length_range=None, balanced_workers=False, operator=None):
    name = kernel.__name__
    if not re.fullmatch(r"[A-Za-z_]\w*", name, re.ASCII) or not re.fullmatch(r"[\w.]+", op, re.ASCII):
        raise ValueError("Invalid symbol or operation name")
    runtime_args = kernel.arg_names
    constexprs = getattr(kernel, "constexprs", ())
    if constexprs:
        if not operator or operator.get("kind") != "pointwise" or tuple(constexprs) != (len(runtime_args) - 1,):
            raise ValueError(f"Expected an optional trailing pointwise block-size constexpr for {name}")
        runtime_args = runtime_args[:-1]
    if list(args) != runtime_args or dtype not in ("fp16", "fp32") or not 0 < width <= 2**31 - 1:
        raise ValueError(f"Invalid signature for {name}")
    if type(rows) is not int or not 0 < rows <= 2**16 or (rows > 1 and "rows" not in args.values()):
        raise ValueError(f"Invalid row tile for {name}")
    if length_range is not None:
        first, last = length_range
        if type(first) is not int or type(last) is not int or not 1 <= first <= last <= 2**31 - 1:
            raise ValueError(f"Invalid sequence length range for {name}")
    elif balanced_workers:
        raise ValueError("Worker balance constraints require a sequence length range")
    ports = {key: role for key, role in args.items() if role in ("row", "sequence", "output")}
    roles = list(ports.values())
    if roles.count("output") != 1 or roles[-1] != "output":
        raise ValueError("Expected a single output after all input tensors")
    signature = {}
    for arg, role in args.items():
        if arg in ports:
            signature[arg] = "*" + dtype
        elif role in ("length", "rows") or (role.startswith("pitch:") and role[6:] in ports):
            signature[arg] = "i32"
        else:
            raise ValueError(f"Unsupported binding {role} for {arg}")
    spec = dict(entry=name, op=op, dtype=dtype, width=width, rows=rows, args=args, signature=signature,
                length_range=length_range, balanced_workers=balanced_workers)
    if constexprs:
        spec["constexprs"] = {kernel.arg_names[-1]: width}
    if operator is not None:
        spec["operator"] = operator_plan(spec, operator)
    return spec


def describe_stage(kernel, stage, signature, operator=None):
    name = kernel.__name__
    if (not re.fullmatch(r"[A-Za-z_]\w*", name, re.ASCII) or
            not re.fullmatch(r"[A-Za-z0-9_.]+", stage) or list(signature) != kernel.arg_names or
            any(typ not in ("*fp16", "*fp32", "i32") for typ in signature.values())):
        raise ValueError(f"Invalid AOT stage signature for {name}")
    spec = dict(entry=name, stage=stage, signature=signature)
    if operator is not None:
        spec["operator"] = operator_plan(spec, operator)
    return spec


def check_entry(llir, spec):
    abi = ["i64"]
    for typ in spec["signature"].values():
        abi.extend(["i64", "ptr"] if typ.startswith("*") else [typ])
    abi.extend(["i32"] * 3)
    match = re.search(rf"define void @{spec['entry']}\(([^)]*)\)", llir)
    if not match or [arg.split()[0] for arg in match[1].split(",")] != abi:
        raise ValueError("Incompatible spine-triton launcher ABI")
    # Only constant per-program TCM requests can be checked at bind time.
    requests = re.findall(r"call ptr @spine_thread_tcm_malloc\(i64 %\w+, i64 (\d+)\)", llir)
    if len(requests) != llir.count("call ptr @spine_thread_tcm_malloc") or len(requests) > 1:
        raise ValueError("Unsupported TCM allocation pattern")
    spec.update(abi=abi, shared_bytes=int(requests[0]) if requests else 0)


def kernel_contract(spec):
    """Hash only bindings shared by the EP and an independently compiled kernel."""
    ignored = {"source", "source_sha256", "sha256", "undefined"}
    contract = {k: v for k, v in spec.items() if k not in ignored}
    # A reordered pointer list can have the same LLVM types and different semantics.
    contract["signature"] = list(spec["signature"].items())
    return hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class RegistryWriter:
    """Small, deterministic writer for the generated C++ registry header."""

    def __init__(self):
        self.lines = []

    def write(self, *lines):
        self.lines.extend(lines)

    def write_functions(self, specs):
        self.write("}  // namespace builtin", "#define SPACEMIT_TRITON_HAS_LIBRARY 1",
                   "struct KernelFunctions : KernelLibrary {")
        for spec in specs:
            name = spec["entry"]
            self.write(f"    decltype(&builtin::{name}) {name} = &builtin::{name};")
        self.write("    KernelFunctions() {")
        for spec in specs:
            name = spec["entry"]
            self.write(f'        KernelLibrary::Bind("{name}", "{kernel_contract(spec)}", {name});')
        self.write("        KernelLibrary::CheckComplete();", "    }", "};",
                   "inline const KernelFunctions & Kernels() {",
                   "    static const KernelFunctions functions;", "    return functions;", "}")

    def write_operator_plans(self, entries, sources):
        if not entries:
            return
        self.write("#define SPACEMIT_TRITON_HAS_OPERATOR_PLANS 1",
                   "#define SPACEMIT_TRITON_HAS_PLAN_ORIGINS 1",
                   "inline constexpr std::string_view kOperatorPlanOrigins[] = {")
        for entry in entries:
            source = sources[entry.name]
            origin = f"{source}:{entry.name}" if source else entry.name
            self.write(f"    {cpp_string(origin)},")
        self.write("};", "#define SPACEMIT_TRITON_OPERATOR_PLANS \\")
        for index, entry in enumerate(entries):
            suffix = " \\" if index < len(entries) - 1 else ""
            self.write(f"    {{{cpp_string(entry.op)}, [](const DispatchInputs & args) {{ "
                       f"return ({entry.predicate}) ? {entry.factory} : nullptr; }}}},{suffix}")

    def render(self):
        return "\n".join([*self.lines, "}", ""])


def _stage_entry(spec, types):
    name = spec["entry"]
    nptr = nint = 0
    values = ["call.context"]
    for typ in spec["signature"].values():
        if typ.startswith("*"):
            values.extend(["0", f"&call.views[{nptr}]"])
            nptr += 1
        else:
            values.append(f"call.scalars[{nint}]")
            nint += 1
    values.extend(["1"] * 3)
    element_types = ",".join(typ[1:] for typ in spec["signature"].values() if typ.startswith("*"))
    params = ", ".join(types[t] for t in spec["abi"])
    declaration = f'extern "C" void {name}({params});'
    entry = (f"    {{{cpp_string(spec['stage'])}, {cpp_string(element_types)}, {nptr}, {nint}, "
             f"[](StageCall call) {{\n        Kernels().{name}({', '.join(values)});\n    }}}},")
    return declaration, entry


def _row_entry(spec, types):
    name = spec["entry"]
    ports = [arg for arg, typ in spec["signature"].items() if typ.startswith("*")]
    views = "".join(spec["args"][arg][0] for arg in ports)
    values = ["call.context"]
    for arg, role in spec["args"].items():
        if arg in ports:
            values.extend(["0", f"&call.views[{ports.index(arg)}]"])
        elif role == "length":
            values.append("call.length")
        elif role == "rows":
            values.append("call.rows")
        else:
            values.append(f"call.pitches[{ports.index(role[6:])}]")
    values.extend(["1"] * 3)
    if len(values) != len(spec["abi"]):
        raise ValueError("Argument count does not match verified entry")
    bounds = ""
    if spec["length_range"] is not None:
        first, last = spec["length_range"]
        bounds = f", {first}, {last}, {str(spec['balanced_workers']).lower()}"
    params = ", ".join(types[t] for t in spec["abi"])
    declaration = f'extern "C" void {name}({params});'
    entry = (f"    {{{cpp_string(spec['op'])}, {cpp_string(name)}, {cpp_string(views)}, {spec['dtype'][2:]}, "
             f"{spec['width']}, {spec['shared_bytes']}, [](RowCall call) {{\n"
             f"        Kernels().{name}({', '.join(values)});\n    }}, {spec['rows']}{bounds}}},")
    return declaration, entry


def registry(specs):
    types = {"i64": "int64_t", "ptr": "void *", "i32": "int32_t"}
    writer = RegistryWriter()
    writer.write("// Generated by tools/triton_aot/export.py", "#pragma once",
                 "namespace spacemit::triton_kernel {", "namespace builtin {")
    entries, stages = [], []
    # Constrained variants get first refusal. The unrestricted kernel is the fallback.
    for spec in sorted(specs, key=lambda spec: spec.get("length_range") is None):
        declaration, entry = (_stage_entry(spec, types) if "stage" in spec else _row_entry(spec, types))
        writer.write(declaration)
        (stages if "stage" in spec else entries).append(entry)
    writer.write_functions(specs)
    if entries:
        writer.write("inline constexpr RowKernel kRegistry[] = {", *entries, "};")
    else:
        writer.write("inline constexpr std::array<RowKernel, 0> kRegistry{};")
    if stages:
        writer.write("#define SPACEMIT_TRITON_HAS_STAGES 1", "inline constexpr StageKernel kStages[] = {",
                     *stages, "};")
    operators = sorted(operator_entries(specs), key=lambda entry: -entry.priority)
    writer.write_operator_plans(operators, {spec["entry"]: spec.get("source", "") for spec in specs})
    return writer.render()



def compile_one(kernel, spec, target, tmp, objects):
    import triton
    from triton.compiler import ASTSource

    name = spec["entry"]
    dump = tmp / name
    dump.mkdir()
    os.environ["SPINE_TRITON_DUMP_PATH"] = str(dump)
    source = ASTSource(kernel, signature=spec["signature"], constexprs=spec.get("constexprs"))
    binary = triton.compile(source, target=target)
    check_entry(binary.asm["llir"], spec)
    obj, = dump.glob("*.o")
    data = obj.read_bytes()
    if data[:6] != b"\x7fELF\x02\x01" or data[16:20] != b"\x01\x00\xf3\x00":
        raise ValueError("Expected a little-endian ELF64 RISC-V relocatable object")
    symbols = subprocess.check_output(["nm", "-g", "--defined-only", str(obj)], text=True)
    if not re.search(rf" T {name}$", symbols, re.MULTILINE):
        raise ValueError(f"Missing object symbol {name}")
    deps = subprocess.check_output(["nm", "-u", str(obj)], text=True).splitlines()
    if "stage" in spec and deps:
        raise ValueError(f"Stage {name} must not allocate or call external symbols: {deps}")
    spec.update(undefined=[row.split()[-1] for row in deps], sha256=digest(obj))
    return shutil.copyfile(obj, objects / (name + ".o"))


def check_variant(spec, previous):
    if spec["entry"] == previous["entry"]:
        raise ValueError(f"Duplicate entry {spec['entry']}")
    if "stage" in spec or "stage" in previous:
        if "stage" in spec and spec["stage"] == previous.get("stage"):
            raise ValueError(f"Duplicate stage {spec['stage']}")
        return
    # Operator plans bind an explicit entry and have their own priority checks.
    if "operator" in spec and "operator" in previous:
        return
    key = ("op", "dtype", "width")
    if any(spec[k] != previous[k] for k in key):
        return
    left, right = spec["length_range"], previous["length_range"]
    if left is None and right is None:
        raise ValueError(f"Duplicate unrestricted dispatch for {spec['entry']}")
    if left is not None and right is not None and max(left[0], right[0]) <= min(left[1], right[1]):
        raise ValueError(f"Overlapping sequence ranges for {spec['entry']}")


def compile_kernels(sources, tmp):
    os.environ["TRITON_CACHE_DIR"] = str(tmp / "cache")
    import triton
    from triton.backends.spine_triton.driver import AICPUTarget

    target = AICPUTarget("cpu", "spacemit-a100", 0, 8, 4, "0xA064", 4, 2)
    specs, members = [], []
    objects = tmp / "objects"
    objects.mkdir()
    for source in sources:
        for desc in runpy.run_path(str(source))["KERNELS"]:
            spec = describe_stage(**desc) if "stage" in desc else describe(**desc)
            if "stage" not in spec and "operator" not in spec:
                raise ValueError(f"Kernel {spec['entry']} must declare an operator plan")
            for previous in specs:
                check_variant(spec, previous)
            if "operator" in spec:
                spec["source"] = source.name
            spec["source_sha256"] = digest(source)
            members.append(compile_one(desc["kernel"], spec, target, tmp, objects))
            specs.append(spec)
    if not members:
        raise ValueError("No kernels selected")
    if not any("operator" in spec for spec in specs):
        raise ValueError("A Triton AOT package requires at least one operator plan")
    return specs, members, target.arch, triton.__version__


def export(out, sources, tmp):
    specs, members, target, version = compile_kernels(sources, tmp)
    archive = tmp / "libspacemit_triton.a"
    header = tmp / "triton_registry.h"
    subprocess.run(["ar", "rcs", archive, *members], check=True)
    if subprocess.check_output(["ar", "t", archive], text=True).splitlines() != [p.name for p in members]:
        raise ValueError("Archive members do not match registry")
    header.write_text(registry(specs))
    manifest = dict(version=5, target=target, triton=version, kernels=specs,
                    files={p.name: digest(p) for p in (archive, header)})
    out.mkdir(parents=True, exist_ok=True)
    for path in (archive, header):
        shutil.copyfile(path, out / path.name)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported {len(specs)} kernels to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path, nargs="*", help="Kernel modules (defaults to src/triton_kernel/kernels/*.py)")
    args = parser.parse_args()
    kernel_dir = Path(__file__).resolve().parents[2] / "src" / "triton_kernel" / "kernels"
    with tempfile.TemporaryDirectory() as tmp:
        export(args.output, args.sources or sorted(kernel_dir.glob("*.py")), Path(tmp))
