# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Validate operator plans and emit their typed Default bindings."""
import ast
from dataclasses import dataclass
import json
import math
import re


@dataclass(frozen=True)
class OperatorEntry:
    """One generated Default binding with explicit fields for code generation."""

    priority: int
    op: str
    name: str
    predicate: str
    factory: str


def cpp_string(value):
    """Encode a validated Python string as a C++ string literal."""
    return json.dumps(value, ensure_ascii=False)


def operator_plan(spec, plan):
    if not isinstance(plan, dict):
        raise ValueError("Operator plan must be a dictionary")
    kind = plan.get("kind")
    priority = plan.get("priority", 0)
    attrs = plan.get("attributes", {})
    if type(priority) is not int or not -(2**31) <= priority < 2**31:
        raise ValueError("Invalid operator priority")
    if not isinstance(attrs, dict):
        raise ValueError("Invalid operator attributes")
    for name, pair in attrs.items():
        if (not isinstance(name, str) or not re.fullmatch(r"\w+", name, re.ASCII)
                or not isinstance(pair, (tuple, list)) or len(pair) != 2):
            raise ValueError("Attributes require a typed default and expected value")
        default, expected = pair
        if (type(default) is not type(expected) or type(default) not in (int, bool, float, str)
                or (type(default) is float and not all(map(math.isfinite, pair)))
                or (type(default) is int and any(not -(2**63) <= x < 2**63 for x in pair))):
            raise ValueError(f"Invalid operator attribute {name}")

    arity = len([x for x in spec["signature"].values() if x.startswith("*")])
    if kind == "pointwise":
        if set(plan) - {"kind", "priority", "attributes", "alias"} or spec["rows"] != 1 or arity < 2:
            raise ValueError("Invalid pointwise plan")
        roles = list(spec["args"].values())
        if roles != ["row"] * (arity - 1) + ["output"] or plan.get("alias", "disjoint") not in ("disjoint", "exact"):
            raise ValueError("Pointwise requires compact input/output blocks")
    elif kind == "grouped_rows":
        if set(plan) - {"kind", "priority", "attributes", "groups", "equal_groups"} or arity < 2:
            raise ValueError("Invalid grouped row plan")
        for key in ("groups", "equal_groups"):
            if not isinstance(plan.get(key), str) or not re.fullmatch(r"\w+", plan[key], re.ASCII):
                raise ValueError("Grouped rows require head-count attributes")
    elif kind == "whole":
        if set(plan) - {"kind", "priority", "attributes", "op", "inputs", "outputs", "scalars"}:
            raise ValueError("Invalid whole-tensor plan")
        if not isinstance(plan.get("op"), str) or not re.fullmatch(r"pd_op\.\w+", plan["op"], re.ASCII):
            raise ValueError("Invalid whole-tensor operator")
        ports = (plan.get("inputs"), plan.get("outputs"))
        if not all(type(n) is int and 0 < n <= 256 for n in ports) or sum(ports) != arity:
            raise ValueError("Whole-tensor plan requires explicit input/output arity")
        scalars = plan.get("scalars", ())
        if (not isinstance(scalars, (tuple, list)) or
                any(not isinstance(binding, (tuple, list)) or len(binding) != 2 for binding in scalars)):
            raise ValueError("Whole-tensor scalars must be (port, dimension) pairs")
        if len(scalars) != list(spec["signature"].values()).count("i32"):
            raise ValueError("Wrong whole-tensor scalar count")
        for port, dimension in scalars:
            if (type(port) is not int or not 0 <= port < arity or type(dimension) is not int
                    or not -1 <= dimension <= 255):
                raise ValueError("Invalid whole-tensor scalar binding")
    elif kind in ("last_axis", "pipeline"):
        common = {"kind", "priority", "attributes", "op", "width"}
        fields = ({"axis", "keepdim"} if kind == "last_axis" else
                  {"name", "inputs", "outputs", "groups", "equal_groups", "dtype", "length", "scratch", "schedule"})
        if set(plan) - (common | fields):
            raise ValueError("Invalid stage plan")
        if not isinstance(plan.get("op"), str) or not re.fullmatch(r"pd_op\.\w+", plan["op"], re.ASCII):
            raise ValueError("Invalid stage plan operator")
        if kind == "last_axis":
            signature = list(spec["signature"].values())
            if (len(signature) != 2 or signature[0] != signature[1] or not signature[0].startswith("*")
                    or type(plan.get("width")) is not int or not 0 < plan["width"] < 2**31
                    or not all(isinstance(plan.get(k), str) and re.fullmatch(r"\w+", plan[k], re.ASCII)
                               for k in ("axis", "keepdim"))):
                raise ValueError("Invalid last-axis reduction plan")
        else:
            length = plan.get("length")
            scratch = plan.get("scratch")
            schedule = plan.get("schedule")
            if (not isinstance(length, (tuple, list)) or len(length) != 2 or
                    any(type(value) is not int for value in length)):
                raise ValueError("Head pipeline length must be a pair of integers")
            if (not all(isinstance(plan.get(k), str) and re.fullmatch(r"[A-Za-z_]\w*", plan[k], re.ASCII)
                        for k in ("name", "groups", "equal_groups"))
                    or not all(type(plan.get(k)) is int and 0 < plan[k] <= 256 for k in ("inputs", "outputs", "width"))
                    or not 0 < length[0] <= length[1] <= 65536
                    or plan.get("dtype") not in ("fp16", "fp32")
                    or not isinstance(scratch, dict) or not scratch
                    or any(not isinstance(buffer, (tuple, list)) or len(buffer) != 2 for buffer in scratch.values())
                    or not isinstance(schedule, (tuple, list)) or not schedule):
                raise ValueError("Invalid head pipeline description")
    else:
        raise ValueError(f"Unknown operator plan {kind}")
    return {**plan, "priority": priority, "attributes": attrs}


def conditions(plan):
    methods = {bool: "GetBoolAttribute", int: "GetIntAttribute", float: "GetDoubleAttribute",
               str: "GetStringAttribute"}

    def literal(value):
        if type(value) is int:
            return "(-9223372036854775807LL - 1)" if value == -(2**63) else f"{value}LL"
        return cpp_string(value)

    return "".join(
        f"args.item.{methods[type(default)]}({literal(name)}, {literal(default)}) == {literal(expected)} && "
        for name, (default, expected) in plan["attributes"].items()
    )


def operator_entries(specs):
    entries = []
    for spec in specs:
        plan = spec.get("operator")
        if not plan:
            continue
        kind = plan["kind"]
        op = spec.get("op", plan.get("op"))
        name = spec["entry"]
        priority = plan["priority"]
        predicate = conditions(plan) + "true"
        factory = None
        if kind in ("pointwise", "grouped_rows"):
            size = sum(t.startswith("*") for t in spec["signature"].values())
            if kind == "pointwise":
                alias = str(plan.get("alias") == "exact").lower()
                factory = f"BindPointwise<{size}>(args, {cpp_string(name)}, {alias})"
            else:
                factory = (f"BindGroupedRows<{size}>(args, {cpp_string(name)}, "
                           f"{cpp_string(plan['groups'])}, {cpp_string(plan['equal_groups'])})")
        elif kind == "last_axis":
            bits = spec["signature"][next(iter(spec["signature"]))][3:]
            factory = (f"BindLastAxis(args, {cpp_string(name)}, {cpp_string(spec['stage'])}, {bits}, "
                       f"{plan['width']}, {cpp_string(plan['axis'])}, {cpp_string(plan['keepdim'])})")
        elif kind == "whole":
            types = ",".join(t[1:] for t in spec["signature"].values() if t.startswith("*"))
            size = plan["inputs"] + plan["outputs"]
            scalars = ", ".join(f"{{{port}, {axis}}}" for port, axis in plan.get("scalars", ()))
            factory = (f"BindWhole<{size}, {len(plan.get('scalars', ()))}>(args, {cpp_string(name)}, "
                       f"{cpp_string(spec['stage'])}, {cpp_string(types)}, {plan['inputs']}, {{{{{scalars}}}}})")
        elif kind == "pipeline":
            factory = pipeline_factory(plan, specs)
        if any(row.priority == priority and row.op == op for row in entries):
            raise ValueError(f"Operator plans for {op} require distinct priorities")
        entries.append(OperatorEntry(priority, op, name, predicate, factory))
    return entries


def pipeline_factory(plan, specs):
    scratch = plan["scratch"]
    inputs, outputs = plan["inputs"], plan["outputs"]
    dtype = plan["dtype"]
    bits = int(dtype[2:])
    stages = {s["stage"]: s for s in specs if "stage" in s}
    layouts = {"fp16": "_Float16", "fp32": "float"}

    def identifier(value):
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", value):
            raise ValueError(f"Invalid schedule identifier {value!r}")
        return value

    for name, (typ, size) in scratch.items():
        identifier(name)
        if typ not in layouts or type(size) is not int or not 0 < size <= 131072:
            raise ValueError(f"Invalid scratch buffer {name}")

    def expr(value, scope):
        def lower(node):
            if isinstance(node, ast.Constant) and type(node.value) is int and 0 <= node.value <= 2**31 - 1:
                return f"int64_t({node.value})"
            if isinstance(node, ast.Name) and node.id in scope:
                return f"value_{node.id}"
            if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult):
                fn = {ast.Add: "ScheduleAdd", ast.Sub: "ScheduleSub", ast.Mult: "ScheduleMultiply"}[type(node.op)]
                return f"{fn}({lower(node.left)}, {lower(node.right)})"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
                name = node.func.id
                if name in ("min", "ceildiv") and len(node.args) == 2:
                    fn = "std::min" if name == "min" else "ScheduleCeilDivide"
                    return f"{fn}({lower(node.args[0])}, {lower(node.args[1])})"
                if name == "pitch" and len(node.args) == 1 and isinstance(node.args[0], ast.Constant):
                    index = node.args[0].value
                    if type(index) is int and 0 <= index < inputs + outputs:
                        return f"task.Pitch({index})"
            raise ValueError(f"Unsupported schedule expression {value!r}")

        try:
            node = ast.parse(str(value), mode="eval").body
        except SyntaxError as error:
            raise ValueError(f"Unsupported schedule expression {value!r}") from error
        return lower(node)

    def buffer(ref, scope):
        if not isinstance(ref, (tuple, list)) or len(ref) < 2:
            raise ValueError(f"Invalid buffer reference {ref!r}")
        name, index, *tail = ref
        if not isinstance(name, str):
            raise ValueError(f"Invalid buffer reference {ref!r}")
        if name in ("input", "output"):
            maximum = inputs if name == "input" else outputs
            if type(index) is not int or not 0 <= index < maximum or len(tail) not in (1, 2):
                raise ValueError(f"Invalid tensor reference {ref}")
            port = index if name == "input" else inputs + index
            row = expr(tail[0], scope)
            span = f", {expr(tail[1], scope)}" if len(tail) == 2 else ""
            return f"task.Port({port}, {row}{span})", dtype, name == "output"
        if name not in scratch or len(tail) != 1:
            raise ValueError(f"Invalid scratch reference {ref}")
        return (f"Slice(workspace.{name}, {expr(index, scope)}, {expr(tail[0], scope)})", scratch[name][0], True)

    pack_types = set()

    def schedule(steps, scope):
        if not isinstance(steps, (tuple, list)):
            raise ValueError("Schedule steps must be a sequence")
        scope = set(scope)
        lines = []
        for step in steps:
            if not isinstance(step, (tuple, list)) or not step or not isinstance(step[0], str):
                raise ValueError(f"Invalid schedule step {step!r}")
            kind, *args = step
            if kind in ("let", "loop"):
                expected = 3 if kind == "let" else 5
                if len(step) != expected:
                    raise ValueError(f"Invalid schedule step {kind}")
                name, value, *rest = args
                identifier(name)
                if name in scope:
                    raise ValueError(f"Duplicate schedule variable {name}")
                st = expr(value, scope)
                if kind == "let" and not rest:
                    lines.append(f"const auto value_{name} = {st};")
                    scope.add(name)
                elif kind == "loop" and len(rest) == 2 and type(rest[0]) is int and 0 < rest[0] <= 2**31 - 1:
                    lines.append(f"for (int64_t value_{name} = 0; value_{name} < {st}; "
                                 f"value_{name} = ScheduleAdd(value_{name}, {rest[0]})) {{")
                    lines.extend("    " + line for line in schedule(rest[1], scope | {name}))
                    lines.append("}")
                else:
                    raise ValueError(f"Invalid schedule step {kind}")
            elif kind == "copy":
                if len(args) != 2:
                    raise ValueError("Invalid schedule step copy")
                dest, dtyp, writable = buffer(args[0], scope)
                src, styp, _ = buffer(args[1], scope)
                if not writable or dtyp != styp:
                    raise ValueError("Copy requires a writable destination of the same type")
                lines.append(f"Copy<{layouts[dtyp]}>({dest}, {src});")
            elif kind == "fill":
                if len(args) != 2:
                    raise ValueError("Invalid schedule step fill")
                dest, typ, writable = buffer(args[0], scope)
                value = args[1]
                if not writable or value not in (0, "-inf"):
                    raise ValueError("Invalid fill")
                value = "0" if value == 0 else "-std::numeric_limits<float>::infinity()"
                lines.append(f"Fill<{layouts[typ]}>({dest}, {value});")
            elif kind == "pack":
                if len(args) != 10:
                    raise ValueError("Invalid schedule step pack")
                order, mb, nb, source, dest, src_pitch, dst_pitch, shape, tiles, pad = args
                sp, st, _ = buffer(source, scope)
                dp, dt, write = buffer(dest, scope)
                if (not write or st != dt or pad not in scratch or scratch[pad][0] != st
                        or order not in ("row", "column_transpose")
                        or type(mb) is not int or type(nb) is not int or not (0 < mb <= 256 and 0 < nb <= 256)
                        or not all(isinstance(values, (tuple, list)) for values in
                                   (src_pitch, dst_pitch, shape, tiles))
                        or tuple(map(len, (src_pitch, dst_pitch, shape, tiles))) != (2, 2, 2, 4)):
                    raise ValueError("Invalid pack step")
                token = f"{st}_{order}_{mb}_{nb}"
                pack_types.add((token, st, order, mb, nb))
                lists = ["{" + ", ".join(expr(x, scope) for x in a) + "}"
                         for a in (src_pitch, dst_pitch, shape, tiles)]
                transposed = str(order == "column_transpose").lower()
                lines.append(f"Pack<{layouts[st]}, {mb}, {nb}, {transposed}>({token}, {sp}, {dp}, {', '.join(lists)}, "
                             f"Buffer(workspace.{pad}));")
            elif kind == "call":
                if len(args) != 3:
                    raise ValueError("Invalid schedule step call")
                stage, refs, scalars = args
                if (not isinstance(stage, str) or not isinstance(refs, (tuple, list)) or
                        not isinstance(scalars, (tuple, list))):
                    raise ValueError(f"Invalid call arguments for pipeline stage {stage!r}")
                if stage not in stages:
                    raise ValueError(f"Unknown pipeline stage {stage}")
                spec = stages[stage]
                signature = list(spec["signature"].values())
                pointers = iter(buffer(ref, scope) for ref in refs)
                scalar_values = iter(expr(value, scope) for value in scalars)
                if (len(refs) != sum(t.startswith("*") for t in signature)
                        or len(scalars) != signature.count("i32")):
                    raise ValueError(f"Wrong argument count for pipeline stage {stage}")
                values = ["reinterpret_cast<int64_t>(&task.context)"]
                for typ in signature:
                    if typ.startswith("*"):
                        ptr, actual, _ = next(pointers)
                        if typ[1:] != actual:
                            raise ValueError(f"Wrong buffer dtype for pipeline stage {stage}")
                        var = f"arg_{len(values)}"
                        lines.append(f"auto {var} = {ptr};")
                        values.extend(("0", f"&{var}"))
                    else:
                        values.append(f"ScheduleScalar({next(scalar_values)})")
                values.extend(["1"] * 3)
                lines.append(f'triton_kernel::Kernels().{spec["entry"]}({", ".join(values)});')
                # Each stage owns its own descriptor temporaries.
                count = len(refs) + 1
                lines[-count:] = ["{", *("    " + line for line in lines[-count:]), "}"]
            else:
                raise ValueError(f"Unsupported schedule step {kind}")
        return lines

    lines = schedule(plan["schedule"], {"length"})
    if not lines:
        raise ValueError("A pipeline requires at least one schedule step")
    storage = " ".join(f"{layouts[typ]} {name}[{size}];" for name, (typ, size) in scratch.items())
    resolve = []
    names = []
    for name, typ, order, mb, nb in sorted(pack_types):
        transposed = str(order == "column_transpose").lower()
        resolve.append(f"auto {name} = ResolvePack<{layouts[typ]}, {mb}, {nb}, {transposed}>(args.options.arch);")
        names.append(name)
    guard = f"if (!({' && '.join(names)})) return {{}};" if names else ""
    init = " ".join(resolve)
    body = " ".join(lines)
    first, last = plan["length"]
    return (f'BindHeadPipeline<{inputs}, {outputs}, {bits}>(args, "{plan["name"]}", '
            f'"{plan["groups"]}", "{plan["equal_groups"]}", {plan["width"]}, {first}, {last}, '
            f'[&args](auto bind) -> std::unique_ptr<ComputeDispatch> {{ '
            f'struct alignas(workspace::kAlignment) Scratch {{ {storage} }}; '
            f'{init} {guard} return bind(sizeof(Scratch), '
            f'[{", ".join(names)}](const HeadTask & task, void * data) {{ '
            f'auto & workspace = *new (data) Scratch; const auto value_length = task.length; {body} }}); }})')
