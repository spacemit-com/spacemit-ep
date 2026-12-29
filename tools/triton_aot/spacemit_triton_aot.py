# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Registration helpers for Python kernel modules loaded by the AOT exporter."""


class PipelineSchedule:
    """Named constructors for the small layout schedule DSL."""

    @staticmethod
    def let(name, expression):
        return ("let", name, expression)

    @staticmethod
    def loop(name, limit, step, body):
        return ("loop", name, limit, step, list(body))

    @staticmethod
    def copy(destination, source):
        return ("copy", destination, source)

    @staticmethod
    def fill(destination, value):
        return ("fill", destination, value)

    @staticmethod
    def pack(order, tile_rows, tile_columns, source, destination, source_pitch, destination_pitch, shape, tiles, pad):
        return ("pack", order, tile_rows, tile_columns, source, destination, source_pitch, destination_pitch,
                shape, tiles, pad)

    @staticmethod
    def call(stage_name, references, scalars=()):
        """Use the same kernel object as stage()/pipeline(), or an explicit stage alias."""
        if not isinstance(stage_name, str):
            stage_name = stage_name.__name__
        return ("call", stage_name, list(references), list(scalars))


def pointwise(op, kernel, *, dtype, block_size, allow_inplace=False, attributes=None, priority=0):
    """Bind inputs followed by one output and an optional trailing tl.constexpr block size."""
    if type(block_size) is not int or not 0 < block_size < 2**31:
        raise ValueError("pointwise() requires a positive integer block_size that fits in i32")
    if type(allow_inplace) is not bool:
        raise ValueError("pointwise() requires a boolean allow_inplace")

    ports = kernel.arg_names
    constexprs = getattr(kernel, "constexprs", ())
    if constexprs and tuple(constexprs) != (len(ports) - 1,):
        raise ValueError("pointwise() supports one optional trailing tl.constexpr for block_size")
    if constexprs:
        ports = ports[:-1]
    if len(ports) < 2:
        raise ValueError("pointwise() requires at least one input followed by one output")

    args = dict.fromkeys(ports[:-1], "row")
    args[ports[-1]] = "output"
    return dict(kernel=kernel, op=op, dtype=dtype, width=block_size, args=args,
                operator=dict(kind="pointwise", alias="exact" if allow_inplace else "disjoint",
                              attributes={} if attributes is None else attributes, priority=priority))


def grouped_rows(op, kernel, *, dtype, block_size, rows, inputs, output, sequence=(), groups, equal_groups,
                 length="length", rows_arg="rows", pitches=True, length_range=None, balanced_workers=False,
                 attributes=None, priority=0):
    """Bind a head-grouped row kernel from its tensor port names."""
    if type(block_size) is not int or not 0 < block_size < 2**31:
        raise ValueError("grouped_rows() requires a positive integer block_size that fits in i32")
    if type(rows) is not int or not 0 < rows <= 2**16:
        raise ValueError("grouped_rows() requires a positive integer row tile")
    if (not isinstance(inputs, (tuple, list)) or not inputs or not isinstance(output, str) or
            not isinstance(sequence, (tuple, list)) or not isinstance(groups, str) or not isinstance(equal_groups, str)):
        raise ValueError("grouped_rows() requires tensor and head attribute names")
    if not isinstance(length, str) or not isinstance(rows_arg, str) or not isinstance(pitches, bool):
        raise ValueError("grouped_rows() requires valid scalar binding options")
    inputs, sequence = tuple(inputs), tuple(sequence)
    if any(name not in inputs for name in sequence) or output in inputs:
        raise ValueError("grouped_rows() has inconsistent tensor ports")
    ports = set(inputs) | {output}
    args = {}
    for name in kernel.arg_names:
        if name in inputs:
            args[name] = "sequence" if name in sequence else "row"
        elif name == output:
            args[name] = "output"
        elif name == length:
            args[name] = "length"
        elif name == rows_arg:
            args[name] = "rows"
        elif pitches and name.endswith("_pitch") and name[:-6] in ports:
            args[name] = f"pitch:{name[:-6]}"
        else:
            raise ValueError(f"grouped_rows() cannot bind kernel argument {name}")
    tensor_roles = [role for role in args.values() if role in ("row", "sequence", "output")]
    if not tensor_roles or tensor_roles.count("output") != 1 or tensor_roles[-1] != "output":
        raise ValueError("grouped_rows() requires one final output binding")
    return dict(kernel=kernel, op=op, dtype=dtype, width=block_size, rows=rows, args=args,
                length_range=length_range, balanced_workers=balanced_workers,
                operator=dict(kind="grouped_rows", groups=groups, equal_groups=equal_groups,
                              attributes={} if attributes is None else attributes, priority=priority))


def stage(kernel, *, name=None, dtype, scalar_names=()):
    """Declare a low-level stage used by a pipeline plan."""
    if not isinstance(scalar_names, (tuple, list)) or any(not isinstance(name, str) for name in scalar_names):
        raise ValueError("stage() requires scalar argument names")
    scalar_count = len(scalar_names)
    if scalar_count > len(kernel.arg_names):
        raise ValueError("stage() has more scalar names than kernel arguments")
    ports = len(kernel.arg_names) - scalar_count
    if scalar_names and tuple(kernel.arg_names[-scalar_count:]) != tuple(scalar_names):
        raise ValueError("stage() scalar_names must name the trailing kernel arguments")
    types = (dtype,) * ports if isinstance(dtype, str) else tuple(dtype)
    if len(types) != ports or any(t not in ("fp16", "fp32") for t in types):
        raise ValueError("stage() expects an fp16 or fp32 dtype for every tensor port")
    return dict(kernel=kernel, stage=kernel.__name__ if name is None else name,
                signature=dict(zip(kernel.arg_names, ["*" + typ for typ in types] + ["i32"] * scalar_count)))


def pipeline(kernel, op, *, name, dtype, inputs, outputs, groups, equal_groups, width, length,
              scratch, schedule, stage_dtype=None, scalar_names=(),
              attributes=None, priority=0):
    """Declare the entry stage and the complete schedule for a head pipeline."""
    entry = stage(kernel, dtype=dtype if stage_dtype is None else stage_dtype,
                  scalar_names=scalar_names)
    entry["operator"] = dict(kind="pipeline", op=op, name=name, priority=priority,
                              attributes={} if attributes is None else attributes,
                              inputs=inputs, outputs=outputs, groups=groups, equal_groups=equal_groups,
                              width=width, length=length, dtype=dtype, scratch=scratch, schedule=schedule)
    return entry


def last_axis(op, kernel, *, dtype, width, axis="axis", keepdim="keepdim", attributes=None, priority=0):
    """Bind a fixed-width row and its scalar output, respecting the op's axis and keepdim attributes."""
    return _stage(kernel, 2, dtype, (), dict(kind="last_axis", op=op, width=width, axis=axis, keepdim=keepdim,
                                            attributes={} if attributes is None else attributes, priority=priority))


def whole(op, kernel, *, dtype, inputs, outputs, scalars=(), attributes=None, priority=0):
    """Bind whole tensors in input/output order, followed by i32 scalars derived from their shapes."""
    if not all(type(count) is int and 0 < count <= 256 for count in (inputs, outputs)):
        raise ValueError("whole() requires positive input and output counts of at most 256 each")
    return _stage(kernel, inputs + outputs, dtype, scalars, dict(
        kind="whole", op=op, inputs=inputs, outputs=outputs, scalars=list(scalars),
        attributes={} if attributes is None else attributes, priority=priority))


def _stage(kernel, ports, dtype, scalars, operator):
    types = (dtype,) * ports if isinstance(dtype, str) else tuple(dtype)
    if len(types) != ports or any(t not in ("fp16", "fp32") for t in types):
        raise ValueError("Expected an fp16 or fp32 dtype for every tensor port")
    suffix = ["i32"] * len(scalars)
    if getattr(kernel, "constexprs", ()) or len(kernel.arg_names) != ports + len(suffix):
        raise ValueError(f"{operator['kind']}() expects tensor arguments followed by the declared i32 scalars")
    signature = dict(zip(kernel.arg_names, ["*" + typ for typ in types] + suffix))
    return dict(kernel=kernel, stage=kernel.__name__, signature=signature, operator=operator)
