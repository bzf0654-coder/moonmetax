"""Bridge a strictly verified pure NineToothed SSA expression to MoonMetaX.

This importer deliberately reports unsupported regions, memory effects and
dtype conversions with source locations. Existing kernels can instead register
through Providers without rewriting their implementation.
"""


def from_ninetoothed(program, *, m, n, dtype):
    if not hasattr(program, "blocks") or len(program.blocks) != 1:
        raise ValueError("expected one NineToothed SSA block")
    if len(program.inputs) not in (1, 2) or len(program.outputs) != 1:
        raise ValueError("pure map importer requires one or two inputs and one output")
    if dtype != "f32":
        raise ValueError(
            "pure SSA importer v1 requires f32 arithmetic; register low precision kernels as providers"
        )
    shape = tuple(str(v) for v in (m, n))

    def check_type(value, location, scalar=False):
        ty = value.type
        allowed_shapes = ((),) if scalar else (shape, (str(m * n),))
        if ty.kind != "tensor" and not (scalar and ty.kind == "scalar"):
            raise ValueError(f"{location}: expected an explicit tensor or scalar type")
        if ty.dtype not in ("f32", "float32") or tuple(ty.shape) not in allowed_shapes:
            raise ValueError(
                f"{location}: expected fixed f32 shape, got {ty.dtype} {ty.shape}"
            )

    for index, value in enumerate(program.inputs):
        check_type(value, f"inputs[{index}]")
        if index and value.name == program.inputs[0].name:
            raise ValueError(f"inputs[{index}]: duplicate SSA definition {value.name}")
    check_type(program.outputs[0], "outputs[0]")
    values = {
        v.name: {"op": "x" if i == 0 else "y"} for i, v in enumerate(program.inputs)
    }
    for index, operation in enumerate(program.blocks[0].operations):
        location = f"entry.operations[{index}] ({operation.opcode})"
        if operation.regions or len(operation.results) != 1:
            raise ValueError(
                f"{location}: regions and multi-result operations need a separate lowering"
            )
        try:
            operands = [values[name] for name in operation.operands]
        except KeyError as error:
            raise ValueError(f"{location}: undefined SSA operand {error}") from error
        if operation.opcode == "arith.constant" and not operands:
            check_type(operation.results[0], location, scalar=True)
            value = operation.attrs.get("value")
            if isinstance(value, bool) or not isinstance(value, (float, int)):
                raise ValueError(f"{location}: expected numeric scalar constant")
            expression = {"op": "constant", "value": value}
        elif operation.opcode in ("arith.add", "arith.mul") and len(operands) == 2:
            check_type(operation.results[0], location)
            expression = {
                "op": operation.opcode.split(".")[1],
                "lhs": operands[0],
                "rhs": operands[1],
            }
        else:
            raise ValueError(
                f"{location}: unsupported opcode; use an explicit provider for this kernel"
            )
        result = operation.results[0].name
        if result in values:
            raise ValueError(f"{location}: duplicate SSA definition {result}")
        values[result] = expression
    output = program.outputs[0].name
    if output not in values:
        raise ValueError("output does not reference a defined SSA value")
    return {
        "schema_version": 1,
        "name": "ninetoothed_map",
        "kind": "map",
        "m": m,
        "n": n,
        "dtype": dtype,
        "expression": values[output],
    }
