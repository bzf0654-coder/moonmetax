///|
/// Import the portable, single-block JSON form of a pure NineToothed map.
/// Names stop at this boundary. Only typed, validated operations enter the IR.
priv suberror SourceError {
  BadSource(String)
}

///|
fn members(
  node : Json,
  path : String,
  allowed : Array[String],
) -> Map[String, Json] raise SourceError {
  guard node is Object(fields) else {
    raise BadSource("\{path}: expected object")
  }
  for key, _ in fields {
    if !allowed.contains(key) {
      raise BadSource("\{path}.\{key}: unsupported field")
    }
  }
  fields
}

///|
fn required(
  fields : Map[String, Json],
  key : String,
  path : String,
) -> Json raise SourceError {
  guard fields.get(key) is Some(value) else {
    raise BadSource("\{path}.\{key}: required")
  }
  value
}

///|
fn array_field(
  fields : Map[String, Json],
  key : String,
  path : String,
) -> Array[Json] raise SourceError {
  guard required(fields, key, path) is Array(items) else {
    raise BadSource("\{path}.\{key}: expected array")
  }
  items
}

///|
fn extent(
  value : Json,
  minimum : Int32,
  path : String,
) -> Int32 raise SourceError {
  guard value is Number(n, ..) &&
    n >= minimum.to_double() &&
    n <= 16777216.0 &&
    n == n.to_int().to_double() else {
    raise BadSource("\{path}: expected integer in [\{minimum}, 16777216]")
  }
  n.to_int()
}

///|
/// Preserve the fixed logical shape. Flattened values are accepted only
/// when the complete number of elements agrees with the two-dimensional view.
fn value_name(
  node : Json,
  path : String,
  rows : Int32,
  cols : Int32,
  scalar~ : Bool = false,
) -> String raise SourceError {
  let v = members(node, path, ["name", "type"])
  guard v.get("name") is Some(String(name)) &&
    name.length() > 0 &&
    name.length() <= 80 else {
    raise BadSource("\{path}.name: expected 1 to 80 characters")
  }
  let t = members(required(v, "type", path), "\{path}.type", [
    "kind", "dtype", "shape",
  ])
  guard t.get("dtype") is Some(String("f32" | "float32")) else {
    raise BadSource("\{path}.type.dtype: expected f32")
  }
  let shape = array_field(t, "shape", "\{path}.type")
  if scalar {
    guard t.get("kind") is Some(String("scalar" | "tensor")) && shape.is_empty() else {
      raise BadSource("\{path}.type: constant must be scalar with shape []")
    }
  } else {
    guard t.get("kind") is Some(String("tensor")) else {
      raise BadSource("\{path}.type.kind: expected tensor")
    }
    let valid = match shape {
      [String(m), String(n)] => m == rows.to_string() && n == cols.to_string()
      [String(size)] => size == (rows * cols).to_string()
      _ => false
    }
    if !valid {
      raise BadSource(
        "\{path}.type.shape: expected [\"\{rows}\",\"\{cols}\"] or [\"\{rows * cols}\"]",
      )
    }
  }
  name
}

///|
/// Track the expanded cost before converting a shared DAG to the v1 tree.
priv struct Definition {
  expression : Json
  scalar : Bool
  depth : Int32
  nodes : Int32
}

///|
fn literal(value : Json, scalar : Bool) -> Definition {
  { expression: value, scalar, depth: 0, nodes: 1, }
}

///|
fn lower_step(
  node : Json,
  path : String,
  rows : Int32,
  cols : Int32,
  table : Map[String, Definition],
) -> Unit raise SourceError {
  let op = members(node, path, [
    "opcode", "operands", "results", "attrs", "regions",
  ])
  guard op.get("opcode") is Some(String(opcode)) else {
    raise BadSource("\{path}.opcode: expected string")
  }
  if op.get("regions").unwrap_or([]) != ([] : Json) {
    raise BadSource("\{path}.regions: control flow is not a pure map")
  }
  let operands = array_field(op, "operands", path)
  guard array_field(op, "results", path) is [result] else {
    raise BadSource("\{path}.results: expected one definition")
  }
  let scalar = opcode == "arith.constant"
  let target = value_name(result, "\{path}.results[0]", rows, cols, scalar~)
  if table.contains(target) {
    raise BadSource("\{path}.results[0]: duplicate definition '\{target}'")
  }
  let attrs = members(
    op.get("attrs").unwrap_or({}),
    "\{path}.attrs",
    if scalar {
      ["value"]
    } else {
      []
    },
  )
  if scalar {
    guard operands.is_empty() &&
      attrs.get("value") is Some(Number(value, ..)) &&
      value.is_finite() &&
      value.abs() <= 3.4028234663852886e38 else {
      raise BadSource(
        "\{path}: constant requires no operands and one finite FP32 value",
      )
    }
    table[target] = literal({ "op": "constant", "value": value }, true)
    return
  }
  let kind = match opcode {
    "arith.add" => "add"
    "arith.mul" => "mul"
    _ =>
      raise BadSource(
        "\{path}.opcode: unsupported '\{opcode}', use an explicit provider",
      )
  }
  if operands.length() != 2 {
    raise BadSource("\{path}.operands: expected exactly two definitions")
  }
  let args : Array[Definition] = []
  for i, operand in operands {
    guard operand is String(name) && table.get(name) is Some(definition) else {
      raise BadSource("\{path}.operands[\{i}]: undefined SSA operand")
    }
    args.push(definition)
  }
  let a = args[0]
  let b = args[1]
  if a.scalar && b.scalar {
    raise BadSource("\{path}: expected at least one tensor operand")
  }
  let depth = 1 + (if a.depth > b.depth { a.depth } else { b.depth })
  let nodes = 1 + a.nodes + b.nodes
  if depth > 16 || nodes > 255 {
    raise BadSource(
      "\{path}: expanded expression exceeds 16 levels or 255 nodes",
    )
  }
  table[target] = {
    expression: { "op": kind, "lhs": a.expression, "rhs": b.expression },
    scalar: false,
    depth,
    nodes,
  }
}

///|
fn lower_ssa(program : Json) -> Json raise SourceError {
  let body = members(program, "$", [
    "m", "n", "dtype", "inputs", "outputs", "blocks",
  ])
  guard body.get("dtype") is Some(String("f32")) else {
    raise BadSource("$.dtype: pure SSA v1 requires f32")
  }
  let m = extent(required(body, "m", "$"), 0, "$.m")
  let n = extent(required(body, "n", "$"), 1, "$.n")
  if m > 2147483647 / n {
    raise BadSource("$.m * n: indexing limit")
  }
  let inputs = array_field(body, "inputs", "$")
  if inputs.length() < 1 || inputs.length() > 2 {
    raise BadSource("$.inputs: expected one or two tensors")
  }
  let table : Map[String, Definition] = Map([])
  for i, input in inputs {
    let name = value_name(input, "$.inputs[\{i}]", m, n)
    if table.contains(name) {
      raise BadSource("$.inputs[\{i}]: duplicate definition '\{name}'")
    }
    table[name] = literal({ "op": if i == 0 { "x" } else { "y" } }, false)
  }
  guard array_field(body, "blocks", "$") is [block] else {
    raise BadSource("$.blocks: expected one SSA block")
  }
  let entry = members(block, "$.blocks[0]", ["operations"])
  let operations = array_field(entry, "operations", "$.blocks[0]")
  if operations.length() > 64 {
    raise BadSource("$.blocks[0]: at most 64 operations")
  }
  for i, op in operations {
    lower_step(op, "$.blocks[0].operations[\{i}]", m, n, table)
  }
  guard array_field(body, "outputs", "$") is [output] else {
    raise BadSource("$.outputs: expected one tensor")
  }
  let name = value_name(output, "$.outputs[0]", m, n)
  guard table.get(name) is Some(definition) && !definition.scalar else {
    raise BadSource("$.outputs[0]: undefined or scalar output '\{name}'")
  }
  {
    "schema_version": 1,
    "kind": "map",
    "name": "ninetoothed_map",
    "m": m,
    "n": n,
    "dtype": "f32",
    "expression": definition.expression,
  }
}
