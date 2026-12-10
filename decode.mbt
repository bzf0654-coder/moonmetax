///|
fn field(value : Json, key : String) -> Json? {
  match value {
    Object(fields) => fields.get(key)
    _ => None
  }
}

///|
fn string_field(
  value : Json,
  key : String,
  fallback : String,
) -> String raise CompileError {
  match field(value, key) {
    None => fallback
    Some(String(s)) => s
    _ => {
      invalid("field '\{key}' must be a string")
      fallback
    }
  }
}

///|
fn int_field(
  value : Json,
  key : String,
  fallback : Int32,
) -> Int32 raise CompileError {
  match field(value, key) {
    None => fallback
    Some(Number(n, ..)) if n >= 0.0 &&
      n <= 16777216.0 &&
      n == n.to_int().to_double() => n.to_int()
    _ => {
      invalid("field '\{key}' must be an integer in [0, 16777216]")
      fallback
    }
  }
}

///|
fn double_field(
  value : Json,
  key : String,
  fallback : Double,
) -> Double raise CompileError {
  match field(value, key) {
    None => fallback
    Some(Number(n, ..)) => n
    _ => {
      invalid("field '\{key}' must be numeric")
      fallback
    }
  }
}

///|
fn decode_expr(value : Json, depth : Int32) -> Expr raise CompileError {
  if depth > 16 {
    invalid("expression depth exceeds 16")
  }
  let op = string_field(value, "op", "")
  match op {
    "x" => X
    "y" => Y
    "constant" => Constant(double_field(value, "value", 0.0))
    "square" =>
      Square(decode_expr(field(value, "arg").unwrap_or(@json.null), depth + 1))
    "silu" =>
      Silu(decode_expr(field(value, "arg").unwrap_or(@json.null), depth + 1))
    "add" | "mul" => {
      let a = decode_expr(field(value, "lhs").unwrap_or(@json.null), depth + 1)
      let b = decode_expr(field(value, "rhs").unwrap_or(@json.null), depth + 1)
      if op == "add" {
        Add(a, b)
      } else {
        Mul(a, b)
      }
    }
    _ => {
      invalid(
        "unsupported expression '\{op}'; supported: x, y, constant, add, mul, square, silu",
      )
      X
    }
  }
}

///|
pub fn decode_operator(value : Json) -> Operator raise CompileError {
  if int_field(value, "schema_version", 1) != 1 {
    invalid("unsupported schema_version")
  }
  let dtype = match string_field(value, "dtype", "bf16") {
    "f32" => F32
    "f16" => F16
    "bf16" => BF16
    other => {
      invalid("unsupported dtype '\{other}'")
      F32
    }
  }
  let kind = match string_field(value, "kind", "") {
    "map" =>
      Map(decode_expr(field(value, "expression").unwrap_or(@json.null), 0))
    "transpose" => Transpose
    "row_sum" => RowReduce(X, mean=false)
    "row_reduce" =>
      RowReduce(
        decode_expr(field(value, "expression").unwrap_or({ "op": "x" }), 0),
        mean=string_field(value, "reduction", "sum") == "mean",
      )
    "rmsnorm" => RMSNorm(eps=double_field(value, "eps", 1.0e-6))
    "matmul" => Matmul
    "grouped_matmul" => GroupedMatmul(swiglu=false)
    "grouped_swiglu" => GroupedMatmul(swiglu=true)
    other => {
      invalid("unsupported kind '\{other}'")
      Transpose
    }
  }
  if kind is RowReduce(_, ..) {
    let reduction = string_field(value, "reduction", "sum")
    if reduction != "sum" && reduction != "mean" {
      invalid("reduction must be sum or mean")
    }
  }
  {
    name: string_field(value, "name", "operator"),
    kind,
    dtype,
    m: int_field(value, "m", 1),
    n: int_field(value, "n", 1),
    k: int_field(value, "k", 1),
    groups: int_field(value, "groups", 1),
    scheduling: string_field(value, "scheduling", "static"),
    block_m: int_field(value, "block_m", 0),
    block_n: int_field(value, "block_n", 0),
    block_k: int_field(value, "block_k", 0),
    num_warps: int_field(value, "num_warps", 0),
    num_stages: int_field(value, "num_stages", 0),
  }
}

///|
fn decode_device(value : Json) -> Device raise CompileError {
  if !(value is Object(_)) {
    invalid("device must be a capability object")
  }
  let base = c550()
  {
    name: string_field(value, "name", base.name),
    warp_size: int_field(value, "warp_size", base.warp_size),
    compute_units: int_field(value, "compute_units", base.compute_units),
    shared_bytes: int_field(value, "shared_bytes", base.shared_bytes),
    max_block_elements: int_field(
      value,
      "max_block_elements",
      base.max_block_elements,
    ),
    matrix_fp16: match field(value, "matrix_fp16") {
      Some(False) => false
      _ => true
    },
    matrix_bf16: match field(value, "matrix_bf16") {
      Some(False) => false
      _ => true
    },
  }
}
