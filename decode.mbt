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
    Some(Number(n, ..)) if n.is_finite() => n
    _ => {
      invalid("$.\{key} must be a finite number")
      fallback
    }
  }
}

///|
fn decode_expr(
  value : Json,
  depth : Int32,
  path : String,
) -> Expr raise CompileError {
  if depth > 16 {
    invalid("\{path} expression depth exceeds 16")
  }
  let op = match field(value, "op") {
    Some(String(name)) => name
    _ => raise Invalid("\{path}.op must be a string")
  }
  match op {
    "x" => X
    "y" => Y
    "constant" =>
      match field(value, "value") {
        None => Constant(0.0)
        Some(Number(v, ..)) if v.is_finite() && v.abs() <= 3.4028234663852886e38 =>
          Constant(v)
        _ => raise Invalid("\{path}.value must be a finite FP32 number")
      }
    "square" | "silu" => {
      let arg = decode_expr(
        field(value, "arg").unwrap_or(@json.null),
        depth + 1,
        "\{path}.arg",
      )
      if op == "square" {
        Square(arg)
      } else {
        Silu(arg)
      }
    }
    "add" | "mul" => {
      let a = decode_expr(
        field(value, "lhs").unwrap_or(@json.null),
        depth + 1,
        "\{path}.lhs",
      )
      let b = decode_expr(
        field(value, "rhs").unwrap_or(@json.null),
        depth + 1,
        "\{path}.rhs",
      )
      if op == "add" {
        Add(a, b)
      } else {
        Mul(a, b)
      }
    }
    _ => {
      invalid(
        "\{path}.op unsupported expression '\{op}' (x, y, constant, add, mul, square, silu)",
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
  let tag = string_field(value, "kind", "")
  ignore(panel_pipeline(value))
  if field(value, "panel_layout") is Some(_) {
    match string_field(value, "implementation", "generated_triton") {
      "maca_mma" | "maca_pack_mma" => ()
      _ => invalid("panel_layout requires maca_mma or maca_pack_mma")
    }
    match string_field(value, "panel_layout", "paired") {
      "paired" | "xor" => ()
      _ => invalid("panel_layout must be paired or xor")
    }
  }
  match string_field(value, "implementation", "generated_triton") {
    "generated_triton" => ()
    "maca_torch_mm" | "maca_pack_mm" | "maca_mma" | "maca_pack_mma" =>
      if tag != "matmul" ||
        dtype != BF16 ||
        target_device(value).name != "metax-c500" {
        invalid("native implementations require metax-c500 bf16 matmul")
      }
    _ => invalid("unsupported implementation")
  }
  if field(value, "expression") is Some(_) &&
    tag != "map" &&
    tag != "row_reduce" {
    invalid("$.expression requires map or row_reduce")
  }
  if field(value, "reduction") is Some(_) &&
    tag != "row_sum" &&
    tag != "row_reduce" {
    invalid("$.reduction requires row_sum or row_reduce")
  }
  if field(value, "eps") is Some(_) && tag != "rmsnorm" {
    invalid("$.eps requires rmsnorm")
  }
  let kind = match tag {
    "map" =>
      Map(
        decode_expr(
          field(value, "expression").unwrap_or(@json.null),
          0,
          "$.expression",
        ),
      )
    "transpose" => Transpose
    "row_sum" => RowReduce(X, mean=false)
    "row_reduce" =>
      RowReduce(
        decode_expr(
          field(value, "expression").unwrap_or({ "op": "x" }),
          0,
          "$.expression",
        ),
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
    if tag == "row_sum" && reduction != "sum" {
      invalid("$.reduction must be sum for row_sum, use row_reduce for mean")
    }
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
fn capability(
  value : Json,
  key : String,
  default_value : Bool,
) -> Bool raise CompileError {
  match field(value, key) {
    None => default_value
    Some(True) => true
    Some(False) => false
    _ => raise Invalid("$.device.\{key} must be boolean")
  }
}

///|
fn target_device(value : Json) -> Device raise CompileError {
  match field(value, "device") {
    Some(d) => decode_device(d)
    None => c550()
  }
}

///|
fn decode_device(value : Json) -> Device raise CompileError {
  if !(value is Object(_)) {
    invalid("device must be a capability object")
  }
  let base = if string_field(value, "name", "metax-c550") == "metax-c500" {
    c500()
  } else {
    c550()
  }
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
    matrix_fp16: capability(value, "matrix_fp16", base.matrix_fp16),
    matrix_bf16: capability(value, "matrix_bf16", base.matrix_bf16),
  }
}
