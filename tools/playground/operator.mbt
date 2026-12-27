///|
/// Catch accidental spelling errors in the editor before the v1 decoder
/// applies defaults. Type, shape and device legality stay in the library.
fn check_operator_fields(spec : Json) -> Json raise SourceError {
  let fields = members(spec, "$", [
    "schema_version", "name", "kind", "dtype", "implementation", "panel_layout",
    "panel_pipeline", "m", "n", "k", "groups", "scheduling", "expression", "reduction",
    "eps", "block_m", "block_n", "block_k", "num_warps", "num_stages", "device",
  ])
  if fields.get("device") is Some(d) {
    ignore(
      members(d, "$.device", [
        "name", "warp_size", "compute_units", "shared_bytes", "max_block_elements",
        "matrix_fp16", "matrix_bf16",
      ]),
    )
  }
  if fields.get("expression") is Some(expr) {
    check_expression_fields(expr, "$.expression")
  }
  spec
}

///|
fn check_expression_fields(
  expr : Json,
  path : String,
) -> Unit raise SourceError {
  let keys = match expr {
    { "op": "x" | "y", .. } => ["op"]
    { "op": "constant", .. } => ["op", "value"]
    { "op": "square" | "silu", .. } => ["op", "arg"]
    { "op": "add" | "mul", .. } => ["op", "lhs", "rhs"]
    _ => return // The compiler diagnoses missing or unsupported opcodes.
  }
  let fields = members(expr, path, keys)
  for key in ["arg", "lhs", "rhs"] {
    if fields.get(key) is Some(child) {
      check_expression_fields(child, "\{path}.\{key}")
    }
  }
}
