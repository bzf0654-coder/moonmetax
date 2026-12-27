///|
/// The browser and the Wasm-GC command use the same public library.
/// Never allocate device-sized CPU arrays for an untrusted example.
fn small_preview(spec : Json) -> Json raise {
  let op = @mx.decode_operator(spec)
  if op.dtype != @mx.F32 ||
    op.m <= 0 ||
    op.m > 64 ||
    op.n > 64 ||
    op.m * op.n > 64 {
    return @json.null
  }
  let count = op.m * op.n
  let x = Array::makei(count, fn(i) { (i + 1).to_double() })
  let y = match op.kind {
    Map(_) => Array::makei(count, fn(i) { (count - i).to_double() })
    Transpose | RowReduce(_, ..) => []
    RMSNorm(..) => Array::make(op.n, 1.0)
    _ => return @json.null
  }
  let output = @mx.reference(op, x, y, [])
  if !output.all(fn(v) { v.is_finite() }) {
    return { "note": "reference outside finite range" }
  }
  { "x": x, "y": y, "output": output }
}

///|
fn source_failure(code : String, message : String) -> String {
  let result : Json = {
    "ok": false,
    "error": { "code": code, "message": message },
  }
  result.stringify()
}

///|
#export_name("inspectProgram")
pub fn inspect_program(raw : String, syntax : String) -> String {
  if raw.length() > 32768 {
    return source_failure("input_limit", "Input exceeds 32768 UTF-16 units")
  }
  if !within_depth(raw, 32) {
    return source_failure("input_limit", "Input exceeds 32 nested containers")
  }
  try {
    let input = @json.parse(raw[:], reject_duplicate_keys=true)
    let spec = match syntax {
      "ssa" => lower_ssa(input)
      "operator" => check_operator_fields(input)
      _ => raise BadSource("Expected operator or ssa input")
    }
    let artifact = @mx.compile(spec)
    let value : Json = {
      "ok": true,
      "operator": spec,
      "artifact": artifact,
      "preview": small_preview(spec),
    }
    value.stringify()
  } catch {
    BadSource(message) => source_failure("invalid_source", message)
    @mx.Invalid(message) => source_failure("invalid_contract", message)
    other => source_failure("invalid_json", other.to_string())
  }
}
