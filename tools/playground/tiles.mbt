///|
/// A small example with one empty group, a short final row and tails
/// in all three dimensions. The final option exceeds the resource limit.
#export_name("sampleTiles")
pub fn sample_tiles() -> String {
  let value : Json = {
    "operator": {
      "kind": "grouped_swiglu",
      "dtype": "bf16",
      "m": 137,
      "n": 73,
      "k": 47,
      "groups": 4,
      "scheduling": "static",
    },
    "offsets": [0, 0, 46, 92, 137],
    "offset_bytes": 8,
    "tiles": [
      [16, 32, 16],
      [16, 64, 32],
      [32, 32, 16],
      [32, 64, 64],
      [64, 64, 32],
      [16, 32, 64],
      [16, 32, 128],
      [128, 128, 64],
    ],
  }
  value.stringify()
}

///|
fn read_tiles(
  fields : Map[String, Json],
) -> Array[(Int32, Int32, Int32)]? raise SourceError {
  guard fields.get("tiles") is Some(value) else { return None }
  guard value is Array(rows) else {
    raise BadSource("$.tiles: expected an array")
  }
  let result = []
  for i, row in rows {
    let path = "$.tiles[\{i}]"
    guard row is [m, n, k] else {
      raise BadSource("\{path}: expected [BM, BN, BK]")
    }
    result.push(
      (
        extent(m, 1, "\{path}[0]"),
        extent(n, 1, "\{path}[1]"),
        extent(k, 1, "\{path}[2]"),
      ),
    )
  }
  Some(result)
}

///|
/// Use the same operator and field checks as the source editor. Preserve
/// the distinction between an invalid request and an infeasible hint.
#export_name("compareTiles")
pub fn compare_tiles(raw : String) -> String {
  if raw.length() > 32768 || !within_depth(raw, 32) {
    return source_failure(
      "input_limit", "Expected at most 32768 UTF-16 units and 32 levels",
    )
  }
  try {
    let input = @json.parse(raw[:], reject_duplicate_keys=true)
    let fields = members(input, "$", [
      "operator", "offsets", "offset_bytes", "tiles",
    ])
    let spec = check_operator_fields(required(fields, "operator", "$"))
    let offsets = []
    for i, value in array_field(fields, "offsets", "$") {
      offsets.push(extent(value, 0, "$.offsets[\{i}]"))
    }
    let bytes = match fields.get("offset_bytes") {
      None => 8
      Some(b) => extent(b, 1, "$.offset_bytes")
    }
    @planner.compare(spec, offsets, bytes, read_tiles(fields)).stringify()
  } catch {
    BadSource(message) => source_failure("invalid_source", message)
    @mx.Invalid(message) => source_failure("invalid_contract", message)
    @planner.InvalidPlan(message) => source_failure("invalid_plan", message)
    error => source_failure("invalid_json", error.to_string())
  }
}
