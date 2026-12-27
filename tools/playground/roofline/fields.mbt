///|
/// Explicit failures keep missing measurements distinct from zero work.
priv suberror BadData {
  InvalidData(String)
}

///|
pub fn describe(error : Error) -> String {
  match error {
    InvalidData(message) => message
    @mx.Invalid(message) => message
    _ => error.to_string()
  }
}

///|
fn ensure_data(ok : Bool, message : String) -> Unit raise BadData {
  if !ok {
    raise InvalidData(message)
  }
}

///|
fn item(obj : Json, key : String) -> Json raise BadData {
  guard obj is Object(fields) && fields.get(key) is Some(value) else {
    raise InvalidData("Missing field: \{key}")
  }
  value
}

///|
fn elements(value : Json, key : String) -> Array[Json] raise BadData {
  guard item(value, key) is Array(rows) else {
    raise InvalidData("Expected an array: \{key}")
  }
  rows
}

///|
fn text(value : Json, key : String) -> String raise BadData {
  guard item(value, key) is String(s) && !s.is_empty() else {
    raise InvalidData("Expected a nonempty string: \{key}")
  }
  s
}

///|
fn number(value : Json, key : String) -> Double raise BadData {
  guard item(value, key) is Number(d, ..) && d.is_finite() else {
    raise InvalidData("Expected a finite number: \{key}")
  }
  d
}

///|
fn positive(value : Json, key : String) -> Double raise BadData {
  let d = number(value, key)
  ensure_data(d > 0.0, "Expected a positive number: \{key}")
  d
}

///|
fn expect_near(
  actual : Double,
  expected : Double,
  label : String,
) -> Unit raise BadData {
  let tolerance = 1.0e-9 * (1.0 + expected.abs())
  ensure_data(
    actual.is_finite() &&
    expected.is_finite() &&
    (actual - expected).abs() <= tolerance,
    "\{label}: computed \{actual}, archive has \{expected}",
  )
}

///|
fn indexed(rows : Array[Json], key : String) -> Map[String, Json] raise BadData {
  let result : Map[String, Json] = Map([])
  for row in rows {
    let name = text(row, key)
    ensure_data(!result.contains(name), "\{key}: duplicate \{name}")
    result[name] = row
  }
  result
}

///|
fn find(table : Map[String, Json], name : String) -> Json raise BadData {
  guard table.get(name) is Some(v) else {
    raise InvalidData("Missing record: \{name}")
  }
  v
}

///|
fn median(values : Array[Double]) -> Double raise BadData {
  ensure_data(!values.is_empty(), "Empty median")
  let ordered = values.copy()
  ordered.sort()
  let n = ordered.length()
  ordered[(n - 1) / 2] * 0.5 + ordered[n / 2] * 0.5
}

///|
fn larger(a : Double, b : Double) -> Double {
  if a > b {
    a
  } else {
    b
  }
}

///|
fn share(a : Double, b : Double) -> Json {
  if b > 0.0 {
    @json.to_json(a / b)
  } else {
    @json.null
  }
}
