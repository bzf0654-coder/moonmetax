///|
fn sample_legs() -> Array[Json] {
  let legs : Array[Json] = []
  for n in [5, 20] {
    for i in 0..<4 {
      let label = label_at(i)
      let rows : Array[Json] = []
      for j in 0..<n {
        let t = (if i == 0 || i == 3 { 10 } else { 5 }) +
          (if j == 0 { 10 } else { 0 })
        rows.push([t, t + 50, t + 20, 8])
      }
      legs.push({ "leg": "n\{n}-leg\{i}", "label": label, "rows": rows })
    }
  }
  legs
}

///|
test "first-five means keep the cold observation, twenty uses the middle pair" {
  let legs = sample_legs()
  let five = read_window(legs, 5, "synthetic")
  let twenty = read_window(legs, 20, "synthetic")
  assert_eq(five.task.baseline_us, 12.0)
  assert_eq(five.task.candidate_us, 7.0)
  assert_eq(twenty.task.baseline_us, 10.0)
  assert_eq(twenty.task.candidate_us, 5.0)
  assert_eq(twenty.task.first_c_us, 20.0)
  assert_eq(twenty.task.first_x_us, 15.0)
  assert_eq(twenty.host.candidate_us, 55.0)
  assert_eq(twenty.enqueue.baseline_us, 30.0)
}

///|
test "incomplete, reordered and invalid paired samples cannot produce a report" {
  for fault in 0..<8 {
    let legs = sample_legs()
    let rows = elements(legs[4], "rows")
    match fault {
      0 => ignore(legs.pop())
      1 => legs[4] = legs[5]
      2 => legs[4] = legs[0]
      3 => ignore(rows.pop())
      4 => rows.push(rows[0])
      5 => rows[0] = [0, 1, 2, 3]
      6 => rows[0] = [4, 50, 30, 9]
      _ => rows[0] = [4, 50, 30]
    }
    let rejected = try {
      ignore(read_window(legs, 20, "synthetic"))
      false
    } catch {
      InvalidData(_) => true
      error => raise error
    }
    assert_true(rejected, msg="fault \{fault}")
  }
}

///|
test "only an explicitly historical kernel can carry an older source identity" {
  let original : Json = {
    "source_sha256": "2bfef618046b2c68a9e2ca963b7af0b3d8abdee133659ce93264035f1c48dbb0",
    "specification": {},
  }
  let current : Json = { "source_sha256": "new", "specification": {} }
  assert_false(check_formal(original, current, "matmul"))
  assert_true(check_formal(current, current, "add"))
  let failed = try {
    ignore(check_formal(original, current, "add"))
    false
  } catch {
    InvalidData(_) => true
  }
  assert_true(failed)
}

///|
test "equal values with different row padding are legal but a missing step is rejected" {
  let op = @mx.decode_operator({
    "kind": "matmul",
    "m": 31,
    "n": 65,
    "k": 33,
    "dtype": "f16",
  })
  strides({ "x_strides": [[33, 1], [69, 2]] }, op)
  let invalid : Array[Json] = [
    [[33, 1], [33, 1]],
    [[32, 1], [68, 2]],
    [[33, 1], [65, 2]],
    [[1], [2]],
  ]
  for bad in invalid {
    let rejected = try {
      strides({ "x_strides": bad }, op)
      false
    } catch {
      InvalidData(_) => true
    }
    assert_true(rejected)
  }
}

///|
test "a duplicate identifier cannot shadow another diagnostic" {
  let failed = try {
    ignore(indexed([{ "name": "a" }, { "name": "a" }], "name"))
    false
  } catch {
    InvalidData(_) => true
  }
  assert_true(failed)
}
