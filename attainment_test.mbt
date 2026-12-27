///|
test "even median retains outliers, with distinct compute and IO fractions" {
  let op = @moonmetax.decode_operator({
    "kind": "matmul",
    "m": 64,
    "n": 64,
    "k": 64,
  })
  let p = @moonmetax.matrix_plan(op, @moonmetax.c550(), [])
  let raw = [100.0, 0.25, 0.5, 1.5]
  let result = p.attainment(
    raw,
    bandwidth_gbs=100.0,
    matrix_tflops=1.0,
    target_fraction=0.8,
  )
  assert_eq(raw, [100.0, 0.25, 0.5, 1.5])
  assert_eq(result.samples, 4)
  assert_eq(result.median_us, 1.0)
  assert_eq(result.effective_tflops, 0.524288)
  assert_eq(result.minimum_io_gbs, 24.576)
  assert_eq(result.roof_fraction, result.compute_fraction)
  assert_true(result.minimum_io_fraction < result.compute_fraction)
  assert_true((result.target_task_us - 0.65536).abs() < 1.0e-12)
  assert_true((result.required_reduction_us - 0.34464).abs() < 1.0e-12)
  assert_false(result.meets_target)
  assert_false(result.above_reference)
}

///|
test "odd median and a rate above the memory reference are not clipped" {
  let op = @moonmetax.decode_operator({
    "kind": "grouped_swiglu",
    "m": 3,
    "n": 4,
    "k": 2,
    "groups": 3,
  })
  let p = @moonmetax.matrix_plan(
    op,
    @moonmetax.c550(),
    [0, 0, 2, 3],
    offset_bytes=4,
  )
  let r = p.attainment(
    [0.05, 0.01, 0.02],
    bandwidth_gbs=1.0,
    matrix_tflops=1.0,
    target_fraction=1.0,
  )
  assert_eq(r.median_us, 0.02)
  assert_eq(r.target_task_us, 0.116)
  assert_eq(r.roof_fraction, r.minimum_io_fraction)
  assert_true((r.roof_fraction - 5.8).abs() < 1.0e-12)
  assert_true((r.effective_tflops - 0.0048).abs() < 1.0e-12)
  assert_eq(r.required_reduction_us, 0.0)
  assert_true(r.meets_target && r.above_reference)
}

///|
test "empty work, invalid references, durations and unattainable ratios fail closed" {
  for
    (m, raw, bw, rate, target) in [
      (0, [1.0], 1.0, 1.0, 0.9),
      (1, [], 1.0, 1.0, 0.9),
      (1, [0.0, 3.0], 1.0, 1.0, 0.9),
      (1, [-1.0], 1.0, 1.0, 0.9),
      (1, [1.0], 0.0, 1.0, 0.9),
      (1, [1.0], 1.0, 0.0, 0.9),
      (1, [1.0], 1.0, 1.0, 0.0),
      (1, [1.0], 1.0, 1.0, 1.01),
      (1, [1.0e-300], 1.0e-300, 1.0, 1.0),
    ] {
    let op = @moonmetax.decode_operator({
      "kind": "matmul",
      "m": m,
      "n": 4,
      "k": 2,
    })
    let p = @moonmetax.matrix_plan(op, @moonmetax.c550(), [])
    let rejected = try {
      ignore(
        p.attainment(
          raw,
          bandwidth_gbs=bw,
          matrix_tflops=rate,
          target_fraction=target,
        ),
      )
      false
    } catch {
      _ => true
    }
    assert_true(rejected)
  }
}

///|
test "batch device profiles match real offsets and reject duplicate records" {
  let spec : Json = {
    "kind": "grouped_matmul",
    "m": 3,
    "n": 4,
    "k": 2,
    "groups": 3,
  }
  fn profile(records : Json, offsets : Json, width : Int32) -> Json {
    {
      "bandwidth_gbs": 100,
      "matrix_tflops": 1,
      "offset_bytes": 4,
      "offsets": [0, 0, 2, 3],
      "task_runs": {
        "metric": "device_task_us",
        "kind": "grouped_matmul",
        "target": "metax-c550",
        "compute_units": 104,
        "dtype": "bf16",
        "shape": [3, 4, 2],
        "offsets": offsets,
        "offset_bytes": width,
        "target_fraction": 0.9,
        "samples_per_record": 2,
        "records": records,
      },
    }
  }
  let a : Json = { "id": "a", "task_us": [1, 3] }
  let b : Json = { "id": "b", "task_us": [3, 7] }
  let table : Json = [0, 0, 2, 3]
  let result = @moonmetax.analyze(spec, profile([a, b], table, 4))
  assert_true(
    result
    is {
      "attainment": {
        "records": {
          "a": { "median_us": 2, .. },
          "b": { "median_us": 5, .. },
          ..
        },
        ..
      },
      ..
    },
  )
  for
    bad in [
      profile([a, a], table, 4),
      profile([a], table, 8),
      profile([a], [0, 1, 2, 3], 4),
      profile([], table, 4),
      profile([{ "id": "x", "task_us": [1] }], table, 4),
      profile([{ "id": "x", "task_us": [1, "2"] }], table, 4),
      profile([{ "id": "", "task_us": [1, 2] }], table, 4),
    ] {
    let rejected = try {
      ignore(@moonmetax.analyze(spec, bad))
      false
    } catch {
      _ => true
    }
    assert_true(rejected)
  }
}
