///|
test "persistent tile ownership is disjoint and complete on irregular shapes" {
  let device = { ..@moonmetax.c550(), compute_units: 3, }
  let spec : Json = {
    "kind": "grouped_swiglu",
    "scheduling": "persistent",
    "m": 68,
    "n": 65,
    "k": 33,
    "groups": 6,
  }
  let op = @moonmetax.decode_operator(spec)
  let points = [0, 0, 1, 1, 35, 68, 68]
  let p = @moonmetax.matrix_plan(op, device, points, offset_bytes=4)
  points[2] = 0
  assert_eq(p.active_groups, 3)
  assert_eq(p.active_tiles, 10)
  assert_eq(p.task_bound, 18)
  assert_eq(p.programs, 3)
  assert_eq(
    p.min_bytes,
    (68.0 * 33.0 + 3.0 * 2.0 * 65.0 * 33.0 + 68.0 * 65.0) * 2.0 + 28.0,
  )
  assert_eq(p.matrix_flops, 4.0 * 68.0 * 65.0 * 33.0)
  assert_eq(p.tiled_flops, 4.0 * 10.0 * 32.0 * 64.0 * 64.0)
  let visits = Array::make(68 * 65, 0)
  let expected = [0, 0, 1, 1, 35, 68, 68]
  for id in 0..<p.active_tiles {
    let tile = p.tile(id).unwrap()
    assert_eq(tile.program + tile.iteration * p.programs, id)
    assert_true(tile.first_row >= expected[tile.group])
    assert_true(tile.end_row <= expected[tile.group + 1])
    for r in tile.first_row..<tile.end_row {
      for c in tile.first_col..<tile.end_col {
        visits[r * 65 + c] += 1
      }
    }
  }
  assert_true(visits.all(fn(count) { count == 1 }))
  assert_true(p.tile(-1) is None)
  for i in p.active_tiles..<p.task_bound {
    assert_true(p.tile(i) is None)
  }
}

///|
test "empty grouped output incurs no offset reads or launches" {
  let spec : Json = {
    "kind": "grouped_matmul",
    "groups": 2,
    "m": 0,
    "n": 7,
    "k": 4,
  }
  let result = @moonmetax.analyze(spec, {
    "offsets": [0, 0, 0],
    "bandwidth_gbs": 100,
    "matrix_tflops": 1,
  })
  assert_true(
    result
    is {
      "programs": 0,
      "min_bytes": 0,
      "model_limit": "NoWork",
      "tile": Null,
      "roof_us": 0,
      ..
    },
  )
}

///|
test "matched rates give separate compute and transfer terms" {
  let spec : Json = { "kind": "matmul", "m": 64, "n": 64, "k": 64 }
  let op = @moonmetax.decode_operator(spec)
  let p = @moonmetax.matrix_plan(op, @moonmetax.c550(), [])
  assert_eq(p.active_tiles, 2)
  assert_eq(p.tiled_flops, p.matrix_flops)
  assert_eq(p.min_bytes, 24576.0)
  let a = @moonmetax.analyze(spec, { "bandwidth_gbs": 100, "matrix_tflops": 1 })
  assert_true(a is { "model_limit": "Compute", "roof_us": 0.524288, .. })
  let b = @moonmetax.analyze(spec, {
    "bandwidth_gbs": 100,
    "matrix_tflops": 100,
  })
  assert_true(b is { "model_limit": "Memory", "roof_us": 0.24576, .. })
}

///|
test "malformed offsets fail in both reference execution and dispatch analysis" {
  let spec : Json = { "kind": "grouped_matmul", "groups": 3, "m": 2 }
  let op = @moonmetax.decode_operator(spec)
  for pts in [[], [1, 1, 1, 2], [0, 2, 1, 2], [0, 1, 1, 3]] {
    let bad_plan = try {
      ignore(@moonmetax.matrix_plan(op, @moonmetax.c550(), pts))
      false
    } catch {
      _ => true
    }
    let bad_ref = try {
      ignore(@moonmetax.reference(op, [0.0, 1.0], [1.0, 2.0, 3.0], pts))
      false
    } catch {
      _ => true
    }
    assert_true(bad_plan && bad_ref)
  }
}
