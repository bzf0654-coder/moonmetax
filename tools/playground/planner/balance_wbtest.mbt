///|
/// Independent oracle. Walk every live tile of small plans through the
/// published library. The planner itself never allocates one row per tile.
fn walk(
  plan : @mx.MatrixPlan,
  n : Int32,
  k : Int32,
  projections : Int32,
  offsets : Array[Int32],
) -> (Array[Int64], Double) raise {
  let work = Array::make(plan.programs, 0L)
  let mut tensor = 0.0
  for i in 0..<plan.task_bound {
    if i >= plan.active_tiles {
      assert_true(plan.tile(i) is None)
      continue
    }
    guard plan.tile(i) is Some(t) else { fail("missing live task") }
    assert_true(
      t.first_row >= offsets[t.group] && t.end_row <= offsets[t.group + 1],
    )
    assert_true(t.first_col >= 0 && t.end_col <= n)
    let h = t.end_row - t.first_row
    let w = t.end_col - t.first_col
    assert_true(h > 0 && w > 0)
    assert_eq(t.program + t.iteration * plan.programs, i)
    work[t.program] += (h * w).to_int64()
    tensor += 2.0 * (h * k + w * k * projections + w * h).to_double()
  }
  (work, tensor)
}

///|
fn example_op(
  offsets : Array[Int32],
  n : Int32,
  fused : Bool,
) -> @mx.Operator raise {
  @mx.decode_operator({
    "kind": if fused {
      "grouped_swiglu"
    } else {
      "grouped_matmul"
    },
    "m": offsets[offsets.length() - 1],
    "n": n,
    "k": 47,
    "groups": offsets.length() - 1,
    "dtype": if fused {
      "bf16"
    } else {
      "f16"
    },
    "scheduling": "persistent",
    "block_m": 16,
    "block_n": 32,
    "block_k": 16,
  })
}

///|
test "cyclic load formula equals a task walk with repeated offsets and non-coprime grids" {
  let mut cases = 0
  for
    offsets in [
      [0, 0, 1, 1, 17, 46, 46, 47],
      [0, 16, 32, 48, 64],
      [0, 32, 33, 97, 107, 107],
      [0, 1, 2, 3, 4, 5, 6, 7],
      [0, 0, 0, 0],
      [0, 1, 16, 273, 274, 275],
    ] {
    for n in [1, 31, 32, 33, 64, 65, 95, 128, 163, 257] {
      for units in [1, 2, 3, 4, 5, 6, 7, 8, 11, 16, 31, 104] {
        let device : @mx.Device = { ..@mx.c550(), compute_units: units, }
        let op = example_op(offsets, n, true)
        let plan = @mx.matrix_plan(op, device, offsets)
        let (observed, _) = walk(plan, n, op.k, 2, offsets)
        let exact = program_elements(plan, n, offsets)
        assert_eq(exact, observed)
        let peak = peak_load(plan, op.m, n, offsets)
        if op.m == 0 {
          assert_true(peak is None)
        } else {
          guard peak is Some(summary) else { fail("no load summary") }
          let mut max_val = 0L
          let mut owner = 0
          let mut active = 0
          for i, value in observed {
            if value > max_val {
              max_val = value
              owner = i
            }
            if value > 0 {
              active += 1
            }
          }
          assert_eq(summary.peak, owner)
          assert_eq(summary.elements.to_int64(), max_val)
          assert_eq(summary.active, active)
        }
        cases += 1
      }
    }
  }
  assert_eq(cases, 720)
}

///|
test "masked logical loads agree with enumerated tensor accesses for both projections" {
  for offsets in [[0, 0, 46, 92, 137], [0, 1, 1, 32, 47], [0, 0, 0]] {
    for n in [1, 32, 33, 73, 129] {
      for fused in [true, false] {
        for bytes in [4, 8] {
          let op = example_op(offsets, n, fused)
          let plan = @mx.matrix_plan(
            op,
            @mx.c550(),
            offsets,
            offset_bytes=bytes,
          )
          let counts = inventory(op, plan, offsets, bytes)
          let (_, observed) = walk(
            plan,
            n,
            op.k,
            if fused {
              2
            } else {
              1
            },
            offsets,
          )
          assert_eq(counts.counts.matrix_bytes, observed)
          guard counts.accesses
            is {
              "offset_scan_bytes": Number(scans, ..),
              "logical_bytes": Number(total, ..),
              ..
            } else {
            fail("missing byte counts")
          }
          let slots = if op.m == 0 { 0 } else { plan.task_bound }
          assert_eq(scans, (2 * bytes * op.groups * slots).to_double())
          assert_eq(observed + scans, total)
        }
      }
    }
  }
}

///|
test "one resident program can cover an envelope exceeding signed 32-bit area" {
  let offsets = [0, 1, 2, 32768]
  let op = example_op(offsets, 65535, true)
  let d : @mx.Device = { ..@mx.c500(), compute_units: 1, }
  let p = @mx.matrix_plan(op, d, offsets)
  let loads = program_elements(p, op.n, offsets)
  assert_true(p.active_tiles.to_int64() * 16L * 32L > 2147483647L)
  assert_eq(loads, [2147450880L])
  guard peak_load(p, op.m, op.n, offsets) is Some(peak) else {
    fail("missing load")
  }
  assert_eq(peak.elements, 2147450880)
}

///|
test "large static launch only inspects groups and breaks ties by smallest program" {
  let offsets = [0, 1, 1, 17, 32768]
  let op = { ..example_op(offsets, 65535, false), scheduling: "static", }
  let p = @mx.matrix_plan(op, @mx.c550(), offsets)
  assert_true(p.programs > 4000000)
  guard peak_load(p, op.m, op.n, offsets) is Some(peak) else {
    fail("missing peak")
  }
  assert_eq(peak.peak, 2048)
  assert_eq(peak.elements, 512)
  assert_eq(peak.active, p.active_tiles)
}

///|
test "rows tiled across a circular boundary retain both partial edges" {
  for p in [1, 2, 3, 4, 6, 9] {
    for start in 0..<p {
      for width in [0, 1, 3, 9, 22] {
        let diff = Array::make(p + 1, 0L)
        add_run(diff, start, width, -123L)
        let expected = Array::make(p, 0L)
        for j in 0..<width {
          expected[(start + j) % p] -= 123L
        }
        let mut v = 0L
        for j in 0..<p {
          v += diff[j]
          assert_eq(v, expected[j])
        }
      }
    }
  }
}

///|
test "an oversized hypothetical device still returns the remaining static counts" {
  let offsets = [0, 32768]
  let op = example_op(offsets, 65535, false)
  let d : @mx.Device = { ..@mx.c550(), compute_units: 65537, }
  let p = @mx.matrix_plan(op, d, offsets)
  let details = inventory(op, p, offsets, 8)
  assert_true(details.load is Null)
  assert_true(details.counts.matrix_bytes > p.min_bytes)
}
