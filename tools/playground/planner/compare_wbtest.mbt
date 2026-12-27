///|
test "dominance needs one strict improvement and an undominated witness" {
  let a : Measures = {
    envelope: 256.0,
    matrix_bytes: 500.0,
    slots: 4,
    shared: 4096,
    k_steps: 4,
    accumulators: 32,
  }
  let b = { ..a, shared: 2048, }
  let c = { ..b, envelope: 128.0, }
  let d = { ..c, matrix_bytes: 600.0, k_steps: 1, }
  assert_false(a.dominates(a))
  assert_true(c.dominates(b) && b.dominates(a))
  assert_false(c.dominates(d) || d.dominates(c))
  assert_eq(witnesses([a, b, c, d, c]), [Some(2), Some(2), None, None, None])
  assert_eq(witnesses([d, c, b, a]), [None, None, Some(1), Some(1)])
}

///|
test "an explicit schedule keeps source fields and reports repeated options just once" {
  let spec : Json = {
    "name": "ragged",
    "kind": "grouped_matmul",
    "dtype": "f16",
    "m": 48,
    "n": 32,
    "k": 17,
    "groups": 3,
    "block_n": 32,
    "num_warps": 8,
    "num_stages": 1,
    "scheduling": "persistent",
    "device": { "name": "metax-c500", "compute_units": 2, "shared_bytes": 8192 },
  }
  let before = spec.stringify()
  let result = compare(
    spec,
    [0, 0, 31, 48],
    4,
    Some([(32, 32, 32), (16, 32, 16), (16, 32, 16), (64, 64, 64), (20, 32, 16)]),
  )
  assert_eq(before, spec.stringify())
  guard result
    is {
      "baseline": "32x32x32",
      "mode": "persistent",
      "target": "metax-c500",
      "offset_bytes": 4,
      "duplicates": 2,
      "compute_units": 2,
      "candidates": [base, other],
      "rejected": [{ "id": "64x64x64", .. }, { "id": "20x32x16", .. }],
      ..
    } else {
    fail(result.stringify())
  }
  assert_true(base is { "num_warps": 8, "num_stages": 1, "programs": 2, .. })
  guard other
    is { "operator": next, "num_warps": 8, "num_stages": 1, "programs": 2, .. } else {
    fail("candidate changed policy")
  }
  assert_true(
    @mx.compile(next)
    is {
      "target": "metax-c500",
      "device_validation": "pending",
      "schedule": { "block_m": 16, "block_n": 32, "block_k": 16, .. },
      ..
    },
  )
}

///|
test "a target limit rejected by the compiler is never retried with default limits" {
  let spec : Json = {
    "kind": "grouped_matmul",
    "dtype": "bf16",
    "m": 48,
    "n": 32,
    "k": 17,
    "groups": 2,
    "device": { "name": "metax-c550", "max_block_elements": 2048 },
  }
  let result = compare(spec, [0, 32, 48], 8, Some([(64, 64, 16)]))
  assert_true(
    result is { "candidates": [_], "rejected": [{ "id": "64x64x16", .. }], .. },
  )
  let refused = try {
    ignore(@mx.compile(specialize(spec, 64, 64, 16)))
    false
  } catch {
    @mx.Invalid(_) => true
    error => raise error
  }
  assert_true(refused)
}

///|
test "zero work does not invent a launch or a frontier" {
  let report = compare(
    {
      "kind": "grouped_swiglu",
      "m": 0,
      "n": 3,
      "k": 19,
      "groups": 2,
      "dtype": "bf16",
    },
    [0, 0, 0],
    8,
    None,
  )
  assert_true(
    report
    is {
      "status": "NoWork",
      "min_bytes": 0,
      "matrix_flops": 0,
      "active_groups": 0,
      "frontier": [],
      "rejected": [],
      "candidates": [
        {
          "scheduled_slots": 0,
          "programs": 0,
          "k_steps": 0,
          "program_load": Null,
          "padding": { "extra_fraction": Null, "useful_fraction": Null, .. },
          "accesses": {
            "logical_ratio": Null,
            "offset_scan_bytes": 0,
            "logical_bytes": 0,
            ..
          },
          ..
        },
      ],
      ..
    },
  )
}

///|
test "padding terms have disjoint axes and reproduce the exact tiled envelope" {
  let op = example_op([0, 0, 9, 10], 29, true)
  let plan = @mx.matrix_plan(op, @mx.c550(), [0, 0, 9, 10], offset_bytes=4)
  let inv = inventory(op, plan, [0, 0, 9, 10], 4)
  assert_eq(plan.active_tiles, 2)
  assert_eq(inv.counts.envelope, 4.0 * 32.0 * 32.0 * 48.0)
  guard inv.padding
    is {
      "extra_m_flops": Number(em, ..),
      "extra_n_flops": Number(en, ..),
      "extra_k_flops": Number(ek, ..),
      ..
    } else {
    fail("missing axes")
  }
  assert_eq(em, 4.0 * 22.0 * 29.0 * 47.0)
  assert_eq(en, 4.0 * 32.0 * 3.0 * 47.0)
  assert_eq(ek, 4.0 * 32.0 * 32.0 * 1.0)
  assert_eq(plan.matrix_flops + em + en + ek, inv.counts.envelope)
}

///|
test "comparison does not duplicate A for the second projection" {
  let offsets = [0, 4, 4, 11, 71]
  let one = example_op(offsets, 41, false)
  let two = example_op(offsets, 41, true)
  let a = inventory(one, @mx.matrix_plan(one, @mx.c550(), offsets), offsets, 8)
  let b = inventory(two, @mx.matrix_plan(two, @mx.c550(), offsets), offsets, 8)
  guard a.accesses
    is {
      "a_load_bytes": x1,
      "weight_load_bytes": Number(w1, ..),
      "output_store_bytes": o1,
      ..
    } &&
    b.accesses
    is {
      "a_load_bytes": x2,
      "weight_load_bytes": Number(w2, ..),
      "output_store_bytes": o2,
      ..
    } else {
    fail("missing access count")
  }
  assert_eq(x1, x2)
  assert_eq(w2, 2.0 * w1)
  assert_eq(o1, o2)
  assert_eq(a.counts.envelope * 2.0, b.counts.envelope)
}
