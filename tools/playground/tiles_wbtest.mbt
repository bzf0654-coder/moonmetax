///|
fn tile_response(raw : String) -> Json raise {
  @json.parse(compare_tiles(raw)[:])
}

///|
test "browser example keeps baseline, alternatives, witnesses and rejected hints" {
  let result = tile_response(sample_tiles())
  guard result
    is {
      "ok": true,
      "device_validation": "pending",
      "matrix_flops": 1880188,
      "min_bytes": 74092,
      "candidates": Array(plans),
      "frontier": Array(front),
      "rejected": [{ "id": "128x128x64", .. }],
      ..
    } else {
    fail("incomplete report")
  }
  assert_eq(plans.length(), 8)
  assert_eq(front.length(), 7)
  assert_true(
    plans[0]
    is {
      "id": "32x64x32",
      "tiled_flops": 6291456,
      "programs": 18,
      "accesses": { "tensor_bytes": 128102, "offset_scan_bytes": 1152, .. },
      ..
    },
  )
  assert_true(
    plans[1]
    is {
      "id": "16x32x16",
      "tiled_flops": 2654208,
      "programs": 39,
      "accesses": { "tensor_bytes": 182152, "offset_scan_bytes": 2496, .. },
      ..
    },
  )
  assert_true(plans[7] is { "id": "16x32x128", "dominated_by": "16x32x64", .. })
}

///|
test "every accepted default tile recompiles and preserves the CPU result" {
  let input : Json = {
    "operator": {
      "kind": "grouped_swiglu",
      "m": 2,
      "n": 1,
      "k": 2,
      "dtype": "bf16",
      "groups": 3,
      "scheduling": "persistent",
    },
    "offsets": [0, 1, 1, 2],
  }
  guard tile_response(input.stringify())
    is {
      "ok": true,
      "candidates": Array(rows),
      "rejected": Array(rejects),
      "duplicates": 1,
      "frontier": Array(front),
      ..
    } else {
    fail("missing grid")
  }
  assert_eq(rows.length() + rejects.length(), 48)
  assert_true(front.length() > 0 && rejects.length() > 0)
  let x = [1.0, 1.0, 1.0, 1.0]
  let w = [1.0, 0.0, 1.0, 0.0, 32.0, 2.0, 99.0, 0.0, -1.0, 0.0, 2.0, 0.0]
  for row in rows {
    guard row
      is {
        "operator": spec,
        "active_tiles": 2,
        "tile": [bm, bn, bk],
        "shared_estimate_bytes": shared,
        ..
      } else {
      fail("missing schedule")
    }
    guard @mx.compile(spec)
      is {
        "schedule": {
          "block_m": m,
          "block_n": n,
          "block_k": k,
          "shared_estimate_bytes": s,
          ..
        },
        ..
      } else {
      fail("failed to compile the exported operator")
    }
    assert_true(bm == m && bn == n && bk == k && shared == s)
    let op = @mx.decode_operator(spec)
    assert_eq(@mx.reference(op, x, w, [0, 1, 1, 2]), [0.73046875, -0.5390625])
  }
}

///|
test "bad offsets and inputs fail without returning recommendations" {
  let op : Json = {
    "kind": "grouped_matmul",
    "m": 8,
    "n": 32,
    "k": 8,
    "dtype": "f16",
    "groups": 3,
  }
  let invalid : Array[Json] = [
    { "operator": op, "offsets": [0, 1, 2, 7] },
    { "operator": op, "offsets": [1, 2, 3, 8] },
    { "operator": op, "offsets": [0, 3, 1, 8] },
    { "operator": op, "offsets": [0, 3, 8] },
    { "operator": op, "offsets": [0, 0.5, 1, 8] },
    { "operator": op, "offsets": [0, 0, 1, 8], "offset_bytes": 2 },
    { "operator": op, "offsets": [0, 0, 1, 8], "extra": 3 },
    { "operator": op, "offsets": [0, 0, 1, 8], "tiles": [] },
    { "operator": op, "offsets": [0, 0, 1, 8], "tiles": [[0, 32, 16]] },
    { "operator": op, "offsets": [0, 0, 1, 8], "tiles": [[32, 32]] },
    { "operator": op, "offsets": [0, 0, 1, 8], "tiles": [["32", 32, 16]] },
    {
      "operator": op,
      "offsets": [0, 0, 1, 8],
      "tiles": Array::make(65, [32, 32, 16]),
    },
    {
      "operator": { "kind": "matmul", "dtype": "f16", "m": 1, "n": 1, "k": 1 },
      "offsets": [],
    },
    {
      "operator": {
        "kind": "grouped_matmul",
        "m": 1,
        "n": 1,
        "k": 1,
        "dtype": "f16",
        "block_z": 2,
      },
      "offsets": [0, 1],
    },
  ]
  for item in invalid {
    let result = tile_response(item.stringify())
    assert_true(
      result is { "ok": false, "error": { "code": String(_), .. }, .. },
    )
    assert_false(result is { "candidates": _, .. })
  }
}

///|
test "duplicate keys, malformed JSON and oversized requests stay outside the planner" {
  for text in ["{", "{\"tiles\":[],\"tiles\":[]}"] {
    assert_true(
      tile_response(text)
      is { "ok": false, "error": { "code": "invalid_json", .. }, .. },
    )
  }
  for text in [" ".repeat(32769), "[".repeat(33) + "]".repeat(33)] {
    assert_true(
      tile_response(text)
      is { "ok": false, "error": { "code": "input_limit", .. }, .. },
    )
  }
}
