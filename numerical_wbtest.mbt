///|
test "binary16 and bfloat16 rounding at ties, subnormals and overflow" {
  assert_eq(round_to_dtype(1.00390625, BF16), 1.0)
  assert_eq(round_to_dtype(-1.01171875, BF16), -1.015625)
  assert_eq(round_to_dtype(1.00048828125, F16), 1.0)
  assert_eq(round_to_dtype(1.00146484375, F16), 1.001953125)
  assert_eq(round_to_dtype(1.0 / 33554432.0, F16), 0.0)
  assert_eq(round_to_dtype(3.0 / 33554432.0, F16), 1.0 / 8388608.0)
  assert_eq(round_to_dtype(65519.0, F16), 65504.0)
  assert_true(round_to_dtype(-65520.0, F16).is_neg_inf())
  assert_true(round_to_dtype(3.4028234663852886e38, BF16).is_pos_inf())
  assert_eq(round_to_dtype(16777217.0, F32), 16777216.0)
}

///|
test "SwiGLU uses both rounded projections and the right group's weights" {
  let op = operator({
    "kind": "grouped_swiglu",
    "groups": 3,
    "m": 2,
    "n": 1,
    "k": 2,
  })
  let x = [1.0, 1.0, 1.0, 1.0]
  // Both dots end at a halfway value. Rounding only the final product
  // instead yields a different result for the first row.
  let w = [
    1.0, 0.00390625, 1.0, 0.00390625, 32.0, 2.0, 99.0, 0.0, -1.0, 0.0, 2.0, 0.0,
  ]
  assert_eq(reference(op, x, w, [0, 1, 1, 2]), [0.73046875, -0.5390625])
  let half = { ..op, dtype: F16, }
  assert_eq(reference(half, x, w, [0, 0, 0, 2]), [-0.5380859375, -0.5380859375])
  assert_eq(reference({ ..op, m: 0, }, [], w, [0, 0, 0, 0]), [])
}

///|
test "matmul B is K by N and RMSNorm weights vary by column" {
  let gemm = operator({ "kind": "matmul", "m": 2, "n": 3, "k": 2 })
  assert_eq(
    reference(gemm, [1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], []),
    [9.0, 12.0, 15.0, 19.0, 26.0, 33.0],
  )
  let rms = operator({ "kind": "rmsnorm", "m": 2, "n": 2, "eps": 0.5 })
  assert_eq(reference(rms, [0.0, 1.0, -1.0, 0.0], [2.0, 3.0], []), [
    0.0, 3.0, -2.0, 0.0,
  ])
}

///|
test "structured errors point to malformed subexpressions and invalid fields" {
  let cases : Array[(Json, String)] = [
    (
      { "kind": "map", "expression": { "op": "mul", "lhs": { "op": "silu" } } },
      "$.expression.lhs.arg.op",
    ),
    (
      {
        "kind": "map",
        "expression": {
          "op": "square",
          "arg": { "op": "constant", "value": 1.0e61 },
        },
      },
      "$.expression.arg.value",
    ),
    ({ "kind": "row_sum", "reduction": "mean" }, "$.reduction"),
    ({ "kind": "row_sum", "expression": { "op": "y" } }, "$.expression"),
    (
      { "kind": "matmul", "device": { "matrix_bf16": "false" } },
      "$.device.matrix_bf16",
    ),
    ({ "kind": "transpose", "eps": 0.1 }, "$.eps"),
    ({ "kind": "row_reduce", "expression": { "op": "y" } }, "y is undefined"),
  ]
  for pair in cases {
    let (spec, path) = pair
    let result = process(spec.stringify())
    assert_true(result.contains("invalid_contract"))
    assert_true(result.contains(path))
  }
}

///|
test "typed entry validates extents, non-finite parameters and matrix weight spans" {
  let op = operator({ "kind": "matmul" })
  let nan = 0.0 / 0.0
  for
    bad in [
      { ..op, m: -1, },
      { ..op, num_stages: -1, },
      { ..op, kind: RMSNorm(eps=nan), },
      { ..op, kind: Map(Constant(nan)), },
      { ..op, n: 32768, k: 32768, kind: GroupedMatmul(swiglu=true), },
    ] {
    let rejected = try {
      ignore(plan(bad, c550()))
      false
    } catch {
      Invalid(_) => true
    }
    assert_true(rejected)
  }
  let dense = plan({ ..op, n: 32768, k: 32768, }, c550())
  assert_eq(dense.block_m, 32)
  let bad_rate = try {
    ignore(lower_bound_us(op, nan, 1.0))
    false
  } catch {
    Invalid(_) => true
  }
  assert_true(bad_rate)
}

///|
test "temporary reuse bounds code size and preserves the expression depth limit" {
  let mut expr : Json = { "op": "x" }
  for _ in 0..<16 {
    expr = { "op": "square", "arg": expr }
  }
  let op = operator({ "kind": "map", "expression": expr })
  let source = emit(op, plan(op, c550()))
  assert_true(source.length() < 1800)
  assert_eq(reference(op, [1.0], [], []), [1.0])
  let spec : Json = {
    "kind": "map",
    "expression": { "op": "silu", "arg": expr },
  }
  assert_true(process(spec.stringify()).contains("depth exceeds 16"))
}

///|
test "constant-only reduction broadcasts across all rows before masking" {
  let op = operator({
    "kind": "row_reduce",
    "m": 3,
    "n": 5,
    "expression": { "op": "constant", "value": 2 },
  })
  assert_eq(reference(op, Array::make(15, 0.0), [], []), [10.0, 10.0, 10.0])
  assert_true(emit(op, plan(op, c550())).contains("tl.full((ROWS, WIDTH)"))
}

///|
test "manifest follows actual flattened, row and two-dimensional grids" {
  for
    (spec, expected) in (
      [
        (
          { "kind": "map", "m": 1024, "n": 1024, "expression": { "op": "x" } },
          2048,
        ),
        ({ "kind": "row_sum", "m": 259, "n": 73 }, 65),
        ({ "kind": "transpose", "m": 33, "n": 17 }, 2),
        ({ "kind": "matmul", "m": 129, "n": 73 }, 10),
      ] : Array[(Json, Int32)]) {
    assert_eq(
      field(compile(spec), "task_bound"),
      Some(Json::number(expected.to_double())),
    )
  }
}
