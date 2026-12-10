///|
fn operator(json : Json) -> Operator raise CompileError {
  decode_operator(json)
}

///|
test "one expression defines addition across all data" {
  let op = operator({
    "kind": "map",
    "dtype": "f32",
    "m": 1,
    "n": 3,
    "expression": { "op": "add", "lhs": { "op": "x" }, "rhs": { "op": "y" } },
  })
  let actual = reference(op, [1.0, -2.0, 3.5], [4.0, 2.0, -3.0], [])
  assert_eq(actual, [5.0, 0.0, 0.5])
}

///|
test "new mean square composes reduction and expression without emitter change" {
  let op = operator({
    "kind": "row_reduce",
    "dtype": "f32",
    "m": 2,
    "n": 3,
    "reduction": "mean",
    "expression": { "op": "square", "arg": { "op": "x" } },
  })
  assert_eq(reference(op, [1.0, 2.0, 2.0, 0.0, 3.0, 3.0], [], []), [3.0, 6.0])
  let generated = emit(op, plan(op, c550()))
  assert_true(generated.contains("tl.where(c[None, :] < N, value, 0.0)"))
  assert_true(generated.contains(" / N"))
}

///|
test "masked constant reduction must not count padded lanes" {
  let op = operator({
    "kind": "row_reduce",
    "dtype": "f32",
    "m": 1,
    "n": 3,
    "expression": {
      "op": "add",
      "lhs": { "op": "x" },
      "rhs": { "op": "constant", "value": 2 },
    },
  })
  assert_eq(reference(op, [1.0, 2.0, 3.0], [], []), [12.0])
}

///|
test "rectangular transpose and empty transpose" {
  let op = operator({ "kind": "transpose", "dtype": "f32", "m": 2, "n": 3 })
  assert_eq(reference(op, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [], []), [
    1.0, 4.0, 2.0, 5.0, 3.0, 6.0,
  ])
  let empty = operator({ "kind": "transpose", "m": 0, "n": 3 })
  assert_eq(reference(empty, [], [], []), [])
}

///|
test "grouped matrix multiplication skips an empty group and observes new offsets" {
  let op = operator({
    "kind": "grouped_matmul",
    "dtype": "bf16",
    "m": 3,
    "n": 1,
    "k": 2,
    "groups": 3,
  })
  let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  let w = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]
  assert_eq(reference(op, a, w, [0, 0, 2, 3]), [6.0, 14.0, 33.0])
  assert_eq(reference(op, a, w, [0, 1, 1, 3]), [3.0, 21.0, 33.0])
}

///|
test "illegal contracts fail through normal JSON entry" {
  for
    input in [
      "{\"kind\":\"matmul\",\"dtype\":\"f32\"}", "{\"kind\":\"row_sum\",\"n\":32769}",
      "{\"kind\":\"rmsnorm\",\"eps\":0}", "{\"kind\":\"matmul\",\"block_m\":33}",
      "{\"kind\":\"matmul\",\"dtype\":\"bf16\",\"device\":{\"matrix_bf16\":false}}",
      "{\"kind\":\"map\",\"expression\":{\"op\":\"arbitrary_python\"}}", "{\"kind\":\"matmul\",\"m\":-1}",
      "{\"kind\":\"matmul\",\"kind\":\"transpose\"}",
    ] {
    let result = @json.parse(process(input)[:])
    assert_eq(field(result, "ok"), Some(Json::boolean(false)))
  }
}

///|
test "resource estimates prune incompatible SwiGLU hints" {
  let result = process(
    "{\"kind\":\"grouped_swiglu\",\"block_m\":256,\"block_n\":256,\"block_k\":256}",
  )
  assert_true(result.contains("resource estimate exceeds"))
}

///|
test "persistent scheduler keeps loop-carried index type" {
  let op = operator({ "kind": "grouped_matmul", "scheduling": "persistent" })
  let source = emit(op, plan(op, c550()))
  assert_true(source.contains("prefix = tl.full((), 0, tl.int64)"))
}

///|
test "checked index span supports compact matrix address generation" {
  let op = operator({
    "kind": "matmul",
    "dtype": "bf16",
    "m": 129,
    "n": 73,
    "k": 47,
  })
  let source = emit(op, plan(op, c550()))
  assert_true(source.contains("r = tl.program_id(0) * BM"))
  let meta = compile({ "kind": "matmul", "dtype": "bf16" })
  assert_true(meta.stringify().contains("max_addressed_element"))
}

///|
test "misplaced hints and malformed target objects are reported" {
  assert_true(
    process("{\"kind\":\"row_sum\",\"num_stages\":3}").contains(
      "hints currently apply",
    ),
  )
  assert_true(
    process("{\"kind\":\"row_sum\",\"device\":\"c550\"}").contains(
      "capability object",
    ),
  )
}

///|
test "large dense default uses verified reuse tile; grouped default remains independent" {
  let dense = plan(
    operator({
      "kind": "matmul",
      "dtype": "bf16",
      "m": 2048,
      "n": 2048,
      "k": 2048,
    }),
    c550(),
  )
  assert_eq(dense.block_m, 64)
  assert_eq(dense.block_n, 128)
  let grouped = plan(
    operator({
      "kind": "grouped_matmul",
      "dtype": "bf16",
      "m": 2048,
      "n": 2048,
      "k": 2048,
    }),
    c550(),
  )
  assert_eq(grouped.block_m, 32)
  assert_eq(grouped.block_n, 64)
}

///|
test "work estimates use FLOPs and logical byte units consistently" {
  let matrix = operator({
    "kind": "matmul",
    "dtype": "bf16",
    "m": 2048,
    "n": 2048,
    "k": 2048,
  })
  let work = workload(matrix)
  assert_eq(work.matrix_flops, 17179869184.0)
  assert_eq(work.logical_bytes_min, 25165824.0)
  assert_eq(lower_bound_us(matrix, 100.0, 10.0), 1717.9869184)
  let copy = operator({ "kind": "transpose", "dtype": "f32", "m": 2, "n": 3 })
  assert_eq(workload(copy).logical_bytes_min, 48.0)
}

///|
test "ragged workload estimates acknowledge unknown active groups" {
  let grouped = operator({
    "kind": "grouped_matmul",
    "dtype": "bf16",
    "m": 3,
    "n": 4,
    "k": 2,
    "groups": 8,
  })
  let work = workload(grouped)
  assert_eq(work.matrix_flops, 48.0)
  assert_eq(work.logical_bytes_min, 88.0)
  assert_eq(work.logical_bytes_max, 156.0)
  let empty = operator({
    "kind": "grouped_matmul",
    "m": 0,
    "n": 4,
    "k": 2,
    "groups": 8,
  })
  assert_eq(workload(empty).logical_bytes_max, 0.0)
}
