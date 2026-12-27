///|
test "a single flattened tensor can be returned without inventing arithmetic" {
  let tensor : Json = {
    "name": "x",
    "type": { "kind": "tensor", "dtype": "float32", "shape": ["6"] },
  }
  let spec : Json = {
    "m": 2,
    "n": 3,
    "dtype": "f32",
    "inputs": [tensor],
    "outputs": [tensor],
    "blocks": [{ "operations": [] }],
  }
  let response = @json.parse(inspect_program(spec.stringify(), "ssa")[:])
  assert_true(
    response
    is {
      "ok": true,
      "operator": { "expression": { "op": "x", .. }, .. },
      "artifact": { "contract": { "requires_y": false, .. }, .. },
      "preview": { "output": [1, 2, 3, 4, 5, 6], .. },
      ..
    },
  )
  let base = spec.stringify()
  for
    (old, replacement, cause) in [
      (
        "\"outputs\":[{\"name\":\"x\"", "\"outputs\":[{\"name\":\"y\"", "undefined",
      ),
      ("\"shape\":[\"6\"]", "\"shape\":[\"5\"]", "shape"),
      ("\"operations\":[]", "\"unexpected\":[]", "unexpected"),
      ("\"n\":3", "\"n\":0", "$.n"),
      ("\"m\":2", "\"m\":0.5", "$.m"),
      ("\"m\":2,\"n\":3", "\"m\":16777216,\"n\":128", "indexing limit"),
      ("\"blocks\":[{\"operations\":[]}]", "\"blocks\":[]", "one SSA block"),
    ] {
    let altered = base.replace_all(old~, new=replacement)
    assert_false(altered == base)
    let failure = inspect_program(altered, "ssa")
    assert_true(
      failure.contains(cause) && failure.contains("invalid_source"),
      msg=failure,
    )
  }
}

///|
test "validate scalar operations and the depth boundary independently of tree size" {
  let src = sample_ssa()
  for
    (old, replacement, cause) in [
      ("\"a\",\"b\"", "\"bias\",\"bias\"", "at least one tensor"),
      ("\"a\",\"b\"", "\"a\"", "exactly two"),
      ("\"value\":0.5", "\"value\":3.5e38", "finite FP32"),
      ("\"kind\":\"scalar\"", "\"kind\":\"pointer\"", "must be scalar"),
      (
        "\"outputs\":[{\"name\":\"out\"", "\"outputs\":[{\"name\":\"bias\"", "scalar output",
      ),
      (
        "\"inputs\":[{\"name\":\"a\"", "\"inputs\":[{\"name\":\"b\"", "duplicate definition",
      ),
      ("\"operands\":[]", "\"operands\":null", "expected array"),
    ] {
    let altered = src.replace_all(old~, new=replacement)
    let failure = inspect_program(altered, "ssa")
    assert_true(
      failure.contains(cause) && failure.contains("invalid_source"),
      msg=failure,
    )
  }
  let table : Map[String, Definition] = Map([])
  table["0"] = literal({ "op": "x" }, false)
  for i in 0..<17 {
    let step : Json = {
      "opcode": "arith.add",
      "operands": [i.to_string(), "0"],
      "results": [
        {
          "name": (i + 1).to_string(),
          "type": { "kind": "tensor", "dtype": "f32", "shape": ["1"] },
        },
      ],
    }
    let ok = try {
      lower_step(step, "step\{i}", 1, 1, table)
      true
    } catch {
      BadSource(message) if message.contains("16 levels") => false
      e => raise e
    }
    assert_eq(ok, i < 16)
  }
  assert_eq(table["16"].nodes, 33)
  assert_false(table.contains("17"))
}

///|
test "misspelled keys cannot silently select the default schedule or expression" {
  for
    (src, path) in [
      ("{\"kind\":\"row_reduce\",\"reducton\":\"mean\"}", "$.reducton"),
      (
        "{\"kind\":\"matmul\",\"device\":{\"compute_unit\":32}}", "$.device.compute_unit",
      ),
      (
        "{\"kind\":\"map\",\"expression\":{\"op\":\"add\",\"lhs\":{\"op\":\"y\"},\"rhs\":{\"op\":\"constant\",\"val\":3}}}",
        "$.expression.rhs.val",
      ),
      (
        "{\"kind\":\"map\",\"expression\":{\"op\":\"x\",\"value\":5}}", "$.expression.value",
      ),
    ] {
    let outcome = inspect_program(src, "operator")
    assert_true(
      outcome.contains("invalid_source") && outcome.contains(path),
      msg=outcome,
    )
  }
  let unsupported = inspect_program(
    "{\"kind\":\"map\",\"expression\":{\"op\":\"unknown\"}}", "operator",
  )
  assert_true(unsupported.contains("invalid_contract"))
}

///|
test "reference previews transpose all elements and restrict allocations" {
  let src = "{\"kind\":\"transpose\",\"dtype\":\"f32\",\"m\":2,\"n\":3}"
  let response = @json.parse(inspect_program(src, "operator")[:])
  assert_true(
    response
    is { "ok": true, "preview": { "output": [1, 4, 2, 5, 3, 6], .. }, .. },
  )
  let rms = "{\"kind\":\"rmsnorm\",\"dtype\":\"f32\",\"m\":8,\"n\":8}"
  let normalized = @json.parse(inspect_program(rms, "operator")[:])
  assert_true(
    normalized
    is { "ok": true, "preview": { "y": [1, 1, 1, 1, 1, 1, 1, 1], .. }, .. },
  )
  let larger = rms.replace_all(old="\"m\":8", new="\"m\":9")
  assert_true(
    @json.parse(inspect_program(larger, "operator")[:])
    is { "ok": true, "preview": Null, .. },
  )
}

///|
test "public bridge keeps the CPU reference, profile and replay paths distinct" {
  assert_eq(grouped_reference(1.0), "[0.73046875,-0.5390625]")
  let op = "{\"kind\":\"row_sum\",\"dtype\":\"f32\",\"m\":2,\"n\":3}"
  assert_true(
    @json.parse(compile_spec(op)[:]) is { "ok": true, "kind": "row_sum", .. },
  )
  for raw in [analyze_spec(op, "{"), replay_calls("{")] {
    assert_true(
      @json.parse(raw[:])
      is { "ok": false, "error": { "code": "invalid_json", .. }, .. },
    )
  }
}
