///|
test "portable SSA is lowered before reaching the compiler" {
  let result = @json.parse(inspect_program(sample_ssa(), "ssa")[:])
  assert_true(
    result
    is {
      "ok": true,
      "operator": {
        "expression": {
          "op": "add",
          "lhs": {
            "op": "mul",
            "lhs": { "op": "x", .. },
            "rhs": { "op": "y", .. },
            ..
          },
          "rhs": { "op": "constant", "value": 0.5, .. },
          ..
        },
        ..
      },
      "artifact": {
        "device_validation": "pending",
        "contract": { "requires_y": true, .. },
        ..
      },
      "preview": { "output": [6.5, 10.5, 12.5, 12.5, 10.5, 6.5], .. },
      ..
    },
  )
}

///|
test "type and dataflow errors identify the offending SSA operation" {
  let raw = sample_ssa()
  for
    (old, replacement, cause) in [
      ("arith.add", "mem.atomic_add", "operations[2].opcode"),
      (
        "\"product\",\"bias\"", "\"unknown\",\"bias\"", "operations[2].operands[0]",
      ),
      ("\"name\":\"product\"", "\"name\":\"a\"", "duplicate definition"),
      ("\"shape\":[\"2\",\"3\"]", "\"shape\":[\"3\",\"2\"]", "shape"),
      ("\"value\":0.5", "\"value\":true", "finite FP32"),
      ("\"attrs\":", "\"regions\":[{}],\"attrs\":", "control flow"),
      ("\"dtype\":\"f32\"", "\"dtype\":\"bf16\"", "requires f32"),
    ] {
    let changed = raw.replace_all(old~, new=replacement)
    assert_false(changed == raw)
    let response = inspect_program(changed, "ssa")
    assert_true(
      response.contains("invalid_source") && response.contains(cause),
      msg=response,
    )
  }
}

///|
test "repeated operands cannot expand without bound" {
  let table : Map[String, Definition] = Map([])
  table["0"] = literal({ "op": "x" }, false)
  let step = fn(i : Int32) -> Json {
    {
      "opcode": "arith.mul",
      "operands": [i.to_string(), i.to_string()],
      "results": [
        {
          "name": (i + 1).to_string(),
          "type": { "kind": "tensor", "dtype": "float32", "shape": ["6"] },
        },
      ],
    }
  }
  for i in 0..<7 {
    lower_step(step(i), "step\{i}", 2, 3, table)
  }
  assert_eq(table["7"].nodes, 255)
  let rejected = try {
    lower_step(step(7), "step7", 2, 3, table)
    false
  } catch {
    BadSource(message) => message.contains("255")
  }
  assert_true(rejected)
  assert_false(table.contains("8"))
}

///|
test "direct operator inputs use the same compiler and bounded reference" {
  let mean =
    #|{"kind":"row_reduce","dtype":"f32","m":2,"n":3,"reduction":"mean"}
  let r = @json.parse(inspect_program(mean, "operator")[:])
  assert_true(r is { "ok": true, "preview": { "output": [2, 5], .. }, .. })
  let large =
    #|{"kind":"row_reduce","dtype":"f32","m":1024,"n":1024}
  assert_true(
    @json.parse(inspect_program(large, "operator")[:])
    is { "ok": true, "preview": Null, .. },
  )
  let wrong =
    #|{"kind":"matmul","device":{"name":"metax-c550"},"implementation":"maca_mma"}
  assert_true(inspect_program(wrong, "operator").contains("invalid_contract"))
}

///|
test "the editor preserves duplicate keys and enforces explicit bounds" {
  assert_true(
    inspect_program("{\"m\":1,\"m\":2}", "operator").contains("invalid_json"),
  )
  assert_true(inspect_program("{}", "unknown").contains("invalid_source"))
  assert_true(
    inspect_program("[".repeat(33), "operator").contains("input_limit"),
  )
  assert_true(
    inspect_program(" ".repeat(32769), "operator").contains("input_limit"),
  )
  assert_true(within_depth("{\"s\":\"\\\"[[[[\"}", 1))
}
