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

///|
test "native panel schedule covers every tile once including a partial band" {
  for rows in [1, 159, 160, 161, 481, 799, 800, 809, 1000, 2048] {
    for cols in [256, 512, 2048, 3840] {
      let op = operator({ "kind": "matmul", "m": rows, "n": cols, "k": 192 })
      assert_true(panel_eligible(op, c500()))
      let p = matrix_layout(op, c500(), panel_schedule(), [], 8)
      let visited = Array::make(p.active_tiles, false)
      let mut area = 0
      for i in 0..<p.active_tiles {
        let t = p.tile(i).unwrap()
        let j = t.first_row / 160 * (cols / 256) + t.first_col / 256
        assert_false(visited[j])
        visited[j] = true
        assert_eq(t.first_row % 160, 0)
        assert_eq(t.first_col % 256, 0)
        assert_eq(t.program, i)
        assert_eq(t.iteration, 0)
        area += (t.end_row - t.first_row) * (t.end_col - t.first_col)
      }
      assert_eq(area, rows * cols)
      assert_true(p.tile(p.active_tiles) is None)
    }
  }
}

///|
test "native panel eligibility rejects unsupported geometry and capabilities" {
  let op = operator({ "kind": "matmul", "m": 321, "n": 512, "k": 64 })
  assert_false(panel_eligible(op, c550()))
  let d = c500()
  assert_true(panel_eligible(op, { ..d, max_block_elements: 40960, }))
  assert_false(panel_eligible(op, { ..d, max_block_elements: 40959, }))
  assert_false(panel_eligible(op, { ..d, shared_bytes: 65535, }))
  assert_false(panel_eligible({ ..op, m: 0, }, d))
  assert_false(panel_eligible({ ..op, n: 4096, }, d))
  assert_false(panel_eligible({ ..op, n: 255, }, d))
  assert_false(panel_eligible({ ..op, k: 96, }, d))
  assert_false(panel_eligible({ ..op, dtype: F16, }, d))
  assert_false(panel_eligible({ ..op, kind: Transpose, }, d))
}

///|
test "paired triple buffers fit at exactly 60 KiB and keep the same CTA" {
  let op = operator({ "kind": "matmul", "m": 161, "n": 512, "k": 448 })
  let d = c500()
  for pipeline in [TripleBuffer, TriplePrefetch] {
    assert_false(panel_eligible(op, { ..d, shared_bytes: 61439, }, pipeline~))
    assert_true(panel_eligible(op, { ..d, shared_bytes: 61440, }, pipeline~))
    assert_false(panel_eligible({ ..op, k: 449, }, d, pipeline~))
    let s = panel_schedule(pipeline~)
    assert_eq(s.stages, 3)
    assert_eq(s.warps, 8)
    assert_eq(s.shared_estimate, 61440)
  }
}

///|
test "publication count agrees with one and two page phase search" {
  // One page can follow either group size. Two pages can only follow one.
  let one = Array::make(4097, 9999)
  let two = Array::make(4097, 9999)
  fn least(i : Int32) -> Int32 {
    if one[i] < two[i] {
      one[i]
    } else {
      two[i]
    }
  }
  one[0] = 0
  two[0] = 0
  for n in 1..<4097 {
    one[n] = 1 + least(n - 1)
    if n >= 2 {
      two[n] = 1 + one[n - 2]
    }
    assert_eq(panel_publications(n, true), least(n))
    assert_eq(panel_publications(n, false), n)
  }
}

///|
test "every A value gets one producer and every wave consumes both halves" {
  for use_xor in [false, true] {
    let written = Array::make(2560, -1)
    for t in 0..<512 {
      for j in 0..<5 {
        let slot = panel_store_slot(t, j, use_xor)
        assert_true(slot >= 0 && slot < 2560)
        assert_eq(written[slot], -1)
        let row = if j == 4 { 128 + t / 16 } else { j / 2 * 64 + t / 8 }
        let q = if j == 4 { t % 16 } else { 2 * (t % 8) + j % 2 }
        written[slot] = 16 * row + q
      }
    }
    for wave in 0..<8 {
      let seen = Array::make(2560, false)
      for j in 0..<20 {
        let (lo, hi) = panel_halves(use_xor, j / 5)
        assert_true(lo != hi)
        for lane in 0..<64 {
          let slot = panel_vector_slot(wave * 64 + lane, j, use_xor)
          let q = j / 5 * 4 + lane / 16
          for part in 0..<2 {
            let row = 32 * (j % 5) + 16 * part + lane % 16
            let offset = if lo == "xy" { part } else { 1 - part }
            let value = written[slot + offset]
            assert_eq(value, row * 16 + q)
            assert_false(seen[value])
            seen[value] = true
          }
        }
      }
      for ok in seen {
        assert_true(ok)
      }
    }
  }
}

///|
test "shared layout demand covers alternative bank and lane widths" {
  for banks in [32, 64] {
    for bytes in [4, 8] {
      for lanes in [8, 16, 32, 64] {
        for store in [true, false] {
          let (avg, worst) = panel_demand(true, store, banks, bytes, lanes)
          assert_eq(avg, 1.0)
          assert_eq(worst, 1.0)
        }
      }
    }
  }
  let (avg, worst) = panel_demand(false, true, 64, 8, 64)
  assert_eq(avg, 3.6)
  assert_eq(worst, 4.0)
}
