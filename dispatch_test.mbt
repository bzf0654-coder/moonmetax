///|
test "only explicit C500 BF16 matmul can request native MM" {
  let spec : Json = {
    "device": { "name": "metax-c500" },
    "kind": "matmul",
    "implementation": "maca_torch_mm",
    "m": 31,
    "k": 65,
    "n": 33,
  }
  let native = @moonmetax.compile(spec)
  assert_true(
    native
    is {
      "implementation": "maca_torch_mm",
      "fallback": "generated_triton",
      "schedule_scope": "fallback",
      ..
    },
  )
  assert_true(native.stringify().contains("torch.mm(a, b, out=out)"))
  assert_true(
    @moonmetax.process(spec.stringify(), profile="{}").contains("opaque"),
  )
  let default_spec : Json = {
    "kind": "matmul",
    "device": { "name": "metax-c500" },
  }
  let generated = @moonmetax.compile(default_spec)
  assert_true(generated is { "implementation": "generated_triton", .. })
  assert_false(generated.stringify().contains("torch.mm"))
  let invalid : Array[Json] = [
    { "kind": "matmul", "implementation": "maca_torch_mm" },
    { "kind": "matmul", "implementation": "unknown" },
    {
      "kind": "matmul",
      "implementation": "maca_torch_mm",
      "dtype": "f16",
      "device": { "name": "metax-c500" },
    },
    {
      "kind": "grouped_matmul",
      "implementation": "maca_torch_mm",
      "device": { "name": "metax-c500" },
    },
  ]
  for value in invalid {
    assert_true(
      @moonmetax.process(value.stringify()).contains("invalid_contract"),
    )
  }
}

///|
test "C500 is explicit and does not redirect default C550 artifacts" {
  let spec : Json = {
    "kind": "matmul",
    "m": 2048,
    "n": 2048,
    "k": 2048,
    "device": { "name": "metax-c500" },
  }
  let manifest = @moonmetax.compile(spec)
  assert_true(
    manifest
    is {
      "target": "metax-c500",
      "warp_size": 64,
      "compute_units": 104,
      "device_validation": "pending",
      ..
    },
  )
  let original = @moonmetax.compile({ "kind": "matmul" })
  assert_true(original is { "target": "metax-c550", .. })
  let op = @moonmetax.decode_operator(spec)
  let p = @moonmetax.matrix_plan(op, @moonmetax.c500(), [])
  assert_eq(p.matrix_flops, 17179869184.0)
  let disabled : Json = {
    "kind": "matmul",
    "device": { "name": "metax-c500", "matrix_bf16": false },
  }
  assert_true(
    @moonmetax.process(disabled.stringify()).contains("does not support"),
  )
  let fake : Json = { "kind": "matmul", "device": { "name": "metax-c5000" } }
  assert_true(@moonmetax.process(fake.stringify()).contains("unknown target"))
}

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

///|
test "C500 paired packing declares scratch and keeps provider costs opaque" {
  let spec : Json = {
    "device": { "name": "metax-c500" },
    "kind": "matmul",
    "m": 129,
    "k": 47,
    "n": 73,
    "implementation": "maca_pack_mm",
  }
  let result = @moonmetax.compile(spec)
  assert_true(
    result
    is {
      "pack": { "workspace_bytes": 18988, "inner_stride": 2, .. },
      "fallback": "generated_triton",
      "schedule_scope": "fallback",
      ..
    },
  )
  assert_true(result.stringify().contains("def pack_pair("))
  assert_true(
    @moonmetax.process(spec.stringify(), profile="{}").contains("opaque"),
  )
  let empty = @moonmetax.compile({
    "device": { "name": "metax-c500" },
    "kind": "matmul",
    "m": 0,
    "implementation": "maca_pack_mm",
  })
  assert_true(empty is { "pack": { "workspace_bytes": 0, .. }, .. })
}

///|
test "two-stage panel keeps workspace and original matrix traffic separate" {
  let spec : Json = {
    "kind": "matmul",
    "device": { "name": "metax-c500" },
    "implementation": "maca_pack_mma",
    "m": 2048,
    "n": 2048,
    "k": 2048,
  }
  let result = @moonmetax.compile(spec)
  assert_true(
    result
    is {
      "pack": { "workspace_bytes": 16777216, "inner_stride": 2, .. },
      "native": { "enabled": true, "grid": [8, 13], "workspace_bytes": 0, .. },
      "routes": { "both_step2": ["maca_pack_mma", "maca_pack_mm"], .. },
      ..
    },
  )
  let model = @moonmetax.analyze(spec, {
    "bandwidth_gbs": 1500,
    "matrix_tflops": 220,
  })
  assert_true(
    model
    is {
      "active_tiles": 104,
      "min_bytes": 25165824,
      "both_step2": {
        "launches": 2,
        "workspace_bytes": 16777216,
        "pack_logical_bytes": 33554432,
        "combined_logical_bytes": 58720256,
        ..
      },
      ..
    },
  )
}

///|
test "packed panel empty shape has no stages or scratch, incomplete shape uses the library" {
  let device : Json = { "name": "metax-c500" }
  let empty : Json = {
    "kind": "matmul",
    "device": device,
    "implementation": "maca_pack_mma",
    "m": 0,
    "n": 256,
    "k": 64,
  }
  let profile : Json = { "matrix_tflops": 200, "bandwidth_gbs": 1400 }
  let model = @moonmetax.analyze(empty, profile)
  assert_true(
    model
    is {
      "min_bytes": 0,
      "both_step2": {
        "launches": 0,
        "workspace_bytes": 0,
        "combined_logical_bytes": 0,
        ..
      },
      ..
    },
  )
  let odd : Json = {
    "kind": "matmul",
    "device": device,
    "implementation": "maca_pack_mma",
    "m": 129,
    "n": 73,
    "k": 47,
  }
  let result = @moonmetax.compile(odd)
  assert_true(
    result
    is {
      "native": { "enabled": false, .. },
      "pack": { "workspace_bytes": 18988, .. },
      ..
    },
  )
  assert_true(result.stringify().contains("def pack_pair("))
  assert_true(
    @moonmetax.process(odd.stringify(), profile=profile.stringify()).contains(
      "opaque",
    ),
  )
}

///|
test "three pages change publications without changing matrix work" {
  for pipeline in ["triple", "triple_prefetch"] {
    let spec : Json = {
      "kind": "matmul",
      "device": { "name": "metax-c500", "shared_bytes": 61440 },
      "implementation": "maca_mma",
      "panel_pipeline": pipeline,
      "m": 2048,
      "n": 2048,
      "k": 2048,
    }
    let build = @moonmetax.compile(spec)
    assert_true(
      build
      is {
        "native": {
          "enabled": true,
          "grid": [8, 13],
          "schedule": { "shared_estimate_bytes": 61440, "num_stages": 3, .. },
          ..
        },
        "device_validation": "pending",
        ..
      },
    )
    let report = @moonmetax.analyze(spec, {
      "bandwidth_gbs": 1500,
      "matrix_tflops": 220,
    })
    assert_true(
      report
      is {
        "min_bytes": 25165824,
        "active_tiles": 104,
        "panel_traffic": {
          "shared_pages": 3,
          "page_stride_bytes": 20480,
          "steps_per_block": 32,
          "publications_per_block": 21,
          "total_publications": 2184,
          "mma_per_wave": 2560,
          "wave_mma_instructions": 2129920,
          "a_load_bytes": 68157440,
          "b_load_bytes": 109051904,
          "output_store_bytes": 8388608,
          "shared_store_bytes": 68157440,
          "shared_load_bytes": 545259520,
          "measured": false,
          ..
        },
        ..
      },
    )
  }
}

///|
test "transposed loads use complete tiles or masked tails and keep explicit hints" {
  let result = @moonmetax.compile({
    "device": { "name": "metax-c500" },
    "kind": "matmul",
    "m": 768,
    "n": 513,
    "scheduling": "step2",
  })
  assert_true(
    result
    is {
      "schedule": { "block_m": 128, "block_n": 128, "num_warps": 8, .. },
      ..
    },
  )
  assert_true(result.stringify().contains("elif SA1 == 2 and SB1 == 2"))
  assert_false(result.stringify().contains("torch.mm"))
  let hinted = @moonmetax.compile({
    "device": { "name": "metax-c500" },
    "kind": "matmul",
    "m": 768,
    "n": 513,
    "scheduling": "step2",
    "block_m": 64,
    "num_warps": 4,
  })
  assert_true(
    hinted is { "schedule": { "block_m": 64, "num_warps": 4, .. }, .. },
  )
}

///|
test "restrict paired pack and step2 to C500 BF16 dense matmul" {
  let invalid : Array[Json] = [
    { "kind": "matmul", "implementation": "maca_pack_mm" },
    { "kind": "matmul", "scheduling": "step2" },
    {
      "kind": "matmul",
      "device": { "name": "metax-c500" },
      "dtype": "f16",
      "implementation": "maca_pack_mm",
    },
    {
      "kind": "matmul",
      "device": { "name": "metax-c500" },
      "dtype": "f16",
      "scheduling": "step2",
    },
    {
      "kind": "grouped_matmul",
      "device": { "name": "metax-c500" },
      "implementation": "maca_pack_mm",
    },
    { "kind": "map", "device": { "name": "metax-c500" }, "scheduling": "step2" },
  ]
  for value in invalid {
    assert_true(
      @moonmetax.process(value.stringify()).contains("invalid_contract"),
    )
  }
}
