///|
fn fake_scales() -> Scales {
  {
    read: 1200.0,
    write: 1100.0,
    copy: 1000.0,
    fp16: 200.0,
    bf16: 100.0,
    vector: 10.0,
    nominal: {
      "f16": 250.0e12,
      "bf16": 200.0e12,
      "f32": 20.0e12,
      "HBM_Bps": 2.0e12,
    },
    eager_floor: 10.0,
    tiny_copy: 11.0,
    bandwidth_rows: [],
    math_rows: [],
    large: @json.null,
  }
}

///|
test "two nonempty groups count two weight sets and all offset entries" {
  let op = @mx.decode_operator({
    "kind": "grouped_swiglu",
    "dtype": "bf16",
    "m": 5,
    "n": 3,
    "k": 7,
    "groups": 4,
    "block_m": 16,
    "block_n": 16,
    "block_k": 16,
  })
  let w = compute_work(op, [0, 2, 0, 3])
  assert_eq(w.active_groups, 2)
  assert_eq(w.active_tiles, 2)
  assert_eq(w.offsets, [0, 0, 2, 2, 5])
  assert_eq(w.matrix, 4.0 * 5.0 * 3.0 * 7.0)
  assert_eq(w.aux, 75.0)
  assert_eq(w.sfu, 15.0)
  assert_eq(w.bytes, 2.0 * (35.0 + 2.0 * 2.0 * 21.0 + 15.0) + 5.0 * 8.0)
  assert_eq(w.padded, 4.0 * 2.0 * 16.0 * 16.0 * 16.0)
  let s = fake_scales()
  let r = roof(w, "bf16", s)
  assert_eq(r.compute_path, "vector")
  assert_eq(r.math_us, w.aux / s.vector / 1.0e6)
  assert_eq(r.bound, "Memory-bound")
}

///|
test "empty grouped rows never acquire artificial work from offsets or padding" {
  let op = @mx.decode_operator({
    "kind": "grouped_matmul",
    "m": 0,
    "n": 23,
    "k": 7,
    "groups": 2,
  })
  let w = compute_work(op, [0, 0])
  assert_eq(w.programs, 0)
  assert_eq(w.active_groups, 0)
  assert_eq(w.bytes, 0.0)
  assert_true(
    w.as_json() is { "padding_fraction": Null, "flops_per_byte": Null, .. },
  )
}

///|
test "offset validation precedes matrix planning" {
  let op = @mx.decode_operator({ "kind": "grouped_matmul", "m": 4, "groups": 2 })
  let invalid : Array[Json] = [
    [4],
    [0, 3],
    [-1, 5],
    [2, 3],
    [0.5, 3.5],
    [true, 4],
    @json.null,
  ]
  for lengths in invalid {
    let rejected = try {
      ignore(offsets_of(op, lengths))
      false
    } catch {
      InvalidData(_) => true
    }
    assert_true(rejected)
  }
}

///|
test "large dense math uses the matching sustained dtype without padding" {
  let spec : Json = {
    "kind": "matmul",
    "m": 2048,
    "n": 2048,
    "k": 2048,
    "dtype": "bf16",
  }
  let w = compute_work(@mx.decode_operator(spec), @json.null)
  let r = roof(w, "bf16", fake_scales())
  assert_eq(r.bound, "Compute-bound")
  assert_eq(r.compute_path, "matrix")
  assert_eq(r.ridge, 100.0)
  assert_eq(r.math_us, 171.79869184)
  assert_eq(r.nominal_math_us, r.math_us * 0.5)
  assert_eq(r.nominal_memory_us, r.memory_us * 0.5)
}

///|
test "the same expression can add operations without adding input streams" {
  let op = @mx.decode_operator({
    "kind": "map",
    "m": 1,
    "n": 8,
    "dtype": "f32",
    "expression": {
      "op": "add",
      "lhs": { "op": "silu", "arg": { "op": "x" } },
      "rhs": { "op": "square", "arg": { "op": "x" } },
    },
  })
  let work = compute_work(op, @json.null)
  assert_eq(work.aux, 56.0)
  assert_eq(work.sfu, 8.0)
  assert_eq(work.bytes, 64.0)
  let tr = compute_work(
    @mx.decode_operator({ "kind": "transpose", "m": 3, "n": 7, "dtype": "f32" }),
    @json.null,
  )
  assert_eq(tr.bytes, 168.0)
  assert_eq(roof(tr, "f32", fake_scales()).compute_path, "copy")
}

///|
test "mean reduction, a one-column sum and RMSNorm have distinct arithmetic" {
  let mean = @mx.decode_operator({
    "kind": "row_reduce",
    "m": 2,
    "n": 3,
    "dtype": "f32",
    "reduction": "mean",
    "expression": { "op": "square", "arg": { "op": "x" } },
  })
  let sum = @mx.decode_operator({
    "kind": "row_sum",
    "m": 2,
    "n": 1,
    "dtype": "f32",
  })
  let rms = @mx.decode_operator({
    "kind": "rmsnorm",
    "m": 2,
    "n": 3,
    "dtype": "bf16",
  })
  assert_eq(aux_work(mean), (12.0, 0.0))
  assert_eq(aux_work(sum), (0.0, 0.0))
  assert_eq(aux_work(rms), (26.0, 2.0))
  assert_eq(compute_work(rms, @json.null).bytes, 30.0)
}

///|
test "nominal and sustained rates are separate from physical measurements" {
  let w = compute_work(
    @mx.decode_operator({
      "kind": "map",
      "m": 1,
      "n": 1000,
      "dtype": "f32",
      "expression": { "op": "add", "lhs": { "op": "x" }, "rhs": { "op": "y" } },
    }),
    @json.null,
  )
  let s = fake_scales()
  let r = roof(w, "f32", s)
  let observed : Json = {
    "task_us": 2,
    "eta_compute": 0.00005,
    "eta_bandwidth_copy": 0.006,
    "eta_bandwidth_paper": 0.003,
    "eta_compute_paper": 0.000025,
    "eta_roof_reference": 0.006,
    "effective_GBps": 6,
    "effective_GFLOPs": 0.5,
  }
  let m = rates(w, r, s, 2.0, 23.0, observed)
  assert_true(
    m
    is {
      "profiled_host_us": 23,
      "task_us": 2,
      "host_minus_task_us": 21,
      "task_over_eager_floor": 0.2,
      "host_over_eager_floor": 2.3,
      "hbm_bytes": Null,
      "physical_bandwidth_GBps": Null,
      "core_max_over_mean": Null,
      "pipe_utilization": Null,
      ..
    },
  )
}
