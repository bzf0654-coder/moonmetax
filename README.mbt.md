# MoonMetaX

Compile tensor contracts to Triton or native C500 BF16 panels. Inspect
C500 and C550 schedules and compare device measurements in pure MoonBit. The library needs no GPU, Python interpreter or third-party
Mooncakes packages. Device execution is a separate step.

Run `moon add bzf0654-coder/moonmetax@0.3.0` and add
`import { "bzf0654-coder/moonmetax" @mx }` to your package's `moon.pkg`.
For example, in a consumer package you can check a row reduction on the CPU.

```moonbit nocheck
///|
test "mean square" {
  let spec : Json = {
    "kind": "row_reduce",
    "dtype": "f32",
    "m": 2,
    "n": 3,
    "reduction": "mean",
    "expression": { "op": "square", "arg": { "op": "x" } },
  }
  let op = @mx.decode_operator(spec)
  assert_eq(@mx.plan(op, @mx.c550()).block_n, 4)
  assert_eq(@mx.reference(op, [1.0, 2.0, 2.0, 0.0, 3.0, 3.0], [], []), [
    3.0, 6.0,
  ])
  assert_true(@mx.compile(spec).stringify().contains("tl.sum"))
}
```

Run `moon test` in the consumer. Use `@mx.process(raw_json)` to retain duplicate-key
checking and receive a JSON success or error envelope. The typed `compile` entry
returns the checked schedule, workload estimates, output contract and source.
The emitter targets MACA Triton. Compilation never certifies device execution.

For a variable-length fused matrix operator, pass the boundary table to
`matrix_plan`. This host-side inspection API accepts repeated offsets and
copies the table. It does not modify the device program or read device memory.

```moonbit nocheck
///|
test "ragged dispatch" {
  let op = @mx.decode_operator({
    "kind": "grouped_swiglu",
    "m": 3,
    "n": 4,
    "k": 2,
    "groups": 3,
  })
  let p = @mx.matrix_plan(op, @mx.c550(), [0, 0, 2, 3], offset_bytes=4)
  assert_eq(p.active_tiles, 2)
  assert_eq(p.tile(0).unwrap().group, 1)
  assert_eq(p.tile(1).unwrap().first_row, 2)
  assert_eq(p.matrix_flops, 96.0)
  assert_eq(p.min_bytes, 116.0)
}
```

Use `analyze(spec, profile)` with `offsets`, `offset_bytes`, `bandwidth_gbs`
and `matrix_tflops` for a logical roofline estimate. Use measured rates
for the same device and dtype. The bound excludes launch, synchronization,
nonlinear activation and traffic amplification. `replay(report)` independently
checks the paired timing legs in the repository's benchmark format.

Use an explicit device and implementation to request a C500 three-page
panel. The public interface separates the native schedule from its fallback.
The following numbers count instructions and storage in the plan. A device
run is still required to measure time and verify the generated binary.

```moonbit nocheck
///|
test "C500 three-page schedule" {
  let spec : Json = {
    "kind": "matmul",
    "dtype": "bf16",
    "m": 2048,
    "n": 2048,
    "k": 2048,
    "device": { "name": "metax-c500", "shared_bytes": 61440 },
    "implementation": "maca_mma",
    "panel_pipeline": "triple",
  }
  assert_true(
    @mx.compile(spec)
    is {
      "native": { "enabled": true, "grid": [8, 13], .. },
      "device_validation": "pending",
      ..
    },
  )
  let report = @mx.analyze(spec, { "bandwidth_gbs": 1500, "matrix_tflops": 220 })
  assert_true(
    report
    is {
      "active_tiles": 104,
      "schedule": { "shared_estimate_bytes": 61440, .. },
      "panel_traffic": {
        "steps_per_block": 32,
        "publications_per_block": 21,
        "measured": false,
        ..
      },
      ..
    },
  )
}
```

For a whole operation executed as one device task, compare device durations
in microseconds to sustained GB/s and TFLOP/s from the same card and dtype.
The following samples are illustrative. Replace them and both anchors for a
real comparison. The caller supplies the samples. Keep host timing and hardware
counters separate from this calculation.

```moonbit nocheck
///|
test "distance to a sustained reference" {
  let op = @mx.decode_operator({ "kind": "matmul", "m": 64, "n": 64, "k": 64 })
  let p = @mx.matrix_plan(op, @mx.c550(), [])
  let r = p.attainment(
    [0.9, 1.2, 1.0],
    bandwidth_gbs=100.0,
    matrix_tflops=1.0,
    target_fraction=0.8,
  )
  assert_eq(r.median_us, 1.0)
  assert_eq(r.effective_tflops, 0.524288)
  assert_true((r.required_reduction_us - 0.34464).abs() < 1.0e-12)
  assert_false(r.meets_target)
}
```

See the [task analysis guide](https://github.com/bzf0654-coder/moonmetax/blob/main/docs/ATTAINMENT.md)
to reproduce the historical C500 cases and check the separate C/X/X/C windows.

See the [repository](https://github.com/bzf0654-coder/moonmetax) for the Node CLI,
the optional Python runtime, examples, C500 and C550 checks and historical measurements.
Licensed under Apache-2.0. See [third-party references](https://github.com/bzf0654-coder/moonmetax/blob/main/THIRD_PARTY.md).
