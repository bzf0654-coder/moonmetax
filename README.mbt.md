# MoonMetaX

Compile tensor contracts to Triton source and inspect MetaX C550 schedules
in pure MoonBit. The library needs no GPU, Python interpreter or third-party
Mooncakes packages. Device execution is a separate step.

Run `moon add bzf0654-coder/moonmetax` and add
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

See the [repository](https://github.com/bzf0654-coder/moonmetax) for the Node CLI,
the optional Python runtime, examples, C550 checks and historical measurements.
Licensed under Apache-2.0. See [third-party references](https://github.com/bzf0654-coder/moonmetax/blob/main/THIRD_PARTY.md).
