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

See the [repository](https://github.com/bzf0654-coder/moonmetax) for the Node CLI,
the optional Python runtime, examples, C550 checks and historical measurements.
Licensed under Apache-2.0. See [third-party references](https://github.com/bzf0654-coder/moonmetax/blob/main/THIRD_PARTY.md).
