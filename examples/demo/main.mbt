///|
/// End-to-end library usage, with neither a device nor external input files.
fn main {
  let spec : Json = {
    "name": "ragged_demo",
    "kind": "grouped_swiglu",
    "dtype": "bf16",
    "m": 2,
    "n": 1,
    "k": 2,
    "groups": 3,
    "scheduling": "persistent",
  }
  let op = try! @mx.decode_operator(spec)
  let offsets = [0, 1, 1, 2]
  let dispatch = try! @mx.matrix_plan(op, @mx.c550(), offsets)
  let x = [1.0, 1.0, 1.0, 1.0]
  let w = [1.0, 0.0, 1.0, 0.0, 32.0, 2.0, 99.0, 0.0, -1.0, 0.0, 2.0, 0.0]
  let output = try! @mx.reference(op, x, w, offsets)
  let manifest = try! @mx.compile(spec)
  let response : Json = {
    "mode": dispatch.schedule.mode,
    "active_groups": dispatch.active_groups,
    "active_tiles": dispatch.active_tiles,
    "task_bound": dispatch.task_bound,
    "last_group": dispatch.tile(dispatch.active_tiles - 1).unwrap().group,
    "min_bytes": dispatch.min_bytes,
    "matrix_flops": dispatch.matrix_flops,
    "cpu_reference": output,
    "generated_dot": manifest.stringify().contains("tl.dot("),
    "device_validation": "pending",
  }
  println(response.stringify())
}
