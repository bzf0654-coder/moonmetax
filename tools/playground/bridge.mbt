///|
/// The page calls the library's public protocol without the GPU executor.
#export_name("compileSpec")
pub fn compile_spec(spec : String) -> String {
  @mx.process(spec)
}

///|
#export_name("analyzeSpec")
pub fn analyze_spec(spec : String, profile : String) -> String {
  @mx.process(spec, profile~)
}

///|
#export_name("replayCalls")
pub fn replay_calls(input : String) -> String {
  @mx.process(input, replay_timings=true)
}

///|
/// Real BF16 CPU reference from the public demo, with a variable input.
#export_name("groupedReference")
pub fn grouped_reference(scale : Double) -> String {
  let spec : Json = {
    "kind": "grouped_swiglu",
    "dtype": "bf16",
    "m": 2,
    "n": 1,
    "k": 2,
    "groups": 3,
    "scheduling": "persistent",
  }
  let op = try! @mx.decode_operator(spec)
  let x = [scale, 1.0, 1.0, 1.0]
  let w = [1.0, 0.0, 1.0, 0.0, 32.0, 2.0, 99.0, 0.0, -1.0, 0.0, 2.0, 0.0]
  @json.to_json(try! @mx.reference(op, x, w, [0, 1, 1, 2])).stringify()
}
