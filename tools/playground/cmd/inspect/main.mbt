///|
/// Return the complete operator, compiler output and CPU sample as JSON.
fn main {
  let args = @env.args()
  let n = args.length()
  let count = n - host_args
  let response = if count == 1 && args[n - 1] == "--example" {
    @demo.inspect_program(@demo.sample_ssa(), "ssa")
  } else if count == 2 && (args[n - 2] == "operator" || args[n - 2] == "ssa") {
    @demo.inspect_program(args[n - 1], args[n - 2])
  } else {
    println(
      "Usage: moon run cmd/inspect --target wasm-gc -- [--example | operator JSON | ssa JSON]",
    )
    @env.exit(2)
  }
  println(response)
  if !(try! (@json.parse(response[:]) is { "ok": true, .. })) {
    @env.exit(1)
  }
}

///|
/// Node supplies the interpreter and the script. Moonrun supplies one path.
#cfg(target="js")
let host_args : Int32 = 2

///|
#cfg(not(target="js"))
let host_args : Int32 = 1
