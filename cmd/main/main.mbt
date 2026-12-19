///|
fn main {
  let args = @env.args()
  let n = args.length()
  if n >= 3 && args[n - 3] == "--analyze" {
    println(@compiler.process(args[n - 2], profile=args[n - 1]))
  } else if n >= 2 && args[n - 2] == "--replay" {
    println(@compiler.process(args[n - 1], replay_timings=true))
  } else {
    println(@compiler.process(args.last().unwrap_or("")))
  }
}
