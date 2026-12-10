///|
extern "js" fn input() -> String =
  #| () => globalThis.__moonmetaxInput || "{}"

///|
fn main {
  println(@compiler.process(input()))
}
