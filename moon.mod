// Learn more about moon.mod configuration:
// https://docs.moonbitlang.com/en/latest/toolchain/moon/module.html
//
// To add a dependency, run this command in your terminal:
//   moon add moonbitlang/x
//
// Or manually declare it in `import`, for example:
// import {
//   "moonbitlang/x@0.4.6",
// }

name = "local/moonmetax"

version = "0.1.0"

readme = "README.md"

repository = "https://github.com/bzf0654-coder/moonmetax"

license = "Apache-2.0"

keywords = [ "compiler", "gpu", "metax", "tensor" ]

preferred_target = "js"

description = "MoonBit tensor compiler with verifiable MetaX schedules and Triton code generation"
