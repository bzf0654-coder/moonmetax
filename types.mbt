///|
#derive(Eq)
pub(all) enum DType {
  F32
  F16
  BF16
}

///|
pub extend DType with Eq::{equal, not_equal}

///|
pub(all) enum Expr {
  X
  Y
  Constant(Double)
  Add(Expr, Expr)
  Mul(Expr, Expr)
  Square(Expr)
  Silu(Expr)
}

///|
pub(all) enum Kind {
  Map(Expr)
  Transpose
  RowReduce(Expr, mean~ : Bool)
  RMSNorm(eps~ : Double)
  Matmul
  GroupedMatmul(swiglu~ : Bool)
}

///|
pub(all) struct Operator {
  name : String
  kind : Kind
  dtype : DType
  m : Int32
  n : Int32
  k : Int32
  groups : Int32
  scheduling : String
  block_m : Int32
  block_n : Int32
  block_k : Int32
  num_warps : Int32
  num_stages : Int32
}

///|
pub(all) struct Device {
  name : String
  warp_size : Int32
  compute_units : Int32
  shared_bytes : Int32
  max_block_elements : Int32
  matrix_fp16 : Bool
  matrix_bf16 : Bool
}

///|
pub(all) struct Schedule {
  block_m : Int32
  block_n : Int32
  block_k : Int32
  warps : Int32
  stages : Int32
  shared_estimate : Int32
  mode : String
  reason : String
}

///|
pub suberror CompileError {
  Invalid(String)
}

///|
fn invalid(message : String) -> Unit raise CompileError {
  raise Invalid(message)
}

///|
pub fn c550() -> Device {
  {
    name: "metax-c550",
    warp_size: 64,
    compute_units: 104,
    shared_bytes: 65536,
    max_block_elements: 32768,
    matrix_fp16: true,
    matrix_bf16: true,
  }
}

///|
/// The 512-thread native panel holds 160 * 256 FP32 accumulators.
/// This is a compiler tile limit. Hardware occupancy is checked separately.
pub fn c500() -> Device {
  { ..c550(), name: "metax-c500", max_block_elements: 40960, }
}

///|
fn dtype_name(dtype : DType) -> String {
  match dtype {
    F32 => "f32"
    F16 => "f16"
    BF16 => "bf16"
  }
}

///|
fn ceil_div(x : Int32, y : Int32) -> Int32 {
  x / y + (if x % y == 0 { 0 } else { 1 })
}

///|
fn pow2(n : Int32) -> Int32 {
  let mut result = 1
  while result < n {
    result *= 2
  }
  result
}
