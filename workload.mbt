///|
/// Logical work for a supported operator. Byte ranges describe the minimum
/// distinct tensor data used by the math, before cache and tile rereads.
pub(all) struct Workload {
  matrix_flops : Double
  logical_bytes_min : Double
  logical_bytes_max : Double
  output_bytes : Double
}

///|
fn uses_x(expr : Expr) -> Bool {
  match expr {
    X => true
    Add(a, b) | Mul(a, b) => uses_x(a) || uses_x(b)
    Square(a) | Silu(a) => uses_x(a)
    _ => false
  }
}

///|
pub fn workload(op : Operator) -> Workload {
  let m = op.m.to_double()
  let n = op.n.to_double()
  let k = op.k.to_double()
  let element_bytes = if op.dtype == F32 { 4.0 } else { 2.0 }
  let elements = m * n
  let output = match op.kind {
    RowReduce(_, ..) => m * element_bytes
    _ => elements * element_bytes
  }
  if m == 0.0 {
    return {
      matrix_flops: 0.0,
      logical_bytes_min: 0.0,
      logical_bytes_max: 0.0,
      output_bytes: 0.0,
    }
  }
  let (flops, lower, upper) = match op.kind {
    Map(expr) => {
      let inputs = (if uses_x(expr) { 1.0 } else { 0.0 }) +
        (if uses_y(expr) { 1.0 } else { 0.0 })
      let bytes = elements * inputs * element_bytes + output
      (0.0, bytes, bytes)
    }
    Transpose => (0.0, output * 2.0, output * 2.0)
    RowReduce(expr, ..) => {
      let bytes = (if uses_x(expr) { elements * element_bytes } else { 0.0 }) +
        output
      (0.0, bytes, bytes)
    }
    RMSNorm(..) => {
      let bytes = (elements + n) * element_bytes + output
      (0.0, bytes, bytes)
    }
    Matmul => {
      let bytes = (m * k + k * n) * element_bytes + output
      (2.0 * m * n * k, bytes, bytes)
    }
    GroupedMatmul(swiglu~) => {
      let projections = if swiglu { 2.0 } else { 1.0 }
      let active_groups_max = if op.m < op.groups {
        m
      } else {
        op.groups.to_double()
      }
      let weight_bytes = projections * n * k * element_bytes
      let common = m * k * element_bytes + output
      // Offset storage can be int32 or int64; retain that uncertainty.
      let offset_count = op.groups.to_double() + 1.0
      (
        2.0 * projections * m * n * k,
        common + weight_bytes + offset_count * 4.0,
        common + active_groups_max * weight_bytes + offset_count * 8.0,
      )
    }
  }
  {
    matrix_flops: flops,
    logical_bytes_min: lower,
    logical_bytes_max: upper,
    output_bytes: output,
  }
}

///|
/// An optimistic lower bound using caller-supplied, matched sustained rates.
/// It excludes launch, synchronization, SFU and compulsory layout overhead.
pub fn lower_bound_us(
  op : Operator,
  bandwidth_gbs : Double,
  matrix_tflops : Double,
) -> Double raise CompileError {
  let _ = plan(op, c550())
  check_rates(bandwidth_gbs, matrix_tflops)
  let work = workload(op)
  let transfer = work.logical_bytes_min / (bandwidth_gbs * 1000.0)
  let compute = work.matrix_flops / (matrix_tflops * 1000000.0)
  if transfer > compute {
    transfer
  } else {
    compute
  }
}

///|
fn check_rates(bw : Double, rate : Double) -> Unit raise CompileError {
  if !bw.is_finite() || !rate.is_finite() || bw <= 0.0 || rate <= 0.0 {
    invalid("sustained bandwidth and matrix rates must be finite and positive")
  }
}
