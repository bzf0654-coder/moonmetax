///|
fn eval_expr(expr : Expr, x : Double, y : Double) -> Double {
  match expr {
    X => x
    Y => y
    Constant(c) => c
    Add(a, b) => eval_expr(a, x, y) + eval_expr(b, x, y)
    Mul(a, b) => eval_expr(a, x, y) * eval_expr(b, x, y)
    Square(a) => {
      let v = eval_expr(a, x, y)
      v * v
    }
    Silu(a) => {
      let v = eval_expr(a, x, y)
      v / (1.0 + @math.exp(-v))
    }
  }
}

///|
/// Round a binary64 value to a binary floating format using nearest-even.
/// Even for subnormals the scaled significand fits in a signed Int32.
fn round_to_dtype(value : Double, dtype : DType) -> Double {
  if !value.is_finite() || value == 0.0 {
    return value
  }
  let (bits, high) = match dtype {
    BF16 => (7, 127)
    F16 => (10, 15)
    F32 => (23, 127)
  }
  let mag = value.abs()
  let exponent = (mag.reinterpret_as_int64() >> 52).to_int() - 1023
  let low = 1 - high
  let bin = if exponent < low { low } else { exponent }
  let unit = ((bin - bits + 1023).to_int64() << 52).reinterpret_as_double()
  let scaled = mag / unit
  let lower = scaled.to_int()
  let rem = scaled - lower.to_double()
  let up = rem > 0.5 || (rem == 0.5 && (lower & 1) == 1)
  let significand = if up { lower + 1 } else { lower }
  let rounded = if bin > high || (bin == high && significand == 1 << (bits + 1)) {
    (2047L << 52).reinterpret_as_double()
  } else {
    significand.to_double() * unit
  }
  if value < 0.0 {
    -rounded
  } else {
    rounded
  }
}

///|
fn check_offsets(
  op : Operator,
  offsets : Array[Int32],
) -> Unit raise CompileError {
  if offsets.length() != op.groups + 1 ||
    offsets[0] != 0 ||
    offsets[op.groups] != op.m {
    invalid("offsets must contain groups + 1 entries from 0 to m")
  }
  for e in 0..<op.groups {
    if offsets[e] > offsets[e + 1] {
      invalid("offsets[\{e+1}] must not decrease")
    }
  }
}

///|
/// Independent scalar oracle on logical inputs. Matrix inputs are values
/// already represented in the requested dtype. The fused epilogue rounds
/// both projections independently before activation and the final store.
pub fn reference(
  op : Operator,
  x : Array[Double],
  y : Array[Double],
  offsets : Array[Int32],
) -> Array[Double] raise CompileError {
  let _ = plan(op, c550())
  let rows = op.m
  let cols = op.n
  match op.kind {
    Map(expr) => {
      if x.length() != rows * cols || (uses_y(expr) && y.length() != x.length()) {
        invalid("reference map input length mismatch")
      }
      Array::makei(x.length(), fn(i) {
        eval_expr(expr, x[i], if uses_y(expr) { y[i] } else { 0.0 })
      })
    }
    Transpose => {
      if x.length() != rows * cols {
        invalid("reference transpose input length mismatch")
      }
      Array::makei(x.length(), fn(i) { x[i % rows * cols + i / rows] })
    }
    RowReduce(expr, mean~) => {
      if x.length() != rows * cols {
        invalid("reference reduction input length mismatch")
      }
      let out = Array::make(rows, 0.0)
      for r in 0..<rows {
        let mut acc = 0.0
        for c in 0..<cols {
          acc += eval_expr(expr, x[r * cols + c], 0.0)
        }
        out[r] = if mean { acc / cols.to_double() } else { acc }
      }
      out
    }
    RMSNorm(eps~) => {
      if x.length() != rows * cols || y.length() != cols {
        invalid("reference RMSNorm input length mismatch")
      }
      let out = Array::make(x.length(), 0.0)
      for r in 0..<rows {
        let mut sum = 0.0
        for c in 0..<cols {
          let v = x[r * cols + c]
          sum += v * v
        }
        let inv = 1.0 / (sum / cols.to_double() + eps).sqrt()
        for c in 0..<cols {
          out[r * cols + c] = x[r * cols + c] * inv * y[c]
        }
      }
      out
    }
    Matmul => {
      if x.length() != rows * op.k || y.length() != op.k * cols {
        invalid("reference matmul input length mismatch")
      }
      let out = Array::make(rows * cols, 0.0)
      for r in 0..<rows {
        for c in 0..<cols {
          for k in 0..<op.k {
            out[r * cols + c] += x[r * op.k + k] * y[k * cols + c]
          }
        }
      }
      out
    }
    GroupedMatmul(swiglu~) => {
      let width = if swiglu { 2 * cols } else { cols }
      if x.length() != rows * op.k || y.length() != op.groups * width * op.k {
        invalid("reference grouped input length mismatch")
      }
      check_offsets(op, offsets)
      let out = Array::make(rows * cols, 0.0)
      for e in 0..<op.groups {
        for r in offsets[e]..<offsets[e + 1] {
          for c in 0..<cols {
            let base = (e * width + c) * op.k
            let mut acc = 0.0
            let mut up = 0.0
            for k in 0..<op.k {
              let v = x[r * op.k + k]
              acc += v * y[base + k]
              if swiglu {
                up += v * y[base + cols * op.k + k]
              }
            }
            out[r * cols + c] = if swiglu {
              let gate = round_to_dtype(round_to_dtype(acc, F32), op.dtype)
              let u = round_to_dtype(round_to_dtype(up, F32), op.dtype)
              let activated = round_to_dtype(
                gate / (1.0 + @math.exp(-gate)),
                F32,
              )
              round_to_dtype(round_to_dtype(activated * u, F32), op.dtype)
            } else {
              acc
            }
          }
        }
      }
      out
    }
  }
}
