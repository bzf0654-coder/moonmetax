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
      if swiglu {
        invalid("use dtype-aware GPU oracle for SwiGLU projection rounding")
      }
      if x.length() != rows * op.k || y.length() != op.groups * cols * op.k {
        invalid("reference grouped input length mismatch")
      }
      if offsets.length() != op.groups + 1 ||
        offsets[0] != 0 ||
        offsets[op.groups] != rows {
        invalid("invalid grouped offset endpoints")
      }
      for e in 0..<op.groups {
        if offsets[e] > offsets[e + 1] {
          invalid("group offsets must be monotone")
        }
      }
      let out = Array::make(rows * cols, 0.0)
      for e in 0..<op.groups {
        for r in offsets[e]..<offsets[e + 1] {
          for c in 0..<cols {
            for k in 0..<op.k {
              out[r * cols + c] += x[r * op.k + k] *
                y[(e * cols + c) * op.k + k]
            }
          }
        }
      }
      out
    }
  }
}
