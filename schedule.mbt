///|
fn uses_y(expr : Expr) -> Bool {
  match expr {
    Y => true
    Add(a, b) | Mul(a, b) => uses_y(a) || uses_y(b)
    Square(a) | Silu(a) => uses_y(a)
    _ => false
  }
}

///|
fn check_block(value : Int32, name : String) -> Unit raise CompileError {
  if value != 0 && (value < 16 || value > 256 || (value & (value - 1)) != 0) {
    invalid("\{name} must be 0 (automatic) or a power of two in [16, 256]")
  }
}

///|
fn check_expr(expr : Expr, depth : Int32) -> Unit raise CompileError {
  if depth > 16 {
    invalid("expression depth exceeds 16")
  }
  match expr {
    Add(a, b) | Mul(a, b) => {
      check_expr(a, depth + 1)
      check_expr(b, depth + 1)
    }
    Square(a) | Silu(a) => check_expr(a, depth + 1)
    Constant(v) if !v.is_finite() || v.abs() > 3.4028234663852886e38 =>
      invalid("constant outside finite FP32 range")
    _ => ()
  }
}

///|
pub fn plan(op : Operator, device : Device) -> Schedule raise CompileError {
  for
    extent in [
      op.m,
      op.n,
      op.k,
      op.groups,
      op.block_m,
      op.block_n,
      op.block_k,
      op.num_warps,
      op.num_stages,
      device.compute_units,
      device.shared_bytes,
      device.max_block_elements,
    ] {
    if extent < 0 || extent > 16777216 {
      invalid("extent or hint outside [0, 16777216]")
    }
  }
  if op.n <= 0 || op.k <= 0 {
    invalid("n and k must be positive; m may be zero")
  }
  if op.groups <= 0 {
    invalid("groups must be positive")
  }
  if device.name != "metax-c550" && device.name != "metax-c500" {
    invalid("unknown target; select metax-c500 or metax-c550")
  }
  if op.m.to_double() * op.n.to_double() > 2147483647.0 {
    invalid("output element count exceeds v1 indexing limit")
  }
  if device.warp_size != 64 {
    invalid(
      "MetaX backend requires warp_size=64; add another backend for this target",
    )
  }
  if device.compute_units < 1 ||
    device.shared_bytes < 1024 ||
    device.max_block_elements < 128 {
    invalid("invalid target resource limits")
  }
  let step2 = op.scheduling == "step2"
  if !step2 && op.scheduling != "static" && op.scheduling != "persistent" {
    invalid("scheduling must be static, step2 or persistent")
  }
  if step2 &&
    (!(op.kind is Matmul) || device.name != "metax-c500" || op.dtype != BF16) {
    invalid("step2 requires metax-c500 bf16 matmul")
  }
  if op.scheduling == "persistent" && !(op.kind is GroupedMatmul(..)) {
    invalid(
      "persistent scheduling currently supports grouped matrix operations",
    )
  }
  if !(op.kind is Matmul || op.kind is GroupedMatmul(..)) &&
    (op.num_warps != 0 || op.num_stages != 0) {
    invalid("warp and pipeline hints currently apply to matrix operations")
  }
  match op.kind {
    Map(expr) => {
      check_expr(expr, 0)
      if op.block_m != 0 || op.block_k != 0 {
        invalid("map accepts block_n only")
      }
      let block = if op.block_n == 0 { 512 } else { op.block_n }
      if block < 128 ||
        block > 8192 ||
        (block & (block - 1)) != 0 ||
        block > device.max_block_elements {
        invalid(
          "map block_n must be a power of two in [128, 8192] within target limits",
        )
      }
      {
        block_m: 1,
        block_n: block,
        block_k: 0,
        warps: 4,
        stages: 1,
        shared_estimate: 0,
        mode: "static",
        reason: "linear masked vector loads; FP32 expression and final output cast",
      }
    }
    Transpose => {
      check_block(op.block_m, "block_m")
      check_block(op.block_n, "block_n")
      if op.block_k != 0 {
        invalid("transpose has no block_k")
      }
      let bm = if op.block_m == 0 { 32 } else { op.block_m }
      let bn = if op.block_n == 0 { 32 } else { op.block_n }
      if bm * bn * 4 > device.shared_bytes ||
        bm * bn > device.max_block_elements {
        invalid("transpose tile exceeds target resources")
      }
      {
        block_m: bm,
        block_n: bn,
        block_k: 0,
        warps: 4,
        stages: 1,
        shared_estimate: bm * bn * 4,
        mode: "static",
        reason: "two-dimensional masked transpose; runtime strides preserved",
      }
    }
    RowReduce(expr, ..) => {
      check_expr(expr, 0)
      if uses_y(expr) {
        invalid(
          "row_reduce expression supports x and constants; y is undefined",
        )
      }
      row_plan(op, device)
    }
    RMSNorm(eps~) => {
      if !eps.is_finite() || eps < 1.401298464324817e-45 || eps > 1.0 {
        invalid("eps must be in (0, 1]")
      }
      row_plan(op, device)
    }
    Matmul | GroupedMatmul(..) => {
      if op.num_warps != 0 && op.num_warps != 4 && op.num_warps != 8 {
        invalid("matrix num_warps must be 4 or 8")
      }
      if op.num_stages > 4 {
        invalid("num_stages must be in [1, 4] or 0 for automatic")
      }
      check_block(op.block_m, "block_m")
      check_block(op.block_n, "block_n")
      check_block(op.block_k, "block_k")
      let weight_sets = match op.kind {
        GroupedMatmul(swiglu~) => op.groups * (if swiglu { 2 } else { 1 })
        _ => 1
      }
      if op.m.to_double() * op.k.to_double() > 2147483647.0 ||
        weight_sets.to_double() * op.n.to_double() * op.k.to_double() >
        2147483647.0 {
        invalid("matrix input element count exceeds v1 indexing limit")
      }
      if op.dtype == F32 {
        invalid("matrix v1 supports f16 or bf16 inputs with FP32 accumulation")
      }
      if (op.dtype == BF16 && !device.matrix_bf16) ||
        (op.dtype == F16 && !device.matrix_fp16) {
        invalid("target capability does not support requested matrix dtype")
      }
      let large_dense = op.kind is Matmul && op.m >= 512 && op.n >= 512
      let bm = if op.block_m == 0 {
        if large_dense && step2 {
          128
        } else if large_dense {
          64
        } else {
          32
        }
      } else {
        op.block_m
      }
      let bn = if op.block_n == 0 {
        if large_dense {
          128
        } else {
          64
        }
      } else {
        op.block_n
      }
      let bk = if op.block_k == 0 { 32 } else { op.block_k }
      let extra = if op.kind is GroupedMatmul(..) { op.groups } else { 0 }
      if (ceil_div(op.m, bm) + extra).to_double() *
        ceil_div(op.n, bn).to_double() >
        2147483647.0 {
        invalid("group task count exceeds v1 scheduler index limit")
      }
      let stages = if op.num_stages == 0 { 2 } else { op.num_stages }
      let accumulators = if op.kind is GroupedMatmul(swiglu=true) {
        2
      } else {
        1
      }
      let shared = (bm + bn * accumulators) * bk * 2 * stages
      if shared > device.shared_bytes ||
        bm * bn * accumulators > device.max_block_elements {
        invalid(
          "tile resource estimate exceeds target; reduce block_m/block_n/block_k",
        )
      }
      {
        block_m: bm,
        block_n: bn,
        block_k: bk,
        warps: if op.num_warps == 0 && large_dense && step2 {
          8
        } else if op.num_warps == 0 {
          4
        } else {
          op.num_warps
        },
        stages,
        shared_estimate: shared,
        mode: op.scheduling,
        reason: if step2 {
          "FP32 dot with transposed loads for two inner strides of 2 and masked tails"
        } else if op.kind is Matmul {
          "FP32 dot accumulation; checked address span; large dense default 64x128, explicit hints remain available"
        } else {
          "FP32 dot accumulation; device offsets; persistent mode uses independent grid-stride tasks"
        },
      }
    }
  }
}

///|
fn row_plan(op : Operator, device : Device) -> Schedule raise CompileError {
  if op.n > 32768 {
    invalid("row width exceeds v1 maximum 32768; use a multi-pass provider")
  }
  let width = pow2(op.n)
  if op.block_k != 0 || op.block_n != 0 {
    invalid(
      "row operations use logical n and accept block_m (rows per tile) only",
    )
  }
  let rows = if op.block_m != 0 {
    op.block_m
  } else if width <= 128 && op.m >= 256 {
    4
  } else {
    1
  }
  if rows > 8 || (rows & (rows - 1)) != 0 {
    invalid("rows per tile must be 1, 2, 4 or 8")
  }
  if width * rows > device.max_block_elements {
    invalid("row tile exceeds target element budget")
  }
  {
    block_m: rows,
    block_n: width,
    block_k: 0,
    warps: if width >= 2048 {
      8
    } else {
      4
    },
    stages: 1,
    shared_estimate: 0,
    mode: "static",
    reason: "group only independent rows; mask tail before reduce; divide by actual width",
  }
}
