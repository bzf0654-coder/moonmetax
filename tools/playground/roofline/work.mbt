///|
/// A tile envelope is scheduling overhead. Effective work includes no padded
/// rows, columns or K lanes. Transcendentals are reported separately.
priv struct Work {
  matrix : Double
  aux : Double
  sfu : Double
  bytes : Double
  padded : Double
  active_groups : Int32
  active_tiles : Int32
  programs : Int32
  offsets : Array[Int32]
}

///|
fn expression_cost(expr : @mx.Expr) -> (Double, Double) {
  match expr {
    X | Y | Constant(_) => (0.0, 0.0)
    Square(arg) => {
      let (ops, sfu) = expression_cost(arg)
      (1.0 + ops, sfu)
    }
    Silu(arg) => {
      let (ops, sfu) = expression_cost(arg)
      (5.0 + ops, 1.0 + sfu)
    }
    Add(a, b) | Mul(a, b) => {
      let (oa, sa) = expression_cost(a)
      let (ob, sb) = expression_cost(b)
      (1.0 + oa + ob, sa + sb)
    }
  }
}

///|
fn aux_work(op : @mx.Operator) -> (Double, Double) {
  let rows = op.m.to_double()
  let elements = rows * op.n.to_double()
  match op.kind {
    Map(expr) => {
      let (ops, sfu) = expression_cost(expr)
      (ops * elements, sfu * elements)
    }
    RowReduce(expr, mean~) => {
      let (ops, sfu) = expression_cost(expr)
      let additions = rows * (op.n - 1).to_double()
      (
        ops * elements + additions + (if mean { rows } else { 0.0 }),
        sfu * elements,
      )
    }
    RMSNorm(..) => (4.0 * elements + rows, rows)
    GroupedMatmul(swiglu~) if swiglu => (5.0 * elements, elements)
    _ => (0.0, 0.0)
  }
}

///|
fn offsets_of(op : @mx.Operator, lengths : Json) -> Array[Int32] raise BadData {
  if !(op.kind is GroupedMatmul(..)) {
    ensure_data(lengths is Null, "Non-grouped input carries group lengths")
    return []
  }
  guard lengths is Array(rows) && rows.length() == op.groups else {
    raise InvalidData("Group count does not match the operator")
  }
  let offsets = [0]
  let mut sum = 0
  for i, length in rows {
    guard length is Number(m, ..) &&
      m >= 0.0 &&
      m <= (op.m - sum).to_double() &&
      m == m.to_int().to_double() else {
      raise InvalidData("Invalid group length \{i}")
    }
    sum += m.to_int()
    offsets.push(sum)
  }
  ensure_data(sum == op.m, "Group lengths do not cover M")
  offsets
}

///|
fn compute_work(op : @mx.Operator, lengths : Json) -> Work raise {
  let offsets = offsets_of(op, lengths)
  let (aux, sfu) = aux_work(op)
  let w = @mx.workload(op)
  let schedule = @mx.plan(op, @mx.c550())
  match op.kind {
    Matmul | GroupedMatmul(..) => {
      let p = @mx.matrix_plan(op, @mx.c550(), offsets, offset_bytes=8)
      ensure_data(
        p.min_bytes >= w.logical_bytes_min && p.min_bytes <= w.logical_bytes_max,
        "Exact matrix bytes outside compiler bounds",
      )
      ensure_data(
        p.matrix_flops == w.matrix_flops && p.tiled_flops >= p.matrix_flops,
        "Inconsistent matrix work",
      )
      {
        matrix: p.matrix_flops,
        aux,
        sfu,
        bytes: p.min_bytes,
        padded: p.tiled_flops,
        active_groups: p.active_groups,
        active_tiles: p.active_tiles,
        programs: p.programs,
        offsets,
      }
    }
    _ => {
      let bm = schedule.block_m
      let bn = schedule.block_n
      let programs = match op.kind {
        Map(_) => (op.m * op.n - 1) / bn + 1
        Transpose => ((op.m - 1) / bm + 1) * ((op.n - 1) / bn + 1)
        _ => (op.m - 1) / bm + 1
      }
      {
        matrix: 0.0,
        aux,
        sfu,
        bytes: w.logical_bytes_min,
        padded: 0.0,
        active_groups: if op.m == 0 {
          0
        } else {
          1
        },
        active_tiles: 0,
        programs: if op.m == 0 {
          0
        } else {
          programs
        },
        offsets,
      }
    }
  }
}

///|
fn verify_work(w : Work, old : Json, name : String) -> Unit raise BadData {
  for
    (key, computed) in [
      ("matrix_flops", w.matrix),
      ("padded_matrix_flops", w.padded),
      ("effective_flops", w.matrix + w.aux),
      ("fp32_aux_ops", w.aux),
      ("sfu_ops", w.sfu),
      ("min_bytes", w.bytes),
      ("active_groups", w.active_groups.to_double()),
      ("launched_blocks", w.programs.to_double()),
    ] {
    ensure_data(
      number(old, key) == computed,
      "\{name}.\{key}: expected \{computed}",
    )
  }
  if w.matrix > 0.0 {
    ensure_data(
      number(old, "active_matrix_tiles") == w.active_tiles.to_double(),
      "\{name}: active tile count",
    )
    expect_near(
      w.padded / w.matrix - 1.0,
      number(old, "matrix_padding_extra_ratio"),
      name,
    )
  }
}

///|
fn Work::as_json(self : Work) -> Json {
  {
    "active_groups": self.active_groups,
    "active_matrix_tiles": self.active_tiles,
    "programs": self.programs,
    "offsets": self.offsets,
    "effective_flops": self.matrix + self.aux,
    "matrix_flops": self.matrix,
    "fp32_aux_ops": self.aux,
    "sfu_ops": self.sfu,
    "min_bytes": self.bytes,
    "tiled_matrix_flops": self.padded,
    "padding_fraction": share(self.padded - self.matrix, self.matrix),
    "flops_per_byte": share(self.matrix + self.aux, self.bytes),
  }
}

///|
priv struct Roof {
  memory_us : Double
  math_us : Double
  nominal_memory_us : Double
  nominal_math_us : Double
  ridge : Double
  bound : String
  compute_path : String
}

///|
/// Matrix math and auxiliary FP32 have separate units and can overlap.
/// The copy anchor is an empirical reference outside cache, not a hard limit.
fn roof(w : Work, dtype : String, s : Scales) -> Roof raise BadData {
  let rate = match dtype {
    "bf16" => s.bf16
    "f16" => s.fp16
    "f32" => s.vector
    _ => raise InvalidData("No aligned reference for \{dtype}")
  }
  let matrix = w.matrix / rate / 1.0e6
  let vector = w.aux / s.vector / 1.0e6
  let math = larger(matrix, vector)
  let memory = w.bytes / s.copy / 1000.0
  let path = if w.matrix + w.aux == 0.0 {
    "copy"
  } else if matrix > vector {
    "matrix"
  } else {
    "vector"
  }
  {
    memory_us: memory,
    math_us: math,
    nominal_memory_us: w.bytes / positive(s.nominal, "HBM_Bps") * 1.0e6,
    nominal_math_us: larger(
      w.matrix / positive(s.nominal, dtype),
      w.aux / positive(s.nominal, "f32"),
    ) *
    1.0e6,
    ridge: (if path == "matrix" { rate } else { s.vector }) * 1000.0 / s.copy,
    bound: if math > memory {
      "Compute-bound"
    } else {
      "Memory-bound"
    },
    compute_path: path,
  }
}

///|
fn Roof::as_json(self : Roof) -> Json {
  {
    "memory_us": self.memory_us,
    "compute_us": self.math_us,
    "roof_us": larger(self.math_us, self.memory_us),
    "nominal_memory_us": self.nominal_memory_us,
    "nominal_compute_us": self.nominal_math_us,
    "nominal_roof_us": larger(self.nominal_memory_us, self.nominal_math_us),
    "ridge_flops_per_byte": self.ridge,
    "resource_bound": self.bound,
    "compute_path": self.compute_path,
  }
}

///|
fn rates(
  w : Work,
  r : Roof,
  s : Scales,
  task : Double,
  host : Double,
  saved : Json,
) -> Json raise BadData {
  ensure_data(
    task > 0.0 && host > 0.0 && w.bytes > 0.0,
    "Expected measured work",
  )
  let compute = r.math_us / task
  let memory = r.memory_us / task
  let bandwidth = w.bytes / task / 1000.0
  let effective = (w.matrix + w.aux) / task / 1000.0
  let eta = larger(compute, memory)
  for
    (key, value) in [
      ("task_us", task),
      ("eta_compute", compute),
      ("eta_bandwidth_copy", memory),
      ("eta_bandwidth_paper", r.nominal_memory_us / task),
      ("eta_compute_paper", r.nominal_math_us / task),
      ("eta_roof_reference", eta),
      ("effective_GBps", bandwidth),
      ("effective_GFLOPs", effective),
    ] {
    expect_near(value, number(saved, key), key)
  }
  {
    "task_us": task,
    "profiled_host_us": host,
    "host_minus_task_us": host - task,
    "effective_GBps": bandwidth,
    "effective_GFLOPS": effective,
    "copy_fraction": memory,
    "read_fraction": bandwidth / s.read,
    "compute_fraction": compute,
    "roof_fraction": eta,
    "nominal_bandwidth_fraction": r.nominal_memory_us / task,
    "nominal_compute_fraction": r.nominal_math_us / task,
    "task_over_eager_floor": task / s.eager_floor,
    "host_over_eager_floor": host / s.eager_floor,
    "hbm_bytes": @json.null,
    "physical_bandwidth_GBps": @json.null,
    "pipe_utilization": @json.null,
    "core_max_over_mean": @json.null,
  }
}
