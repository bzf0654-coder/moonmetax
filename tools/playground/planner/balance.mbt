///|
pub suberror PlanError {
  InvalidPlan(String)
}

///|
/// Logical programs in a grid-stride grouped kernel. They do not identify
/// physical cores. Count useful output elements, independent of K or dtype.
priv struct Load {
  active : Int32
  peak : Int32
  elements : Int32
}

///|
fn up(x : Int32, y : Int32) -> Int32 {
  x / y + (if x % y == 0 { 0 } else { 1 })
}

///|
fn smaller(a : Int32, b : Int32) -> Int32 {
  if a < b {
    a
  } else {
    b
  }
}

///|
fn gcd(x : Int32, y : Int32) -> Int32 {
  let mut a = x
  let mut b = y
  while b != 0 {
    let r = a % b
    a = b
    b = r
  }
  a
}

///|
/// Add a constant to a circular run using a difference array. Complete
/// turns affect every program. At most two linear intervals remain.
fn add_run(
  diff : Array[Int64],
  start : Int32,
  count : Int32,
  delta : Int64,
) -> Unit {
  let p = diff.length() - 1
  let rest = count % p
  diff[0] += delta * (count / p).to_int64()
  if rest != 0 {
    let stop = start + rest
    diff[start] += delta
    if stop <= p {
      diff[stop] -= delta
    } else {
      diff[0] += delta
      diff[stop - p] -= delta
    }
  }
}

///|
/// Exact arithmetic in O(groups + programs) time. A task that lands on
/// program p contributes its clipped row count times its clipped column
/// count. Count full tiles first, subtract missing rows and columns, and
/// restore the rectangle counted twice at each bottom-right corner.
fn program_elements(
  plan : @mx.MatrixPlan,
  n : Int32,
  offsets : Array[Int32],
) -> Array[Int64] {
  let p = plan.programs
  if p == 0 {
    return []
  }
  let bm = plan.schedule.block_m
  let bn = plan.schedule.block_n
  let nt = up(n, bn)
  let col_gap = nt * bn - n
  let rows = plan.active_tiles / nt
  let area = (bm * bn).to_int64()
  let values = Array::makei(p, i => {
    let turns = plan.active_tiles / p
    let extra = if i < plan.active_tiles % p { 1 } else { 0 }
    (turns + extra).to_int64() * area
  })
  if col_gap > 0 {
    // The right edge advances by nt programs per row. A common divisor
    // means only a strict subset of programs ever receives this edge.
    let period = p / gcd(nt, p)
    let mut owner = (nt - 1) % p
    for j in 0..<smaller(rows, period) {
      let count = 1 + (rows - j - 1) / period
      values[owner] -= count.to_int64() * (bm * col_gap).to_int64()
      owner = (owner + nt) % p
    }
  }
  let diff : Array[Int64] = Array::make(p + 1, 0L)
  let mut prefix = 0
  for g in 0..<(offsets.length() - 1) {
    let m = offsets[g + 1] - offsets[g]
    if m == 0 {
      continue
    }
    let tiles = up(m, bm)
    prefix += tiles * nt
    let row_gap = tiles * bm - m
    if row_gap == 0 {
      continue
    }
    add_run(diff, (prefix - nt) % p, nt, -(row_gap * bn).to_int64())
    values[(prefix - 1) % p] += (row_gap * col_gap).to_int64()
  }
  let mut adjustment = 0L
  for i in 0..<p {
    adjustment += diff[i]
    values[i] += adjustment
  }
  values
}

///|
/// A static grid may have millions of logical programs. The widest
/// available row tile in the first column suffices to locate its maximum.
fn peak_load(
  plan : @mx.MatrixPlan,
  m : Int32,
  n : Int32,
  offsets : Array[Int32],
) -> Load? raise PlanError {
  if plan.programs == 0 {
    return None
  }
  let active = smaller(plan.active_tiles, plan.programs)
  let mut peak = 0
  let mut elements = 0
  if plan.programs >= plan.active_tiles {
    let bm = plan.schedule.block_m
    let bn = plan.schedule.block_n
    let nt = up(n, bn)
    let mut start = 0
    for g in 0..<(offsets.length() - 1) {
      let rows = offsets[g + 1] - offsets[g]
      let size = smaller(rows, bm) * smaller(n, bn)
      if size > elements {
        peak = start
        elements = size
      }
      start += up(rows, bm) * nt
    }
  } else {
    // Explicitly enlarged virtual devices may be legal for compilation
    // but are outside the bounded-memory interactive load analysis.
    if plan.programs > 65536 {
      return None
    }
    let loads = program_elements(plan, n, offsets)
    let mut total = 0L
    for i, value in loads {
      if value <= 0L || value > 2147483647L {
        raise InvalidPlan("logical program load outside v1 indexing range")
      }
      total += value
      if value.to_int() > elements {
        peak = i
        elements = value.to_int()
      }
    }
    if total != m.to_int64() * n.to_int64() {
      raise InvalidPlan("incomplete coverage of the grouped output")
    }
  }
  Some({ active, peak, elements, })
}

///|
fn load_report(
  plan : @mx.MatrixPlan,
  op : @mx.Operator,
  offsets : Array[Int32],
) -> Json raise PlanError {
  guard peak_load(plan, op.m, op.n, offsets) is Some(load) else {
    return @json.null
  }
  let total = op.m.to_double() * op.n.to_double()
  let peak = load.elements.to_double()
  {
    "active_programs": load.active,
    "idle_programs": plan.programs - load.active,
    "peak_program": load.peak,
    "peak_output_elements": load.elements,
    "max_over_all_mean": peak * plan.programs.to_double() / total,
    "max_over_active_mean": peak * load.active.to_double() / total,
    "most_live_tiles": up(plan.active_tiles, plan.programs),
    "most_scheduled_slots": up(plan.task_bound, plan.programs),
  }
}
