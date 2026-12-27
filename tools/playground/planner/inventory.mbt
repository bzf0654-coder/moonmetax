///|
/// All comparisons refer to the same operator, offsets, warps, stage
/// count and scheduling policy. These are structural counts only.
priv struct Measures {
  envelope : Double
  matrix_bytes : Double
  slots : Int32
  shared : Int32
  k_steps : Int32
  accumulators : Int32
}

///|
fn Measures::dominates(a : Measures, b : Measures) -> Bool {
  a.envelope <= b.envelope &&
  a.matrix_bytes <= b.matrix_bytes &&
  a.slots <= b.slots &&
  a.shared <= b.shared &&
  a.k_steps <= b.k_steps &&
  a.accumulators <= b.accumulators &&
  (
    a.envelope < b.envelope ||
    a.matrix_bytes < b.matrix_bytes ||
    a.slots < b.slots ||
    a.shared < b.shared ||
    a.k_steps < b.k_steps ||
    a.accumulators < b.accumulators
  )
}

///|
/// Give a concrete, undominated witness for each dominated candidate.
/// Equal vectors remain distinct, including mirrored M/N block sizes.
fn witnesses(values : Array[Measures]) -> Array[Int32?] {
  let front : Array[Int32] = []
  for i, row in values {
    if !values.any(other => other.dominates(row)) {
      front.push(i)
    }
  }
  values.map(row => {
    front.search_by(i => values[i].dominates(row)).map(j => front[j])
  })
}

///|
priv struct Inventory {
  counts : Measures
  padding : Json
  accesses : Json
  load : Json
}

///|
fn ratio(value : Double, total : Double) -> Json {
  if total == 0.0 {
    @json.null
  } else {
    @json.to_json(value / total)
  }
}

///|
/// Analyze the generated grouped Triton loop. Count A once per column
/// tile, W once per row tile, and O once per output. A is shared by the
/// two projections in a SwiGLU tile. Masked lanes never count as loads.
/// Every slot, even one past the final active tile, scans every group.
fn inventory(
  op : @mx.Operator,
  plan : @mx.MatrixPlan,
  offsets : Array[Int32],
  offset_bytes : Int32,
) -> Inventory raise PlanError {
  guard op.kind is GroupedMatmul(swiglu~) else {
    raise InvalidPlan("expected grouped_matmul or grouped_swiglu")
  }
  let s = plan.schedule
  let nt = up(op.n, s.block_n)
  let kt = up(op.k, s.block_k)
  let projections = if swiglu { 2 } else { 1 }
  let mut row_tiles = 0
  let mut active_groups = 0
  for g in 0..<(offsets.length() - 1) {
    let rows = offsets[g + 1] - offsets[g]
    row_tiles += up(rows, s.block_m)
    if rows > 0 {
      active_groups += 1
    }
  }
  if row_tiles * nt != plan.active_tiles || active_groups != plan.active_groups {
    raise InvalidPlan("the schedule does not cover all nonempty groups")
  }
  let m = op.m.to_double()
  let n = op.n.to_double()
  let k = op.k.to_double()
  let p = projections.to_double()
  let mt = row_tiles.to_double() * s.block_m.to_double()
  let nx = nt.to_double() * s.block_n.to_double()
  let kx = kt.to_double() * s.block_k.to_double()
  // Disjoint accounting in M, then N, then K order. Intersections are
  // attributed to the later axis. The sum must match the compiler envelope.
  let extra_m = 2.0 * p * (mt - m) * n * k
  let extra_n = 2.0 * p * mt * (nx - n) * k
  let extra_k = 2.0 * p * mt * nx * (kx - k)
  let useful = 2.0 * p * m * n * k
  if useful != plan.matrix_flops ||
    useful + extra_m + extra_n + extra_k != plan.tiled_flops {
    raise InvalidPlan("inconsistent matrix tile envelope")
  }
  let empty = op.m == 0
  let slots = if empty { 0 } else { plan.task_bound }
  let a = 2.0 * m * k
  let w = 2.0 * p * n * k
  let o = 2.0 * m * n
  let offset = offset_bytes.to_double()
  let table = if empty { 0.0 } else { (op.groups + 1).to_double() * offset }
  let distinct = a + active_groups.to_double() * w + o
  if distinct + table != plan.min_bytes {
    raise InvalidPlan("inconsistent logical byte count")
  }
  let inputs = a * nt.to_double()
  let weights = w * row_tiles.to_double()
  let scans = 2.0 * slots.to_double() * op.groups.to_double() * offset
  let data = inputs + weights + o
  {
    counts: {
      envelope: plan.tiled_flops,
      matrix_bytes: data,
      slots,
      shared: s.shared_estimate,
      k_steps: if empty {
        0
      } else {
        kt
      },
      accumulators: s.block_m * s.block_n * projections,
    },
    padding: {
      "extra_m_flops": extra_m,
      "extra_n_flops": extra_n,
      "extra_k_flops": extra_k,
      "extra_fraction": ratio(plan.tiled_flops - useful, useful),
      "useful_fraction": ratio(useful, plan.tiled_flops),
    },
    accesses: {
      "a_load_bytes": inputs,
      "weight_load_bytes": weights,
      "output_store_bytes": o,
      "distinct_tensor_bytes": distinct,
      "tensor_bytes": data,
      "tensor_ratio": ratio(data, distinct),
      "offset_scan_bytes": scans,
      "distinct_offset_bytes": table,
      "logical_bytes": data + scans,
      "logical_ratio": ratio(data + scans, plan.min_bytes),
    },
    load: load_report(plan, op, offsets),
  }
}
