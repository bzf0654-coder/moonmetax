///|
priv struct Candidate {
  id : String
  spec : Json
  plan : @mx.MatrixPlan
  inventory : Inventory
}

///|
fn Candidate::as_json(c : Candidate, witness : String?) -> Json {
  let p = c.plan
  let s = p.schedule
  let x = c.inventory
  {
    "id": c.id,
    "operator": c.spec,
    "tile": [s.block_m, s.block_n, s.block_k],
    "num_warps": s.warps,
    "num_stages": s.stages,
    "dominated_by": match witness {
      Some(name) => @json.to_json(name)
      None => @json.null
    },
    "tiled_flops": x.counts.envelope,
    "scheduled_slots": x.counts.slots,
    "active_tiles": p.active_tiles,
    "unused_slots": x.counts.slots - p.active_tiles,
    "programs": p.programs,
    "k_steps": x.counts.k_steps,
    "accumulator_elements": x.counts.accumulators,
    "shared_estimate_bytes": s.shared_estimate,
    "padding": x.padding,
    "accesses": x.accesses,
    "program_load": x.load,
  }
}

///|
/// The caller first compiled the unmodified specification. The validated
/// limits must also be used by matrix_plan for each explicit tile.
fn target(spec : Json, manifest : Json) -> @mx.Device raise PlanError {
  guard manifest
    is {
      "target": String(name),
      "compute_units": Number(cu, ..),
      "warp_size": Number(warp, ..),
      ..
    } else {
    raise InvalidPlan("missing compiler target")
  }
  let base = if name == "metax-c500" { @mx.c500() } else { @mx.c550() }
  let d = match spec {
    { "device": Object(map), .. } => map
    _ => Map([])
  }
  let shared = match d.get("shared_bytes") {
    Some(Number(v, ..)) => v.to_int()
    _ => base.shared_bytes
  }
  let capacity = match d.get("max_block_elements") {
    Some(Number(v, ..)) => v.to_int()
    _ => base.max_block_elements
  }
  // Compilation has already verified the dtype. No proposal can change it.
  {
    ..base,
    compute_units: cu.to_int(),
    warp_size: warp.to_int(),
    shared_bytes: shared,
    max_block_elements: capacity,
  }
}

///|
fn identifier(m : Int32, n : Int32, k : Int32) -> String {
  "\{m}x\{n}x\{k}"
}

///|
fn defaults() -> Array[(Int32, Int32, Int32)] {
  let grid = []
  for m in [16, 32, 64, 128] {
    for n in [16, 32, 64, 128] {
      for k in [16, 32, 64] {
        grid.push((m, n, k))
      }
    }
  }
  grid
}

///|
/// Preserve the source object. In particular a rejection must never
/// contaminate a later candidate or change the reference in the report.
fn specialize(
  spec : Json,
  bm : Int32,
  bn : Int32,
  bk : Int32,
) -> Json raise PlanError {
  guard spec is Object(map) else {
    raise InvalidPlan("expected an operator object")
  }
  let fields = map.copy()
  fields["block_m"] = @json.to_json(bm)
  fields["block_n"] = @json.to_json(bn)
  fields["block_k"] = @json.to_json(bk)
  Json::object(fields)
}

///|
/// Compare explicit hints on a single validated workload. The baseline
/// is always retained. A rejected option stays visible and never enters
/// the Pareto comparison. No output represents a GPU run or a time model.
pub fn compare(
  spec : Json,
  offsets : Array[Int32],
  offset_bytes : Int32,
  tiles : Array[(Int32, Int32, Int32)]?,
) -> Json raise {
  let manifest = @mx.compile(spec)
  let op = @mx.decode_operator(spec)
  guard op.kind is GroupedMatmul(..) else {
    raise InvalidPlan("expected grouped_matmul or grouped_swiglu")
  }
  let device = target(spec, manifest)
  let baseline = @mx.matrix_plan(op, device, offsets, offset_bytes~)
  let base = baseline.schedule
  let id = identifier(base.block_m, base.block_n, base.block_k)
  let candidates : Array[Candidate] = [
    {
      id,
      spec,
      plan: baseline,
      inventory: inventory(op, baseline, offsets, offset_bytes),
    },
  ]
  let rejected : Array[Json] = []
  let seen : Map[String, Bool] = Map([])
  seen[id] = true
  let grid = match tiles {
    Some(items) => {
      if items.length() == 0 || items.length() > 64 {
        raise InvalidPlan("tiles must contain 1 to 64 triples")
      }
      items
    }
    None => defaults()
  }
  let mut duplicates = 0
  if op.m > 0 {
    for (bm, bn, bk) in grid {
      let tag = identifier(bm, bn, bk)
      if seen.contains(tag) {
        duplicates += 1
        continue
      }
      seen[tag] = true
      if bm <= 0 || bn <= 0 || bk <= 0 {
        raise InvalidPlan("tiles require explicit positive block sizes")
      }
      let candidate = specialize(spec, bm, bn, bk)
      let candidate_op = @mx.decode_operator(candidate)
      let plan = @mx.matrix_plan(candidate_op, device, offsets, offset_bytes~) catch {
        @mx.Invalid(message) => {
          rejected.push({ "id": tag, "tile": [bm, bn, bk], "reason": message })
          continue
        }
      }
      if plan.matrix_flops != baseline.matrix_flops ||
        plan.min_bytes != baseline.min_bytes ||
        plan.schedule.warps != base.warps ||
        plan.schedule.stages != base.stages ||
        plan.schedule.mode != base.mode {
        raise InvalidPlan("\{tag}: incompatible work or scheduling policy")
      }
      let record = inventory(candidate_op, plan, offsets, offset_bytes)
      candidates.push({ id: tag, spec: candidate, plan, inventory: record, })
    }
  }
  let other = witnesses(candidates.map(c => c.inventory.counts))
  let frontier : Array[String] = []
  let output : Array[Json] = []
  for i, c in candidates {
    let witness = other[i].map(j => candidates[j].id)
    if witness is None && op.m > 0 {
      frontier.push(c.id)
    }
    output.push(c.as_json(witness))
  }
  {
    "ok": true,
    "schema": "moonmetax/grouped-tiles-v1",
    "status": if op.m == 0 {
      "NoWork"
    } else {
      "comparison"
    },
    "device_validation": "pending",
    "target": device.name,
    "compute_units": device.compute_units,
    "mode": base.mode,
    "offsets": offsets,
    "offset_bytes": offset_bytes,
    "active_groups": baseline.active_groups,
    "matrix_flops": baseline.matrix_flops,
    "min_bytes": baseline.min_bytes,
    "baseline": id,
    "candidates": output,
    "duplicates": duplicates,
    "rejected": rejected,
    "frontier": frontier,
    "objectives": [
      "tiled_flops", "accesses.tensor_bytes", "scheduled_slots", "k_steps", "shared_estimate_bytes",
      "accumulator_elements",
    ],
    "scope": "Static counts for grouped Triton source. No observed GPU times, physical traffic, per-core assignment or measured speed ranking.",
  }
}
