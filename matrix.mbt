///|
/// One output tile with exclusive end coordinates. Program IDs for dense
/// GEMM use row-major order or the native kernel's banded grid order.
#derive(ToJson)
pub struct MatrixTile {
  group : Int32
  first_row : Int32
  end_row : Int32
  first_col : Int32
  end_col : Int32
  program : Int32
  iteration : Int32
}

///|
pub extend MatrixTile with @json.ToJson::{to_json}

///|
/// Compact snapshot of a dispatch. The prefix array indexes live tiles,
/// while task_bound also includes the grouped kernel's unused search slots.
pub struct MatrixPlan {
  schedule : Schedule
  active_groups : Int32
  active_tiles : Int32
  task_bound : Int32
  programs : Int32
  matrix_flops : Double
  tiled_flops : Double
  min_bytes : Double
  priv n : Int32
  priv offsets : Array[Int32]
  priv prefix : Array[Int32]
}

///|
/// Calculate a plan from logical host metadata, without a device read.
/// Dense GEMM takes no offsets. Grouped offsets may include empty groups.
pub fn matrix_plan(
  op : Operator,
  device : Device,
  offsets : Array[Int32],
  offset_bytes~ : Int32 = 8,
) -> MatrixPlan raise CompileError {
  let schedule = plan(op, device)
  matrix_layout(op, device, schedule, offsets, offset_bytes)
}

///|
fn matrix_layout(
  op : Operator,
  device : Device,
  schedule : Schedule,
  offsets : Array[Int32],
  offset_bytes : Int32,
) -> MatrixPlan raise CompileError {
  if offset_bytes != 4 && offset_bytes != 8 {
    invalid("offset_bytes must be 4 or 8")
  }
  let (points, projections, table_bytes) = match op.kind {
    Matmul => {
      if offsets.length() != 0 {
        invalid("dense matmul takes no offsets")
      }
      ([0, op.m], 1.0, 0.0)
    }
    GroupedMatmul(swiglu~) => {
      check_offsets(op, offsets)
      (
        offsets.copy(),
        if swiglu {
          2.0
        } else {
          1.0
        },
        (op.groups + 1).to_double() * offset_bytes.to_double(),
      )
    }
    _ => raise Invalid("matrix_plan requires a matrix operation")
  }
  let nt = ceil_div(op.n, schedule.block_n)
  let prefix = [0]
  let mut active_groups = 0
  let mut active_tiles = 0
  for e in 0..<(points.length() - 1) {
    let rows = points[e + 1] - points[e]
    if rows > 0 {
      active_groups += 1
      active_tiles += ceil_div(rows, schedule.block_m) * nt
    }
    prefix.push(active_tiles)
  }
  let bound = task_limit(op, schedule)
  let programs = if op.m == 0 {
    0
  } else if schedule.mode == "persistent" && bound > device.compute_units {
    device.compute_units
  } else {
    bound
  }
  let m = op.m.to_double()
  let n = op.n.to_double()
  let k = op.k.to_double()
  let tiled_k = ceil_div(op.k, schedule.block_k) * schedule.block_k
  let tiled_flops = 2.0 *
    projections *
    active_tiles.to_double() *
    schedule.block_m.to_double() *
    schedule.block_n.to_double() *
    tiled_k.to_double()
  let min_bytes = if op.m == 0 {
    0.0
  } else {
    2.0 * (m * k + active_groups.to_double() * n * k * projections + m * n) +
    table_bytes
  }
  {
    schedule,
    active_groups,
    active_tiles,
    task_bound: bound,
    programs,
    matrix_flops: 2.0 * m * n * k * projections,
    tiled_flops,
    min_bytes,
    n: op.n,
    offsets: points,
    prefix,
  }
}

///|
/// O(log groups) lookup, even with repeated offsets. A padding slot or
/// out-of-range task has no output tile.
pub fn MatrixPlan::tile(self : MatrixPlan, task : Int32) -> MatrixTile? {
  if task < 0 || task >= self.active_tiles {
    return None
  }
  let mut lo = 0
  let mut hi = self.prefix.length() - 1
  while hi - lo > 1 {
    let mid = (lo + hi) / 2
    if self.prefix[mid] <= task {
      lo = mid
    } else {
      hi = mid
    }
  }
  let index = task - self.prefix[lo]
  let bm = self.schedule.block_m
  let bn = self.schedule.block_n
  let nt = ceil_div(self.n, bn)
  let (tm, tn) = if self.schedule.mode == "maca_mma" {
    // Four block rows in each band. The last band can be shorter.
    let band = index / (4 * nt) * 4
    let remaining = ceil_div(self.offsets[lo + 1] - self.offsets[lo], bm) - band
    let height = if remaining < 4 { remaining } else { 4 }
    let within = index % (4 * nt)
    (band + within % height, within / height)
  } else {
    (index / nt, index % nt)
  }
  let first_row = self.offsets[lo] + tm * bm
  let first_col = tn * bn
  Some({
    group: lo,
    first_row,
    first_col,
    end_row: if first_row + bm > self.offsets[lo + 1] {
      self.offsets[lo + 1]
    } else {
      first_row + bm
    },
    end_col: if first_col + bn > self.n {
      self.n
    } else {
      first_col + bn
    },
    program: task % self.programs,
    iteration: task / self.programs,
  })
}

///|
fn decode_points(profile : Json) -> Array[Int32] raise CompileError {
  match field(profile, "offsets") {
    None => []
    Some(Array(values)) => {
      let points = []
      for i, value in values {
        match value {
          Number(v, ..) if v >= 0.0 &&
            v <= 16777216.0 &&
            v.to_int().to_double() == v => points.push(v.to_int())
          _ =>
            raise Invalid(
              "offsets[\{i}] must be a nonnegative integer within the v1 extent",
            )
        }
      }
      points
    }
    _ => raise Invalid("offsets must be an array")
  }
}

///|
/// Use a supplied same-device pair of sustained rates. No measurement is
/// implied. Matrix work counts multiply-adds, excluding nonlinear epilogues.
pub fn analyze(spec : Json, profile : Json) -> Json raise CompileError {
  let op = decode_operator(spec)
  let implementation = string_field(spec, "implementation", "generated_triton")
  let packed_panel = implementation == "maca_pack_mma"
  let panel = implementation == "maca_mma" || packed_panel
  let pipeline = panel_pipeline(spec)
  let device = target_device(spec)
  if (!panel && implementation != "generated_triton") ||
    (packed_panel && op.m > 0 && !panel_eligible(op, device)) {
    invalid(
      "library tiling is opaque; select generated_triton to analyze the fallback",
    )
  }
  let bw = double_field(profile, "bandwidth_gbs", 0.0)
  let rate = double_field(profile, "matrix_tflops", 0.0)
  check_rates(bw, rate)
  let offset_bytes = int_field(profile, "offset_bytes", 8)
  let fallback = plan(op, device)
  let schedule = if panel && panel_eligible(op, device, pipeline~) {
    panel_schedule(pipeline~)
  } else {
    fallback
  }
  let p = matrix_layout(
    op,
    device,
    schedule,
    decode_points(profile),
    offset_bytes,
  )
  let transfer = p.min_bytes / 1000.0 / bw
  let compute = p.matrix_flops / 1000000.0 / rate
  let ridge = rate / bw * 1000.0
  if !transfer.is_finite() ||
    !compute.is_finite() ||
    !ridge.is_finite() ||
    ridge == 0.0 ||
    (op.m > 0 && (transfer == 0.0 || compute == 0.0)) {
    invalid("rate conversion outside representable range")
  }
  let empty = p.active_tiles == 0
  let task = int_field(profile, "task", 0)
  let preview = match p.tile(task) {
    Some(tile) => @json.to_json(tile)
    None => @json.null
  }
  let report : Json = {
    "ok": true,
    "name": op.name,
    "target": device.name,
    "dtype": dtype_name(op.dtype),
    "schedule": schedule_json(p.schedule),
    "active_groups": p.active_groups,
    "active_tiles": p.active_tiles,
    "task_bound": p.task_bound,
    "programs": p.programs,
    "unused_slots": if empty {
      0
    } else {
      p.task_bound - p.active_tiles
    },
    "task": task,
    "tile": preview,
    "matrix_flops": p.matrix_flops,
    "tiled_flops": p.tiled_flops,
    "padding_fraction": if empty {
      0.0
    } else {
      p.tiled_flops / p.matrix_flops - 1.0
    },
    "min_bytes": p.min_bytes,
    "bandwidth_gbs": bw,
    "matrix_tflops": rate,
    "ai_flops_per_byte": if empty {
      @json.null
    } else {
      Json::number(p.matrix_flops / p.min_bytes)
    },
    "ridge_flops_per_byte": ridge,
    "compute_us": compute,
    "memory_us": transfer,
    "roof_us": if compute > transfer {
      compute
    } else {
      transfer
    },
    "model_limit": if empty {
      "NoWork"
    } else if compute > transfer {
      "Compute"
    } else {
      "Memory"
    },
    "note": "Logical matrix model only. Excludes launch, synchronization, nonlinear epilogues and repeated traffic.",
  }
  if schedule.mode == "maca_mma" && report is Object(fields) {
    fields["panel_traffic"] = panel_traffic(op, pipeline)
    fields["panel_banks"] = panel_bank_model(
      string_field(spec, "panel_layout", "paired"),
    )
  }
  if packed_panel && report is Object(fields) {
    // Keep logical operator work separate from the traffic of two ordered
    // kernels. Neither figure estimates physical memory transactions.
    let workspace = p.min_bytes - 2.0 * op.m.to_double() * op.n.to_double()
    let pack_bytes = 2.0 * workspace
    let pack_us = pack_bytes / 1000.0 / bw
    let staged_us = pack_us +
      (if compute > transfer { compute } else { transfer })
    if !staged_us.is_finite() {
      invalid("staged transfer outside representable range")
    }
    fields["both_step2"] = {
      "launches": if empty {
        0
      } else {
        2
      },
      "workspace_bytes": workspace,
      "pack_logical_bytes": pack_bytes,
      "panel_logical_bytes": p.min_bytes,
      "combined_logical_bytes": p.min_bytes + pack_bytes,
      "pack_transfer_us": pack_us,
      "serialized_reference_us": staged_us,
      "note": "Two step-2 inputs, contiguous output. Assumes each stage sustains the supplied rates. Cache reuse, strided traffic, allocation, submission and gaps are unmodeled.",
    }
  }
  report
}
