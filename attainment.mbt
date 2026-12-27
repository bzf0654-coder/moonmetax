///|
/// One complete set of independent device task durations. The bandwidth
/// numerator is the logical minimum, not a counter reading. Fractions can
/// exceed 1.0 when a reference is a poor fit for the measured task.
#derive(ToJson)
pub struct TaskAttainment {
  samples : Int32
  median_us : Double
  effective_tflops : Double
  minimum_io_gbs : Double
  compute_fraction : Double
  minimum_io_fraction : Double
  roof_fraction : Double
  target_fraction : Double
  target_task_us : Double
  required_reduction_us : Double
  meets_target : Bool
  above_reference : Bool
}

///|
pub extend TaskAttainment with @json.ToJson::{to_json}

///|
fn MatrixPlan::bounds(
  self : MatrixPlan,
  bandwidth_gbs : Double,
  matrix_tflops : Double,
) -> (Double, Double, Double) raise CompileError {
  check_rates(bandwidth_gbs, matrix_tflops)
  let transfer = self.min_bytes / 1000.0 / bandwidth_gbs
  let compute = self.matrix_flops / 1000000.0 / matrix_tflops
  let ridge = matrix_tflops / bandwidth_gbs * 1000.0
  if !transfer.is_finite() ||
    !compute.is_finite() ||
    !ridge.is_finite() ||
    ridge == 0.0 ||
    (self.active_tiles > 0 && (transfer == 0.0 || compute == 0.0)) {
    invalid("rate conversion outside representable range")
  }
  (transfer, compute, ridge)
}

///|
/// Compare all supplied device durations against same-device, same-dtype
/// sustained rates. Each duration must cover the whole logical operation.
/// Host latencies and the C/X/X/C drift decision are separate diagnostics.
pub fn MatrixPlan::attainment(
  self : MatrixPlan,
  task_us : Array[Double],
  bandwidth_gbs~ : Double,
  matrix_tflops~ : Double,
  target_fraction~ : Double,
) -> TaskAttainment raise CompileError {
  if self.active_tiles == 0 || task_us.is_empty() {
    invalid("attainment requires nonempty work and device samples")
  }
  if !target_fraction.is_finite() ||
    target_fraction <= 0.0 ||
    target_fraction > 1.0 {
    invalid("target_fraction must be in (0, 1]")
  }
  let (memory, compute, _) = self.bounds(bandwidth_gbs, matrix_tflops)
  for sample in task_us {
    if !sample.is_finite() || sample <= 0.0 {
      invalid("device durations must be finite positive microseconds")
    }
  }
  let sorted = task_us.copy()
  sorted.sort()
  let samples = sorted.length()
  let lo = sorted[(samples - 1) / 2]
  let hi = sorted[samples / 2]
  let median_us = lo + (hi - lo) / 2.0
  let roof_us = if compute > memory { compute } else { memory }
  let target_task_us = roof_us / target_fraction
  let effective_tflops = self.matrix_flops / 1000000.0 / median_us
  let minimum_io_gbs = self.min_bytes / 1000.0 / median_us
  let compute_fraction = compute / median_us
  let minimum_io_fraction = memory / median_us
  for
    rate in [
      target_task_us, effective_tflops, minimum_io_gbs, compute_fraction, minimum_io_fraction,
    ] {
    if !rate.is_finite() || rate <= 0.0 {
      invalid("device attainment outside representable range")
    }
  }
  {
    samples,
    median_us,
    effective_tflops,
    minimum_io_gbs,
    compute_fraction,
    minimum_io_fraction,
    roof_fraction: roof_us / median_us,
    target_fraction,
    target_task_us,
    required_reduction_us: if median_us > target_task_us {
      median_us - target_task_us
    } else {
      0.0
    },
    meets_target: median_us <= target_task_us,
    above_reference: median_us < roof_us,
  }
}

///|
/// Join only comparable, single-task matrix records. Shapes and rates refer
/// to the logical operation, not to the tile size of a particular prototype.
fn MatrixPlan::task_runs(
  self : MatrixPlan,
  runs : Json,
  op : Operator,
  device : Device,
  offset_bytes : Int32,
  bw : Double,
  rate : Double,
) -> Json raise CompileError {
  let kind = match op.kind {
    Matmul => "matmul"
    GroupedMatmul(swiglu=true) => "grouped_swiglu"
    GroupedMatmul(swiglu=false) => "grouped_matmul"
    _ => raise Invalid("task runs require a matrix operator")
  }
  if string_field(runs, "metric", "") != "device_task_us" ||
    string_field(runs, "target", "") != device.name ||
    int_field(runs, "compute_units", -1) != device.compute_units ||
    string_field(runs, "dtype", "") != dtype_name(op.dtype) ||
    string_field(runs, "kind", "") != kind {
    invalid("task metric, target, compute units, dtype or operator mismatch")
  }
  match field(runs, "shape") {
    Some(Array([Number(m, ..), Number(n, ..), Number(k, ..)])) if m ==
      op.m.to_double() &&
      n == op.n.to_double() &&
      k == op.k.to_double() => ()
    _ => invalid("task shape must match [m, n, k]")
  }
  if op.kind is Matmul {
    if field(runs, "offsets") is Some(_) ||
      field(runs, "offset_bytes") is Some(_) {
      invalid("dense tasks take no offset metadata")
    }
  } else if decode_points(runs) != self.offsets ||
    int_field(runs, "offset_bytes", -1) != offset_bytes {
    invalid("task offsets or offset width disagree with dispatch")
  }
  let target_fraction = double_field(runs, "target_fraction", 0.0)
  let count = int_field(runs, "samples_per_record", 0)
  let records = match field(runs, "records") {
    Some(Array(records)) if records.length() > 0 && count > 0 => records
    _ => raise Invalid("task records and samples_per_record must be nonempty")
  }
  let metrics : Map[String, Json] = Map([])
  for row in records {
    let id = string_field(row, "id", "")
    if id == "" || metrics.contains(id) {
      invalid("missing or duplicate task id '\{id}'")
    }
    let times = []
    match field(row, "task_us") {
      Some(Array(raw)) if raw.length() == count =>
        for sample in raw {
          match sample {
            Number(v, ..) => times.push(v)
            _ => invalid("\{id} requires numeric task_us")
          }
        }
      _ => invalid("\{id} must have exactly \{count} device samples")
    }
    metrics[id] = self
      .attainment(times, bandwidth_gbs=bw, matrix_tflops=rate, target_fraction~)
      .to_json()
  }
  {
    "metric": "device_task_us",
    "samples_per_record": count,
    "records": Json::object(metrics),
    "note": "Caller-supplied tasks. Logical minimum I/O only. No PMU, drift, correctness or binary equivalence implied.",
  }
}
