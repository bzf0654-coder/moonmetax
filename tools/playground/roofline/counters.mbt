///|
/// Fit reported = slope * known + intercept. A stable ratio is evidence for
/// a conversion, not evidence for a particular memory boundary.
fn fit(row : Json, mode : String) -> Json raise BadData {
  let sizes = [64, 256, 512, 1024]
  let points = elements(row, "points")
  ensure_data(points.length() == 4, "\{mode}: four calibration points required")
  let x : Array[Double] = []
  let y : Array[Double] = []
  let ratios : Array[Double] = []
  let mut mx = 0.0
  let mut my = 0.0
  for i, p in points {
    let known = positive(p, "known_bytes")
    let reported = positive(p, "reported_bytes")
    ensure_data(
      positive(p, "mib") == sizes[i].to_double() &&
      known == sizes[i].to_double() * 1048576.0,
      "\{mode}: invalid calibration series",
    )
    x.push(known)
    y.push(reported)
    ratios.push(known / reported)
    mx += known / 4.0
    my += reported / 4.0
  }
  let mut xx = 0.0
  let mut xy = 0.0
  let mut yy = 0.0
  for i in 0..<4 {
    let dx = x[i] - mx
    let dy = y[i] - my
    xx += dx * dx
    xy += dx * dy
    yy += dy * dy
  }
  ensure_data(
    xx > 0.0 && yy > 0.0 && xy > 0.0,
    "\{mode}: degenerate calibration",
  )
  let slope = xy / xx
  let intercept = my - slope * mx
  let mut residual = 0.0
  for i in 0..<4 {
    let delta = y[i] - (slope * x[i] + intercept)
    residual += delta * delta
  }
  let r2 = 1.0 - residual / yy
  let prior = item(row, "fit")
  for
    (key, value) in [
      ("slope", slope),
      ("intercept", intercept),
      ("R_squared", r2),
      ("inverse_slope", 1.0 / slope),
    ] {
    expect_near(value, number(prior, key), "\{mode}.\{key}")
  }
  {
    "known_over_reported": ratios,
    "slope": slope,
    "inverse_slope": 1.0 / slope,
    "intercept_bytes": intercept,
    "r_squared": r2,
    "sector_scale": positive(row, "raw_sector_coefficient_bytes"),
    "physical_hbm_verified": false,
  }
}

///|
/// The original experiment pairs each elapsed counter with its own task.
/// In general median(cycles / task) != median(cycles) / median(task).
fn check_cycles(raw : Json, saved : Json) -> (Double, Bool) raise BadData {
  let name = text(raw, "name")
  let samples = elements(raw, "samples")
  ensure_data(
    samples.length() == 5 &&
    raw is { "domain": 1, "instances": 1, .. } &&
    item(raw, "expected_MMA") == item(saved, "expected_MMA"),
    "\{name}: invalid cycle series",
  )
  let times : Array[Double] = []
  let cycles : Array[Double] = []
  let active : Array[Double] = []
  let ratios : Array[Double] = []
  let mut identical = true
  for sample in samples {
    guard sample
      is [
        Number(t, ..),
        Number(a, ..),
        Number(c, ..),
        Number(s0, ..),
        Number(s1, ..),
        Number(s2, ..),
        Number(s3, ..),
      ] &&
      t.is_finite() &&
      t > 0.0 &&
      c.is_finite() &&
      c > 0.0 &&
      a >= 0.0 &&
      a <= c else {
      raise InvalidData("\{name}: invalid cycle pair")
    }
    for counter in [a, c, s0, s1, s2, s3] {
      ensure_data(
        counter.is_finite() &&
        counter >= 0.0 &&
        counter == counter.to_int64().to_double(),
        "\{name}: invalid counter",
      )
    }
    if !(s0 == c && s1 == c && s2 == c && s3 == c) {
      identical = false
    }
    times.push(t)
    cycles.push(c)
    active.push(a)
    ratios.push(c / t)
  }
  expect_near(median(times), positive(saved, "task_us"), "\{name}.task_us")
  expect_near(
    median(cycles),
    positive(saved, "reported_cycles"),
    "\{name}.cycles",
  )
  expect_near(median(active), number(saved, "active_cycles"), "\{name}.active")
  ensure_data(
    @json.to_json(identical) == item(saved, "all_tensor_equals_elapsed"),
    "\{name}: inconsistent tensor signals",
  )
  (median(ratios), identical)
}

///|
fn counters(
  r2 : Json,
  diagnostic : Json,
  work : Map[String, Json],
) -> Json raise BadData {
  ensure_data(
    diagnostic
    is {
      "cycle_columns": [
        "task_us",
        "active_cycles",
        "elapsed_cycles_sm",
        "tensor_pipe_active_cycles_s0",
        "tensor_pipe_active_cycles_s1",
        "tensor_pipe_active_cycles_s2",
        "tensor_pipe_active_cycles_s3",
      ],
      ..
    },
    "Cycle column order",
  )
  let cycle_table = indexed(elements(diagnostic, "cycles"), "name")
  ensure_data(cycle_table.length() == 7, "Expected seven cycle controls")
  let raw = item(r2, "byteCalibration")
  let read = fit(item(raw, "read"), "read")
  let write = fit(item(raw, "write"), "write")
  let (copies, requests) = memory_checks(r2, diagnostic, work, read, write)
  let clocks : Array[Json] = []
  let mut indistinguishable = 0
  let mut one_domain = 0
  let mut low = 0.0
  let mut high = 0.0
  for name, row in indexed(elements(r2, "cycleRows"), "name") {
    let (clock, identical) = check_cycles(find(cycle_table, name), row)
    expect_near(clock, positive(row, "implied_MHz"), name)
    if identical && row is { "expected_MMA": false, .. } {
      indistinguishable += 1
    }
    if row is { "instance_shapes": [{ "instances": 1, "total": 1, .. }], .. } {
      one_domain += 1
    }
    if low == 0.0 || clock < low {
      low = clock
    }
    high = larger(high, clock)
    clocks.push({ "name": name, "cycles_over_task_MHz": clock })
  }
  ensure_data(
    clocks.length() == 7 &&
    indistinguishable > 0 &&
    one_domain == clocks.length(),
    "Cycle controls differ from the recorded global-only experiment",
  )
  {
    "read": read,
    "write": write,
    "copy_cross_checks": copies,
    "request_equivalents": requests,
    "cycle_checks": clocks,
    "implied_min_MHz": low,
    "implied_max_MHz": high,
    "non_mma_tensor_equals_elapsed": indistinguishable,
    "single_domain_rows": one_domain,
    "pipe_verified": false,
    "per_core_verified": false,
  }
}

///|
/// Report telemetry per phase, including repeated idle observations.
/// A power flag alone is not a temperature event or a clock measurement.
fn telemetry(rows : Array[Json]) -> Json raise BadData {
  let mut thermal = 0
  let mut limited = 0
  let mut samples = 0
  let phases : Array[Json] = []
  let required = [
    "idle_before_operators", "anchor_copy_1024MiB", "operator_add_contiguous", "operator_add_strided",
    "sustained_bfloat16_8192", "sustained_current_large",
  ]
  let seen : Map[String, Bool] = Map([])
  for row in rows {
    let name = text(row, "name")
    let n = positive(row, "samples")
    let hot = number(row, "thermal_count")
    let power = number(row, "over_power_count")
    ensure_data(
      n <= 1000000.0 &&
      n == n.to_int().to_double() &&
      hot >= 0.0 &&
      hot <= n &&
      hot == hot.to_int().to_double() &&
      power >= 0.0 &&
      power <= n &&
      power == power.to_int().to_double(),
      "\{name}: flag counts",
    )
    for key in ["frequency_MHz", "power_W", "limit_W", "temperature_C"] {
      let field = item(row, key)
      let mid = positive(field, "median")
      ensure_data(
        number(field, "min") <= mid && mid <= number(field, "max"),
        "\{name}: invalid \{key} range",
      )
    }
    samples += n.to_int()
    limited += power.to_int()
    thermal += hot.to_int()
    seen[name] = true
    phases.push({
      "name": name,
      "samples": n,
      "over_power_count": power,
      "thermal_count": hot,
      "frequency_MHz": item(row, "frequency_MHz"),
      "power_W": item(row, "power_W"),
      "limit_W": item(row, "limit_W"),
      "temperature_C": item(row, "temperature_C"),
    })
  }
  for name in required {
    ensure_data(seen.contains(name), "Missing power phase: \{name}")
  }
  {
    "samples": samples,
    "thermal_flags": thermal,
    "power_flags": limited,
    "phases": phases,
  }
}
