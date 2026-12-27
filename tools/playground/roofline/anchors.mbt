///|
/// Rates are in decimal GB/s and TFLOP/s. Raw device durations use µs.
priv struct Scales {
  copy : Double
  read : Double
  write : Double
  fp16 : Double
  bf16 : Double
  vector : Double
  nominal : Json
  eager_floor : Double
  tiny_copy : Double
  bandwidth_rows : Array[Json]
  math_rows : Array[Json]
  large : Json
}

///|
fn Scales::as_json(self : Scales) -> Json {
  {
    "read_GBps": self.read,
    "write_GBps": self.write,
    "copy_GBps": self.copy,
    "fp16_TFLOPS": self.fp16,
    "bf16_TFLOPS": self.bf16,
    "vector_fma_TFLOPS": self.vector,
    "nominal_comparison_only": self.nominal,
    "empty_eager_us": self.eager_floor,
    "tiny_copy_eager_us": self.tiny_copy,
    "memory_samples": self.bandwidth_rows,
    "compute_samples": self.math_rows,
    "large_gemm": self.large,
  }
}

///|
/// The read kernel writes one checksum per block. Copy counts both directions.
/// A short 64 MiB observation is a calibration point, never the sustained roof.
fn bandwidth(
  rows : Array[Json],
  table : Array[Json],
) -> Map[String, Double] raise BadData {
  let peaks : Map[String, Double] = { "read": 0.0, "write": 0.0, "copy": 0.0 }
  let seen : Map[String, Bool] = Map([])
  for row in rows {
    guard row is { "mode": String(mode), .. } else { continue }
    ensure_data(peaks.contains(mode), "Unknown transfer mode: \{mode}")
    let size = positive(row, "mib")
    ensure_data(
      [64.0, 256.0, 512.0, 1024.0].contains(size),
      "Unsupported anchor size",
    )
    let key = "\{mode}_\{size.to_int()}"
    ensure_data(!seen.contains(key), "Duplicate anchor: \{key}")
    seen[key] = true
    let checksum = number(row, "checksum_write_bytes")
    let payload = size * 1048576.0 * (if mode == "copy" { 2.0 } else { 1.0 })
    ensure_data(
      checksum == (if mode == "read" { payload / 4096.0 } else { 0.0 }),
      "\{key}: checksum bytes",
    )
    let total = payload + checksum
    ensure_data(
      payload == positive(row, "known_payload_bytes") &&
      total == positive(row, "known_total_bytes"),
      "\{key}: byte count",
    )
    let times : Array[Double] = []
    for i, sample in elements(row, "samples") {
      let t = positive(sample, "task_sum_us")
      guard elements(sample, "kernels") is [kernel] else {
        raise InvalidData("\{key}: expected one kernel")
      }
      ensure_data(
        text(sample, "tag") == "sample/anchor_\{key}/native/anchor/\{i}",
        "\{key}: unexpected sample tag",
      )
      expect_near(positive(kernel, "duration_us"), t, key)
      times.push(t)
    }
    ensure_data(times.length() == 20, "\{key}: expected 20 tasks")
    let task = median(times)
    let rate = total / task / 1000.0
    expect_near(task, positive(row, "median_task_us"), key)
    expect_near(rate, positive(row, "GBps"), key)
    if size >= 256.0 {
      peaks[mode] = larger(peaks[mode], rate)
    }
    table.push({
      "mode": mode,
      "mib": size,
      "bytes": total,
      "median_us": task,
      "GBps": rate,
      "eligible": size >= 256.0,
    })
  }
  ensure_data(
    seen.length() == 12,
    "Expected read, write and copy at four sizes",
  )
  peaks
}

///|
fn sustained_rate(row : Json, name : String) -> (Double, Double) raise BadData {
  let values : Array[Double] = []
  let flops = positive(row, "flops")
  for v in elements(row, "task_us_all") {
    guard v is Number(d, ..) && d.is_finite() && d > 0.0 else {
      raise InvalidData("\{name}: invalid task time")
    }
    values.push(d)
  }
  ensure_data(
    values.length().to_double() == positive(row, "calls"),
    "\{name}: task count",
  )
  let t = median(values)
  let rate = flops / t / 1.0e6
  expect_near(t, positive(row, "median_task_us"), name)
  expect_near(rate, positive(row, "effective_TFLOPS"), name)
  (rate, t)
}

///|
/// Use the aligned native runs for the matrix roof. Neither the operator
/// under test nor the short post-load samples may become its own anchor.
fn calibrate(r1 : Json, r2 : Json) -> Scales raise BadData {
  let bandwidth_rows : Array[Json] = []
  let bw = bandwidth(elements(r2, "anchors"), bandwidth_rows)
  for mode, rate in bw {
    expect_near(rate * 1.0e9, positive(item(r2, "bw_Bps"), mode), mode)
  }
  let sustained = indexed(elements(r2, "sustained"), "name")
  ensure_data(
    sustained.length() == 6,
    "Expected six distinct sustained workloads",
  )
  let math_rows : Array[Json] = []
  let peaks : Map[String, Double] = Map([])
  for (dtype, kind) in [("f16", "float16"), ("bf16", "bfloat16")] {
    let mut best = 0.0
    for n in [4096, 8192] {
      let name = "sustained_\{kind}_\{n}"
      let r = find(sustained, name)
      let extent = n.to_double()
      ensure_data(
        text(r, "dtype") == "torch.\{kind}" && positive(r, "n") == extent,
        "\{name}: wrong type or size",
      )
      ensure_data(
        positive(r, "flops") == 2.0 * extent * extent * extent,
        "\{name}: GEMM work",
      )
      let (rate, t) = sustained_rate(r, name)
      best = larger(best, rate)
      math_rows.push({
        "dtype": dtype,
        "n": n,
        "TFLOPS": rate,
        "median_us": t,
        "calls": positive(r, "calls"),
      })
    }
    peaks[dtype] = best
  }
  let vector_record = find(sustained, "sustained_vector_fma")
  ensure_data(
    text(vector_record, "dtype") == "torch.float32",
    "FMA anchor must use FP32",
  )
  let (vector, t) = sustained_rate(vector_record, "sustained_vector_fma")
  peaks["f32_vector"] = vector
  math_rows.push({
    "dtype": "f32_vector",
    "TFLOPS": vector,
    "median_us": t,
    "calls": positive(vector_record, "calls"),
  })
  for dtype, rate in peaks {
    expect_near(
      rate * 1.0e12,
      positive(item(item(r2, "compute"), dtype), "monitored_sustained_FLOPs"),
      dtype,
    )
  }
  let nominal = item(r2, "paper")
  for key in ["f16", "bf16", "f32", "HBM_Bps"] {
    ignore(positive(nominal, key))
  }
  let long_run = find(sustained, "sustained_current_large")
  ensure_data(
    text(long_run, "dtype") == "bf16" &&
    positive(long_run, "flops") == 2.0 * 2048.0 * 2048.0 * 2048.0,
    "Expected 2048³ BF16 control",
  )
  let (rate, task) = sustained_rate(long_run, "sustained_current_large")
  let large = item(r2, "large")
  expect_near(task, positive(large, "continuous_task_us"), "BF16 control")
  let single = positive(large, "task_us")
  let isolated = positive(long_run, "flops") / single / 1.0e6
  expect_near(isolated, positive(large, "effective_TFLOPS"), "BF16 isolated")
  let floor = item(r1, "floor_e2e_median_us")
  {
    copy: bw["copy"],
    read: bw["read"],
    write: bw["write"],
    fp16: peaks["f16"],
    bf16: peaks["bf16"],
    vector,
    nominal,
    eager_floor: positive(floor, "empty_triton"),
    tiny_copy: positive(floor, "one_element_copy"),
    bandwidth_rows,
    math_rows,
    large: {
      "shape": [2048, 2048, 2048],
      "continuous_task_us": task,
      "continuous_TFLOPS": rate,
      "continuous_fraction": rate / peaks["bf16"],
      "isolated_task_us": single,
      "isolated_TFLOPS": isolated,
      "isolated_fraction": isolated / peaks["bf16"],
      "nominal_fraction": rate * 1.0e12 / positive(nominal, "bf16"),
    },
  }
}
