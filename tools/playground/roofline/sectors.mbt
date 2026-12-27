///|
/// Each of the two FB subpartition counters reports all four instances.
/// The two arrays coincide in this trace. Keep both, since the profiler's
/// byte formula takes the sum of both aliases with a factor of four.
fn sector_sum(values : Json, tag : String) -> Double raise BadData {
  guard values is Array(xs) && xs.length() == 4 else {
    raise InvalidData("\{tag}: expected four FB instances")
  }
  let mut sum = 0.0
  for v in xs {
    guard v is Number(n, ..) &&
      n >= 0.0 &&
      n <= 4294967295.0 &&
      n.to_int64().to_double() == n else {
      raise InvalidData("\{tag}: invalid sector count")
    }
    sum += n
  }
  sum
}

///|
fn byte_medians(
  record : Json,
  repeats : Int32,
) -> (Double, Double) raise BadData {
  let tag = text(record, "name")
  let samples = elements(record, "samples")
  ensure_data(samples.length() == repeats, "\{tag}: wrong byte sample count")
  let reads : Array[Double] = []
  let writes : Array[Double] = []
  for row in samples {
    guard row is [Number(r, ..), Number(w, ..), r0, w0, r1, w1] else {
      raise InvalidData("\{tag}: expected byte columns and raw FB sectors")
    }
    ensure_data(r0 == r1 && w0 == w1, "\{tag}: FB alias check failed")
    ensure_data(
      r == 4.0 * (sector_sum(r0, tag) + sector_sum(r1, tag)) &&
      w == 4.0 * (sector_sum(w0, tag) + sector_sum(w1, tag)),
      "\{tag}: raw events disagree with dram_read_bytes or dram_write_bytes",
    )
    reads.push(r)
    writes.push(w)
  }
  (median(reads), median(writes))
}

///|
/// Calibrate on read-only and write-only workloads, then validate on
/// independent copies. Preserve each direction, including a nonzero intercept.
fn verify_transfers(
  r2 : Json,
  calibration : Map[String, Json],
  series : Json,
  read : Json,
  write : Json,
) -> Array[Json] raise BadData {
  ensure_data(calibration.length() == 10, "Expected ten memory controls")
  for (mode, result, factor) in [("read", read, 16.0), ("write", write, 8.0)] {
    let archive = item(series, mode)
    let k = positive(result, "inverse_slope")
    ensure_data(
      (k - factor).abs() < 0.001 &&
      positive(archive, "observed_factor") == factor &&
      positive(result, "sector_scale") == factor * 4.0 &&
      positive(result, "r_squared") > 0.99999,
      "\{mode}: calibration coefficient not reproduced",
    )
    for point in elements(archive, "points") {
      let key = "\{mode}_\{positive(point, "mib").to_int()}"
      let (r, w) = byte_medians(find(calibration, key), 5)
      let reported = if mode == "read" { r } else { w }
      ensure_data(
        reported == positive(point, "reported_bytes"),
        "\{key}: raw median mismatch",
      )
      expect_near(
        positive(point, "known_bytes") / reported,
        positive(point, "known_over_reported"),
        key,
      )
    }
  }
  let copies = indexed(elements(r2, "copyCrossValidation"), "name")
  ensure_data(copies.length() == 2, "Expected two copy checks")
  let rows : Array[Json] = []
  for mib in [512, 1024] {
    let key = "copy_\{mib}"
    let check = find(copies, key)
    let (r, w) = byte_medians(find(calibration, key), 5)
    let expected = mib.to_double() * 1048576.0
    let rd = r * positive(read, "sector_scale") / 4.0
    let wr = w * positive(write, "sector_scale") / 4.0
    for (mode, bytes) in [("read", rd), ("write", wr)] {
      ensure_data(
        positive(check, "known_\{mode}_bytes") == expected &&
        positive(check, "calibrated_\{mode}_bytes") == bytes,
        "\{key}: \{mode} copy cross-check",
      )
      expect_near(
        bytes / expected - 1.0,
        number(check, "\{mode}_error_ratio"),
        key,
      )
    }
    rows.push({
      "mib": mib,
      "expected_per_direction": expected,
      "read_error_fraction": rd / expected - 1.0,
      "write_error_fraction": wr / expected - 1.0,
    })
  }
  rows
}

///|
fn memory_checks(
  r2 : Json,
  diagnostic : Json,
  work : Map[String, Json],
  read : Json,
  write : Json,
) -> (Array[Json], Array[Json]) raise BadData {
  let input = item(diagnostic, "byte_samples")
  ensure_data(
    input
    is {
      "domain": 6,
      "instances": 4,
      "columns": [
        "dram_read_bytes",
        "dram_write_bytes",
        "fb_subp0_read_sectors",
        "fb_subp0_write_sectors",
        "fb_subp1_read_sectors",
        "fb_subp1_write_sectors",
      ],
      ..
    } &&
    r2 is { "aliasIdentity": true, .. },
    "Unexpected memory domain or counter columns",
  )
  let copies = verify_transfers(
    r2,
    indexed(elements(input, "calibration"), "name"),
    item(r2, "byteCalibration"),
    read,
    write,
  )
  let records = indexed(elements(input, "operators"), "name")
  let table = indexed(elements(r2, "calibratedRequests"), "name")
  ensure_data(
    records.length() == 4 && table.length() == 4,
    "Expected four memory traces",
  )
  let requests : Array[Json] = []
  for name in ["add_contiguous", "add_strided", "grouped_swiglu", "large_gemm"] {
    let saved = find(table, name)
    let (r, w) = byte_medians(find(records, name), 3)
    let rd = r * positive(read, "sector_scale") / 4.0
    let wr = w * positive(write, "sector_scale") / 4.0
    let minimum = match name {
      "large_gemm" => 3.0 * 2048.0 * 2048.0 * 2.0
      "grouped_swiglu" => positive(find(work, name), "min_bytes")
      _ => positive(find(work, "add"), "min_bytes")
    }
    ensure_data(
      rd == positive(saved, "calibrated_read_request_bytes") &&
      wr == positive(saved, "calibrated_write_request_bytes") &&
      minimum == positive(saved, "min_bytes"),
      "\{name}: request bytes or logical minimum mismatch",
    )
    let total = rd + wr
    expect_near(total / minimum, positive(saved, "request_amplification"), name)
    requests.push({
      "name": name,
      "read_request_bytes": rd,
      "write_request_bytes": wr,
      "request_bytes": total,
      "min_bytes": minimum,
      "request_ratio": total / minimum,
    })
  }
  (copies, requests)
}
