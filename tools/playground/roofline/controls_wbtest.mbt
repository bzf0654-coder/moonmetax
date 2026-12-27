///|
fn kernel(stream : Int32, start : Double, duration : Double) -> Json {
  { "stream": stream, "start_us": start, "duration_us": duration }
}

///|
test "interleaved streams may overlap, touch or leave an idle gap" {
  let first = kernel(1, 10.0, 5.0)
  let cases = [
    (kernel(2, 12.0, 6.0), 8.0, 8.0, 3.0),
    (kernel(2, 11.0, 2.0), 5.0, 5.0, 2.0),
    (kernel(2, 15.0, 2.0), 7.0, 7.0, 0.0),
    (kernel(2, 17.0, 2.0), 9.0, 7.0, 0.0),
    (kernel(2, 7.0, 4.0), 8.0, 8.0, 1.0),
  ]
  for (second, span, busy, overlap) in cases {
    for order in [[first, second], [second, first]] {
      let pair = intervals(order, true)
      assert_eq(pair.span, span)
      assert_eq(pair.busy, busy)
      assert_eq(pair.overlap, overlap)
      assert_eq(pair.sum, busy + overlap)
    }
  }
}

///|
test "serialization cannot claim a second stream or an overlapping kernel" {
  let first = kernel(0, 0.0, 4.0)
  for
    (second, dual) in [
      (kernel(0, 2.0, 5.0), false),
      (kernel(1, 5.0, 1.0), false),
      (kernel(0, 5.0, 1.0), true),
      (kernel(1, 2.0, 0.0), true),
    ] {
    let failed = try {
      ignore(intervals([first, second], dual))
      false
    } catch {
      InvalidData(_) => true
    }
    assert_true(failed)
  }
  let control = intervals([first, kernel(0, 10.0, 3.0)], false)
  assert_eq(control.span, 13.0)
  assert_eq(control.sum, 7.0)
  assert_eq(control.overlap, 0.0)
}

///|
test "timeline counts exclude overlaps at the recorded 0.01 us threshold" {
  let pairs : Array[IntervalPair] = []
  for d in [0.0, 0.01, 0.02] {
    pairs.push({ sum: 2.0 + d, span: 2.0, busy: 2.0, overlap: d, })
  }
  let result = overlap_stats(pairs, {
    "total_calls": 3,
    "calls_with_overlap": 1,
    "median_overlap_us": 0.01,
    "median_union_us": 2,
    "median_overlap_over_union": 0.005,
  })
  assert_true(
    result is { "overlapping_calls": 1, "median_fraction": 0.005, .. },
  )
}

///|
test "a linear word conversion can have a nonzero intercept without proving HBM bytes" {
  let points : Array[Json] = []
  for mib in [64, 256, 512, 1024] {
    let bytes = mib.to_double() * 1048576.0
    points.push({
      "mib": mib,
      "known_bytes": bytes,
      "reported_bytes": bytes / 8.0 + 64.0,
    })
  }
  let r = fit(
    {
      "points": points,
      "fit": {
        "slope": 0.125,
        "intercept": 64,
        "inverse_slope": 8,
        "R_squared": 1,
      },
      "raw_sector_coefficient_bytes": 32,
    },
    "write",
  )
  assert_true(
    r
    is {
      "inverse_slope": 8,
      "intercept_bytes": 64,
      "physical_hbm_verified": false,
      ..
    },
  )
  for bad in [0, 1] {
    let broken = points.copy()
    if bad == 0 {
      broken[0] = points[1]
    } else {
      ignore(broken.pop())
    }
    let rejected = try {
      ignore(fit({ "points": broken }, "write"))
      false
    } catch {
      InvalidData(_) => true
    }
    assert_true(rejected)
  }
}

///|
test "cycles are paired per task before taking a median" {
  let samples : Array[Json] = []
  for (t, c) in [(1, 10), (2, 40), (3, 30), (4, 120), (5, 50)] {
    samples.push([t, c, c, c, c, c, c])
  }
  let (mhz, matched) = check_cycles(
    {
      "name": "no_mma",
      "domain": 1,
      "instances": 1,
      "expected_MMA": false,
      "samples": samples,
    },
    {
      "expected_MMA": false,
      "task_us": 3,
      "reported_cycles": 40,
      "active_cycles": 40,
      "all_tensor_equals_elapsed": true,
    },
  )
  assert_eq(mhz, 10.0)
  assert_true(mhz != 40.0 / 3.0 && matched)
}

///|
test "telemetry preserves an idle repeat and does not equate power with heat" {
  let phases : Array[Json] = []
  let band : Json = { "min": 1, "median": 2, "max": 3 }
  for
    name in [
      "idle_before_operators", "idle_before_operators", "anchor_copy_1024MiB", "operator_add_contiguous",
      "operator_add_strided", "sustained_bfloat16_8192", "sustained_current_large",
    ] {
    phases.push({
      "name": name,
      "samples": 2,
      "thermal_count": 0,
      "over_power_count": if name == "sustained_bfloat16_8192" {
        2
      } else {
        0
      },
      "power_W": band,
      "limit_W": band,
      "frequency_MHz": band,
      "temperature_C": band,
    })
  }
  let result = telemetry(phases)
  assert_true(
    result is { "samples": 14, "power_flags": 2, "thermal_flags": 0, .. },
  )
  assert_eq(elements(result, "phases").length(), 7)
}

///|
test "display precision never rounds a short reported time down to whole microseconds" {
  assert_eq(fixed(0.00692, 5), "0.00692")
  assert_eq(fixed(8.448, 3), "8.448")
  assert_eq(pct(0.9950284), "99.50%")
  assert_eq(fixed(-1.236, 2), "-1.24")
}
