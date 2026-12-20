///|
/// Summary of two C and two X legs. first and drift are diagnostics. Neither
/// changes the samples used to compute the reported C/X ratio.
#derive(ToJson)
pub struct TimingSummary {
  baseline_us : Double
  candidate_us : Double
  speedup : Double
  first_c_us : Double
  first_x_us : Double
  c_drift_fraction : Double
  x_drift_fraction : Double
  gain_us : Double
  max_drift_us : Double
  passes_drift : Bool
}

///|
pub extend TimingSummary with @json.ToJson::{to_json}

///|
fn leg_statistic(
  samples : Array[Double],
  count : Int32,
) -> Double raise CompileError {
  if samples.length() != count {
    invalid("leg must contain exactly \{count} observations")
  }
  for t in samples {
    if !t.is_finite() || t <= 0.0 {
      invalid("timings must be finite and positive")
    }
  }
  if count == 5 {
    samples.fold(init=0.0, fn(sum, t) { sum + t / 5.0 })
  } else {
    let sorted = samples.copy()
    sorted.sort()
    sorted[9] / 2.0 + sorted[10] / 2.0
  }
}

///|
/// The input order is C, X, X, C. Use two independent calls for the five
/// and twenty sample windows. Never truncate a twenty-sample leg to five.
pub fn summarize_legs(
  legs : Array[Array[Double]],
) -> TimingSummary raise CompileError {
  if legs.length() != 4 {
    invalid("expected four C/X/X/C legs")
  }
  let count = legs[0].length()
  if count != 5 && count != 20 {
    invalid("window must contain 5 or 20 samples per leg")
  }
  let c1 = leg_statistic(legs[0], count)
  let x1 = leg_statistic(legs[1], count)
  let x2 = leg_statistic(legs[2], count)
  let c2 = leg_statistic(legs[3], count)
  let baseline_us = c1 / 2.0 + c2 / 2.0
  let candidate_us = x1 / 2.0 + x2 / 2.0
  let speedup = baseline_us / candidate_us
  let c_drift_fraction = c2 / c1 - 1.0
  let x_drift_fraction = x2 / x1 - 1.0
  let gain_us = baseline_us - candidate_us
  let c_drift = (c1 - c2).abs()
  let x_drift = (x1 - x2).abs()
  let max_drift_us = if c_drift > x_drift { c_drift } else { x_drift }
  if !speedup.is_finite() ||
    !c_drift_fraction.is_finite() ||
    !x_drift_fraction.is_finite() ||
    speedup <= 0.0 {
    invalid("timing ratio outside representable range")
  }
  {
    baseline_us,
    candidate_us,
    speedup,
    first_c_us: legs[0][0],
    first_x_us: legs[1][0],
    c_drift_fraction,
    x_drift_fraction,
    gain_us,
    max_drift_us,
    passes_drift: gain_us > max_drift_us && x1 < baseline_us && x2 < baseline_us,
  }
}

///|
fn check_aggregate(
  record : Json,
  key : String,
  actual : Double,
  path : String,
) -> Unit raise CompileError {
  let saved = double_field(record, key, -1.0)
  if saved <= 0.0 || (saved - actual).abs() > actual * 1.0e-10 {
    invalid("\{path}.\{key} disagrees with raw samples")
  }
}

///|
fn replay_window(
  windows : Json,
  count : Int32,
  artifact : String,
) -> (Json, Bool) raise CompileError {
  let path = "\{artifact}.windows.\{count}"
  let window = field(windows, count.to_string()).unwrap_or(@json.null)
  let legs = match field(window, "legs") {
    Some(Array(legs)) if legs.length() == 4 => legs
    _ => raise Invalid("\{path} must have four legs")
  }
  let labels = ["C", "X", "X", "C"]
  let results : Map[String, Json] = Map([])
  let mut sync_passed = false
  for metric in ["event_interval_us", "synchronized_call_us"] {
    let all_samples = []
    for i, leg in legs {
      if string_field(leg, "label", "") != labels[i] {
        invalid("\{path}.legs[\{i}] violates C/X/X/C ordering")
      }
      let times = []
      match field(leg, "samples") {
        Some(Array(xs)) if xs.length() == count =>
          for j, x in xs {
            let t = double_field(x, metric, -1.0)
            if t <= 0.0 {
              invalid(
                "\{path}.legs[\{i}].samples[\{j}].\{metric} must be positive",
              )
            }
            times.push(t)
          }
        _ => invalid("\{path}.legs[\{i}] expected \{count} samples")
      }
      all_samples.push(times)
    }
    let s = summarize_legs(all_samples)
    let recorded = field(window, metric).unwrap_or(@json.null)
    check_aggregate(recorded, "C", s.baseline_us, "\{path}.\{metric}")
    check_aggregate(recorded, "X", s.candidate_us, "\{path}.\{metric}")
    check_aggregate(recorded, "speedup", s.speedup, "\{path}.\{metric}")
    if metric == "synchronized_call_us" {
      sync_passed = s.passes_drift
    }
    results[metric] = s.to_json()
  }
  (Json::object(results), sync_passed)
}

///|
/// Audit existing device_benchmark.py records. Event intervals include
/// queue gaps and are deliberately kept separate from synchronized calls.
pub fn replay(report : Json) -> Json raise CompileError {
  let records = match field(report, "results") {
    Some(Array(records)) if records.length() > 0 => records
    _ => raise Invalid("nonempty results array required")
  }
  let results : Map[String, Json] = Map([])
  let mut measured = 0
  for record in records {
    let name = string_field(record, "artifact", "")
    if name == "" || results.contains(name) {
      invalid("missing or duplicate artifact '\{name}'")
    }
    match string_field(record, "status", "") {
      "empty_no_work" => {
        if field(record, "windows") is Some(_) {
          invalid("\{name} empty record has timings")
        }
        results[name] = { "status": "empty_no_work" }
      }
      "measured" => {
        if string_field(record, "precision_after_timing", "") !=
          "passed_3_repeats" {
          invalid("\{name} missing successful post-timing checks")
        }
        let windows = field(record, "windows").unwrap_or(@json.null)
        let (first5, five_ok) = replay_window(windows, 5, name)
        let (first20, twenty_ok) = replay_window(windows, 20, name)
        let both = five_ok && twenty_ok
        match field(record, "both_windows_pass") {
          None => ()
          Some(True) if both => ()
          Some(False) if !both => ()
          _ =>
            invalid(
              "\{name}.both_windows_pass disagrees with synchronized legs",
            )
        }
        results[name] = {
          "status": "measured",
          "first5": first5,
          "first20": first20,
          "both_windows_pass": both,
        }
        measured += 1
      }
      _ => invalid("\{name} measurement incomplete or failed")
    }
  }
  {
    "ok": true,
    "measured": measured,
    "samples": measured * 4 * (5 + 20),
    "results": Json::object(results),
  }
}
