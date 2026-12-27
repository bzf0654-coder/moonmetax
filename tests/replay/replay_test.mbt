///|
/// A small self-contained fixture. The two clocks deliberately disagree.
/// All values are synthetic, in microseconds.
fn replay_window(count : Int32, fault~ : String = "") -> Json {
  let legs : Array[Json] = []
  for i, label in ["C", "X", "X", "C"] {
    let is_x = label == "X"
    let samples : Array[Json] = []
    for j in 0..<count {
      if fault == "dropped" && i == 1 && j == 2 {
        continue
      }
      samples.push({
        "event_interval_us": if is_x {
          8
        } else {
          4
        },
        "synchronized_call_us": if fault == "zero" && i == 2 && j == 0 {
          0
        } else if !is_x {
          16
        } else if fault == "drift" {
          if i == 1 {
            3
          } else {
            13
          }
        } else {
          8
        },
      })
    }
    legs.push({
      "label": if fault == "order" && i == 2 {
        "C"
      } else {
        label
      },
      "samples": samples,
    })
  }
  {
    "legs": legs,
    "event_interval_us": {
      "C": 4,
      "X": 8,
      "speedup": if fault == "event" {
        2.0
      } else {
        0.5
      },
    },
    "synchronized_call_us": {
      "C": 16,
      "X": if fault == "aggregate" {
        7
      } else {
        8
      },
      "speedup": 2,
    },
  }
}

///|
fn measurement(
  five~ : String = "",
  twenty~ : String = "",
  passed~ : Bool = true,
) -> Json {
  {
    "artifact": "example",
    "status": "measured",
    "precision_after_timing": "passed_3_repeats",
    "both_windows_pass": passed,
    "windows": {
      "5": replay_window(5, fault=five),
      "20": replay_window(20, fault=twenty),
    },
  }
}

///|
test "empty records add no samples, event intervals never determine the synchronized verdict" {
  let empty : Json = { "artifact": "empty", "status": "empty_no_work" }
  let measured = measurement()
  let input : Json = { "results": [empty, measured] }
  let original = input.stringify()
  let output = @mx.replay(input)
  assert_eq(input.stringify(), original)
  assert_true(
    output
    is {
      "ok": true,
      "measured": 1,
      "samples": 100,
      "results": {
        "empty": { "status": "empty_no_work", .. },
        "example": {
          "both_windows_pass": true,
          "first20": {
            "event_interval_us": { "passes_drift": false, .. },
            "synchronized_call_us": { "passes_drift": true, .. },
            ..
          },
          ..
        },
        ..
      },
      ..
    },
  )
  assert_true(
    @mx.process(original, replay_timings=true).contains(
      "\"both_windows_pass\":true",
    ),
  )
}

///|
test "raw legs override a stale or optimistic two-window verdict" {
  for
    record in [
      measurement(five="drift", passed=false),
      measurement(twenty="drift", passed=false),
    ] {
    let output = @mx.replay({ "results": [record] })
    assert_true(
      output
      is {
        "results": { "example": { "both_windows_pass": false, .. }, .. },
        ..
      },
    )
  }
  for
    record in [
      measurement(five="drift"),
      measurement(twenty="drift"),
      measurement(passed=false),
    ] {
    let input : Json = { "results": [record] }
    let failure = @mx.process(input.stringify(), replay_timings=true)
    assert_true(failure.contains("both_windows_pass disagrees"))
  }
}

///|
test "replay validates every sample and both metrics in each window" {
  for
    (fault, reason) in [
      ("order", "C/X/X/C ordering"),
      ("dropped", "samples"),
      ("zero", "must be positive"),
      ("event", "event_interval_us.speedup"),
      ("aggregate", "synchronized_call_us.X"),
    ] {
    for record in [measurement(five=fault), measurement(twenty=fault)] {
      let input : Json = { "results": [record] }
      let error = @mx.process(input.stringify(), replay_timings=true)
      assert_true(
        error.contains("invalid_contract") && error.contains(reason),
        msg=error,
      )
    }
  }
}

///|
test "incomplete, unverified, duplicate and ambiguous replay records are rejected" {
  let empty : Json = { "artifact": "none", "status": "empty_no_work" }
  let malformed : Array[Json] = [
    {},
    { "results": [] },
    { "results": [empty, empty] },
    { "results": [{ "artifact": "miss", "status": "measured" }] },
    {
      "results": [
        {
          "artifact": "miss",
          "status": "measured",
          "precision_after_timing": "passed_3_repeats",
        },
      ],
    },
    { "results": [{ "artifact": "failed", "status": "failure" }] },
    {
      "results": [
        { "artifact": "none", "status": "empty_no_work", "windows": {} },
      ],
    },
  ]
  for input in malformed {
    assert_true(
      @mx.process(input.stringify(), replay_timings=true).contains(
        "invalid_contract",
      ),
    )
  }
  assert_true(
    @mx.process("{}", profile="{}", replay_timings=true).contains(
      "cannot use an analysis profile",
    ),
  )
}
