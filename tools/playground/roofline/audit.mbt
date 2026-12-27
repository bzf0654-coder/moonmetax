///|
/// Bundle data from the same C550 experiment. There are three distinct
/// comparisons: old PyTorch vs generated eager calls, contiguous vs step-2,
/// and two SwiGLU controls. Source identity is checked before joining rows.
let cases : ReadOnlyArray[String] = [
  "add", "constant_reduce", "empty_grouped", "fp16_matmul", "grouped", "grouped_persistent",
  "grouped_swiglu", "matmul", "mean_square", "persistent_multiwave", "rmsnorm", "row_sum",
  "transpose",
]

///|
fn verify_contract(
  name : String,
  contract : Json,
  old : Json,
  saved : Json,
) -> @mx.Operator raise {
  let src = text(contract, "source_sha256")
  ensure_data(
    src.length() == 64 &&
    text(saved, "source_sha256") == src &&
    text(old, "source_sha256") == src,
    "\{name}: source mismatch",
  )
  let spec = item(contract, "specification")
  let op = @mx.decode_operator(spec)
  let current = @mx.compile(spec)
  ensure_data(
    text(current, "kind") == text(saved, "kind") &&
    text(contract, "dtype") == text(current, "dtype") &&
    text(contract, "target") == "metax-c550" &&
    text(current, "target") == "metax-c550",
    "\{name}: device or operation mismatch",
  )
  for key in ["shape", "dtype"] {
    for row in [saved, old, contract] {
      ensure_data(
        item(current, key) == item(row, key),
        "\{name}: \{key} mismatch",
      )
    }
  }
  let schedule = item(current, "schedule")
  ensure_data(
    text(schedule, "mode") == text(contract, "mode"),
    "\{name}: scheduling mismatch",
  )
  for key in ["block_m", "block_n", "block_k", "num_warps", "num_stages"] {
    ensure_data(
      number(schedule, key) == number(contract, key),
      "\{name}: \{key} mismatch",
    )
  }
  for key in ["compute_units", "warp_size"] {
    ensure_data(
      positive(current, key) == positive(contract, key),
      "\{name}: \{key} mismatch",
    )
  }
  op
}

///|
fn check_formal(
  original : Json,
  contract : Json,
  name : String,
) -> Bool raise BadData {
  let same = text(original, "source_sha256") == text(contract, "source_sha256")
  // The two dense kernels changed after the original benchmark. Keep
  // their historical comparison visible without assigning it to the new code.
  let historical = name == "matmul" || name == "fp16_matmul"
  ensure_data(same != historical, "\{name}: unexpected formal source identity")
  if historical {
    ensure_data(
      text(original, "source_sha256") ==
      "2bfef618046b2c68a9e2ca963b7af0b3d8abdee133659ce93264035f1c48dbb0",
      "\{name}: unknown historical kernel",
    )
  }
  ensure_data(
    item(original, "specification") == item(contract, "specification"),
    "\{name}: eager input specification",
  )
  same
}

///|
fn case_report(
  name : String,
  contract : Json,
  old : Json,
  saved : Json,
  layout : Json,
  formal : Json,
  original : Json,
  scales : Scales,
) -> Json raise {
  let op = verify_contract(name, contract, old, saved)
  let lengths = item(old, "group_lengths")
  ensure_data(
    lengths == item(saved, "group_lengths"),
    "\{name}: offsets changed",
  )
  let w = compute_work(op, lengths)
  verify_work(w, old, name)
  verify_work(w, saved, name)
  let source = text(contract, "source_sha256")
  if op.m == 0 {
    ensure_data(
      name == "empty_grouped" &&
      layout is { "status": "NoWork", .. } &&
      saved is { "status": "NoWork", "measurements": Null, .. } &&
      formal is { "status": "empty_no_work", .. } &&
      !(layout is { "legs": _, .. }),
      "Empty case cannot carry timing data",
    )
    return {
      "name": name,
      "status": "NoWork",
      "work": w.as_json(),
      "shape": item(contract, "shape"),
      "dtype": text(contract, "dtype"),
      "source_sha256": source,
      "layout": @json.null,
      "eager": @json.null,
      "roof": @json.null,
    }
  }
  ensure_data(
    layout
    is { "same_logical_values": true, "precision": "passed_3_per_layout", .. } &&
    saved is { "same_values": true, .. } &&
    item(contract, "shape") == item(layout, "shape") &&
    text(layout, "dtype") == text(contract, "dtype") &&
    text(layout, "source_sha256") == source,
    "\{name}: unverified layout pair",
  )
  strides(layout, op)
  let same = check_formal(original, contract, name)
  let dtype = text(contract, "dtype")
  let (five, twenty) = paired(layout, saved)
  let r = roof(w, dtype, scales)
  expect_near(r.math_us, number(saved, "math_reference_us"), "\{name}.compute")
  expect_near(
    r.memory_us,
    number(saved, "memory_reference_us"),
    "\{name}.memory",
  )
  expect_near(
    larger(r.memory_us, r.math_us),
    number(saved, "roof_reference_us"),
    "\{name}.roof",
  )
  let reference = item(saved, "measurements")
  let c = rates(
    w,
    r,
    scales,
    twenty.task.baseline_us,
    twenty.host.baseline_us,
    item(reference, "C"),
  )
  let x = rates(
    w,
    r,
    scales,
    twenty.task.candidate_us,
    twenty.host.candidate_us,
    item(reference, "X"),
  )
  {
    "name": name,
    "status": "diagnostic",
    "dtype": dtype,
    "shape": item(contract, "shape"),
    "source_sha256": source,
    "work": w.as_json(),
    "roof": r.as_json(),
    "layout": {
      "x_strides": item(layout, "x_strides"),
      "first5": five.as_json(),
      "first20": twenty.as_json(),
      "contiguous": c,
      "step2": x,
    },
    "eager": {
      "source_match": same,
      "source_sha256": text(original, "source_sha256"),
      "baseline": text(original, "baseline"),
      "entry": text(original, "entry"),
      "first5": item(formal, "first5"),
      "first20": item(formal, "first20"),
      "both_windows_pass": item(formal, "both_windows_pass"),
    },
  }
}

///|
/// Recompute a fixed historical suite using the public compiler and raw
/// samples. Never report fresh GPU results or silently infer missing fields.
pub fn audit(
  contracts : Json,
  eager : Json,
  first : Json,
  second : Json,
  diagnostic : Json,
) -> Json raise {
  ensure_data(
    diagnostic
    is {
      "format": "moonmetax/c550-layout-v1",
      "target": "metax-c550",
      "columns": ["task_us", "synchronized_call_us", "enqueue_us", "registers"],
      ..
    },
    "Wrong layout version, device or units",
  )
  let scales = calibrate(first, second)
  let prior = indexed(elements(first, "workloads"), "name")
  let saved = indexed(elements(second, "operators"), "name")
  let layout = indexed(elements(diagnostic, "records"), "name")
  let original = indexed(elements(eager, "results"), "artifact")
  guard contracts is Object(metadata) else {
    raise InvalidData("Expected C550 contracts")
  }
  for group in [metadata, prior, saved, layout, original] {
    ensure_data(
      group.length() == cases.length(),
      "C550 suite requires all 13 cases",
    )
  }
  let formal = @mx.replay(eager)
  ensure_data(
    formal is { "measured": 12, "samples": 1200, .. },
    "Eager timeline incomplete",
  )
  let checked = item(formal, "results")
  let rows : Array[Json] = []
  for name in cases {
    rows.push(
      case_report(
        name,
        find(metadata, name),
        find(prior, name),
        find(saved, name),
        find(layout, name),
        item(checked, name),
        find(original, name),
        scales,
      ),
    )
  }
  let power = telemetry(elements(second, "power"))
  ensure_data(
    elements(power, "phases").length() == 31 &&
    number(power, "samples") == 376.0,
    "Incomplete power timeline",
  )
  let controls = compare_tiles(
    elements(diagnostic, "controls"),
    elements(second, "controls"),
    find(metadata, "grouped_swiglu"),
  )
  {
    "ok": true,
    "device": "metax-c550",
    "partition_percent": 25,
    "scope": "historical, no new device execution",
    "counts": {
      "cases": rows.length(),
      "eager_calls": number(formal, "samples"),
      "layout_calls": 1200,
      "control_calls": controls.length() * 100,
      "timeline_calls": 200,
    },
    "anchors": scales.as_json(),
    "operators": rows,
    "swiglu_controls": controls,
    "streams": timelines(second),
    "counters": counters(second, diagnostic, saved),
    "power": power,
  }
}
