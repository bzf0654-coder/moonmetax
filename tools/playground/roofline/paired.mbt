///|
/// C and X have different meanings in the layout diagnostic, the SwiGLU
/// controls and the formal eager suite. Never merge samples across suites.
priv struct Window {
  task : @mx.TimingSummary
  host : @mx.TimingSummary
  enqueue : @mx.TimingSummary
  registers_c : Double
  registers_x : Double
}

///|
fn Window::as_json(self : Window) -> Json {
  {
    "task_us": self.task,
    "host_us": self.host,
    "enqueue_us": self.enqueue,
    "registers": [self.registers_c, self.registers_x],
    "task_x_over_c": self.task.candidate_us / self.task.baseline_us,
    "host_x_over_c": self.host.candidate_us / self.host.baseline_us,
  }
}

///|
fn check_pair(
  pair : @mx.TimingSummary,
  saved : Json,
  label : String,
) -> Unit raise BadData {
  expect_near(pair.baseline_us, positive(saved, "C"), "\{label}.C")
  expect_near(pair.candidate_us, positive(saved, "X"), "\{label}.X")
  expect_near(
    pair.candidate_us / pair.baseline_us,
    positive(saved, "ratio_X_over_C"),
    "\{label}.ratio",
  )
}

///|
fn label_at(index : Int32) -> String {
  if index == 0 || index == 3 {
    "C"
  } else {
    "X"
  }
}

///|
fn read_window(legs : Array[Json], n : Int32, name : String) -> Window raise {
  ensure_data(
    (n == 5 || n == 20) && legs.length() == 8,
    "\{name}: need both four-leg windows",
  )
  let tasks : Array[Array[Double]] = []
  let host : Array[Array[Double]] = []
  let enqueue : Array[Array[Double]] = []
  let regs : Map[String, Double] = Map([])
  let offset = if n == 5 { 0 } else { 4 }
  for i in 0..<4 {
    let leg = legs[offset + i]
    let label = label_at(i)
    let id = "n\{n}-leg\{i}"
    let scope = "\{name}.\{id}"
    ensure_data(
      text(leg, "leg") == id && text(leg, "label") == label,
      "\{scope}: invalid C/X/X/C order",
    )
    let rows = elements(leg, "rows")
    ensure_data(
      rows.length() == n,
      "\{scope}: missing samples or extra samples",
    )
    let ts : Array[Double] = []
    let hs : Array[Double] = []
    let es : Array[Double] = []
    for j, row in rows {
      guard row is [Number(t, ..), Number(h, ..), Number(e, ..), Number(r, ..)] &&
        t.is_finite() &&
        h.is_finite() &&
        e.is_finite() &&
        r.is_finite() &&
        t > 0.0 &&
        h > 0.0 &&
        e > 0.0 &&
        r > 0.0 &&
        r == r.to_int().to_double() else {
        raise InvalidData(
          "\{scope}[\{j}]: expected positive task, host, enqueue and register count",
        )
      }
      ensure_data(
        regs.get(label).unwrap_or(r) == r,
        "\{scope}[\{j}]: register count changed",
      )
      regs[label] = r
      ts.push(t)
      hs.push(h)
      es.push(e)
    }
    tasks.push(ts)
    host.push(hs)
    enqueue.push(es)
  }
  {
    task: @mx.summarize_legs(tasks),
    host: @mx.summarize_legs(host),
    enqueue: @mx.summarize_legs(enqueue),
    registers_c: regs["C"],
    registers_x: regs["X"],
  }
}

///|
fn paired(row : Json, archived : Json) -> (Window, Window) raise {
  let name = text(row, "name")
  let legs = elements(row, "legs")
  let five = read_window(legs, 5, name)
  let twenty = read_window(legs, 20, name)
  ensure_data(
    five.registers_c == twenty.registers_c &&
    five.registers_x == twenty.registers_x,
    "\{name}: registers differ between windows",
  )
  for (key, window) in [("5", five), ("20", twenty)] {
    check_pair(
      window.task,
      item(item(archived, "task"), key),
      "\{name}.task[\{key}]",
    )
    check_pair(
      window.host,
      item(item(archived, "host"), key),
      "\{name}.host[\{key}]",
    )
  }
  (five, twenty)
}

///|
/// Validate that the input really was contiguous or step-two, including
/// padded row strides. Delay ratios are not physical byte amplification.
fn strides(record : Json, op : @mx.Operator) -> Unit raise BadData {
  let width = match op.kind {
    Matmul | GroupedMatmul(..) => op.k
    _ => op.n
  }
  let ok = match elements(record, "x_strides") {
    [[1], [2]] => op.m == 1
    [[Number(a, ..), 1], [Number(b, ..), 2]] =>
      a == width.to_double() &&
      b >= width.to_double() * 2.0 &&
      b == b.to_int().to_double()
    _ => false
  }
  ensure_data(ok, "Expected contiguous and step-two inputs")
}

///|
fn compare_tiles(
  rows : Array[Json],
  reported : Array[Json],
  base : Json,
) -> Array[Json] raise {
  let reference = indexed(reported, "name")
  let records = indexed(rows, "name")
  ensure_data(
    records.length() == 2 && reference.length() == 2,
    "Expected two SwiGLU controls",
  )
  let results : Array[Json] = []
  let original = @mx.decode_operator(item(base, "specification"))
  let original_work = @mx.workload(original)
  for name in ["swiglu_no_empty", "swiglu_smaller_tiles"] {
    let record = find(records, name)
    let saved = find(reference, name)
    ensure_data(
      record
      is {
        "equal_effective_flops": true,
        "same_logical_operands": true,
        "precision": "passed_3_per_method",
        ..
      } &&
      text(record, "source_sha256") == text(saved, "source_sha256") &&
      text(record, "original_sha256") == text(base, "source_sha256"),
      "\{name}: unmatched control",
    )
    let candidate = @mx.decode_operator(item(record, "specification"))
    let schedule = @mx.plan(candidate, @mx.c550())
    let work = @mx.workload(candidate)
    ensure_data(
      candidate.kind is GroupedMatmul(swiglu~) &&
      swiglu &&
      candidate.dtype == original.dtype &&
      candidate.m == original.m &&
      candidate.n == original.n &&
      candidate.k == original.k &&
      work.matrix_flops == original_work.matrix_flops,
      "\{name}: changed mathematical work",
    )
    let s = item(saved, "schedule")
    ensure_data(
      number(s, "block_m") == schedule.block_m.to_double() &&
      number(s, "block_n") == schedule.block_n.to_double() &&
      number(s, "block_k") == schedule.block_k.to_double(),
      "\{name}: tile mismatch",
    )
    let groups = if name == "swiglu_no_empty" {
      original.groups - 1
    } else {
      original.groups
    }
    ensure_data(candidate.groups == groups, "\{name}: group count changed")
    let (five, twenty) = paired(record, saved)
    let resources = item(saved, "resources")
    ensure_data(
      twenty.registers_c == positive(item(resources, "C"), "registers") &&
      twenty.registers_x == positive(item(resources, "X"), "registers"),
      "\{name}: resource mismatch",
    )
    results.push({
      "name": name,
      "candidate_groups": groups,
      "matrix_flops": work.matrix_flops,
      "tile": [schedule.block_m, schedule.block_n, schedule.block_k],
      "first5": five.as_json(),
      "first20": twenty.as_json(),
    })
  }
  results
}
