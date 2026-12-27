///|
/// Reconstruct the device envelope from two intervals. Summing durations
/// loses both the gap between serialized launches and concurrent execution.
priv struct IntervalPair {
  sum : Double
  span : Double
  busy : Double
  overlap : Double
}

///|
fn intervals(kernels : Array[Json], dual : Bool) -> IntervalPair raise BadData {
  guard kernels is [first, second] else {
    raise InvalidData("Expected exactly two kernel intervals")
  }
  let a = number(first, "start_us")
  let b = number(second, "start_us")
  let x = positive(first, "duration_us")
  let y = positive(second, "duration_us")
  let ea = a + x
  let eb = b + y
  ensure_data(
    a >= 0.0 && b >= 0.0 && ea > a && eb > b && ea.is_finite() && eb.is_finite(),
    "Invalid interval",
  )
  let u = number(first, "stream")
  let v = number(second, "stream")
  ensure_data(
    u >= 0.0 &&
    v >= 0.0 &&
    u == u.to_int().to_double() &&
    v == v.to_int().to_double() &&
    (u != v) == dual,
    "Wrong stream assignment",
  )
  let start = if a < b { a } else { b }
  let end = larger(ea, eb)
  let intersection = (if ea < eb { ea } else { eb }) - larger(a, b)
  let overlap = larger(0.0, intersection)
  ensure_data(
    dual || overlap == 0.0,
    "Overlapping intervals on the serial branch",
  )
  let busy = if overlap > 0.0 { end - start } else { ea - a + (eb - b) }
  { sum: x + y, span: end - start, busy, overlap, }
}

///|
fn overlap_stats(
  pairs : Array[IntervalPair],
  saved : Json,
) -> Json raise BadData {
  let overlap : Array[Double] = []
  let busy : Array[Double] = []
  let shares : Array[Double] = []
  let mut hits = 0
  for pair in pairs {
    if pair.overlap > 0.01 {
      hits += 1
    }
    overlap.push(pair.overlap)
    busy.push(pair.busy)
    shares.push(pair.overlap / pair.busy)
  }
  let total = pairs.length()
  ensure_data(
    total.to_double() == positive(saved, "total_calls") &&
    hits.to_double() == number(saved, "calls_with_overlap"),
    "Overlap count",
  )
  let mid = median(overlap)
  let union = median(busy)
  let share = median(shares)
  expect_near(mid, number(saved, "median_overlap_us"), "overlap")
  expect_near(union, positive(saved, "median_union_us"), "union")
  expect_near(
    share,
    number(saved, "median_overlap_over_union"),
    "overlap / union",
  )
  {
    "overlapping_calls": hits,
    "calls": total,
    "median_overlap_us": mid,
    "median_union_us": union,
    "median_fraction": share,
  }
}

///|
fn stream_window(row : Json, n : Int32) -> Json raise {
  let name = text(row, "name")
  let samples = elements(row, "samples")
  ensure_data(
    samples.length() == 100 && (n == 5 || n == 20),
    "\{name}: incomplete stream experiment",
  )
  let host : Array[Array[Double]] = []
  let span : Array[Array[Double]] = []
  let sum : Array[Array[Double]] = []
  let c : Array[IntervalPair] = []
  let x : Array[IntervalPair] = []
  let offset = if n == 5 { 0 } else { 20 }
  for i in 0..<4 {
    let label = label_at(i)
    let leg = "n\{n}-leg\{i}"
    let hs : Array[Double] = []
    let ss : Array[Double] = []
    let ts : Array[Double] = []
    for j in 0..<n {
      let s = samples[offset + i * n + j]
      let tag = "sample/\{name}/\{leg}/\{label}/\{j}"
      ensure_data(
        text(s, "leg") == leg &&
        text(s, "label") == label &&
        text(s, "tag") == tag,
        "\{tag}: stream order",
      )
      let pair = intervals(elements(s, "kernels"), label == "X")
      expect_near(pair.sum, positive(s, "task_sum_us"), "\{tag}.sum")
      expect_near(pair.span, positive(s, "task_span_us"), "\{tag}.span")
      expect_near(pair.overlap, number(s, "overlap_us"), "\{tag}.overlap")
      expect_near(pair.busy, positive(s, "union_us"), "\{tag}.union")
      if label == "C" {
        c.push(pair)
      } else {
        x.push(pair)
      }
      hs.push(positive(s, "synchronized_call_us"))
      ss.push(pair.span)
      ts.push(pair.sum)
    }
    host.push(hs)
    span.push(ss)
    sum.push(ts)
  }
  let elapsed = @mx.summarize_legs(span)
  let total = @mx.summarize_legs(sum)
  let wall = @mx.summarize_legs(host)
  for (key, value) in [("span", elapsed), ("sum", total), ("host", wall)] {
    check_pair(value, item(item(row, key), n.to_string()), "\{name}.\{key}")
  }
  let overlap : Json = if n == 20 {
    let stats = item(row, "overlap")
    {
      "serial": overlap_stats(c, item(stats, "C")),
      "dual": overlap_stats(x, item(stats, "X")),
    }
  } else {
    @json.null
  }
  { "host_us": wall, "span_us": elapsed, "sum_us": total, "overlap": overlap }
}

///|
fn timelines(r2 : Json) -> Array[Json] raise {
  let table = indexed(elements(r2, "streams"), "name")
  ensure_data(table.length() == 2, "Expected eager and graph stream controls")
  let out : Array[Json] = []
  for name in ["dual_eager_vs_serial", "dual_single_graph_vs_serial_graph"] {
    let row = find(table, name)
    out.push({
      "name": name,
      "first5": stream_window(row, 5),
      "first20": stream_window(row, 20),
    })
  }
  out
}
