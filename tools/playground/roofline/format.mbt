///|
/// Compact text output for a terminal or a saved Markdown report. The JSON
/// form keeps full precision even for work well below a microsecond.
fn fixed(value : Double, digits : Int32) -> String {
  let mut scale = 1L
  for _ in 0..<digits {
    scale *= 10L
  }
  let units = (value.abs() * scale.to_double() + 0.5).to_int64()
  let fraction = (units % scale).to_string()
  let sign = if value < 0.0 { "-" } else { "" }
  let padding = "0".repeat(digits - fraction.length())
  "\{sign}\{units/scale}.\{padding}\{fraction}"
}

///|
fn pct(ratio : Double) -> String {
  fixed(ratio * 100.0, 2) + "%"
}

///|
pub fn format_report(report : Json) -> String raise {
  let a = item(report, "anchors")
  let lines = [
    "# C550 · 25% partition · historical diagnostics",
    "",
    "Sustained copy \{fixed(number(a,"copy_GBps"),2)} GB/s, FP16 \{fixed(number(a,"fp16_TFLOPS"),2)} TFLOP/s, BF16 \{fixed(number(a,"bf16_TFLOPS"),2)} TFLOP/s, FP32 FMA \{fixed(number(a,"vector_fma_TFLOPS"),2)} TFLOP/s.",
    "Empty eager call \{fixed(number(a,"empty_eager_us"),3)} us. Rates use device task duration only.",
    "",
    "| Case | FLOPs | Min B | Roof us | Contiguous us | Step-2 us | Roof / C | Roof / X | X / C |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
  ]
  for row in elements(report, "operators") {
    let name = text(row, "name")
    if row is { "status": "NoWork", .. } {
      lines.push("| \{name} | 0 | 0 | NoWork | - | - | - | - | - |")
      continue
    }
    let work = item(row, "work")
    let layout = item(row, "layout")
    let c = item(layout, "contiguous")
    let x = item(layout, "step2")
    let roof = number(item(row, "roof"), "roof_us")
    let t = number(c, "task_us")
    let u = number(x, "task_us")
    lines.push(
      "| \{name} | \{number(work,"effective_flops")} | \{number(work,"min_bytes")} | \{fixed(roof,5)} | \{fixed(t,3)} | \{fixed(u,3)} | \{pct(roof/t)} | \{pct(roof/u)} | \{fixed(u/t,3)} |",
    )
  }
  lines.push("")
  lines.push(
    "C and X here are profiled layout controls. Their ratio is a timing ratio, not measured HBM traffic.",
  )
  lines.push(
    "See --json for distinct eager comparisons, first-five and first-twenty windows, counters, power and timelines.",
  )
  lines.join("\n")
}
