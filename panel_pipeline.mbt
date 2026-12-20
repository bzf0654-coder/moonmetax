///|
/// Only the two-page pipeline has a C500 prototype timing. The three-page
/// choices use the same K64 layout and are explicitly opt-in.
priv enum PanelPipeline {
  DoubleBuffer
  TripleBuffer
  TriplePrefetch
}

///|
fn panel_pipeline(spec : Json) -> PanelPipeline raise CompileError {
  if field(spec, "panel_pipeline") is None {
    return DoubleBuffer
  }
  if string_field(spec, "implementation", "") != "maca_mma" {
    invalid("panel_pipeline requires maca_mma")
  }
  match string_field(spec, "panel_pipeline", "") {
    "double" => DoubleBuffer
    "triple" | "triple_prefetch" as name => {
      if string_field(spec, "panel_layout", "paired") != "paired" {
        invalid("three-page pipelines require the paired layout")
      }
      if name == "triple" {
        TripleBuffer
      } else {
        TriplePrefetch
      }
    }
    _ => {
      invalid("panel_pipeline must be double, triple or triple_prefetch")
      DoubleBuffer
    }
  }
}

///|
fn pipeline_name(pipeline : PanelPipeline) -> String {
  match pipeline {
    DoubleBuffer => "double"
    TripleBuffer => "triple"
    TriplePrefetch => "triple_prefetch"
  }
}

///|
/// Shared memory holds at most three complete 20 KiB A tiles. Each phase
/// publishes one or two new pages disjoint from the pages still being read.
/// A pair of adjacent phases has room for at most three tiles in total.
fn panel_publications(steps : Int32, triple : Bool) -> Int32 {
  if triple {
    (2 * steps + 1) / 3
  } else {
    steps
  }
}

///|
priv struct PanelPhase {
  page : Int32
  prefetch : Bool
  cleanup : Bool
}

///|
/// At page 0 only page 2 is free. The barrier in page 1 makes page 2
/// readable and releases both pages 0 and 1 for the following pair.
/// Prefetching moves a global load only. Its value stays in registers
/// until the barrier has released the destination.
fn emit_triple_transfer(
  lines : Array[String],
  i : Int32,
  p : PanelPhase,
  pad : String,
) -> Unit {
  let first_load = p.page == 0 ||
    (p.page == 1 && p.prefetch) ||
    (p.page == 2 && !p.prefetch)
  let pair = p.page == 2 && !p.cleanup
  let batch : Array[String] = []
  if first_load && i <= 11 && i % 5 == 1 {
    panel_load_a(batch, i / 5, false)
  } else if pair && i >= 4 && i <= 14 && i % 5 == 4 {
    panel_load_a(batch, (i - 4) / 5, true)
  } else if p.page != 1 && i >= 36 && i <= 56 && i % 5 == 1 {
    batch.push(
      panel_stage((i - 36) / 5, if p.page == 0 { 2 } else { 0 }, false),
    )
  } else if pair && i >= 39 && i <= 59 && i % 5 == 4 {
    batch.push(panel_stage((i - 39) / 5, 1, true))
  }
  if batch.length() > 0 {
    let fence = pad + "asm volatile(\";\");"
    lines.push(fence)
    for s in batch {
      if p.cleanup && p.page != 2 {
        lines.push(pad + "if constexpr (remain>=\{p.page+3}) { \{s} }")
      } else {
        lines.push(pad + s)
      }
    }
    lines.push(fence)
  }
}

///|
/// Reserve one panel for the ordinary drain. Up to three more transitions
/// handle all K64 remainders, including K=64 without any lookahead.
fn emit_triple_loop(lines : Array[String], prefetch : Bool) -> Unit {
  let header =
    #|    constexpr int cycles=steps>=2?(steps-2)/3:0;
    #|    constexpr int remain=steps-3*cycles;
    #|    #pragma unroll 1
    #|    for(int triple=0;triple<cycles;triple++){
  lines.push(header)
  for cleanup in [false, true] {
    for page in 0..<3 {
      if cleanup {
        lines.push("    if constexpr (remain>=\{page+2}){")
      }
      lines.push("        { // Consume panel \{page}; next panel \{(page+1)%3}")
      panel_body(lines, false, Some({ page, prefetch, cleanup, }))
      lines.push("        }")
      if cleanup {
        lines.push("    }")
      }
    }
    if !cleanup {
      lines.push("    }")
    }
  }
}

///|
/// Logical instruction operands for the selected native path. A is read
/// by each column block and B by each row block. Clamped A rows still load.
fn panel_traffic(op : Operator, pipeline : PanelPipeline) -> Json {
  let triple = !(pipeline is DoubleBuffer)
  let steps = op.k / 64
  let blocks = ceil_div(op.m, 160).to_double() * (op.n / 256).to_double()
  let panels = blocks * steps.to_double()
  let a = panels * 20480.0
  let b = panels * 32768.0
  let out = op.m.to_double() * op.n.to_double() * 2.0
  let publications = panel_publications(steps, triple)
  {
    "pipeline": pipeline_name(pipeline),
    "shared_pages": if triple {
      3
    } else {
      2
    },
    "page_stride_bytes": if triple {
      20480
    } else {
      32768
    },
    "steps_per_block": steps,
    "publications_per_block": publications,
    "total_publications": blocks * publications.to_double(),
    "mma_per_wave": 80 * steps,
    "wave_mma_instructions": panels * 640.0,
    "a_load_bytes": a,
    "b_load_bytes": b,
    "output_store_bytes": out,
    "global_operand_bytes": a + b + out,
    "shared_store_bytes": a,
    "shared_load_bytes": a * 8.0,
    "measured": false,
    "note": "Source-level operand bytes include repeated tiles and clamped A rows. They do not measure cache, HBM traffic or device time.",
  }
}
