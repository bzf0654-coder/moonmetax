///|
#cfg(target="js")
let host_args : Int32 = 2

///|
#cfg(not(target="js"))
let host_args : Int32 = 1

///|
/// Print the exact structural counts in a short table. The JSON mode
/// additionally carries the operator JSON for every accepted candidate.
fn display(report : Json) -> String {
  guard report
    is {
      "target": String(target),
      "baseline": String(reference),
      "status": String(status),
      "candidates": Array(options),
      "rejected": Array(rejected),
      ..
    } else {
    return report.stringify()
  }
  let output = [
    "# \{target} · \{status} · reference \{reference}",
    "",
    "| BMxBNxBK | Tiled FLOPs | Tensor B | Offset scan B | Slots | Shared B | Dominated by |",
    "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
  ]
  for row in options {
    guard row
      is {
        "id": String(id),
        "tiled_flops": flops,
        "accesses": { "tensor_bytes": tensors, "offset_scan_bytes": scan, .. },
        "scheduled_slots": slots,
        "shared_estimate_bytes": shared,
        "dominated_by": witness,
        ..
      } else {
      return report.stringify()
    }
    let tag = if witness is String(s) { s } else { "-" }
    output.push(
      "| \{id} | \{flops.stringify()} | \{tensors.stringify()} | \{scan.stringify()} | \{slots.stringify()} | \{shared.stringify()} | \{tag} |",
    )
  }
  output.push("")
  for row in rejected {
    if row is { "id": String(id), "reason": String(message), .. } {
      output.push("Rejected \{id} — \{message}")
    }
  }
  output.push(
    "Static comparison only. Use --json for complete metrics and operator inputs.",
  )
  output.join("\n")
}

///|
fn main {
  let args = @env.args()
  let count = args.length() - host_args
  let json = count == 2 && args[host_args + 1] == "--json"
  let usage = "Usage: moon run cmd/tiles --target wasm-gc -- (--example | JSON) [--json]"
  if count == 1 && args[host_args] == "--help" {
    println(usage)
    return
  }
  if count != 1 && !json {
    println(usage)
    @env.exit(2)
  }
  let raw = args[host_args]
  let response = @demo.compare_tiles(
    if raw == "--example" {
      @demo.sample_tiles()
    } else {
      raw
    },
  )
  let report = try! @json.parse(response[:])
  if !(report is { "ok": true, .. }) {
    println(response)
    @env.exit(1)
  }
  println(if json { response } else { display(report) })
}
