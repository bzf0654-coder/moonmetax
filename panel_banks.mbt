///|
/// Address in 8-byte units within a 20 KiB A panel. Each logical K group
/// holds four BF16 values from one row. Two rows 16 apart form one vector.
fn panel_slot(row : Int32, q : Int32, use_xor : Bool) -> Int32 {
  let half = row / 16 % 2
  let base = q / 4 * 640 + row / 32 * 128
  if use_xor {
    let x = (row ^ (row << 3) ^ ((row >> 1) & 1) ^ q) & 15
    let g = (q % 4) ^ ((row >> 2) & 1)
    base + 32 * g + 2 * x + (half ^ (q / 8))
  } else {
    base + 32 * (q % 4) + 2 * ((row + q) % 16) + half
  }
}

///|
/// Each thread issues four writes from two 16-byte global vectors plus
/// one 8-byte write for the final 32 rows. Walk the instructions separately.
fn panel_store_slot(t : Int32, j : Int32, use_xor : Bool) -> Int32 {
  if j == 4 {
    panel_slot(128 + t / 16, t % 16, use_xor)
  } else {
    panel_slot(64 * (j / 2) + t / 8, 2 * (t % 8) + j % 2, use_xor)
  }
}

///|
/// A 16-byte load consumes both halves. Its address is the aligned cell base.
fn panel_vector_slot(t : Int32, j : Int32, use_xor : Bool) -> Int32 {
  let row = j % 5 * 32 + t % 16
  let q = j / 5 * 4 + t % 64 / 16
  panel_slot(row, q, use_xor) / 2 * 2
}

///|
/// For a hypothetical bank configuration count the most requested bank in
/// each aligned lane group. Ratios compare with uniform service of the same
/// vector width. There is no conversion to a cycle count or device duration.
fn panel_demand(
  use_xor : Bool,
  store : Bool,
  banks : Int32,
  unit : Int32,
  lanes : Int32,
) -> (Double, Double) {
  let words = (if store { 8 } else { 16 }) / unit
  let ideal = ceil_div(lanes * words, banks)
  let instructions = if store { 5 } else { 20 }
  let counts = Array::make(banks, 0)
  let mut total = 0
  let mut worst = 0
  for j in 0..<instructions {
    for group in 0..<(512 / lanes) {
      let mut peak = 0
      for b in 0..<banks {
        counts[b] = 0
      }
      for i in 0..<lanes {
        let t = group * lanes + i
        let slot = if store {
          panel_store_slot(t, j, use_xor)
        } else {
          panel_vector_slot(t, j, use_xor)
        }
        for w in 0..<words {
          let b = (slot * (8 / unit) + w) % banks
          counts[b] += 1
          if counts[b] > peak {
            peak = counts[b]
          }
        }
      }
      total += peak
      if peak > worst {
        worst = peak
      }
    }
  }
  (
    total.to_double() / (instructions * (512 / lanes) * ideal).to_double(),
    worst.to_double() / ideal.to_double(),
  )
}

///|
fn panel_bank_model(layout : String) -> Json {
  let scenarios : Array[Json] = []
  for lanes in [8, 16, 32, 64] {
    for banks in [32, 64] {
      for unit in [4, 8] {
        let (ws, wm) = panel_demand(layout == "xor", true, banks, unit, lanes)
        let (rs, rm) = panel_demand(layout == "xor", false, banks, unit, lanes)
        scenarios.push({
          "lanes": lanes,
          "banks": banks,
          "bank_bytes": unit,
          "write_mean": ws,
          "write_max": wm,
          "read_mean": rs,
          "read_max": rm,
        })
      }
    }
  }
  {
    "layout": layout,
    "scope": "one A panel per block and K64 step",
    "metric": "peak requests per bank divided by minimum possible peak per instruction and lane group",
    "measured": false,
    "scenarios": scenarios,
  }
}
