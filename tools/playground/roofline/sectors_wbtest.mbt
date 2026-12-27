///|
test "only the four complete integer FB counters can form a sector sum" {
  assert_eq(sector_sum([1, 2, 3, 4], "transfer"), 10.0)
  let invalid : Array[Json] = [
    [1, 2, 3],
    [1, 2, 3, 4, 5],
    [1, 2, -1, 4],
    [1, 2, 4.5, 4],
    [1, 2, 3, 4294967296],
    [1, 2, "3", 4],
  ]
  for bad in invalid {
    let refused = try {
      ignore(sector_sum(bad, "transfer"))
      false
    } catch {
      InvalidData(_) => true
    }
    assert_true(refused)
  }
}

///|
test "DRAM read and write medians include both subpartitions and every sample" {
  let samples : Array[Json] = []
  for (r, w) in [(7, 2), (5, 7), (9, 4)] {
    let a : Json = [0, 0, 0, r]
    let b : Json = [w, 0, 0, 0]
    samples.push([r * 8, w * 8, a, b, a, b])
  }
  let record : Json = { "name": "example", "samples": samples }
  assert_eq(byte_medians(record, 3), (56.0, 32.0))
  let refused = try {
    ignore(byte_medians(record, 5))
    false
  } catch {
    InvalidData(_) => true
  }
  assert_true(refused)
}

///|
test "a missing alias, swapped instance or wrong reported unit is rejected" {
  let a : Json = [1, 2, 3, 4]
  let b : Json = [1, 1, 1, 1]
  let faults : Array[Json] = [
    [80, 32, a, b, a],
    [80, 32, a, b, [4, 3, 2, 1], b],
    [80, 32, a, b, a, [1, 1, 0, 2]],
    [40, 32, a, b, a, b],
    [80, 256, a, b, a, b],
  ]
  for bad in faults {
    let refused = try {
      ignore(byte_medians({ "name": "probe", "samples": [bad] }, 1))
      false
    } catch {
      InvalidData(_) => true
    }
    assert_true(refused)
  }
}
