///|
test "first five retains cold outliers and weights legs equally" {
  let s = @moonmetax.summarize_legs([
    [11.0, 1.0, 1.0, 1.0, 1.0],
    Array::make(5, 1.0),
    Array::make(5, 3.0),
    Array::make(5, 5.0),
  ])
  assert_eq(s.baseline_us, 4.0)
  assert_eq(s.candidate_us, 2.0)
  assert_eq(s.speedup, 2.0)
  assert_eq(s.first_c_us, 11.0)
  assert_eq(s.x_drift_fraction, 2.0)
}

///|
test "twenty samples use middle pair without mutating natural order" {
  let cold = Array::makei(20, fn(i) { (20 - i).to_double() })
  let s = @moonmetax.summarize_legs([
    cold,
    Array::make(20, 10.0),
    Array::make(20, 12.0),
    cold,
  ])
  assert_eq(s.first_c_us, 20.0)
  assert_eq(cold[0], 20.0)
  assert_eq(s.baseline_us, 10.5)
  assert_eq(s.candidate_us, 11.0)
  assert_true(s.speedup < 1.0)
}

///|
test "timing auditor rejects missing samples and zero duration" {
  let leg = Array::make(5, 5.0)
  for bad in [[], Array::make(20, 5.0), Array::make(5, 0.0)] {
    let rejected = try {
      ignore(@moonmetax.summarize_legs([leg, leg, bad, leg]))
      false
    } catch {
      _ => true
    }
    assert_true(rejected)
  }
}
