///|
/// Accept a fixed, read-only evidence bundle from the offline page.
/// The compiler and the C550 calculations are both executed in MoonBit.
#export_name("auditC550")
pub fn audit_c550(raw : String) -> String {
  try {
    guard @json.parse(raw[:], reject_duplicate_keys=true)
      is {
        "contracts": contracts,
        "eager": eager,
        "first": first,
        "second": second,
        "diagnostic": diagnostic,
        ..
      } else {
      return source_failure("invalid_evidence", "Missing C550 input files")
    }
    @roofline.audit(contracts, eager, first, second, diagnostic).stringify()
  } catch {
    error => source_failure("invalid_evidence", @roofline.describe(error))
  }
}
