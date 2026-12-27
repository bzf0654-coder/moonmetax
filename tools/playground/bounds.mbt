///|
/// Apply a bound before re-serializing user-supplied input. Quoted brackets
/// and escaped quotes are data. Syntax errors belong to the JSON parser.
fn within_depth(text : String, limit : Int32) -> Bool {
  let mut depth = 0
  let mut quoted = false
  let mut escape = false
  for ch in text {
    if escape {
      escape = false
    } else if quoted && ch == '\\' {
      escape = true
    } else if ch == '"' {
      quoted = !quoted
    } else if !quoted {
      if ch == '[' || ch == '{' {
        depth += 1
        if depth > limit {
          return false
        }
      } else if ch == ']' || ch == '}' {
        depth -= 1
      }
    }
  }
  true
}
