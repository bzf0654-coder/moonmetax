///|
priv suberror InputError {
  InputFailure(String)
}

///|
/// Data files are read only in the command package. The browser and numerical
/// library have no access to the local file system.
fn read_input(directory : String, name : String) -> Json raise {
  let path = "\{directory}/\{name}.json"
  let raw = @fs.read_file_to_string(path) catch {
    @fs.IOError(message) =>
      raise InputFailure("Cannot read \{path}: \{message}")
  }
  @json.parse(raw[:], reject_duplicate_keys=true) catch {
    error => raise InputFailure("Invalid JSON in \{path}: \{error}")
  }
}

///|
fn load_report(directory : String) -> Json raise {
  @audit.audit(
    read_input(directory, "c550_contracts"),
    read_input(directory, "eager_timings"),
    read_input(directory, "peak_distance_c550"),
    read_input(directory, "peak_distance_c550_r2"),
    read_input(directory, "c550_diagnostic_legs"),
  )
}

///|
#cfg(target="js")
let host_args : Int32 = 2

///|
#cfg(not(target="js"))
let host_args : Int32 = 1

///|
fn main {
  let args = @env.args()
  let count = args.length() - host_args
  let usage = "Usage: moon run cmd/roofline --target wasm-gc -- ../../validation [--json]"
  if count == 1 && args[host_args] == "--help" {
    println(usage)
    return
  }
  let emit_json = count == 2 && args[host_args + 1] == "--json"
  if count != 1 && !emit_json {
    println(usage)
    @env.exit(2)
  }
  try {
    let report = load_report(args[host_args])
    println(
      if emit_json {
        report.stringify()
      } else {
        @audit.format_report(report)
      },
    )
  } catch {
    error => {
      let message = match error {
        InputFailure(message) => message
        _ => @audit.describe(error)
      }
      let result : Json = { "ok": false, "error": message }
      println(result.stringify())
      @env.exit(1)
    }
  }
}
