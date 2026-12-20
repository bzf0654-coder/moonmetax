///|
fn schedule_json(s : Schedule) -> Json {
  {
    "block_m": s.block_m,
    "block_n": s.block_n,
    "block_k": s.block_k,
    "num_warps": s.warps,
    "num_stages": s.stages,
    "shared_estimate_bytes": s.shared_estimate,
    "mode": s.mode,
    "reason": s.reason,
  }
}

///|
fn task_limit(op : Operator, schedule : Schedule) -> Int32 {
  let rows = ceil_div(op.m, schedule.block_m)
  let columns = ceil_div(op.n, schedule.block_n)
  match op.kind {
    Map(_) => ceil_div(op.m * op.n, schedule.block_n)
    RowReduce(_, ..) | RMSNorm(..) => rows
    GroupedMatmul(..) => (rows + op.groups) * columns
    Matmul | Transpose => rows * columns
  }
}

///|
pub fn compile(value : Json) -> Json raise CompileError {
  let op = decode_operator(value)
  let device = target_device(value)
  let schedule = plan(op, device)
  let work = workload(op)
  let task_bound = task_limit(op, schedule)
  let kind = string_field(value, "kind", "")
  let implementation = string_field(value, "implementation", "generated_triton")
  let packed_panel = implementation == "maca_pack_mma"
  let packed = implementation == "maca_pack_mm" || packed_panel
  let native = implementation == "maca_torch_mm" || packed
  let panel = implementation == "maca_mma" || packed_panel
  let generated = emit(op, schedule)
  let result : Json = {
    "schema_version": 1,
    "compiler": "moonmetax/0.2.0",
    "ok": true,
    "name": op.name,
    "kind": kind,
    "dtype": dtype_name(op.dtype),
    "shape": { "m": op.m, "n": op.n, "k": op.k, "groups": op.groups },
    "target": device.name,
    "warp_size": device.warp_size,
    "compute_units": device.compute_units,
    "implementation": implementation,
    "device_validation": "pending",
    "schedule": schedule_json(schedule),
    "workload": {
      "matrix_flops": work.matrix_flops,
      "logical_bytes_min": work.logical_bytes_min,
      "logical_bytes_max": work.logical_bytes_max,
      "output_bytes": work.output_bytes,
      "hardware_efficiency": @json.null,
      "note": "logical distinct-data estimate; measured cache, traffic and sustained rates are required for hardware efficiency",
    },
    "source": if native {
      generated +
      (if packed { emit_pack_pair() } else { "" }) +
      "\n\nimport torch\n\ndef native_mm(a, b, out):\n    return torch.mm(a, b, out=out)\n"
    } else {
      generated
    },
    "task_bound": task_bound,
    "contract": {
      "accumulation": if native {
        "provider_defined"
      } else {
        "fp32"
      },
      "output": dtype_name(op.dtype),
      "strides": "positive, explicit runtime element strides; zero stride read-only inputs permitted",
      "alias": "output storage independent of all inputs",
      "max_addressed_element": 2147483647,
      "offsets": "grouped: int32/int64, starts at zero, monotone, ends at m",
      "swiglu_rounding": "each projection rounded to output dtype before FP32 activation and product",
      "requires_y": match op.kind {
        Map(expr) => uses_y(expr)
        RMSNorm(..) | Matmul | GroupedMatmul(..) => true
        _ => false
      },
    },
  }
  if (native || panel) && result is Object(fields) {
    fields["fallback"] = "generated_triton"
    fields["schedule_scope"] = "fallback"
    if panel {
      let pipeline = panel_pipeline(value)
      let enabled = panel_eligible(op, device, pipeline~)
      let layout = string_field(value, "panel_layout", "paired")
      fields["native"] = panel_manifest(op, enabled, layout, pipeline)
      if enabled {
        fields["native_source"] = @json.to_json(
          emit_panel(op, layout == "xor", pipeline),
        )
      }
    }
    if packed {
      fields["pack"] = {
        "inner_stride": 2,
        "block": 1024,
        "num_warps": 4,
        "workspace_bytes": work.logical_bytes_min - work.output_bytes,
      }
    }
    if packed_panel {
      fields["routes"] = {
        "dense": ["maca_mma", "maca_torch_mm"],
        "both_step2": ["maca_pack_mma", "maca_pack_mm"],
        "other": "generated_triton",
        "order": "pack_pair then one matmul on the current stream",
      }
    }
  }
  result
}

///|
pub fn process(
  input : String,
  profile? : String,
  replay_timings~ : Bool = false,
) -> String {
  try {
    let value = @json.parse(input[:], reject_duplicate_keys=true)
    if replay_timings {
      if profile is Some(_) {
        invalid("timing replay cannot use an analysis profile")
      }
      return replay(value).stringify()
    }
    match profile {
      Some(raw) =>
        analyze(value, @json.parse(raw[:], reject_duplicate_keys=true)).stringify()
      None => compile(value).stringify()
    }
  } catch {
    Invalid(message) =>
      (
        {
          "schema_version": 1,
          "ok": false,
          "error": { "code": "invalid_contract", "message": message },
        } : Json).stringify()
    other =>
      (
        {
          "schema_version": 1,
          "ok": false,
          "error": { "code": "invalid_json", "message": other.to_string() },
        } : Json).stringify()
  }
}
