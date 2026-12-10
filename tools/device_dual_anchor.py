"""Native-activity anchors, fixed-value layout controls and power-state phases."""

import argparse
import json
import os
import statistics
import time
import traceback
from pathlib import Path

import torch
import triton
import triton.language as tl
from device_peak_diagnostic import copy_kernel
from device_validate import Artifact, make_inputs, oracle
from torch.profiler import ProfilerActivity, profile, record_function


@triton.jit
def read_kernel(x, checksum, n: tl.constexpr, B: tl.constexpr):
    p = tl.program_id(0)
    i = p * B + tl.arange(0, B)
    value = tl.load(x + i, i < n, 0)
    tl.store(checksum + p, tl.sum(value, 0))


@triton.jit
def write_kernel(y, n: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(y + i, i.to(tl.float32), i < n)


def memory_workload(mib, mode):
    n, block = mib * 1024 * 1024 // 4, 4096
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    checksums = torch.empty(triton.cdiv(n, block), device="cuda")
    if mode == "read":

        def call():
            read_kernel[(triton.cdiv(n, block),)](x, checksums, n, block)

        known = n * 4 + checksums.numel() * 4
    elif mode == "write":

        def call():
            write_kernel[(triton.cdiv(n, block),)](y, n, block)

        known = n * 4
    else:

        def call():
            copy_kernel[(triton.cdiv(n, block),)](x, y, n, block)

        known = n * 8
    return call, {
        "mib": mib,
        "mode": mode,
        "n": n,
        "known_payload_bytes": n * 4 * (2 if mode == "copy" else 1),
        "known_total_bytes": known,
        "checksum_write_bytes": checksums.numel() * 4 if mode == "read" else 0,
        "buffers": (x, y, checksums),
    }


def native_trace(out, name, legs):
    """Each native kernel correlates with a named CPU range; never use event brackets."""
    records = []
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for leg, label, call, count in legs:
            for repeat in range(count):
                tag = f"sample/{name}/{leg}/{label}/{repeat}"
                start = time.perf_counter_ns()
                with record_function(tag):
                    call()
                    queued = time.perf_counter_ns()
                    torch.cuda.synchronize()
                records.append(
                    {
                        "tag": tag,
                        "leg": leg,
                        "label": label,
                        "enqueue_us": (queued - start) / 1000,
                        "synchronized_call_us": (time.perf_counter_ns() - start) / 1000,
                    }
                )
    filename = out / (name + ".trace.json")
    prof.export_chrome_trace(str(filename))
    trace = json.loads(filename.read_text())
    events = trace["traceEvents"]
    kernels = [e for e in events if e.get("cat") == "kernel" and e.get("ph") == "X"]
    runtime = [e for e in events if e.get("cat") == "cuda_runtime"]
    ranges = {e["name"]: e for e in events if e.get("cat") == "user_annotation"}
    for record in records:
        span = ranges[record["tag"]]
        launches = [
            e for e in runtime if span["ts"] <= e["ts"] < span["ts"] + span["dur"]
        ]
        correlations = {e.get("args", {}).get("correlation") for e in launches}
        active = [
            e for e in kernels if e.get("args", {}).get("correlation") in correlations
        ]
        record["kernels"] = [
            {
                "start_us": e["ts"],
                "duration_us": e["dur"],
                "stream": e["args"].get("stream"),
                "correlation": e["args"].get("correlation"),
                "grid": e["args"].get("grid"),
                "registers": e["args"].get("registers per thread"),
            }
            for e in active
        ]
        record["launches"] = [
            {"name": e["name"], "start_us": e["ts"], "duration_us": e["dur"]}
            for e in launches
            if "Launch" in e["name"]
        ]
        record["task_sum_us"] = sum(e["dur"] for e in active)
        record["task_span_us"] = max(
            (e["ts"] + e["dur"] for e in active), default=0
        ) - min((e["ts"] for e in active), default=0)
        if not active:
            raise RuntimeError("missing native activity for " + record["tag"])
    return {"trace": filename.name, "samples": records}


def paired_legs(c, x):
    return [
        (f"n{n}-leg{i}", label, call, n)
        for n in (5, 20)
        for i, (label, call) in enumerate((("C", c), ("X", x), ("X", x), ("C", c)))
    ]


def matched_strided(value):
    if value is None:
        return None, None
    physical = (*value.shape[:-1], value.shape[-1] * 2 + 3)
    backing = torch.randn(physical, device=value.device, dtype=torch.float32).to(
        value.dtype
    )
    view = backing[..., 1 : 1 + value.shape[-1] * 2 : 2]
    view.copy_(value)
    assert torch.equal(view.cpu(), value.cpu())
    return view, backing


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("anchors", "operators", "controls", "streams"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--controls", type=Path)
    p.add_argument("--resume-after-index-failure", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / (args.mode + ".json")
    if result_path.exists():
        raise FileExistsError("preserve existing results; choose a new output path")
    phase_path = args.output.parent / "phase.json"
    data = {
        "mode": args.mode,
        "records": [],
        "power_phases": [],
        "settings": {
            "MCPTI_ENABLED": os.environ.get("MCPTI_ENABLED"),
            "MACA_GRAPH_LAUNCH_MODE": os.environ.get("MACA_GRAPH_LAUNCH_MODE"),
        },
    }

    def save():
        result_path.write_text(json.dumps(data, indent=2) + "\n")

    def phase(label, call=None, seconds=2.0):
        record = {"name": label, "start_unix_ns": time.time_ns()}
        phase_path.write_text(json.dumps(record))
        start = time.monotonic()
        count = 0
        while time.monotonic() - start < seconds:
            if call is None:
                time.sleep(0.05)
            else:
                call()
                count += 1
                if count % 16 == 0:
                    torch.cuda.synchronize()
        torch.cuda.synchronize()
        record.update(end_unix_ns=time.time_ns(), calls=count)
        data["power_phases"].append(record)
        save()

    def warm(call):
        for _ in range(5):
            call()
        torch.cuda.synchronize()

    try:
        torch.manual_seed(20261210)
        phase("idle_before_" + args.mode, seconds=2.0)
        if args.mode == "anchors":
            for mode in ("read", "write", "copy"):
                for mib in (64, 256, 512, 1024):
                    if args.resume_after_index_failure and (
                        mode == "read" or (mode == "write" and mib == 64)
                    ):
                        continue
                    call, meta = memory_workload(mib, mode)
                    warm(call)
                    if mib == 1024:
                        phase("anchor_" + mode + "_1024MiB", call)
                    rec = {k: v for k, v in meta.items() if k != "buffers"}
                    rec.update(
                        native_trace(
                            args.output,
                            f"anchor_{mode}_{mib}",
                            [("native", "anchor", call, 20)],
                        )
                    )
                    if mode == "copy":
                        torch.testing.assert_close(
                            meta["buffers"][1], meta["buffers"][0], atol=0, rtol=0
                        )
                    if mode == "write":
                        indices = torch.tensor(
                            [i * (meta["n"] - 1) // 1023 for i in range(1024)],
                            dtype=torch.int64,
                            device="cuda",
                        )
                        torch.testing.assert_close(
                            meta["buffers"][1][indices], indices.float(), atol=0, rtol=0
                        )
                    rec["median_task_us"] = statistics.median(
                        s["task_sum_us"] for s in rec["samples"]
                    )
                    rec["GBps"] = meta["known_total_bytes"] / (
                        rec["median_task_us"] * 1000
                    )
                    data["records"].append(rec)
                    save()
                    del call, meta
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            torch.set_float32_matmul_precision("highest")
            data["settings"].update(allow_tf32=False, float32_precision="highest")
            data["settings"].update(
                fp16_reduced_precision_reduction=False,
                bf16_reduced_precision_reduction=False,
            )
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for n in (2048, 4096, 8192):
                    x = torch.randn((n, n), dtype=dtype, device="cuda")
                    y, z = torch.randn_like(x), torch.empty_like(x)

                    def call(x=x, y=y, z=z):
                        torch.mm(x, y, out=z)

                    warm(call)
                    name = "gemm_" + str(dtype).split(".")[-1] + "_" + str(n)
                    if n == 8192:
                        phase("anchor_" + name, call)
                    rec = {"dtype": str(dtype), "n": n, "flops": 2 * n**3}
                    rec.update(
                        native_trace(
                            args.output, name, [("native", "anchor", call, 20)]
                        )
                    )
                    rec["median_task_us"] = statistics.median(
                        s["task_sum_us"] for s in rec["samples"]
                    )
                    rec["TFLOPS"] = 2 * n**3 / (rec["median_task_us"] * 1e6)
                    data["records"].append(rec)
                    save()
                    del x, y, z, call
        elif args.mode == "operators":
            for directory in sorted(args.artifacts.iterdir()):
                if not (directory / "manifest.json").exists():
                    continue
                a = Artifact(directory)
                x, y, offsets, stores = make_inputs(a, False)
                if x.numel() == 0:
                    data["records"].append({"name": directory.name, "status": "NoWork"})
                    save()
                    continue
                xs, xb = matched_strided(x)
                ys, yb = matched_strided(y)
                out_c, out_x = a.launch(x, y, offsets), a.launch(xs, ys, offsets)

                def ccall(a=a, x=x, y=y, offsets=offsets, out=out_c):
                    return a.launch(x, y, offsets, out=out, validate_offsets=False)

                def xcall(a=a, x=xs, y=ys, offsets=offsets, out=out_x):
                    return a.launch(x, y, offsets, out=out, validate_offsets=False)

                torch.cuda.synchronize()
                if directory.name in ("add", "grouped_swiglu", "persistent_multiwave"):
                    phase("operator_" + directory.name + "_contiguous", ccall)
                    phase("operator_" + directory.name + "_strided", xcall)
                rec = {
                    "name": directory.name,
                    "source_sha256": a.manifest["source_sha256"],
                    "shape": a.manifest["shape"],
                    "dtype": a.manifest["dtype"],
                    "same_logical_values": True,
                    "x_strides": [list(x.stride()), list(xs.stride())],
                }
                rec.update(
                    native_trace(
                        args.output,
                        "operator_" + directory.name,
                        paired_legs(ccall, xcall),
                    )
                )
                expected = oracle(a, x, y, offsets)
                tolerance = 2e-5 if x.dtype == torch.float32 else 0.02
                for call in (ccall, xcall):
                    for _ in range(3):
                        torch.testing.assert_close(
                            call().cpu(), expected, atol=tolerance, rtol=tolerance
                        )
                rec["precision"] = "passed_3_per_layout"
                data["records"].append(rec)
                save()
        elif args.mode == "controls":
            a = Artifact(args.artifacts / "grouped_swiglu")
            x, y, offsets, stores = make_inputs(a, False)
            expected = oracle(a, x, y, offsets)
            for name in ("swiglu_no_empty", "swiglu_smaller_tiles"):
                b = Artifact(args.controls / name)
                yy = y[1:].contiguous() if name == "swiglu_no_empty" else y
                oo = offsets[1:].clone() if name == "swiglu_no_empty" else offsets
                out_c, out_x = a.launch(x, y, offsets), b.launch(x, yy, oo)

                def ccall():
                    return a.launch(x, y, offsets, out=out_c, validate_offsets=False)

                def xcall():
                    return b.launch(x, yy, oo, out=out_x, validate_offsets=False)

                torch.cuda.synchronize()
                rec = {
                    "name": name,
                    "original": a.manifest,
                    "control": b.manifest,
                    "equal_effective_flops": True,
                    "same_logical_operands": True,
                }
                rec.update(native_trace(args.output, name, paired_legs(ccall, xcall)))
                for call in (ccall, xcall):
                    for _ in range(3):
                        torch.testing.assert_close(
                            call().cpu(), expected, atol=0.02, rtol=0.02
                        )
                rec["precision"] = "passed_3_per_method"
                data["records"].append(rec)
                save()
        else:
            a = Artifact(args.artifacts / "persistent_multiwave")
            x, y, offsets, stores = make_inputs(a, False)
            expected = oracle(a, x, y, offsets)
            outputs = [a.launch(x, y, offsets), a.launch(x, y, offsets)]
            torch.cuda.synchronize()

            def serial():
                for output in outputs:
                    a.launch(x, y, offsets, out=output, validate_offsets=False)

            streams = [torch.cuda.Stream(), torch.cuda.Stream()]
            ready = torch.cuda.Event()
            ready.record()
            for stream in streams:
                stream.wait_event(ready)

            def parallel():
                for stream, output in zip(streams, outputs):
                    with torch.cuda.stream(stream):
                        a.launch(x, y, offsets, out=output, validate_offsets=False)

            rec = {"name": "dual_eager_vs_serial"}
            rec.update(
                native_trace(args.output, rec["name"], paired_legs(serial, parallel))
            )
            data["records"].append(rec)
            save()
            # Standard fork/join multi-stream capture: branches own independent outputs.
            serial_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(serial_graph):
                serial()
            dual_graph = torch.cuda.CUDAGraph()
            branch = torch.cuda.Stream()
            with torch.cuda.graph(dual_graph):
                origin = torch.cuda.current_stream()
                fork = torch.cuda.Event()
                join = torch.cuda.Event()
                fork.record(origin)
                branch.wait_event(fork)
                a.launch(x, y, offsets, out=outputs[0], validate_offsets=False)
                with torch.cuda.stream(branch):
                    a.launch(x, y, offsets, out=outputs[1], validate_offsets=False)
                    join.record(branch)
                origin.wait_event(join)
            rec = {"name": "dual_single_graph_vs_serial_graph"}
            rec.update(
                native_trace(
                    args.output,
                    rec["name"],
                    paired_legs(serial_graph.replay, dual_graph.replay),
                )
            )
            for output in outputs:
                torch.testing.assert_close(output.cpu(), expected, atol=0.02, rtol=0.02)
            rec["precision"] = "both_outputs_passed"
            data["records"].append(rec)
            save()
        phase("idle_after_" + args.mode, seconds=2.0)
        data["status"] = "complete"
        save()
    except Exception:
        data["status"], data["error"] = "failed", traceback.format_exc()
        save()
        raise


if __name__ == "__main__":
    main()
