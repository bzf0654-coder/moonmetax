"""Independent C550 calibration and native activity traces, never official timings."""

import argparse
import ctypes as ct
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from device_validate import Artifact, make_inputs


@triton.jit
def empty_kernel():
    pass


@triton.jit
def copy_kernel(x, y, n: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(y + i, tl.load(x + i, i < n, 0), i < n)


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def event_batch(call, count):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    start = time.perf_counter_ns()
    for _ in range(count):
        call()
    b.record()
    b.synchronize()
    return {
        "count": count,
        "event_batch_us": a.elapsed_time(b) * 1000,
        "host_synchronized_batch_us": (time.perf_counter_ns() - start) / 1000,
    }


def calibration(out):
    data = {
        "note": "diagnostic sustained calibration, 5 warmups per entry; event batches include queue gaps",
        "copy": [],
        "blas": [],
        "floor": {},
    }
    prop = torch.cuda.get_device_properties(0)
    data["properties"] = {
        k: getattr(prop, k)
        for k in (
            "name",
            "clock_rate",
            "memory_clock_rate",
            "memory_bus_width",
            "multi_processor_count",
            "warp_size",
            "total_memory",
            "L2_cache_size",
        )
    }
    torch.manual_seed(20261210)
    for mib in (128, 512, 1024):
        n = mib * 1024 * 1024 // 4
        x, y = torch.randn(n, device="cuda"), torch.empty(n, device="cuda")
        for mode, call in (
            ("torch_copy", lambda: y.copy_(x)),
            (
                "triton_copy",
                lambda: copy_kernel[(triton.cdiv(n, 4096),)](x, y, n, 4096),
            ),
        ):
            for _ in range(5):
                call()
            torch.cuda.synchronize()
            samples = [event_batch(call, 20) for _ in range(8)]
            torch.testing.assert_close(y, x, atol=0, rtol=0)
            data["copy"].append(
                {
                    "mode": mode,
                    "one_buffer_bytes": n * 4,
                    "logical_read_write_bytes": n * 8,
                    "samples": samples,
                    "median_GBps": statistics.median(
                        n * 8 * 20 / (r["event_batch_us"] * 1000) for r in samples
                    ),
                }
            )
            save(out / "calibration.json", data)
        del x, y
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for n in (2048, 4096, 8192):
            x = torch.randn((n, n), device="cuda", dtype=dtype)
            y = torch.randn_like(x)
            z = torch.empty_like(x)

            def call(x=x, y=y, z=z):
                return torch.mm(x, y, out=z)

            for _ in range(5):
                call()
            torch.cuda.synchronize()
            samples = [event_batch(call, 10) for _ in range(6)]
            data["blas"].append(
                {
                    "dtype": str(dtype),
                    "n": n,
                    "flops": 2 * n**3,
                    "samples": samples,
                    "median_TFLOPS": statistics.median(
                        2 * n**3 * 10 / (r["event_batch_us"] * 1e6) for r in samples
                    ),
                }
            )
            save(out / "calibration.json", data)
            del x, y, z
    x, y = torch.ones(1, device="cuda"), torch.empty(1, device="cuda")
    for name, call in (
        ("empty_triton", lambda: empty_kernel[(1,)]()),
        ("one_element_copy", lambda: copy_kernel[(1,)](x, y, 1, 256)),
    ):
        for _ in range(5):
            call()
        torch.cuda.synchronize()
        samples = []
        for _ in range(40):
            start = time.perf_counter_ns()
            call()
            enqueue = time.perf_counter_ns()
            torch.cuda.synchronize()
            samples.append(
                {
                    "enqueue_us": (enqueue - start) / 1000,
                    "synchronized_call_us": (time.perf_counter_ns() - start) / 1000,
                }
            )
        data["floor"][name] = samples
        save(out / "calibration.json", data)
    print("calibration complete", flush=True)


def capability(out):
    torch.ones(1, device="cuda")
    lib = ct.CDLL("/opt/maca/lib/libmcpti.so")

    class Init(ct.Structure):
        _fields_ = [("structSize", ct.c_size_t), ("pPriv", ct.c_void_p)]

    class Support(ct.Structure):
        _fields_ = (
            Init._fields_
            + [("mcDevice", ct.c_int)]
            + [
                (k, ct.c_int)
                for k in (
                    "isSupported",
                    "architecture",
                    "sli",
                    "vGpu",
                    "confidentialCompute",
                    "cmp",
                    "wsl",
                )
            ]
        )

    class Available(ct.Structure):
        _fields_ = Init._fields_ + [
            ("ctx", ct.c_void_p),
            ("counterAvailabilityImageSize", ct.c_size_t),
            ("pCounterAvailabilityImage", ct.c_void_p),
        ]

    a = Init(ct.sizeof(Init), None)
    data = {"initialize_result": lib.mcptiProfilerInitialize(ct.byref(a))}
    s = Support()
    s.structSize = Support.confidentialCompute.offset + ct.sizeof(ct.c_int)
    data["support_result"] = lib.mcptiProfilerDeviceSupported(ct.byref(s))
    data["support"] = {k: getattr(s, k) for k, _ in s._fields_ if k != "pPriv"}
    c = Available(ct.sizeof(Available), None, None, 0, None)
    data["availability_result"] = lib.mcptiProfilerGetCounterAvailability(ct.byref(c))
    data["availability_bytes"] = c.counterAvailabilityImageSize
    if (
        data["availability_result"] == 0
        and 0 < c.counterAvailabilityImageSize < 16 * 1024 * 1024
    ):
        buf = ct.create_string_buffer(c.counterAvailabilityImageSize)
        c.pCounterAvailabilityImage = ct.cast(buf, ct.c_void_p)
        data["availability_fetch_result"] = lib.mcptiProfilerGetCounterAvailability(
            ct.byref(c)
        )
        (out / "counter_availability.bin").write_bytes(buf.raw)
    save(out / "mcpti_capability.json", data)
    print(json.dumps(data), flush=True)


def profile(out, artifacts, large):
    from torch.profiler import ProfilerActivity, profile, record_function

    result = {
        "environment": {
            k: os.environ.get(k) for k in ("MCPTI_ENABLED", "MACA_GRAPH_LAUNCH_MODE")
        },
        "cases": [],
    }
    definitions = [
        ("add_contiguous", artifacts / "add", False, False),
        ("add_strided", artifacts / "add", True, False),
        ("grouped_swiglu", artifacts / "grouped_swiglu", False, False),
        ("dual_stream_eager", artifacts / "persistent_multiwave", False, True),
        ("large_gemm", large, False, False),
    ]
    for name, directory, strided, dual in definitions:
        rec = {
            "name": name,
            "directory": str(directory),
            "layout": "step2" if strided else "contiguous",
        }
        try:
            a = Artifact(directory)
            x, y, offsets, stores = make_inputs(a, strided)
            a.launch(x, y, offsets)
            torch.cuda.synchronize()
            rec["resources"] = a.resources()
            rec["shape"] = a.manifest["shape"]
            rec["strides"] = {
                "x": list(x.stride()),
                "y": list(y.stride()) if y is not None else None,
            }
            streams = (
                [torch.cuda.Stream(), torch.cuda.Stream()]
                if dual
                else [torch.cuda.current_stream()]
            )
            ready = torch.cuda.Event()
            ready.record()
            for s in streams:
                s.wait_event(ready)
            outputs = []
            rec["host_samples"] = []
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
                for repeat in range(5):
                    start = time.perf_counter_ns()
                    with record_function(name + "/iteration_" + str(repeat)):
                        for j, s in enumerate(streams):
                            with (
                                torch.cuda.stream(s),
                                record_function(name + "/stream_" + str(j)),
                            ):
                                outputs.append(
                                    a.launch(x, y, offsets, validate_offsets=False)
                                )
                        enqueue = time.perf_counter_ns()
                        torch.cuda.synchronize()
                    rec["host_samples"].append(
                        {
                            "enqueue_us": (enqueue - start) / 1000,
                            "synchronized_call_us": (time.perf_counter_ns() - start)
                            / 1000,
                        }
                    )
            p.export_chrome_trace(str(out / (name + ".trace.json")))
            rec["event_summary"] = p.key_averages().table(
                sort_by="self_cuda_time_total", row_limit=25
            )
            rec["status"] = "traced"
        except Exception:
            rec["status"], rec["error"] = "failed", traceback.format_exc()
        result["cases"].append(rec)
        save(out / "profiles.json", result)
        print(
            json.dumps(
                {"case": name, "status": rec["status"], "error": rec.get("error")}
            ),
            flush=True,
        )
        torch.cuda.synchronize()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("calibrate", "capability", "profile"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--artifacts", type=Path)
    p.add_argument("--large", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    record = {
        "calibrate": "calibration.json",
        "capability": "mcpti_capability.json",
        "profile": "profiles.json",
    }[args.mode]
    if (args.output / record).exists():
        raise FileExistsError(
            "preserve existing diagnostic data; select a new output directory"
        )
    if args.mode == "calibrate":
        calibration(args.output)
    elif args.mode == "capability":
        capability(args.output)
    else:
        profile(args.output, args.artifacts, args.large)


if __name__ == "__main__":
    main()
