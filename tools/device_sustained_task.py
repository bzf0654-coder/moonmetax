"""Sample native Task while the monitored load is actually running, not afterwards."""

import json
import statistics
import sys
import time
from pathlib import Path

import torch
import triton
import triton.language as tl
from device_validate import Artifact, make_inputs
from torch.profiler import ProfilerActivity, profile, record_function


@triton.jit
def vector_fma(x, y, n: tl.constexpr, B: tl.constexpr, ITERS: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    bias = tl.load(x + i, i < n, 0)
    acc = bias * 0.5
    for _ in range(ITERS):
        acc = tl.fma(acc, 0.999, bias)
    tl.store(y + i, acc, i < n)


out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
result = out / "sustained.json"
if result.exists():
    raise FileExistsError("preserve previous sustained Task samples")
data = {
    "records": [],
    "power_phases": [],
    "protocol": "5 isolated warmups; all kernels in >=2s native activity window retained; GPU synchronize per16 calls and at end",
}


def run(name, call, meta):
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        phase = {"name": name, "start_unix_ns": time.time_ns()}
        (out.parent / "phase.json").write_text(json.dumps(phase))
        start = time.monotonic()
        count = 0
        with record_function(name):
            while time.monotonic() - start < 2.0:
                call()
                count += 1
                if count % 16 == 0:
                    torch.cuda.synchronize()
            torch.cuda.synchronize()
        phase["end_unix_ns"] = time.time_ns()
        phase["calls"] = count
    filename = out / (name + ".trace.json")
    p.export_chrome_trace(str(filename))
    trace = json.loads(filename.read_text())
    kernels = [
        e
        for e in trace["traceEvents"]
        if e.get("cat") == "kernel" and e.get("ph") == "X"
    ]
    assert len(kernels) == count, (name, count, len(kernels))
    durations = [e["dur"] for e in kernels]
    record = {
        "name": name,
        **meta,
        "calls": count,
        "trace": filename.name,
        "task_us_all": durations,
        "median_task_us": statistics.median(durations),
        "first_fifth_median_us": statistics.median(durations[: max(count // 5, 1)]),
        "last_fifth_median_us": statistics.median(durations[-max(count // 5, 1) :]),
        "first_kernel_args": kernels[0]["args"],
    }
    record["effective_TFLOPS"] = meta["flops"] / record["median_task_us"] / 1e6
    data["records"].append(record)
    data["power_phases"].append(phase)
    result.write_text(json.dumps(data, indent=2) + "\n")
    print(name, count, record["median_task_us"], record["effective_TFLOPS"], flush=True)


torch.manual_seed(20261210)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
for dtype in (torch.float16, torch.bfloat16):
    for n in (4096, 8192):
        x = torch.randn((n, n), dtype=dtype, device="cuda")
        y, z = torch.randn_like(x), torch.empty_like(x)

        def call(x=x, y=y, z=z):
            torch.mm(x, y, out=z)

        run(
            "sustained_" + str(dtype).split(".")[-1] + "_" + str(n),
            call,
            {"flops": 2 * n**3, "dtype": str(dtype), "n": n},
        )
        del x, y, z
n = 104 * 8 * 1024
x = torch.randn(n, device="cuda")
y = torch.empty_like(x)


def call():
    vector_fma[(triton.cdiv(n, 1024),)](x, y, n, 1024, 1024)


run(
    "sustained_vector_fma",
    call,
    {"flops": 2 * n * 1024, "dtype": "torch.float32", "path": "vector"},
)
a = Artifact(Path(sys.argv[2]))
x, y, offsets, stores = make_inputs(a, False)
output = a.launch(x, y, offsets)


def call():
    a.launch(x, y, offsets, out=output, validate_offsets=False)


s = a.manifest["shape"]
run(
    "sustained_current_large",
    call,
    {
        "flops": 2 * s["m"] * s["n"] * s["k"],
        "dtype": "bf16",
        "source_sha256": a.manifest["source_sha256"],
    },
)
data["status"] = "complete"
result.write_text(json.dumps(data, indent=2) + "\n")
