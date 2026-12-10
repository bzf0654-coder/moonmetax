"""Confirm selected native roofs under monitored load; add a distinct FP32 vector roof."""

import json
import sys
import time
from pathlib import Path

import torch
import triton
import triton.language as tl
from device_dual_anchor import native_trace
from device_validate import Artifact, make_inputs, oracle


@triton.jit
def vector_fma(x, y, n: tl.constexpr, B: tl.constexpr, ITERS: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    bias = tl.load(x + i, i < n, 0)
    acc = bias * 0.5
    for _ in range(ITERS):
        acc = tl.fma(acc, 0.999, bias)
    tl.store(y + i, acc, i < n)


out = Path(sys.argv[1])
large = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
if (out / "state_anchors.json").exists():
    raise FileExistsError("preserve prior state anchors")
data = {
    "records": [],
    "power_phases": [],
    "seed": 20261210,
    "note": "secondary monitored confirmation of selected roofs, all repetitions retained; vector and matrix FP32 paths are separate",
}


def save():
    (out / "state_anchors.json").write_text(json.dumps(data, indent=2) + "\n")


def run(name, call, meta):
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    phase = {"name": name, "start_unix_ns": time.time_ns()}
    (out.parent / "phase.json").write_text(json.dumps(phase))
    start = time.monotonic()
    count = 0
    while time.monotonic() - start < 2:
        call()
        count += 1
        if count % 16 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    phase["end_unix_ns"] = time.time_ns()
    phase["calls"] = count
    data["power_phases"].append(phase)
    rec = {"name": name, **meta}
    rec.update(native_trace(out, name, [("native", "sample", call, 20)]))
    data["records"].append(rec)
    save()


torch.manual_seed(20261210)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
for dtype in (torch.float16, torch.bfloat16):
    n = 4096
    x = torch.randn((n, n), device="cuda", dtype=dtype)
    y, z = torch.randn_like(x), torch.empty_like(x)

    def call(x=x,y=y,z=z):
        torch.mm(x, y, out=z)

    run(
        "state_gemm_" + str(dtype).split(".")[-1],
        call,
        {"dtype": str(dtype), "flops": 2 * n**3, "n": n},
    )
    del x, y, z
n = 104 * 8 * 1024
x = torch.randn(n, device="cuda")
y = torch.empty_like(x)


def call():
    vector_fma[(triton.cdiv(n, 1024),)](x, y, n, 1024, 1024)


run(
    "state_fp32_vector_fma",
    call,
    {
        "dtype": "torch.float32",
        "flops": 2 * n * 1024,
        "input_bytes": n * 4,
        "output_bytes": n * 4,
        "iterations": 1024,
        "path": "vector FMA, not matrix FP32",
    },
)
# Independent CPU recurrence on a fixed subset, outside all measured ranges.
sample = x[:128].cpu().double()
ref = sample * 0.5
for _ in range(1024):
    ref = ref * 0.999 + sample
torch.testing.assert_close(y[:128].cpu().double(), ref, atol=0.05, rtol=0.0001)
data["vector_precision_subset"] = "128 fixed elements vs FP64 recurrence outside timing"
a = Artifact(large)
x, y, offsets, stores = make_inputs(a, False)
output = a.launch(x, y, offsets)


def call():
    return a.launch(x, y, offsets, out=output, validate_offsets=False)


dims = a.manifest["shape"]
run(
    "state_current_large_gemm",
    call,
    {
        "dtype": a.manifest["dtype"],
        "flops": 2 * dims["m"] * dims["n"] * dims["k"],
        "source_sha256": a.manifest["source_sha256"],
    },
)
torch.testing.assert_close(output.cpu(), oracle(a, x, y, offsets), atol=0.02, rtol=0.02)
data["large_precision"] = "original contract passed"
data["status"] = "complete"
save()
