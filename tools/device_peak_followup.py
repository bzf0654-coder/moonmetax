"""Targeted denominator and stream checks; these do not replace formal timing legs."""

import json
import statistics
import sys
import time
from pathlib import Path

import torch
from device_peak_diagnostic import empty_kernel, event_batch
from device_validate import Artifact, make_inputs
from torch.profiler import ProfilerActivity, profile, record_function

out, directory = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
if (out / "followup.json").exists() or (out / "empty.trace.json").exists():
    raise FileExistsError("preserve previous followup; select a new output directory")
data = {
    "blas_defaults": {
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "float32_precision": torch.get_float32_matmul_precision(),
    },
    "strict_fp32": [],
}
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
data["blas_strict_settings"] = {
    "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
    "float32_precision": torch.get_float32_matmul_precision(),
}
torch.manual_seed(20261210)
for n in (2048, 4096, 8192):
    x = torch.randn((n, n), device="cuda")
    y, z = torch.randn_like(x), torch.empty_like(x)

    def call(x=x, y=y, z=z):
        return torch.mm(x, y, out=z)

    for _ in range(5):
        call()
    torch.cuda.synchronize()
    samples = [event_batch(call, 10) for _ in range(6)]
    data["strict_fp32"].append(
        {
            "n": n,
            "samples": samples,
            "median_TFLOPS": statistics.median(
                2 * n**3 * 10 / (r["event_batch_us"] * 1e6) for r in samples
            ),
        }
    )
    del x, y, z
empty_kernel[(1,)]()
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
    for _ in range(5):
        with record_function("empty_kernel_floor"):
            empty_kernel[(1,)]()
            torch.cuda.synchronize()
p.export_chrome_trace(str(out / "empty.trace.json"))
a = Artifact(directory)
x, y, offsets, stores = make_inputs(a, False)
plans = [a.capture(x, y, offsets), a.capture(x, y, offsets)]
streams = [torch.cuda.Stream(), torch.cuda.Stream()]
ready = torch.cuda.Event()
ready.record()
for s in streams:
    s.wait_event(ready)
data["dual_graph_host"] = []
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
    for repeat in range(5):
        start = time.perf_counter_ns()
        with record_function("dual_graph/iteration_" + str(repeat)):
            for i, s in enumerate(streams):
                with (
                    torch.cuda.stream(s),
                    record_function("dual_graph/stream_" + str(i)),
                ):
                    plans[i]()
            enqueued = time.perf_counter_ns()
            torch.cuda.synchronize()
        data["dual_graph_host"].append(
            {
                "enqueue_us": (enqueued - start) / 1000,
                "synchronized_call_us": (time.perf_counter_ns() - start) / 1000,
            }
        )
p.export_chrome_trace(str(out / "dual_graph.trace.json"))
(out / "followup.json").write_text(json.dumps(data, indent=2) + "\n")
print(json.dumps(data), flush=True)
