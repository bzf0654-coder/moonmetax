"""C500 BF16 layout diagnostics. Keep profiler times separate from replay scores."""

import argparse
import json
import statistics
import time
from pathlib import Path


# The number and order of launches are part of this particular MACA comparison.
WIDTHS = {"anchor": 1, "dense": 1, "single": 1, "packed": 2, "torch": 3}
CALLS = 160


def summarize(directory, key):
    trace = json.loads((directory / f"{key}.trace.json").read_text())
    events = sorted(
        (e for e in trace["traceEvents"] if e.get("cat") == "kernel" and e.get("ph") == "X"),
        key=lambda e: e["ts"],
    )
    width = WIDTHS[key]
    streams = {e["args"].get("stream") for e in events}
    if len(events) != width * CALLS or len(streams) != 1 or None in streams:
        raise ValueError(f"{key}: unexpected number of launches or streams")
    order = [e["name"] for e in events[:width]]
    if key == "packed" and order[0] != "pack_pair":
        raise ValueError("missing paired gather")
    spans, parts = [], []
    for i in range(0, len(events), width):
        row = events[i : i + width]
        if [e["name"] for e in row] != order or any(e["dur"] <= 0 for e in row):
            raise ValueError(f"{key}: invalid sequence or duration at kernel {i}")
        # Count gaps between dependent launches, without charging the next call.
        spans.append((row[-1]["ts"] - row[0]["ts"]) + row[-1]["dur"])
        parts.append([e["dur"] for e in row])
    median = statistics.median(spans)
    size = 8192 if key == "anchor" else 2048
    return dict(
        key=key, count=len(events), calls=CALLS, expected=width,
        names=sorted(set(order)), streams=list(streams), order=order,
        span_us=spans, parts_us=parts, median=median,
        median_parts=list(map(statistics.median, zip(*parts))),
        tflops=2 * size**3 / median / 1e6,
    )


def collect(root, directory):
    from device_validate import Artifact, make_inputs, oracle, torch
    from torch.profiler import ProfilerActivity, profile

    def measure(key, call):
        for _ in range(5):
            call()
        torch.cuda.synchronize()
        start = time.monotonic()
        while time.monotonic() - start < 2:
            for _ in range(16):
                call()
            torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            for _ in range(CALLS):
                call()
            torch.cuda.synchronize()
        p.export_chrome_trace(str(directory / f"{key}.trace.json"))

    torch.manual_seed(20261210)
    torch.cuda.synchronize()
    time.sleep(2)
    a = torch.randn((8192, 8192), dtype=torch.bfloat16, device="cuda")
    b, c = torch.randn_like(a), torch.empty_like(a)
    measure("anchor", lambda: torch.mm(a, b, out=c))
    assert torch.isfinite(c).all()
    del a, b, c
    packed = Artifact(root / "packed" / "large_matmul")
    single = Artifact(root / "single" / "large_matmul")
    for op in (packed, single):
        meta = op.manifest
        if (meta["target"], meta["kind"], meta["dtype"]) != ("metax-c500", "matmul", "bf16"):
            raise ValueError("expected C500 BF16 matmul")
        if any(meta["shape"][d] != 2048 for d in ("m", "n", "k")):
            raise ValueError("expected a 2048 cubed workload")
    for key, op in (("dense", packed), ("single", single), ("packed", packed), ("torch", None)):
        x, y, _, _ = make_inputs(packed, key != "dense")
        reference = oracle(packed, x, y, None)

        def invoke():
            return op.launch(x, y) if op else x @ y

        invoke()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = invoke()
        measure(key, graph.replay)
        torch.testing.assert_close(output.cpu(), reference, atol=0.02, rtol=0.02)
        del output, graph


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--artifacts", type=Path)
    source.add_argument("--traces", type=Path, help="read existing traces without a GPU")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.artifacts:
        collect(args.artifacts, args.output)
    rows = [summarize(args.traces or args.output, key) for key in WIDTHS]
    (args.output / "spans.json").write_text(json.dumps({"records": rows}, indent=2))
    for row in rows:
        print(row["key"], row["median"], row["median_parts"], row["tflops"])
