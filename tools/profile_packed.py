"""Audit a two-stage 2048³ C500 BF16 graph and measure its full device span."""

import argparse
import hashlib
import json
import math
import os
import statistics
from pathlib import Path

from profile_mma import (
    SAMPLES,
    SHAPE,
    capture_trace,
    check_image,
    check_windows,
    task_record,
)


def resources_for_panel(resources):
    """Recover the underlying dense ABI, distinct from the composite workspace."""
    fields = {k: v for k, v in resources.items() if not k.startswith("pack_")}
    return {**fields, "workspace_bytes": 0, "backend": "maca_mma"}


def packed_record(events, resources, pack):
    if any(e.get("cat") in ("gpu_memcpy", "gpu_memset") for e in events):
        raise ValueError("unexpected device copy or fill in a two-stage trace")
    kernels = [e for e in events if e.get("cat") == "kernel"]
    if len(kernels) != 2 * SAMPLES or not resources.get("device_launch"):
        raise ValueError("expected exactly 160 complete packed calls")
    if (
        resources["backend"] not in ("maca_pack_mm", "maca_pack_mma")
        or not resources.get("pack_binary_sha256")
        or pack["workspace_bytes"] != resources["workspace_bytes"] or pack["inner_stride"] != 2
        or pack["workspace_bytes"] != 16 * 1024 * 1024
        or pack["block"] not in (512, 1024) or pack["num_warps"] != 4
    ):
        raise ValueError("incorrect packing contract")
    for event in kernels:
        if event["ph"] != "X" or any(
            type(event[k]) not in (int, float) or not math.isfinite(event[k])
            for k in ("ts", "dur")
        ) or event["dur"] <= 0:
            raise ValueError("invalid task timestamp or duration")
    kernels.sort(key=lambda e: e["ts"])
    m, n, k = SHAPE
    grid = math.ceil(m * k / pack["block"]) + math.ceil(n * k / pack["block"])
    context = kernels[0]["args"]
    if any(context.get(k) is None for k in ("stream", "context", "device")):
        raise ValueError("missing stream or device")
    second = kernels[1]["name"]
    native = resources["backend"] == "maca_pack_mma"
    if native:
        if resources.get("active_blocks_per_mp", 0) < 1 or not resources.get("binary_sha256"):
            raise ValueError("missing native residency or image")
        task_record(kernels[1::2], resources_for_panel(resources))
    elif resources["binary_sha256"] is not None or not second.startswith("mcblas"):
        raise ValueError("expected the library GEMM")
    correlations = set()
    parts, gaps, spans = [], [], []
    previous = None
    for producer, consumer in zip(kernels[::2], kernels[1::2]):
        a, b = producer["args"], consumer["args"]
        if any(
            meta[key] != context[key] for meta in (a, b) for key in ("stream", "context", "device")
        ):
            raise ValueError("pack and GEMM must stay on the same stream and device")
        corr = a.get("correlation")
        if type(corr) is not int or corr < 0 or corr in correlations or corr != b.get("correlation"):
            raise ValueError("wrong replay correlation")
        correlations.add(corr)
        if (
            producer["name"] != "pack_pair" or consumer["name"] != second
            or a["grid"] != [grid, 1, 1] or a["block"] != [pack["num_warps"] * 64, 1, 1]
            or a.get("registers per thread") != resources["pack_registers"]
            or a["shared memory"] != context["shared memory"]
            or any(b[key] != kernels[1]["args"][key]
                   for key in ("grid", "block", "registers per thread", "shared memory"))
        ):
            raise ValueError("unexpected kernel order, geometry or resources")
        if previous is not None and producer["ts"] < previous:
            raise ValueError("overlapping graph calls")
        offset = consumer["ts"] - producer["ts"]
        if offset < producer["dur"]:
            raise ValueError("consumer started before pack completion")
        previous = consumer["ts"] + consumer["dur"]
        parts.append([producer["dur"], consumer["dur"]])
        gaps.append(offset - producer["dur"])
        spans.append(offset + consumer["dur"])
    median = statistics.median(spans)
    return {
        "calls": SAMPLES, "order": ["pack_pair", second], "stream": context["stream"],
        "span_us": spans, "parts_us": parts, "gaps_us": gaps, "median_us": median,
        "median_parts_us": list(map(statistics.median, zip(*parts))),
        "median_gap_us": statistics.median(gaps), "tflops": 2 * math.prod(SHAPE) / median / 1e6,
    }


def paired_member(report, name, label):
    if label not in ("C", "X") or len(report["results"]) != 1:
        raise ValueError("expected one direct C/X comparison")
    row = report["results"][0]
    spec = row["specification"]
    if (
        row["artifact"] != name or row["status"] != "measured"
        or row["precision_after_timing"] != "passed_3_repeats"
        or row["layout"] != "strided_step2" or row["execution_mode"] != "captured_graph_both"
        or row["compiled"]["C"]["backend"] != "maca_pack_mm"
        or row["compiled"]["X"]["backend"] != row["route"] or row["route"] != row["implementation"]
        or row["route"] not in ("maca_pack_mm", "maca_pack_mma")
        or not row["baseline"].startswith("artifact:") or spec["device"]["name"] != "metax-c500"
        or spec["dtype"] != "bf16" or tuple(spec[key] for key in ("m", "n", "k")) != SHAPE
    ):
        raise ValueError("need a matching two-stage C500 graph comparison without fallback")
    check_windows(row, require_routes=True)
    return row


def profile_packed(artifact, row, label, output_dir, runtime=None):
    import torch
    from device_benchmark import _load_runtime
    from device_validate import Artifact, make_inputs, oracle

    expected = row["compiled"][label]
    if runtime and hashlib.sha256(runtime.read_bytes()).hexdigest() != row.get("baseline_runtime_sha256"):
        raise ValueError("different control runtime")
    if runtime and label != "C":
        raise ValueError("only the control can use an explicit baseline runtime")
    if label == "C" and row.get("baseline_runtime_sha256") and not runtime:
        raise ValueError("supply the original control runtime")
    if label == "X" and "runtime_sha256" in row:
        import sys
        source = Path(sys.modules[Artifact.__module__].__file__)
        if hashlib.sha256(source.read_bytes()).hexdigest() != row["runtime_sha256"]:
            raise ValueError("different candidate runtime")
    op = (_load_runtime(runtime) if runtime else Artifact)(artifact)
    meta = op.manifest
    if label == "C":
        if row["baseline"] != f"artifact:{meta['source_sha256']}:{meta['cache_key']}":
            raise ValueError("different control artifact")
    elif meta["specification"] != row["specification"] or meta["source_sha256"] != row["source_sha256"]:
        raise ValueError("different candidate artifact")
    if expected["backend"] == "maca_pack_mma":
        check_image(op, resources_for_panel(expected))
    x, y, _, _ = make_inputs(op, True)

    def check_hash(key, value):
        data = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        if hashlib.sha256(data).hexdigest() != row["snapshots"][key]:
            raise ValueError("input or output changed: " + key)

    check_hash("x", x)
    check_hash("y", y)
    reference = oracle(op, x, y, None)
    replay = op.capture(x, y)
    resources = op.resources()
    if op.last_route != expected["backend"] or resources != expected:
        raise ValueError("compiled pack, consumer or route changed")
    output, data = capture_trace(replay, output_dir)
    record = packed_record(json.loads(data)["traceEvents"], resources, meta["pack"])
    torch.testing.assert_close(output.cpu(), reference, atol=0.02, rtol=0.02)
    for key, value in (("x", x), ("y", y), (label, output)):
        check_hash(key, value)
    return {
        **record, "resources": resources, "label": label, "snapshots": row["snapshots"],
        "trace_sha256": hashlib.sha256(data).hexdigest(), "cpu": "passed",
        "protocol": "independent 5 preparations, 2s load, 160 two-stage replay spans including gaps",
        "torch": str(torch.__version__), "device": torch.cuda.get_device_name(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--label", choices=["C", "X"], required=True)
    parser.add_argument("--baseline-runtime", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("MCPTI_ENABLED") != "ON" or os.environ.get("MACA_GRAPH_LAUNCH_MODE") != "1":
        parser.error("set MCPTI_ENABLED=ON and MACA_GRAPH_LAUNCH_MODE=1")
    data = args.paired.read_bytes()
    row = paired_member(json.loads(data), args.artifact.name, args.label)
    args.output.mkdir(parents=True, exist_ok=False)
    record = profile_packed(args.artifact, row, args.label, args.output, args.baseline_runtime)
    record["paired_sha256"] = hashlib.sha256(data).hexdigest()
    with (args.output / "task.json").open("x", encoding="utf8") as stream:
        print(json.dumps(record, indent=2, allow_nan=False), file=stream)
    print(f"{args.label} {record['median_us']:.4f} us, {record['tflops']:.4f} TFLOP/s")


if __name__ == "__main__":
    main()
