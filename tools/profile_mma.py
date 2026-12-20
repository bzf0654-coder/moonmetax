"""Profile the fixed C500 2048³ panel separately from the C/X/X/C windows."""

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

SHAPE = (2048, 2048, 2048)
SAMPLES = 160


def check_windows(row, *, require_routes=False):
    """Validate both independent C/X/X/C windows before collecting a new trace."""
    for n, reduce_leg in ((5, statistics.mean), (20, statistics.median)):
        window = row["windows"][str(n)]
        legs = window["legs"]
        if [leg["label"] for leg in legs] != list("CXXC") or any(
            len(leg["samples"]) != n for leg in legs
        ):
            raise ValueError("incomplete timing legs")
        for leg in legs:
            if not all(isinstance(s, dict) for s in leg["samples"]):
                raise ValueError("invalid individual timing sample")
            for sample in leg["samples"]:
                if (require_routes or "route" in sample) and (
                    sample.get("route") != row["compiled"][leg["label"]]["backend"]
                ):
                    raise ValueError("missing or changed execution route")
        for metric in ("event_interval_us", "synchronized_call_us"):
            values = []
            for leg in legs:
                samples = [s.get(metric) for s in leg["samples"]]
                if any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in samples):
                    raise ValueError("invalid individual timing sample")
                values.append(reduce_leg(samples))
            c = statistics.mean([values[0], values[3]])
            x = statistics.mean([values[1], values[2]])
            if window.get(metric) != {"C": c, "X": x, "speedup": c / x}:
                raise ValueError("timing summary differs from individual samples")


def shared_size(pipeline):
    if pipeline == "double":
        return 65536
    if pipeline in ("triple", "triple_prefetch"):
        return 61440
    raise ValueError("unknown panel pipeline")


def task_record(events, expected_resources=None, *, pipeline="double"):
    """Accept one complete, single-stream trace of the authorized geometry."""
    shared = shared_size(pipeline)
    if (expected_resources or {}).get("panel_pipeline", "double") != pipeline:
        raise ValueError("pipeline and device image disagree")
    if any(event.get("cat") in ("gpu_memcpy", "gpu_memset") for event in events):
        raise ValueError("unexpected copy or fill in a native-only trace")
    kernels = [event for event in events if event.get("cat") == "kernel"]
    if len(kernels) != SAMPLES:
        raise ValueError("expected exactly 160 native kernels")
    first = kernels[0]
    if "panel_mm<2048, 2048, 2048>" not in first["name"]:
        raise ValueError("unexpected panel symbol")
    identities = set()
    times = []
    for event in kernels:
        meta = event["args"]
        if expected_resources is not None and (
            meta.get("registers per thread") != expected_resources["registers"]
            or meta["shared memory"] != expected_resources["shared_bytes"]
            or meta["block"] != [expected_resources["threads"], 1, 1]
        ):
            raise ValueError("trace and device image disagree")
        if (
            event["ph"] != "X" or event["name"] != first["name"]
            or meta["grid"] != [8, 13, 1] or meta["block"] != [512, 1, 1]
            or meta["shared memory"] != shared
            or any(meta[k] != first["args"][k] for k in ("stream", "context", "device"))
        ):
            raise ValueError("kernel, geometry or stream changed")
        if meta["correlation"] in identities:
            raise ValueError("duplicate kernel correlation")
        identities.add(meta["correlation"])
        duration = event["dur"]
        if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
            raise ValueError("invalid device duration")
        times.append(duration)
    median = statistics.median(times)
    return {
        "kernel": first["name"], "grid": first["args"]["grid"], "block": first["args"]["block"],
        "task_us": times, "median_us": median, "tflops": 2 * math.prod(SHAPE) / median / 1e6,
    }


def paired_row(report, name):
    records = [r for r in report["results"] if r["artifact"] == name]
    if len(records) != 1:
        raise ValueError("expected one paired record for this artifact")
    row = records[0]
    spec = row["specification"]
    pipeline = spec.get("panel_pipeline", "double")
    shared = shared_size(pipeline)
    candidate = row["compiled"]["X"]
    if (
        row["status"] != "measured" or row["precision_after_timing"] != "passed_3_repeats"
        or row["route"] != "maca_mma" or row["layout"] != "contiguous"
        or row["execution_mode"] != "captured_graph_both"
        or not row["baseline"].startswith("artifact:")
        or row["compiled"]["C"]["backend"] != "maca_torch_mm"
        or candidate["backend"] != "maca_mma" or spec.get("implementation") != "maca_mma"
        or candidate.get("panel_pipeline", "double") != pipeline
        or (pipeline != "double" and (
            spec.get("panel_layout", "paired") != "paired" or candidate.get("shared_bytes") != shared
        ))
        or spec["dtype"] != "bf16" or spec["device"]["name"] != "metax-c500"
        or tuple(spec[key] for key in ("m", "n", "k")) != SHAPE
    ):
        raise ValueError("expected C500 BF16 paired dense panel and native control")
    check_windows(row, require_routes=pipeline != "double")
    return row


def check_image(op, expected, *, pipeline="double"):
    """Reject rebuilds and unavailable native routes before any graph preparation."""
    actual = op.panel_preflight()
    if (
        actual is None or actual["active_blocks_per_mp"] <= 0
        or actual["threads"] != 512 or actual["private_bytes"] != 0
        or actual.get("panel_pipeline", "double") != pipeline
        or actual["shared_bytes"] != shared_size(pipeline) or not expected.get("device_launch")
        or {**actual, "device_launch": True} != expected
    ):
        raise ValueError("native preflight and paired image must match")


def capture_trace(replay, directory):
    """Keep trace preparation independent of the two zero-warmup windows."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    for _ in range(5):
        replay()
    torch.cuda.synchronize()
    start = time.monotonic()
    while time.monotonic() - start < 2:
        for _ in range(16):
            replay()
        torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as capture:
        for _ in range(SAMPLES):
            output = replay()
        torch.cuda.synchronize()
    trace = directory / "task.trace.json"
    capture.export_chrome_trace(str(trace))
    return output, trace.read_bytes()


def profile_panel(artifact, paired, directory):
    import torch
    from device_validate import Artifact, make_inputs, oracle

    def digest(tensor):
        data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        return hashlib.sha256(data).hexdigest()

    expected = paired["compiled"]["X"]
    op = Artifact(artifact)
    if (
        op.manifest["specification"] != paired["specification"]
        or op.manifest["source_sha256"] != paired["source_sha256"]
        or op.manifest["native"]["source_sha256"] != expected["source_sha256"]
    ):
        raise ValueError("profile source differs from the paired candidate")
    pipeline = paired["specification"].get("panel_pipeline", "double")
    check_image(op, expected, pipeline=pipeline)
    x, y, _, _ = make_inputs(op, False)
    for key, tensor in (("x", x), ("y", y)):
        if digest(tensor) != paired["snapshots"][key]:
            raise ValueError("profile inputs differ from timing inputs")
    reference = oracle(op, x, y, None)
    replay = op.capture(x, y)
    resources = op.resources()
    if op.last_route != "maca_mma" or resources["active_blocks_per_mp"] < 1:
        raise ValueError("native panel required, refusing to time a fallback")
    if resources != expected:
        raise ValueError("profile and paired native binaries differ")
    output, data = capture_trace(replay, directory)
    record = task_record(json.loads(data)["traceEvents"], resources, pipeline=pipeline)
    torch.testing.assert_close(output.cpu(), reference, atol=0.02, rtol=0.02)
    for key, tensor in (("x", x), ("y", y), ("X", output)):
        if digest(tensor) != paired["snapshots"][key]:
            raise ValueError("profile inputs or output differ from the paired record")
    return {
        **record, "resources": resources, "snapshots": paired["snapshots"],
        "trace_sha256": hashlib.sha256(data).hexdigest(), "cpu": "passed",
        "protocol": "independent 5 preparations, 2s load, 160 graph device events",
        "torch": str(torch.__version__), "device": torch.cuda.get_device_name(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory for trace and result")
    args = parser.parse_args()
    if os.environ.get("MCPTI_ENABLED") != "ON" or os.environ.get("MACA_GRAPH_LAUNCH_MODE") != "1":
        parser.error("set MCPTI_ENABLED=ON and MACA_GRAPH_LAUNCH_MODE=1")
    paired = args.paired.read_bytes()
    row = paired_row(json.loads(paired), args.artifact.name)
    args.output.mkdir(parents=True, exist_ok=False)
    record = profile_panel(args.artifact, row, args.output)
    record["paired_sha256"] = hashlib.sha256(paired).hexdigest()
    with (args.output / "task.json").open("x", encoding="utf-8") as stream:
        print(json.dumps(record, allow_nan=False, indent=2), file=stream)
    print(f"{record['median_us']:.4f} us, {record['tflops']:.4f} TFLOP/s")


if __name__ == "__main__":
    main()
