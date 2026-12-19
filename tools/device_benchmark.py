"""Same-input C/X/X/C timings with all first-5 and independent first-20 legs.

Event intervals include GPU queue idle gaps. Hardware efficiency is left unknown
until a profiler or matched sustained roofline calibration supplies a denominator.
"""

import argparse
import json
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from device_validate import Artifact, expression, make_inputs, oracle


def baseline(artifact, x, y, points):
    kind = artifact.spec["kind"]

    def call():
        if kind == "map":
            return expression(artifact.spec["expression"], x.float(), y.float()).to(
                x.dtype
            )
        if kind == "transpose":
            return x.t().contiguous()
        if kind in ("row_sum", "row_reduce"):
            value = (
                x.float()
                if kind == "row_sum"
                else expression(artifact.spec.get("expression", {"op": "x"}), x.float(), None)
            )
            return (
                value.mean(-1)
                if artifact.spec.get("reduction") == "mean"
                else value.sum(-1)
            ).to(x.dtype)
        if kind == "rmsnorm":
            return torch.nn.functional.rms_norm(
                x, (x.shape[-1],), y, artifact.spec.get("eps", 1e-6)
            )
        if kind == "matmul":
            return x @ y
        n = artifact.manifest["shape"]["n"]
        out = torch.empty((x.shape[0], n), dtype=x.dtype, device=x.device)
        for e, (start, end) in enumerate(zip(points, points[1:])):
            if start == end:
                continue
            projected = x[start:end] @ y[e].t()
            if kind == "grouped_swiglu":
                gate, up = projected.float().chunk(2, -1)
                projected = (torch.nn.functional.silu(gate) * up).to(x.dtype)
            out[start:end] = projected
        return out

    return call


def leg(call, count):
    samples = []
    for _ in range(count):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        host_start = time.perf_counter_ns()
        output = call()
        end.record()
        end.synchronize()
        samples.append(
            {
                "event_interval_us": start.elapsed_time(end) * 1000,
                "synchronized_call_us": (time.perf_counter_ns() - host_start) / 1000,
            }
        )
    return samples, output


def measure(directory, graphs=False, baseline_artifacts=None, strided=False):
    artifact = Artifact(directory)
    x, y, offsets, _ = make_inputs(artifact, strided)
    if x.numel() == 0:
        return {"artifact": directory.name, "status": "empty_no_work"}
    prepare_start = time.perf_counter_ns()
    points = offsets.cpu().tolist() if offsets is not None else None
    preparation_us = (time.perf_counter_ns() - prepare_start) / 1000
    c = baseline(artifact, x, y, points)
    baseline_name = (
        "PyTorch equivalent operator; grouped baseline uses prepared host offsets"
    )
    if baseline_artifacts is not None:
        control = Artifact(baseline_artifacts / directory.name)
        if (
            control.manifest["shape"] != artifact.manifest["shape"]
            or control.manifest["kind"] != artifact.manifest["kind"]
            or control.manifest["dtype"] != artifact.manifest["dtype"]
        ):
            raise ValueError("baseline artifact contract differs")

        def c():
            return control.launch(x, y, offsets, validate_offsets=False)

        baseline_name = f"artifact:{control.manifest['source_sha256']}:{control.manifest['cache_key']}"

    def candidate():
        return artifact.launch(x, y, offsets, validate_offsets=False)

    initial = {}
    for label, call in (("C", c), ("X", candidate)):
        start = time.perf_counter_ns()
        output = call()
        torch.cuda.synchronize()
        initial[label] = (time.perf_counter_ns() - start) / 1000
    capture_us = None
    if graphs:
        # Both implementations receive the same explicitly captured entry.
        begin = time.perf_counter_ns()
        c_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(c_graph):
            c_output = c()

        def c_replay():
            c_graph.replay()
            return c_output

        c = c_replay
        candidate = artifact.capture(x, y, offsets)
        capture_us = (time.perf_counter_ns() - begin) / 1000
    result = {
        "artifact": directory.name,
        "status": "measured",
        "source_sha256": artifact.manifest["source_sha256"],
        "implementation": artifact.manifest["implementation"],
        "route": artifact.last_route,
        "specification": artifact.spec,
        "layout": "strided_step2" if strided else "contiguous",
        "baseline": baseline_name,
        "entry": "prepared_offsets; candidate retains device offsets",
        "metadata_preparation_us": preparation_us,
        "first_materialization_us": initial,
        "windows": {},
        "hardware_efficiency": None,
        "execution_mode": "captured_graph_both" if graphs else "eager_both",
        "graph_preparation_us": capture_us,
    }
    for count in (5, 20):
        legs = []
        for label, call in (("C", c), ("X", candidate), ("X", candidate), ("C", c)):
            samples, output = leg(call, count)
            legs.append({"label": label, "samples": samples})
        result["windows"][str(count)] = {"legs": legs}
        for metric in ("event_interval_us", "synchronized_call_us"):
            statistic = statistics.mean if count == 5 else statistics.median
            values = {
                label: statistics.mean(
                    statistic([s[metric] for s in current_leg["samples"]])
                    for current_leg in legs
                    if current_leg["label"] == label
                )
                for label in ("C", "X")
            }
            result["windows"][str(count)][metric] = {
                **values,
                "speedup": values["C"] / values["X"],
            }
    # Original numerical contract after timing, with independent CPU reference.
    try:
        reference = oracle(artifact, x, y, offsets)
        tolerance = 2e-5 if x.dtype == torch.float32 else 0.02
        torch.testing.assert_close(c().cpu(), reference, atol=tolerance, rtol=tolerance)
        for repeat in range(3):
            actual = candidate().cpu()
            torch.testing.assert_close(
                actual, reference, atol=tolerance, rtol=tolerance
            )
        result["precision_after_timing"] = "passed_3_repeats"
    except (AssertionError, RuntimeError):
        result["status"] = "precision_failed"
        result["precision_error"] = traceback.format_exc()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--graphs", action="store_true")
    parser.add_argument("--baseline-artifacts", type=Path)
    parser.add_argument("--strided", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("preserve previous timing legs; choose a new output path")
    report = {
        "protocol": "C/X/X/C, every sample retained, first5 arithmetic mean, independent first20 median, equal label legs, no extra warmup",
        "results": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for directory in sorted(args.artifacts.iterdir()):
        if (directory / "manifest.json").is_file():
            try:
                record = measure(
                    directory, args.graphs, args.baseline_artifacts, args.strided
                )
            except Exception:
                record = {
                    "artifact": directory.name,
                    "status": "execution_failed",
                    "error": traceback.format_exc(),
                }
            report["results"].append(record)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(
                json.dumps(
                    {
                        "artifact": record["artifact"],
                        "status": record["status"],
                        "first20": record.get("windows", {})
                        .get("20", {})
                        .get("synchronized_call_us"),
                    }
                ),
                flush=True,
            )
    if not report["results"] or any(
        r["status"] not in ("measured", "empty_no_work") for r in report["results"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
