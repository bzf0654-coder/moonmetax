"""Run an independent correctness suite on generated C500 artifacts.

The general validator covers CPU references, repeatability, both input
layouts, a strided output with guards and alias rejection. Additional checks
exercise the native dispatch, including storage passed by the caller.
"""

import argparse
import hashlib
import json
import traceback
from pathlib import Path

from device_validate import Artifact, make_inputs, oracle, run, torch
from preflight_mma import check_pipeline


def close(actual, expected):
    torch.testing.assert_close(actual.cpu(), expected, atol=0.02, rtol=0.02, equal_nan=True)


def shifted(tensor):
    storage = tensor.new_full((tensor.numel() + 1,), -53)
    view = storage[1:].view_as(tensor)
    view.copy_(tensor)
    return view


def check_panel(artifact):
    a, b, _, _ = make_inputs(artifact, False)
    expected = oracle(artifact, a, b, None)
    m, n = expected.shape
    storage = a.new_full((m * n + 32,), -61)
    out = storage[16:-16].view(m, n)
    assert artifact.launch(a, b, out=out) is out
    assert artifact.last_route == "maca_mma"
    close(out, expected)
    assert bool((storage[:16] == -61).all() and (storage[-16:] == -61).all())
    fallback = "maca_torch_mm" if artifact.pack_pair is not None else "generated_triton"
    for x, y, z in ((shifted(a), b, out), (a, shifted(b), out), (a, b, shifted(out))):
        close(artifact.launch(x, y, out=z), expected)
        assert artifact.last_route == fallback
    # Keep shapes and pointers fixed while changing the contents of both operands.
    replay = artifact.capture(a, b)
    assert artifact.last_route == "maca_mma"
    for operand in (a, b):
        operand.neg_()
        close(replay(), oracle(artifact, a, b, None))
    # Different inputs and independently owned outputs on non-default streams.
    inputs = [(a, b), (a.neg(), b)]
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    ready = torch.cuda.Event()
    ready.record()
    outputs = []
    for stream, (x, y) in zip(streams, inputs):
        stream.wait_event(ready)
        with torch.cuda.stream(stream):
            outputs.append(artifact.launch(x, y))
            assert artifact.last_route == "maca_mma"
    torch.cuda.synchronize()
    assert outputs[0].data_ptr() != outputs[1].data_ptr()
    for output, (x, y) in zip(outputs, inputs):
        close(output, oracle(artifact, x, y, None))
    if m >= 3:
        a[0, 0], a[1, 0], a[2, 0] = float("nan"), float("inf"), -float("inf")
        close(artifact.launch(a, b), oracle(artifact, a, b, None))
    return {
        "guarded_dense_output": True, "misaligned_fallbacks": 3,
        "graph_input_updates": 2, "streams_checked": 2, "special_rows": 3 if m >= 3 else 0,
    }


def validate(directory, enabled):
    record = run(directory)
    record["directory"] = directory.name
    dense, stepped = record["checks"]
    native = Artifact(directory)
    meta = native.manifest
    assert meta["implementation"] in ("maca_mma", "maca_pack_mma")
    assert meta["native"]["enabled"] is enabled
    record["panel_pipeline"] = check_pipeline(meta, dense["resources"] if enabled else None)
    if meta["shape"]["m"] == 0:
        assert not any(row["resources"]["device_launch"] for row in record["checks"])
        return record
    if meta["implementation"] == "maca_pack_mma":
        assert stepped["route"] == ("maca_pack_mma" if enabled else "maca_pack_mm")
        assert dense["route"] == ("maca_mma" if enabled else "maca_torch_mm")
        assert stepped["resources"]["workspace_bytes"] == meta["pack"]["workspace_bytes"]
        assert record["packed_replay_updates"] == 2 and record["mixed_stride_checks"] == 2
        assert record["packed_dispatch_checks"] == 6
        if enabled:
            for key in ("binary_sha256", "device_sha256", "active_blocks_per_mp", "source_sha256"):
                assert stepped["resources"][key] == dense["resources"][key]
    else:
        assert stepped["route"] == "generated_triton"
        assert dense["route"] == ("maca_mma" if enabled else "generated_triton")
    if enabled:
        src = hashlib.sha256((directory / "kernel.cpp").read_bytes()).hexdigest()
        resources = dense["resources"]
        assert src == resources["source_sha256"]
        assert resources["active_blocks_per_mp"] > 0
        assert resources["threads"] == 512 and resources["max_block_size"] >= 512
        assert resources["device_sha256"] and resources["private_bytes"] == 0
        assert resources["binary_sha256"] and resources["workspace_bytes"] == 0
        record["panel"] = check_panel(native)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    cases = json.loads((args.suite / "suite.json").read_text())
    failures = 0
    with args.report.open("x") as stream:
        for name, m, n, k, enabled in cases:
            try:
                directory = args.suite / name
                shape = json.loads((directory / "manifest.json").read_text())["shape"]
                assert [shape[key] for key in ("m", "n", "k")] == [m, n, k]
                record = validate(directory, enabled)
            except (AssertionError, OSError, RuntimeError, TypeError, ValueError, LookupError):
                failures += 1
                record = {"directory": name, "passed": False, "failure": traceback.format_exc()}
                print(record["failure"], flush=True)
            print(json.dumps(record), file=stream, flush=True)
            print(name, "PASS" if record["passed"] else "FAIL", flush=True)
    if failures:
        raise SystemExit(f"{failures} failed")


if __name__ == "__main__":
    main()
