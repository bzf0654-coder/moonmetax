"""Frozen small-suite correctness runner. All numerical oracles run on CPU."""

import argparse
import json
import logging
import sys
import traceback
from itertools import pairwise
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from moonmetax_runtime import DTYPES, Artifact

logger = logging.getLogger(__name__)


def expression(node, x, y):
    value = _eval(node, x, y)
    return value if torch.is_tensor(value) else torch.full_like(x, value)


def _eval(node, x, y):
    kind = node["op"]
    if kind == "x":
        return x
    if kind == "y":
        return y
    if kind == "constant":
        return node.get("value", 0.0)
    if kind == "square":
        return expression(node["arg"], x, y).square()
    if kind == "silu":
        return torch.nn.functional.silu(expression(node["arg"], x, y))
    left, right = _eval(node["lhs"], x, y), _eval(node["rhs"], x, y)
    return left + right if kind == "add" else left * right


def make_inputs(artifact, strided):
    s, d = artifact.spec, artifact.manifest["shape"]
    m, n, k, e = (d[t] for t in ("m", "n", "k", "groups"))
    dtype = DTYPES[artifact.manifest["dtype"]]
    generator = torch.Generator().manual_seed(20261210)
    stores = []

    def tensor(shape):
        physical = (*shape[:-1], shape[-1] * 2 + 3) if strided else shape
        data = (
            torch.randn(physical, generator=generator, dtype=torch.float32)
            .to(dtype)
            .cuda()
        )
        stores.append(data)
        return data[..., 1 : 1 + shape[-1] * 2 : 2] if strided else data

    kind = s["kind"]
    if kind == "map":
        x, y = tensor((m * n,)), tensor((m * n,))
    elif kind == "matmul":
        x, y = tensor((m, k)), tensor((k, n))
    elif kind.startswith("grouped_"):
        x = tensor((m, k))
        y = tensor((e, n * (2 if kind == "grouped_swiglu" else 1), k))
    else:
        x = tensor((m, n))
        y = tensor((n,)) if kind == "rmsnorm" else None
    if kind.startswith("grouped_"):
        sizes = [0] * e
        # Fixed representative imbalance and empty group, shared by all methods.
        for i in range(m):
            sizes[1 + (i % (e - 1)) if e > 1 else 0] += 1
        offsets = torch.tensor(
            [0] + list(__import__("itertools").accumulate(sizes)),
            dtype=torch.int64,
            device=x.device,
        )
    else:
        offsets = None
    return x, y, offsets, stores


def oracle(artifact, x, y, offsets):
    s = artifact.spec
    dtype = x.dtype
    x = x.cpu().float()
    y = y.cpu().float() if y is not None else None
    kind = s["kind"]
    if kind == "map":
        return expression(s["expression"], x, y).to(dtype)
    if kind == "transpose":
        return x.t().to(dtype)
    if kind in ("row_sum", "row_reduce"):
        values = x if kind == "row_sum" else expression(s.get("expression", {"op": "x"}), x, None)
        return (values.mean(-1) if s.get("reduction") == "mean" else values.sum(-1)).to(
            dtype
        )
    if kind == "rmsnorm":
        return (
            x * torch.rsqrt(x.square().mean(-1, keepdim=True) + s.get("eps", 1e-6)) * y
        ).to(dtype)
    if kind == "matmul":
        return (x @ y).to(dtype)
    result = torch.empty((x.shape[0], artifact.manifest["shape"]["n"]), dtype=dtype)
    points = offsets.cpu().tolist()
    for group, (start, end) in enumerate(pairwise(points)):
        projected = (x[start:end] @ y[group].t()).to(dtype)
        if kind == "grouped_swiglu":
            gate, up = projected.float().chunk(2, -1)
            projected = (torch.nn.functional.silu(gate) * up).to(dtype)
        result[start:end] = projected
    return result


def check_packed_dispatch(artifact, x, y, expected, route):
    """Exercise launcher reuse with new addresses, alignment, strides and streams."""
    def stepped(tensor, shift, padding):
        rows, cols = tensor.shape
        storage = tensor.new_full((rows, cols * 2 + padding), -17)
        view = storage[:, shift : shift + cols * 2 : 2]
        view.copy_(tensor)
        return view, storage, storage.clone()

    # Change alignment alone, then change only the row stride. The second
    # launch in each pair reuses the signature but gets new pointer values.
    count = 0
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for shift, padding in ((0, 3), (0, 7), (1, 3)):
        inputs = []
        for i in range(2):
            left = stepped(x if i == 0 else -x, shift, padding)
            right = stepped(y, shift, padding)
            inputs.append((left, right))
        ready = torch.cuda.Event()
        ready.record()
        outputs = []
        for stream, (left, right) in zip(streams, inputs):
            stream.wait_event(ready)
            with torch.cuda.stream(stream):
                outputs.append(artifact.launch(left[0], right[0]))
                assert artifact.last_route == route
        torch.cuda.synchronize()
        for i, (output, pair) in enumerate(zip(outputs, inputs)):
            target = expected if i == 0 else oracle(artifact, pair[0][0], pair[1][0], None)
            torch.testing.assert_close(output.cpu(), target, atol=0.02, rtol=0.02)
            for _, storage, original in pair:
                assert torch.equal(storage, original), "packed input or guard modified"
            count += 1
    return count


def run(directory):
    record = {"directory": str(directory), "passed": False, "checks": []}
    artifact = Artifact(directory)
    record["source_sha256"] = artifact.manifest["source_sha256"]
    for strided in (False, True):
        x, y, offsets, stores = make_inputs(artifact, strided)
        originals = [v.clone() for v in stores]
        expected = oracle(artifact, x, y, offsets)
        actuals = []
        for repeat in range(3):
            actual = artifact.launch(x, y, offsets)
            torch.cuda.synchronize()
            actuals.append(actual.cpu())
            atol, rtol = (2e-5, 2e-5) if x.dtype == torch.float32 else (0.02, 0.02)
            torch.testing.assert_close(actuals[-1], expected, atol=atol, rtol=rtol)
        assert torch.equal(actuals[0], actuals[1]) and torch.equal(
            actuals[1], actuals[2]
        ), "unstable repeated output"
        assert all(torch.equal(a, b) for a, b in zip(stores, originals)), (
            "input/guard modified"
        )
        route = artifact.last_route
        resources = artifact.resources()
        if actual.numel():
            # Use an independently owned, padded output and verify every guard.
            physical_shape = (*actual.shape[:-1], actual.shape[-1] * 2 + 3)
            backing = torch.full(physical_shape, -64.0, dtype=x.dtype, device=x.device)
            output_view = backing[..., 1 : 1 + actual.shape[-1] * 2 : 2]
            guarded = artifact.launch(x, y, offsets, out=output_view)
            assert artifact.last_route == "generated_triton", "strided out must use generated kernel"
            torch.testing.assert_close(guarded.cpu(), expected, atol=atol, rtol=rtol)
            written = torch.zeros(physical_shape, dtype=torch.bool, device=x.device)
            written[..., 1 : 1 + actual.shape[-1] * 2 : 2] = True
            assert bool(torch.all(backing[~written] == -64)), "output guard modified"
            try:
                artifact.launch(x, y, offsets, out=x)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid or aliasing output was accepted")
            if route in ("maca_pack_mm", "maca_pack_mma"):
                for left, right in [(x.contiguous(), y), (x, y.contiguous())]:
                    mixed = artifact.launch(left, right)
                    expected_route = (
                        "maca_torch_mm"
                        if left.is_contiguous() and right.is_contiguous()
                        else "generated_triton"
                    )
                    assert artifact.last_route == expected_route
                    torch.testing.assert_close(mixed.cpu(), expected, atol=atol, rtol=rtol)
                lhs, rhs, _, _ = make_inputs(artifact, True)
                replay = artifact.capture(lhs, rhs)
                assert artifact.last_route == route
                assert resources["workspace_bytes"] == (x.numel() + y.numel()) * x.element_size()
                assert resources["pack_binary_sha256"]
                if route == "maca_pack_mma":
                    assert resources["binary_sha256"] and resources["active_blocks_per_mp"] > 0
                    assert resources["threads"] == 512 and resources["private_bytes"] == 0
                else:
                    assert resources["binary_sha256"] is None
                # The captured graph must read both operands again, even when
                # their addresses are unchanged. Never use its output as oracle.
                for operand in (lhs, rhs):
                    operand.neg_()
                    updated = oracle(artifact, lhs, rhs, offsets)
                    torch.testing.assert_close(replay().cpu(), updated, atol=atol, rtol=rtol)
                assert all(torch.equal(a, b) for a, b in zip(stores, originals))
                record["packed_replay_updates"] = 2
                record["mixed_stride_checks"] = 2
                record["packed_dispatch_checks"] = check_packed_dispatch(
                    artifact, x, y, expected, route
                )
        if offsets is not None:
            alternate = offsets.clone()
            if len(alternate) > 2:
                alternate[1:-1] = 0
            alternate_expected = oracle(artifact, x, y, alternate)
            alternate_actual = artifact.launch(x, y, alternate).cpu()
            torch.testing.assert_close(
                alternate_actual, alternate_expected, atol=0.02, rtol=0.02
            )
            broken = offsets.clone()
            broken[-1] += 1
            try:
                artifact.launch(x, y, broken)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid offsets accepted")
            streams = [torch.cuda.Stream(), torch.cuda.Stream()]
            # Establish cross-stream dependency for all freshly created inputs.
            ready = torch.cuda.Event()
            ready.record()
            outputs = []
            for stream in streams:
                stream.wait_event(ready)
                with torch.cuda.stream(stream):
                    outputs.append(
                        artifact.launch(x, y, offsets, validate_offsets=False)
                    )
            torch.cuda.synchronize()
            for output in outputs:
                torch.testing.assert_close(output.cpu(), expected, atol=0.02, rtol=0.02)
        record["checks"].append(
            {
                "strided": strided,
                "route": route,
                "resources": resources,
                "max_abs": float((actuals[0].float() - expected.float()).abs().max())
                if actual.numel()
                else 0.0,
                "stable_runs": 3,
            }
        )
    record["passed"] = True
    record["compiled_resources"] = record["checks"][-1]["resources"]
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("preserve the earlier validation; select a new output")
    report = {
        "environment": {
            "torch": torch.__version__,
            "maca": getattr(torch.version, "maca", None),
            "device": str(torch.cuda.get_device_properties(0)),
        },
        "results": [],
    }
    for directory in sorted(args.artifacts.iterdir()):
        if not (directory / "manifest.json").is_file():
            continue
        try:
            result = run(directory)
        except Exception:
            logger.exception("Validation failed for %s", directory.name)
            result = {
                "directory": str(directory),
                "passed": False,
                "error": traceback.format_exc(),
            }
        report["results"].append(result)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    if not report["results"] or any(not x["passed"] for x in report["results"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
