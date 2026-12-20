"""Run a CPU panel model against independent FP32 matmul, without MACA."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import torch


def sha(data):
    return hashlib.sha256(data).hexdigest()


def raw(tensor):
    return tensor.view(torch.uint8).numpy().tobytes()


def check(binary, digest, index, name, m, n, k):
    generator = torch.Generator().manual_seed(20261210)
    left = torch.randn((m, k), generator=generator).bfloat16()
    right = torch.randn((k, n), generator=generator).bfloat16()
    ref = (left.float() @ right.float()).bfloat16()
    a, b = raw(left), raw(right)
    row = {
        "kernel": name, "shape": [m, n, k], "exe": digest,
        "left": sha(a), "right": sha(b), "reference": sha(raw(ref)), "passed": False,
    }
    try:
        run = subprocess.run(
            [str(binary), str(index)], input=a + b, capture_output=True, timeout=150, check=False
        )
    except subprocess.TimeoutExpired:
        return {**row, "status": "timeout"}
    row.update(
        model=sha(run.stdout), status=run.returncode,
        stderr=run.stderr.decode(errors="replace")[-650:],
    )
    if run.returncode == 0 and len(run.stdout) == m * n * 2:
        result = torch.frombuffer(bytearray(run.stdout), dtype=torch.bfloat16).view(m, n)
        diff = (result.float() - ref.float()).abs()
        row.update(
            diff_elements=int(torch.count_nonzero(diff)),
            max_abs=float(diff.max()) if bool(torch.isfinite(diff).all()) else None,
            passed=bool(torch.allclose(result.float(), ref.float(), atol=0.02, rtol=0.02)),
        )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("suite", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--case", help="restrict a diagnostic, e.g. one_panel for negative controls")
    args = parser.parse_args()
    cases = json.loads((args.suite / "suite.json").read_text(encoding="utf-8"))
    selected = [
        (i, name, m, n, k)
        for i, (name, m, n, k, enabled) in enumerate(cases)
        if enabled and args.case in (None, name)
    ]
    if not selected:
        parser.error("no enabled cases selected")
    binary = args.binary.resolve()
    digest = sha(binary.read_bytes())
    failed = 0
    with args.report.open("x", encoding="utf-8") as report:
        for case in selected:
            row = check(binary, digest, *case)
            failed += int(not row["passed"])
            print(json.dumps(row, allow_nan=False), file=report, flush=True)
            print(row["kernel"], row["status"], row.get("max_abs"), row["passed"], flush=True)
    if failed:
        raise SystemExit(f"{failed} failed")


if __name__ == "__main__":
    main()
