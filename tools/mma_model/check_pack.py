"""Run small deterministic CPU layout checks on a compiled packed suite."""

import json
import random
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from pack import load_kernel, packed


def negative_checks(fn, lang, spec, left, right):
    """Inject faults at the emitted load/store boundary on a non-square tail."""
    load, store = lang.load, lang.store

    def wrong_stride(a, b, pa, pb, m, n, k, sa, sb, width):
        fn(a, b, pa, pb, m, n, k, sa + 1, sb, width)

    def repeated(ptr, value, mask):
        store(ptr, value, mask)
        store(ptr, value, mask)

    faults = [
        (fn, {"load": lambda p, mask, other: load(p + 1, mask, other)}, "read from a stride gap"),
        (wrong_stride, {}, "read from a stride gap"),
        (fn, {"store": repeated}, "duplicate pack access"),
        (fn, {"store": lambda p, v, mask: store(p, v, mask and p.offset != 0)}, "incomplete pack coverage"),
        (fn, {"store": lambda p, v, mask: store(p, v, True)}, "out-of-bounds pack access"),
        (fn, {"store": lambda p, v, mask: store(p, v ^ 1, mask)}, "packed values disagree"),
    ]
    for kernel, changes, expected in faults:
        try:
            with patch.multiple(lang, **changes) if changes else nullcontext():
                packed(kernel, lang, spec, left, right)
        except ValueError as error:
            if not str(error).startswith(expected):
                raise
        else:
            raise ValueError("missed packing fault: " + expected)
    return len(faults)


def check(folder):
    rng = random.Random(20261210)
    count = 0
    empty = 0
    rejected = 0
    for name, m, n, k, enabled in json.loads((folder / "suite.json").read_bytes()):
        fn, lang, spec = load_kernel(folder / name)
        if enabled != spec["native"]["enabled"] or spec["pack"]["inner_stride"] != 2:
            raise ValueError("unexpected route")
        if not m:
            if spec["pack"]["workspace_bytes"]:
                raise ValueError("empty shape with scratch")
            empty += 1
            continue
        if name == "large_matmul":
            continue
        left, right = rng.randbytes(2 * m * k), rng.randbytes(2 * n * k)
        if name == "one_extra_row":
            rejected = negative_checks(fn, lang, spec, left, right)
        for shift, padding in ((0, 3), (1, 7)):
            packed(fn, lang, spec, left, right, shift=shift, padding=padding)
            count += 1
    if (count, empty, rejected) != (18, 1, 6):
        raise ValueError("incomplete fixture set")
    return {"layouts": count, "empty": empty, "faults_rejected": rejected, "device_launch": False}


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]))))
