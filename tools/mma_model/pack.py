"""Evaluate the emitted pack_pair on CPU, one scalar lane at a time.

Use trusted, locally generated MoonMetaX artifacts only. This checks addressing
and masks, not how Triton lowers them or how the device schedules the launch.
"""

import argparse
import hashlib
import importlib.util
import json
import sys
from array import array
from pathlib import Path
from types import ModuleType
from unittest.mock import patch


def sha(data):
    return hashlib.sha256(data).hexdigest()


def cdiv(a, b):
    return (a + b - 1) // b


class Address:
    __slots__ = ("memory", "offset")

    def __init__(self, memory, offset):
        self.memory = memory
        self.offset = offset

    def __add__(self, delta):
        return Address(self.memory, self.offset + delta)


class Memory:
    """A typed pointer paired with an independent read/write ownership map."""

    def __init__(self, rows, cols, stride, shift, values=None):
        self.rows = rows
        self.cols = cols
        self.stride = stride
        self.shift = shift
        self.readonly = values is not None
        self.hits = bytearray(rows * cols)
        self.values = array("H", [0x7FC1]) * (rows * stride + shift + 8)
        if self.readonly:
            if len(values) != rows * cols * 2 or stride < 2 * cols or shift < 0:
                raise ValueError("invalid input backing")
            source = memoryview(values).cast("H")
            for r in range(rows):
                i = shift + r * stride
                self.values[i:i + cols * 2:2] = array("H", source[r * cols:(r + 1) * cols])

    def __add__(self, index):
        return Address(self, index)

    def take(self, offset, reading):
        if self.readonly != reading:
            raise ValueError("wrong memory direction")
        row, col = divmod(offset, self.stride)
        if reading:
            if col % 2:
                raise ValueError("read from a stride gap")
            col //= 2
        if not (0 <= row < self.rows and col < self.cols):
            raise ValueError("out-of-bounds pack access")
        index = row * self.cols + col
        if self.hits[index]:
            raise ValueError("duplicate pack access")
        self.hits[index] = 1
        return offset + self.shift

    def finish(self):
        if 0 in self.hits:
            raise ValueError("incomplete pack coverage")
        if not self.readonly:
            if any(v != 0x7FC1 for v in self.values[:self.shift] + self.values[-8:]):
                raise ValueError("scratch guard overwritten")
            return self.values[self.shift:-8].tobytes()


class Language(ModuleType):
    constexpr = int
    cdiv = staticmethod(cdiv)

    def program_id(self, axis):
        if axis != 0:
            raise ValueError("expected one-dimensional pack grid")
        return self.block

    def arange(self, start, end):
        if start != 0 or end != self.width:
            raise ValueError("wrong pack width")
        return self.lane

    @staticmethod
    def load(ptr, mask, other):
        if not mask:
            return other
        region, offset = ptr.memory, ptr.offset
        return region.values[region.take(offset, True)]

    @staticmethod
    def store(ptr, value, mask):
        if mask:
            region, offset = ptr.memory, ptr.offset
            region.values[region.take(offset, False)] = value


def load_kernel(folder):
    source = folder / "kernel.py"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if manifest["source_sha256"] != sha(source.read_bytes()):
        raise ValueError("pack source hash mismatch")
    if manifest["implementation"] not in ("maca_pack_mma", "maca_pack_mm"):
        raise ValueError("missing pack contract")
    lang = Language("triton.language")
    triton = ModuleType("triton")
    triton.language = lang
    triton.jit = lambda f: f
    spec = importlib.util.spec_from_file_location("checked_packing", source)
    module = importlib.util.module_from_spec(spec)
    deps = {"torch": ModuleType("torch"), "triton": triton, "triton.language": lang}
    with patch.dict(sys.modules, deps):
        spec.loader.exec_module(module)
    return module.pack_pair, lang, manifest


def packed(kernel, lang, manifest, left, right, *, shift=1, padding=3):
    m, n, k = (manifest["shape"][key] for key in ("m", "n", "k"))
    if m < 1 or min(n, k) <= 1 or not 0 <= shift < padding:
        raise ValueError("expected a nonempty pair with two step-2 views")
    if manifest["pack"]["workspace_bytes"] != (m + n) * k * 2:
        raise ValueError("scratch size mismatch")
    sa, sb = 2 * k + padding, 2 * n + padding
    a, b = Memory(m, k, sa, shift, left), Memory(k, n, sb, shift, right)
    pa, pb = Memory(m, k, k, 8), Memory(k, n, n, 8)
    lang.width = manifest["pack"]["block"]
    grid = cdiv(m * k, lang.width) + cdiv(k * n, lang.width)
    for block in range(grid):
        lang.block = block
        for lane in range(lang.width):
            lang.lane = lane
            kernel(a, b, pa, pb, m, n, k, sa, sb, lang.width)
    a.finish()
    b.finish()
    x, y = pa.finish(), pb.finish()
    if x != left or y != right:
        raise ValueError("packed values disagree with the original logical operands")
    return x, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("left", type=Path, help="logical contiguous BF16 bytes")
    parser.add_argument("right", type=Path, help="logical contiguous BF16 bytes")
    parser.add_argument("output", type=Path, help="new file with both packed matrices in order")
    args = parser.parse_args()
    if sys.byteorder != "little":
        parser.error("little endian host required")
    if args.output.exists():
        parser.error("choose a fresh results path")
    kernel, lang, info = load_kernel(args.artifact)
    a, b = packed(kernel, lang, info, args.left.read_bytes(), args.right.read_bytes())
    with args.output.open("xb") as file:
        file.write(a)
        file.write(b)
    print(json.dumps({"source": info["source_sha256"], "left": sha(a), "right": sha(b),
                      "bytes": len(a) + len(b), "passed": True, "device_launch": False}))


if __name__ == "__main__":
    main()
