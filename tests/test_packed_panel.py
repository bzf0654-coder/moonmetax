"""Test dispatch, stream binding and failure handling without a GPU."""

import hashlib
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime"


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Tensor:
    ndim = 2
    requires_grad = False
    negative = False
    dtype = "bf16"
    device = SimpleNamespace(type="cuda", index=0)
    next_address = 0x100000

    def __init__(self, shape, strides=None):
        self.shape = shape
        self.strides = strides or (shape[1], 1)
        self.address = Tensor.next_address
        Tensor.next_address += 0x100000

    def numel(self):
        return math.prod(self.shape)

    def stride(self, axis=None):
        return self.strides if axis is None else self.strides[axis]

    def data_ptr(self):
        return self.address

    def is_neg(self):
        return self.negative

    def is_contiguous(self):
        return self.strides == (self.shape[1], 1)

    def new_empty(self, shape):
        return Tensor(shape)


class Pack:
    def __init__(self, enqueue):
        self.enqueue = enqueue
        self.binary = Cached(self)
        self.builds = []

    def __getitem__(self, grid):
        self.builds.append(grid)

        def launch(a, b, x, y, *args, **kwargs):
            self.binary.launch(a, b, x, y)
            return self.binary

        return launch


class Cached:
    n_regs = 20
    n_spills = 0

    def __init__(self, pack):
        self.pack = pack
        self.asm = {"mcfatbin": b"packed"}

    def __getitem__(self, grid):
        return self.launch

    def launch(self, a, b, x, y):
        self.pack.enqueue("pack", a.data_ptr(), b.data_ptr(), x.data_ptr(), y.data_ptr())


class PackedPanelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.stream = 5
        self.current = 0
        self.events = []
        self.commands = None
        self.pack = Pack(self.enqueue)
        self.library = Mock(side_effect=self.library_mm)
        self.run_panel = Mock(side_effect=self.submit)
        self.handle = SimpleNamespace(resident_blocks=Mock(return_value=1))
        self.generated = Mock()
        fallback = type("Fallback", (), {"__getitem__": lambda _, grid: self.generated})()
        graph = Mock()
        graph.replay.side_effect = lambda: self.events.extend(self.recorded)
        cuda = SimpleNamespace(
            current_device=lambda: self.current,
            current_stream=lambda: SimpleNamespace(cuda_stream=self.stream),
            get_device_properties=lambda _: SimpleNamespace(name="MetaX C500", warp_size=64),
            synchronize=lambda: None, CUDAGraph=lambda: graph, graph=self.capture,
        )
        torch = SimpleNamespace(
            cuda=cuda, Tensor=Tensor, float16="f16", bfloat16="bf16", float32="f32",
            version=SimpleNamespace(maca="3.5"), device=lambda *args: Tensor.device,
            empty=lambda shape, **kwargs: Tensor(shape),
            _C=SimpleNamespace(_overlaps=lambda a, b: a.address == b.address),
            pack=self.pack, native=self.library, generated=fallback,
        )
        triton = SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b, __version__="3.0.0")
        deps = patch.dict(sys.modules, {"torch": torch, "triton": triton})
        deps.start()
        self.addCleanup(deps.stop)
        dirs = patch.object(sys, "path", [str(RUNTIME), *sys.path])
        dirs.start()
        self.addCleanup(dirs.stop)
        import moonmetax_maca as maca
        rt = module_at("packed_runtime", RUNTIME / "moonmetax_runtime.py")
        with patch.object(maca, "_compile", return_value=(
            self.handle, self.run_panel,
            {"binary_sha256": "panel", "private_bytes": 0, "shared_bytes": 65536}
        )):
            self.panel = maca._Panel((16, 256, 64), b"test")
        self.loader = patch.object(maca, "load_panel", return_value=self.panel)
        self.load = self.loader.start()
        self.addCleanup(self.loader.stop)
        self.factory = rt.Artifact
        self.input = Tensor((16, 64), (131, 2))
        self.weight = Tensor((64, 256), (515, 2))
        src = b"import torch\nkernel,pack_pair,native_mm=torch.generated,torch.pack,torch.native\n"
        (self.folder / "kernel.py").write_bytes(src)
        self.meta = {
            "specification": {"kind": "matmul", "implementation": "maca_pack_mma",
                                  "device": {"name": "metax-c500"}},
            "cache_key": "pack_test", "source_sha256": hashlib.sha256(src).hexdigest(),
            "kind": "matmul", "dtype": "bf16", "target": "metax-c500", "warp_size": 64,
            "native": {"source_sha256": "panel-source"}, "implementation": "maca_pack_mma",
            "shape": {"m": 16, "k": 64, "n": 256, "groups": 1}, "fallback": "generated_triton",
            "schedule": {"num_warps": 8, "num_stages": 2, "block_m": 128, "block_n": 128, "block_k": 32},
            "pack": {"inner_stride": 2, "block": 1024, "num_warps": 4, "workspace_bytes": 34816},
        }

    def make_op(self):
        (self.folder / "manifest.json").write_text(json.dumps(self.meta))
        return self.factory(self.folder)

    def enqueue(self, op, *addresses):
        queue = self.commands if self.commands is not None else self.events
        queue.append((op, self.stream, *addresses))

    def submit(self, a, b, out, m, n, k, stream):
        self.assertEqual((m, n, k, stream), (16, 256, 64, self.stream))
        self.enqueue("panel", a, b, out)
        return 0

    def library_mm(self, a, b, out):
        self.enqueue("library", a.data_ptr(), b.data_ptr(), out.data_ptr())
        return out

    @contextmanager
    def capture(self, graph):
        self.commands = []
        try:
            yield
        finally:
            self.recorded = self.commands
            self.commands = None

    def test_fresh_workspace_and_cached_launcher_on_the_current_stream(self):
        op = self.make_op()
        pairs = []
        for stream in (5, 19):
            self.stream = stream
            a = Tensor(self.input.shape, self.input.stride())
            b = Tensor(self.weight.shape, self.weight.stride())
            out = op.launch(a, b)
            pack, panel = self.events[-2:]
            self.assertEqual(pack[:4], ("pack", stream, a.address, b.address))
            self.assertEqual(panel, ("panel", stream, *pack[4:], out.address))
            pairs.append(pack[4:])
        self.assertNotEqual(*pairs)
        self.assertEqual(self.pack.builds, [(17,)])
        self.assertEqual(op.last_route, "maca_pack_mma")
        props = op.resources()
        self.assertEqual(props["binary_sha256"], "panel")
        self.assertEqual(props["pack_binary_sha256"], hashlib.sha256(b"packed").hexdigest())
        self.assertEqual(props["workspace_bytes"], 34816)
        self.assertEqual(props["backend"], "maca_pack_mma")
        self.library.assert_not_called()
        self.input.address += 2
        op.launch(self.input, self.weight)
        self.input.strides = (139, 2)
        op.launch(self.input, self.weight)
        self.assertEqual(len(self.pack.builds), 3)

    def test_capture_contains_both_stages_and_replays_the_bound_output(self):
        op = self.make_op()
        replay = op.capture(self.input, self.weight)
        self.assertEqual([e[0] for e in self.recorded], ["pack", "panel"])
        self.assertIs(replay(), replay())
        self.assertEqual(self.events[2:], self.recorded * 2)
        self.assertEqual(self.recorded[0][4:], self.recorded[1][2:4])

    def test_declined_panel_uses_the_already_packed_operands_once(self):
        op = self.make_op()
        for cause in ("alignment", "residency", "unavailable"):
            out = Tensor((16, 256))
            if cause == "alignment":
                out.address += 2
            elif cause == "residency":
                self.panel.active_blocks = 0
            else:
                op._panel = None
            self.assertIs(op.launch(self.input, self.weight, out=out), out)
            first, second = self.events[-2:]
            self.assertEqual(second, ("library", self.stream, *first[4:], out.address))
            self.assertEqual(op.last_route, "maca_pack_mm")
            self.assertIsNone(op.resources()["binary_sha256"])
        self.assertEqual(self.library.call_count, 3)
        self.run_panel.assert_not_called()

    def test_no_retry_or_stale_success_after_a_native_error(self):
        op = self.make_op()
        op.launch(self.input, self.weight)
        self.run_panel.side_effect = None
        self.run_panel.return_value = 700
        with self.assertRaisesRegex(RuntimeError, "700"):
            op.launch(self.input, self.weight)
        self.assertEqual(op.last_route, "pack_submitted")
        self.assertTrue(op.resources()["device_launch"])
        self.assertIsNone(op.resources()["binary_sha256"])
        self.library.assert_not_called()
        self.assertEqual(self.run_panel.call_count, 2)

    def test_invalid_contract_guard_device_and_alias_stop_before_packing(self):
        self.meta["pack"]["workspace_bytes"] -= 1
        with self.assertRaisesRegex(ValueError, "packing contract"):
            self.make_op()
        self.load.assert_not_called()
        self.meta["pack"]["workspace_bytes"] += 1
        op = self.make_op()
        out = Tensor((16, 256))
        out.address = self.input.address
        with self.assertRaisesRegex(ValueError, "independent"):
            op.launch(self.input, self.weight, out=out)
        self.input.negative = True
        with self.assertRaisesRegex(ValueError, "negative"):
            op.launch(self.input, self.weight)
        self.input.negative = False
        op._panel_device = 1
        with self.assertRaisesRegex(ValueError, "different MACA device"):
            op.launch(self.input, self.weight)
        self.assertFalse(self.events)

    def test_one_strided_operand_or_strided_output_cannot_pack(self):
        op = self.make_op()
        a, b = Tensor(self.input.shape), Tensor(self.weight.shape)
        op.launch(a, b)
        self.assertEqual(op.last_route, "maca_mma")
        self.assertEqual(op.resources()["workspace_bytes"], 0)
        for left, right in ((a, self.weight), (self.input, b)):
            op.launch(left, right)
            self.assertEqual(op.last_route, "generated_triton")
        out = Tensor((16, 256), (515, 2))
        self.assertIs(op.launch(self.input, self.weight, out=out), out)
        self.assertEqual(op.last_route, "generated_triton")
        self.assertEqual(self.generated.call_count, 3)
        self.assertFalse(self.pack.builds)
