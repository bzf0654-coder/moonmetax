"""Hardware-free tests of the C500 ABI and the 32-bit address guard."""

import hashlib
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"
with patch.object(sys, "path", [str(RUNTIME), *sys.path]):
    import moonmetax_maca as maca
SPEC = importlib.util.spec_from_file_location("preflight", RUNTIME.parent / "tools/preflight_mma.py")
preflight = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preflight)


def contract():
    return {
        "specification": {"m": 16, "n": 256, "k": 64, "device": {"name": "metax-c500"}},
        "shape": {"m": 16, "n": 256, "k": 64},
        "schedule_scope": "fallback",
        "native": {
            "enabled": True, "arch": "xcore1000", "grid": [1, 1],
            "layout": "row_major", "alignment_bytes": 16,
            "workspace_bytes": 0, "input_segment_bits": 32, "min_active_blocks_per_mp": 1,
            "schedule": {
                "mode": "maca_mma", "block_m": 160, "block_n": 256, "block_k": 64,
                "num_warps": 8, "num_stages": 2, "shared_estimate_bytes": 65536,
            },
            "source_sha256": hashlib.sha256(b"test").hexdigest(),
        },
    }


class PanelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        (self.path / "kernel.cpp").write_bytes(b"test")
        self.props = SimpleNamespace(shared_memory_per_block=65536)
        self.run_kernel = Mock(return_value=0)
        self.handle = SimpleNamespace(resident_blocks=Mock(return_value=1))
        compiler = patch.object(maca, "_compile", return_value=(
            self.handle, self.run_kernel, {"binary_sha256": "binary", "shared_bytes": 65536}
        ))
        self.compile = compiler.start()
        self.addCleanup(compiler.stop)

    def test_alignment_span_and_stream(self):
        panel = maca.load_panel(self.path, contract(), self.props)
        self.compile.assert_called_once_with(b"test", (16, 256, 64))
        boundary = 3 << 32
        start_a = boundary - 16 * 64 * 2
        start_b = boundary - 256 * 64 * 2
        for a, b, c in (
            (0, 2048, 3072), (1024, 0, 3072), (1024, 2048, 0),
            (start_a + 16, 1024, 2048),
            (1024, start_b + 16, 2048),
            (1026, 2048, 3072), (1024, 2052, 3072), (1024, 2048, 3080),
        ):
            self.assertFalse(panel.try_launch(a, b, c, 37))
        self.run_kernel.assert_not_called()
        self.assertTrue(panel.try_launch(start_a, start_b, 2048, 37))
        self.run_kernel.assert_called_once_with(start_a, start_b, 2048, 16, 256, 64, 37)
        self.run_kernel.return_value = 700
        with self.assertRaisesRegex(RuntimeError, "700"):
            panel.try_launch(1024, 2048, 3072, 19)
        self.assertEqual(self.run_kernel.call_count, 2)

    def test_zero_or_unknown_occupancy_never_dispatches(self):
        for value in (0, -1):
            self.handle.resident_blocks.return_value = value
            panel = maca.load_panel(self.path, contract(), self.props)
            self.assertFalse(panel.try_launch(1024, 2048, 3072, 37))
        self.run_kernel.assert_not_called()

    def test_three_page_contract_and_shared_limits(self):
        meta = contract()
        spec, native = meta["specification"], meta["native"]
        spec["implementation"] = meta["implementation"] = "maca_mma"
        native["panel_layout"] = "paired"
        for name in ("triple", "triple_prefetch"):
            spec["panel_pipeline"] = name
            with self.assertRaisesRegex(ValueError, "pipeline"):
                maca.load_panel(self.path, meta, self.props)
            native["panel_pipeline"] = name
            native["schedule"].update(shared_estimate_bytes=61440, num_stages=3)
            self.props.shared_memory_per_block = 61439
            self.assertIsNone(maca.load_panel(self.path, meta, self.props))
            self.props.shared_memory_per_block = 61440
            self.compile.return_value[2]["shared_bytes"] = 65536
            with self.assertWarnsRegex(RuntimeWarning, "compiled shared memory"):
                self.assertIsNone(maca.load_panel(self.path, meta, self.props))
            for size in (20480, 61440):
                self.compile.return_value[2]["shared_bytes"] = size
                panel = maca.load_panel(self.path, meta, self.props)
                self.assertEqual(panel.resources()["panel_pipeline"], name)
                self.assertEqual(preflight.check_pipeline(meta, panel.resources()), name)
            for changed in ({"shared_bytes": 61441}, {"panel_pipeline": "double"}):
                with self.assertRaises(ValueError):
                    preflight.check_pipeline(meta, {**panel.resources(), **changed})
        self.compile.return_value[2]["shared_bytes"] = 20480
        with self.assertRaises(maca.ImageError):
            maca._Panel((2048, 2048, 2048), b"test", "triple")
        self.run_kernel.assert_not_called()

    def test_reject_three_pages_on_xor_pack_unknown_or_inconsistent_schedule(self):
        for name, layout, impl in (
            ("triple", "xor", "maca_mma"), ("triple_prefetch", "paired", "maca_pack_mma"),
            (None, "paired", "maca_mma"), ("other", "paired", "maca_mma"),
            ("triple", "paired", "maca_mma"),  # unchanged two-page schedule
        ):
            meta = contract()
            meta["implementation"] = impl
            meta["specification"].update(implementation=impl, panel_layout=layout, panel_pipeline=name)
            meta["native"].update(panel_layout=layout, panel_pipeline=name)
            with self.assertRaisesRegex(ValueError, "pipeline|contract"):
                maca.load_panel(self.path, meta, self.props)
        self.compile.assert_not_called()

    def test_preflight_requires_real_residency_and_never_calls_launch(self):
        entry = [self.path.name, 16, 256, 64, True]
        meta = contract()
        meta["implementation"] = "maca_mma"
        meta["native"]["panel_layout"] = "paired"
        panel = maca.load_panel(self.path, meta, self.props)
        snapshot = {
            **panel.resources(), "max_block_size": 512, "private_bytes": 0,
            "source_sha256": meta["native"]["source_sha256"],
        }
        op = SimpleNamespace(manifest=meta, panel_preflight=Mock(return_value=snapshot))
        args = self.path.parent, entry, lambda directory: op
        record = preflight.check(*args)
        self.assertFalse(record["device_launch"])
        self.assertEqual(record["native"], snapshot)
        for update in (
            {"active_blocks_per_mp": 0}, {"threads": 576}, {"max_block_size": 256},
            {"source_sha256": "changed"}, {"private_bytes": 12},
        ):
            op.panel_preflight.return_value = {**snapshot, **update}
            with self.assertRaises(ValueError):
                preflight.check(*args)
        op.panel_preflight.return_value = None
        with self.assertRaises(ValueError):
            preflight.check(*args)
        entry[-1] = meta["native"]["enabled"] = False
        self.assertIsNone(preflight.check(*args)["native"])
        self.run_kernel.assert_not_called()

    def test_no_compiler_or_source_needed_for_disabled_geometry(self):
        meta = contract()
        meta["shape"]["m"] = meta["specification"]["m"] = 0
        meta["native"].update(enabled=False, grid=[0, 0])
        (self.path / "kernel.cpp").unlink()
        self.assertIsNone(maca.load_panel(self.path, meta, self.props))
        self.compile.assert_not_called()

    def test_layout_is_explicit_and_must_match_source_contract(self):
        meta = contract()
        meta["specification"]["panel_layout"] = "xor"
        with self.assertRaisesRegex(ValueError, "panel layout"):
            maca.load_panel(self.path, meta, self.props)
        meta["native"]["panel_layout"] = "xor"
        panel = maca.load_panel(self.path, meta, self.props)
        self.assertEqual(panel.active_blocks, 1)
        self.compile.assert_called_once()
        self.run_kernel.assert_not_called()
        for unknown in (None, True, "other"):
            meta["specification"]["panel_layout"] = unknown
            meta["native"]["panel_layout"] = unknown
            with self.assertRaisesRegex(ValueError, "panel layout"):
                maca.load_panel(self.path, meta, self.props)

    def test_generated_fallback_before_native_entry(self):
        for problem in (
            FileNotFoundError("mxcc"), subprocess.CalledProcessError(1, ["mxcc"]),
            maca.ImageError("device image cannot be verified"),
        ):
            self.compile.side_effect = problem
            with self.assertWarnsRegex(RuntimeWarning, "generated Triton"):
                self.assertIsNone(maca.load_panel(self.path, contract(), self.props))
        self.run_kernel.assert_not_called()

    def test_resource_and_device_guards(self):
        for key, value in (("max_block_elements", 40959), ("shared_bytes", 65535)):
            meta = contract()
            meta["specification"]["device"][key] = value
            with self.assertRaisesRegex(ValueError, "contract"):
                maca.load_panel(self.path, meta, self.props)
            meta["native"].update(enabled=False, grid=[0, 0])
            self.assertIsNone(maca.load_panel(self.path, meta, self.props))
        for key, value in (("warp_size", 32), ("name", "metax-c550"), ("matrix_bf16", False)):
            meta = contract()
            meta["specification"]["device"][key] = value
            with self.assertRaisesRegex(ValueError, "device"):
                maca.load_panel(self.path, meta, self.props)
        self.compile.assert_not_called()

    def test_verify_before_compilation(self):
        for key, value in (
            ("grid", [1, 2]), ("enabled", False), ("arch", "other"),
            ("flags", ["-foo"]), ("input_segment_bits", 64), ("alignment_bytes", 8),
        ):
            meta = contract()
            meta["native"][key] = value
            with self.assertRaisesRegex(ValueError, "contract"):
                maca.load_panel(self.path, meta, self.props)
        meta = contract()
        meta["shape"]["k"] = 128
        with self.assertRaisesRegex(ValueError, "dimensions"):
            maca.load_panel(self.path, meta, self.props)
        self.props.shared_memory_per_block = 40960
        self.assertIsNone(maca.load_panel(self.path, contract(), self.props))
        (self.path / "kernel.cpp").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "source hash"):
            maca.load_panel(self.path, contract(), self.props)
        self.compile.assert_not_called()
