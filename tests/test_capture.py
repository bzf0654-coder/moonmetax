"""CPU checks for artifact selection and capture ownership. No GPU required."""

import gc
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
import weakref
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


class Storage:
    pass


class CaptureOwnership(unittest.TestCase):
    def test_reject_mismatched_model_or_warp_size_before_loading_kernel(self):
        runtime = Path(__file__).resolve().parents[1] / "runtime"
        spec = importlib.util.spec_from_file_location(
            "test_target", runtime / "moonmetax_runtime.py"
        )
        module = importlib.util.module_from_spec(spec)
        props = SimpleNamespace(name="MetaX C500", warp_size=64)
        cuda = SimpleNamespace(
            current_device=lambda: 0, get_device_properties=lambda _: props
        )
        torch = SimpleNamespace(
            cuda=cuda, version=SimpleNamespace(maca="3.5.3.9"),
            float32=1, float16=2, bfloat16=3,
        )
        with patch.object(sys, "path", [str(runtime), *sys.path]), patch.dict(
            sys.modules, {"torch": torch, "triton": SimpleNamespace()}
        ):
            spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = b"raise AssertionError('unexpected kernel load')"
            (root / "kernel.py").write_bytes(source)
            digest = hashlib.sha256(source).hexdigest()
            for model, warp, message in (
                ("metax-c550", 64, "does not match"),
                ("metax-c500", 32, "warp width"),
                ("metax-c50", 64, "does not match"),
            ):
                manifest = dict(
                    specification={}, target=model, warp_size=warp, source_sha256=digest
                )
                (root / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(RuntimeError, message):
                    module.Artifact(directory)
            native = dict(
                implementation="maca_torch_mm", kind="matmul", dtype="bf16",
                device={"name": "metax-c500"},
            )
            manifest = dict(
                target="metax-c500", warp_size=64, source_sha256=digest,
                implementation="maca_torch_mm", kind="matmul", dtype="bf16",
                fallback="generated_triton",
            )
            for change, message in (
                ({"implementation": "generated_triton"}, "implementation"),
                ({"kind": "grouped_matmul"}, "requires"),
                ({"dtype": "f16"}, "requires"),
                ({"device": {"name": "metax-c550"}}, "requires"),
            ):
                manifest["specification"] = native | change
                (root / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, message):
                    module.Artifact(directory)

    def test_fixed_addresses_live_until_replay_is_released(self):
        runtime = Path(__file__).resolve().parents[1] / "runtime"
        spec = importlib.util.spec_from_file_location(
            "test_runtime", runtime / "moonmetax_runtime.py"
        )
        module = importlib.util.module_from_spec(spec)
        graph = Mock()
        cuda = SimpleNamespace(
            CUDAGraph=lambda: graph, graph=lambda _: nullcontext(), synchronize=lambda: None
        )
        torch = SimpleNamespace(cuda=cuda, float32=1, float16=2, bfloat16=3)
        with patch.object(sys, "path", [str(runtime), *sys.path]), patch.dict(
            sys.modules, {"torch": torch, "triton": SimpleNamespace()}
        ):
            spec.loader.exec_module(module)
        owner = SimpleNamespace(launch=lambda *args, **kwargs: Storage())
        tensors = [Storage(), Storage(), Storage()]
        refs = [weakref.ref(tensor) for tensor in tensors]
        replay = module.Artifact.capture(owner, *tensors)
        del tensors
        gc.collect()
        self.assertTrue(all(ref() is not None for ref in refs))
        self.assertIs(replay(), replay())
        self.assertEqual(graph.replay.call_count, 2)
        del replay
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))
