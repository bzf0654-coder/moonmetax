"""CPU checks for capture ownership only. No MACA kernels are launched."""

import gc
import importlib.util
import sys
import unittest
import weakref
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


class Storage:
    pass


class CaptureOwnership(unittest.TestCase):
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
