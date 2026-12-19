"""A final control leg must not overwrite the candidate output."""
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


def tensor(payload):
    value = Mock()
    value.numel.return_value = 1
    value.data_ptr.return_value = id(value)
    value.detach.return_value = value
    value.cpu.return_value = value
    value.contiguous.return_value = value
    value.view.return_value = value
    value.numpy.return_value.tobytes.return_value = payload
    return value


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        tools = Path(__file__).resolve().parents[1] / "tools"
        spec = importlib.util.spec_from_file_location("bench", tools / "device_benchmark.py")
        self.bench = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", sys.path[:]), patch.dict(
            sys.modules, {"torch": Mock(), "device_validate": Mock()}
        ):
            spec.loader.exec_module(self.bench)
        self.bench.torch.testing.assert_close = Mock()

    def test_snapshots_follow_labels_across_both_windows(self):
        b = self.bench
        control, candidate = tensor(b"control"), tensor(b"candidate")
        artifact = SimpleNamespace(
            manifest={"source_sha256": "example", "implementation": "test"},
            last_route="test", spec={}, launch=Mock(return_value=candidate),
        )
        b.Artifact = Mock(return_value=artifact)
        b.make_inputs = Mock(return_value=(tensor(b"input"), None, None, []))
        b.baseline = Mock(return_value=lambda: control)
        records = []

        def leg(call, n):
            out = call()
            records.append((n, out))
            return [{"event_interval_us": 1, "synchronized_call_us": 2}] * n, out

        b.leg = leg
        result = b.measure(Path("case"), snapshot_hashes=True)
        self.assertEqual(records, [
            (n, t) for n in (5, 20) for t in (control, candidate, candidate, control)
        ])
        self.assertEqual(result["snapshots"], {
            key: hashlib.sha256(data).hexdigest()
            for key, data in [("x", b"input"), ("C", b"control"), ("X", b"candidate")]
        })

    def test_identical_values_are_allowed_but_shared_storage_is_rejected(self):
        a, b = tensor(b"equal"), tensor(b"equal")
        results = self.bench._fingerprints(a, None, None, {"C": a, "X": b})
        self.assertEqual(results["C"], results["X"])
        with self.assertRaisesRegex(ValueError, "same address"):
            self.bench._fingerprints(a, None, None, {"C": a, "X": a})

    def test_runtime_override_is_explicit_and_keeps_candidate_separate(self):
        b = self.bench
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "old_runtime.py"
            file.write_text("class Artifact:\n    version = 'old'\n")
            candidate = b.Artifact
            self.assertEqual(b._load_runtime(file).version, "old")
            self.assertIs(b.Artifact, candidate)
            with self.assertRaisesRegex(ValueError, "requires baseline artifacts"):
                b.measure(Path("case"), baseline_runtime=file)

    def test_both_runtimes_receive_identical_inputs_and_keep_distinct_hashes(self):
        b = self.bench
        manifest = dict(source_sha256="source", implementation="test", shape=[8, 8],
                        dtype="bf16", kind="matmul", cache_key="key")
        inputs = tensor(b"input"), tensor(b"rhs"), None
        b.make_inputs = Mock(return_value=(*inputs, []))
        control, candidate = tensor(b"C"), tensor(b"X")

        class Candidate:
            def __init__(self, directory):
                self.manifest, self.last_route, self.spec = manifest, "test", {"kind": "matmul"}

            def launch(self, *args, **kwargs):
                assert args == inputs
                return candidate

        b.Artifact = Candidate
        b.leg = lambda call, n: (
            [{"event_interval_us": 1, "synchronized_call_us": 2}] * n, call()
        )
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            sys.modules, {"stub_control": SimpleNamespace(inputs=inputs, result=control)}
        ):
            file = Path(tmp) / "old.py"
            file.write_text(
                "from stub_control import inputs, result\n"
                "class Artifact:\n"
                f"    manifest = {manifest!r}\n"
                "    def __init__(self, directory): pass\n"
                "    def launch(self, *args, **kwargs):\n"
                "        assert args == inputs\n"
                "        return result\n"
            )
            result = b.measure(Path("case"), baseline_artifacts=Path(tmp),
                               snapshot_hashes=True, baseline_runtime=file)
            self.assertEqual(result["baseline_runtime_sha256"],
                             hashlib.sha256(file.read_bytes()).hexdigest())
            self.assertEqual(result["runtime_sha256"],
                             hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            for label in ("C", "X"):
                self.assertEqual(result["snapshots"][label],
                                 hashlib.sha256(label.encode()).hexdigest())
