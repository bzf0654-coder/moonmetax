"""Validate raw device traces without requiring a MACA Python installation."""

import copy
import importlib.util
import json
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("profile_mma", ROOT / "tools/profile_mma.py")
profile_mma = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(profile_mma)


class PanelTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = json.loads((ROOT / "validation/c500_mma_tasks.json").read_bytes())
        cls.best = next(r for r in data["records"] if r["id"] == data["approved_fastest"])

    def setUp(self):
        self.events = [
            {
                "cat": "kernel", "ph": "X", "name": self.best["kernel"], "dur": duration,
                "args": {
                    "device": 0, "context": 0, "stream": 3, "correlation": i,
                    "shared memory": self.best["shared_bytes"],
                    "grid": self.best["grid"], "block": self.best["block"],
                },
            } for i, duration in enumerate(self.best["task_us"])
        ]

    def test_all_task_samples_retained_in_trace_order(self):
        row = profile_mma.task_record([{"cat": "runtime"}, *self.events])
        for key in ("task_us", "tflops", "median_us", "block", "grid", "kernel"):
            self.assertEqual(row[key], self.best[key])

    def test_invalid_trace_is_ineligible(self):
        for update in (
            {"grid": [13, 8, 1]}, {"block": [576, 1, 1]}, {"shared memory": 0},
            {"stream": 5}, {"context": 1}, {"device": 1}, {"correlation": 0},
        ):
            events = copy.deepcopy(self.events)
            events[-1]["args"].update(update)
            with self.assertRaises(ValueError):
                profile_mma.task_record(events)
        for events in (self.events[:-1], [*self.events, self.events[0]]):
            with self.assertRaises(ValueError):
                profile_mma.task_record(events)
        for change in ({"dur": 0}, {"dur": math.nan}, {"name": "GEMM"}, {"ph": "B"}):
            events = copy.deepcopy(self.events)
            events[1].update(change)
            with self.assertRaises(ValueError):
                profile_mma.task_record(events)

    def test_paired_row_rejects_truncated_legs_and_fallback(self):
        row = {
            "artifact": "test", "status": "measured", "precision_after_timing": "passed_3_repeats",
            "specification": json.loads((ROOT / "benchmarks/c500_mma.json").read_bytes()),
            "baseline": "artifact:abc:def", "execution_mode": "captured_graph_both",
            "route": "maca_mma", "layout": "contiguous",
            "compiled": {"C": {"backend": "maca_torch_mm"}, "X": {"backend": "maca_mma"}},
            "windows": {
                str(n): {"legs": [{"label": label, "samples": [{}] * n} for label in "CXXC"]}
                for n in (5, 20)
            },
        }
        self.assertIs(profile_mma.paired_row({"results": [row]}, "test"), row)
        for alt in ([], [row, row], [{**row, "route": "generated_triton"}]):
            with self.assertRaises(ValueError):
                profile_mma.paired_row({"results": alt}, "test")
        row["windows"]["20"]["legs"][0]["samples"].pop()
        with self.assertRaises(ValueError):
            profile_mma.paired_row({"results": [row]}, "test")
