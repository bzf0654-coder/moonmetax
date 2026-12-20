"""Validate raw device traces without requiring a MACA Python installation."""

import copy
import importlib.util
import json
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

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

    def test_match_actual_compiled_image_before_replay(self):
        image = {
            "threads": 512, "shared_bytes": 65536, "private_bytes": 0, "active_blocks_per_mp": 1,
            "binary_sha256": self.best["binary_sha256"], "device_sha256": self.best["device_sha256"],
            "registers": self.best["registers"],
        }
        op = SimpleNamespace(panel_preflight=lambda: image)
        expected = {**image, "device_launch": True}
        profile_mma.check_image(op, expected)
        for update in (
            {"device_sha256": "another device image"}, {"binary_sha256": "another host library"},
            {"active_blocks_per_mp": 0}, {"device_launch": False}, {"threads": 576},
        ):
            with self.assertRaises(ValueError):
                profile_mma.check_image(op, {**expected, **update})
        with self.assertRaises(ValueError):
            profile_mma.check_image(SimpleNamespace(panel_preflight=lambda: None), expected)
        for event in self.events:
            event["args"]["registers per thread"] = image["registers"]
        profile_mma.task_record(self.events, image)
        self.events[159]["args"]["registers per thread"] += 1
        with self.assertRaisesRegex(ValueError, "device image"):
            profile_mma.task_record(self.events, image)

    def test_triple_trace_requires_its_paired_pipeline_and_matching_resources(self):
        image = {
            "threads": 512, "shared_bytes": 61440, "private_bytes": 0, "active_blocks_per_mp": 1,
            "registers": 99, "panel_pipeline": "triple",
        }
        op = SimpleNamespace(panel_preflight=lambda: image)
        expected = {**image, "device_launch": True}
        profile_mma.check_image(op, expected, pipeline="triple")
        for event in self.events:
            event["args"].update({"shared memory": 61440, "registers per thread": 99})
        profile_mma.task_record(self.events, image, pipeline="triple")
        for name in ("double", "triple_prefetch", "other"):
            with self.assertRaises(ValueError):
                profile_mma.check_image(op, expected, pipeline=name)
            with self.assertRaises(ValueError):
                profile_mma.task_record(self.events, image, pipeline=name)
        with self.assertRaises(ValueError):
            profile_mma.task_record(self.events, pipeline="triple")
        self.events[79]["args"]["shared memory"] = 65536
        with self.assertRaises(ValueError):
            profile_mma.task_record(self.events, image, pipeline="triple")

    def test_invalid_trace_is_ineligible(self):
        for category in ("gpu_memcpy", "gpu_memset"):
            with self.assertRaises(ValueError):
                profile_mma.task_record([*self.events, {"cat": category}])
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
                str(n): {
                    "legs": [{"label": label, "samples": [
                        {"event_interval_us": 1, "synchronized_call_us": 2} for _ in range(n)
                    ]} for label in "CXXC"],
                    "event_interval_us": {"C": 1, "X": 1, "speedup": 1},
                    "synchronized_call_us": {"C": 2, "X": 2, "speedup": 1},
                }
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
