"""Synthetic trace structure tests. No device performance result is derived."""

import copy
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "tools"), *sys.path]):
    from profile_packed import packed_record, paired_member, resources_for_panel


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.pack = {"inner_stride": 2, "num_warps": 4, "block": 1024, "workspace_bytes": 1 << 24}
        self.res = {
            "backend": "maca_pack_mma", "workspace_bytes": 1 << 24, "active_blocks_per_mp": 1,
            "device_launch": True, "binary_sha256": "dense", "pack_binary_sha256": "pack",
            "threads": 512, "registers": 182, "shared_bytes": 65536, "pack_registers": 20,
        }
        self.events = []
        for i in range(160):
            args = {"context": 2, "device": 0, "stream": 9, "correlation": i}
            self.events.extend([
                {"cat": "kernel", "ph": "X", "name": "pack_pair", "ts": i * 60, "dur": 7,
                 "args": {**args, "grid": [8192, 1, 1], "block": [256, 1, 1],
                          "registers per thread": 20, "shared memory": 0}},
                {"cat": "kernel", "ph": "X", "name": "panel_mm<2048, 2048, 2048>",
                 "ts": i * 60 + 12, "dur": 13,
                 "args": {**args, "grid": [8, 13, 1], "block": [512, 1, 1],
                          "registers per thread": 182, "shared memory": 65536}},
            ])

    def test_total_includes_gap_and_does_not_charge_the_next_invocation(self):
        report = packed_record(list(reversed(self.events)), self.res, self.pack)
        self.assertEqual(report["parts_us"], [[7, 13]] * 160)
        self.assertEqual(report["gaps_us"], [5] * 160)
        self.assertEqual(report["span_us"], [25] * 160)
        self.assertEqual(report["median_us"], 25)
        native = resources_for_panel(self.res)
        self.assertEqual(native["workspace_bytes"], 0)
        self.assertEqual(native["backend"], "maca_mma")
        self.assertNotIn("pack_registers", native)

    def test_library_control_uses_its_own_geometry(self):
        for event in self.events[1::2]:
            event["name"] = "mcblas__bf16gemm"
            event["args"]["grid"] = [32, 8, 1]
        resources = {**self.res, "backend": "maca_pack_mm", "binary_sha256": None}
        self.assertEqual(packed_record(self.events, resources, self.pack)["median_us"], 25)
        with self.assertRaises(ValueError):
            packed_record(self.events, self.res, self.pack)

    def test_missing_or_inconsistent_trace_cannot_be_scored(self):
        for edit in (
            lambda e: e.pop(),
            lambda e: e.append({"cat": "gpu_memcpy"}),
            lambda e: e.append({"cat": "gpu_memset"}),
            lambda e: e[4].update(name="copy"),
            lambda e: e[9].update(name="mcblas__bf16gemm"),
            lambda e: e[1].update(ts=6),
            lambda e: e[9].update(dur=math.inf),
            lambda e: e[9].update(ts=math.nan),
            lambda e: e[12].update(dur=0),
            lambda e: e[12]["args"].update(correlation=10),
            lambda e: [t["args"].update(correlation=0) for t in e[2:4]],
            lambda e: e[11]["args"].update({"shared memory": 1}),
            lambda e: e[9]["args"].update(stream=11),
            lambda e: e[2]["args"].update(grid=[1, 1, 1]),
            lambda e: e[5]["args"].update(block=[576, 1, 1]),
            lambda e: e[6]["args"].update({"registers per thread": 32}),
        ):
            events = copy.deepcopy(self.events)
            edit(events)
            with self.assertRaises(ValueError):
                packed_record(events, self.res, self.pack)
        for field in ({"workspace_bytes": 0}, {"active_blocks_per_mp": 0}, {"binary_sha256": None}):
            with self.assertRaises(ValueError):
                packed_record(self.events, {**self.res, **field}, self.pack)

    def test_reject_missing_timing_or_fallback(self):
        row = {
            "artifact": "mm", "status": "measured", "precision_after_timing": "passed_3_repeats",
            "layout": "strided_step2", "execution_mode": "captured_graph_both",
            "compiled": {"C": {"backend": "maca_pack_mm"}, "X": self.res},
            "route": "maca_pack_mma", "implementation": "maca_pack_mma", "baseline": "artifact:abc",
            "specification": {"device": {"name": "metax-c500"}, "dtype": "bf16",
                              "m": 2048, "n": 2048, "k": 2048},
            "windows": {str(n): {
                "legs": [{"label": x, "samples": [
                    {"event_interval_us": 3, "synchronized_call_us": 5,
                     "route": "maca_pack_mm" if x == "C" else "maca_pack_mma"} for _ in range(n)
                ]} for x in "CXXC"],
                "event_interval_us": {"C": 3, "X": 3, "speedup": 1},
                "synchronized_call_us": {"C": 5, "X": 5, "speedup": 1},
            } for n in (5, 20)},
        }
        self.assertIs(paired_member({"results": [row]}, "mm", "C"), row)
        for change in ({"layout": "contiguous"}, {"route": "maca_pack_mm"},
                       {"precision_after_timing": ""}, {"execution_mode": "eager_both"}):
            with self.assertRaises(ValueError):
                paired_member({"results": [{**row, **change}]}, "mm", "X")
        with self.assertRaises(ValueError):
            paired_member({"results": [row, row]}, "mm", "X")
        for route in (None, "maca_pack_mm", "pack_submitted", "generated_triton"):
            bad = copy.deepcopy(row)
            bad["windows"]["20"]["legs"][1]["samples"][8]["route"] = route
            with self.assertRaises(ValueError):
                paired_member({"results": [bad]}, "mm", "X")
        for value in (math.nan, math.inf, -1, True, 0, None, 500):
            bad = copy.deepcopy(row)
            bad["windows"]["5"]["legs"][0]["samples"][0]["synchronized_call_us"] = value
            with self.assertRaises(ValueError):
                paired_member({"results": [bad]}, "mm", "X")
        row["windows"]["20"]["legs"][2]["samples"].pop()
        with self.assertRaises(ValueError):
            paired_member({"results": [row]}, "mm", "X")
