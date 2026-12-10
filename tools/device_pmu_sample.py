"""Minimal MCPTI metric passes on four fixed representatives; retain native trace."""

import ctypes as c
import json
import sys
import traceback
from pathlib import Path

import torch
import triton
from device_peak_diagnostic import copy_kernel
from device_validate import Artifact, make_inputs
from torch.profiler import ProfilerActivity, profile, record_function


class GroupSet(c.Structure):
    _fields_ = [("numEventGroups", c.c_uint32), ("eventGroups", c.POINTER(c.c_void_p))]


class GroupSets(c.Structure):
    _fields_ = [("numSets", c.c_uint32), ("sets", c.POINTER(GroupSet))]


class MetricValue(c.Union):
    _fields_ = [
        ("floating", c.c_double),
        ("unsigned", c.c_uint64),
        ("utilization", c.c_int),
    ]


lib = c.CDLL("/opt/maca/lib/libmcpti.so")
runtime = c.CDLL("/opt/maca/lib/libmcruntime.so")
out, artifacts, large = map(Path, sys.argv[1:4])
memory_only = len(sys.argv) > 4 and sys.argv[4] == "memory-only"
control_only = len(sys.argv) > 5 and sys.argv[5] == "control"
out.mkdir(parents=True, exist_ok=True)
if (out / "pmu.json").exists():
    raise FileExistsError(
        "preserve previous PMU failures and raw counters; select a new output directory"
    )
report = {
    "protocol": "3 diagnostic invocations per counter pass, fixed input, kernel collection mode, explicit all-instances, out preallocated",
    "cases": [],
    "metrics": [],
    "calls": [],
}


def save():
    (out / "pmu.json").write_text(json.dumps(report, indent=2) + "\n")


def check(name, *args):
    rc = getattr(lib, name)(*args)
    report["calls"].append({"api": name, "result": rc})
    if rc:
        save()
        raise RuntimeError(f"{name}: result={rc}")


def attr(api, obj, key):
    val, size = c.c_uint32(), c.c_size_t(4)
    check(api, obj, key, c.byref(size), c.byref(val))
    return val.value


def name_of(event):
    buf, size = c.create_string_buffer(1024), c.c_size_t(1024)
    check("mcptiEventGetAttribute", event, 0, c.byref(size), buf)
    return buf.value.decode()


torch.ones(1, device="cuda")
ctx = c.c_void_p()
assert runtime.mcCtxGetCurrent(c.byref(ctx)) == 0 and ctx.value
check("mcptiSetEventCollectionMode", ctx, 1)
metric_names = (
    "dram_read_bytes",
    "dram_write_bytes",
    "l2_tex_read_hit_rate",
    "l2_tex_write_hit_rate",
    "sm_efficiency",
    "single_precision_fu_utilization",
    "shared_efficiency",
    "stall_sync",
    "stall_memory_dependency",
    "stall_exec_dependency",
    "ipc",
)
if memory_only:
    metric_names = metric_names[:4]
ids = []
for name in metric_names:
    mid = c.c_uint32()
    rc = lib.mcptiMetricGetIdFromName(0, name.encode(), c.byref(mid))
    rec = {"name": name, "id_result": rc, "id": mid.value}
    if rc == 0:
        values, size = (c.c_uint32 * 512)(), c.c_size_t(512 * 4)
        check("mcptiMetricEnumEvents", mid, c.byref(size), values)
        rec["events"] = list(values)[: size.value // 4]
        rec["value_kind"] = attr("mcptiMetricGetAttribute", mid, 4)
        ids.append(mid.value)
    report["metrics"].append(rec)
metric_ids = (c.c_uint32 * len(ids))(*ids)
sets = c.POINTER(GroupSets)()
check(
    "mcptiMetricCreateEventGroupSets",
    ctx,
    c.c_size_t(c.sizeof(metric_ids)),
    metric_ids,
    c.byref(sets),
)
extra_names = ["tensor_pipe_active_cycles_s" + str(i) for i in range(4)] + [
    "elapsed_cycles_sm",
    "shared_ld_bank_conflict",
    "shared_st_bank_conflict",
]
if memory_only:
    extra_names = []
extra_ids = []
for name in extra_names:
    eid = c.c_uint32()
    check("mcptiEventGetIdFromName", 0, name.encode(), c.byref(eid))
    extra_ids.append(eid.value)
extra_array = (c.c_uint32 * len(extra_ids))(*extra_ids)
extras = c.POINTER(GroupSets)()
if extra_ids:
    check(
        "mcptiEventGroupSetsCreate",
        ctx,
        c.c_size_t(c.sizeof(extra_array)),
        extra_array,
        c.byref(extras),
    )
try:
    definitions = (
        ("add_contiguous", artifacts / "add", False),
        ("add_strided", artifacts / "add", True),
        ("grouped_swiglu", artifacts / "grouped_swiglu", False),
        ("large_gemm", large, False),
    )
    if control_only:
        definitions = (("copy_128MiB", 128, False), ("copy_512MiB", 512, False))
    for case, directory, strided in definitions:
        rec = {"name": case, "passes": []}
        report["cases"].append(rec)
        if control_only:
            n = directory * 1024 * 1024 // 4
            x, y, offsets, stores = (
                torch.randn(n, device="cuda"),
                torch.empty(n, device="cuda"),
                None,
                [],
            )

            class CopyArtifact:
                def launch(self, x, y, offsets, **kwargs):
                    copy_kernel[(triton.cdiv(n, 4096),)](x, y, n, 4096)
                    return y

            a = CopyArtifact()
            rec["expected_each_direction_bytes"] = n * 4
        else:
            a = Artifact(directory)
            x, y, offsets, stores = make_inputs(a, strided)
        output = a.launch(x, y, offsets)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for family, container in (("metrics", sets), ("extra", extras)):
                if not container:
                    continue
                for i in range(container.contents.numSets):
                    group_set = container.contents.sets[i]
                    groups = []
                    for j in range(group_set.numEventGroups):
                        g = c.c_void_p(group_set.eventGroups[j])
                        one = c.c_uint32(1)
                        check(
                            "mcptiEventGroupSetAttribute",
                            g,
                            1,
                            c.c_size_t(4),
                            c.byref(one),
                        )
                        domain = attr("mcptiEventGroupGetAttribute", g, 0)
                        instances = attr("mcptiEventGroupGetAttribute", g, 5)
                        total_buf, total_size = c.c_uint32(), c.c_size_t(4)
                        total_rc = lib.mcptiDeviceGetEventDomainAttribute(
                            0, domain, 3, c.byref(total_size), c.byref(total_buf)
                        )
                        report["calls"].append(
                            {
                                "api": "mcptiDeviceGetEventDomainAttribute/total_instances",
                                "result": total_rc,
                            }
                        )
                        total = total_buf.value if total_rc == 0 else None
                        count = attr("mcptiEventGroupGetAttribute", g, 3)
                        values, size = (c.c_uint32 * count)(), c.c_size_t(count * 4)
                        check(
                            "mcptiEventGroupGetAttribute", g, 4, c.byref(size), values
                        )
                        groups.append((g, domain, instances, total, list(values)))
                    for repeat in range(3):
                        sample = {
                            "label": f"pmu/{case}/{family}/{i}/{repeat}",
                            "groups": [],
                        }
                        rec["passes"].append(sample)
                        check("mcptiEventGroupSetEnable", c.byref(group_set))
                        with record_function(sample["label"]):
                            a.launch(x, y, offsets, out=output, validate_offsets=False)
                            torch.cuda.synchronize()
                        for g, domain, instances, total, event_ids in groups:
                            events = []
                            for eid in event_ids:
                                buf = (c.c_uint64 * max(instances, 1))()
                                size = c.c_size_t(c.sizeof(buf))
                                check(
                                    "mcptiEventGroupReadEvent",
                                    g,
                                    0,
                                    eid,
                                    c.byref(size),
                                    buf,
                                )
                                events.append(
                                    {
                                        "id": eid,
                                        "name": name_of(eid),
                                        "raw": list(buf)[: size.value // 8],
                                    }
                                )
                            sample["groups"].append(
                                {
                                    "domain": domain,
                                    "instances": instances,
                                    "total_instances": total,
                                    "events": events,
                                }
                            )
                        check("mcptiEventGroupSetDisable", c.byref(group_set))
                        save()
        prof.export_chrome_trace(str(out / (case + ".trace.json")))
        if memory_only:
            rec["evaluated_metrics"] = []
            for repeat in range(3):
                event_values = {}
                for sample in rec["passes"]:
                    if not sample["label"].endswith("/" + str(repeat)):
                        continue
                    for group in sample["groups"]:
                        if group["total_instances"] is None or not group["instances"]:
                            continue
                        for event in group["events"]:
                            event_values[event["id"]] = (
                                sum(event["raw"])
                                * group["total_instances"]
                                // group["instances"]
                            )
                for metric in report["metrics"]:
                    if not all(e in event_values for e in metric.get("events", [])):
                        continue
                    needed = metric["events"]
                    eids = (c.c_uint32 * len(needed))(*needed)
                    vals = (c.c_uint64 * len(needed))(
                        *(event_values[e] for e in needed)
                    )
                    value = MetricValue()
                    rc = lib.mcptiMetricGetValue(
                        0,
                        metric["id"],
                        c.c_size_t(c.sizeof(eids)),
                        eids,
                        c.c_size_t(c.sizeof(vals)),
                        vals,
                        c.c_uint64(0),
                        c.byref(value),
                    )
                    rec["evaluated_metrics"].append(
                        {
                            "repeat": repeat,
                            "name": metric["name"],
                            "result": rc,
                            "value": value.unsigned
                            if metric["value_kind"] == 1
                            else value.floating,
                            "time_argument_ns": 0,
                            "note": "bytes/hit ratios only; no throughput evaluation with a guessed duration",
                        }
                    )
        rec["status"] = "collected"
        save()
        print(case + " collected", flush=True)
except Exception:
    report["error"] = traceback.format_exc()
    save()
    raise
finally:
    lib.mcptiEventGroupSetsDestroy(sets)
    if extras:
        lib.mcptiEventGroupSetsDestroy(extras)
