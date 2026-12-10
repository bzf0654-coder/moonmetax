"""Independent raw byte-unit and cycle controls using SDK-declared MCPTI APIs."""

import ctypes as c
import json
import subprocess
import sys
from pathlib import Path

import torch
from device_dual_anchor import memory_workload, native_trace
from device_peak_diagnostic import empty_kernel
from device_validate import Artifact, make_inputs


class GroupSet(c.Structure):
    _fields_ = [("numEventGroups", c.c_uint32), ("eventGroups", c.POINTER(c.c_void_p))]


class GroupSets(c.Structure):
    _fields_ = [("numSets", c.c_uint32), ("sets", c.POINTER(GroupSet))]


class MetricValue(c.Union):
    _fields_ = [("floating", c.c_double), ("unsigned", c.c_uint64)]


mode, out, artifacts = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
record_file = out / (mode + ".json")
if record_file.exists():
    raise FileExistsError("preserve previous raw controls; choose a new output path")
lib = c.CDLL("/opt/maca/lib/libmcpti.so")
runtime = c.CDLL("/opt/maca/lib/libmcruntime.so")
torch.manual_seed(20261210)
torch.ones(1, device="cuda")
ctx = c.c_void_p()
assert runtime.mcCtxGetCurrent(c.byref(ctx)) == 0 and ctx.value
data = {"mode": mode, "cases": [], "calls": [], "events": {}, "metrics": {}}


def save():
    record_file.write_text(json.dumps(data, indent=2) + "\n")


def check(api, *args):
    rc = getattr(lib, api)(*args)
    data["calls"].append({"api": api, "result": rc})
    if rc:
        save()
        raise RuntimeError(f"{api}: result={rc}")


def attr(api, obj, key):
    buf, size = c.c_uint32(), c.c_size_t(4)
    check(api, obj, key, c.byref(size), c.byref(buf))
    return buf.value


check("mcptiSetEventCollectionMode", ctx, 1)
names = (
    (
        "fb_subp0_read_sectors",
        "fb_subp1_read_sectors",
        "fb_subp0_write_sectors",
        "fb_subp1_write_sectors",
    )
    if mode == "bytes"
    else (
        "active_cycles",
        "elapsed_cycles_sm",
        "tensor_pipe_active_cycles_s0",
        "tensor_pipe_active_cycles_s1",
        "tensor_pipe_active_cycles_s2",
        "tensor_pipe_active_cycles_s3",
    )
)
ids = []
for name in names:
    eid = c.c_uint32()
    check("mcptiEventGetIdFromName", 0, name.encode(), c.byref(eid))
    data["events"][str(eid.value)] = name
    ids.append(eid.value)
if mode == "bytes":
    for name in (
        "dram_read_bytes",
        "dram_write_bytes",
        "dram_read_throughput",
        "dram_write_throughput",
    ):
        mid = c.c_uint32()
        check("mcptiMetricGetIdFromName", 0, name.encode(), c.byref(mid))
        data["metrics"][name] = {
            "id": mid.value,
            "value_kind": attr("mcptiMetricGetAttribute", mid, 4),
        }
eids = (c.c_uint32 * len(ids))(*ids)
containers = c.POINTER(GroupSets)()
check(
    "mcptiEventGroupSetsCreate",
    ctx,
    c.c_size_t(c.sizeof(eids)),
    eids,
    c.byref(containers),
)
groups = []
for pi in range(containers.contents.numSets):
    gs = containers.contents.sets[pi]
    metadata = []
    for gi in range(gs.numEventGroups):
        g = c.c_void_p(gs.eventGroups[gi])
        one = c.c_uint32(1)
        check("mcptiEventGroupSetAttribute", g, 1, c.c_size_t(4), c.byref(one))
        domain = attr("mcptiEventGroupGetAttribute", g, 0)
        count = attr("mcptiEventGroupGetAttribute", g, 3)
        instances = attr("mcptiEventGroupGetAttribute", g, 5)
        total, size = c.c_uint32(), c.c_size_t(4)
        check(
            "mcptiDeviceGetEventDomainAttribute",
            0,
            domain,
            3,
            c.byref(size),
            c.byref(total),
        )
        arr, size = (c.c_uint32 * count)(), c.c_size_t(4 * count)
        check("mcptiEventGroupGetAttribute", g, 4, c.byref(size), arr)
        metadata.append((g, domain, instances, total.value, list(arr)))
    groups.append((gs, metadata))


def collect(name, target, meta, keepalive):
    for _ in range(5):
        target()
    torch.cuda.synchronize()
    rec = {"name": name, **meta, "raw": []}
    data["cases"].append(rec)
    rec["state_before"] = subprocess.run(
        [
            "mx-smi",
            "--show-clock",
            "--show-temperature",
            "--show-board-power",
            "--show-clk-tr",
        ],
        capture_output=True,
        text=True,
    ).stdout
    calls = []
    for pi, (gs, metadata) in enumerate(groups):

        def measured(gs=gs, metadata=metadata, pi=pi):
            check("mcptiEventGroupSetEnable", c.byref(gs))
            target()
            torch.cuda.synchronize()
            row = {"pass": pi, "groups": []}
            for g, domain, instances, total, evs in metadata:
                values = []
                for eid in evs:
                    buf, size = (c.c_uint64 * instances)(), c.c_size_t(8 * instances)
                    check("mcptiEventGroupReadEvent", g, 0, eid, c.byref(size), buf)
                    values.append(
                        {
                            "id": eid,
                            "name": data["events"][str(eid)],
                            "values": list(buf)[: size.value // 8],
                        }
                    )
                row["groups"].append(
                    {
                        "domain": domain,
                        "instances": instances,
                        "total_instances": total,
                        "events": values,
                    }
                )
            check("mcptiEventGroupSetDisable", c.byref(gs))
            rec["raw"].append(row)
            save()

        calls.append(("pass" + str(pi), "counter", measured, 5))
    rec.update(native_trace(out, name, calls))
    assert len(rec["raw"]) == len(rec["samples"])
    if mode == "bytes":
        for row, sample in zip(rec["raw"], rec["samples"]):
            normalized = {
                ev["id"]: sum(ev["values"]) * g["total_instances"] // g["instances"]
                for g in row["groups"]
                for ev in g["events"]
            }
            vals = (c.c_uint64 * len(ids))(*(normalized[e] for e in ids))
            row["metric_values"] = {}
            for name, metric in data["metrics"].items():
                value = MetricValue()
                rc = lib.mcptiMetricGetValue(
                    0,
                    metric["id"],
                    c.c_size_t(c.sizeof(eids)),
                    eids,
                    c.c_size_t(c.sizeof(vals)),
                    vals,
                    c.c_uint64(round(sample["task_sum_us"] * 1000)),
                    c.byref(value),
                )
                row["metric_values"][name] = {
                    "result": rc,
                    "value": value.unsigned
                    if metric["value_kind"] in (1, 3)
                    else value.floating,
                }
            row["matched_task_us"] = sample["task_sum_us"]
    rec["state_after"] = subprocess.run(
        [
            "mx-smi",
            "--show-clock",
            "--show-temperature",
            "--show-board-power",
            "--show-clk-tr",
        ],
        capture_output=True,
        text=True,
    ).stdout
    save()
    print(name, "collected", flush=True)


try:
    if mode == "bytes":
        for kind in ("read", "write"):
            for mib in (64, 256, 512, 1024):
                call, meta = memory_workload(mib, kind)
                collect(
                    f"{kind}_{mib}",
                    call,
                    {k: v for k, v in meta.items() if k != "buffers"},
                    meta,
                )
                del call, meta
        for mib in (512, 1024):
            call, meta = memory_workload(mib, "copy")
            collect(
                f"copy_{mib}",
                call,
                {k: v for k, v in meta.items() if k != "buffers"},
                meta,
            )
            del call, meta
    else:
        collect("empty", lambda: empty_kernel[(1,)](), {"expected_MMA": False}, None)
        call, meta = memory_workload(256, "copy")
        collect("copy_256", call, {"expected_MMA": False}, meta)
        del call, meta
        for name in ("add", "grouped_swiglu", "persistent_multiwave"):
            a = Artifact(artifacts / name)
            x, y, offsets, stores = make_inputs(a, False)
            output = a.launch(x, y, offsets)

            def call():
                return a.launch(x, y, offsets, out=output, validate_offsets=False)

            collect(
                name,
                call,
                {
                    "expected_MMA": name != "add",
                    "source_sha256": a.manifest["source_sha256"],
                },
                stores,
            )
        for n in (2048, 8192):
            x = torch.randn((n, n), dtype=torch.bfloat16, device="cuda")
            y, z = torch.randn_like(x), torch.empty_like(x)

            def call():
                torch.mm(x, y, out=z)

            collect(
                "native_bf16_gemm_" + str(n),
                call,
                {"expected_MMA": True, "flops": 2 * n**3},
                (x, y, z),
            )
    data["status"] = "complete"
    save()
finally:
    lib.mcptiEventGroupSetsDestroy(containers)
