"""Small SDK event-group smoke; an inventory success is not a counter success."""

import ctypes as c
import json
import sys
from pathlib import Path

import torch
from device_peak_diagnostic import copy_kernel

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
if (out / "legacy_smoke.json").exists():
    raise FileExistsError(
        "preserve original smoke result; choose a new output directory"
    )
x = torch.randn(1048576, device="cuda")
y = torch.empty_like(x)
copy_kernel[(256,)](x, y, x.numel(), 4096)
torch.cuda.synchronize()
lib = c.CDLL("/opt/maca/lib/libmcpti.so")
runtime = c.CDLL("/opt/maca/lib/libmcruntime.so")
data = {"attributes": {}, "calls": []}
for name, attr in (
    ("SP_flops_per_cycle", 11),
    ("HP_flops_per_cycle", 17),
    ("global_memory_bandwidth", 3),
):
    buf = c.c_uint64()
    size = c.c_size_t(c.sizeof(buf))
    rc = lib.mcptiDeviceGetAttribute(0, attr, c.byref(size), c.byref(buf))
    data["attributes"][name] = {
        "result": rc,
        "value": buf.value,
        "returned_bytes": size.value,
    }
ctx, group = c.c_void_p(), c.c_void_p()
data["context_result"] = runtime.mcCtxGetCurrent(c.byref(ctx))
data["context_nonnull"] = bool(ctx.value)
rc = lib.mcptiEventGroupCreate(ctx, c.byref(group), 0)
data["calls"].append(["create", rc])
enabled = False
if rc == 0:
    event = c.c_uint32()
    rc = lib.mcptiEventGetIdFromName(0, b"active_cycles", c.byref(event))
    data["calls"].append(["event_id", rc, event.value])
    if rc == 0:
        rc = lib.mcptiEventGroupAddEvent(group, event)
        data["calls"].append(["add_event", rc])
    if rc == 0:
        one = c.c_uint32(1)
        rc = lib.mcptiEventGroupSetAttribute(group, 1, c.c_size_t(4), c.byref(one))
        data["calls"].append(["all_instances", rc])
    if rc == 0:
        rc = lib.mcptiEventGroupEnable(group)
        enabled = rc == 0
        data["calls"].append(["enable", rc])
    if enabled:
        copy_kernel[(256,)](x, y, x.numel(), 4096)
        torch.cuda.synchronize()
        values = (c.c_uint64 * 8192)()
        size = c.c_size_t(c.sizeof(values))
        rc = lib.mcptiEventGroupReadEvent(group, 0, event, c.byref(size), values)
        data["calls"].append(["read", rc, size.value])
        if rc == 0:
            data["active_cycles_raw"] = list(values)[: size.value // 8]
        data["calls"].append(["disable", lib.mcptiEventGroupDisable(group)])
    data["calls"].append(["destroy", lib.mcptiEventGroupDestroy(group)])
(out / "legacy_smoke.json").write_text(json.dumps(data, indent=2) + "\n")
print(json.dumps(data), flush=True)
