"""Read SDK-declared MCPTI legacy event/metric inventory, preserving return codes."""

import ctypes as c
import json
import sys
from pathlib import Path

import torch

torch.ones(1, device="cuda")
lib = c.CDLL("/opt/maca/lib/libmcpti.so")
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
if (out / "legacy_inventory.json").exists():
    raise FileExistsError(
        "preserve existing counter inventory; choose a new output directory"
    )
data = {"domains": [], "metrics": []}


def check(name, *args):
    rc = getattr(lib, name)(*args)
    if rc:
        raise RuntimeError(f"{name}: result={rc}")


def attribute(name, item, attr=0):
    buf = c.create_string_buffer(4096)
    size = c.c_size_t(len(buf))
    rc = getattr(lib, name)(item, attr, c.byref(size), buf)
    return {"result": rc, "value": buf.value.decode(errors="replace")}


domains = (c.c_uint32 * 128)()
size = c.c_size_t(c.sizeof(domains))
data["enum_domains_result"] = lib.mcptiDeviceEnumEventDomains(0, c.byref(size), domains)
if data["enum_domains_result"] == 0:
    for domain in list(domains)[: size.value // 4]:
        record = {
            "id": domain,
            "name": attribute("mcptiEventDomainGetAttribute", domain),
            "events": [],
        }
        values = (c.c_uint32 * 8192)()
        count = c.c_size_t(c.sizeof(values))
        record["enum_result"] = lib.mcptiEventDomainEnumEvents(
            domain, c.byref(count), values
        )
        if record["enum_result"] == 0:
            for event in list(values)[: count.value // 4]:
                record["events"].append(
                    {
                        "id": event,
                        "name": attribute("mcptiEventGetAttribute", event),
                        "description": attribute("mcptiEventGetAttribute", event, 2),
                    }
                )
        data["domains"].append(record)
metrics = (c.c_uint32 * 8192)()
size = c.c_size_t(c.sizeof(metrics))
data["enum_metrics_result"] = lib.mcptiDeviceEnumMetrics(0, c.byref(size), metrics)
if data["enum_metrics_result"] == 0:
    for metric in list(metrics)[: size.value // 4]:
        data["metrics"].append(
            {"id": metric, "name": attribute("mcptiMetricGetAttribute", metric)}
        )
(out / "legacy_inventory.json").write_text(json.dumps(data, indent=2) + "\n")
print(json.dumps(data), flush=True)
