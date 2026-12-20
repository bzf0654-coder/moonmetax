"""Compile a trusted C500 suite and query its exact kernels without launching them."""

import argparse
import hashlib
import json
import traceback
from pathlib import Path


def check_pipeline(meta, native):
    name = meta["native"].get("panel_pipeline", "double")
    if (
        name not in ("double", "triple", "triple_prefetch")
        or meta["specification"].get("panel_pipeline", "double") != name
        or (name != "double" and (
            meta["implementation"] != "maca_mma" or meta["native"]["panel_layout"] != "paired"
        ))
    ):
        raise ValueError("invalid panel pipeline")
    size, stages = (65536, 2) if name == "double" else (61440, 3)
    schedule = meta["native"]["schedule"]
    if schedule["shared_estimate_bytes"] != size or schedule["num_stages"] != stages:
        raise ValueError("pipeline and schedule disagree")
    if native is not None:
        actual = native["shared_bytes"]
        if (
            native.get("panel_pipeline", "double") != name or not 0 < actual <= size
            or (all(meta["shape"][k] == 2048 for k in ("m", "n", "k")) and actual != size)
        ):
            raise ValueError("pipeline and compiled resources disagree")
    return name


def check(directory, entry, factory):
    name, m, n, k, enabled = entry
    folder = directory / name
    op = factory(folder)
    meta = op.manifest
    if (
        meta["implementation"] not in ("maca_mma", "maca_pack_mma")
        or meta["native"]["enabled"] is not enabled
        or [meta["shape"][key] for key in ("m", "n", "k")] != [m, n, k]
    ):
        raise ValueError("suite and artifact disagree")
    native = op.panel_preflight()
    if enabled:
        source = hashlib.sha256((folder / "kernel.cpp").read_bytes()).hexdigest()
        if native is None or native["source_sha256"] != source:
            raise ValueError("native compiler or verified image unavailable")
        if (
            native["active_blocks_per_mp"] < 1 or native["threads"] != 512
            or native["max_block_size"] < 512 or native["private_bytes"] != 0
        ):
            raise ValueError(f"native resource check failed: {native}")
    elif native is not None:
        raise ValueError("unexpected native kernel on fallback geometry")
    return {
        "name": name, "shape": [m, n, k], "layout": meta["native"]["panel_layout"],
        "pipeline": check_pipeline(meta, native),
        "device_launch": False, "native": native, "passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from device_validate import Artifact

    entries = json.loads((args.suite / "suite.json").read_bytes())
    if not entries or len({entry[0] for entry in entries}) != len(entries):
        parser.error("empty suite or repeated case")
    failures = 0
    with args.output.open("x", encoding="utf-8") as log:
        for entry in entries:
            try:
                record = check(args.suite, entry, Artifact)
            except (OSError, RuntimeError, TypeError, ValueError, LookupError, ImportError):
                failures += 1
                record = {
                    "name": entry[0], "passed": False, "device_launch": False,
                    "failure": traceback.format_exc(),
                }
            print(json.dumps(record), file=log, flush=True)
            print(entry[0], "PASS" if record["passed"] else "FAIL", flush=True)
    if failures:
        raise SystemExit(f"{failures} preflight failures")


if __name__ == "__main__":
    main()
