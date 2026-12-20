"""Compile trusted MoonMetaX panel sources for C500 before graph capture.

Keep the compiler arguments and the launch ABI here, outside user metadata.
The digest guards against stale files. It does not authenticate an artifact.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import subprocess
import tempfile
import warnings
from functools import lru_cache
from pathlib import Path

from moonmetax_image import ImageError, inspect_library, require_panel

_SDK = Path("/opt/maca")
_SEGMENT = 1 << 32
_FLAGS = (
    "-O3", "-std=c++17", "-x", "maca", "-offload-arch=xcore1000", "-fPIC",
    "-mllvm", "-metaxgpu-disable-bsm-offset=0",
)


def _same_segment(start, size):
    return size <= _SEGMENT - (start & (_SEGMENT - 1))


@lru_cache(maxsize=16)
def _compile(source: bytes, dims):
    """Process-local reuse of the verified source only. Never load a sibling .so."""
    with tempfile.TemporaryDirectory(prefix="moonmetax-") as tmp:
        path = Path(tmp)
        (path / "kernel.cpp").write_bytes(source)
        library = path / "dense.so"
        subprocess.run(
            [
                str(_SDK / "mxgpu_llvm/bin/mxcc"), *_FLAGS,
                f"-I{_SDK}/include", f"-I{_SDK}/include/mcr",
                "-shared", "kernel.cpp", "-o", str(library), f"-L{_SDK}/lib", "-lmcruntime",
            ],
            cwd=path,
            check=True,
        )
        image = inspect_library(library.read_bytes())
        require_panel(image, dims)
        handle = ct.CDLL(str(library))
        try:
            fn = handle.launch
            occupancy = handle.resident_blocks
        except AttributeError as exc:
            raise ImageError("native launch or occupancy stub is missing") from exc
        fn.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 3 + [ct.c_void_p]
        fn.restype = ct.c_int
        occupancy.argtypes = []
        occupancy.restype = ct.c_int
        # MACA runs on Linux. The mapped image outlives its private build directory.
        return handle, fn, image


class _Panel:
    def __init__(self, dims, source, pipeline="double"):
        self.dims = dims
        self.pipeline = pipeline
        self._handle, self._launch, self.image = _compile(source, dims)
        limit = 65536 if pipeline == "double" else 61440
        shared = self.image["shared_bytes"]
        # A short reduction may allow the compiler to eliminate unused pages.
        if not 0 < shared <= limit or (dims == (2048, 2048, 2048) and shared != limit):
            raise ImageError("compiled shared memory disagrees with the panel pipeline")
        self.binary_sha256 = self.image["binary_sha256"]
        self.active_blocks = self._handle.resident_blocks()

    def resources(self):
        return {
            **self.image, "active_blocks_per_mp": self.active_blocks,
            "threads": 512, "workspace_bytes": 0, "panel_pipeline": self.pipeline,
        }

    def try_launch(self, a, b, c, stream):
        m, n, k = self.dims
        if self.active_blocks < 1 or min(a, b, c) <= 0 or (a | b | c) & 15 or not (
            _same_segment(a, 2 * m * k) and _same_segment(b, 2 * k * n)
        ):
            return False
        status = self._launch(a, b, c, m, n, k, stream)
        # After entry, propagate errors. A retry could double-execute a kernel.
        if status:
            raise RuntimeError(f"MACA panel launch failed ({status})")
        return True


def load_panel(directory, meta, props):
    spec = meta["specification"]
    native = meta.get("native", {})
    layout = spec.get("panel_layout", "paired")
    if layout not in ("paired", "xor") or native.get("panel_layout", "paired") != layout:
        raise ValueError("invalid MACA shared panel layout")
    pipeline = spec.get("panel_pipeline", "double")
    if (
        pipeline not in ("double", "triple", "triple_prefetch")
        or native.get("panel_pipeline", "double") != pipeline
        or ("panel_pipeline" in spec and (
            spec.get("implementation") != "maca_mma" or meta.get("implementation") != "maca_mma"
        ))
        or (pipeline != "double" and layout != "paired")
    ):
        raise ValueError("invalid MACA panel pipeline")
    keys = ("m", "n", "k")
    dims = tuple(meta["shape"][key] for key in keys)
    m, n, k = dims
    if (
        any(type(v) is not int or not 0 <= v <= 16777216 for v in dims)
        or min(n, k) <= 0 or max(m*n, m*k, n*k) > 2147483647
        or dims != tuple(spec.get(key, 1) for key in keys)
    ):
        raise ValueError("invalid MACA panel dimensions")
    shared, stages = (65536, 2) if pipeline == "double" else (61440, 3)
    device = spec["device"]
    if (
        device.get("name") != "metax-c500"
        or device.get("warp_size", 64) != 64
        or device.get("matrix_bf16", True) is not True
    ):
        raise ValueError("invalid MACA panel device")
    enabled = bool(
        m and n <= 4095 and n % 256 == k % 64 == 0
        and device.get("shared_bytes", shared) >= shared
        and device.get("max_block_elements", 40960) >= 40960
    )
    schedule = native.get("schedule", {})
    expected = {
        "mode": "maca_mma", "block_m": 160, "block_n": 256, "block_k": 64,
        "num_warps": 8, "num_stages": stages, "shared_estimate_bytes": shared,
    }
    if (
        native.get("enabled") is not enabled
        or native.get("arch") != "xcore1000"
        or native.get("grid") != ([n // 256, (m + 159) // 160] if enabled else [0, 0])
        or native.get("alignment_bytes") != 16
        or native.get("input_segment_bits") != 32
        or native.get("min_active_blocks_per_mp") != 1
        or native.get("layout") != "row_major"
        or native.get("workspace_bytes") != 0
        or any(schedule.get(key) != value for key, value in expected.items())
        or meta.get("schedule_scope") != "fallback"
        or "flags" in native
    ):
        raise ValueError("invalid MACA panel contract")
    if not enabled:
        return None
    source = (directory / "kernel.cpp").read_bytes()
    if hashlib.sha256(source).hexdigest() != native.get("source_sha256"):
        raise ValueError("native source hash mismatch")
    # Some MACA torch versions expose only max_threads_per_multi_processor.
    # The C500 target supports 1024 threads per block.
    if props.shared_memory_per_block < shared or getattr(props, "max_threads_per_block", 1024) < 512:
        return None
    try:
        return _Panel(dims, source, pipeline)
    except (OSError, subprocess.CalledProcessError, ImageError) as error:
        # No native entry was dispatched. Leave manifest/digest failures fatal.
        fallback = ("library or generated Triton" if meta.get("implementation") == "maca_pack_mma"
                    else "generated Triton")
        warnings.warn(f"MACA build unavailable, using {fallback}: {error}", RuntimeWarning,
                      stacklevel=2)
        return None
