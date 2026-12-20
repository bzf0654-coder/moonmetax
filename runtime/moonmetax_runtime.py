"""Execute MoonMetaX artifacts on the active MACA stream.

Compilation happens before launch. Tensor strides and offset values remain
arguments; the artifact never caches computed tensor results.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from itertools import pairwise
from pathlib import Path

import torch
import triton
from moonmetax_providers import Providers

__all__ = ["DTYPES", "Artifact", "Providers"]

DTYPES = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}


def _nonoverlapping(tensor):
    """Sufficient stride proof for contiguous, transposed and stepped outputs."""
    extent = 1
    for stride, size in sorted(zip(tensor.stride(), tensor.shape)):
        if size <= 1:
            continue
        if stride < extent:
            return False
        extent += (size - 1) * stride
    return True


class Artifact:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        self.spec = self.manifest["specification"]
        source = self.directory / "kernel.py"
        if (
            hashlib.sha256(source.read_bytes()).hexdigest()
            != self.manifest["source_sha256"]
        ):
            raise ValueError("artifact source hash mismatch")
        if not getattr(torch.version, "maca", None):
            raise RuntimeError("this backend requires a MACA PyTorch build")
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        targets = {"metax-c500": "C500", "metax-c550": "C550"}
        expected = targets.get(self.manifest.get("target"))
        if not expected or expected not in props.name.split():
            raise RuntimeError(
                f"artifact target {self.manifest.get('target')} does not match {props.name}"
            )
        if props.warp_size != self.manifest["warp_size"]:
            raise RuntimeError("hardware warp width differs from the compiled contract")
        implementation = self.manifest["implementation"]
        if implementation != self.spec.get("implementation", "generated_triton"):
            raise ValueError("artifact implementation does not match specification")
        self._panel = None
        packed = implementation in ("maca_pack_mm", "maca_pack_mma")
        panel = implementation in ("maca_mma", "maca_pack_mma")
        if implementation == "maca_torch_mm" or packed or panel:
            if (
                expected != "C500"
                or self.spec.get("device", {}).get("name") != "metax-c500"
                or self.spec.get("kind") != "matmul"
                or self.manifest["kind"] != "matmul"
                or self.spec.get("dtype", "bf16") != "bf16"
                or self.manifest["dtype"] != "bf16"
                or self.manifest.get("fallback") != "generated_triton"
            ):
                raise ValueError(f"{implementation} requires metax-c500 bf16 matmul")
            if packed:
                shape = self.manifest["shape"]
                m, n, k = (shape[key] for key in ("m", "n", "k"))
                if self.manifest.get("pack") != {
                    "inner_stride": 2,
                    "block": 1024,
                    "num_warps": 4,
                    "workspace_bytes": 2 * (m + n) * k if m else 0,
                }:
                    raise ValueError("invalid paired packing contract")
            if panel:
                from moonmetax_maca import load_panel

                self._panel = load_panel(self.directory, self.manifest, props)
                self._panel_device = torch.cuda.current_device()
        elif implementation != "generated_triton":
            raise ValueError("unsupported artifact implementation")
        name = "moonmetax_" + self.manifest["cache_key"]
        module_spec = importlib.util.spec_from_file_location(name, source)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[name] = module
        module_spec.loader.exec_module(module)
        self.kernel = module.kernel
        self.native_mm = module.native_mm if packed or implementation == "maca_torch_mm" else None
        self.pack_pair = module.pack_pair if packed else None
        self._pack_launcher = None
        self.last_route = None
        self.last_binary = None

    def _check(self, tensor, shape, dtype, device, label):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{label} must be a tensor")
        if tuple(tensor.shape) != tuple(shape) or tensor.dtype != dtype:
            raise ValueError(
                f"{label}: expected {shape} {dtype}, got {tuple(tensor.shape)} {tensor.dtype}"
            )
        if tensor.device != device or tensor.device.type != "cuda":
            raise ValueError(f"{label} must be on the current MACA device {device}")
        strides = tensor.stride()
        if min(strides) < 0:
            raise ValueError(f"{label}: negative strides are unsupported")
        if len(shape) == 2:
            rows, cols = shape
            address_span = (rows - 1 if rows else 0) * strides[0] + (
                cols - 1 if cols else 0
            ) * strides[1]
        else:
            address_span = sum(
                (size - 1) * stride
                for size, stride in zip(shape, strides)
                if size > 0
            )
        if address_span > 2147483647:
            raise ValueError(
                f"{label}: addressed span exceeds the signed 32-bit v1 matrix address contract"
            )

    def _packed(self, x, y, out, m, n, k):
        if self._panel is not None and self._panel_device != x.device.index:
            raise ValueError("native occupancy was checked on a different MACA device")
        pack = self.manifest["pack"]
        block = pack["block"]
        a = x.new_empty((m, k))
        b = y.new_empty((k, n))
        # MACA Triton 3.0 specializes pointers on 16-byte alignment.
        # Keep one compiled launcher only. It resolves the active
        # stream per call and never captures tensor addresses.
        key = (
            x.device, m, n, k, x.stride(0), y.stride(0), block, pack["num_warps"],
            x.data_ptr() % 16, y.data_ptr() % 16,
            a.data_ptr() % 16, b.data_ptr() % 16,
        )
        cached = self._pack_launcher
        if cached is not None and cached[0] == key:
            _, binary, launch_pack = cached
            launch_pack(x, y, a, b)
        else:
            grid = (triton.cdiv(m * k, block) + triton.cdiv(k * n, block),)
            binary = self.pack_pair[grid](
                x, y, a, b, m, n, k, x.stride(0), y.stride(0), block,
                num_warps=pack["num_warps"],
            )
            if triton.__version__ == "3.0.0" and hasattr(binary, "__getitem__"):
                self._pack_launcher = (key, binary, binary[grid + (1, 1)])
        # The producer and consumer use the caller's current stream. A declined
        # panel has not launched. Any error after entry propagates to the caller.
        self.last_binary = binary
        self.last_route = "pack_submitted"
        if (
            self._panel is not None
            and type(a) is torch.Tensor and type(b) is torch.Tensor and type(out) is torch.Tensor
            and self._panel.try_launch(
                a.data_ptr(), b.data_ptr(), out.data_ptr(), torch.cuda.current_stream().cuda_stream
            )
        ):
            self.last_route = "maca_pack_mma"
        else:
            self.native_mm(a, b, out)
            self.last_route = "maca_pack_mm"
        return out

    def launch(self, x, y=None, offsets=None, *, out=None, validate_offsets=True):
        """Checked public entry. Set validate_offsets=False only for trusted offsets.

        Checked grouped calls validate offset values each time and account for
        this host transfer. Kernel-only measurement may use prevalidated offsets
        explicitly; reports identify which entry was measured.
        """
        self.last_route = None
        self.last_binary = None
        # A raw kernel reads storage bytes and cannot apply PyTorch's lazy negation.
        if self.pack_pair is not None and any(
            isinstance(t, torch.Tensor) and t.is_neg() for t in (x, y, out)
        ):
            raise ValueError("resolve negative views before using a packing kernel")
        # Only plain, non-grad inputs and a fresh output qualify. Any
        # supplied storage still gets all overlap and alias checks below.
        if (
            self.pack_pair is not None and out is None and offsets is None
            and type(x) is torch.Tensor and type(y) is torch.Tensor
            and not x.requires_grad and not y.requires_grad
            and x.ndim == y.ndim == 2 and x.stride(1) == y.stride(1) == 2
        ):
            shape = self.manifest["shape"]
            m, n, k = shape["m"], shape["n"], shape["k"]
            if m and n and k > 1 and n > 1 and m * n <= 2147483648:
                if x.device.type != "cuda" or x.device.index != torch.cuda.current_device():
                    raise ValueError("input device must match the active device")
                self._check(x, (m, k), torch.bfloat16, x.device, "x")
                self._check(y, (k, n), torch.bfloat16, x.device, "b")
                result = x.new_empty((m, n))
                return self._packed(x, y, result, m, n, k)
        spec, meta = self.spec, self.manifest
        dims, schedule = meta["shape"], meta["schedule"]
        m, n, k, groups = (dims[t] for t in ("m", "n", "k", "groups"))
        kind = spec["kind"]
        dtype = DTYPES[meta["dtype"]]
        device = x.device
        if device != torch.device("cuda", torch.cuda.current_device()):
            raise ValueError("input device must match the active device")
        grouped = kind in ("grouped_matmul", "grouped_swiglu")
        matrix = kind == "matmul" or grouped
        self._check(
            x,
            (m, k) if matrix else ((m * n,) if kind == "map" else (m, n)),
            dtype,
            device,
            "x",
        )
        if kind == "map":
            # Unary expressions still receive a valid unused pointer.
            if y is None and meta["contract"]["requires_y"]:
                raise ValueError("this expression requires input y")
            y = x if y is None else y
            self._check(y, x.shape, dtype, device, "y")
            output_shape = tuple(x.shape)
        elif kind == "transpose":
            output_shape = (n, m)
        elif kind in ("row_sum", "row_reduce"):
            output_shape = (m,)
        elif kind == "rmsnorm":
            self._check(y, (n,), dtype, device, "weight")
            output_shape = (m, n)
        elif kind == "matmul":
            self._check(y, (k, n), dtype, device, "b")
            output_shape = (m, n)
        elif grouped:
            width = n * (2 if kind == "grouped_swiglu" else 1)
            self._check(y, (groups, width, k), dtype, device, "weights")
            if offsets is None or offsets.dtype not in (torch.int32, torch.int64):
                raise ValueError("offsets must be int32 or int64")
            self._check(offsets, (groups + 1,), offsets.dtype, device, "offsets")
            if not offsets.is_contiguous():
                raise ValueError("offsets must be contiguous")
            if validate_offsets:
                points = offsets.cpu().tolist()
                if (
                    points[0] != 0
                    or points[-1] != m
                    or any(a > b for a, b in pairwise(points))
                ):
                    raise ValueError(
                        "offsets must start at 0, end at m, and be monotone"
                    )
            output_shape = (m, n)
        else:
            raise ValueError(f"unsupported artifact kind {kind}")
        if out is None:
            out = torch.empty(output_shape, dtype=dtype, device=device)
        self._check(out, output_shape, dtype, device, "out")
        if not out.is_contiguous() and not _nonoverlapping(out):
            raise ValueError("output strides overlap")
        for inp in (x, y, offsets):
            if (
                isinstance(inp, torch.Tensor)
                and inp.numel()
                and out.numel()
                and torch._C._overlaps(inp, out)
            ):
                raise ValueError("output storage must be independent from inputs")
        if out.numel() == 0:
            return out
        if self._panel is not None and self._panel_device != x.device.index:
            raise ValueError("native occupancy was checked on a different MACA device")
        if (
            self._panel is not None
            and all(
                type(t) is torch.Tensor and t.is_contiguous() and not t.requires_grad
                and not t.is_neg() for t in (x, y, out)
            )
            and self._panel.try_launch(
                x.data_ptr(), y.data_ptr(), out.data_ptr(), torch.cuda.current_stream().cuda_stream
            )
        ):
            self.last_route = "maca_mma"
            return out
        if self.native_mm is not None and out.is_contiguous() and not any(
            t.requires_grad for t in (x, y, out)
        ):
            if x.is_contiguous() and y.is_contiguous():
                result = self.native_mm(x, y, out)
                self.last_route = "maca_torch_mm"
                return result
            if self.pack_pair is not None and x.stride(1) == y.stride(1) == 2:
                return self._packed(x, y, out, m, n, k)
        kw = {"num_warps": schedule["num_warps"], "num_stages": schedule["num_stages"]}
        bm, bn, bk = (schedule[t] for t in ("block_m", "block_n", "block_k"))
        if kind == "map":
            self.last_binary = self.kernel[(triton.cdiv(m * n, bn),)](
                x, y, out, m * n, x.stride(0), y.stride(0), out.stride(0), bn, **kw
            )
        elif kind == "transpose":
            self.last_binary = self.kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
                x, out, m, n, *x.stride(), *out.stride(), bm, bn, **kw
            )
        elif kind in ("row_sum", "row_reduce", "rmsnorm"):
            weight = y if kind == "rmsnorm" else x
            so0 = out.stride(0)
            so1 = out.stride(1) if out.ndim == 2 else 0
            sw = weight.stride(0)
            self.last_binary = self.kernel[(triton.cdiv(m, bm),)](
                x, weight, out, m, n, *x.stride(), sw, so0, so1, bm, bn, **kw
            )
        elif kind == "matmul":
            self.last_binary = self.kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
                x,
                y,
                out,
                m,
                n,
                k,
                *x.stride(),
                *y.stride(),
                *out.stride(),
                bm,
                bn,
                bk,
                **kw,
            )
        else:
            bound = meta["task_bound"]
            # Persistent workers traverse disjoint grid-stride tasks. The ABI
            # reserves a scratch pointer; this revision requires no counter.
            counter = offsets
            grid = (
                min(bound, meta["compute_units"])
                if schedule["mode"] == "persistent"
                else bound
            )
            self.last_binary = self.kernel[(grid,)](
                x,
                y,
                offsets,
                out,
                counter,
                m,
                n,
                k,
                groups,
                *x.stride(),
                *y.stride(),
                *out.stride(),
                bm,
                bn,
                bk,
                bound,
                **kw,
            )
        self.last_route = "generated_triton"
        return out

    def panel_preflight(self):
        """Describe the native image and real occupancy before dispatch, without launching."""
        if self._panel is None:
            return None
        if self._panel_device != torch.cuda.current_device():
            raise ValueError("native occupancy was checked on a different MACA device")
        return {
            "backend": "maca_mma", **self._panel.resources(),
            "source_sha256": self.manifest["native"]["source_sha256"],
        }

    def resources(self):
        """Return observed compiler metadata after an actual launch."""
        if self.last_route == "maca_mma":
            return {"device_launch": True, **self.panel_preflight()}
        if self.last_route == "maca_torch_mm":
            return {"device_launch": True, "backend": self.last_route, "binary_sha256": None}
        binary = self.last_binary
        if binary is None:
            return {"device_launch": False}
        payload = binary.asm.get("mcfatbin")
        if self.last_route in ("maca_pack_mm", "maca_pack_mma", "pack_submitted"):
            panel = self.panel_preflight() if self.last_route == "maca_pack_mma" else None
            return {
                **(panel or {"binary_sha256": None}),
                "device_launch": True, "backend": self.last_route,
                "pack_binary_sha256": hashlib.sha256(payload).hexdigest()
                if isinstance(payload, bytes)
                else None,
                "workspace_bytes": self.manifest["pack"]["workspace_bytes"],
                "pack_registers": getattr(binary, "n_regs", None),
                "pack_spills": getattr(binary, "n_spills", None),
            }
        return {
            "device_launch": True,
            "registers": getattr(binary, "n_regs", None),
            "spills": getattr(binary, "n_spills", None),
            "shared_bytes": getattr(binary.metadata, "shared", None),
            "binary_sha256": hashlib.sha256(payload).hexdigest()
            if isinstance(payload, bytes)
            else None,
            "backend": getattr(binary.metadata, "backend_name", None),
        }

    def capture(self, x, y=None, offsets=None):
        """Prepare a graph bound to these tensors; every replay executes kernels.

        Values (including offsets) may change in place. Shapes, strides, device
        and addresses stay bound. Validation is performed during preparation.
        Captured outputs belong to this invocation plan and are overwritten on
        replay. Create separate plans for independent concurrent executions.
        """
        output = self.launch(x, y, offsets)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.launch(x, y, offsets, out=output, validate_offsets=False)

        # Captured device pointers do not own the original tensor storage.
        bindings = (self, x, y, offsets, output)

        def replay():
            graph.replay()
            return bindings[-1]

        return replay
