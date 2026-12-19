"""Validate the provider contract against a caller-selected NineToothed tree."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compiler", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    sys.dont_write_bytecode = True
    isolated = args.output.resolve().parent / "provider-cache"
    os.environ["NINETOOTHED_CACHE_DIR"] = str(isolated / "ninetoothed")
    os.environ["TRITON_CACHE_DIR"] = str(isolated / "triton")
    os.environ["TORCH_EXTENSIONS_DIR"] = str(isolated / "torch-extensions")
    os.environ["NINETOOTHED_PLATFORM"] = "metax-c550"
    sys.path[:0] = [
        str(args.compiler),
        str(args.catalog),
        str(Path(__file__).resolve().parents[1] / "runtime"),
    ]
    import ntops_lab.kernels.pointwise.add as existing
    import torch
    from moonmetax_providers import Providers

    registry = Providers()
    contract = {
        "source": "ninetoothed",
        "dtype": ["f32"],
        "layouts": ["contiguous"],
        "alias": "independent",
        "stream": "current",
        "workspace": "provider_defined",
    }
    registry.register("nine_add", contract, lambda _: existing.run)
    execute, metadata = registry.prepare("nine_add", {"kind": "map", "dtype": "f32"})
    generator = torch.Generator().manual_seed(20261210)
    x = torch.randn(73, generator=generator).cuda()
    y = torch.randn(73, generator=generator).cuda()
    original_x, original_y = x.clone(), y.clone()
    result = execute(x, y)
    torch.cuda.synchronize()
    torch.testing.assert_close(result.cpu(), x.cpu() + y.cpu(), atol=2e-5, rtol=2e-5)
    assert torch.equal(x, original_x) and torch.equal(y, original_y)
    source = Path(existing.__file__)
    report = {
        "passed": True,
        "contract": metadata,
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "dtype": str(result.dtype),
        "device": str(result.device),
        "input_elements": 73,
        "torch": torch.__version__,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
