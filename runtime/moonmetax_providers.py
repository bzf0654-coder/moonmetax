"""Dependency-free contracts for existing NineToothed and TileLang kernels."""

from copy import deepcopy


class Providers:
    def __init__(self):
        self._items = {}

    def register(self, name, contract, prepare):
        required = {"source", "dtype", "layouts", "alias", "stream", "workspace"}
        if required - contract.keys():
            raise ValueError(
                f"missing provider contract fields: {sorted(required - contract.keys())}"
            )
        if name in self._items:
            raise ValueError(f"duplicate provider {name}")
        if contract["source"] not in ("ninetoothed", "tilelang", "vendor", "custom"):
            raise ValueError("unknown provider source")
        for key in ("dtype", "layouts"):
            values = contract[key]
            if not isinstance(values, (list, tuple)) or not values or not all(
                isinstance(v, str) and v.strip() for v in values
            ):
                raise ValueError(f"{key} must be a nonempty list of names")
        if contract["alias"] not in ("independent", "independent_output"):
            raise ValueError("providers must declare independent output storage")
        if contract["stream"] != "current":
            raise ValueError("providers must use the current stream")
        if contract["workspace"] not in ("per_call", "provider_defined", "none"):
            raise ValueError("unknown workspace policy")
        if not callable(prepare):
            raise TypeError("prepare must be a callable")
        self._items[name] = (deepcopy(contract), prepare)

    def prepare(self, name, specification, *, layout=None):
        contract, factory = self._items[name]
        dtype = specification.get("dtype", "bf16")
        if dtype not in contract["dtype"]:
            raise ValueError(f"{name} does not support dtype {dtype}")
        declared = specification.get("layout")
        if layout is not None and declared is not None and declared != layout:
            raise ValueError(f"{name} received conflicting layout declarations")
        selected = layout if layout is not None else specification.get("layout", "contiguous")
        if selected not in contract["layouts"]:
            raise ValueError(f"{name} does not support layout {selected}")
        request = deepcopy(specification)
        request.update(dtype=dtype, layout=selected)
        execute = factory(request)
        if not callable(execute):
            raise TypeError("provider prepare must return an executor")
        return execute, deepcopy(contract)
