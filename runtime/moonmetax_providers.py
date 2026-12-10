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
        if not callable(prepare):
            raise TypeError("prepare must be a callable")
        self._items[name] = (deepcopy(contract), prepare)

    def prepare(self, name, specification):
        contract, factory = self._items[name]
        execute = factory(deepcopy(specification))
        if not callable(execute):
            raise TypeError("provider prepare must return an executor")
        return execute, deepcopy(contract)
