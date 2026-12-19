import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from moonmetax_frontend import from_ninetoothed
from moonmetax_providers import Providers


@dataclass
class Type:
    kind: str = "tensor"
    dtype: str = "float32"
    shape: tuple = ("2", "3")


@dataclass
class Value:
    name: str
    type: Type


@dataclass
class Operation:
    opcode: str
    operands: tuple
    results: tuple
    attrs: dict
    regions: tuple = ()


@dataclass
class Block:
    operations: tuple


@dataclass
class Program:
    inputs: tuple
    outputs: tuple
    blocks: tuple


class Adapters(unittest.TestCase):
    def test_pure_ssa_and_diagnostic(self):
        x, y, out = (Value(name, Type()) for name in ("x", "y", "out"))
        program = Program(
            (x, y), (out,), (Block((Operation("arith.mul", ("x", "y"), (out,), {}),)),)
        )
        spec = from_ninetoothed(program, m=2, n=3, dtype="f32")
        self.assertEqual(
            spec["expression"], {"op": "mul", "lhs": {"op": "x"}, "rhs": {"op": "y"}}
        )
        program.blocks[0].operations[0].opcode = "mem.atomic_add"
        with self.assertRaisesRegex(ValueError, r"entry.operations\[0\].*unsupported"):
            from_ninetoothed(program, m=2, n=3, dtype="f32")

    def test_unsupported_layout_and_dtype(self):
        x, out = Value("x", Type()), Value("out", Type())
        program = Program((x,), (out,), (Block(()),))
        with self.assertRaisesRegex(ValueError, "fixed f32 shape"):
            from_ninetoothed(program, m=3, n=3, dtype="f32")
        with self.assertRaisesRegex(ValueError, "f32 arithmetic"):
            from_ninetoothed(program, m=2, n=3, dtype="bf16")

    def test_duplicate_inputs_do_not_silently_change_a_program(self):
        x = Value("x", Type())
        with self.assertRaisesRegex(ValueError, "duplicate SSA definition"):
            from_ninetoothed(Program((x, x), (x,), (Block(()),)), m=2, n=3, dtype="f32")

    def test_provider_contract_checked_before_factory(self):
        calls = []
        contract = dict(source="ninetoothed", dtype=["f32"], layouts=["step2"],
                        alias="independent", stream="current", workspace="provider_defined")
        registry = Providers()
        def factory(spec):
            calls.append(spec)
            return lambda x: x
        for key, value in (("dtype", "f32"), ("layouts", []), ("alias", "in_place"),
                           ("stream", "default"), ("workspace", "shared")):
            with self.assertRaises(ValueError):
                registry.register("bad", {**contract, key: value}, factory)
        registry.register("nine", contract, factory)
        for spec in ({"dtype": "bf16"}, {"dtype": "f32"}, {"dtype": "f32", "layout": "other"}):
            with self.assertRaises(ValueError):
                registry.prepare("nine", spec)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            registry.prepare("nine", {"dtype": "f32", "layout": "other"}, layout="step2")
        self.assertEqual(calls, [])
        request = {"dtype": "f32"}
        registry.prepare("nine", request, layout="step2")
        self.assertEqual(calls, [{"dtype": "f32", "layout": "step2"}])
        self.assertNotIn("layout", request)

    def test_existing_kernel_contract_and_ownership(self):
        registry = Providers()
        contract = {
            "source": "tilelang",
            "dtype": ["bf16"],
            "layouts": ["contiguous"],
            "alias": "independent",
            "stream": "current",
            "workspace": "per_call",
        }
        registry.register(
            "existing", contract, lambda spec: lambda x: x + spec["value"]
        )
        contract["dtype"].append("unknown")
        executor, description = registry.prepare("existing", {"value": 3})
        self.assertEqual(executor(4), 7)
        self.assertEqual(description["dtype"], ["bf16"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            registry.register("existing", contract, lambda _: None)
        with self.assertRaisesRegex(ValueError, "missing"):
            registry.register("broken", {}, lambda _: None)


if __name__ == "__main__":
    unittest.main()
