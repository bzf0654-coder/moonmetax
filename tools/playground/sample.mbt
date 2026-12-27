///|
/// Portable form of the same typed values consumed by from_ninetoothed.
/// Two inputs and a scalar constant produce a fused x * y + 0.5 map.
#export_name("sampleSSA")
pub fn sample_ssa() -> String {
  let tensor = fn(name : String) -> Json {
    {
      "name": name,
      "type": { "kind": "tensor", "dtype": "f32", "shape": ["2", "3"] },
    }
  }
  let program : Json = {
    "m": 2,
    "n": 3,
    "dtype": "f32",
    "inputs": [tensor("a"), tensor("b")],
    "outputs": [tensor("out")],
    "blocks": [
      {
        "operations": [
          {
            "opcode": "arith.constant",
            "operands": [],
            "attrs": { "value": 0.5 },
            "results": [
              {
                "name": "bias",
                "type": { "kind": "scalar", "dtype": "f32", "shape": [] },
              },
            ],
          },
          {
            "opcode": "arith.mul",
            "operands": ["a", "b"],
            "results": [tensor("product")],
          },
          {
            "opcode": "arith.add",
            "operands": ["product", "bias"],
            "results": [tensor("out")],
          },
        ],
      },
    ],
  }
  program.stringify()
}
