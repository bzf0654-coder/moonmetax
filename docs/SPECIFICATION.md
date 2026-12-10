# v1 算子输入规范

[JSON Schema](../schema/operator.schema.json) 可用于编辑器提示或独立结构校验。它是面向作者的明确合同；MoonBit 编译器仍负责表达式深度、语义、工作量/地址上限、能力和资源检查，Python 入口负责真实 stride、alias 和设备数据值。通过 schema 不能等同于可编译或设备正确。

| 字段 | 合同与默认值 |
| --- | --- |
| `schema_version` | 当前为 1，可省略 |
| `kind` | `map`、`transpose`、`row_sum`、`row_reduce`、`rmsnorm`、`matmul`、`grouped_matmul`、`grouped_swiglu` |
| `dtype` | `f32`、`f16`、`bf16`，默认 `bf16`；矩阵类仅 f16/bf16，FP32 累积 |
| `m,n,k,groups` | 整数，至多 16,777,216，默认 1；m 可为 0，其他必须正数；组合大小另受索引限制 |
| `expression` | map 必需；row_reduce 默认 x。`x/y/constant/add/mul/square/silu` 递归组合，最大深度 16；行归约不可用 y |
| `reduction` | 行归约为 sum 或 mean，默认 sum；尾块先掩码，mean 除实际 n |
| `eps` | RMSNorm 的 (0,1] 参数，默认 1e-6 |
| `scheduling` | static 默认；persistent 当前仅用于两种分组矩阵算子 |
| `block_m/n/k` | 0 为自动。矩阵/转置使用 16–256 的二次幂；map 仅 n 为 128–8192 的二次幂；行算子仅 m 为 1/2/4/8 |
| `num_warps/num_stages` | 仅矩阵类支持，0 为自动；warp 为 4/8，stage 为 1–4；仍须满足资源估计 |
| `device` | 可省略，默认本轮 C550 能力描述；对象字段不提供未验证硬件的支持承诺 |

未知扩展字段由当前编译入口忽略，schema 未禁止；拼错合法字段可能使用默认值，作者应核对 `explain` 的实际形状与合同。重复 JSON 键由 MoonBit 原始 JSON 入口拒绝；已被第三方 JSON 解析器合并的重复键不能靠 schema 恢复。

```sh
node bin/moonmetax.mjs explain examples/grouped_swiglu.json
```

该命令同时运行真实语义与调度检查。可用 `examples/mean_square.json` 观察表达式组合；新增支持时须同步更新 MoonBit 合同、schema、独立参考和必要测试。JSON Schema 本身不作为第三方运行依赖。
