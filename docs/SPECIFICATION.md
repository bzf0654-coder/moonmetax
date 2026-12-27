# v1 算子输入规范

[JSON Schema](../schema/operator.schema.json) 可用于编辑器提示或独立结构校验。它是面向作者的明确合同；MoonBit 编译器仍负责表达式深度、语义、工作量/地址上限、能力和资源检查，Python 入口负责真实 stride、alias 和设备数据值。通过 schema 不能等同于可编译或设备正确。

| 字段 | 合同与默认值 |
| --- | --- |
| `schema_version` | 当前为 1，可省略 |
| `kind` | `map`、`transpose`、`row_sum`、`row_reduce`、`rmsnorm`、`matmul`、`grouped_matmul`、`grouped_swiglu` |
| `dtype` | `f32`、`f16`、`bf16`，默认 `bf16`；矩阵类仅 f16/bf16，FP32 累积 |
| `m,n,k,groups` | 整数，至多 16,777,216，默认 1；m 可为 0，其他必须正数；组合大小另受索引限制 |
| `expression` | map 必需；row_reduce 默认 x。`x/y/constant/add/mul/square/silu` 递归组合，最大深度 16；行归约不可用 y |
| `reduction` | row_reduce 支持 sum 或 mean，默认 sum。row_sum 仅允许 sum 且不能指定 expression。尾块先掩码，mean 除实际 n |
| `eps` | 仅 RMSNorm 支持，范围为最小正 FP32 次正规数到 1，默认 1e-6 |
| `scheduling` | 默认 `static`。`persistent` 仅用于两种分组矩阵算子。`step2` 仅用于 C500 BF16 普通矩阵乘，生成双输入隔列的转置加载和通用回退 |
| `block_m/n/k` | 0 为自动。矩阵/转置使用 16–256 的二次幂；map 仅 n 为 128–8192 的二次幂；行算子仅 m 为 1/2/4/8 |
| `num_warps/num_stages` | 仅矩阵类支持，0 为自动；warp 为 4/8，stage 为 1–4；仍须满足资源估计 |
| `device` | 可省略，默认为 `metax-c550`。在 C500 上指定 `{"name":"metax-c500"}`，运行时核对设备型号和 warp 宽度 |
| `implementation` | 默认 `generated_triton`。仅 C500 的 BF16 普通矩阵乘可选 [连续库调用](C500.md) `maca_torch_mm`、[双输入整理后调用库](C500_LAYOUT.md) `maca_pack_mm` 或 [MoonBit 生成的原生矩阵指令](C500_MMA.md) `maca_mma` |
| `panel_layout` | 仅 `implementation: maca_mma` 可用。默认 `paired`，实验选项 `xor` 调整 A 的共享内存地址。回退时两者生成相同的 Triton 代码 |

`maca_mma` 的原生分块由 `native.schedule` 描述。输入中的 `block_*`、`scheduling`、`num_warps` 和 `num_stages` 用于 Triton 回退。C500 的 `device.max_block_elements` 编译上限默认为 40,960，C550 保持 32,768。若 C500 显式限制低于 40,960，或 `shared_bytes` 小于 65,536，则仅生成满足资源合同的回退。两种路径均不满足要求时编译报错。`analyze` 按形状和声明能力选择分析对象，真实指针对齐和实际驻留还需要运行时检查。

未知扩展字段由当前编译入口忽略，schema 未禁止；拼错合法字段可能使用默认值，作者应核对 `explain` 的实际形状与合同。重复 JSON 键由 MoonBit 原始 JSON 入口拒绝；已被第三方 JSON 解析器合并的重复键不能靠 schema 恢复。

```sh
node bin/moonmetax.mjs explain examples/grouped_swiglu.json
```

该命令同时运行真实语义与调度检查。可用 `examples/mean_square.json` 观察表达式组合；新增支持时须同步更新 MoonBit 合同、schema、独立参考和必要测试。JSON Schema 本身不作为第三方运行依赖。

## 变长分组与矩阵成本

`analyze MATRIX.json PROFILE.json` 支持生成实现的普通 GEMM、分组 GEMM 和分组 SwiGLU。显式库路径的内部调度不可见，分析时会拒绝该配置。分析回退路径需显式选择生成实现。[样例标尺](../profiles/grouped.json) 使用 [C550 实测](PEAK_DISTANCE_C550_R2.md) 的 copy 和 BF16 稳态参照。C500 可用[本次 BF16 标尺](../profiles/c500_bf16.json)。换设备、功耗状态或 dtype 时应使用对应测量。

| 字段 | 含义 |
| --- | --- |
| `offsets` | 分组时传入含 groups+1 个元素的非递减数组，首尾为 0 与 m。重复值表示空组。普通 GEMM 省略或给空数组 |
| `offset_bytes` | 偏移表每项 4 或 8 字节，默认 8 |
| `bandwidth_gbs`、`matrix_tflops` | 必填的同态持续参照，十进制 GB/s 与 TFLOP/s，均为正有限数 |
| `task_runs` | 可选的[设备任务记录](ATTAINMENT.md)。用同卡标尺重算每组中位数、有效吞吐和目标差距。双阶段路径拒绝单任务归因 |
| `task` | 要预览的逻辑编号，默认 0。未分配的槽返回空 tile。当前 JSON 整数上限为 16,777,216，更大编号可直接调用 `MatrixPlan::tile` |

以 P 表示投影数，SwiGLU 取 2，其余取 1。G 为非空组数，普通非空 GEMM 取 1。B 为整张偏移表的字节数，普通 GEMM 取 0。空输出不发射，工作量和读写量均为 0。

- 有效矩阵 FLOPs 为 `2PmNK`，等价于对所有非空组累加。矩阵 dtype 每元素 2 字节，最小字节为 `2(mK+GPNK+mN)+B`。假设不同逻辑元素独立存储，不计缓存、跨步浪费和重读。
- 每组 tile 数为 `ceil(m_g/BM) × ceil(N/BN)`，每个有效 tile 的分块计算量为 `2P × BM × BN × ceil(K/BK) × BK`。`padding_fraction` 为补齐后增量除以有效量。无归属的调度槽不会执行矩阵乘。
- `roof_us` 是计算与访存两个下界的较大值。`model_limit` 只表示这两个项中哪项较大，不推断真实启动、流水、激活和同步瓶颈。程序号是逻辑编号，不能用作物理核号。
- `matrix_plan` 保存传入偏移表的独立副本，并用累计 tile 数二分查找任务。构建耗时和存储均为 O(groups)，单次定位为 O(log groups)。运行时仍使用设备偏移表，分析不会改写发射任务。

## CPU 数值参考

调用者提供已按声明 dtype 表示的逻辑输入。普通矩阵 B 为 [K,N]，分组权重为 [groups,PN,K]，SwiGLU 前 N 列为 gate，后 N 列为 up。标量参考按 Double 点积累加，融合路径先将各投影转为 FP32 并按最近偶数舍入到目标 dtype，再计算激活、乘积和输出舍入。设备的累加顺序和近似激活仍需独立数值对照，CPU 参考不承诺逐位复现设备结果。
