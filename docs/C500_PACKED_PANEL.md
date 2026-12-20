# C500 双隔列打包与原生矩阵乘

`maca_pack_mma` 是显式实验选项。它把两个隔列输入一次整理成连续矩阵，再把临时矩阵交给 MoonBit 生成的 MACA 面板。所有设备操作沿用调用者的当前流。组合路径已通过 CPU 检查，**尚未取得实机性能或精度结论**。

## 如何生成与检查

在仓库根目录执行以下命令。只做编译和 CPU 检查时无需安装 torch 或 MACA。

```sh
moon build --target js --release
node bin/moonmetax.mjs compile benchmarks/c500_pack_mma.json --out .moonmetax/packed-gemm
node bin/moonmetax.mjs analyze benchmarks/c500_pack_mma.json profiles/c500_bf16.json
node tools/verify.mjs --python python3
```

`manifest.json` 中的 `pack` 描述整理阶段，`native` 描述矩阵乘，顶层 `schedule` 属于 Triton 回退。执行器分别校验 `kernel.py` 与 `kernel.cpp`。在 [MACA 运行环境](../runtime/README.md)中先核对实际驻留、编译摘要和发射条件，再加载受信任的产物。

| 输入和输出 | 首选执行路径 | 可能的回退 |
|---|---|---|
| 连续矩阵及连续输出 | `maca_mma` | `maca_torch_mm` |
| 两路内层步长均为 2，输出连续 | `maca_pack_mma` | `maca_pack_mm` 复用本次已整理的矩阵 |
| 单边隔列、其他非连续布局或跨步输出 | `generated_triton` | 非法地址、输出重叠或别名直接报错 |
| 空输出 | 不发射 | 不分配整理空间 |

原生分支要求 C500、BF16、非空、N 是 256 的倍数且不超过 4095、K 是 64 的倍数，另需满足 [面板资源与地址合同](C500_MMA.md)。原生面板读取的两个输入都必须各自落在一个 4 GiB 地址段内，双隔列路径在整理完成后检查这两个临时矩阵。每次普通调用重新分配工作区。图重放按已捕获的地址执行，两段计算都会再次执行。跨流并发请分别捕获。

只有在原生面板尚未提交时才能改用库乘。运行时错误直接上抛，避免重复提交。用 `op.last_route` 和 `op.resources()` 核实实际路径。`pack_submitted` 表示第一段已经提交，第二段未确认成功。`pack_binary_sha256` 标识整理函数的设备对象，`binary_sha256` 和 `device_sha256` 标识原生面板的主机库和内嵌设备代码。

## 2048³ 的工作量

| 指标 | 数值 | 计算依据 |
|---|---:|---|
| 有效矩阵乘 | 17,179,869,184 FLOPs | `2MNK` |
| M 尾块额外计算 | 1.5625% | 13 个 160 行面板覆盖 2080 行 |
| 算法最少读写 | 24 MiB | 输入和输出各一次 |
| 同时存活的整理空间 | 16 MiB | 两个密集 BF16 输入 |
| 整理阶段逻辑读写 | 32 MiB | 读原视图并写临时矩阵 |
| 两阶段合计逻辑读写 | 56 MiB | 整理 32 MiB 加矩阵乘 24 MiB |

分析器把双隔列路径放在 `both_step2` 字段下。以 [同卡实测标尺](../profiles/c500_bf16.json)计算，整理阶段的逻辑传输参考是 22.464 µs，矩阵乘的计算参考是 75.704 µs。`serialized_reference_us` 为 98.168 µs。该模型假设两段分别达到给定的持续速率，未计入缓存、隔列访问造成的物理流量变化、分配、提交和阶段间隙。56 MiB 不能当作实测 HBM 流量。连续输入的 90% 门槛只用于原连续任务。

## 哪些结果可以复核

- [历史 U6f](C500_DISPATCH.md) 使用 `pack_pair` 与厂商库乘。同一轮独立跟踪的 160 次完整跨度中位数为 156.5284 µs，整理和库乘各自中位数为 45.1400 和 110.5095 µs。每次跨度均按第二段结束减第一段开始计算，包含间隙。不同统计量的中位数不直接相加。
- [CPU 记录](../validation/c500_packed_panel.json)使用原 U6f 逻辑输入摘要。重建两个行距为 4099、起始列为 1 的视图，填充区使用独立哨兵。标量解释器执行生成的 `pack_pair`，核对 8,388,608 个 BF16 输入的读写覆盖和位模式。随后通过结构化面板模型计算，4,194,304 个输出与独立的逐 K FP32 累加、一次 BF16 舍入参考逐位相同。对照历史库输出有 3,048 个位模式不同，均在绝对和相对容差 0.02 内。该历史输出仅用于差异分析。
- `tools/verify.mjs` 现场运行 18 种边界布局和 6 个故障注入，检查空形状，逐一比对 7 个启用形状的原生面板源文件。主形状使用归档摘要核对输入、生成器、模型和参考结果。仓库不分发设备快照和本地可执行文件。

## 设备复验

生成 `node tools/build_mma_suite.mjs SUITE --pack` 后，先运行 `python tools/preflight_mma.py SUITE preflight.jsonl`。每个启用形状必须通过设备 ELF 检查，实际 512 线程的驻留数至少为 1。若要测主形状，请将该产物单独放在 `X/large_matmul` 下。对照 `C/large_matmul` 和基线运行器须来自同一已验证的 U6f 版本。

```sh
python tools/device_benchmark.py X --strided --snapshot-hashes --baseline-artifacts C --baseline-runtime C/moonmetax_runtime.py --output eager.json
python tools/device_benchmark.py X --strided --snapshot-hashes --baseline-artifacts C --baseline-runtime C/moonmetax_runtime.py --graphs --output graph.json
python tools/check_mma.py SUITE validation.jsonl
MCPTI_ENABLED=ON MACA_GRAPH_LAUNCH_MODE=1 python tools/profile_packed.py C/large_matmul --paired graph.json --label C --baseline-runtime C/moonmetax_runtime.py --output trace-C
MCPTI_ENABLED=ON MACA_GRAPH_LAUNCH_MODE=1 python tools/profile_packed.py X/large_matmul --paired graph.json --label X --output trace-X
```

普通调用和图重放分别以同输入执行 C/X/X/C。首次物化、图构建与两个计时窗口分列。首五取每腿算术均值，独立首二十取每腿中位数，再对同标签等权平均。普通调用两窗均需两条 X 腿快于 C 均值，且节省大于两标签中较大的腿间差。计时完成后检查独立 CPU 参考、三次稳定、输入与输出保护和别名拒绝。普通调用按实际路径逐次记录，图模式记录捕获时的路径。

额外采集使用 5 次准备、约 2 秒负载和 160 次重放，验证每次同一流和同一关联号的两段任务、实际几何、编译摘要、非重叠顺序和完整跨度。独立采集不能替代普通调用或图重放的配对结果。任何混合回退、缺失样本或不一致摘要均需保留并单独解释。
