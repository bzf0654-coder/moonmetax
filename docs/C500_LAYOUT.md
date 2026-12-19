# C500 双输入隔列矩阵乘

本文保留第一版 K1 的实验结果。当前执行器 U6f 已通过普通调用和图重放的双窗检查，详见[普通调用优化与历史输出摘要更正](C500_DISPATCH.md)。

2026-12-20，整卡 C500，104 MP，warp 64，MACA 3.5.3.20，PyTorch 2.8.0+metax3.5.3.9，Triton 3.0.0。**在 2048³ BF16 的双输入隔列场景，合并整理后的图重放比 PyTorch 快 1.46 倍**。普通调用的首五未超过波动。两条新路径均需显式选择。

| 选择 | 编译器和执行器的行为 | 显式整理空间 |
|---|---|---:|
| [单内核](../benchmarks/c500/large_matmul_transposed_loads.json) `scheduling=step2` | 两个内维步长都为 2 时交换加载坐标，片内转回后做 FP32 累加。仅当 M、N、K 均整除对应块才移除输入掩码。其余步长沿用常规读取 | 0 |
| [两阶段](../benchmarks/c500/large_matmul_packed.json) `implementation=maca_pack_mm` | 一个 Triton 网格分别整理 A、B，再在当前流执行 MACA `torch.mm`。输入内容每次重读 | BF16 为 `2 × (M × K + K × N)` 字节 |

单内核在 M 和 N 均不小于 512 时默认 128×128×32、8 warp、2 级，显式提示优先。两阶段要求输出连续且张量均无需梯度，优先处理已连续的双输入，直接调库。其余双隔列输入走整理，混合步长、跨步输出或带梯度标记的张量回退到生成实现。空输出不发射。运行时只支持前向。两阶段的 `schedule` 和 `task_bound` 描述回退，`pack.workspace_bytes` 只计整理缓冲，不含输出、图内存池或库内部工作区。查看 `artifact.last_route` 及 `artifact.resources()` 可区分实际路径。库二进制摘要留空，`pack_binary_sha256` 只标识整理内核。

## K1 历史同输入结果

每个输入的物理形状为 2048×4099，取第 1 列起、步长 2 的 2048 列，输出连续，随机种子 20261210。C/X/X/C 每条腿首五全部取均值，独立首二十取中位数，同标签等权合并。图准备和首次物化单列，窗口零额外预热。表内单位为同步完整调用 µs，各行独立配对。

| 对照 C → 候选 X | 首五 C → X | 首二十 C → X | 首二十 C/X | 双窗判定 |
|---|---:|---:|---:|---|
| [原 S2](../benchmarks/c500/large_matmul_step2.json) → 单内核，图 | 4578.51 → 495.84 | 4566.26 → 494.64 | 9.23× | 通过 |
| S2 → 两阶段，图 | 4583.91 → 196.20 | 4566.90 → 194.58 | 23.47× | 通过 |
| 单内核 P3fix → 两阶段，图 | 491.84 → 199.99 | 495.43 → 194.22 | 2.55× | 通过 |
| PyTorch @ → 单内核，图 | 291.05 → 497.23 | 284.67 → 495.45 | 0.575× | 慢于对照 |
| PyTorch @ → 两阶段，图 | 290.61 → 198.52 | 284.49 → 194.67 | 1.461× | 通过 |
| PyTorch @ → 两阶段，普通调用 | 257.01 → 254.66 | 249.11 → 240.42 | 1.036× | 首五未过 |

每窗要求两条 X 腿分别快于 C 均值，且节省时间大于 C 和 X 各自两腿差的最大值。普通调用两窗 C/X 均超过 0.95，但首五节省 2.36 µs，小于 22.85 µs 的腿间波动。图对 PyTorch 的首五及首二十分别节省 92.08、89.82 µs，超过 4.55、2.56 µs 的对应波动。两阶段对单核的首次物化按 C、X 顺序为 627.11、1075.41 ms，图准备共 90.52 ms。捕获时分配整理缓冲，重放保留地址并重新执行整理和矩阵乘。普通调用每次申请缓冲。短任务需要另计初始化。

[逐次记录](../validation/c500_layout_timings.json)含 19 组、1,900 个完整调用，包括所有较慢的候选。P3 的连写布尔表达式在 Triton 3.0 下编译停止，无计时。P3fix 只修正括号，最终单内核与其源码和设备二进制摘要一致。P4 首五两条 X 腿相差 958.35 µs，未剔除。连续及隔列各做三次稳定性和输入、输出保护检查。独立参考在 CPU 上执行 FP32 后转 BF16，绝对和相对容差均为 0.02。另验 129×73×47、空输出、单边跨步和图绑定输入更新。

## 距离实测算力上限

[独立设备记录](../validation/c500_layout_tasks.json)每项准备 5 次，持续加载约 2 秒后采 160 次。逐次取首个内核开始到最后一个内核结束的跨度，包含设备间隙。表中各阶段为独立中位数。采样阶段核心 1125 MHz，热点最高 52°C，功率上限 350 W，未见功耗或过温限制标志。8192³ 复核为 226.87 TFLOP/s，继续使用[事前标尺](../profiles/c500_bf16.json) 226.93 TFLOP/s。

| 场景 | 各阶段中位数 µs | 设备跨度 µs | 有效 TFLOP/s | 标尺占比 |
|---|---|---:|---:|---:|
| 连续库 | GEMM 110.75 | 110.75 | 155.13 | 68.36% |
| 隔列单内核 | 生成 428.48 | 428.48 | 40.10 | 17.67% |
| 隔列两阶段 | 整理 45.12、GEMM 110.56 | 156.55 | 109.74 | 48.36% |
| 隔列 PyTorch | 复制 49.30、48.61，GEMM 110.78 | 210.10 | 81.77 | 36.03% |

两阶段缩短了整理过程。GEMM 仍占整个跨度约 71%。连续规则矩阵达到 90% 需要不超过 84.116 µs，当前仍需缩短 26.63 µs。诊断中显式转置 B 后 GEMM 降至 99.97 µs，计入转置后完整跨度升至 128.38 µs，未采用。这里的有效算力按原始 2MNK 计算，未推断物理 HBM 流量。以上性能结论限于该机器、输入及入口。

## 复现

在仓库根目录编译。将产物、`tools` 和 `runtime` 放在 MACA 主机相同相对位置。原机绑定 CPU 32–63，跨机需按实际拓扑调整。每条命令使用新的结果路径。

```sh
moon build --target js --release
node bin/moonmetax.mjs compile benchmarks/c500/large_matmul_step2.json --out generated/c500/s2/large_matmul
node bin/moonmetax.mjs compile benchmarks/c500/large_matmul_transposed_loads.json --out generated/c500/single/large_matmul
node bin/moonmetax.mjs compile benchmarks/c500/large_matmul_packed.json --out generated/c500/packed/large_matmul
node bin/moonmetax.mjs replay validation/c500_layout_timings.json
```

```sh
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
for x in single packed; do
  python tools/device_validate.py generated/c500/$x --output results/$x-check.json
  python tools/device_benchmark.py generated/c500/$x --strided --graphs --output results/$x-torch.json
  python tools/device_benchmark.py generated/c500/$x --strided --graphs --baseline-artifacts generated/c500/s2 --output results/$x-s2.json
done
python tools/device_benchmark.py generated/c500/packed --strided --output results/packed-eager.json
python tools/device_benchmark.py generated/c500/packed --strided --graphs --baseline-artifacts generated/c500/single --output results/packed-single.json
MCPTI_ENABLED=ON MACA_GRAPH_LAUNCH_MODE=1 python tools/device_layout_spans.py --artifacts generated/c500 --output results/spans
```

原 P3fix 配对冻结了父版执行器。复现命令用当前执行器加载两份产物。已有五份原生 trace 时，可在无 GPU 环境执行 `python tools/device_layout_spans.py --traces results/spans --output results/replay`。
