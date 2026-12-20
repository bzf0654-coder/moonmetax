# C500 矩阵乘的普通调用优化

本文记录双输入隔列实验及当时的连续输入基线。后续连续 BF16 矩阵乘的原生代码生成和独立设备数据见 [C500 原生矩阵乘](C500_MMA.md)。

**双输入隔列时，新执行器将普通调用首二十从旧版的 240.66 µs 降至 204.52 µs，耗时减少 15.02%。** 设备计算和整理内核不变。这次主要缩短了每次提交工作前的准备时间。

2026-12-20，整卡 MetaX C500，104 MP，warp 64，MACA 3.5.3.20，PyTorch 2.8.0+metax3.5.3.9，Triton 3.0.0。两份 BF16 输入均由种子 20261210 生成。物理形状 2048×4099，从索引 1 起每隔一列取一个元素，逻辑矩阵均为 2048×2048，输出连续。以下结论限于此设备、输入与执行方式。

## 同输入完整调用

每行独立配对。C/X/X/C 不额外预热。首五每条腿取全部五次均值，独立首二十每条腿取中位数，再按标签等权合并。每窗均要求两条 X 腿分别快于 C 均值，且节省时间大于 C 和 X 各自两腿差的最大值。单位为 µs。首二十加速比取 C/X。

| 对照 C 与新执行器 X | 首五 C → X | 首五节省 / 波动 | 首二十 C → X | 首二十节省 / 波动 | 加速比 |
|---|---:|---:|---:|---:|---:|
| 旧执行器 K1，普通 | 270.83 → 212.02 | 58.81 / 55.94 | 240.66 → 204.52 | 36.14 / 0.99 | 1.177× |
| PyTorch @，普通 | 259.33 → 216.03 | 43.30 / 22.13 | 246.90 → 205.65 | 41.25 / 1.63 | 1.201× |
| PyTorch @，图 | 276.50 → 197.76 | 78.74 / 20.25 | 284.10 → 192.84 | 91.27 / 0.37 | 1.473× |

三行均过门。对 K1 的首五余量只有 2.86 µs。没有做新旧执行器的图重放直接配对。对 PyTorch 的首次物化按 C、X 顺序分别为普通 911.98、534.31 ms，图 908.67、534.54 ms，双方捕获准备合计 89.68 ms。首次开销受初始化顺序和编译缓存影响，不能按窗口加速比外推。

[完整计时](../validation/c500_optimization_timings.json)保留 18 组、1,800 个样本及四个无计时的停止记录。U1 仅复用编译入口，U2 简化跨度与连续性检查，U3 合并。U4 在 U3 基础上改为两个直接分配，U5f 优化自分配输出的检查。五者均未通过首五。U4 首五节省 62.9693 µs，波动 62.9750 µs，按未舍入值判为失败。U6f 同时采用直接分配与新输出检查。各组的节省时间不能相加。

## 执行器行为

显式编译 [maca_pack_mm](../benchmarks/c500/large_matmul_packed.json)。双输入内维步长均为 2 时，执行器每次重新分配两个紧密排列的工作矩阵，合计 16 MiB。一次整理和一次库矩阵乘在当前流上依序执行。图重放重新执行这两个步骤。逻辑工作区不含输出、分配器保留空间或库内部工作区。

[执行器](../runtime/moonmetax_runtime.py)只在 Triton 3.0.0 且支持直接发射时保留最近一次编译入口。复用前比较设备、形状、行跨度、块大小、warp 数与四个指针的 16 字节对齐余数。发射时重新传入当前张量，按调用取当前流。签名变化重新走正常 Triton 调用。自分配路径限于普通、无梯度、无额外偏移的张量，检查输入形状、类型、地址跨度和设备。用户指定输出仍走完整别名与步长检查。单边隔列和跨步输出沿用生成内核。

[设备验证](../validation/c500_optimization_tasks.json)覆盖原 13 个示例、主测矩阵、129×73×47 和空输出。各做连续与隔列三次稳定性及独立 CPU 参考验证，检查输入和输出保护。两种非空打包形状各补测两次单边隔列、两次图内数据更新和六次跨地址、对齐、行距及双流调用。双流只验正确性。

## 设备时间与算力目标

[独立设备记录](../validation/c500_optimization_tasks.json)每组准备五次、持续加载约两秒，再采 160 次。下表的设备跨度为逐次从第一个内核开始到最后一个内核结束的时间中位数，包含间隙。各阶段单独取中位数。

| 隔列路径 | 整理 µs | GEMM µs | 设备跨度 µs |
|---|---:|---:|---:|
| K1 | 45.07 | 110.48 | 156.41 |
| U6f | 45.14 | 110.51 | 156.53 |
| 整理时转置 B | 122.29 | 99.93 | 223.08 |
| 整理时转置 A | 135.26 | 101.54 | 237.69 |
| 整理块扩大四倍 | 77.78 | 110.46 | 189.16 |

新旧打包版本的设备跨度接近，U6f 为 109.76 有效 TFLOP/s。转置 B 虽加快库乘法，整理成本却上升约 77 µs。未据耗时推算物理 HBM 放大倍数。

**连续输入仍未达到 90% 目标。** 七个原生 MMA 变体中，最快的设备任务为 181.31 µs。保留的库路径 N1 为 111.07 µs，按 2MNK 折算 154.68 TFLOP/s，占[同卡 8192³ BF16 标尺](../profiles/c500_bf16.json) 226.93 TFLOP/s 的 68.16%。达到 90% 需降到 84.12 µs，仍需减少 26.95 µs。

## 历史输出摘要更正

早期实验脚本将最后一条 C 腿的输出同时记作 C 和 X，影响原三份 C500 记录中带快照的 23 组及本轮 D1f、D2f。原始计时和独立 CPU 精度检查保留。请使用[补证文件](../validation/c500_snapshot_corrections.json)按 checks 中的 artifact 和 control 查询 confirmations 对应的 output。补证来自相同输入和冻结版本的独立无计时重放，无法恢复原计时当时未保留的 X 缓冲区。

25 组中 N1、K1、D1f、D2f 的 X 摘要有变化。库输出与生成输出在连续及隔列场景分别有 837 和 844 个 BF16 元素的位模式不同，分母均为 4,194,304，最大绝对差均为 1。双方分别通过 CPU FP32 计算再转 BF16 的参考检查，绝对与相对容差均为 0.02。不能据此声称逐位相同。

## 复核

离线复算全部样本并核对补证。第一条命令需要已构建的 JS 目标。

```sh
node bin/moonmetax.mjs replay validation/c500_optimization_timings.json
node tools/verify.mjs
```

按[编译与设备部署步骤](C500_LAYOUT.md#复现)生成 packed 目录。在 MACA 主机上使用新结果路径。可选的 `--snapshot-hashes` 在计时后分别对 C 和 X 的逻辑字节求摘要，发现输出地址相同会报错。

```sh
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
python tools/device_benchmark.py generated/c500/packed --strided --snapshot-hashes --output results/u6-eager.json
python tools/device_benchmark.py generated/c500/packed --strided --graphs --snapshot-hashes --output results/u6-graph.json
python tools/device_validate.py generated/c500/packed --output results/u6-check.json
```

复现普通调用的新旧执行器配对时，双方使用同一份生成产物。以下命令从本地历史提交提取 K1 执行器。仅对可信的 Python 文件使用 `--baseline-runtime`。该选项只替换 C 的执行器，结果中保留两份运行时的 SHA-256。

```sh
mkdir -p .moonmetax
git show 523f8e8:runtime/moonmetax_runtime.py > .moonmetax/k1_runtime.py
python tools/device_benchmark.py generated/c500/packed --strided --snapshot-hashes \
  --baseline-artifacts generated/c500/packed --baseline-runtime .moonmetax/k1_runtime.py \
  --output results/u6-vs-k1.json
```
