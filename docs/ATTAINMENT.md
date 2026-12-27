# 从逐次计时复核算力和带宽达成率

## 一条命令比较 177 个原型

在仓库根目录使用 MoonBit 和 Node.js 24。程序读取归档，不访问 GPU。

```sh
moon build --target js --release --deny-warn
node tools/attainment.mjs
node tools/attainment.mjs --all
```

第一份输出给出通过两档漂移检查的最快候选 AK8，并列出更快的 AK5 被拒绝的依据。加 `--all` 后，`records` 包含全部 177 个原型，顺序与设备归档一致。34 个先前停止的配置保留在原始文件的 `stopped` 中，未分配时间。记录对应整卡 C500、连续 BF16、2048³、固定输入和两端图重放。最新编译器生成的设备程序仍须另行复验。

| 原型 | 单任务中位数 µs | 首五同步 X µs | 首二十同步 X µs | 两档漂移判定 |
| --- | ---: | ---: | ---: | --- |
| AK8 | 87.6205 | 121.8577 | 120.1030 | 都通过 |
| AK5 | 87.4810 | 122.3522 | 121.84275 | 首五失败，排除 |

[设备微基准](../validation/c500_tasks.json)中，对齐 8192³ BF16 原生矩阵乘的 160 次任务中位数为 4845.056 µs。1024 MiB 连续拷贝的 40 次中位数为 1437.696 µs，读写合计 2 GiB。按有效工作量重算得 226.9348 TFLOP/s 和 1493.6980 GB/s，与[同机标尺](../profiles/c500_bf16.json)一致。它们是当时的实测参考值，不能外推到另一张卡、功耗态或 dtype。

- [MoonBit 核心](../attainment.mbt)对每个原型的 160 个[独立设备时间](../validation/c500_mma_tasks.json)取中位数。用 17,179,869,184 FLOPs 和 25,165,824 最小字节算出逻辑时间下界 75.704 µs。AK8 有效算力 196.0713 TFLOP/s，参考达成率 86.40%。达到 90% 需降至 84.1156 µs，差 3.505 µs。
- AK8 的最小字节除以任务时间为 287.214 GB/s，约占拷贝参考的 19.23%。这里没有统计缓存重读、跨步浪费或物理 HBM 事务。无法由此判断实际带宽、访存放大或硬件管线利用率。
- [计时复核](../timing.mbt)独立读取 17,700 次[同输入 C/X/X/C 调用](../validation/c500_mma_timings.json)。首五每腿取算术平均值，首二十每腿取中位数，两档独立。每档要求 X 两腿都快于 C 均值，且收益严格大于两标签各自前后腿差值的最大值。128 个候选两档通过，达到 90% 目标的通过者为 0。单独采集的设备时间和同步调用时间不能相减来声称精确的主机开销。
- [独立核算脚本](../tools/attainment.mjs)按 ID 合并两份输出，逐项用 Node 重算时间、算力、最小带宽和目标差距。完整的 `node tools/verify.mjs` 另查输入摘要、精度状态、原型源码、设备对象、原始窗口和已停止配置。详见[设备验证边界](C500_MMA.md)。

## 分析自己的数据

已有 `MatrixPlan` 时可直接调用 `plan.attainment`，参数见[库示例](../README.mbt.md)。此入口信任调用者提供的时间单位、测量范围和标尺。CLI 可以在现有分析配置中增加 `task_runs`。以下三项时间仅用于演示数据格式。

```json
{
  "bandwidth_gbs": 1493.698005698006,
  "matrix_tflops": 226.93476149212725,
  "task_runs": {
    "metric": "device_task_us",
    "kind": "matmul",
    "target": "metax-c500",
    "compute_units": 104,
    "dtype": "bf16",
    "shape": [2048, 2048, 2048],
    "target_fraction": 0.9,
    "samples_per_record": 3,
    "records": [{ "id": "trial", "task_us": [105, 96, 90] }]
  }
}
```

另存为 `trial.json` 后运行 `node bin/moonmetax.mjs analyze benchmarks/c500_mma.json trial.json`。在 `attainment.records.trial` 中应看到 `median_us = 96` 和 `meets_target = false`。未提供 `task_runs` 时只给出静态分析，不创建任何推测的成绩。

1. 每个 ID 必须非空且唯一，时间数组长度必须与声明一致。调用者应提供覆盖整个算子的独立单任务时长，单位为微秒。禁止取其中一个内核代表双阶段整理或把首二十截成首五。分析器会拒绝 `maca_pack_mma` 的单任务归因和带主机时间标签的记录。
2. 验证设备名、计算单元数、dtype、算子类型与 M/N/K。分组矩阵乘还须在分析配置和 `task_runs` 中同时提供相同的 `offsets` 与 `offset_bytes`。按真实非空组计算矩阵工作，排除补齐计算。
3. 正有限样本先复制再排序，奇数取中位数，偶数取中间两项的均值。空工作、空序列、无效数值和不在 (0,1] 的目标会报错。单组复杂度为 O(n log n)，额外存储 O(n)。不会更改原始顺序。
4. `roof_fraction` 为计算与访存下界的较大者除以任务中位数。目标时间为下界除以 `target_fraction`，`required_reduction_us` 最小为零。超过实测参考时保留原比值并将 `above_reference` 标为真，应复核设备状态、计时范围和工作量。达标字段只比较时间，不代表精度、同源性或配对检查已通过。
