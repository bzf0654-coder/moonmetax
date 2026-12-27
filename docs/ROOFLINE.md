# 在 CPU 上复算 C550 峰值距离

这份工具回答两个问题。一个算子完成了多少有效工作？同一台设备上，移除跨步、改变分块或改变发射方式，设备时间与完整调用各改善了多少？

记录来自 2026 年 12 月 10 日的 C550 25% 分片。重新运行只复算存档，**不会调用 GPU**。C500 整卡的原型另见[独立回放](ATTAINMENT.md)。

## 两种复现方式

**免安装**　[下载演示](https://raw.githubusercontent.com/bzf0654-coder/moonmetax/main/docs/demo.zip)，解压、打开 `demo.html`，进入「C550 峰值距离」。默认显示首二十的加法。切换到隔列输入可以看到有效带宽从 1489.45 降至 881.65 GB/s。展开记录查看逐次样本，点击「保存报告 JSON」导出全部样例。

**MoonBit 命令行**　在仓库根目录开始。安装 [MoonBit](https://www.moonbitlang.com/download/)，确认 `moonc >= 1.0.0-rc3`。首次获取依赖需要网络，缓存就绪后可断网复算。Wasm-GC 路径无需 Node.js、Python、MACA 或浏览器。

```sh
cd tools/playground
moon update
moon test --target wasm-gc --release --deny-warn
moon run cmd/roofline --target wasm-gc -- ../../validation
moon run cmd/roofline --target wasm-gc -- ../../validation --json > c550-report.json
```

默认输出 Markdown 表。JSON 包含两种窗口、标尺、有效工作、布局、原始正式计时的汇总、对照实验、计数器和功耗。输入错误返回退出码 1，并指出出错的文件或字段。参数错误返回 2。调用方应先检查退出码再使用文件。

## 从加法复算一行

1. 1,048,576 个 F32 元素，两次读和一次写。最少需要 12,582,912 字节，执行 1,048,576 次加法。
2. [带宽标定](../tools/playground/roofline/anchors.mbt)对读、写、拷贝各跑过四档。每档取 20 个设备任务时长的中位数。读包括校验和写回，拷贝计算读写两份。64 MiB 只作校准，256、512、1024 MiB 三档中取最高的档内有效速率。拷贝为 1496.90 GB/s。
3. 按 FP32 FMA 持续参照 29.76 TFLOP/s 计算，加法的计算参考时间约 0.0352 µs，访存参考时间约 8.4060 µs。两者取大得到 `T_roof`。使用十进制 GB/s 和 TFLOP/s，MiB 按 2²⁰ 字节。
4. 首二十连续与隔列的设备时间为 8.448 和 14.272 µs。分别用 `T_roof / Task Duration` 得到 99.50% 与 58.90%。带分析器的同步调用分别为 132.772 和 138.543 µs。设备时间比 1.689×，同步调用比 1.043×。与设备层相比，调用层的改善空间更小。

## 五份公开输入

| 文件 | 复核内容 |
| --- | --- |
| [c550_contracts.json](../validation/c550_contracts.json) | 13 份算子规格、目标和历史源码摘要。重新调用发行库检查形状、类型、调度和设备 |
| [eager_timings.json](../validation/eager_timings.json) | 12 个有工作样例的 1,200 次正式 PyTorch 与候选同步调用。普通矩阵乘的两份旧内核单列，不能归到新源码 |
| [peak_distance_c550.json](../validation/peak_distance_c550.json) | 第一轮组长、有效工作、交叉核对用的工作量和空调用中位数 |
| [peak_distance_c550_r2.json](../validation/peak_distance_c550_r2.json) | 第二轮持续任务、带宽、功耗、标定、双流区间与独立汇总值 |
| [c550_diagnostic_legs.json](../validation/c550_diagnostic_legs.json) | 1,200 次布局诊断、200 次 SwiGLU 对照、35 组相配的周期与任务时长、62 份原始字节计数，附来源文件 SHA-256 和列序 |

最后一份文件从历史记录抽取数值及合同，不包含设备账号、环境路径或二进制。每行布局计时依次为设备任务、同步调用、入队耗时（均为 µs）与寄存器数。功耗来自原始阶段汇总，空调用来自第一轮汇总。公开文件可以核对计算和多份记录间的一致性，不能凭这些摘要独立重建未公开的原始采集环境。

[命令入口](../tools/playground/cmd/roofline/main.mbt)与[浏览器入口](../tools/playground/diagnostic.mbt)调用同一个 [MoonBit 复算器](../tools/playground/roofline/audit.mbt)。[构建检查](../tools/playground/check.mjs)逐字段比对 Wasm-GC 与浏览器输出，另在内存副本中注入 22 种错误，覆盖遗漏记录、错序、旧源码被替换、丢失计数实例、换算系数错误、双流变单流和功耗计数错误。应用通过 Mooncakes 使用 [MoonMetaX 0.3.0](https://mooncakes.io/docs/bzf0654-coder/moonmetax@0.3.0)。只有命令行读取文件时使用 [moonbitlang/x 0.5.10](https://mooncakes.io/docs/moonbitlang/x@0.5.10) 的 `x/fs`，其模块声明为 Apache-2.0，浏览器不需要文件系统。

## 读懂结果

- **窗口**　每组比较保持 C/X/X/C 原顺序，首五取每腿全部五次的均值，首二十独立取每腿二十次的中位数，同标签两腿等权。正式 eager 中 C 是 PyTorch、X 是当时的候选。布局诊断中 C 是连续、X 是同值隔列。两批分开。全空样例为 `NoWork`，没有虚构的时间或比率。
- **有效工作**　[工作量](../tools/playground/roofline/work.mbt)按非空组累加矩阵投影 `2 × M_g × N × K`，SwiGLU 有两个投影。最小字节只计必要输入、有效权重、输出和一次完整偏移表。补齐比例单列。辅助 FP32、特殊函数和矩阵计算分列。计算时间取矩阵与 FP32 参考时间的较大值，未给特殊函数假定吞吐。
- **两套参照**　FP16 和 BF16 分别用原生 4096³、8192³ 持续执行的较高档内速率。FP16 为 241.63，BF16 为 241.40 TFLOP/s。拐点按相应运算路径的实测速率除以持续拷贝速率计算。标称数值来自第二轮存档注明的二手资料，未经分片和实际频率核准，只供对照。设备时间小于空调用中位数 74.57 µs 提示应检查主机发射成本。报告给出时间比，不把空调用从设备时间扣除，也不凭一个阈值断定瓶颈。
- **功耗**　31 个阶段共 376 次采样，功耗标志出现 95 次，热标志 0 次。原生 BF16 8192³ 的中位数为 1242.5 MHz、437.005 W / 450 W、58.875 °C。持续 2048³ 候选为 1371 MHz、236.75 W、52.625 °C。两者负载和频率不同。后者用时 179.456 µs，为原生持续参照的 39.66%，不足以从频率差直接推算理论峰值。
- **字节校准**　[原始实例核对](../tools/playground/roofline/sectors.mbt)先对照两组 `fb_subp*_read_sectors` 和 `fb_subp*_write_sectors`，每组四个实例。两组数值逐项相同。两组之和乘 4 复现 `dram_read_bytes` 和 `dram_write_bytes`。四档读写的拟合斜率倒数约 16 和 8，纯写有 64 字节截距。报告沿用原协议，读乘 16、写乘 8，单独核对 512 和 1024 MiB 拷贝。连续和隔列加法的请求等效量分别为逻辑字节的 1.012 和 3.008 倍。计数点与 L2、片外 HBM 的边界尚未核准。
- **周期校验**　逐条计算周期除以设备时间，再取中位数。七组对照只报告一个全局域实例，推算频率跨约 107 至 9872 MHz。不含 MMA 的任务也出现 Tensor 周期等于总周期。物理 HBM 字节、实际带宽、流水线利用率和逐核最大值与均值之比保留为 `null`。
- **分块与并发**　[SwiGLU 对照](../tools/playground/roofline/paired.mbt)中，只去空组的设备加速为 1.020×。改小分块后，寄存器从 210 降到 112，设备耗时从 13.120 降到 8.192 µs，完整调用加速为 1.032×。[双流时间线](../tools/playground/roofline/timeline.mbt)按区间重叠超过 0.01 µs 计数。首二十的两条双流腿合计 40 次，eager 重叠 0 次，单图内重叠 40 次。图内设备跨度从 42.662 降到 29.510 µs，完整调用加速为 1.013×。

更多背景见[原始双锚点报告](PEAK_DISTANCE_C550_R2.md)。历史成绩不能代替新生成代码的设备精度与性能验证。
