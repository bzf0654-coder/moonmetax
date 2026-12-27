# 为变长分组算子选择分块

同一个分组 SwiGLU，为什么小分块能减少补齐，却可能读更多数据？这个 MoonBit 工具固定算子和偏移表，比较不同的 M、N、K 分块。它会列出资源不合格的方案，并导出能交给编译器的算子 JSON。

## 快速运行

[下载离线演示](https://raw.githubusercontent.com/bzf0654-coder/moonmetax/main/docs/demo.zip)，打开 `demo.html` 并选择「分块对比」。点选表格第一列的分块，查看与原始配置的差异。展开输入区可改形状、类型、偏移表和候选列表。按 Ctrl / ⌘ + Enter 重新计算。改动后上一次结果会清空，防止下载过时配置。

命令行只需要 MoonBit，首次解析 [0.3.0 发行库](https://mooncakes.io/docs/bzf0654-coder/moonmetax@0.3.0)时需要网络。从仓库根目录执行以下命令。

```sh
cd tools/playground
moon update
moon run cmd/tiles --target wasm-gc -- --example
moon run cmd/tiles --target wasm-gc -- --example --json > grouped-tiles.json
moon run cmd/tiles --target wasm-gc -- '{"operator":{"kind":"grouped_matmul","dtype":"f16","m":5,"n":3,"k":13,"groups":3,"scheduling":"persistent","device":{"name":"metax-c500","compute_units":2}},"offsets":[0,3,3,5],"offset_bytes":4,"tiles":[[16,32,16],[16,32,32]]}'
```

最后一行用一个有两个逻辑计算单元的示例目标，演示组长 3、0、2 的常驻调度，最小读写量为 332 字节。这里的设备能力由输入给出，不表示实机配置。引号写法适用于 Bash 和 PowerShell 7.3 以上。

## 默认示例的取舍

偏移为 `[0,0,46,92,137]`，N 为 73，K 为 47。第 0 组为空。两个 BF16 投影合计 **1,880,188** 有效矩阵 FLOPs，最少读写 **74,092 B**。原方案和所有候选的这两个数相同。

| 分块 | 补齐后矩阵 FLOPs | 逻辑张量读写 | 偏移表读取 | 有效任务 / 槽 | 每块共享内存估计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 × 64 × 32（原始） | 6,291,456 | 128,102 B | 1,152 B | 12 / 18 | 20 KiB |
| 16 × 32 × 16 | 2,654,208 | 182,152 B | 2,496 B | 27 / 39 | 5 KiB |
| 64 × 64 × 32 | 6,291,456 | 86,930 B | 896 B | 6 / 14 | 24 KiB |

第二行的补齐后计算量减少 57.81%，逻辑张量读写增加 42.19%。第三行减少重复读取，同时减少可并行的任务。这里只比较生成代码的结构。缓存、寄存器溢出、流水等待和实际并发都能改变最终表现。[C550 旧测量](ROOFLINE.md)仅适用于记录中的设备、来源和调用方式。

默认示例保留原分块和 7 个合法候选。128 × 128 × 64 超过共享内存估计上限，程序返回拒绝原因。16 × 32 × 128 与 16 × 32 × 64 都只需一个 K 轮次，前者有更多补齐计算和共享内存占用，其他比较项相同。勾选筛选框，前者会被隐藏，完整 JSON 仍保留它和支配它的方案。

## 输入、导出和错误

- `operator` 是[算子输入](SPECIFICATION.md)，支持 `grouped_matmul` 和 `grouped_swiglu`、F16 或 BF16、静态或常驻调度，目标为 C550 或 C500。原始分块由发行库按输入解析，候选只改变 `block_m`、`block_n`、`block_k`。
- `offsets` 必须有 `groups + 1` 个整数，从 0 单调不减至 M。相邻相等表示空组。`offset_bytes` 可取 4 或 8，默认 8。若 M 为 0，返回 `NoWork`、零读写量和空的筛选列表。
- `tiles` 可选，含 1 至 64 组正整数三元组。省略时 M 和 N 从 16、32、64、128 中取值，K 从 16、32、64 中取值，共 48 组。基准单列一次，按首次出现顺序去重。重复数、资源拒绝和接受列表均可核查。
- [输入处理](../tools/playground/tiles.mbt)拒绝重复键、未知字段、超过 32 层容器或 32,768 个 UTF-16 单元的输入。请求错误退出码为 1，参数用法错误为 2。若基准合法而某个候选不满足分块规则，其他候选继续比较，错误记录在 `rejected`。
- 页面可保存选中算子的 JSON。命令行完整报告中的 `candidates[i].operator` 也是可编译的配置。原始偏移和偏移元素宽度保存在完整报告中，运行时需要另传对应设备张量。下载的算子本身只携带编译字段。

例如，将页面导出的 `operator-16x32x16.json` 放到仓库根目录后，用以下命令生成源码与清单。此步骤另需 Node.js 24。

```sh
moon build --target js --release --deny-warn
node bin/moonmetax.mjs compile operator-16x32x16.json --out generated/selected
```

## 计算边界和验证

[结构计数](../tools/playground/planner/inventory.mbt)按 M、N、K 的顺序归属补齐开销。M 对每个非空组独立向上取整，N 和 K 在整行、整列分块下计算。三个增量加上有效矩阵 FLOPs 必须与发行库的 `tiled_flops` 一致。

输入 A 按列分块次数读取，权重 W 按各组行分块次数读取。SwiGLU 的两次投影共用同一块 A，分别读两套权重，输出只写一次。按[生成循环](../emit.mbt)，所有任务槽都遍历组表，每组读两个边界。对这部分单列 `2 × 组数 × 任务槽 × 偏移宽度`。读写统计忽略掩码外的元素，描述源代码级访问，不能由此推断实际 HBM 事务。

[筛选实现](../tools/playground/planner/compare.mbt)比较六个需要尽量小的量，即补齐后计算量、逻辑张量读写、任务槽、K 轮次、每块共享内存和累加元素数。若另一方案六项均不更高且至少一项更低，则记录一条可追查的 `dominated_by`。显式等价的两份指标都保留。筛选列表名为 `frontier`。它不能决定哪个方案在设备上最快。

[负载分析](../tools/playground/planner/balance.mbt)按逻辑程序分配有效输出元素。静态情况只扫描组长。常驻调度以步长等于逻辑程序数的方式领取后续任务。每行最后一个列块的归属周期为 `P / gcd(P, 列块数)`，行尾缺口通过循环区间差分计算，最后加回重复扣除的右下角。时间复杂度为每个方案 O(组数 + P)，额外空间为 O(P)，无需为全部任务分配数组。超出 65,536 个程序且需多轮的虚拟设备会跳过负载明细，仍返回其他计数。最大值与均值是**逻辑元素数**之比，不能代替 PMU 的逐核周期。

[独立枚举测试](../tools/playground/planner/balance_wbtest.mbt)使用发行库逐个读取任务，比对 720 种分布，另测超过 32 位面积的补齐网格。[导出测试](../tools/playground/tiles_wbtest.mbt)把默认搜索得到的所有合法分块重新编译，并用同一个小矩阵检查 BF16 数值参考。完整报告和编译器清单均标记 `device_validation: pending`，实际设备正确性和性能需要另测。
