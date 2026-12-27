# 在浏览器里编译一个算子

[下载离线演示](https://raw.githubusercontent.com/bzf0654-coder/moonmetax/main/docs/demo.zip)，解压并打开 `demo.html`。使用近期版本的浏览器，页面可在断网状态运行。它使用 [MoonMetaX 0.3.0](https://mooncakes.io/docs/bzf0654-coder/moonmetax@0.3.0) 生成设备源码、计算 CPU 参考值，并能回放仓库里的历史记录。

## 从输入到结果

1. 打开「自定义编译」，保留默认的九齿 SSA 示例。输入是两个 2 × 3 张量和常数 0.5。先计算逐元素乘积，再加偏置。输出为 `[6.5,10.5,12.5,12.5,10.5,6.5]`。
2. 将常数改成 1，按 Ctrl / ⌘ + Enter。结果应为 `[7,11,13,13,11,7]`。切换到算子 JSON，可以看到同一条表达式树。Triton 源码将乘加放在一个逐元素内核中。
3. 把第三条指令的操作数 `product` 改成未定义的名字。错误指向 `operations[2].operands[0]`。修复并重新编译后才可保存新结果。
4. 载入 C500 矩阵乘，查看 MACA C++ 与 Triton 回退。保存按钮只下载当前文件。要在设备上执行，请按[运行说明](../README.md#在-c550-执行)使用完整产物和适配器，并单独验证目标卡与实现。

## 分块与负载

「分块对比」固定算子和偏移表，比较候选分块的计算量和逻辑读写。点击第一列选择方案。保存选中算子后，可在「自定义编译」中作为算子 JSON 调用相同的编译器。切到「多轮常驻」可观察逻辑程序分配。参见[输入、公式和完整示例](GROUPED_TILES.md)。

## 复算与诊断

在「C550 峰值距离」选择加法、分组算子或空输入。分别切换本机实测与标称对照，再切换首五和首二十。展开原始记录可查看各腿，页面底部列出分块和流间并发的独立对照。点击「保存报告 JSON」导出 13 个样例和校准结果。参见[五份输入和计算过程](ROOFLINE.md)。

「C500 实测回放」另按整卡标尺复算 177 个原型。切到 AK5 查看首五漂移失败，再选 AK8 核对保留依据。两张卡的数据分开处理。

## 输入约定

- **算子 JSON** 遵循 [v1 规范](SPECIFICATION.md)和[结构定义](../schema/operator.schema.json)。[编辑器](../tools/playground/operator.mbt)会拒绝算子、设备和表达式中的未知字段，避免拼写错误触发默认值。资源、类型和具体调度由库检查。
- **九齿 SSA** 采用[受限的可移植 JSON 表示](../tools/playground/ninetoothed.mbt)。顶层提供 `m`、`n`、`dtype: "f32"`、1 至 2 个输入、1 个输出和 1 个块。张量形状写成十进制字符串数组，如 `["2","3"]` 或 `["6"]`。常数使用空形状。只接收 `arith.constant`、`arith.add` 和 `arith.mul`，允许标量常数与张量运算。定义必须先于使用，输出必须是已定义的张量。最多 64 条指令，展开后最多 16 层运算和 255 个节点。
- [完整示例](../tools/playground/sample.mbt)描述本项目的互操作子集。浏览器不会加载九齿、TileLang 或执行输入中的 Python。带访存、控制流或自定义调度的现有内核可按[适配器说明](../runtime/README.md)单独接入。
- 输入上限为 32,768 个 UTF-16 单元和 32 层 JSON 容器。重复键会报错。命令行可用 `operator JSON` 或 `ssa JSON`。结果包含 `operator`、`artifact` 和 `preview`。
- [CPU 预览](../tools/playground/inspect.mbt)只为 1 至 64 个元素的 F32 逐元素、转置、行归约和 RMSNorm 示例生成参考数组。其他情况返回 `preview: null`。新代码一律保留 `device_validation: pending`。[回放页](ATTAINMENT.md)只使用已保存的历史数据。

## 命令行复现

在已克隆的仓库根目录开始。需要 [MoonBit](https://www.moonbitlang.com/download/) 且 `moonc >= 1.0.0-rc3`。首次解析 Mooncakes 依赖需要网络。

```sh
cd tools/playground
moon update
moon test --target wasm-gc --release --deny-warn
moon run cmd/tiles --target wasm-gc -- --example
moon run cmd/roofline --target wasm-gc -- ../../validation
moon run cmd/inspect --target wasm-gc -- --example
moon run cmd/inspect --target wasm-gc -- operator '{"kind":"row_reduce","m":2,"n":3,"dtype":"f32","reduction":"mean","expression":{"op":"square","arg":{"op":"x"}}}'
```

默认样例使用上述乘加表达式。最后一条命令计算行均方，预览结果约为 `[4.666667,25.666667]`。 示例中的单引号适用于 Bash 和 PowerShell 7.3 以上。退出码 0 表示结果可用，1 表示输入错误，2 表示命令参数不符合用法。调用方需要检查退出码。敏感输入不要放进命令历史。

## 构建和核验下载包

回到仓库根目录。构建需要 Node.js 24 与 MoonBit。最后一条验证命令需要 PowerShell 7.3 以上。

```sh
cd ../..
node tools/playground/build.mjs
pwsh -NoProfile -File tools/playground/archive.ps1
```

[构建脚本](../tools/playground/build.mjs)比对 27 个已安装文件与当前仓库中的原始字节，执行应用的 Wasm-GC 和 JS 优化测试，并对照命令行与浏览器计算入口的输出。可打开 `.moonmetax/review/demo.html` 查看本机构建。依赖已缓存时可加 `--cached` 跳过索引刷新。

[仓库下载包](demo.zip)仅含页面和 `browser-build.json`。许可和来源放在页面底部。报告中的 `release_commit` 对应固定库标签。`source_sha256` 覆盖应用源文件、接口、测试、构建脚本和模板，按相对路径排序，对统一为 LF 的文件计算 SHA-256，再对紧凑的 `[路径, 摘要]` 数组计算 SHA-256。另有示例结果、输入、编译引擎和页面的独立摘要。

[归档检查](../tools/playground/archive.ps1)检查归档结构与内含页面、引擎、输入的摘要，对照本机构建的依赖、源文件、输入、示例结果和检查项。不同系统的编译产物可能有字节差异。维护者更新示例后可在完成上述构建后用 `pwsh -NoProfile -File tools/playground/archive.ps1 -Create` 重新生成下载包。
