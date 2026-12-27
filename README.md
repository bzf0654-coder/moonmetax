# MoonMetaX

MoonMetaX 是用 MoonBit 实现的张量算子编译器。输入算子语义及形状描述，编译器检查类型和资源，生成面向沐曦 C550 或 C500 的 Triton 程序及可解释的调度。C500 连续 BF16 矩阵乘还可以生成原生 MACA C++。Python 执行器在当前 stream 上执行设备代码。

**[下载离线演示](https://raw.githubusercontent.com/bzf0654-coder/moonmetax/main/docs/demo.zip)**　解压后打开 `demo.html`，无需安装工具或登录 GitHub。在「自定义编译」中，把九齿单块 SSA 示例的常数从 0.5 改成 1，检查逐元素乘加的输出和生成源码。也可切换分组调度、查看尾块、复算历史计时。[输入格式与命令行用法](docs/PLAYGROUND.md)

[验收清单](docs/ACCEPTANCE.md) · [三分钟演示](docs/DEMO.md) · [Mooncakes 0.3.0](https://mooncakes.io/docs/bzf0654-coder/moonmetax@0.3.0) · [编译器 CI](https://github.com/bzf0654-coder/moonmetax/actions/workflows/ci.yml) · [macOS 示例](https://github.com/bzf0654-coder/moonmetax/actions/workflows/portable.yml) · [实测达成率复算](docs/ATTAINMENT.md)

## 快速体验

安装 [MoonBit](https://www.moonbitlang.com/download/) 并用 `moon version --all` 确认 `moonc >= 1.0.0-rc3`。以下分组 SwiGLU 示例只用 MoonBit 即可在 CPU 上运行。

```sh
git clone https://github.com/bzf0654-coder/moonmetax.git
cd moonmetax
moon run examples/demo --target wasm-gc
```

程序跳过中间空组，输出 `active_groups=2`、`active_tiles=2`、`last_group=2`，CPU 参考值为 `[0.73046875,-0.5390625]`。生成的 Triton 含有矩阵乘，设备状态保持 `pending`。

在自己的 MoonBit 模块内安装库，按 [库用法](README.mbt.md) 添加 `@mx` 导入，即可从 MoonBit 调用编译、参考求值和调度分析。

```sh
moon add bzf0654-coder/moonmetax@0.3.0
```

**独立核心测试**　在当前仓库或 0.3.0 发布包的根目录运行 `moon test --target wasm,wasm-gc --deny-warn`。编译、调度、CPU 参考和计时回放均由 MoonBit 实现。[编译器模块和各语言分工](docs/ARCHITECTURE.md#独立运行-moonbit-核心)

## 算子支持与验证范围

当前版本实现了逐元素表达式、转置、行归约、RMSNorm、FP16/BF16 GEMM、变长分组 GEMM 和分组 SwiGLU。支持掩码尾块、实际输入步长、独立输出存储及动态分组偏移。常驻分组版本以 grid-stride 分配工作；原子领取任务的早期版本存在设备异常，已在验证报告保留。

在整卡 C500 上，[2048³ BF16 连续矩阵乘原型 AK8](docs/C500_MMA.md)的独立设备任务中位数为 **87.6205 µs，196.07 TFLOP/s**，达到同卡 8192³ 实测标尺的 **86.40%**。90% 目标仍差 3.505 µs。默认的 `paired` 生成入口已通过源码、编译、驻留和 CPU 检查，设备复验待完成。可选的 [XOR 布局](docs/C500_MMA.md#两种-a-面板布局)已通过 CPU 数值和共享地址检查，尚无设备成绩。

[双输入隔列打包后调用原生库](docs/C500_DISPATCH.md)相对同输入 PyTorch 的首二十加速比为 **普通调用 1.20×，图重放 1.47×**。该路径显式启用，需要 16 MiB 整理空间。也可选[零整理空间的单内核实现](docs/C500_LAYOUT.md)。0.3.0 继续默认生成 C550 程序。使用 C500 时显式传入 `"device": {"name": "metax-c500"}`。

实验选项 [`maca_pack_mma`](docs/C500_PACKED_PANEL.md) 让双隔列输入在同一条流上先整理，再使用编译器生成的矩阵乘面板。已在 CPU 上核对 2048³ 快照和 18 种边界布局，尚无这条组合路径的设备成绩。

连续输入还可试用[三页调度](docs/C500_MMA.md#三页调度)。在 2048³ 上，每块共享内存从 64 KiB 降到 60 KiB，块内发布屏障从 32 次减至 21 次。两种预取时点均通过 CPU 模型检查，实际设备耗时待测。

## 为分组算子选择分块

在离线演示中打开「分块对比」或运行以下命令。默认示例用三组非空输入比较 SwiGLU 的补齐开销、逻辑访存和程序负载。可将合法配置导出到编译器。[分块对比与示例结果](docs/GROUPED_TILES.md)

```sh
cd tools/playground
moon update
moon run cmd/tiles --target wasm-gc -- --example
cd ../..
```

## 用 MoonBit 复算 C550 的 13 个样例

从仓库根目录执行。首次下载依赖需要网络。复算只用 CPU，无需 Python、Node.js 或 GPU。

```sh
cd tools/playground
moon update
moon run cmd/roofline --target wasm-gc -- ../../validation
cd ../..
```

在 C550 25% 分片的历史诊断中，连续加法达到同机持续拷贝参照的 99.50%，同值隔列输入为 58.90%。这两个比例用最小逻辑字节和设备任务时间计算。[逐项计算与限制](docs/ROOFLINE.md)说明如何追溯原始记录、核对双流重叠和区分真实计时与请求量标定。完整 JSON 可在命令最后的 `../../validation` 后加 `--json` 导出。

## 复核 C500 设备记录

安装 Node.js 24 后，可直接读取仓库里的逐次记录。另加 `--all` 查看每个候选的首五、首二十和独立任务统计。

```sh
moon build --target js --release --deny-warn
node tools/attainment.mjs
```

[复算说明](docs/ATTAINMENT.md)包含同机 8192³ BF16 和 1024 MiB 拷贝标尺。177 个原型中 128 个通过两档漂移检查，AK8 是其中设备时间最短的一个。AK5 的任务时间更短，首五漂移检查失败。这里的 86.40% 仅适用于 AK8 的历史设备任务。

## 本地构建

需要 MoonBit 和 Node.js。开发环境验证版本为 MoonBit `0.1.20261218`、Node.js 24。编译器库没有第三方 Mooncakes 依赖。

完整的无 GPU 验收检查另需 Python 3.10+，仅使用标准库。

```sh
node tools/verify.mjs
```

该命令测试 JS、Wasm 和 Wasm-GC 三个目标，运行独立下游项目，核对 13 个示例的设备记录，复算 C550 的 2,500 次和 C500 的 22,900 次完整调用。其中原生 MMA 记录包含 17,700 次配对调用与 28,320 个独立设备事件。工具还会检查[历史快照补证](docs/C500_DISPATCH.md#历史输出摘要更正)，重新生成 11 个形状及 CPU 模型源码。Python 不在 PATH 时使用 `--python /path/to/python`。详细步骤见 [复现演示](docs/DEMO.md)。

```sh
moon test --target js
moon build --target js --release
node bin/moonmetax.mjs compile examples/grouped.json --out generated/grouped
node bin/moonmetax.mjs explain examples/grouped.json
node bin/moonmetax.mjs analyze examples/grouped.json profiles/grouped.json
node bin/moonmetax.mjs replay validation/eager_timings.json
node --test tests/cli.test.mjs
python -m unittest discover -s tests -p 'test_*.py'
```

产物目录包含 `kernel.py` 和 `manifest.json`。manifest 给出输入合同、分块、估计片上存储、编译器和源码 SHA-256、实际生成类型及待验证状态。并发相同构建通过原子目录发布合并；指定目录已有不同产物时返回错误。GPU 数值验证独立生成报告，编译成功的产物保持 `device_validation=pending`。

manifest 同时给出矩阵运算量、逻辑读写字节范围和输出大小。MoonBit 的 `lower_bound_us` 接受调用者提供的同卡持续带宽与吞吐标尺，计算乐观时间下界。缓存重读、入队、同步和非线性指令的成本另行实测；硬件利用率在取得匹配标尺前保持为空。

`analyze` 根据实际偏移表计算活跃 tile、最小字节和补齐成本，还能按编号查看分组、行列区间和逻辑程序归属。`replay` 分开核验事件区间和同步调用，发现缺样、顺序错误、摘要与逐次计时不符或精度检查失败时返回非零退出码。[输入与计算口径](docs/SPECIFICATION.md)

## 在 C550 执行

本轮已验证环境为 C550 25% 分片、可用显存 15,584 MiB、MACA 3.10.2.6、PyTorch `2.10.0+metax3.10.2.6`、Triton 3.6。执行器使用环境中已经安装的 MACA PyTorch 和 Triton。将本地生成目录、`runtime/` 和 `tools/` 一起复制到设备目录。

也可用 `python -m pip install --no-deps ./runtime` 安装 Python 接口；该包不会拉取通用 GPU 依赖或替换厂商版本，详见 [runtime 安装说明](runtime/README.md)。

```python
import sys
sys.path.insert(0, "runtime")
import torch
from moonmetax_runtime import Artifact

op = Artifact("generated/grouped")
a = torch.randn(137, 47, device="cuda", dtype=torch.bfloat16)
w = torch.randn(4, 73, 47, device="cuda", dtype=torch.bfloat16)
offsets = torch.tensor([0, 0, 65, 66, 137], device="cuda", dtype=torch.int64)
out = op.launch(a, w, offsets)
```

公开入口逐次验证形状、dtype、设备、步长、输出存储独立性和分组偏移。偏移值检查包含设备到主机传输；使用已验证偏移的调用者可显式传入 `validate_offsets=False`，性能报告会标注 prepared_offsets 入口。输出可由调用者提供，允许通过非重叠步长证明的视图。

v0.1 的地址范围合同要求从张量首地址起的最大元素偏移不超过 2³¹−1，执行器按真实 stride 检查。矩阵索引利用该范围证明使用 32 位算术。资源超出当前能力的输入返回带原因的错误。

显式 `op.capture(a, w, offsets)` 返回固定地址、形状和布局的 graph 执行计划。每次调用都重放真实计算并更新计划的输出；需要保留旧结果时调用者复制输出。输入值和合法偏移可原地更新，独立并发调用分别准备计划。缓存保存代码与计划，计算结果由每次执行产生。

## 定义和扩展算子

`examples/mean_square.json` 展示如何把平方表达式接到行均值归约。它复用同一个代码生成路径。编译期表达式目前支持 `x`、`y`、数值常量、`add`、`mul`、`square` 和 `silu`。输入转换为 FP32 计算，最后转换为声明的输出类型。

输入字段、默认值和适用算子见 [输入规范](docs/SPECIFICATION.md)，编辑器可使用 [JSON Schema](schema/operator.schema.json)。结构校验后仍需通过 MoonBit 的实际语义与资源检查。

```json
{
  "schema_version": 1,
  "kind": "row_reduce",
  "dtype": "f32",
  "m": 259,
  "n": 73,
  "reduction": "mean",
  "expression": {"op": "square", "arg": {"op": "x"}}
}
```

NineToothed 的纯 f32 SSA 表达式子集通过 `moonmetax_frontend.from_ninetoothed` 导入，包含静态形状检查以及带操作位置的拒绝原因。已有完整内核通过 `moonmetax_providers.Providers` 注册，声明来源、dtype、布局、别名、stream 和工作区；九齿及 TileLang 的调用入口均可由提供方保留。TileLang 需要在设备中另行准备兼容环境，本轮设备未安装该包。[架构与扩展接口](docs/ARCHITECTURE.md)

## 设备验收和性能

```sh
node tools/build_examples.mjs generated/examples
python tools/device_validate.py generated/examples --output results/validation.json
python tools/device_benchmark.py generated/examples --output results/eager.json
node tools/build_examples.mjs generated/throughput benchmarks/c550
python tools/device_benchmark.py generated/throughput --graphs --output results/graph.json
```

运行 GPU 任务时用 `bash tools/run_device.sh` 的独立工作目录和设备锁。多工作目录共享同一设备时设置同一个 `MOONMETAX_DEVICE_LOCK`。时间按 C/X/X/C 保留全部首五和独立首二十样本，图捕获及首次物化另记。事件区间包含潜在入队空隙；带宽和矩阵持续峰值尚待校准时，报告中的硬件利用率为空。Python 基线、原生库、九齿以及 TileLang 的版本和入口各自具名。[冻结性能输入](benchmarks/PROTOCOL.md) · [设备验证记录](docs/VALIDATION.md)

早期 C550 25% 分片上的 13 个样例通过设备正确性检查，包括连续和隔列跨步、每输入 3 次输出稳定、输入保护、空组、偏移变化、双 stream 与多轮常驻任务。首次 eager 性能中，部分分组和融合算子比本轮逐组 PyTorch 更快，普通单次调用存在回退。大规模 BF16 GEMM 仍落后于同卡原生对照，90% 硬件标尺和 95% 强基线的项目目标尚待完成。1,124 项旧目录的全面复验、mcBLAS Group GEMM 和 TileLang 真机对照列在后续里程碑。

追加硬件诊断已取得约1.49TB/s持续copy、256TFLOP/s持续BF16矩阵参照及代表样例原生Task时间；限频标志和PMU计数有效性仍有缺口，未宣称接近硬件峰值。[峰值距离与工具核验](docs/PEAK_DISTANCE_C550.md)

C550 分片第二轮完成 Task 双锚点和正常 TDP 态核验。同窗口稳态原生BF16约241.40TFLOP/s，当前大GEMM约95.73TFLOP/s；写字节8倍差已定位兼容公式，读量在四档控制下作16倍请求等效标定。单graph双分支实测获得1.446×设备span加速，完整入口开销仍需改善。[第二轮实测与校准](docs/PEAK_DISTANCE_C550_R2.md)

## 开源和参赛

本项目由一人参赛。[bzf0654-coder](https://github.com/bzf0654-coder) 是参赛、仓库管理与 Mooncakes 发布账号，[fbzqqqq](https://github.com/fbzqqqq) 是同一参赛者用于 Git 提交的账号。两者属于同一人，提交历史保留原作者记录。

Apache-2.0。编译器核心、合法性检查、分块和 Triton 代码生成由 MoonBit 实现。[0.3.0 标签](https://github.com/bzf0654-coder/moonmetax/tree/v0.3.0) 对应 Mooncakes 0.3.0。开发取舍、第三方依赖和验收证据分别见 [参赛说明](docs/COMPETITION.md)、[来源清单](THIRD_PARTY.md) 和 [验收清单](docs/ACCEPTANCE.md)。
