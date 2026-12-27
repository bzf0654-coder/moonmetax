# 编译流程和扩展接口

```mermaid
flowchart LR
  A[算子 JSON 或九齿纯 SSA] --> B[MoonBit 类型与合同检查]
  B --> C[表达式和算子语义]
  C --> D[C550 / C500 分块与资源检查]
  D --> E[Triton 程序和调度 manifest]
  D --> J[C500 BF16 原生面板与布局]
  J --> K[MACA C++ 编译与驻留检查]
  K --> G
  E --> F[MACA Triton 机器码]
  F --> G[当前 stream 的设备调用]
  H[已有九齿或 TileLang 内核] --> I[提供方合同]
  I --> G
```

`decode.mbt` 处理 JSON 版本、数据类型、表达式及提示；`schedule.mbt` 检查目标能力、候选 tile、共享存储估计和宽度；`emit.mbt` 把已验证语义写成可读的 Triton 程序；`reference.mbt` 在 CPU 中按数学定义求值。CLI 仅处理文件、进程及产物原子发布。

## 独立运行 MoonBit 核心

在[发布包页面](https://mooncakes.io/docs/bzf0654-coder/moonmetax@0.3.0)下载 ZIP 并解压。在包含 `moon.mod` 的目录运行以下命令，使用官方 MoonBit 工具链即可。Bash 和 PowerShell 7.3+ 均支持这里的 JSON 引号。

```sh
moon check --target all --deny-warn
moon test --target wasm,wasm-gc --deny-warn
moon build --target wasm-gc --release --deny-warn
moon run cmd/main --target wasm-gc -- --analyze '{"kind":"matmul","m":2048,"n":2048,"k":2048,"device":{"name":"metax-c500"},"implementation":"maca_mma","panel_pipeline":"triple"}' '{"bandwidth_gbs":1500,"matrix_tflops":220}'
```

0.3.0 在每个 Wasm 后端有 47 个测试。最后一个命令中，两个参考速率仅用于演示。应得到 104 个有效块、每块 61,440 字节共享内存和 21 次发布屏障。去掉 `--analyze` 与最后一份速率 JSON，即可在 `native_source` 和 `source` 中分别查看原生源码和生成的回退。编译状态保留 `device_validation=pending`。

| 所在位置 | 职责 | 独立库是否需要 |
| --- | --- | --- |
| 根目录的 MoonBit 包与 [cmd/main](../cmd/main/main.mbt) | 算子语义、调度、代码生成、数学参考、分组分析、计时与目标差距，命令行入口读取字符串并输出 JSON | 是，仅导入 MoonBit 标准库 |
| [bin](../bin/moonmetax.mjs) 和 [复核工具](../tools/verify.mjs) | Node.js 负责目录、缓存、内容摘要和跨工具测试 | 否 |
| [runtime](../runtime) 与 [设备实验工具](../tools) | Python 负责调用厂商后端、张量和 stream 互操作、对照和采集 | 否，实际 GPU 运行另行部署 |

从源码仓库还可以运行 `pwsh -NoProfile -File tools/verify-core.ps1`。脚本在独立目录解压当前 ZIP，逐文件与仓库核对。它将子进程 PATH 限为工具链目录，使用新的空 MoonBit 缓存，拒绝环境中可直接调用的 Python、Node 与 Git，再运行构建、测试、源码生成、调度和错误目标检查。脚本只负责调用和比对结果。也可以用 `-Package` 指定下载的同版本 ZIP。

## 使用发行库开发下游工具

[独立应用](../tools/playground/moon.mod)直接从 Mooncakes 解析依赖。[九齿 SSA 前端](../tools/playground/ninetoothed.mbt)将受限的单块映射转换为表达式树。[分块对比](GROUPED_TILES.md)使用 `matrix_plan` 检查每个候选，计算按组补齐、逻辑读写和程序负载。使用者可以把入选配置交给 `compile` 生成源码。[C550 复算器](ROOFLINE.md)调用 `workload`、`replay` 和 `summarize_legs`，在 CPU 上交叉核对历史计数与双流区间。浏览器只提供输入、呈现和下载，以上核心计算均用 MoonBit 实现。

## 扩展算子

逐元素和归约接受表达式树，新公式可在已有原语中组合。转置和矩阵乘是独立的循环结构。当前属于可运行的算子编译器第一版，后续以结构化循环、索引和分段域扩展现有类型；新增原语须同时交付合法性规则、CPU 参考和后端测试。

分组矩阵乘按各组 `offsets[e+1]-offsets[e]` 计算 tile 数。普通网格每个程序只处理一个逻辑任务，常驻网格按 `program_id + iteration * num_programs` 处理独立任务。每次调用重新从设备读取偏移。任务上界按总行数和组数估算，尾部没有归属组的任务不会写输出。该上界和遍历组的成本都会进入实测。

生成器的共享存储数值是编译前估计。实际寄存器、spill、共享存储以及是否命中矩阵指令由厂商编译器产物核验。当前能力描述集中在 `Device`，新增硬件后端需要提供自己的资源检查、代码生成和真机证据。

外部内核可以按下面的合同接入。

```python
from moonmetax_providers import Providers

providers = Providers()
providers.register(
    "my_tilelang_kernel",
    {"source": "tilelang", "dtype": ["bf16"],
     "layouts": ["contiguous"], "alias": "independent_output",
     "stream": "current", "workspace": "per_call"},
    lambda spec: existing_tilelang_factory(spec),
)
execute, contract = providers.prepare("my_tilelang_kernel", specification, layout="contiguous")
result = execute(x, weight)
```

提供方需检查自己的支持范围。注册记录不会赋予未经验证的 GPU 能力。独立数值测试既对生成核运行，也对接入核运行；覆盖表逐项写明执行来源。

注册时要求独立输出、当前 stream 及明确的工作区策略。准备阶段以 `bf16` 与 `contiguous` 为缺省声明，拒绝冲突的布局及未支持的 dtype 或布局。工厂收到带这两个字段的独立副本。真实张量的 stride、输出别名、并发安全与数值结果仍需由提供方在执行时验证。旧的 f32 算子须显式传入 `{"dtype":"f32"}`。

图捕获返回的执行计划持有输入、权重、偏移和输出的强引用。释放计划前，请勿更换这些张量的存储。CPU 对象存活测试只能验证引用和重放调用次数，实际流行为需在 MACA 上检查。
