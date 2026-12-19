# 编译流程和扩展接口

```mermaid
flowchart LR
  A[算子 JSON 或九齿纯 SSA] --> B[MoonBit 类型与合同检查]
  B --> C[表达式和算子语义]
  C --> D[C550 分块与资源检查]
  D --> E[Triton 程序和调度 manifest]
  E --> F[MACA Triton 机器码]
  F --> G[当前 stream 的设备调用]
  H[已有九齿或 TileLang 内核] --> I[提供方合同]
  I --> G
```

`decode.mbt` 处理 JSON 版本、数据类型、表达式及提示；`schedule.mbt` 检查目标能力、候选 tile、共享存储估计和宽度；`emit.mbt` 把已验证语义写成可读的 Triton 程序；`reference.mbt` 在 CPU 中按数学定义求值。CLI 仅处理文件、进程及产物原子发布。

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
