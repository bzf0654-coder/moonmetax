# MoonMetaX Python runtime

为 MoonBit 编译器产物提供执行器、九齿前端子集和已有内核 provider。Python 3.10+，Apache-2.0。主仓库：[bzf0654-coder/moonmetax](https://github.com/bzf0654-coder/moonmetax)。

在主仓库目录安装：

```sh
python -m pip install --no-deps ./runtime
```

包不会自动安装通用 PyTorch 或 Triton：请先准备与目标 MACA 兼容的厂商版本，避免替换现有设备环境。已验证的版本、范围和局限见主仓库的 `docs/VALIDATION.md`。单独导入 `moonmetax_frontend` 和 `moonmetax_providers` 不需要 GPU；`moonmetax_runtime.Artifact` 需要兼容的 torch/triton 包。

```python
from moonmetax_providers import Providers
from moonmetax_runtime import Artifact

registry = Providers()
op = Artifact("generated/grouped")
# Inputs must follow the artifact's dtype, shape, stride and alias contracts.
```

运行器依赖主项目编译生成的 `kernel.py` 和 `manifest.json`，不内置模型、算子目录、SDK 或设备二进制。安装包不表示对任意厂商版本或 TileLang 内核的兼容保证。完整构建与设备复现步骤见主仓库 `docs/DEMO.md`。

显式选择 `maca_mma` 时，符合条件的 C500 产物还包含 `kernel.cpp`。请仅加载受信任的编译产物。运行器先检查两份源文件的摘要，再在临时目录里用 `/opt/maca/mxgpu_llvm/bin/mxcc` 编译。当前进程最多缓存 16 份编译结果。实际发射前检查设备、驻留、布局、地址跨度和对齐。编译器缺失或构建失败时会发出警告并使用生成的 Triton。摘要不符、合同错误和发射失败会报错。用 `op.last_route` 和 `op.resources()` 核对实际路径，详见 [C500 原生矩阵乘](../docs/C500_MMA.md)。

原生 C500 路径在加载临时库前用 `msgpack` 读取设备 ELF 中的 MACA 资源记录。可先执行 `python -c "import msgpack"` 检查，缺少时在 MACA 虚拟环境中安装 `msgpack`。包不会自动安装此依赖。无法核验设备对象或发现私有内存溢出时，原生路径停用并提示回退。普通 Triton、库路径和前端无此依赖。

在创建 `Artifact` 后调用 `op.panel_preflight()` 可读到编译器资源、主机库及设备代码摘要、真实驻留块数。没有可用原生对象时返回 `None`。驻留小于 1 时不会发射。此查询无需提供输入，也不会启动计算内核。程序实际执行后用 `op.resources()` 再核实最终路由。

实验选项 [`maca_pack_mma`](../docs/C500_PACKED_PANEL.md) 支持两路内层步长为 2 的 BF16 矩阵和连续输出。运行器在当前流上分配共 `2*(M+N)*K` 字节的临时矩阵，调用一次 `pack_pair`，再发射原生面板或调用库乘。图重放复用绑定的工作区，每次重读输入。查看 `op.last_route` 区分两种后端，`pack_submitted` 表示只确认完成了第一段的提交。提交原生面板后遇到异常会直接抛出。惰性取负视图请先调用 `resolve_neg()`。
