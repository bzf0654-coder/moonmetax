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
