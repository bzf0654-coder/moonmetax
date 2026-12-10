# 初审复现与演示

## 无 GPU 检查

准备 [MoonBit 官方工具链](https://www.moonbitlang.com/download/)、Node.js 24 和 Python 3.10+。本地验证版本为 MoonBit `0.1.20261104` / moonc `v0.10.20+65efd5b93`、Node.js 24、Python 3.12。CI 在 Ubuntu 和 Windows 安装官方当前工具链，运行同一检查并单独保留日志；还检查 schema 与运行器安装包。不同版本的实际支持以成功运行的日志为准。

在仓库根目录执行：

```sh
node tools/verify.mjs
```

Windows 若 `python` 不在 PATH，指定已安装解释器：

```powershell
node tools/verify.mjs --python 'C:/path/to/python.exe'
```

该命令检查格式、MoonBit 类型、13 项语义/代码生成测试、release 构建、3 项 CLI 测试、3 项 Python 适配测试，编译全部 13 个示例并校验产物 SHA，最后做 Python 语法检查。只用 Python 标准库，不会导入 GPU 依赖、连接设备或重跑性能实验。每次使用新产物目录，日志在忽略的 `.moonmetax/review/run-*/` 中。

预期结尾：

```text
PASS 13 generated artifacts with matching source hashes
CPU review passed. GPU execution and performance require separate device validation.
```

## 三分钟讲解顺序

1. **输入与扩展**：打开 `examples/mean_square.json`。`square(x)` 与 `mean` 组合成新算子，不新增专用代码生成分支。独立数学参考测试包含非整块、常量 padding 和空组。
2. **合同与调度**：运行下面的 `explain`，查看真实宽度 73 与归约块宽 128、掩码原因、FP32 累积及地址范围合同。
3. **产物可审阅**：执行 `compile`，查看 Triton 文本、manifest 及 SHA。输出状态仍为 `pending`，必须另做 GPU 检查才能声明设备通过。
4. **已有算子复用**：展示 `runtime/moonmetax_providers.py` 与对应测试；九齿真实加法接入和 TileLang 待验状态分别说明。
5. **性能证据**：展示 [C550 第二轮](PEAK_DISTANCE_C550_R2.md)。说明有效带宽、同态原生算力锚点及当前 GEMM 的差距，避免用单个融合加速比代表全部算子。

```sh
moon build --target js --release
node bin/moonmetax.mjs explain examples/mean_square.json
node bin/moonmetax.mjs compile examples/mean_square.json --out generated/demo-mean-square
```

`explain` 的稳定字段包括 `kind=row_reduce`、`dtype=f32`、`schedule.block_n=128`、`contract.accumulation=fp32`、`contract.requires_y=false`。生成器 SHA 随真实构建变化，不要求复制某个旧 SHA。

CLI 也提供 `--help` 和 `--version`，不要求先构建设备代码。`--out` 只用于 `compile`；拼错参数、缺失目录和多余参数均返回非零状态及 JSON 错误，不静默忽略。

批量示例工具默认从脚本所在仓库读取 `examples/`，可从其他目录调用。显式输入/输出路径相对调用目录解析；空输入目录会返回错误，避免“零个示例”被当作检查通过。

## C550 设备复现（单独进行）

需要兼容 MACA 的 PyTorch 和 Triton；本轮实测版本见 [VALIDATION](VALIDATION.md)。编译示例后，先检查设备和空闲状态，再运行：

```sh
node tools/build_examples.mjs generated/device-review
bash tools/run_device.sh generated/device-review review-unique-id
```

重复时用新的 run ID，不覆盖失败或旧数据。同一设备的所有工作目录设置同一个 `MOONMETAX_DEVICE_LOCK` 路径。纯 CPU 初审不执行此节。完整原始 trace 未随仓库分发，现有公开数据及证据边界见 [EVIDENCE](EVIDENCE.md)。
