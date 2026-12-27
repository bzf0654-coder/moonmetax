# 验收复现与演示

在公开仓库的 `main` 分支运行 `moon run examples/demo --target wasm-gc` 即可完成第一轮演示。示例只依赖 MoonBit，展示变长分组 SwiGLU 的编译、跳过空组、任务归属和 BF16 数值参考。只想在自己的项目使用库时，直接按 [Mooncakes 用法](../README.mbt.md) 安装。

在[离线演示](PLAYGROUND.md)中，还能[比较分块](GROUPED_TILES.md)、生成设备代码、修改九齿 SSA 输入和[复算 C550 的实测标尺](ROOFLINE.md)。浏览器演示使用同一个 Mooncakes 版本，包含在仓库中独立开发的下游工具。

## 无 GPU 检查

准备 [MoonBit 官方工具链](https://www.moonbitlang.com/download/)、Node.js 24 和 Python 3.10+。本地验证版本为 MoonBit `0.1.20261218` / moonc `v1.0.0-rc3+59b6157b9`、Node.js 24、Python 3.12。CI 在 Ubuntu 和 Windows 安装官方当前工具链，运行同一检查并单独保留日志；还检查 schema 与运行器安装包。不同版本的实际支持以成功运行的日志为准。

在仓库根目录执行：

```sh
node tools/verify.mjs
```

Windows 若 `python` 不在 PATH，指定已安装解释器：

```powershell
node tools/verify.mjs --python 'C:/path/to/python.exe'
```

该命令执行格式与类型检查，分别在 JS、Wasm 和 Wasm-GC 上运行 51 项 MoonBit 测试及 release 构建。发行包保留 47 项，主分支多 4 项历史回放测试。随后检查独立演示、发布包、4 个下游用例、14 项 CLI 和 42 项 Python 测试、13 个示例的 C550 源码及调度参数、9 份配对计时档案、独立设备记录和 Python 语法。无需 GPU 依赖。日志保存在 `.moonmetax/review/run-*/`。Linux CI 另测 native。Windows 本地 native 需要 MSVC 或兼容的编译和链接环境。

成功时日志包含以下行。

```text
PASS 13 generated artifacts with matching source hashes
PASS historical C550 contracts and 2500 archived timing samples
CPU review passed. GPU execution and performance require separate device validation.
```

## 三分钟讲解顺序

1. **输入与扩展**：打开 `examples/mean_square.json`。`square(x)` 与 `mean` 组合成新算子，不新增专用代码生成分支。独立数学参考测试包含非整块、常量 padding 和空组。
2. **合同与调度**：运行下面的 `explain`，查看真实宽度 73 与归约块宽 128、掩码原因、FP32 累积及地址范围合同。
3. **产物可审阅**：执行 `compile`，查看 Triton 文本、manifest 及 SHA。输出状态仍为 `pending`，必须另做 GPU 检查才能声明设备通过。
4. **已有算子复用**：展示 `runtime/moonmetax_providers.py` 与对应测试；九齿真实加法接入和 TileLang 待验状态分别说明。
5. **性能证据** 运行[达成率复算](ATTAINMENT.md)，比较 AK8 和 AK5 的首五漂移、首二十和单任务时间。另看 [C550 分片](PEAK_DISTANCE_C550_R2.md)上的证据，分别说明两台设备的标尺。

```sh
moon build --target js --release
node bin/moonmetax.mjs explain examples/mean_square.json
node bin/moonmetax.mjs compile examples/mean_square.json --out generated/demo-mean-square
node bin/moonmetax.mjs analyze examples/grouped.json profiles/grouped.json
node bin/moonmetax.mjs replay validation/eager_timings.json
node tools/attainment.mjs
```

分组示例给出 3 个非空组、12 个有效 tile、6 个空槽。任务 11 对应组 3 的行区间 [124,137) 和列区间 [64,73)。计时回放应返回 `measured=12`、`samples=1200`，另有一项空输入。详见 [证据边界](EVIDENCE.md)。

如需独立验证已发布版本，可联网执行 `node tools/consumer.mjs --registry`。脚本在系统临时目录创建独立模块，执行固定版本的 `moon add` 后核对 27 个文件并运行库文档中的四个示例。默认一键检查使用实际打包的 ZIP，因此本地开发时无需先发布。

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
