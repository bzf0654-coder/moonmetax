# MoonMetaX 0.3.0 十二月验收对照

按主办方十二月验收通知，初审通过后无需另交表格。验收以 **2026 年 12 月 31 日 23:59** 的 GitHub 仓库快照为准，安排在 2027 年 1 月第一周。以下为项目自查和复现说明。 参见[赛事官网](https://moonbitlang.github.io/Hackathon2026/)和[章程第 5.1 节](https://bxup9uklfcb.feishu.cn/wiki/Dx4Bwd6D1i3GfHkajQCcF7SznEd#doxcnhJF38hpDWBd4wNdweX6J5b)。

最低要求为 `moonc 1.0.0-rc3`。运行 `moon version --all` 查看编译器，或用 [版本检查](../tools/check-moonc.mjs)执行 `node tools/check-moonc.mjs`。CI 在任务通知中保留实际编译器版本和提交 SHA。

相对 [0.2.0 版本](https://github.com/bzf0654-coder/moonmetax/tree/v0.2.0)，本次新增 C500 目标、隔列输入的合并整理、原生 BF16 面板和三页调度。分析器可直接使用设备任务计算有效达成率。范围和证据按以下三个阶段分开。

- [C500 编译目标与隔列路径](https://github.com/bzf0654-coder/moonmetax/compare/cadb94a...2b50220)包含真实步长、输入整理空间、强基线和逐次测量记录。
- [原生面板和调度](https://github.com/bzf0654-coder/moonmetax/compare/2b50220...19888e7)包含设备对象检查、数值参考和故障注入。旧原型与当前生成路径分别标注验证状态。
- [达成率计算](https://github.com/bzf0654-coder/moonmetax/commit/2cb2cfe)和[独立安装验证](https://github.com/bzf0654-coder/moonmetax/commit/2de315d)供使用者在无 GPU 主机复算和测试。

## 参赛与贡献归属

本项目由一人参赛。[bzf0654-coder](https://github.com/bzf0654-coder) 是参赛、仓库管理与 Mooncakes 发布账号，[fbzqqqq](https://github.com/fbzqqqq) 是同一参赛者用于 Git 提交的账号。两者属于同一人，提交历史保留原作者记录。第三方软件和参考实现见[来源说明](../THIRD_PARTY.md)。

## 评审入口

```sh
git clone https://github.com/bzf0654-coder/moonmetax.git
cd moonmetax
moon run examples/demo --target wasm-gc
node tools/verify.mjs
pwsh -NoProfile -File tools/verify-core.ps1
node tools/attainment.mjs
node tools/consumer.mjs --registry
```

首个演示只需要 MoonBit，完整检查另需 Node.js 24 与 Python 3.10+。独立打包检查的外层使用 PowerShell 7.3+，也可按照[纯 MoonBit 入口](ARCHITECTURE.md#独立运行-moonbit-核心)直接运行解压后的库。最后一条从 Mooncakes 安装固定版本，需要网络。Windows 机器可在 `verify.mjs` 后加 `--python` 和解释器路径。[详细演示和输出](DEMO.md)

## 浏览器演示

[直接下载离线演示](https://raw.githubusercontent.com/bzf0654-coder/moonmetax/main/docs/demo.zip)，解压后打开 `demo.html`。[从源码构建](PLAYGROUND.md)可逐文件核对 Mooncakes 0.3.0，在 `.moonmetax/review` 生成独立页面。

1. 比较分组 GEMM 与分组 SwiGLU。选择任务 11 可以看到 13 × 9 的尾块。把偏移表切为错序，检查拒绝原因。下方独立小样例可直接改变输入，观察 CPU 数值参考的两行输出。
2. 为 C500 生成 2048³ 的 BF16 矩阵乘。切换双页和三页调度，查看 MACA 和 Triton 源码。把 N 改为 2050 检查回退，切到 C550 检查目标拒绝。资源估计只说明调度差别。
3. 用原始计时复算 177 个历史原型，分别查看 AK8 和首五漂移失败的 AK5。可展开每个原型的 160 个设备任务及 100 次同步调用。页面不会产生新的设备成绩。
4. 在「自定义编译」中载入九齿单块 SSA，修改乘加常量并检查参考值。未定义的操作数会定位到对应指令。也可以直接输入算子 JSON 并下载生成的文件。[输入约定](PLAYGROUND.md#输入约定)
5. 进入「C550 峰值距离」复算[13 个历史样例](ROOFLINE.md)。两套参照与两个计时窗口可切换。查看空组、隔列输入和双流时间线。命令行在 `tools/playground` 下执行 `moon update` 和 `moon run cmd/roofline --target wasm-gc -- ../../validation`。
6. 点击「[分块对比](GROUPED_TILES.md)」修改输入、切换常驻调度，再导出选中的分块配置。检查表中所有候选使用相同逻辑数据。只有通过资源检查的分块才进入对比。

[MoonBit 入口](../tools/playground/bridge.mbt)使用发行库的 `process`、`reference`、编译与回放接口。[构建脚本](../tools/playground/build.mjs)核对 27 个发行文件，运行[编译后测试](../tools/playground/check.mjs)，再内嵌脚本与历史数据。两平台工作流检查计算入口和脚本语法，随各自的 `cpu-review-*` 产物提供页面和 `browser-build.json`。

## 九项交付

| 章程检查项 | 可复核证据 |
| --- | --- |
| 1. MoonBit 主实现 | [语义](../types.mbt)、[解码](../decode.mbt)、[调度](../schedule.mbt)、[生成](../emit.mbt)、[CPU 参考](../reference.mbt)、[矩阵分析](../matrix.mbt)、[原生面板](../panel.mbt)、[计时回放](../timing.mbt)、[达成率](../attainment.mbt)和[历史诊断](../tools/playground/roofline/audit.mbt)均为 MoonBit。单独安装库可运行编译和分析，Python 脚本承担 GPU 运行、基线及采集 |
| 2. 公开 GitHub 及真实历史 | [公开仓库](https://github.com/bzf0654-coder/moonmetax) 与 [提交时间线](https://github.com/bzf0654-coder/moonmetax/commits/main/)。本期实质更新列于 [CHANGELOG](../CHANGELOG.md) |
| 3. 结构和核心功能 | [架构](ARCHITECTURE.md) 与 [合同](SPECIFICATION.md) 覆盖表达式、转置、归约、RMSNorm、普通与分组矩阵乘、分组 SwiGLU、资源限制和已有内核接入 |
| 4. README 和复现 | [仓库入口](../README.md) 说明用途、安装、构建、示例、产物格式及设备环境。[库说明](../README.mbt.md) 提供可在下游模块运行的代码 |
| 5. 持续集成 | [Ubuntu 和 Windows](../.github/workflows/ci.yml) 执行检查、构建、测试、独立安装、演示及归档核对。Ubuntu 另跑 native。[macOS](../.github/workflows/portable.yml) 执行 Wasm-GC 检查、优化构建、测试、README 示例、C550 复算和分块对比。以[同一提交的公开任务](https://github.com/bzf0654-coder/moonmetax/actions)为准 |
| 6. 可运行示例 | [独立 MoonBit 演示](../examples/demo/main.mbt) 在 main 分支直接执行，另有 [13 份输入](../examples)。库文档的归约、变长分组、三页调度和目标差距四个示例由下游项目直接执行 |
| 7. 核心路径测试 | [原有语义](../compiler_wbtest.mbt)、[数值和错误](../numerical_wbtest.mbt)、[调度覆盖](../dispatch_test.mbt)、[时间统计](../timing_test.mbt)、[设备样本](../attainment_test.mbt)、[CLI 与适配器](../tests)。包括拒绝错误合同、尾块、空组、常驻多轮、缓存冲突和损坏计时文件 |
| 8. Mooncakes 发布 | [bzf0654-coder/moonmetax 0.3.0](https://mooncakes.io/docs/bzf0654-coder/moonmetax) 和 [Git 标签](https://github.com/bzf0654-coder/moonmetax/tree/v0.3.0)。用 `moon view bzf0654-coder/moonmetax` 查看版本，再运行上面的 `--registry` 核对下游安装 |
| 9. 开源与第三方来源 | [Apache-2.0](../LICENSE) 和 [第三方使用范围](../THIRD_PARTY.md)。发布包只含 MoonBit 实现、命令入口、接口、测试、说明与许可文件 |

## 编译器与设备工具

仓库还包含大量 Python 设备采集、执行和对照脚本。GitHub 的仓库语言标签不能说明哪个语言完成编译。检查 [Mooncakes 成品](https://mooncakes.io/docs/bzf0654-coder/moonmetax@0.3.0)可直接验证核心的依赖和能力。解压后所有可执行源码均为 MoonBit。[独立复核](../tools/verify-core.ps1)使用新的空缓存目录，仅保留 MoonBit 工具目录，检查两种 Wasm 后端、三页调度、Triton 回退和拒绝错卡配置。此项不加载 Python、Node.js、设备 SDK 或 GPU。

## 0.3.0 本地复核

在 Windows、MoonBit `0.1.20261218`、Node.js 24、Python 3.12 下执行一键检查。0.3.0 发行库每个后端有 47 项 MoonBit 测试。main 另含 4 项[逐次计时回放测试](../tests/replay/replay_test.mbt)，共 51 项。另有 4 个独立下游用例、14 项 CLI 和 42 项 Python 测试。下游检查比对 27 个库文件。[独立应用](PLAYGROUND.md)的 48 项测试包含 10 项输入、编译与 CPU 参考测试、22 项[性能数据复算测试](ROOFLINE.md)和 16 项[分块与负载测试](GROUPED_TILES.md)。构建另对整份存档做 22 项故障注入。该应用与测试不计入发行库。

每次 CPU 工作流使用[摘要脚本](../tools/ci-summary.mjs)从当次日志提取各后端通过数、源码核验数、设备归档范围、日志报告、ZIP 和内容摘要。点击任务中的 `MoonMetaX CPU review` 通知可查看。

核对跨系统打包时，请同时保留 `zip` 和 `contentSha256`。前者对应整个 ZIP 文件。后者使用下游安装后的原始字节，按 ASCII 相对路径升序排列 `[路径, SHA-256 小写十六进制]` 二元组数组，对无空白 JSON 的 UTF-8 编码求 SHA-256。路径统一为正斜线。比较前会拒绝额外、缺失或重复的 ZIP 文件，并逐字节核对源码。这样可以区分归档容器差异和真正的代码变化。

- C550 分片的 13 个输入通过历史源码和调度比对，复算 2,500 次历史调用。 独立布局诊断的 1,200 次调用只用于连续与隔列的同值对照，未计入原成绩。
- C500 整卡的 5 份配对归档保留 22,900 次调用。原生面板部分包含 17,700 次配对调用与 28,320 个独立任务。通过两档漂移检查的最快原型是 [AK8](ATTAINMENT.md)，86.40% 的分母为同卡 8192³ BF16 实测值。
- [三页调度](C500_MMA.md#三页调度)共覆盖 28 条生成路线，[双阶段组合](C500_PACKED_PANEL.md)覆盖 18 种 CPU 布局和 6 个故障反例。两者均待设备复验。

## 0.2.0 历史发布核验

[当时的公开 CI](https://github.com/bzf0654-coder/moonmetax/actions/runs/50484779065)与下面的记录只对应 0.2.0。

- 从公开仓库重新克隆 `716f3e234f4f3a4d17975f21468216c3a352b7fe`，本地 Windows 全量 CPU 检查及发布预检通过。发布 ZIP 共 22 个文件，SHA-256 为 `4b34cfe8d2b435a17a9df39cbfa9ab74782f5078fe07270d68c377358a164d67`。重新打包时跨系统换行可能影响 ZIP 摘要。
- Mooncakes 返回发布成功，时间为北京时间 2026-12-19 20:02:27。通过 `moon view bzf0654-coder/moonmetax` 核对版本。独立项目使用 `moon add bzf0654-coder/moonmetax@0.2.0` 下载，JS、Wasm、Wasm-GC 各通过 2 项文档示例。安装首次受本地 Git 代理失效影响，单次直连重试通过。
- 28 项 MoonBit 测试在 JS、Wasm、Wasm-GC 各通过一遍。Linux CI 另通过 native 测试。本地 Windows 缺少 MSVC 驱动，未运行 Windows native。CLI 7 项和 Python 6 项通过。
- 13 份示例的当前内核文本 SHA、输入规格和关键调度参数与历史 C550 最终正确性检查对应。4 份归档共复算 2,500 个调用样本，两个计时指标分别核对。历史 eager 中两个普通矩阵算子的旧内核已单列。[证据和限制](EVIDENCE.md)

## 三个场景的验证范围

1. 算子作者可从 [均方归约](../examples/mean_square.json) 生成带尾块掩码的代码，在下游项目核对 CPU 结果 3 和 6。独立演示展示两次投影舍入与空组跳过。
2. 算子库维护者可通过 [provider](../runtime/moonmetax_providers.py) 在执行前拒绝不支持的 dtype 或布局。[九齿加法](../validation/ninetoothed_provider.json) 曾在 C550 上执行。TileLang 仅验证适配合同，未验证真机。
3. 性能工程师可按 [分组输入](../profiles/grouped.json) 检查 12 个有效 tile、6 个无归属槽、940,094 有效 FLOPs 和 53,506 最小字节。再按 [计时回放](DEMO.md) 核对历史首五与独立首二十，保留退化项。

## 仍需区分的结论

仓库保留十二月 C500 历史实测，发行包只含库和必要说明、测试与许可。最终的 CPU 检查未新增设备运行。[C550 分片上的大 GEMM](PEAK_DISTANCE_C550_R2.md) 为同卡 BF16 参照的 39.66%。90% 持续参照、95% 强基线和 1,124 项兼容性复验属于[工程目标](ROADMAP.md)，尚未整体达到。Python 设备工具占仓库较多字节，编译器的独立 MoonBit 实现可由下游测试直接检查。

初审文稿保留当时版本和 AI 辅助说明。原表单对申报书有独立的作者要求，现有草稿不满足该项。历史草稿不能替代实际提交记录，终审结论以主办方为准。[历史材料状态](SUBMISSION.md)
