# MoonBit 黑客松交付说明

**2026-12-19 验收更新**　[九项验收对照](ACCEPTANCE.md) 记录 0.2.0 的源码、测试、独立安装和发布证据。[Mooncakes](https://mooncakes.io/docs/bzf0654-coder/moonmetax) 已完成发布。下文保留初审阶段的材料说明。

按 2026-12-10 核对的十二月赛事要求准备：MoonBit 为主要实现语言，公开仓库保留可追踪开发记录，有 README、可运行示例、必要测试、认可的开源许可证和参考来源；参赛者掌握 AI 辅助开发中的目标、路径及质量。报名和验收截止日期以赛事通知为准。[官方规则](https://moonbitlang.github.io/Hackathon2026/)

本项目的核心技术交付是 MoonBit 的语义表示、合同检查、资源检查、分块选择、Triton 代码生成和独立参考。Node.js 提供构建和文件协议，Python 负责 MACA 执行、已有内核适配与同环境测量。

开发取舍已经通过实测影响实现：

- 首轮分组内核的循环累计值存在 int32/int64 类型不一致，生成器改为显式一致类型，并添加回归测试。
- 原子任务领取版本在目标设备上出现内存异常。首次失败和源码保留在验收材料，常驻路径改为各工作块独立的 grid-stride 任务分配，单独验证动态偏移与双 stream。
- eager 数据揭示 Python 合同检查和入队成本，性能工具增加双方都显式捕获的 graph 对照，分别记录准备和执行成本。
- GEMM 分块变大后出现寄存器溢出。资源估计需要继续结合真实编译产物修正，当前结果保留已测回退。

AI 用于实现草拟、错误定位、测试和文档。代码验收依赖实际 MoonBit 构建、自动测试、独立 CPU 参考及 C550 设备结果。参考项目包括 [NineToothed](https://github.com/InfiniTensor/ninetoothed)、[Triton](https://github.com/triton-lang/triton) 和 [TileLang](https://github.com/tile-ai/tilelang)，相关 API 的运行依赖由用户环境提供。原始内核来自本项目的 MoonBit 生成器，运行记录的来源分别标明。

## 初审要求对应关系

| 官网公开要求 | 本项目交付与边界 |
| --- | --- |
| 提交参赛信息、公开仓库和项目说明 | [APPLICATION](APPLICATION.md)、[报名文案与真实状态](SUBMISSION.md)；公开推送与报名以实际回执为准 |
| MoonBit 为主要实现语言 | 语义、合同检查、调度、资源估计、参考和代码生成均在 `.mbt`；Python 执行/诊断脚本的角色在 [架构](ARCHITECTURE.md) 明示，不隐藏语言统计 |
| README、可运行示例、必要测试 | [一键 CPU 检查与三分钟演示](DEMO.md)、13 示例、MoonBit/CLI/provider 测试与 CI |
| 开源许可及参考来源 | [Apache-2.0](../LICENSE) 和 [THIRD_PARTY](../THIRD_PARTY.md)；不打包厂商 SDK 或私有算子库 |
| 可追踪开发和本期实质新增 | 真实 Git 基线、[CHANGELOG](../CHANGELOG.md)、[ROADMAP](ROADMAP.md) 与 [贡献说明](../CONTRIBUTING.md)；不伪造旧提交，后续继续公开开发 |
| 参赛者理解 AI 辅助代码 | 讲解入口见 [DEMO](DEMO.md)，需掌握合同、调度、首败与基线边界 |
| 最多三人、加群并用 GitHub ID 作昵称 | 队伍和加群状态由本人确认，见 [SUBMISSION](SUBMISSION.md) |

2026-12-11 实际打开飞书表单并选择“新项目申报－参与季度评选”后，动态展开了必填“项目申报书”上传项：要求 **Markdown、一页以内、至少三个完整预期使用场景，以及至少 10 个有效 commits**；正文还须包含名称、简介、方向与通用性、核心功能、原创/移植/参考类型，以及相应来源和许可证。PDF 仅是辅助预览，不能代替表单要求的 Markdown。此前仅查看未展开表单得到的“不存在申报书上传项”判断已纠正。

该字段另明确写有“不要使用 AI 编写”。本项目参赛记录说明文档由 AI 辅助，**不满足这项作者条件**，尚未据此提交或代为同意承诺书。表单样本见[项目申报书样本](https://bxup9uklfcb.feishu.cn/wiki/Rm3PwCxC7iEwJtkK1xMcYHZkn36)：申报书现按其“基本信息、项目简介、核心功能范围、移植或参考说明”四章节组织，表单八项要求作为内容检查项，不再用作自定章节。承诺细则见[参赛诚信承诺书](https://bxup9uklfcb.feishu.cn/wiki/GKDswxuptiJRcxkzPgZcw1J6nAd)。完整 1,124 项覆盖及设备持续性能目标仍未完成。

## 提交次数口径

参赛者于 2026-12-11 补充的 **10 次提交**要求，现已在展开后的飞书申报书字段直接核实。表单要求是至少 10 个**有效** commits，不能用无意义拆分、空提交或重复提交凑数。本项目保留真实修改及其检查；`git rev-list --count main` 只证明实际次数，不能自动证明赛事方认定的有效性。

公开十二月官网只概括持续提交及可追踪记录，实际填报还须满足上述动态字段。另一个 [软件合成挑战赛](https://www.moonbitlang.cn/2026-scc/) 的“预答辩后两周内 100 次”属于其 2–4 月赛程的立项支持条件，不混用。无论次数多少，评审仍需判断实现强度、本期新增和材料质量。
