# MoonBit 黑客松交付说明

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

一页 PDF 是方便评审阅读的附加摘要；当前十二月官网未将固定代码行数、一页 PDF 或 Mooncakes 发布明确列为硬性初审条件。正式章程和官方通知优先。完整 1,124 项覆盖和项目持续硬件性能目标继续逐项验收，不能写作初审已完成的性能承诺。

## 提交次数口径

参赛者于 2026-12-11 补充要求仓库达到 **10 次提交**，本项目按该目标保留真实、可独立审阅的工程修改，不做空提交、回填日期或改写已发布历史。使用 `git rev-list --count main` 核对次数，`git log --oneline --reverse main` 查看每项改动。

公开十二月官网写明持续提交及可追踪记录，未列出数字下限；正式飞书章程尚未取得完整正文，10 次来源在此明确记为参赛者补充。另一个 [软件合成挑战赛](https://www.moonbitlang.cn/2026-scc/) 的“预答辩后两周内 100 次”属于其 2–4 月赛程的立项支持条件，不混用。无论次数多少，评审仍需判断实现强度、本期新增和材料质量。
