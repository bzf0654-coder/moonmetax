# MoonBit 黑客松交付说明

按 2026-12-10 核对的十二月赛事要求准备：MoonBit 为主要实现语言，公开仓库保留可追踪开发记录，有 README、可运行示例、必要测试、认可的开源许可证和参考来源；参赛者掌握 AI 辅助开发中的目标、路径及质量。报名和验收截止日期以赛事通知为准。[官方规则](https://moonbitlang.github.io/Hackathon2026/)

本项目的核心技术交付是 MoonBit 的语义表示、合同检查、资源检查、分块选择、Triton 代码生成和独立参考。Node.js 提供构建和文件协议，Python 负责 MACA 执行、已有内核适配与同环境测量。

开发取舍已经通过实测影响实现：

- 首轮分组内核的循环累计值存在 int32/int64 类型不一致，生成器改为显式一致类型，并添加回归测试。
- 原子任务领取版本在目标设备上出现内存异常。首次失败和源码保留在验收材料，常驻路径改为各工作块独立的 grid-stride 任务分配，单独验证动态偏移与双 stream。
- eager 数据揭示 Python 合同检查和入队成本，性能工具增加双方都显式捕获的 graph 对照，分别记录准备和执行成本。
- GEMM 分块变大后出现寄存器溢出。资源估计需要继续结合真实编译产物修正，当前结果保留已测回退。

AI 用于实现草拟、错误定位、测试和文档。代码验收依赖实际 MoonBit 构建、自动测试、独立 CPU 参考及 C550 设备结果。参考项目包括 [NineToothed](https://github.com/InfiniTensor/ninetoothed)、[Triton](https://github.com/triton-lang/triton) 和 [TileLang](https://github.com/tile-ai/tilelang)，相关 API 的运行依赖由用户环境提供。原始内核来自本项目的 MoonBit 生成器，运行记录的来源分别标明。

发布准备状态：本地 Git 工程、Apache-2.0、源码、测试、CI 和说明已提供。公开 GitHub 仓库、Mooncakes 命名空间和实际发布记录需要绑定参赛者账号；本次工作尚未执行远端发布或比赛报名。完整 1,124 项覆盖和项目的持续硬件性能目标仍按报告逐项验收。
