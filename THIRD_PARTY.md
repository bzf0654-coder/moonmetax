# 来源与依赖

MoonMetaX 源码按 [Apache-2.0](LICENSE) 开源。语义类型、JSON 检查、调度、资源估计、独立 CPU 参考及 Triton 文本生成由本项目实现。下表区分接口依赖、设计参考和实际验证范围；上游许可证不因调用接口而变成本项目许可证。

| 项目 | 用途与分发边界 | 上游许可 / 来源 |
| --- | --- | --- |
| MoonBit 与标准库 | 核心实现及构建工具；无第三方 Mooncakes 包依赖，不随仓库分发编译器 | [core：Apache-2.0](https://github.com/moonbitlang/core/blob/main/LICENSE)；[工具链](https://www.moonbitlang.com/download/) 条款另适用 |
| Triton | 生成代码使用 `triton` / `triton.language`；设备安装包由运行环境提供，无上游源码或二进制打包 | [MIT](https://github.com/triton-lang/triton/blob/main/LICENSE) |
| NineToothed（九齿） | 纯 f32 SSA 子集导入契约与已有内核 provider；C550 测过一个调用方提供的加法内核；不分发该算子库 | [Apache-2.0](https://github.com/InfiniTensor/ninetoothed/blob/master/LICENSE) |
| TileLang | 已有内核 provider 适配契约与设计参考；CPU 合同测试通过，C550 未安装，设备兼容待验 | [MIT 及原文件说明](https://github.com/tile-ai/tilelang/blob/main/LICENSE) |
| PyTorch | Python 执行器张量、stream/graph 及测试对照接口；MACA 适配版本由厂商环境提供 | [上游 LICENSE](https://github.com/pytorch/pytorch/blob/main/LICENSE)；厂商改版按其分发条款 |
| MACA / MCPTI | C550 运行与诊断所需厂商 SDK；诊断代码按已安装 SDK 的公开 ABI 调用 | 用户自备兼容 SDK；不分发厂商 SDK、头文件、库或设备二进制 |

参考的是表达式组合、分块矩阵乘、掩码尾块与常驻调度等机制。仓库不是对上述项目的完整移植，也未实现通用 TileLang 前端。`tools/device_provider_validate.py` 中的 `ntops_lab` 是调用方自带的算子目录，不是本仓库依赖；CPU 初审不导入它。

`validation/` 中的路径和编译元数据来自当时的设备实验；失败记录用于追溯，不包含可执行厂商代码。原始证据的公开边界见 [证据索引](docs/EVIDENCE.md)。AI 辅助范围与解释责任见 [参赛说明](docs/COMPETITION.md)。

后续引入上游源码时，必须逐文件保留版权、许可证和修改说明，更新本表；本表不代替被引入文件的许可文本。以上来源于 2026-12-10 核对的上游入口。
