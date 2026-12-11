# MoonMetaX 项目申报书

## 基本信息

- 项目名称：MoonMetaX：面向沐曦 GPU 的 MoonBit 算子编译器
- 参赛者：bzf0654-coder（GitHub ID，单人参赛）
- 联系方式：待本人填写邮箱或电话
- GitHub 仓库链接：https://github.com/bzf0654-coder/moonmetax
- 项目方向：MoonBit 算子编译器 / 国产 GPU 开发工具；新项目申报，参与季度评选
- 是否为移植项目：否；原创实现 MoonBit 核心，参考开源机制并复用后端

## 项目简介

MoonMetaX 面向算子库维护者和 GPU 算子开发者，用 MoonBit 实现语义检查、资源约束、分块调度与代码生成，经 MACA 兼容的 Triton 后端在沐曦 C550 上执行。项目将算子表达、形状、dtype、布局合同与设备能力分离，复用编译路径支持不同尺寸、尾块和空组，并通过 provider 接入已有内核。性能以同卡持续带宽、原生算力和完整调用实测评估。

**预期使用场景：**

1. 算子开发者输入 `mean(square(x))` 等表达式配置，经检查与调度生成 `kernel.py` 和 manifest，在 C550 执行并对齐独立 CPU 参考，完成新算子的开发与验收。
2. 算子库维护者注册已有九齿或 TileLang 内核并声明 dtype、布局、输出所有权和 stream，经统一入口执行，得到结果及来源记录，复用现有实现并开展兼容性验证。
3. 性能工程师输入规整、跨步或变长分组工作负载，运行同输入 C/X/X/C 及实测双锚点对照，获得瓶颈报告，据此调整分块、数据复用与调度，再验证完整调用收益。

## 核心功能范围

- 提供 MoonBit 原生语义类型、JSON 合同检查、资源估计、调度选择、Triton 代码生成和独立数学参考。
- 支持逐元素表达式、归约、转置、RMSNorm、FP16/BF16 GEMM、分组 GEMM/SwiGLU，以及掩码尾块、实际 stride、动态偏移和 grid-stride 常驻分工。
- 提供 CLI、JSON Schema、源码摘要与调度 manifest，以及 Python 当前 stream 执行和具名 provider 接口；支持九齿纯 f32 SSA 子集导入。
- 提供 13 个示例、13 项 MoonBit / 3 项 CLI / 3 项 Python 测试、Ubuntu/Windows CPU CI，以及限定 C550 环境的正确性与性能记录。
- 本期继续完善可定位诊断、provider 真机覆盖和资源模型，优先缩小 GEMM、跨步与入口损耗。九齿加法已真机验证，TileLang 真机待验；当前尚未全面达到设备持续上限。

## 移植或参考说明

- 参考项目及来源：[Triton](https://github.com/triton-lang/triton)（MIT）、[NineToothed](https://github.com/InfiniTensor/ninetoothed)（Apache-2.0）、[TileLang](https://github.com/tile-ai/tilelang)（MIT）。
- 本项目许可证：Apache-2.0；不打包上游算子库、厂商 SDK 或设备二进制。
- 重新设计：以 MoonBit 类型、资源检查、代码生成和参考组织编译器核心；Node.js 处理文件与产物，Python 处理 MACA 执行与测量。复用 Triton 后端与已有内核接口，未完整移植上述编译器。
- 仓库已有至少 10 次真实提交，改动可逐项审阅，有效性由赛事方认定。运行 `node tools/verify.mjs` 可复现 CPU 检查；完整验证边界、回退与首败见仓库报告。
