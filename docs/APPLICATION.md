# MoonMetaX 项目申报书

参赛者：bzf0654-coder（单人）｜申报方向：新项目申报－参与季度评选

## 1. 项目名称

MoonMetaX：面向沐曦 GPU 的 MoonBit 算子编译器。

## 2. 项目简介

用 MoonBit 实现张量算子的语义检查、资源约束、分块调度与代码生成，经 MACA 兼容的 Triton 后端在沐曦 C550 上运行。面向算子开发者，兼顾性能、扩展与已有算子库接入。以同卡持续带宽、原生算力和完整调用实测检验优化，逐步缩小设备性能差距。

## 3. 项目方向与通用性

属于编译器与开发者工具。将表达式、形状、dtype、布局合同与设备能力分离，复用同一编译路径支持不同尺寸、尾块和空组；新增原语配套合法性规则及独立参考，外部内核经具名 provider 接入。当前硬件验证限定 C550，后续后端须独立适配和验证。

## 4. 三个完整预期使用场景

1. **开发新算子**：开发者将均方值写成 `mean(square(x))` 语义配置，经 MoonBit 检查、调度和生成，得到 `kernel.py` 与合同 manifest；在 C550 执行，并与独立 CPU 参考验证结果。
2. **复用已有算子库**：维护者注册九齿或 TileLang 内核，声明 dtype、布局、输出所有权及 stream，经统一入口准备并执行，获得结果和来源记录。九齿加法已真机验证，TileLang 真机适配列为后续工作。
3. **定位硬件性能差距**：性能工程师给定规整、跨步或变长分组工作负载，运行同输入 C/X/X/C 与同态双锚点对照，得到有效达成率及瓶颈报告，据此调整分块、数据复用和调度，并复验完整调用收益。

## 5. 核心功能及交付范围

已实现表达式、归约、转置、RMSNorm、FP16/BF16 GEMM、分组 GEMM/SwiGLU，支持掩码尾块、实际 stride、动态偏移和 grid-stride 常驻分工；提供 CLI、JSON Schema、Python 执行器、13 示例及双平台 CPU CI。后续重点完善可定位诊断、provider 真机覆盖与资源模型；大 GEMM 距原生持续参照仍有明显差距，尚未全面达到设备上限。

## 6. 原创与参考说明

本项目实现 MoonBit 编译器核心，并复用上游运行后端，属于原创实现并参考已有开源机制，不是完整移植某一编译器。Node.js 负责文件与产物，Python 负责设备执行和测量；本项目按 Apache-2.0 开源。

## 7. 参考项目、来源与许可证

- [Triton](https://github.com/triton-lang/triton)：代码生成接口及运行后端，MIT。
- [NineToothed](https://github.com/InfiniTensor/ninetoothed)：SSA 子集导入和已有内核接入参考，Apache-2.0。
- [TileLang](https://github.com/tile-ai/tilelang)：已有内核 provider 适配参考，MIT；不分发上游或厂商 SDK。

## 8. 仓库与可复现验证

[公开仓库](https://github.com/bzf0654-coder/moonmetax)｜[真实提交记录](https://github.com/bzf0654-coder/moonmetax/commits/main/)。已达到至少 10 次实际提交；有效性由赛事方审核。运行 `node tools/verify.mjs` 可复现 CPU 检查；限定环境的设备结果、回退和首败见仓库验证报告。

编写方式：AI 辅助整理，供参赛者审阅确认；未声称为非 AI 撰写。
