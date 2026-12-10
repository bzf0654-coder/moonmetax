# 初审提交包与状态

官网核对日期：2026-12-10。材料整理日期：2026-12-11（Asia/Shanghai）。此文件记录材料准备状态；没有赛事回执就不记录“已报名”或“初审通过”。

## 可直接用于申报的项目文案

**名称**：MoonMetaX：用 MoonBit 实现的沐曦 GPU 算子编译器

**方向**：开发者工具 / 编译器与基础软件

**简述**：MoonMetaX 用 MoonBit 实现张量算子的语义、合同检查、资源约束、分块调度和 Triton 代码生成，面向沐曦 C550，兼容通过具名接口接入的已有九齿或 TileLang 内核。当前覆盖表达式、归约、转置、RMSNorm、FP16/BF16 矩阵乘和变长分组融合，提供无 GPU 一键检查、13 个可运行示例及限定环境的设备验证。性能以同卡实测带宽和原生算力为参照，保留回退和首败；当前尚未全面达到硬件持续上限。

**技术说明**：[APPLICATION.md](APPLICATION.md)

**复现入口**：`node tools/verify.mjs`，见 [DEMO.md](DEMO.md)

**许可**：Apache-2.0，来源见 [THIRD_PARTY.md](../THIRD_PARTY.md)

**参赛账号**：`bzf0654-coder`（用户指定且 API 登录身份已核实）。公开仓库：[bzf0654-coder/moonmetax](https://github.com/bzf0654-coder/moonmetax)。

**现有项目说明**：将当前已有成果首次纳入 Git，后续新增工作通过真实 commits、Issues、PR 和更新记录追踪，不将导入工作伪装成此前连续开发历史。

## 交付状态

| 项目 | 状态 / 证据 |
| --- | --- |
| 本地 Git 仓库 | 已建立 `main`，有真实初始提交 |
| 提交次数 | 本次交付包含 10 次真实提交；通过 `git rev-list --count main` 和公开 commits 页面核对，后续开发继续累计 |
| README、项目说明、架构与可复现演示 | 已提供 |
| MoonBit 核心、13 示例、必要测试 | 已提供；当前复核结果见 [REVIEW_CHECKS](REVIEW_CHECKS.md) |
| Apache-2.0、参考和依赖来源 | 已提供 |
| CI 配置 | Ubuntu 与 Windows 的 CPU、schema 和运行器安装检查均已通过，见 [双平台运行记录](https://github.com/bzf0654-coder/moonmetax/actions/runs/48590156819)；后续版本分别核验 |
| 额外一页 PDF | [项目摘要](../output/pdf/moonmetax-application.pdf)，属于补充材料，不是已核实的十二月硬性要求 |
| 公开 GitHub 仓库与推送 | 已创建公开仓库，首次推送与干净克隆检查结果见 [REVIEW_CHECKS](REVIEW_CHECKS.md) |
| 队伍人数 / 队员 GitHub ID | 已确认单人参赛：`bzf0654-coder` |
| 报名表要求的联系人资料 | 待实际表单核对和本人填写，不从 Git 配置猜测 |
| 加赛事群 / 昵称改为 GitHub ID | 待本人完成或确认 |
| 正式报名回执 | 本人指定本次只完成仓库和申报材料，因此未提交报名表 |
| 初审结论 | 主办方审核，尚无通过记录 |

## 官方入口

- [本期官网](https://moonbitlang.github.io/Hackathon2026/) 与 [当日读取的官网源码](https://github.com/moonbitlang/Hackathon2026/blob/main/src/App.tsx)。
- [正式章程](https://bxup9uklfcb.feishu.cn/wiki/Dx4Bwd6D1i3GfHkajQCcF7SznEd)。
- [项目申报表](https://bxup9uklfcb.feishu.cn/share/base/form/shrcnWUMlgpbwHaXgzV7HmNhNhg)。
- [赛事交流群](https://work.weixin.qq.com/gm/5b6b92c8677d0555f3fb6a3f1a081399)，群昵称使用本人 GitHub ID。

本轮通过官网及其源码确认公开要求；飞书章程与报名表未能在文本读取工具打开，未据此推测其隐藏字段、协议或截止时间。若正式章程新增要求，以实际内容补齐。

## 导出可核验的提交包

在已提交且干净的工作树运行：

```sh
node tools/package_review.mjs
```

输出到忽略的 `.moonmetax/submission/`，包含 Git 生成的源码 ZIP、项目说明、PDF、状态说明和 SHA-256 manifest。manifest 记录确切 commit、可达提交数及未报名状态；不会打包凭据、本地构建缓存或 Git 工作区之外的设备证据。工作树有未提交内容时直接拒绝，避免材料和来源身份错配。

ZIP 是单个源码快照，完整历史仍通过公开仓库 `git clone` 获取。导出不上传表单、不执行设备代码，也不把初审状态改成通过。
