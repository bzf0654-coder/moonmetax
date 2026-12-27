# 初审历史与验收材料导出

**2026-12-27 更新**　[0.3.0 验收对照](ACCEPTANCE.md)列出本期代码、演示与核查入口。十二月报名表中已有本项目记录。以下表格仅保留 12 月 11 日的材料准备情况，不作为当前表单副本或验收结论。导出工具不读取私人表单。

官网核对日期：2026-12-10。材料整理日期：2026-12-11（Asia/Shanghai）。此文件记录材料准备状态；没有赛事回执就不记录“已报名”或“初审通过”。

## 12 月 11 日的项目文案草稿

**名称**：MoonMetaX：面向沐曦 GPU 的 MoonBit 算子编译器

**方向**：表单选择“新项目申报－参与季度评选”；技术方向为编译器与开发者工具。

**简述**：MoonMetaX 用 MoonBit 实现张量算子的语义、合同检查、资源约束、分块调度和 Triton 代码生成，面向沐曦 C550，兼容通过具名接口接入的已有九齿或 TileLang 内核。当前覆盖表达式、归约、转置、RMSNorm、FP16/BF16 矩阵乘和变长分组融合，提供无 GPU 一键检查、13 个可运行示例及限定环境的设备验证。性能以同卡实测带宽和原生算力为参照，保留回退和首败；当前尚未全面达到硬件持续上限。

**一页 Markdown 申报书**：[APPLICATION.md](APPLICATION.md)，按飞书样本的“基本信息、项目简介、核心功能范围、移植或参考说明”编排，覆盖表单八项内容。完整技术证据另见 [TECHNICAL_BASIS](TECHNICAL_BASIS.md)。

**编写方式**：AI 辅助。实际表单要求“不要使用 AI 编写”，本稿不满足这一作者条件；未声称已满足全部初审条件或取得审核结论。

**复现入口**：`node tools/verify.mjs`，见 [DEMO.md](DEMO.md)

**许可**：Apache-2.0，来源见 [THIRD_PARTY.md](../THIRD_PARTY.md)

**参赛账号**：`bzf0654-coder`（用户指定且 API 登录身份已核实）。公开仓库：[bzf0654-coder/moonmetax](https://github.com/bzf0654-coder/moonmetax)。

**现有项目说明**：将当前已有成果首次纳入 Git，后续新增工作通过真实 commits、Issues、PR 和更新记录追踪，不将导入工作伪装成此前连续开发历史。

## 交付状态

| 项目 | 状态 / 证据 |
| --- | --- |
| 本地 Git 仓库 | 已建立 `main`，有真实初始提交 |
| 提交次数 | 已达到至少 10 次真实提交，后续继续累计；表单要求有效 commits，其认定由赛事方审核 |
| README、项目说明、架构与可复现演示 | 已提供 |
| MoonBit 核心、13 示例、必要测试 | 已提供；当前复核结果见 [REVIEW_CHECKS](REVIEW_CHECKS.md) |
| Apache-2.0、参考和依赖来源 | 已提供 |
| CI 配置 | Ubuntu 与 Windows 的 CPU、schema 和运行器安装检查均已通过，见 [双平台运行记录](https://github.com/bzf0654-coder/moonmetax/actions/runs/48590156819)；后续版本分别核验 |
| 一页正文 / PDF 预览 | 表单要求 Markdown 上传；[正文](APPLICATION.md) 与 [PDF 预览](../output/pdf/moonmetax-application.pdf) 同源，PDF 不替代 Markdown |
| 公开 GitHub 仓库与推送 | 已创建公开仓库，首次推送与干净克隆检查结果见 [REVIEW_CHECKS](REVIEW_CHECKS.md) |
| 队伍人数 / 队员 GitHub ID | 已确认单人参赛：`bzf0654-coder` |
| 报名表要求的个人资料 | 已核对字段；姓名、邮箱、电话、身份证、银行卡和所属分行留待本人填写，不从 Git 配置猜测 |
| 加赛事群 / 昵称改为 GitHub ID | 待本人完成或确认 |
| 正式报名回执 | 仅填写草稿并整理材料，尚未点击提交或取得回执 |
| 初审结论 | 主办方审核，尚无通过记录 |

## 官方入口

- [本期官网](https://moonbitlang.github.io/Hackathon2026/) 与 [当日读取的官网源码](https://github.com/moonbitlang/Hackathon2026/blob/main/src/App.tsx)。
- [正式章程](https://bxup9uklfcb.feishu.cn/wiki/Dx4Bwd6D1i3GfHkajQCcF7SznEd)。
- [项目申报表](https://bxup9uklfcb.feishu.cn/share/base/form/shrcnWUMlgpbwHaXgzV7HmNhNhg)。
- [赛事交流群](https://work.weixin.qq.com/gm/5b6b92c8677d0555f3fb6a3f1a081399)，群昵称使用本人 GitHub ID。

2026-12-11 通过浏览器实际核对表单。选择新项目方向后才展开申报书附件字段；此前从未展开页面推断不存在该字段的判断已纠正。正式章程全文及截止日期不作推测，具体以官方通知为准。

## 实际表单逐项核对

| 序号 / 字段 | 内容或待办 |
| --- | --- |
| 1 是否参加过 MoonBit 黑客松 | 个人经历未知，未选择 |
| 2 参赛方向 | 已选“新项目申报－参与季度评选” |
| 3 姓名 | 本人填写 |
| 4 GitHub ID | 已填 `bzf0654-coder`，须与 MoonBit365 登录账号一致 |
| 5 联系邮箱 | 本人填写，表单提示勿用 Gmail 等国外邮箱 |
| 6 联系电话 | 本人填写，表单建议可添加微信的号码 |
| 7 身份证号码 | 本人填写 |
| 8 项目名称 | 已填 MoonMetaX：面向沐曦 GPU 的 MoonBit 算子编译器 |
| 9 GitHub 仓库链接 | 已填 `https://github.com/bzf0654-coder/moonmetax` |
| 10 项目申报书 | 一页 Markdown 已按样本四章节完成，覆盖八项内容及三个完整场景；编写方式见参赛记录。附件尚未添加到表单 |
| 11 银行卡账号 | 本人填写，不含空格 |
| 12 银行卡所属分行 | 本人填写具体分行 |
| 13 推荐人（选填） | 关系未知，未填写，不虚构推荐人 |
| 14 参赛诚信承诺书 | 未代为勾选或接受，见 [原文](https://bxup9uklfcb.feishu.cn/wiki/GKDswxuptiJRcxkzPgZcw1J6nAd) |
| 15 备注（选填） | 留空 |
| 16 获知渠道（选填） | 个人信息未知，留空 |

## 导出可核验的提交包

在已提交且干净的工作树运行：

```sh
node tools/package_review.mjs
```

输出到忽略的 `.moonmetax/submission/`，包含 Git 生成的源码 ZIP、验收对照、演示说明、达成率复算说明及 SHA-256 manifest。manifest 记录确切 commit、可达提交数和模块版本。默认不单列历史申请草稿。需要复核早期资料时可加 `--include-drafts`。源码 ZIP 仍完整保留所有已跟踪文件。工作树有未提交内容时拒绝导出。

ZIP 是单个源码快照，完整历史仍通过公开仓库 `git clone` 获取。导出不上传表单、不执行设备代码，也不替主办方确认验收。
