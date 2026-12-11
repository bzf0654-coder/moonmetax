# 初审材料本地复核

2026-12-11（Asia/Shanghai）。本文件记录真实检查结果；比赛初审结论由主办方给出。

| 检查 | 已完成结果 |
| --- | --- |
| MoonBit | `moon check --target js`、13/13 测试、JS release 构建通过 |
| Node.js | 3/3 CLI 测试通过，包含并发产物发布、冲突拒绝、非法输入与重复键诊断 |
| Python | 3/3 适配合同测试通过；运行器、工具和生成示例语法检查通过 |
| 全部示例 | 13/13 编译；manifest 的源码 SHA 与生成文本一致，设备状态保留 `pending` |
| 格式与接口 | `moon fmt --check`、`moon info --target js` 通过；本轮未改变 `.mbti` 公共接口 |
| 一键入口 | `node tools/verify.mjs --python <已安装解释器>` 通过，使用新目录记录各步骤日志 |
| PDF | 一页 A4，中文字体嵌入，已渲染检查无缺字、重叠或裁切 |
| 发布候选文件 | 凭据模式扫描未发现匹配；构建缓存、设备产物、环境文件与本地账号工具忽略 |
| Git 与账号 | 真实 `main` 初始提交；已核实登录身份并创建公开仓库 |

本地环境：Windows / MoonBit 0.1.20261104、moonc v0.10.20+65efd5b93、Node.js 24.15.0、Python 3.12.13。CPU 检查不导入 GPU 包、不访问设备；本次未重跑 GPU。先前 C550 精度、性能和失败记录的适用边界见 [EVIDENCE](EVIDENCE.md)。

首次推送后从公开 GitHub 重新克隆 `42a88bd9a53994a652f0344e3a4998ed780d9ff5`，在不含本地 `_build`、产物和凭据的副本中运行同一检查，全部通过，工作树保持干净。该提交的 [远端 Ubuntu Actions](https://github.com/bzf0654-coder/moonmetax/actions/runs/48588579168) 也已成功，包括官方 MoonBit 工具链安装、全部 CPU 检查与日志上传。

本次按用户确认仅准备仓库与材料，不提交报名表；CI 成功不代表赛事初审通过。

后续工具检查：CLI 的帮助/版本、额外参数拒绝及无效调用不写产物已验证；从仓库外编译 13 示例通过，空目录被拒绝。JSON Schema 通过 25 份现有输入，4 项非法控制被拒绝。运行器 wheel 在隔离目录构建安装，两个 CPU 适配模块可导入且包内无自动 GPU 依赖。提交包已检查必需文件、缓存排除及每个附件 SHA-256，未提交工作树会被拒绝。

提交 `a3d9112` 的 [双平台 Actions](https://github.com/bzf0654-coder/moonmetax/actions/runs/48590156819) 已成功：Ubuntu、Windows 均完成全部 CPU 检查、schema 校验、运行器安装及日志上传。最终交付的提交次数可直接查 [main 的真实历史](https://github.com/bzf0654-coder/moonmetax/commits/main/)，没有回填日期、空提交或改写已公开的初始历史。

实际表单动态字段核对后，申报正文已按八项内容改写，含三个“使用者、输入、处理、输出及核验”场景；Markdown 为 1,615 字符，同源 PDF 经页数检查及渲染目检为一页。原完整技术说明另存 `TECHNICAL_BASIS.md`。项目名称、GitHub ID、仓库链接和申报方向已填入浏览器草稿；附件选择未成功，个人资料、承诺书及最终提交均未代办。
