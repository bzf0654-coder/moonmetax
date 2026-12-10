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

首次推送后的干净克隆检查、远端 Actions 链接与状态将按实际结果追加；当前本地通过不能代替尚未取得的远端 CI 或报名回执。
