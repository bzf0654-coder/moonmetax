# 实测证据与公开边界

`validation/` 是截至 2026-12-10 的历史实机结果，不是运行 CPU CI 后自动生成的设备认证。JSON 中的设备路径、版本、源摘要及失败 traceback 保留原样用于追溯，不要求复现者拥有相同目录。

| 文件 | 内容 |
| --- | --- |
| `c550.json` | 13 样例正确性、稳定性、跨步/输出保护与分组行为 |
| `compiler_sources*.json` | 当时的编译器源码摘要；修改工具或文档不回写旧身份 |
| `first_compile_failures.json` / `first_device_failure.json` | 类型错误与原子任务领取设备异常首败 |
| `eager_timings.json` / `throughput_timings.json` | 原同输入 C/X/X/C 逐次计时、首五与独立首二十 |
| `gemm_tiling_timings.json` / `index_width_timings.json` | 分块/资源回退及索引位宽直接对照 |
| `ninetoothed_provider.json` | 调用方已有九齿加法内核的设备接入结果 |
| `peak_distance_c550*.json` | 原生 Task、实测锚点、布局对照、计数器与周期核验的派生结果 |

峰值诊断完整原生 trace、库定义片段、日志和工作区复算输入未全部纳入公开包。因此公开摘要可以审阅限定结论，但不能声称仅靠仓库已能从所有原始 trace 重建全部 PMU 表格。复算脚本需要调用者自行提供其参数指定的原始证据目录；首次错误和失败未从本地档案删除。

独立复现不依赖原工作区路径：使用 [DEMO](DEMO.md) 的 CPU 检查及设备入口生成新的结果。设备结果保存在默认忽略的 `results/` 中，分享前检查主机信息和源码授权，区分新旧源码与二进制身份。不要拿新结果覆盖本目录的首败或历史时间。

指标单位与有效性按 [第二轮诊断](PEAK_DISTANCE_C550_R2.md) 解释。尤其不能把已标定的请求等效字节称为已认证 HBM 字节，也不能将未通过独立校验的全局周期字段当作逐核利用率。
