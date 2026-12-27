# 实测证据与公开边界

`validation/` 分开存放 C550 分片、C500 整卡的历史实机记录以及离线模型检查。CPU CI 复核归档，设备运行状态由各自的实测记录确认。JSON 中的设备路径、版本、源摘要及失败 traceback 保留原样用于追溯，不要求复现者拥有相同目录。

| 文件 | 内容 |
| --- | --- |
| `c500_tasks.json`、`c500_mma_tasks.json`、`c500_mma_timings.json` | 同机标尺、177 个原型的 28,320 个独立任务与 17,700 次同步调用，见[达成率](ATTAINMENT.md) |
| `c500_layout_*.json`、`c500_optimization_*.json` | [隔列打包、普通调用和图重放](C500_DISPATCH.md)，另有[快照更正](C500_DISPATCH.md#历史输出摘要更正) |
| `c500_panel_pipeline.json`、`c500_packed_panel.json` | [三页](C500_MMA.md#三页调度)与[组合路径](C500_PACKED_PANEL.md)的 CPU 检查，未计为 GPU 实测 |
| `c550.json` | 13 样例正确性、稳定性、跨步/输出保护与分组行为 |
| `c550_contracts.json` | 2026-12-19 从原始 final2 的 13 份 manifest 摘录输入、调度和生成代码 SHA，供 CI 对照 |
| `compiler_sources*.json` | 当时的编译器源码摘要；修改工具或文档不回写旧身份 |
| `first_compile_failures.json` / `first_device_failure.json` | 类型错误与原子任务领取设备异常首败 |
| `eager_timings.json` / `throughput_timings.json` | 原同输入 C/X/X/C 逐次计时、首五与独立首二十 |
| `gemm_tiling_timings.json` / `index_width_timings.json` | 分块/资源回退及索引位宽直接对照 |
| `ninetoothed_provider.json` | 调用方已有九齿加法内核的设备接入结果 |
| `peak_distance_c550*.json` | 原生 Task、实测锚点、布局对照、计数器与周期核验的派生结果 |

峰值诊断完整原生 trace、库定义片段、日志和工作区复算输入未全部纳入公开包。因此公开摘要可以审阅限定结论，但不能声称仅靠仓库已能从所有原始 trace 重建全部 PMU 表格。复算脚本需要调用者自行提供其参数指定的原始证据目录；首次错误和失败未从本地档案删除。

## 0.2.0 的离线核对

构建后运行 `node bin/moonmetax.mjs replay validation/eager_timings.json`。每条非空测量分别校验两组独立窗口。每腿首五全部求均值，首二十取第 10 和 11 个有序值的均值，再将相同标签两腿等权合并。加速比为 C/X，漂移为第二腿除以第一腿再减 1。逐腿第一个观测值保留，首次物化另见原记录。事件区间和同步调用分开计算。

| 档案 | 非空记录 | 调用数 |
| --- | ---: | ---: |
| eager_timings | 12，另 1 项无工作 | 1,200 |
| throughput_timings | 6 | 600 |
| gemm_tiling_timings | 6 | 600 |
| index_width_timings | 1 | 100 |

四档合计 2,500 个调用，每个调用同时给出两种时间。不得与另一次两种布局的 2,400 次诊断合并。eager 的 `matmul`、`fp16_matmul` 源码 SHA 与 final2 不同，保留旧版身份。即使其余样例源码一致，测量入口、编译环境和运行时也可能不同，回放只证明原始计时与摘要相符。

对照工具逐一检查最终样例的规格、shape、dtype、目标、warp 宽度、计算单元、块大小、warp 数、流水级数、调度模式、分组上界、内核文本摘要和历史稳定性标记。12 个非空样例另查 MACA 二进制摘要字段，空输入要求没有发射。实际设备二进制未随仓库分发。

独立复现不依赖原工作区路径：使用 [DEMO](DEMO.md) 的 CPU 检查及设备入口生成新的结果。设备结果保存在默认忽略的 `results/` 中，分享前检查主机信息和源码授权，区分新旧源码与二进制身份。不要拿新结果覆盖本目录的首败或历史时间。

指标单位与有效性按 [第二轮诊断](PEAK_DISTANCE_C550_R2.md) 解释。尤其不能把已标定的请求等效字节称为已认证 HBM 字节，也不能将未通过独立校验的全局周期字段当作逐核利用率。
