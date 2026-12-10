# C550 硬件距离诊断（2026-12-10追加）

当前仍未满足“接近硬件峰值”的验收。实测持续标尺已取得，理论计算峰值和可靠的硬件利用率尚缺证据。较早的验证、计时和首败均保留，此次补充不覆盖旧结果。

连续/隔列step=2两布局，13样例中12个非空、1个NoWork，共2400次同输入C/X/X/C正式计时；首五全部均值，独立首二十全部中位数，同标签两腿等权。每个非空样例计时后3次原精度检查通过。源码与设备SHA核对一致，事件区间不作纯Task时间。

| 实测项目 | 结果及界限 |
| --- | --- |
| 持续copy | 官方mxvs 1.413TB/s；独立1GiB连续copy 1.489TB/s，计读+写。不是由宣传带宽乘经验系数得到。 |
| 理论HBM参考 | 根据本机1800MHz、4096bit和DDR解释推导1.8432TB/s；当前sGPU独占份额未认证，不按25%除四。 |
| 持续矩阵吞吐 | BF16 256.27、FP16 258.12TFLOP/s；禁TF32的FP32为36.27TFLOP/s。持续BLAS速率不是每AP每周期硬件峰值。 |
| 固定开销 | 空核同步端到端中位74.57µs；单独原生设备Task约1.54µs。 |
| 限频 | 监控出现3次Over Power Active；不能声称全程无功耗限制。 |
| 代表Task | 连续add 8.960µs；隔列add 14.336µs；小分组SwiGLU 13.312µs；额外2048³ BF16 GEMM 192.256µs。带profiler采集，与正式成绩分离。 |
| 双stream | eager各5次kernel、独立graph各5次kernel，均无跨流kernel时间交集。不能只看单流Task宣称并发吞吐。 |

实际空组与尾块逐项精算：小分组长度`[0,46,46,45]`，SwiGLU有效矩阵1,880,188FLOPs、辅助FP32 50,005Ops、SFU 10,001次、MinBytes=74,092；矩阵tile包络额外234.6%，仅12个有效矩阵tile。multiwave为`[0,1366,1366,1365]`，有效矩阵28,113,614FLOPs、MinBytes=1,003,906。空组与padding没有混入有效FLOPs。

MCPTI能力查询成功后，实际精细事件产生配置错误，纯add被误报为tensor满占用；缩至DRAM/L2仍不能直接采信：128/512MiB纯copy的已知字节对照中，接口写字节约仅应有的1/8、读字节约1/16。原始返回码、计数与trace保留，未用经验系数修正。实际GM字节、放大倍数、L2命中率、Pipe率、per-core max/mean及bank冲突均标未知，需要匹配厂商工具和可用计数映射补齐。

因此13样例中的“资源bound”仅为streaming经验参照；缓存驻留小样例的逻辑MinBytes不是每次HBM必传量。理论T_compute、T_roof与硬件达成率保持null，另列经验参照，禁止把二者混同。大GEMM相对持续BF16参照约34.9%，不是硬件利用率，也不等于已证明可兑现2.9倍加速。

派生数据见[诊断摘要](../validation/peak_distance_c550.json)。完整固定格式归因表、两布局13项表及原始资料保存在本地工作区`remote_test/moonmetax_c550_peak_20261210_r1/`，没有将全部测试材料复制为公开包。

复核工具：`tools/analyze_peak.mjs <证据目录> <冻结产物目录>`。诊断执行工具为`device_peak_diagnostic.py`、`device_peak_followup.py`及`device_pmu_sample.py`；它们与正式计时入口分离。内部PMU API“成功返回”不能替代计数有效性审查。
