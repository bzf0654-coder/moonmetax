# 参与开发

先阅读 [架构](docs/ARCHITECTURE.md)、[复现演示](docs/DEMO.md) 和 [路线图](docs/ROADMAP.md)。用真实提交、Issue 和 PR 记录工作；本仓库的 Git 历史从首次导入现有工作树开始，不补造此前开发历史。

```sh
node tools/verify.mjs
```

需要指定解释器时使用 `--python /path/to/python`。CPU 检查不需要 GPU、PyTorch 或 Triton。修改 MoonBit 公共接口后运行 `moon info --target js` 和 `moon fmt`，检查生成的 `.mbti` 差异。可选启用提交钩子：`git config core.hooksPath .githooks`。

新原语需同时提供数学定义、输入/输出/布局合同、非法输入诊断、独立 CPU 参考和必要测试。硬件能力要以明确的设备与 SDK 范围声明；编译成功不能写成设备精度通过。性能改动保留同输入基线和候选身份、全部 C/X/X/C 计时与首次失败，统计规则见 [PROTOCOL](benchmarks/PROTOCOL.md)。诊断采集与正式计时分别报告。

问题与性能反馈使用仓库 Issue 表单，PR 按模板说明修改前后行为和实际检查。只填写已取得的证据；源码、输入或原始日志不能公开时说明缺口，不以猜测代替。新增输入字段时同步 [规范](docs/SPECIFICATION.md) 与 [schema](schema/operator.schema.json)。

新增已有算子库 provider 要声明来源、dtype、布局、别名、stream 和 workspace 的责任。不要提交私有算子源码、SSH 信息、凭据或厂商二进制；源码引用与许可记录在 [THIRD_PARTY](THIRD_PARTY.md)。

AI 可用于草拟、测试和定位错误。提交者须理解生成内容、说明关键技术取舍，并对测试与来源负责。PR 说明应写清问题、最终行为、验证范围和仍未验证的部分。
