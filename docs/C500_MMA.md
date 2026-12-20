# C500 连续 BF16 矩阵乘

**原型 AK8 的独立设备任务中位数为 87.6205 µs，达到实测算力标尺的 86.40%。** 距离目标 84.1156 µs 还要缩短 3.505 µs，约占当前设备时间的 4.00%。结果限于 2026-12-20 的整卡 C500、2048³、连续 BF16 输入和连续输出。时钟、输入布局或形状变化后需要重新测量。

## 哪些结果已经验证

| 对象 | 证据 | 结论边界 |
|---|---|---|
| 同卡原生库 N1 | [既有设备记录](../validation/c500_optimization_tasks.json) | 111.070 µs，154.68 TFLOP/s，68.16% |
| 直接编译的 AK8 原型 | [配对调用](../validation/c500_mma_timings.json)、[独立设备事件](../validation/c500_mma_tasks.json) | 87.6205 µs，196.07 TFLOP/s。通过两档配对和原精度检查 |
| MoonBit 发出的 `kernel.cpp` | [生成器](../panel.mbt)、[快照及 CPU 记录](../validation/c500_mma_model.json) | 主形状的原型源码完整保留，另加驻留查询入口。7 个原生形状在真实 SDK 编译并返回每 MP 可驻留 1 块，4 个形状走回退或空输出。生成入口尚待整套设备复验 |
| 可选的 `panel_layout: xor` | [地址与数值记录](../validation/c500_panel_layout.json) | 7 个原生形状通过 CPU 检查。尚未在 C500 编译、查询驻留或计时 |
| 三页调度 `triple` 和 `triple_prefetch` | [生成器](../panel_pipeline.mbt)、[两套 CPU 记录](../validation/c500_panel_pipeline.json) | 各 10 个原生形状通过 CPU 检查，4 个形状回退或返回空输出。尚无实际编译、驻留和设备时间 |

编译器默认仍输出 Triton。用 [maca_mma 配置](../benchmarks/c500_mma.json)显式启用原生分支。隔列输入的专用策略和历史成绩见[双输入整理](C500_DISPATCH.md)。

## 性能复核

C500 有 104 个 MP，每个 warp 64 个线程。软件为 MACA 3.5.3.20、PyTorch 2.8.0+metax3.5.3.9、Triton 3.0.0。随机种子 20261210，输入生成和 CPU 参考与 [device_validate.py](../tools/device_validate.py) 一致。两种布局都验证三次稳定性、输入不变、输出保护和别名拒绝。独立参考用 CPU FP32 相乘后转 BF16，绝对及相对容差均为 0.02。

### 同输入同步图调用

C 为显式原生库，X 为 AK8 原型。首次物化单列，图捕获完成后无额外预热。两个窗口独立执行，首五取每腿五次算术均值，首二十取每腿二十次中位数。同标签两腿等权。每个窗口要求 X 两腿均快于 C 均值，且节省超过两标签中较大的腿间差。下表单位为 µs。

| 窗口 | C1 | X1 | X2 | C2 | C 均值 | X 均值 | 节省 | 最大腿差 | C/X |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 首五 | 152.0302 | 122.2016 | 121.5138 | 144.2032 | 148.1167 | 121.8577 | 26.2590 | 7.8270 | 1.2155× |
| 独立首二十 | 144.4945 | 120.1415 | 120.0645 | 143.4125 | 143.9535 | 120.1030 | 23.8505 | 1.0820 | 1.1986× |

首五中第一条 C 和 X 的第一次调用分别为 176.422 和 121.930 µs。计时前按 C、X 顺序首次物化分别为 64.682 ms 和 0.256 ms，两者图准备合计 126.105 ms。物化受库初始化顺序影响，另外还要考虑离线编译或首次构建成本。

177 个完整版本保留全部 17,700 次调用，含同步时间与事件区间。128 个通过两个窗口，49 个未通过。另有 34 个编译、重复代码、资源或运行故障记录。例子是 AK5，虽然独立设备中位数为 87.481 µs，但首条 C 的自然首次为 62,571.254 µs。首五最大腿差 12,488.1596 µs，超过节省 6,266.8674 µs，保留失败。不可采用这组表观加速比。

### 独立设备事件与实测标尺

每个版本独立做 5 次准备、约 2 秒持续负载，再记录 160 个原生 kernel 事件，取全部事件的中位数。28,320 个原始时长均可复算。图重放的同步时间还包含提交和同步，不能将两个独立测量窗口直接相减并断言差值都是 Host 开销。

| 量 | 数值 |
|---|---:|
| 有效工作量 `2MNK` | 17,179,869,184 FLOPs |
| 包含 M 尾块的实际分块工作量 | 17,448,304,640 FLOPs，额外 1.5625% |
| 最小读写量 `2(MK+KN+MN)` | 25,165,824 B |
| 同卡 8192³ BF16 / 连续拷贝 | 226.9348 TFLOP/s / 1,493.698 GB/s |
| 计算下限 / 访存下限 | 75.704 / 16.848 µs |
| 有效算术强度 / 拐点 | 682.67 / 151.93 FLOPs/B |
| AK8 的有效算力 / 90% 目标 | 196.0713 / 204.2413 TFLOP/s |

按[原始标尺](../validation/c500_tasks.json)判断，这一形状属于计算受限。这里用有效工作量作为分子。最小字节数不反映缓存重读和物理显存流量。暂不据此推断物理带宽、流水占比或可消除的停顿。

## 生成和运行规则

[MoonBit 生成器](../panel.mbt)按 160×256 分配输出块，每轮归约 64 个 K 元素。8 个 64 线程的波各负责 160×32 个输出。每线程 80 个 FP32 累加值。共享 A 在两个间距为 32 KiB 的页间轮换，各有 20 KiB 有效内容。B 由各波直接读。每轮交织 80 条矩阵指令与下一轮访存。编译器按四个行块组成一带，最后一带按实际高度分配。主形状为 8×13 共 104 块。每个输出由唯一线程写回，原生路径没有额外整理矩阵。

- 编译期要求 C500、BF16、普通矩阵乘、M 为正、K 为 64 的倍数、N 为 256 的倍数且不超过 4,095。最大合法 N 为 3,840。设备要支持 40,960 个分块元素，共享内存要求为默认双页 65,536 字节或显式三页 61,440 字节。
- 运行前核对生成的 Python、C++ 两份源码和声明的调度。仅加载可信来源的产物。摘要可以识别文件改变。运行器使用固定编译参数，按源码缓存进程内的构建结果。
- [执行器](../runtime/moonmetax_maca.py)对真实库入口查询 512 线程时的可驻留块数。返回失败、驻留为零或资源不足时不能发射原生内核。编译器不可用时提示并回退。源文件或合同错误直接报错。已调用原生入口后如报错，向上返回错误，不再发射第二次。
- [设备对象检查](../runtime/moonmetax_image.py)在加载动态库前从 `.mc_fatbin` 按目标名取出 xcore1000 的设备 ELF，核对元数据、符号与形状。当前调度要求 512 线程可用、无私有内存溢出、共享用量不超过 64 KiB、内核符号小于 32 KiB。没有对应的 `msgpack` 解码器或元数据不受支持时，执行器提示并使用 Triton 回退。检查只在准备阶段执行。
- 输入及输出使用无梯度的普通连续张量，设备相同，首地址均按 16 字节对齐。A 与 B 的完整寻址区间各自不能跨过 4 GiB 分段边界。两者的高位可以不同。形状、步长或指针条件不合适时选择生成的 Triton。空输出不发射。
- 实测中 576 和 640 线程的两个独立探索版本按各自真实宽度查询，驻留均为零。两者换成 512 线程查询时都返回 1。576 线程版本曾在首次运行停滞，随后原生库和 4 字节复制也超时。故障记录保留，两个版本均未纳入可发射代码。必须使用实际发射宽度查询，寄存器总量和静态线程上限无法证明实际驻留。

## 两种 A 面板布局

默认的 `paired` 把相隔 16 行的两个 8 字节片段放入同一 16 字节单元。实验性的 [`xor`](../benchmarks/c500_mma_xor.json) 用行号和 K 组号异或生成共享地址，在后两个 K16 片段交换单元的上下半部。交换在生成时决定。两版保留相同的全局 A 取数、归约顺序、工作区、输出分块和 Triton 回退。

[`analyze`](../panel_banks.mbt) 的 `panel_banks` 按 8、16、32、64 个相邻线程分组，分别比较 32 或 64 个存储体、每体宽 4 或 8 字节的假设。每次读写的需求比为最忙存储体的请求数除以均匀分布时的最小可能峰值。每个 K64 面板按每线程 5 次 8 字节写和 20 次 16 字节读计。比值 1 表示该组请求已均匀分布到模型允许的程度。

| 2048³ 的 CPU 地址模型 | 写入最坏比值 | 读取最坏比值 | 16 种条件下读写均为 1 |
|---|---:|---:|---:|
| `paired` | 4 | 1 | 6 种 |
| `xor` | 1 | 1 | 16 种 |

最坏的写入情形出现在 64 线程、64 个存储体、每体 8 字节的假设下，`paired` 平均为 3.6，`xor` 为 1。实际存储体配置、编译后的指令宽度、同步和发射重叠仍需验证。**不能把 3.6 当成加速比。** 目前没有将 XOR 路由设为默认的设备依据。

[离线核对](../tools/verify_panel.mjs)读取两份压缩的相对字节偏移。采样首块和含 M 尾行的最后一块，各取前两个 K64 面板。合计 114,688 个偏移，覆盖 A 的全局读、共享写和共享读。按写入线程推导每个位置的逻辑行号与 K 组，独立核对 163,840 个被消费的半单元。即使交换两个线程的地址后每组请求数不变，数据来源不符也会失败。完整归约的数值和共享读写另做全程检查。

## 三页调度

仅在连续矩阵乘 `maca_mma` 和 `paired` 共享布局中启用。在 [普通三页](../benchmarks/c500_mma_triple.json) 和 [提前预取](../benchmarks/c500_mma_prefetch.json) 中选择一个。省略 `panel_pipeline` 等价于 `double`，默认设备函数保持原样。三页选择不适用于 XOR 或双输入打包。

一个 160×64 的 BF16 A 面板恰好占 20 KiB。连续三页总共 60 KiB。首次发布第 0、1 页，读取这两页时只能填第 2 页。下一次发布第 2 页后，才能复用第 0、1 页。每次发布后再读取新页。末尾只有一个面板时只写一页。

若有 `s = K / 64` 个面板，在读取当前批次的同时写入下一批，两个相邻批次至多容纳 3 个面板。循环按 2、1 交替可达到该限制，发布次数是 `floor((2s + 1) / 3)`。这只适用于相邻批次占用互不重叠的整页、每批统一发布的方案。测试用独立动态规划核对前 4,096 个 K64 步数。

| 每个 2048³ 调用 | 双页 | 普通三页 | 提前预取三页 |
|---|---:|---:|---:|
| 每块共享内存 | 64 KiB | 60 KiB | 60 KiB |
| 每块发布屏障 | 32 | 21 | 21 |
| 每波 BF16 矩阵指令 | 2,560 | 2,560 | 2,560 |
| A / B 逻辑读取 | 65 / 104 MiB | 65 / 104 MiB | 65 / 104 MiB |
| 共享写 / 读 | 65 / 520 MiB | 65 / 520 MiB | 65 / 520 MiB |
| 结果写出 | 8 MiB | 8 MiB | 8 MiB |

`triple` 在使用第 2 页时加载下一对面板。`triple_prefetch` 将其中第一个面板的读取提前一个 K64 步，数据跨屏障暂存在寄存器中，等目标共享页释放再写。这样可能隐藏内存等待，也会延长寄存器占用。两版都保持 B 的访问、归约和写回顺序。上表按源码操作数统计，包含分块重读和 M 尾部的钳制行。物理 HBM 流量需要单独测量。屏障减少 34.375% 不能推导出同等耗时下降。

在[原始输入](../validation/c500_panel_pipeline.json)上，两个生成版本分别与独立按 K 累加的 CPU 参考逐位相同。与既有 AK8 设备结果相比，4,194,304 个元素中有 2,993 个不同，均在原容差内。另各测 9 个边界形状，覆盖 K64 的 1 到 8 步和 M 尾行。注入重复写、发布前读、页外读时，共享访问检查均报错。验证器会复核生成源码、模型摘要和归档检查结果。重跑 CPU 程序可使用下节的模型命令，将套件路径换成以下任一路径。

```sh
moon build --target js --release
node tools/build_mma_suite.mjs results/triple --triple
node tools/build_mma_suite.mjs results/prefetch --triple-prefetch
node bin/moonmetax.mjs analyze benchmarks/c500_mma_triple.json profiles/c500_bf16.json
```

在主形状上，编译出的共享字节数、实际驻留与原始设备事件均须符合所选版本。两个三页版本共享相同的几何形状，采集时另核对调度名称、编译前源码和设备二进制摘要。回退调用不计入该版本成绩。

## 复算与复现

在源码根目录执行。无设备的常规检查使用 Node.js、MoonBit 和 Python 标准库，复算时间、验证生成物和历史资料的对应关系。它不会启动设备或编译本节的 C++ 测试程序。

```sh
node tools/verify.mjs
node bin/moonmetax.mjs replay validation/c500_mma_timings.json > mma-replay.json
node bin/moonmetax.mjs analyze benchmarks/c500_mma.json profiles/c500_bf16.json
node bin/moonmetax.mjs analyze benchmarks/c500_mma_xor.json profiles/c500_bf16.json
```

在空的新目录生成 11 个测试形状、单独的计时对象和同形状库对照。每个运行目录只写一次，后续运行请选择新目录。

```sh
moon build --target js --release
out=generated/c500-panel
node tools/build_mma_suite.mjs "$out/suite"
node bin/moonmetax.mjs compile benchmarks/c500_mma.json --out "$out/X/large_matmul"
node bin/moonmetax.mjs compile benchmarks/c500/large_matmul_native.json --out "$out/C/large_matmul"
```

### 可选的 CPU 语义和共享内存检查

以下命令适用于有 GCC C++20、OpenMP、PyTorch CPU 和 NumPy 的 x86-64 Linux。按实际 CPU 能力选择向量指令。模型保留生成代码的行列寻址、轮换、K 顺序及写回，每个逻辑线程用一个协程表示。调度器在每条 MMA 和每个块级屏障汇合。共享内存检查按 8 字节跟踪各页中的生产者、各波消费和发布代次，检测越界、重复写入、发布前读取和过早覆盖。

```sh
node tools/mma_model/emit.mjs "$out/suite" "$out/model.cpp"
node tools/mma_model/audit.mjs "$out/model.cpp" "$out/checked.cpp"
g++ -std=c++20 -O2 -mavx2 -mfma -ffp-contract=fast -fno-strict-aliasing -fopenmp "$out/checked.cpp" -o "$out/checked"
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python tools/mma_model/check.py "$out/checked" "$out/suite" "$out/checked.jsonl"
```

[诊断记录](../validation/c500_mma_model.json)有两套独立检查。第一套在七形状上使用 CPU PyTorch 参考。主形状 1,121 个元素与参考有差异，最大绝对差 1，符合原容差。另六个形状逐位相同。第二套带共享访问检查，主形状使用相同的真实输入快照，边界形状使用独立确定性随机输入，逐元素与独立按 K 顺序累加的 CPU 实现比较。主形状与该参考逐位一致，和之前设备输出有 2,993 个元素不同，符合原容差。第一次独立 CPU 参考和后续顺序参考分别保留。模型无法验证设备异步时序、寄存器分配或速度。

在发出模型时追加 `wrong_byte`、`missing_store` 或 `wrong_page` 可以逐项注入错误，运行 `check.py` 时追加 `--case one_panel`。共享检查的注入选项为 `duplicate`、`unpublished` 和 `padding`。上述负控均应失败。

### 从输入复现两份地址记录

在上面的构建目录中运行。使用与设备脚本相同的 PyTorch CPU 随机数顺序。不同环境生成的随机值可能不同，`record.mjs` 会先核对输入，再检查 CPU 结果和未压缩偏移的摘要。最后一个参数指定待核对的布局。省略该参数可单独记录新输入，输出的 `verified_layout` 为 `null`。

```sh
node tools/build_mma_suite.mjs "$out/xor" --xor
node tools/mma_model/emit.mjs "$out/xor" "$out/xor.cpp"
node tools/mma_model/audit.mjs "$out/xor.cpp" "$out/xor-checked.cpp"
python - "$out/inputs.bf16" <<'PY'
import sys, torch
g = torch.Generator().manual_seed(20261210)
with open(sys.argv[1], 'xb') as f:
    for _ in range(2):
        x = torch.randn((2048, 2048), generator=g, dtype=torch.float32)
        f.write(x.bfloat16().view(torch.uint8).numpy().tobytes())
PY
for layout in paired xor; do
  checked="$out/checked.cpp"
  if [ "$layout" = xor ]; then checked="$out/xor-checked.cpp"; fi
  bin="$out/capture-$layout"
  node tools/mma_model/capture.mjs "$checked" "$bin.cpp"
  g++ -std=c++20 -O2 -mavx2 -mfma -ffp-contract=fast -fno-strict-aliasing -fopenmp "$bin.cpp" -o "$bin"
  OMP_NUM_THREADS=8 node tools/mma_model/record.mjs "$bin" "$bin.gz" "$layout" < "$out/inputs.bf16"
done
```

### 仅在健康且独占的 C500 实机上运行

先核对实际设备型号、环境、健康及并发使用状态。部署 `runtime/`、`tools/` 和生成目录，使用 MACA 版 PyTorch、Triton、`msgpack` 以及对应的 `mxcc`。预检只执行编译、设备对象检查和驻留查询。通过后运行正式配对，随后独立执行设备采集和全形状检查。核对 `route`、源码和实际二进制摘要。新机器须单独重新标定。

```sh
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 MACA_GRAPH_LAUNCH_MODE=1
run=results/c500-panel-01
mkdir -p "$run"
python tools/preflight_mma.py "$out/suite" "$run/preflight.jsonl" || exit 1
python tools/device_benchmark.py "$out/X" --baseline-artifacts "$out/C" --graphs --snapshot-hashes --output "$run/paired.json"
MCPTI_ENABLED=ON python tools/profile_mma.py "$out/X/large_matmul" --paired "$run/paired.json" --output "$run/device"
python tools/check_mma.py "$out/suite" "$run/validation.jsonl"
```

`profile_mma.py` 只接受固定 2048³ 基准的完整配对及匹配的生成物。它会在准备图之前核对主机库、设备代码及驻留记录，保留独立原始 trace，再逐次检查寄存器数、共享字节及发射宽度。验证套件另查输入不变、输出保护、错位指针、图内更新、双流独立存储和非有限值。双流结果仅用于检验数据正确性。
