# 从 ONNX 到 RK3588 实机

想先看结果，可以直接打开[离线实验库](http://127.0.0.1:8765/#records/mnist)。下表对应 [0.8.0 随包记录](../rknn_bridge/lab_records.json)。开发机使用 RKNN-Toolkit2 2.5.0。实机是 Orange Pi 5 Plus，RK3588、Linux 5.10.160、aarch64、librknnrt 2.3.2、RKNPU 0.8.8。涉及切图时在 ARM 上使用 ONNX Runtime 1.18.1。

0.9.0 还可以从 [Studio 的搜索任务](studio.md#从-pc-到开发板)下载回读工具、导入设备日志、装配部署包、试算时延预算并管理同芯计划。下文用命令行说明相同的设备交接步骤。

| 实验 | 采样范围 | 结果 |
| --- | --- | --- |
| MNIST-12 对照 | 官方测试 10,000 张，每张两份配方 | PTQ 和自动混合在板上均答对 9,891 张，均复现 #3559、#6561 的新增错误，纠正 #620、#4202、#6174 |
| 32× 压力模型对照 | 带标签测试 245 张，每张两份配方 | 搜索候选在两侧都答对 235 张，PTQ 在 PC 答对 227 张，板上答对 228 张，差异在 #106 |
| 32× 整图 | 独立留出 128 张 | logits RMSE 在 PC 为 0.00191140，在板上为 0.00191595，分类分歧为 0 |
| 32× 前半段 NPU、后半段 CPU | 同一批 128 张 | 最终输出相对完整浮点图的 RMSE 为 0.00019728，分类分歧为 0 |
| 帧能量模型 | 5 条独立 1 秒波形 | PC 与板端 RMSE 均约 0.000614 |
| LayerNorm → Softsign | 32 组新留出输入 | 相对原始 ONNX，改用 Abs 时板端 RMSE 为 0.004950，CPU 尾图为 0.004612 |
| 多模型调度 | 每种掩码 50 轮，两个任务各有 2 ms | 同核时音频超时 50 轮，分核时超时 20 轮，分类任务均为 0 轮 |

前两组在两次完整实机回放中得到相同的逐例预测。一轮共执行 20,490 次推理，重复回放没有增加样本量。独立留出集和带标签测试集用途不同，同一个行号只在对应清单中有意义。[逐例预测与前两名分数](../rknn_bridge/lab_board.csv)可用 `python tests/evidence_smoke.py` 离线复算。

## 1. 生成配方与独立复核

以下命令在仓库根目录执行。Python 3.10 及以上，实际编译需要可运行 Linux x86-64 容器的 Docker。先准备[转换镜像](environments.md)。全部命令写入新目录，复跑请换输出目录。`build` 下的原始模型、清单和报告需要保留。

```console
python -m pip install ".[benchmark]"
python -m examples.digits --stress --run --audit-holdout -o build/digits
python -m examples.field_audio --run -o build/audio
rknn-bridge check-report build/digits/report.json --max-new-errors 0 --require-tensor-disjoint
rknn-bridge review-study build/digits/search/study.json --require-confirmed --verify-model build/digits/search/recommended.rknn
```

[压力模型脚本](../examples/digits.py)从 scikit-learn 生成数据和权重。`--audit-holdout` 只在新容器复核时使用留出标签，默认新增错误上限为零。[音频脚本](../examples/field_audio.py)生成帧能量模型和可控测试波形。以上例子无需下载训练权重或提供个人录音。若只准备数据，可省略 `--run`，再自行执行搜索。

```console
rknn-bridge tune build/digits/ptq.json --validation build/digits/validation.txt --holdout build/digits/holdout.txt --holdout-labels build/digits/holdout-labels.json --max-new-errors 0 --max-rmse logits=0.02 --budget 6 --max-fp16-groups 2 -o build/another-search
```

`study.json` 记录候选、预算和复核结果。只有 `confirmed` 且编译器返回输入输出属性时才生成 `acceptance.json` 和 `compiler.json`。没有独立留出集、没有可行解、重新编译不合格或新增错误超限，都不能装配。`check-report` 仅检查明确指定的门槛。未通过门槛返回 3，输入无效返回 1。

## 2. 改图、前处理与切图

### 固定规则改图

```console
python -m examples.layernorm_demo build/ln --softsign --fresh-holdout
rknn-bridge inspect build/ln/model.onnx
rknn-bridge tune build/ln/ptq.json --validation build/ln/validation.txt --holdout build/ln/holdout.txt --max-rmse scores=0.04 --budget 4 -o build/patched
rknn-bridge voice-lab --library build
```

`inspect` 会列出预检节点。固定的 Toolkit2 2.5.0 规则识别 `Softsign` 的 CPU 回退风险，在搜索前触发改写。含 `LayerNormalization` 的图可能原生编过。可用 `tune --adapt` 主动试验，或独立执行下列命令。

```console
rknn-bridge adapt build/ln/ptq.json --validation build/ln/validation.txt -o build/patch
rknn-bridge tune build/patch/adapted.json --validation build/ln/validation.txt --holdout build/ln/holdout.txt --max-rmse scores=0.04 --budget 4 -o build/retested
```

支持的子图限定在 [graph_patch.py](../rknn_bridge/graph_patch.py) 中，按 [ONNX 的 LayerNormalization 定义](https://onnx.ai/onnx/operators/onnx__LayerNormalization.html)处理归一化轴、epsilon、缩放和偏置。遇到不支持的数据类型、被消费的辅助输出等情况会中止。原图导入或首次校准失败且存在可处理节点时，只在搜索开始前尝试一次改写。搜索过程中出现的失败按原预算记录。

`adapt` 保留 `original.onnx`，生成 `adapted.onnx`、`adapted.json` 和 `patch.json`。对齐输入后在 CPU 上逐个输出比较，最大绝对误差超过 1e-5 时取消导出。搜索前再检查指纹、规则和当前验证输入。搜索、验收戳和装配清单都绑定补丁文件哈希。工作台在同一条记录中显示改写节点与搜索结果。此例最大绝对误差约 1.19×10⁻⁷。编译日志仍可能将 `Div` 放在 CPU，改图通过不能证明整图都跑在 NPU。

### Softsign 板端复核

第一次实验的 8 组留出输入在 PC 上得到 RMSE 0.004486，二进制端口也与编译信息一致。RK3588 重放同一批输入后，最终输出相对完整原图的 RMSE 达到 **0.115109**，超过预先设定的 0.04。保留这次失败，回到 8 组验证输入做诊断。固定 16 组校准输入，只改变 `x / (1 + |x|)` 中计算绝对值的表达式。按原图的浮点输出正负分组，两组各 256 个值。

| 绝对值表达式 | 模拟器 RMSE | 实机 RMSE | 实机负值部分 | 实机非负部分 |
| --- | ---: | ---: | ---: | ---: |
| `Max(x, Sub(0, x))` | 0.004894 | 0.105643 | 0.149325 | 0.004793 |
| `Abs(x)` | 0.004894 | 0.004828 | 0.004863 | 0.004793 |
| `Max(x, Neg(x))` | 0.004894 | 0.004828 | 0.004863 | 0.004793 |
| `Max(x, Mul(-1, x))` | 0.004894 | 0.004828 | 0.004863 | 0.004793 |

表内各列均以完整原图为参考。独立重新编译四份模型后，二进制指纹有变化，逐值回放结果相同。在这套设备和工具链上，偏差随表达式改变。尚无证据将问题单独归结为某个算子的实现。工作台中的滑块可在不同分数区间查看变化，选择「原图与补丁」可追踪节点和搜索结果。

![按原始 ONNX 的浮点输出分组观察四种写法的实测误差](lab-softsign.png)

[对照脚本](../examples/softsign_audit.py)默认只生成合成输入、模型和配方。加上 `--run` 时另编译四次，只用校准和验证输入，不生成验收戳。将生成的 `controls` 目录复制到开发板，用第 3 节的 `bridge-audit` 运行下面的循环。将四份 `runtime.json` 按子目录原样取回开发机。

```console
python -m examples.softsign_audit build/controls --run
```

```sh
for m in submax abs negmax mulmax; do
  d="controls/$m"
  bin/bridge-audit "$d/bin/candidate.rknn" "$d/runtime.json" "$d/probe/probe.json" || exit 1
done
```

```console
python -m examples.softsign_audit build/controls --compare
rknn-bridge split build/ln/ptq.json --prefix encoder/norm --reason "保留原生 Softsign 在 CPU 计算" --validation build/ln/validation.txt --holdout build/ln/holdout.txt --max-rmse scores=0.04 --budget 4 -o build/sign-split
```

确定改用 `Abs` 后，使用 `--fresh-holdout` 生成的 32 组独立输入，同时复核改图和切图两种预设方案。两者的校准和验证输入均与初次实验一致。改图后相对补丁图的 PC RMSE 为 0.004973，切图后相对原图为 0.004627。实机统一用 `--reference build/ln/model.onnx` 对照完整原图，分别得到 **0.004950** 和 **0.004612**。没有再拿初次失败的 8 组输入做验收。

无需 SDK 即可执行 `python tests/evidence_smoke.py` 复算公开结果。见[逐值 CSV](benchmarks/softsign-rk3588.csv) 和[模型、探针结果及数据指纹](benchmarks/softsign-rk3588.json)。CSV 的 `sample` 在各集合内从 1 计数，`element` 是展平后的零起始索引，空单元格代表该写法没有在该批输入上运行。

### 图像与音频

```console
rknn-bridge plan detector.onnx --target rk3588 --shape images=1,3,640,640 --save-recipe input.json
rknn-bridge prepare-media input.json --contract examples/preprocess/detector.json photos/a.jpg photos/b.png -o build/prepared
```

[图像合同](../examples/preprocess/detector.json)控制 RGB、BGR 或灰度，NCHW 或 NHWC，原尺寸、拉伸或等比例填边，填充值和一次比例缩放。`transforms.json` 记录每张图的原尺寸、缩放尺寸和四边填充。可调用 `rknn_bridge.preprocessing.restore_boxes(boxes, transform)` 把 xyxy 框映射回 EXIF 校正后的图像。此处覆盖前处理与框坐标还原，未做具体检测头的解码、NMS 或 mAP 验收。

分别生成校准、选优、留出三份独立的 NPY 清单，用校准清单生成 PTQ 配方，搜索时指定 `--preprocess examples/preprocess/detector.json`。已有的 NPY 应已按合同处理，程序只核对形状、类型和同目录合同。不要再通过 SDK 的 `std` 重复缩放。[PCM16 合同](../examples/preprocess/frame-energy.json)取单声道 16 kHz 录音的首个完整 1 秒，切成 50 帧，每帧 320 点。

### 把分类头放到 CPU

```console
rknn-bridge split build/digits/ptq.json --prefix encoder/hidden --reason "在 ARM 上独立调试分类头" --group "encoder/*" --validation build/digits/validation.txt --holdout build/digits/holdout.txt --holdout-labels build/digits/holdout-labels.json --budget 3 --max-rmse logits=0.02 -o build/split
```

切点须能分为单一静态 float32 中间张量。跨越边界的旁路、多输出边界和不支持的类型会被拒绝。每一轮搜索都将 NPU 前缀的输出送进 ONNX Runtime 尾图，比较整个模型的最终结果。`split.json` 记录切点、原因、两段的指纹和独立复核。这里的理由由操作者提供。此例没有证明切图更快，时延需要在目标设备上测量。

## 3. 板端编译与二进制对账

把 [native_runner](../rknn_bridge/native_runner) 目录复制到开发板。准备 C++17、CMake 3.16 及以上、pkg-config、OpenSSL 和 jsoncpp 开发包，以及与板端运行时匹配的 [Rockchip 头文件](https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/rknpu2/runtime/Linux/librknn_api/include/rknn_api.h)。下例在板端执行，环境变量指向实际路径。整图运行可以省略 `-DORT_ROOT`，切图需要含有 `include` 和 `lib` 的 [ARM64 ONNX Runtime](https://github.com/microsoft/onnxruntime/releases/tag/v1.18.1)。

```sh
cmake -S native_runner -B bin -DCMAKE_BUILD_TYPE=Release \
  -DRKNN_INCLUDE_DIR="$RKNN_INCLUDE_DIR" -DRKNN_LIBRARY="$RKNN_LIBRARY" -DORT_ROOT="$ORT_ROOT"
cmake --build bin -j 3
bin/bridge-audit digits/recommended.rknn digits-runtime.json
bin/bridge-audit audio/recommended.rknn audio-runtime.json
```

这里的 `digits/recommended.rknn` 和 `audio/recommended.rknn` 分别从开发机 `build/digits/search` 和 `build/audio/search` 复制。取回两个 runtime JSON 放在开发机 `build` 下，依次执行以下命令。

```console
rknn-bridge readback build/digits/search build/digits-runtime.json
rknn-bridge readback build/audio/search build/audio-runtime.json
rknn-bridge ship build/digits/search --holdout build/digits/holdout.txt --sample 1 -o build/fleet/stress
rknn-bridge ship build/audio/search --holdout build/audio/holdout.txt --sample 1 -o build/fleet/energy
rknn-bridge check-package build/fleet/stress
```

对账逐项检查二进制 SHA-256、输入输出数量、端口名、顺序、形状、布局、dtype、量化方式、scale 和零点。scale 按浮点存储误差容许 1e-6 相对偏差。编译侧端口来自固定版本的模拟器元数据，支持逐张量端口量化。超出适配范围时可能保守拒绝。每次对账写入 `readbacks`，当前结果写入 `readback.json`。回读不匹配时返回 3 并禁止装配。

单独核查历史产物也可以使用 `bridge-audit`。取回日志后执行下列命令重建配方的预期端口。此对账只能检查接口是否符合预期，不能证明两份权重等价，也不会签发验收戳。

```console
rknn-bridge audit-rknn build/digits/search/recommended.rknn --recipe build/digits/search/recommended.json --runtime build/digits-runtime.json --validation build/digits/validation.txt -o build/standalone-audit.json
```

## 4. 部署目录、留出回放与新输入

`ship` 重新检查验收戳、当前回读、模型和报告指纹，检查现场批次，最后原子发布一个新目录。目录含二进制、前处理合同、标签、所选留出样本、报告、C++ 运行器源码和 `stamp.json`。分类标签默认为类别编号，可用 `--labels` 传入 JSON 字符串数组。切图时会附带 `tail.onnx`。可直接在板上对部署目录运行 `cmake -S` 构建运行器。校验使用 SHA-256，可发现缺件和内容变化。它没有使用私钥签名，不能认证生成者身份。

重复使用 `--sample` 可选择多个编号，编号从 1 开始。省略时只封装第一组。要重复上表中的整批复核，将第 3 节的装配步骤替换成如下 Python 调用。已有输出必须换用新目录。

```python
from pathlib import Path
from rknn_bridge.deployment import ship

ship(Path("build/digits/search"), "build/full/stress",
     holdout="build/digits/holdout.txt", samples=range(1, 129))
```

将 `fleet` 复制到板上，执行 `bin/bridge-runner run fleet/stress run.json`。把结果取回开发机后验证。

```console
rknn-bridge board-check build/fleet/stress build/run.json --reference build/digits/digits.onnx --experiment build/digits/search -o build/fleet/stress/board-check.json
```

`full_holdout` 标明是否覆盖全部留出样本。样本顺序、模型指纹或参考图不符时拒绝比较。运行器按合同显式转置 NCHW 到设备要求的 NHWC，SDK 执行已编入模型的归一化。在测试的 2.3.2 环境中，直接按原始 NCHW 送入曾出现归一化报错，即使调用返回成功也必须复核输出。

0.9.0 的 `run` 会为每个大于 1,024 个元素的输出保存小端 float32 字节的 Base64 和 SHA-256。每次重放的大张量原始字节合计不超过 32 MiB，小张量沿用数值数组。工作台在装配前估算可选样本数，最多 128 个，板端重放日志上传上限为 64 MiB。超限时请减少编号。比较前还会核对元素数量、编码、数值有限性和 argmax。`infer` 和 `schedule` 仍保留精简输出。[512 × 512 逐元素复核](studio.md#大张量实测)

实测误差或新增错例超限时，命令返回 3，在包内写入 `board-block.json`。提供 `--experiment` 后，同时封锁验收戳一致的源实验，禁止重新装配与回灌。此标记独立于 `-o` 指定的报告，之后的成功复测也不会自动清除。工作台还会排除同一实验库中持有相同验收戳的副本。请修正方案并换用独立数据重新验收。

已复制到其他设备的包不会远程撤销。要让板上运行器执行相同门禁，须同步 `board-check.json` 和失败时的 `board-block.json`，并使用当前版运行器。运行器会检查验收戳、模型指纹、样本编号、误差门槛与新增错误数。哈希用于检查文件一致性，无法阻止持有写权限的人重做整套记录。

**使用新音频**。开发机执行 `rknn-bridge prepare-input build/fleet/energy build/audio/held.wav build/audio/clipped.wav -o build/incoming`。复制 `incoming` 到板上执行 `bin/bridge-runner infer fleet/energy incoming/inputs.json live.json`。媒体解码和填边由开发机按部署合同完成。C++ 只读取包内输入约定和指纹匹配的新张量。`live_inference` 不能充当 `board_replay` 留出报告。

**接收方没有开发板时**，可以重建已核验的配方。Toolkit2 2.5.0 在本次测试中拒绝对 `load_rknn` 导入的二进制直接初始化模拟器。默认部署包不复制源模型或校准集。开发机可提供原配方，或由发布者在装配时显式选择 `--include-simulator`。

```console
rknn-bridge replay-package build/fleet/energy --recipe build/audio/search/recommended.json -o build/pc.json
rknn-bridge ship build/audio/search --holdout build/audio/holdout.txt --include-simulator --sample 1 --sample 2 -o build/pc-energy
rknn-bridge replay-package build/pc-energy -o build/pc-two.json
```

以上两种方式都复用了封装的留出输入，报告中 `ran_packaged_binary=false`。PC 模式不会冒充板端实测，也不能绕过装配前的真实回读。含模拟器附件的目录包含 ONNX 权重和校准样本。普通部署包也有选中的输入张量和可能含路径的报告，分发前请检查授权和隐私。

### 单模型计时

把已经通过的 `board-check.json` 同步到板上的原包。使用与数值复核相同的运行器执行 `bin/bridge-runner bench fleet/stress profile-1.json`。新日志会校验 Linux 下运行器的文件摘要，重编或替换运行器需要重新复核。每轮用新的文件名。将可信日志带回开发机，按需要设置 P95 上限。

```console
rknn-bridge board-profile build/fleet/stress profile-1.json profile-2.json --max-p95-ms 2 -o profile.json
```

超限时仍生成报告，退出码为 3。相同的计时序列不重复统计。上限只约束单模型执行时延，不包括图像采集、文件加载和媒体前处理。

## 5. 同芯调度

![分核调度 50 轮，逐轮选择音频排队与运行时间，虚线表示 2 ms 预算](lab-timing.png)

在 `rknn-bridge voice-lab --library build/fleet` 的实验库里，勾选同级部署目录，填写顺序、掩码、预算和轮次，下载 `schedule.json` 放到目录同级。也可以用命令行生成。仅生成计划不会在板上执行。

```console
rknn-bridge schedule --entry build/fleet/stress 1 2 --entry build/fleet/energy 2 2 --rounds 50 -o build/fleet/schedule.json
```

同步目录到板端，执行 `bin/bridge-runner schedule fleet/schedule.json schedule-run.json`。取回结果放到计划旁边，执行以下命令。

```console
rknn-bridge check-schedule build/fleet/schedule.json build/fleet/schedule-run.json -o build/summary.json
```

核心掩码为 1、2、4、3 或 7。每轮每个模型执行包内第一组样本，线程就绪后同时开始计时。掩码有交集时按顺序排队，互不重叠可并发。超时按排队加运行总耗时判断，含必要的数据搬运与 CPU 尾图。模型加载另计。日志保留每轮时延，检查器复算超时轮次，发生超时时仍输出摘要并返回 3。

把第一条命令第二项掩码改为 1，可比较同核。实测音频平均排队时间从 0.3678 ms 降到 0.0496 ms，P95 总时间从 2.6279 ms 降到 2.2481 ms。分核后仍有 20/50 轮超时。该结果仅对应这两份模型、这些输入与当时的系统负载，调度器不提供硬实时保证。

### 交替复测

另一次分核运行有 47/50 轮音频超时。为衡量波动，固定两份模型和样本，交替运行 10 组。奇数组先同核再分核，偶数组顺序相反。每次重新加载，每组每种安排运行 50 轮，计入首轮。只变更核心掩码，两个任务都用 2 ms 预算。

| 任务 | 核心掩码 | 平均排队 | P95 总时延 | 超时轮数 |
| --- | --- | ---: | ---: | ---: |
| stress 同核 | 1 | 0.0903 ms | 0.7610 ms | 0/500 |
| stress 分核 | 1 | 0.1000 ms | 0.6644 ms | 0/500 |
| energy 同核 | 1 | 0.3758 ms | 3.5942 ms | 500/500 |
| energy 分核 | 2 | 0.0821 ms | 3.0205 ms | 339/500 |

P95 取 500 个总时延升序排列的第 475 个值。分核后每组音频仍有 25 至 50 轮超时。排队缩短并不能保证总耗时达标。图里第 8 组两种安排均超时 50 轮。

![切换任务和复测组，查看同核分核超时次数](lab-pairs.png)

先在 PC 上准备同级的 `same.json` 与 `schedule.json`，后者沿用上方命令。同步整个 `fleet` 和 [schedule_pairs.py](../rknn_bridge/schedule_pairs.py) 到板上，在板端用 Python 3.8 以上运行脚本。只使用标准库和本地编译的 C++ 运行器。

```console
rknn-bridge schedule --entry build/fleet/stress 1 2 --entry build/fleet/energy 1 2 --rounds 50 -o build/fleet/same.json
```

```sh
python3 schedule_pairs.py bin/bridge-runner fleet --pairs 10 -o fleet/pairs
```

将 `pairs` 原样取回 `build/fleet`，执行以下命令。检查器要求成对日志、模型验收戳、计划、预算、轮数与交替顺序一致，重新计算每轮超时。任一任务有超时都返回 3，同时写出完整对照。工作台 `--library build/fleet` 会从原始记录重算同一结果。

```console
rknn-bridge compare-schedules build/fleet -o build/comparison.json
```

没有开发板也能下载[这次复测的逐轮时延](benchmarks/schedule-pairs.csv)，安装当前项目后运行 `python -I tests/evidence_smoke.py`。它复算 CSV 里的超时、均值和 P95，并核对工作台数字。CSV 只含时延和顺序，不能替代原始设备日志做模型身份核验。

## 6. 现场数据回灌

```console
rknn-bridge ingest build/audio/search build/audio/held.wav --resume-budget 2
rknn-bridge ingest build/audio/search build/audio/clipped.wav --resume-budget 2
rknn-bridge ingest build/audio/search build/audio/clipped-2.wav --resume-budget 2
rknn-bridge library --library build/audio
```

三条 WAV 都由脚本生成，分别是正弦波和两段频率、幅度不同的近满幅方波。第一次通过，后两次各返回 3。`--labels` 可传按原媒体文件名索引的分类标签。原来有分类门禁的实验缺少现场标签时不能判定通过。

| 批次示例 | PC RMSE | 判定 |
| --- | --- | --- |
| `B-5e0e044e737e816c` | 0.00085111 | 通过 |
| `B-ac1e374d267a4707` | 0.35691198 | 拒绝，追加 2 次编译 |
| `B-a1ece453d0dae18d` | 0.32732060 | 拒绝，沿用上一轮结果，再追加 2 次编译 |

批次编号由产物和有序张量指纹产生，重新编译可能改变编号。拒绝与校准、选优、留出、既有批次或同批重复的样本。用均值、标准差、极值和相邻元素平均绝对差计算相对校准分布的偏移，默认取标准化距离大于 3 的样本。这个提示不参与选优。判断是否通过仍按实际误差、标签和原门槛。

每批仅按冻结配方重建一次。失败后从已有 Pareto 前沿扩展未测试的组合。第一批方波触发 T03、T04，前沿从 T00、T02 变为 T00、T02、T04。第二批方波继承这一前沿，从 T04 扩展出 T05 和 T06。两次续搜分别记账。复算器逐批检查原验证集指纹、已试组合、父试验和前沿。历史不一致时中止，组合穷尽时提前停止。

续搜过程只挂载原校准与选优数据。新批次已经用于发现问题，不能再拿来证明新方案合格。旧实验禁止再次装配，候选需另备独立留出集复核。已复制到设备的旧包不会自动撤回。

```console
rknn-bridge ask "这批现场数据通过了吗，续搜沿用哪些前沿？" --record B-a1ece453d0dae18d
```

## 7. 按样本号核对模拟器与板端

`evaluate --export-artifacts` 同时保留评估所用的两份二进制及各自的端口。指定 `--class-labels` 时还会写出 `candidate-top2.csv` 和 `baseline-top2.csv`，报告绑定文件哈希、样本数和并列数。以下为压力模型的全部 245 张测试图。

```console
rknn-bridge evaluate build/digits/search/recommended.json --against build/digits/ptq.json --validation build/digits/test.txt --class-labels build/digits/labels.json --export-artifacts build/binary -o build/test.json
rknn-bridge board-probe build/digits/search/recommended.json --validation build/digits/test.txt --report build/test.json --fallback-layout NCHW --all -o build/binary/probe
```

将 `binary` 同步到板上。运行以下两条诊断命令，随后取回两个 JSON。诊断允许查看拒绝推荐的产物，不能把它加入部署或调度。

```sh
bin/bridge-audit binary/candidate.rknn candidate.json binary/probe/probe.json
bin/bridge-audit binary/baseline.rknn baseline.json binary/probe/probe.json
```

```console
rknn-bridge board-compare build/test.json --probe build/binary/probe/probe.json --candidate build/candidate.json --baseline build/baseline.json --top2-dir build/binary --max-new-errors 0 --max-top1-ties 0 -o build/board-compare.json
```

`board-compare` 在 PC 核对 `artifact_verified`、探针指纹、源输入、板端端口和样本顺序。`--top2-dir` 读取同一次评估的模拟器分数。`--max-new-errors` 只统计浮点答对而板端候选答错的样本。`--max-top1-ties` 单独限制板端候选最高分并列的数量，缺少完整板端分数时无法通过。两项均可独立使用。任一项超限、只抽查部分样本或产物未绑定时，启用的门禁会先写报告，再返回 3。未启用门禁时仍可用 `--sample 106 --sample 238` 代替 `--all` 做诊断。

压力模型的这条命令返回 0。PTQ 在 PC 上把 9 排在 1 之前（0.62328 对 0.61016），在板上顺序相反（1 得 0.65608，9 得 0.52487）。候选在两端都答对 #106。这里没有并列，无法从最终分数定位到具体算子。

替换为 [CNN 审计](mnist-audit.md)中的 `auto-hybrid.json`、`ptq.json`、`test.txt` 和 `labels.json` 后，全量板端门禁返回 3。把 `board-compare.json` 与相应实验放在同一目录，在「板端错例复现」中可以直接输入 620、3559 或 6561。公开表中 `pc` 和 `board` 表示候选，`ptq_pc` 和 `ptq_board` 表示基线，`first_score`、`second` 和 `second_score` 对应第一名分数、第二名类别及其分数。两个数据集分别从 1 编号，输出是原模型分数，未作 softmax。
