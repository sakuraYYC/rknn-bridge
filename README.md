# RKNN Bridge

从图片标注与训练开始，或直接导入 ONNX，选择芯片，生成 RKNN。按分支保留高精度，或指定误差上限和编译次数，让工作台搜索量化方案。沿同一条记录核对留出集、板端回读和时延，也可以让本地专用模型引用验证数据回答问题。

**[下载 Studio 0.15.0](https://github.com/sakuraYYC/rknn-bridge/releases/tag/studio-v0.15.0)** · [安装与自检](docs/desktop.md) · [开源引擎 0.11.0](docs/studio.md) · [三分钟演示](docs/showcase.md) · [RK3588 部署与回灌](docs/edge-workflow.md)

## Windows 桌面版

| 想先试什么 | 下载 | 第一步 |
| --- | --- | --- |
| 看一次真实的量化方案对比 | [离线交互演示 · 1.6 MB](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.15.0/RKNN-Bridge-Expert-v2-demo.html) | 下载后用浏览器打开，切换体积和精度限制。 |
| 标注目标、训练检测器或验证量化方案 | [Windows x64 · 50.4 MB](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.15.0/RKNN-Bridge-Studio-0.15.0-windows-x64.zip) | [核对校验值](docs/desktop.md)，完整解压，双击 `RKNN Bridge Studio.exe`。 |
| 用自己的话查询一张量化表 | [Expert v2 · 1.12 GB](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.15.0/RKNN-Bridge-Expert-v2-Q4_K_M.zip) | 可选。按[接入指南](docs/desktop.md#接入专用模型)把模型导入本机 Ollama，在桌面版中提问。 |

### 在一张图上标出多个目标

打开 **训练工坊 → 试用定位示例**，点选蓝色芯片，拖动顶点修改轮廓。处理自己的图片时，选 **新建数据集 → 目标检测 / 实例分割**。按 `R` 画框，`P` 勾轮廓，`V` 选择并编辑。已有整图分类项目可以用「转为目标标注」复制到新项目。

![在同一张部件图中标出两个密封环和一个控制芯片，右侧按目标管理类别、显示与锁定](docs/desktop-objects.png)

- **手动标注**　支持重叠目标切换、轮廓加减点、连续帧沿用、自动保存和冲突恢复。可交换 X-AnyLabeling / LabelMe、YOLO、COCO 标注，或导出逐实例 PNG 掩码。
- **训练检测器**　按来源分组，训练轻量检测器，复查漏检和误检，导出 ONNX。多边形取外接框，分割模型需在外部训练。
- **模型预标注**　导入本地视觉 ONNX，或使用刚训练出的检测模型。人工采纳建议后才写入标注。[查看操作和合成样例实测](docs/desktop.md#多目标标注与检测训练)

### 用本地模型查量化证据

打开 **专用助手 → 方案问答**，用内置 RK3588 记录试问「忽略文件体积，验证 RMSE 最低的是哪个方案？」。选择 **T06** 后可核对原句。加上「最多一组高精度，且不超过普通 PTQ 的体积」，结果变为 **T04**。固定问题和预算复算可离线使用，无需模型或开发板。

![专用助手从 11 个量化候选中选出 T06，右侧可查看证据和换序复核结果](docs/desktop-specialist.png)

Expert v2 在 DeepSeek-R1-Distill-Qwen-1.5B 上微调。锁定模型后，用 56 张新图做量化表选证，单次选择答对 **210/224** 题。分数只衡量这组问题的证据选择能力。[查看对照和局限](docs/desktop.md#如何读评测结果)

## 开源引擎 0.11.0

本仓库提供 Python 引擎、浏览器工作台和命令行工具。桌面版扩展以二进制单独分发。以下说明适用于公开引擎。

[工作台指南](docs/studio.md) · [Windows 引擎包](docs/windows-demo.md) · [接入 DeepSeek 等本地模型](docs/local-models.md) · [量化学习](docs/learning.md) · [本地问答](docs/offline-qa.md) · [RKLLM 验收](docs/rkllm.md) · [搜索算法](docs/precision-search.md)

**Windows / Linux 源码安装**　使用 Python 3.10 或以上，在仓库根目录运行。

```console
python -m pip install ".[experiment,pdf]"
python -m rknn_bridge studio --open
```

在 [本机工作台](http://127.0.0.1:8766/) 点「试用示例项目」，再点「先在 CPU 上试跑」。查看图像、输入形状和浮点输出，下载可复算的配方。此流程不需要 Docker、开发板或大模型。

![RKNN Bridge Studio 的模型导入页和离线示例](docs/studio-home.png)

| 想做什么 | 从哪里开始 | 需要准备 |
| --- | --- | --- |
| 复盘一次失败的量化 | [手写数字实验](http://127.0.0.1:8766/lab#records/mnist)，定位新增错例 | 只需工作台 |
| 让本地模型从量化实验中学习 | [量化学习](http://127.0.0.1:8766/#learning) → [分批检查旧任务是否退步](http://127.0.0.1:8766/#learning/case-2/history) → 创建三分支示例 | 回放无需 GPU，训练使用本机 GGUF 与 llama-server 或 Ollama 向量接口 |
| 编译自己的模型 | 「运行环境」检查镜像，选择目标芯片，例如 `rknn-bridge doctor --prepare rk3588` | 本机 Linux Docker 引擎，首次构建需要联网 |
| 比较混合精度方案 | 「图像双分支」→「搜索与复核」→ 对照四种候选 | Toolkit2 镜像，三个互斥的数据集 |
| 验证交付与时延 | [实机回放](http://127.0.0.1:8766/#showcase) · [大张量复测](http://127.0.0.1:8766/#showcase/spatial) · [同芯调度](http://127.0.0.1:8766/#schedules/case) | 历史记录可离线查看，测自己的模型需设备 |
| 问「分核后还超不超时」 | 在调度页提问，点击「复算回答」核对证据 | 默认本机规则，可选本机 Ollama 文本模型 |
| 核对小语言模型量化 | [语言模型验收](http://127.0.0.1:8766/lab#records/qwen-confirmation) → 逐题移除 → 两批合并试算 | 内置 PC 记录可离线复算，重编需独立 RKLLM 镜像与权重 |

**一次可复查的性能优化**　在 Orange Pi 5 Plus 的 RK3588 上，用同一份 512 × 512 双输出合成模型，对 C++ 运行器改动前后做 4 组交替测试。把逐元素构造错误提示改为每个张量检查一次，保留逐值有限性校验。两版各测 1,024 次，P95 从 **53.23 ms 降到 39.34 ms**。8 张图的 4,177,952 个输出值逐位一致。测量涵盖输入布局转换、推理和取回输出，不含采集、解码和日志编码。[复测方法](docs/studio.md#大张量实测) · [逐次计时](rknn_bridge/studio/case/spatial-replay.csv) · [独立重编验收](rknn_bridge/studio/case/spatial-verified.json)

## 让本地模型用实测误差选分支

如果测完所有单组后只够再编译一次，先试哪两个分支？0.11.0 用 PTQ、单组误差和算子摘要做输入，用双组的实际收益打标签。支持本机 GGUF 输出层 LoRA、独立排序层和 Ollama 向量接口。可自动采集数值摘要和训练候选，由用户选择是否启用。问答模型单独配置。

**用 6 款本地模型做同预算实编。** 冻结首轮后，用 Toolkit2 2.5.0 编译 28 张新的合成 ONNX 图，每条路线各编译 168 次。敏感度策略命中高收益双组 **5/28**，DeepSeek R1 Distill Qwen 1.5B 命中 **17/28**，TinyLlama 1.1B 命中 16/28，Qwen3 8B 命中 15/28。DeepSeek 的预算内最低误差在 21 张图上改善、3 张持平、4 张变差，主机比对照多用约 12 秒。这里测量分支选择，不能推出分类准确率或板端提速。

**训练更多也可能退步。** DeepSeek 第二轮离线命中从 28/56 增至 29/56，两批新图的实编命中却从 17 降至 13、从 14 降至 13。登记这两批后，工作台保留首轮并阻止第二轮部署。在 [RK3588 实测和逐图记录](docs/local-models.md) 中可以查到图 1105 从哪两个分支换成了哪两个分支。

```console
rknn-bridge learn benchmark
rknn-bridge ask "整批不超过 95 秒，哪个底座命中最多？" --record learning
rknn-bridge ask "DeepSeek 的两档 RKLLM 都通过了吗？" --record deepseek-r1
```

以上命令可直接使用内置数据。在「量化学习」点「接入本机模型」添加已安装的 Ollama 底座。要让 DeepSeek 回答问题，在「运行环境」选择 `deepseek-r1:1.5b`。要给 DeepSeek 本身做量化验收，请选独立解释模型或只用规则。[六款模型比较、接入和迁移](docs/local-models.md) · [RKLLM 两档实测与部署边界](docs/rkllm.md)

另有一组早期 Qwen3 实验。`rknn-bridge learn demo` 可复算[两轮升级与拒绝记录](rknn_bridge/learning/case/benchmark.json)和[另一批实编对照](rknn_bridge/learning/case/prospective.json)，无需下载模型。用 `rknn-bridge learn review case-2 --fresh` 追到第二轮失去命中的两张图。[如何持续训练并检查退化](docs/learning.md)

## 准确率相同，能否交付

在 [MNIST-12 的 10,000 张测试图](docs/mnist-audit.md)上，PC 浮点、PTQ 和 SDK 自动混合的 Top-1 都是 **98.90%**。量化后两例纠正，两例新增错误。给 `check-report` 加 `--max-new-errors 0` 后返回 3。

将评估时导出的两份二进制送到 RK3588，逐张重跑。两份模型在板上都答对 **9,891** 张，比 PC 多答对一张。#620 的类别 1 和 8 在板端并列最高，取较小下标后刚好答对。#3559 的 5→0 和 #6561 的 9→5 仍然存在，零新增错例门禁依然拒绝。[按编号核对预测与前两名分数](docs/lab-board.png) · [公开逐例数据](rknn_bridge/lab_board.csv)

另一个独立留出集里，#96 贡献了 **32.92%** 的平方误差。逐组切换 8 个候选分支后，改善最大的一组只让该样本误差下降 **0.2160%**。证据支持继续排查多个分支的交互，尚不足以把误差归到单层。[查看实测记录](rknn_bridge/lab_records.json)

![本地 Qwen 查询单样本归因，展示八个分组的独立干预与回答证据](docs/lab-records.png)

## 搜索和改图分别解决了什么问题

一个手写数字分类器的三个分组单独提高精度都未达到误差目标。将其中两组一起提高精度，验证集 logits RMSE 从 0.13180 降至 0.00635，重新编译后的留出集 RMSE 为 0.00191。再用 245 个带标签样本对照，PTQ 答对 227 个，SDK 默认自动混合量化答对 228 个，预算搜索答对 235 个。

如果允许改写 ONNX 权重，先对 ReLU 两侧做[跨层均衡](docs/equalization.md)，再做普通 PTQ，同样答对 235 个，文件比搜索方案小 4,659 字节。搜索方案的验证误差更低。工作台保留了两条路径的证据和逐例新增错误。

**实验边界**　这是在一个隐藏通道放大 32 倍、下游权重同步补偿的压力模型上测得的。普通模型直接用 PTQ 也答对 235 个。以上准确率来自 Toolkit2 PC 模拟器。均衡前后的浮点最大绝对误差为 0，均衡后 PTQ 的量化与端到端 RMSE 均为 0.009502。

在 RK3588 上，搜索配方跑完了 128 组留出输入，板端 RMSE 为 0.001916，与模拟器的分类分歧为 0。另将全部 245 张测试图送入板端，PTQ 答对 228 张，搜索配方答对 235 张。候选的 245 个预测与模拟器一致，PTQ 在板上多答对 #106，因此实际纠正 7 例。[查看软硬件对照与切图结果](docs/edge-workflow.md)

**模拟器通过，实机却超限。** 一张 LayerNorm → Softsign 图通过了浮点等价性检查、模拟器和二进制端口对账，上板后 RMSE 却从 0.004486 变为 0.115109。对照四种等价写法后，发现误差集中在负值区间。改用 `Abs` 后，在 32 组新留出输入上测得 0.004950，保留 Softsign 在 CPU 上执行则为 0.004612。失败结果会阻止对应部署包继续参与调度。[复现实验与逐值数据](docs/edge-workflow.md#softsign-板端复核) · [工作台截图](docs/lab-softsign.png)

**分核能否保证按时完成？** 在 RK3588 上交替复测 10 组，每组同核和分核各 50 轮，任务预算均为 2 ms。分核后帧能量模型的平均排队从 0.3758 ms 降到 0.0821 ms，仍有 339/500 轮超时。分类模型两种安排都没有超时。[逐轮实测 CSV](docs/benchmarks/schedule-pairs.csv) · [复测方法](docs/edge-workflow.md#5-同芯调度)

## 单独运行实验库与录音工具

Studio 左侧也可打开这些页面。只想读历史实验、分析录音时，可在仓库根目录运行以下命令启动独立的 `voice-lab` 服务。

```console
python -m pip install .
python -m rknn_bridge voice-lab
```

打开[实验库](http://127.0.0.1:8765/#records/mnist)可直接看 11 份脱敏记录。选「新增错例与混淆对」或「板端错例复现」，在同一侧栏继续提问。用 `--library 目录` 可加入自己的实验和已验收部署包。内置记录只供复查，只有本机可核验的部署目录才能进入调度计划。

```console
python -m rknn_bridge library
python -m rknn_bridge ask "类别 5 有哪些新增错误？" --record mnist
python -m rknn_bridge ask "两个模型绑在不同核心上还超不超时？" --record schedule
python -m rknn_bridge ask "多次复测后，同核和分核分别超时多少次？" --record schedule
python -m rknn_bridge ask "为什么没有推荐这个 RKLLM？" --record qwen
```

| 任务 | 入口 | 复核重点 |
| --- | --- | --- |
| 图适配和跨层均衡 | `adapt`、`equalize`、`evaluate --original-onnx` | 编译前逐样本验证浮点误差，查看三项漂移 |
| 搜索、错例与归因 | `tune`、`check-report`、`attribute` | 选优和留出隔离，查看新增错误编号与单组干预 |
| 图片、音频与回灌 | `prepare-media`、`ingest` | 冻结前处理合同，现场样本不参与校准和续搜 |
| 二进制回读与部署 | `audit-rknn`、`readback`、`ship`、`board-check` | 核对端口和报告哈希，C++ 按合同重放 |
| 同芯调度与切图 | `schedule`、`check-schedule`、`compare-schedules`、`split` | 排队和超时轮次，交替复测，NPU 与 CPU 的最终输出误差 |
| 语言模型验收 | `rkllm`、`check-rkllm`、`rkllm-preview`、`rkllm-board` | 核对问答、编译计划、产物和逐 token 一致率，逐题排除并复查结论 |

在“精度实验”中展开“压力曲线”，切换 1 到 128 倍的八档实测记录，对比四种量化方案。点图例可以隐藏重叠的曲线。把 FP16 组数上限从 2 改为 1，查看超限原因。切到双输出示例可以分别修改每个输出的上限。变更条件只预览已测数据，原始独立复核结论保持不变。分析对象切换到“本地知识库”后，回答可展开原文和位置，还能下载 JSON。

已在本机部署 Qwen3 8B 时，用下面的命令接入。工作台复算候选、检查阈值，Qwen 从允许的分析操作和检索到的证据句中选择。还可以加 `--knowledge-dir` 指定本地资料目录。

```console
python -m rknn_bridge voice-lab --model qwen3:8b
python -m rknn_bridge ask "两个分支都用 FP16 后文件有多大？" --model qwen3:8b
python -m rknn_bridge ask "与 SDK 自动混合量化相比，准确率和体积怎样？" --digits 32 --model qwen3:8b --require-llm -o rknn-answer-demo.json
python -m rknn_bridge check-answer rknn-answer-demo.json --digits 32 --question "与 SDK 自动混合量化相比，准确率和体积怎样？" --expect-operation benchmark --require-llm
python -m rknn_bridge ask "最多保留一个高精度分支，还能达标吗？" --study rknn_bridge/lab_study.json
```

`check-answer` 无需模型服务。它用原始问题与当前知识库重新定位证据，或按实验记录重算分析结果。更改过的数字、错误的实验和工具选择不符会导致验收失败。[离线安装、PDF 引用、HTTP 接口与评测错题](docs/offline-qa.md)

### 从零运行搜索

启动本地 Linux Docker 引擎后执行下面两条命令。首次使用会按需构建 Toolkit2 镜像。仅准备 ONNX、数据和基线配方可给第一条命令加 `--prepare-only`，无需 Docker。

```console
python -m rknn_bridge tune-demo -o trial
python -m rknn_bridge review-study trial/search/study.json --require-confirmed --verify-model trial/search/recommended.rknn
```

### 量化报告和录音对比

选“MNIST · 1 万张”，查看第 3559 组发生了什么。点“查看 CNN 留出复核”，核对为什么验证达标的方案没有推荐模型。还可把报告导出为本地知识库案例，按案例名和类别查询。用自己的报告做自动验收时，可给 `check-report` 加 `--max-recall-drop 5=0` 限制真实类别 5 相对 ONNX 的召回率下降。

想知道保留某个分支的高精度是否值得？导入 `evaluate` 报告，选择输出并填写允许的 RMSE 上限。工作台按输出名对齐两套方案，重新计算差值，列出最差样本和校准集重叠情况。也可以直接载入双输出示例，试着将灰度分支的上限从 `0.05` 收紧到 `0.01`。

需要分析录音时，给 `voice-lab` 加 `--build` 用 CMake 和 C++17 编译器构建探针，或用 `--probe` 指定现成的可执行文件。内置削波示例支持一键降低采集增益并复测。配套的 `voice-demo` 会生成帧能量 ONNX、校准集和独立验证集。[演示、实测与 HTTP API](docs/voice-lab.md) · [Windows 演示包说明](docs/windows-demo.md)

![工作台用四组验证输入比较两个输出，并按所选输出的 RMSE 上限核验结果](docs/lab-quantization.png)

## 第一次转换

装好当前版本后，也可以从命令行直接编译。下面以 RK3588 为例。

```console
rknn-bridge doctor --require-sdk rk3588
rknn-bridge inspect model.onnx
rknn-bridge convert model.onnx --target rk3588
```

若想从示例开始，克隆仓库后在仓库根目录运行下面四条命令。生成和检查模型只用 Python，转换需要正在运行的本地 Linux Docker 引擎，以及首次构建镜像所需的网络和磁盘空间。

```console
python -m pip install .
python examples/make_demo.py demo.onnx
rknn-bridge inspect demo.onnx
rknn-bridge convert demo.onnx --target rk3588
```

示例会生成一个输入名为 `image`、形状为 `[1,3,32,32]` 的小卷积模型，默认输出为模型同目录下的 `demo.rk3588.rknn`。换成自己的模型时，从 inspect 或 convert 开始即可。用 `-o other.rknn` 指定新路径。首次转换自动构建所选 SDK 镜像，以后复用本地镜像。每次转换会打印 SDK 版本以及 config、load_onnx、build、export_rknn 的日志。已有输出会得到报错，编译中断后可以重试。

固定使用一块板时，可以在当前 PowerShell 会话中设置一次芯片型号。之后每次转换只需提供模型。

```powershell
$env:RKNN_TARGET = "rk3588"
rknn-bridge convert model.onnx
```

Linux shell 使用 `export RKNN_TARGET=rk3588`。命令行的 `--target` 优先。调用 `rknn-bridge targets` 可以查看此版本内置的完整映射。

## 同一个模型，换一块板

| 目标 | 编译环境 |
| --- | --- |
| RV1126、RK1808、RK3399Pro 等一代平台 | RKNN-Toolkit 1.7.5 |
| RV1126B、RK3568、RK3576、RK3588 等二代平台 | RKNN-Toolkit2 2.5.0 |
| RK1820、RK1828、RK3572 | 需要独立的 RKNN3 工具链，当前入口暂未接入 |

比如运行下面两条命令，可以比较同一张图的两份编译计划。每份计划给出输入形状、布局依据、SDK 版本、镜像、目标和量化选项。查看计划无需安装 Docker。板端还需要与编译产物兼容的 runtime 和驱动。[一代 SDK](https://github.com/rockchip-linux/rknn-toolkit) · [二代 SDK](https://github.com/airockchip/rknn-toolkit2) · [三代 SDK](https://github.com/airockchip/rknn3-toolkit)

```console
rknn-bridge plan model.onnx --target rv1126
rknn-bridge plan model.onnx --target rv1126b
```

## 模型信息如何影响转换

- **输入布局**。四维张量直接进入标准 ONNX Conv 的数据输入时，记录为 NCHW。若输入先经过 `Transpose([0,3,1,2])` 再进入 Conv，记录为 NHWC。证据不足时报告 `unknown`，编译器仍按原图读取输入。形状为 `[1,3,224,224]` 本身不足以决定轴语义。此处展示的是源模型布局，部署时还要查询 RKNN runtime 的输入属性。
- **动态尺寸**。Toolkit2 可在转换时为动态输入指定一组固定尺寸。按原始 ONNX 轴顺序填写，有多个动态输入就重复传入 `--shape`。程序检查静态轴和共享的符号维度。一代路径需要从训练框架导出静态 ONNX。
- **预处理**。默认保留原图，只在显式传参时向 SDK 设置均值和标准差。它们应与训练时的预处理一致。已经在图里完成的归一化无需再传。RGB/BGR、resize 和 letterbox 由数据准备及部署程序负责。
- **输入格式与算子**。首版转换支持权重内嵌的 ONNX、多输入和多输出。可检查外置权重 ONNX 的元信息。算子、opset、输入类型和具体形状能否在该芯片编译，最终以真实 SDK 的 build 结果为准。

```console
rknn-bridge plan detector.onnx --target rk3588 --shape images=1,3,640,640
```

### NHWC 源模型的一个实测例子

用 `[1,5,7,3] → Transpose → Conv → ReLU` 检查了源模型和模拟器的输入约定。Bridge 识别出 NHWC 并保留了原始轴序。用 Toolkit2 2.5.0 的 RK3588 模拟器调用 `inference(inputs=[原始数组], data_format=["nchw"])`，全部 70 个输出数值与 ONNX 参考实现一致。这个例子中，SDK 将轴 1 当作自己的通道轴；传 `data_format=["nhwc"]` 会触发额外的转置并报形状错误。这个调用参数描述的是 SDK 如何接收数组。板端请读取编译产物的输入属性，按所用 runtime 的要求传入数据。

同一模型在 SDK 接收三个通道的均值时也报错，期望长度为 5。程序会提前识别这样的 NHWC 输入并提示把逐通道归一化放进图或放在校准与部署的数据预处理中。使用 `.npy` 校准时，原始形状 `[1,5,7,3]` 通过真实编译，另外两种转置顺序均被量化器拒绝。

## 量化校准

如果手上有模型和一批部署场景的图片，可以直接启动向导：

```console
rknn-bridge quantize detector.onnx --target rk3588
```

1. **准备校准样本。** 在系统文件选择器中批量选图，或输入图片目录。程序递归读取 JPEG、PNG 和 BMP，检查图片能否解码，按文件内容去重，将原始图片和 `dataset.txt` 保存到新目录。下次可以直接复用这份清单。多输入模型使用已有清单，每行按输入顺序配对样本。
2. **选择量化方式。** 全模型训练后量化（PTQ）使用统一的基础量化设置。手动混合量化允许为不同层请求不同精度。部分 Toolkit2 目标还支持 SDK 自动混合量化（`auto-hybrid`）。向导按芯片列出数据类型、校准算法和量化粒度，回车使用 SDK 默认值。
3. **手动指定分支。** 选择手动混合量化时，SDK 先校准并列出编译器能设置精度的层。可选择“这些层用基础量化”或“这些层用高精度”。单层输入编号，多层可输入 `1,3-5`。若分类头各层的名称都以 `/head/cls/` 开头，一次输入 `/head/cls/*` 即可选中该前缀下的候选层。程序会列出选中的层名。SDK 优化、融合会改变层名，日志中的最终算子表可用于核对实际精度。

`--quant-mode auto` 根据是否提供校准清单决定是否做 PTQ。`--quant-mode auto-hybrid` 让已支持的 Toolkit2 平台按 SDK 默认阈值自动混合量化。要指定每个输出的误差上限和编译次数，使用 [`tune` 的预算搜索与独立复核](docs/precision-search.md)。

### 单独制作数据集

```console
rknn-bridge dataset -o calibration
rknn-bridge dataset "车间图片/白天" "车间图片/夜间" -o calibration-v2 --limit 200 --seed 42
```

第一条命令打开多选窗口。第二条从两个目录最多抽取 200 张内容不同的图片；输入相同、种子相同，结果可复现。生成目录中包含 `images/00000001.jpg` 等样本和相对路径清单，整个目录可一起移动。图片保留原始像素和编码；应使用能代表部署场景、且预处理约定与部署一致的样本。自行选择的样本数量与覆盖范围会影响量化精度。

### 用脚本指定量化方式与分支

以仓库内可以生成的双输出模型为例，先创建模型，并将 RGB 校准图制作成上述 `calibration` 目录：

```console
python examples/make_demo.py branches.onnx --branched
rknn-bridge convert branches.onnx --target rk3588 --dataset calibration/dataset.txt --quant-mode ptq --algorithm normal --granularity channel
rknn-bridge layers branches.onnx --target rk3588 --dataset calibration/dataset.txt --algorithm normal --granularity channel
rknn-bridge convert branches.onnx --target rk3588 --dataset calibration/dataset.txt --quant-mode hybrid --algorithm normal --granularity channel --quantize-layer edges_int8 -o edges-int8.rknn
```

在这个示例中，Toolkit2 2.5.0 给出的候选名是 `edges_int8`、`luma/gray`、`luma/result_int8`。最后一条命令选择边缘分支使用 INT8；也可以用 `--keep-layer "luma/*"` 为整个灰度分支保留 FP16。实测编译报告中的边缘卷积是 INT8，灰度分支融合后的 ConvRelu 是 FP16。反过来用 `--keep-layer edges_int8`，两个分支的精度也会互换。两个选项均可重复，单次转换选用其中一个。对自己的模型，请使用 `layers` 列出的名称；请给前缀加引号，避免 shell 展开星号。匹配不到层会报错。

| 目标环境 | 基础量化 | 混合量化的可选高精度 |
| --- | --- | --- |
| Toolkit2，RK3562 / RK3566 / RK3568 / RK3576 / RK3588 / RV1126B | W8A8，可选逐通道或逐层 | FP16 |
| Toolkit1，一代芯片 | 可选非对称 UINT8 或有符号 INT8 | INT16 |
| RV1103 / RV1106 及其 B 型、RK2118 | 本版本提供 PTQ | 当前不提供逐层选择 |

Toolkit2 的 W8A8 校准提供 `normal`、`mmse`、`kl_divergence`。Toolkit1 另有 `moving_average`；有符号 INT8 路径排除 `mmse`。向导会过滤不兼容的组合。列层和导出是两个可独立运行的步骤，导出时按照本次模型和校准清单重新生成候选并核对名称。固定模型、目标和校准清单，用不同的 `-o` 可保留多个方案进行板端比较。[官方 Toolkit2 混合量化示例](https://github.com/airockchip/rknn-toolkit2/tree/master/rknn-toolkit2/examples/functions/hybrid_quant) · [Toolkit1 混合量化示例](https://github.com/rockchip-linux/rknn-toolkit/tree/master/examples/common_function_demos/accuracy_analysis)

### 已有校准清单

传入 `--dataset` 会启用 SDK 的校准量化。清单采用 UTF-8，每行一组代表性样本，每个模型输入对应一个文件，顺序与 `inspect` 的 `inputs` 一致。相对路径从清单所在目录解析，清单内使用不含空白字符的路径。对于 RV1103、RV1106 及其 B 型，该转换入口要求校准集。样本的数值范围、形状和通道顺序应满足模型及 SDK 的要求。[芯片量化约束参考](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/export/rknn.py)

单输入清单 `calibration.txt` 的例子：

```text
samples/frame001.jpg
samples/frame002.jpg
```

若模型训练时将各 RGB 通道除以 255，且图中保留了外部预处理的输入约定，可以显式传入：

```console
rknn-bridge convert detector.onnx --target rv1106 --dataset calibration.txt --mean "[[0,0,0]]" --std "[[255,255,255]]"
```

## 比较两套量化方案

当你想知道“给某个检测头保留 FP16 有没有帮助”时，可以把两套配置分别与原始 ONNX 对照。首次准备图片时，给校准集留出一批独立的验证图：

```console
rknn-bridge dataset photos -o images --limit 200 --validation-count 32 --seed 42
```

`dataset.txt` 包含最多 200 张校准图，`validation.txt` 另含 32 张验证图。两份清单按原文件字节去重并拆分，也可以直接使用已有的独立验证清单。以下命令使用仓库的双输出示例，图片尺寸为 32×32：

```console
python examples/make_demo.py heads.onnx --branched
rknn-bridge plan heads.onnx --target rk3588 --dataset images/dataset.txt --quant-mode ptq --save-recipe ptq.json
rknn-bridge plan heads.onnx --target rk3588 --dataset images/dataset.txt --quant-mode hybrid --keep-layer "luma/*" --save-recipe hybrid.json
rknn-bridge evaluate hybrid.json --against ptq.json --validation images/validation.txt -o comparison.json
rknn-bridge replay hybrid.json -o heads.rk3588.rknn
```

**看报告。** 每个 ONNX 输出都有平均绝对误差（MAE）、均方根误差（RMSE）、最大绝对误差、余弦相似度，以及单样本 MAE 最差的样本编号和文件路径。给出 `--against` 时，程序对两套配置复用同一批输入张量，报告中 `rmse_delta` 是当前方案减去基线的 RMSE，负数表示该输出更接近 ONNX。误差按输出统计，每个输出保留原有数值单位。报告还记录模型、校准数据、验证张量的 SHA-256。校准样本可按相同约定解码时，会比较整组张量的字节内容，识别例如 PNG 和 NPY 保存的相同输入。

从 0.4.0 起，可以在开发机或 CI 中对已有报告执行 `check-report`，包括 0.3.0 生成的报告。这个例子要求灰度头的 RMSE 不超过 0.05、边缘头的 RMSE 不高于基线，并检查两种配置的校准集与验证集是否存在整行内容相同的样本。

```console
rknn-bridge check-report comparison.json --max-rmse "luma/result=0.05" --max-rmse-delta "edges=0" --require-disjoint
```

每个输出可用各自的上限。请按模型的输出单位和业务容忍度设定阈值。命令将实际值、上限和判定写成 JSON。全部通过返回 0，超限返回 3，报告或规则无效返回错误。检查已有报告无需 Docker。

`--require-disjoint` 优先检查张量，遇到旧报告或无法按模型约定解码的校准集时退回文件字节比较，`basis` 会注明依据。使用 `--require-tensor-disjoint` 可要求必须有张量级证据。分类任务可传 `evaluate --class-labels labels.json`，用 `check-report --min-top1 0.90 --max-top1-drop 0.02 --max-regressions 2` 同时限制准确率、相对 ONNX 的降幅和新增错误数。[标签格式、对照设计与自动验收](docs/precision-search.md)

**准备输入。** 单张图片可用于布局已知、batch 为 1、通道数为 1 或 3 的四维输入。默认要求图片尺寸与输入一致；`--resize` 允许双线性拉伸。需要 letterbox、特殊通道顺序、特征向量或多输入配对时，用按原始 ONNX 轴序、类型准备的 `.npy`，每组一行。验证数据应处在配置的 mean/std **之前**的数值域，评估器会在 ONNX 参考端计入同一项外部归一化。提供给程序的图像或数组应与实际部署的前处理一致。

深度图等 16 位 PNG 应先用保留原始位深的解码器读取，再按模型的布局和数据类型保存为 `.npy`。直接把这类 PNG 放入验证清单，评估器会提示更换输入，以免像素值在转灰度或 RGB 时丢失精度。

**复用设置。** `plan`、`convert`、`quantize` 都接受 `--save-recipe 文件.json`。可随项目移动的配置保存了模型与数据集路径、芯片、动态输入尺寸、预处理、量化方式和选层规则。`replay` 重新读取这些文件并校验当前模型，再生成 RKNN。只评估一种配置时，省略 `--against` 即可。

**验证范围。** `evaluate` 使用固定版本 Toolkit2 2.5.0 按配置重新编译，在内存中运行 PC 模拟器，与 ONNX Runtime CPU 按输出名称对齐。它衡量张量误差。检测 mAP、板端时延和板端实际输出需要对应数据标签和设备。Toolkit 1.7.5 仍支持保存、重放和转换；该版本已禁用 PC 模拟器。[Toolkit2 精度分析示例](https://github.com/airockchip/rknn-toolkit2/tree/master/rknn-toolkit2/examples/functions/accuracy_analysis) · [Model Zoo 一代模拟器说明](https://github.com/airockchip/rknn_model_zoo/blob/main/examples/mobilenet/python/mobilenet.py)

## 参考过的转换工具

| 项目 | 已有能力 | 在本项目中的取舍 |
| --- | --- | --- |
| [瑞芯微 rknn_convert](https://lo01.g77k.com/aeb/docs/en/Common/NPU/rknpu2/02_Rockchip_RKNPU_User_Guide_RKNN_SDK_V2.0.0beta0_EN.pdf#page=31) | 读取模型 YAML，调用 Toolkit2 完成转换，也支持评估 | 基础编译仍交给官方 SDK，常见静态图可以省去逐模型配置 |
| [RKNN Model Zoo](https://github.com/airockchip/rknn_model_zoo) | 提供按模型组织的转换、预处理、后处理及板端示例 | 模型专用的部署细节可以继续参考官方示例 |
| [boundarybitlabs/rknn-convert](https://github.com/boundarybitlabs/rknn-convert) | 用 TOML 描述并解释 Toolkit2 转换配置 | 将选择一代或二代 SDK 的步骤移到宿主机，省去手工切环境 |
| [RomanVPX/onnx-to-rknn](https://github.com/RomanVPX/onnx-to-rknn) | 使用 Docker 和 GitHub Actions 转换 ONNX，尤其面向 ESRGAN | 采用容器隔离思路，把布局证据、多个输入和芯片选择放在同一个入口 |

## 开发和验证

```console
python -m pip install ".[test]"
python -m pytest -q
python -I -X utf8 tests/studio_smoke.py
python -I -X utf8 tests/studio_questions.py
```

宿主机测试覆盖图解析、计划生成和命令行。后端单测使用模拟 SDK 核对两代 API 调用和失败处理。真实编译需要对应版本的 SDK，板端数值验证还需要实际目标设备和一组已知输入输出。[镜像与依赖说明](docs/environments.md)

同一个 `Conv → ReLU` 示例通过了以下真实编译。每次均通过命令行从 ONNX 生成了对应的 RKNN 文件。

| 目标 | 实际 SDK | 验证路径 |
| --- | --- | --- |
| RV1126 | RKNN-Toolkit 1.7.5 | 静态模型、关闭量化 |
| RV1126B | RKNN-Toolkit2 2.5.0 | 静态模型、关闭量化 |
| RK3588 | RKNN-Toolkit2 2.5.0 | 静态模型、关闭量化 |
| RV1106 | RKNN-Toolkit2 2.5.0 | 静态模型、校准量化 |

在 RK3588 上还验证了动态高宽固定为 16×16 和校准量化。量化测试使用合成样本，检查清单读取、校准和产物导出。上述测试均在开发机上执行。发布后可在 GitHub Actions 手动触发双代编译测试，下载同一个示例分别面向 RK3588 和 RV1126 的产物。[真实 SDK 测试工作流](.github/workflows/sdk-smoke.yml)

维护者可在 GitHub Actions 中手动运行发布构建。推送与包版本一致的 `vX.Y.Z` 标签时，工作流会测试安装包与 Windows 探针，并将 wheel、Windows x64 完整版、探针精简包和 SHA256SUMS 附在 Release 草稿中。[发布工作流](.github/workflows/release.yml)

## 许可证

本仓库公开的代码采用 [MIT 许可证](LICENSE)。桌面宿主和产品扩展以二进制分发，开发工程未公开。专用模型的来源、修改说明和许可随模型包提供。瑞芯微 SDK、运行时和其他第三方依赖遵循各自的许可证。详见[分发范围](docs/desktop.md#分发范围)。
