# 让自己的本地模型参与量化

RKNN Bridge 0.11.0 把三个工作分别配置。可以让 DeepSeek 负责分支选择、让 Qwen 读验收记录，也可以互换角色。给语言模型本身生成 RKLLM 产物另走一条链路。

| 要做的事 | 入口 | 模型能改变什么 |
| --- | --- | --- |
| 看懂一次实验 | 「运行环境」选择本机 Ollama 模型 | 选择只读工具和本地资料。Python 计算指标和结论 |
| 省下一次无效试编 | 「量化学习」登记并选择底座 | 训练输出层增量或独立排序层，影响首次双分支的选择 |
| 量化语言模型本身 | [RKLLM 预检、编译与装配](rkllm.md) | 独立环境对比 FP32 和量化 logits，按留出文本验收 |

## 无需权重，先用两分钟看证据

在 [Studio 量化学习](http://127.0.0.1:8766/#learning) 展开「六款本地模型实测」。点「逐图核对分支与误差」，选择 DeepSeek 第二轮、上一版 DeepSeek 和丢失命中。可以看到首批有 5 张图丢失命中，另有 1 张新增命中。切至独立复验，丢失的图号是 2106、2107、2110。

在[实验库](http://127.0.0.1:8766/lab#records/learning)问「整批不超过 95 秒，哪个底座命中最多？」。按这次主机实测，TinyLlama 在 91.434 秒内命中 16 次。取消时间限制后，DeepSeek 首轮命中 17 次。时间包含本地辅助推理及主机编译，不宜直接当作另一台机器的预算。

```console
rknn-bridge learn benchmark
rknn-bridge learn benchmark --details
rknn-bridge ask "图 1105 的首选分支换成了哪一组？" --record learning -o graph-answer.json
rknn-bridge check-answer graph-answer.json --record learning --question "图 1105 的首选分支换成了哪一组？" --expect-operation learn_graph
```

![本地主机六款底座的等预算实编](learning-models.png)

### 真实编译数据

先在相同的 175 组训练组合上拟合，各用另外 175 组独立组合复测。再冻结各首轮版本，用 Toolkit2 2.5.0 编译 28 张新的合成 ONNX 图，种子 1104–1131。每条路线各用 168 次编译。对每张图先量化整图，再分别测单组，最后只允许尝试一个双组。下面的命中数由最后这次实编计算。

| 首轮底座 | 训练方式 | 命中 / 28 | 预算内平均误差比 ↓ | 改善 / 持平 / 变差 |
| --- | --- | ---: | ---: | ---: |
| 敏感度对照 | 无学习 | 5 | 0.8258 | — |
| DeepSeek R1 Distill Qwen 1.5B | 输出层 LoRA | **17** | **0.6080** | 21 / 3 / 4 |
| TinyLlama 1.1B | 输出层 LoRA | 16 | 0.6265 | 21 / 3 / 4 |
| Qwen3 8B | 输出层 LoRA | 15 | 0.6325 | 19 / 4 / 5 |
| Qwen2.5 3B | 独立排序层 | 13 | 0.6574 | 19 / 4 / 5 |
| Qwen3 Embedding 0.6B | Ollama 向量与独立排序层 | 13 | 0.6805 | 21 / 3 / 4 |
| SmolLM2 135M | 独立排序层 | 13 | 0.6821 | 19 / 5 / 4 |

- **命中**要求双组的最差相对 RMSE 比 PTQ 和该对分支对应的两个单组中最小的一项再降至少 20%。给定实际测量后程序直接计算标签。
- **误差比**对每张图取预算内最低的最差相对 RMSE，再对整批求均值。改善、持平、变差与该图同预算的敏感度结果比较。最终最小达标包可能采用别的组合。
- **选择代价**以 DeepSeek 首轮为例，实编命中多 12 次。相同图和前缀的主机用时由 86.007 秒增至 98.096 秒。编译总次数没有减少。模型之间的耗时只测了一批，受负载、文件缓存和硬件影响。
- **适用范围**限定在这些合成图、量化配置与预算。不能从表中推断聊天能力、视觉任务 Top-1 提升或真实项目的加速率。[较早的 Qwen3 实验](learning.md#同预算重新编译)使用另一批图和训练配置，保留原始结果。

### 为什么没有把 DeepSeek 升到第二轮

训练和复测各增加 175 组。对累计 56 张复测图，首轮命中 28 次，第二轮命中 29 次。新增 28 张图两版都命中 15 次。再从未参与训练的实编结果检查，两批都有退步。

| 新图 | 父版 → 候选 | 新增 / 丢失 | 平均误差比 | 结论 |
| --- | --- | --- | --- | --- |
| 1104–1131 | 17 → 13 | 1 / 5 | 0.6080 → 0.6927 | 拒绝 |
| 2104–2131 | 14 → 13 | 2 / 3 | 0.6988 → 0.6985 | 拒绝 |

用 [paired.json](../rknn_bridge/learning/case/paired.json) 和 [recheck.json](../rknn_bridge/learning/case/recheck.json) 可离线复算。先核对底座、版本、共同前缀和预算，再重建首选及命中率。每一批都要求首组命中数不下降且预算内平均误差比不上升。第二批误差比略好，仍因减少一次命中被拒。未合并两个批次来抵消退步。

### 选出的图在 RK3588 上能否运行

图 1105 的首次选择从 0 + 2 改为 1 + 2，首次双组收益 83.86%。另做一次有独立留出的搜索，给 6 次搜索和 1 次复编预算，选中 T05。板端读取到 NHWC INT8 输入和 FP16 输出。32 条留出样本在模拟器和 Orange Pi 5 Plus 上的 RMSE 分别是 0.008489 和 0.008722，都低于 0.01。第 29 条占板端平方误差的 72.99%，值得继续检查该样本。

三组各 256 次计时得到 P95 0.260746 ms。计时范围从准备好的输入到取回输出，**板上运行的是这个 RKNN 小图**。负责选分支的 DeepSeek 运行在主机。这份数据没有语言模型每秒生成 token 数或板端内存指标。[复算实现](../rknn_bridge/learning/matrix.py)

## 接入自己的模型

### 1. 设置本地问答

如果已经下载 [DeepSeek R1 1.5B](https://ollama.com/library/deepseek-r1:1.5b)，启动本机 Ollama 后可直接试问。也可以在工作台「运行环境」选择其他已安装的文本生成模型并试跑。切换学习底座不会更改问答模型。

```console
ollama list
rknn-bridge studio --model deepseek-r1:1.5b --open
rknn-bridge ask "第二轮为什么没通过？" --record learning --model deepseek-r1:1.5b --require-llm
```

只连接 127.0.0.1 上的 Ollama，默认端口 11434，其他端口设置 `RKNN_LAB_OLLAMA_PORT`。Bridge 不下载模型。断开服务时可以继续看公开记录和使用规则。`--require-llm` 在无法调用模型时返回 4。应用检查标签、服务元数据和响应，拒绝标记为远程的模型，仍需使用可信的本机服务。

小型 R1 在部分模板下会耗尽结构化输出预算。检测到本机思考能力及两个 R1 角色标记时，程序用 [Ollama 的原始提示接口](https://docs.ollama.com/api/generate)明确结束空思考段，再约束 JSON。模型别名可用 `RKNN_COMPACT_MODELS` 逗号分隔启用精简分类。回答展示本地检索提示和回退，拒绝把无效的 JSON、截断或思考内容当作最终答案。参见[问答回归](offline-qa.md)。

### 2. 选择训练方式

每个学习库以内容指纹和训练协议区分底座。原来的 Qwen3 8B 固定版本继续使用 `default`。在「量化学习」点「接入本机模型」，从本机 Ollama 清单选择标签。登记完成后还需明确切换，避免改动正在使用的版本。也可以用命令行。三种来源示例如下，按需要选用其中一种。

```console
rknn-bridge learn register --ollama deepseek-r1:1.5b
rknn-bridge learn register --gguf ./models/my-chat.gguf --name MyChat --mode auto
rknn-bridge learn register --ollama qwen3-embedding:0.6b --mode embed
rknn-bridge learn models
```

| 方式 | 需要什么 | 实际更新 |
| --- | --- | --- |
| `auto` | 可读取单文件 GGUF 和兼容的 [llama-server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) | 按文件结构选择 LoRA 或独立排序层 |
| `lora` | 可识别的原生架构、独立输出层、唯一的 A/B 词元及实际加载联测 | 输出层 A/B 两行的有效秩 1 差分，保存 `adapter.gguf` |
| `head` | GGUF 能被本机引擎读取并返回合规的最后位置特征 | 独立的 `ranker.bin`，底座保持冻结 |
| `embed` | 有本机 [Ollama 向量接口](https://docs.ollama.com/api/embed) 的模型，建议专用嵌入模型 | 在向量上训练独立的 `ranker.bin`，无需读取 GGUF 文件 |

程序检查 [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) 元数据、分片、张量形状、词表与指纹。文件名不能证明兼容。原生候选架构为 `qwen2`、`qwen3`、`llama`、`mistral` 和 `phi3`。上述实测表只代表列出的权重。词表共享或无法识别 A/B 时只能走独立排序方式。若某种引擎无法返回所需特征，需换用可用的方式或模型。图像编码器、分片和单独的适配器文件不作为 GGUF 文本底座。只加载可信的本机文件和运行时。

命令行与工作台要使用相同的 `RKNN_LEARN_HOME`。GGUF 模式用 `RKNN_LLAMA_SERVER` 指向可执行文件的绝对路径。若登记 Ollama 的 GGUF，需要能读到其本机模型目录 `OLLAMA_MODELS`。可选的 `RKNN_LEARN_BACKEND` 指向实际后端库。仅在专用的 Ollama 实例上按需开启 `RKNN_LEARN_SHARE_OLLAMA=1`，让学习进程在载入同一份底座前请求释放其显存。未开启时不会主动卸载 Ollama 模型。不同服务或不同权重仍可能竞争显存。

```powershell
$env:RKNN_LEARN_HOME = "$HOME\rknn-learning"
$env:RKNN_LLAMA_SERVER = "D:\llama.cpp\llama-server.exe"
$env:OLLAMA_MODELS = "$HOME\.ollama\models"
$base = (rknn-bridge learn register --ollama deepseek-r1:1.5b | ConvertFrom-Json).id
rknn-bridge learn use $base
rknn-bridge learn doctor
```

联测会实际加载临时更新并核对分数变化。登记成功只代表元数据检查通过。相同底座可以重新登记新位置，改变权重、模板或模式则产生另一个编号。`learn --base ID status` 只在本次调用中指定底座。

### 3. 训练、原生复测和使用

```console
rknn-bridge learn bootstrap 1
rknn-bridge learn train --objective auto
rknn-bridge learn verify VERSION --native
rknn-bridge learn activate VERSION
rknn-bridge learn status
rknn-bridge learn compare
```

将 `VERSION` 替换成训练输出的编号。联测与原生复测需要真实权重。第二轮可用 `learn bootstrap 2` 后再次训练，也可在工作台勾选「收集之后完成的量化搜索」及「数据充足后自动训练候选」。新安装默认关闭。自动训练只产生候选，训练结果不会自动覆盖已启用版本。`learn disable` 停止辅助，`learn activate VERSION` 可切回已通过的历史版。

使用自己的数据可执行 `learn add --partition auto study.json`。已有另一个底座的观测时，用 `learn --base DESTINATION copy-data SOURCE` 或「复用实测数据」。只复制数值样本，保留训练与复测分区，不复制权重、缓存、启用指针或自动训练设置。重复样本去重，跨区重叠会拒绝整次合并。`learn compare` 按训练、复测快照分组，不会混排不同来源的分数。

每次训练重放历史训练样本。新增独立复测不足时不会启用。模板、底座、引擎和适配器指纹与记录不符时，阻止把新分数归给旧版本。检索文档、问答文本和最终留出结果不作为训练标签。当前只在 RK3588、Toolkit2 2.5.0、3–8 组且测量充分的敏感度搜索上影响第一个双组。未见过的算子组合或推理不可用时沿用原策略。详见[学习与验收算法](learning.md)。

### 4. 在没有切换现用版本的情况下试编

在仓库源码目录准备好 Toolkit2 2.5.0 环境和 `onnxruntime`。用两个通过离线验收的直接父子版本替换 `PARENT`、`CANDIDATE`。选择从未参与训练或复测的图。下面使用的种子仅作为示例。所有输出目录均需是新目录。

```console
python -m examples.learning_compare --store BANK --version PARENT --start 3104 --count 28 --reuse -o build/parent
python -m examples.learning_compare --store BANK --version CANDIDATE --start 3104 --count 28 --reuse -o build/next
rknn-bridge learn --store BANK challenge CANDIDATE build/parent build/next -o build/verdict.json
rknn-bridge learn --store BANK activate CANDIDATE --protect-history --paired build/parent build/next
```

`BANK` 是整个学习库的根目录。命令在临时目录冻结指定版本，不改变已部署的指针。`challenge` 逐个读回双方的 `study.json`，验证输入、PTQ、单组、版本、策略、编译顺序和预算，至少需要 4 张独立图。退出码 3 表示结论拒绝，错误的数据或指纹不一致会报错。`--protect-history` 另行保护历史复测批次。

需要把实编结果固定为该候选的升级条件时，在 `challenge` 后加 `--record`。每版最多保留 16 批，重复登记同一份回执不会增加计数。登记后每次启用和迁移都要重算并通过全部批次，包含失败的回执。若有失败，保留父版本并用新的独立数据训练下一版。单次探索不加该选项。

### 5. 迁移到另一台电脑

```console
rknn-bridge learn export --version VERSION -o ranking-bundle
rknn-bridge learn check-bundle ranking-bundle
rknn-bridge learn --base ID deploy ranking-bundle -o verified-learning
```

目标机自行准备相同底座和相容引擎，登记后将 `ID` 替换为它的编号。`check-bundle` 离线检查数字记录、版本链和权重。`deploy` 实际重跑候选，核对翻转、首选和验收结论，成功才生成独立目录。用 `RKNN_LEARN_HOME` 指向它并重启 Studio。新目录默认关闭自动采集。

迁移包包括排序权重、测量摘要、已登记的数字回执和相关训练历史。它不包含基础模型、引擎、原始输入、特征缓存或本机注册路径。摘要仍可能涉及项目数据，请仅在有权限的设备间传递。哈希用于一致性校验，接收时仍须核实出处。
