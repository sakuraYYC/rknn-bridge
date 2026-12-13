# 让 Qwen 从量化实验中学习

想象编译预算只够再试一次。PTQ 和每个分支单独保留高精度都测完了，下一步应该把哪两个分支一起提到 FP16？Studio 把这次选择作为一项可训练、可复测、可回退的任务。

本地 Qwen3 8B 保持原始聊天能力，分支排序时才加载输出层 LoRA。适配器实际改变模型对 A、B 两个词元的分数。实验问答依然调用原始聊天模型，知识库提供方法说明，具体数值来自任务记录。权重更新不会让聊天自动掌握新文档。

## 用一分钟看结果

运行 `rknn-bridge learn demo`，或在工作台左栏打开「量化学习」。程序从内置的匿名数值和记录的推理分数重算结果，离线可用，不需要权重、Docker 或开发板。

| 复测范围 | 组合数 | 原始 Qwen 平衡准确率 | 候选平衡准确率 | 首次命中对照 | 结论 |
| --- | ---: | ---: | ---: | --- | --- |
| 第 1 轮 | 175 | 61.42% | 74.03% | 敏感度 7/28，原始 Qwen 4/28，候选 15/28 | 通过 |
| 第 2 轮累计 | 350 | 65.85% | 80.36% | 敏感度 16/56，上一版 30/56，候选 30/56 | 累计通过 |
| 第 2 轮新增 | 175 | 70.49% | 82.65% | 敏感度 9/28，上一版 15/28，候选 13/28 | 拒绝升级 |

[两轮数据和逐条分数](../rknn_bridge/learning/case/benchmark.json)来自 112 个新生成的小型 ONNX 图。每张图测量 PTQ、所有单组和所有双组。共 1,260 次 Toolkit2 2.5.0 编译，700 个实测组合。表里的首次命中是用完整测量表回放只允许试一对分支的策略。真实编译对照见下节。

### 看看第二轮丢了哪两次命中

在「示例对照」选择第 2 轮 →「本轮新增」→「逐图复盘」，对照策略选「上一启用版」。也可直接执行 `rknn-bridge learn review case-2 --fresh`。两版都命中 13 张图，都错过 13 张，候选新增 0 张、失去 2 张。模型指纹对应 ONNX 文件 SHA-256 的前 8 位。导出的 JSON 包含完整指纹。

| 模型指纹 | 上一版首选 | 本轮首选 | 上一版所选组合实测降幅 | 本轮所选组合实测降幅 |
| --- | --- | --- | ---: | ---: |
| `7685c8ff` | 2 + 3 | 0 + 3 | 79.92% | 0.49% |
| `7a76ac5f` | 1 + 2 | 0 + 2 | 78.91% | 1.62% |

各组合与自己的 PTQ 和两条单组中的最好结果比较。分组编号从 0 开始。「实测最高降幅组合」由完整测量表在预测结束后算出，不用于生成模型输入。未覆盖的分组沿用敏感度策略。只在部分组合上做过试验的图可以提供分类证据，但不会进入这张首次命中表。

### 怎么判断新版有没有忘掉旧任务？

打开[内置演示的分批对照](http://127.0.0.1:8766/#learning/case-2/history)，或运行 `rknn-bridge learn review case-2 --history`。第二轮累计命中数持平，拆开看才知道两批变化的方向相反。

| 第 2 轮同时复测两个版本 | 上一启用版 | 候选 | 新增 / 失去 | 净变化 |
| --- | ---: | ---: | ---: | ---: |
| 第一批 28 个模型 | 15 | 17 | 3 / 1 | +2 |
| 第二批 28 个模型 | 15 | 13 | 0 / 2 | −2 |

在「本机版本」选择任意第二轮以后的版本 →「分批对照」→「复盘第 N 批」。每行对应那一轮首次用于独立复测的实验。程序逐份校验历史记录，固定所选轮的两组实测分数、训练覆盖范围和分支选择规则，再对旧批次逐图计算命中变化。这样可以在同一轮里比较候选和上一启用版，避免混用不同时间的推理分数。无上一启用版时对照原始底座。与历史数据相关而未落入任何独立批次的记录只进入累计统计。

**升级时保护旧批次**　当候选直接基于当前启用版训练，工作台默认勾选「保护旧批次的首次命中数」。切换前会在写入锁内复核，每个旧批次的命中总数都须不低于原版本。一个批次内新增和失去的命中可以相抵，逐图变化仍需展开核对。该保护不追溯停用现有版本，也不改变历史报告。累计与本轮新增验收始终生效。主动回滚到其他已通过的版本按其原始验收执行。

```console
rknn-bridge learn --store learning-data review <候选版本号> --history
rknn-bridge learn --store learning-data activate <候选版本号> --protect-history
```

CLI 通过 `--protect-history` 显式启用保护。旧批次命中下降或当前启用版与候选的对照版本不一致时，退出码为 3，返回保留的版本与原因。通过 `GET /api/studio/learning/review/<版本号>/history` 读取分批 JSON。其中 `regressed` 只列命中数下降的旧批次，本轮新增另外验收。切换接口 `POST /api/studio/learning/switch` 可带布尔值 `protect_history`。验收失败的版本不能靠关闭保护来启用。

## 同预算重新编译

冻结首轮适配器，在另外 28 个图上先按敏感度再按 Qwen 建议跑，各使用 168 次编译。每个图两边的 PTQ 和单组结果一致，分别只试了一对分支。23 个图改变了首选组合。原策略命中 5 次，候选命中 14 次。按预算内所有测量的最低 RMSE 比较，18 个改善、7 个持平、3 个变差。这里的最低误差不一定对应最终选中的最小达标文件。

| 本机整批耗时 | 敏感度策略 | Qwen 辅助 |
| --- | ---: | ---: |
| 每张图单独启动推理引擎 | 78.582 秒 | 305.304 秒 |
| 工作台方式复用同一进程 | 72.374 秒 | 100.992 秒 |

两次辅助搜索选中的分支和验证误差相同。计时来自 Windows 主机、RTX 5060 8 GB 与本机 Linux Docker，包含启动和推理，原策略计时还包含生成小图和样本。两批运行的并发负载不同，无法把全部差异归因于复用。小图中额外预测可能比多编译一次更慢。选择「仅按敏感度搜索（对照）」可以绕过模型。

这些是合成图上的小样本实验，四类结构都和训练集同族。不要把命中率解释为任务 Top-1、mAP、板端性能或未知网络的通用提升。历史实编记录中的两次搜索共享完全一致的单组前缀，已合并保存，[每图的双组选择、验证值及计时可核查](../rknn_bridge/learning/case/prospective.json)。

换成真实手写数字图片后会怎样？[72 个小分类器的迁移实验](learning-mnist.md)把第三轮升级和另 18 个模型的盲测分开，公开新增命中和新增错例。使用 `python -m examples.learning_mnist verify` 可离线复算。

## 本机准备

1. 安装当前 wheel，或解压 Windows 完整包。Windows 免安装版把文中的 `rknn-bridge` 换成 `.\rknn-bridge.exe`。命令行里的学习库目录应固定，工作台与 CLI 可以共用。
2. 自行准备合法取得的 Qwen3 8B Q4_K_M GGUF 与兼容的本机 `llama-server`。只支持底座 SHA-256 `a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f`。A 和 B 对应词元 32、33，隐藏维度 4096，词表 151936。换模型或量化版本需要重新验证协议和重训。
3. 在启动工作台的同一个终端设置环境。下面是 PowerShell 示意路径，请按本机位置填写。已设置 `OLLAMA_MODELS` 且本地有对应 blob 时可省略 `RKNN_QWEN_GGUF`。可执行文件已在 PATH 中时可省略 `RKNN_LLAMA_SERVER`。

```powershell
$env:RKNN_QWEN_GGUF = 'D:\models\qwen3-8b-q4_k_m.gguf'
$env:RKNN_LLAMA_SERVER = 'D:\llama.cpp\llama-server.exe'
$env:RKNN_LEARN_HOME = 'D:\private\learning-data'
rknn-bridge learn doctor
rknn-bridge studio --open
```

Linux 使用 `export` 和本机绝对路径。未指定 `RKNN_LEARN_HOME` 时，Studio 使用工作区的 `learning` 子目录。CLI 可用 `rknn-bridge learn --store 目录 status` 指定同一目录。工作台默认不开启采集和训练，也不会自动下载引擎、权重或加载任意上传的适配器。

训练使用本地 [llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) 的末位置嵌入、词表、语法约束和词元概率接口。仅有 Ollama 聊天端口还不够。实测的 Windows 引擎来自本机 Ollama 0.40.21 携带的 llama-server，启动参数及本机协议见 [runtime.py](../rknn_bridge/learning/runtime.py)。`learn doctor` 会读完整权重、验证词表、实际提取一条特征并请求双词元条件概率。检测成功仍需用实际适配器复测。若需要单独的 ggml 后端动态库，将 `RKNN_LEARN_BACKEND` 设为可信本地库的绝对路径。

单卡同时装载两个 8B 实例可能耗尽显存。在**专供此工作台使用的 Ollama 服务**上，可显式设置 `RKNN_LEARN_SHARE_OLLAMA=1`，并确认 `RKNN_LAB_OLLAMA_PORT` 指向本机该服务。仅在发现本地 `qwen3:8b` 的 FROM 指向相同权重时，才在启动学习引擎前请求 [释放该缓存](https://docs.ollama.com/faq#how-do-i-keep-a-model-loaded-in-memory-or-make-it-unload-immediately)。其他模型不受请求影响。学习运行时普通问答可回退本地规则。连续搜索短时复用引擎，45 秒无请求或切换版本后释放。不要让不受信任的程序修改推理库和学习目录。

## 工作台操作

1. 「量化学习」→「从内置实测开始」→「加入第 1 批」，或导入可信的 `study.json`。也可选择已完成的搜索任务。一次导入按事务提交，有一份不合格则整批不写入。重复实测不增加样本数量。
2. 点击「检测本机模型」和「训练候选」。可以切换页面查看其他任务。取消或失败保留已启用的版本，不发布半成品。训练特征有本机缓存，复测总是重新调用原生引擎。
3. 查看累计和新增两份结果，点击「校验报告和权重」检查指纹、分区及交叉验证。通过后可手动启用。可以切回任何已通过的旧版本或停用适配器。
4. 「创建三分支示例」会生成一张 ONNX 与 48 个 NPY 张量。默认 24 份校准、16 份验证和 8 份留出。选择「仅按敏感度搜索（对照）」跑一次，再在相同预算下选「敏感度搜索 · 可用时启用 Qwen」。需有 Toolkit2 的本地镜像。六次预算包括 PTQ、三个单组、一个双组和一次独立复编。没有入选方案时无需复编。
5. 在任务详情问「Qwen 优先选了哪些分支，实际命中了吗？」。程序从 `study.json` 重建排序输入，核对选中分支与实际编译顺序，再计算这一次的收益。问答不允许给没有测过的替代方案补写收益。通过最终验收也可能没有命中 20% 目标。
6. 在「持续学习」启用采集和自动训练。只处理之后完成的搜索任务，自动分区先尊重已有数据关联，再用新模型指纹确定约 1/4 分到复测区。不读取部署留出结果作为标签。新增训练组合默认至少 8 个，另需足量、从未用于复测的独立图。**同一实验不会反复自训，模型自己的回答也不会成为标签。** 稀疏记录可以补充训练，完整的独立对照仍需主动提供。工作台关闭后不会在系统后台继续采集。已导入但未训练的数据在下次打开时仍可手动训练。
7. 展开「下一轮还需要哪些数据？」查看训练和独立复测的缺口。同一张图可同时满足多项要求。若复测缺少完整图，可用没有参与训练的模型建立对照。打开 RK3588 项目的搜索设置，在「验收门限」点击「估算完整对照预算」。在限定最多两个 FP16 组时，`n` 个候选组完整测量需 `1 + n + n × (n - 1) / 2` 次编译，带部署留出集再加一次。3 组需预留 8 次，8 组需预留 38 次。应用只会更新草稿。自动分组个数或编译失败会影响完整性。先指定独立的数据用途，再看结果，避免挑选有利样本。
8. 选择本机版本，点击「原生复测」。程序会显示调用次数，在后台重载实际模型并比对预测。切换到其他项目后仍可回到本页检查进度。完成后查看判断翻转、首选变化和最大 logit 偏差。一致表示重现了判断和验收结论，被拒绝的候选也可以复测一致。该操作不会更新权重或启用版本。

训练和原生复测期间，工作台通过 `GET /api/studio/learning/activity` 单独读取进度。查看旧批次时会保留筛选条件与页码。其他任务触发自动采集后，页面会提示「查看最新状态」。先保存正在编辑的设置，再刷新即可。

### 看懂自己的实际收益

在「本机实际使用」中可打开任务原文。命中与否比较双组和它自己的 PTQ、两个单组。当另有匹配的「仅按敏感度搜索」任务时，工作台还会显示「同预算实编对照」。两列各有一个比较基准。

| 列 | 两次任务各自取什么值 |
| --- | --- |
| 首个双组误差 | 每次搜索第一个双组试验的最差相对 RMSE |
| 预算内最低误差 | 每次搜索所有成功试验里最小的最差相对 RMSE，包含 PTQ 和单组 |

两列都显示相对该敏感度任务的变化。只在最近 12 次已完成搜索中配对，要求项目、数据来源、模型、镜像、除策略外的配置、编译预算、实际次数、分组、输入划分及 PTQ 和单组测量值一致，耗时不参与匹配。匹配多个对照时选最近创建的一次。缺失对照时不推测收益。校准与验证之外的留出集指标不参与计算。

## 用命令行复现

下列命令以一个新的本地目录为例。`learn demo` 只重算公开数据，不会写入该目录。`bootstrap 2` 包含第 1、2 批，先训练第一批才能观察连续更新。`bootstrap digits` 还可补充 24 个已有手写数字实测组合，全部进入训练区。

```console
rknn-bridge learn demo
rknn-bridge learn --store learning-data bootstrap 1
rknn-bridge learn --store learning-data status
rknn-bridge learn --store learning-data train --objective binary
rknn-bridge learn --store learning-data verify <第一轮版本号> --native
rknn-bridge learn --store learning-data review <第一轮版本号>
rknn-bridge learn --store learning-data activate <第一轮版本号>
rknn-bridge learn --store learning-data bootstrap 2
rknn-bridge learn --store learning-data train --objective binary
```

运行 `train` 和 `verify` 时，退出码 0 表示通过，3 表示未达门槛或原生复测不一致，1 表示操作失败。候选拒绝也会保存真实报告。普通 `verify` 校验文件、数据快照和逐条评分重算，`--native` 另外加载底座、上一启用版和候选，逐条报告判断翻转、首选组合变化和最大 logit 偏差。数值可随硬件、后端、模型缓存和浮点计算变化。替换推理引擎会使原有的运行环境指纹失效。应保留原始环境以复测历史版本。

```console
rknn-bridge learn --store learning-data add --partition train run-a/study.json run-b/study.json
rknn-bridge learn --store learning-data add --partition check independent/study.json
rknn-bridge learn --store learning-data train
rknn-bridge learn --store learning-data suggest run-a/study.json
rknn-bridge tune ptq.json --validation val.txt --holdout hold.txt --budget 8 --max-rmse scores=0.02 --max-fp16-groups 2 --learning-store learning-data -o search-new
rknn-bridge learn --store learning-data disable
```

`add` 只导入，`train` 只有满足门槛才会运行。`suggest` 是历史单组前缀的试算，不会编译或更改记录。CLI 搜索只有显式传入 `--learning-store` 才启用排序，不会隐式采集结果。

从源码重建公开实验可运行下列命令。样本生成、SDK 操作和程序入口分别见 [learning_sweep.py](../examples/learning_sweep.py) 与 [learning_compare.py](../examples/learning_compare.py)。首条命令需要 1,260 次实际编译。第二条命令请用只导入了第一批并启用首轮适配器的学习库。

```console
python -m examples.learning_sweep --start 0 --count 112 -o build/learning-probes
python -m examples.learning_compare --store learning-data --start 404 --count 28 --reuse -o build/pairs-warm
```

第 1 轮训练种子 0–27，复测 28–55。第 2 轮新增训练 56–83、新增复测 84–111。四类小图区分普通全连接、深层、双路相加和卷积。每图 24 个校准与 16 个验证输入。首轮提示模板在训练区内比较后固定。公开历史两轮都采用 `--objective binary`。重新生成的实验可增加逐行张量指纹，记录哈希与历史文件可能不同。

## 权重更新和验收

- 对每个输出计算 `RMSE_试验 / RMSE_PTQ`，取最大值 `E`。当 `E双组 ≤ 0.8 × min(1, E单组一, E单组二)` 且右侧为正时标为 A，否则标为 B。缺少测量、失败的编译、无效分母和零误差单组不会伪装成负例。
- 提示只取 PTQ、单组误差与体积变化、算子类别和层数。模型无法读取双组结果、日志、图名、文件路径、样本内容或部署留出集。标签只由实测的双组结果决定。
- 冻结 [Qwen3 输出层之前的网络](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen3.cpp)。在最后一个位置取 4096 维激活 `h`，用原生 A/B 条件概率还原 `z = log P(A) - log P(B)`。在 `z + h·Δ` 上优化类别平衡的二元交叉熵。下一轮回放全部历史训练样本，并以已启用版本更新量的 1/4 为正则化中心。只学习 4096 个系数，再把 `+Δ/2` 和 `-Δ/2` 加到两个输出行。有效秩为 1，写成 8 个存储通道以兼容测试过的 CUDA 后端，其余为零。[GGUF 格式](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) · [llama.cpp 适配器加载](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-adapter.cpp) · [训练代码](../rknn_bridge/learning/head.py)
- 默认 `auto` 在足量训练数据上按关联图做五折交叉验证。可选排序权重 0、0.25、0.5、0.75，排序损失仅比较同一张图上有收益和无收益的实测组合。在相对纯二分类的平衡准确率下降不超过 2 个百分点、对数损失增加不超过 0.03 的候选中优先选首次命中多的配置。样本不足时用纯二分类。复测区不参与训练、提示选择和权重选择。
- 训练、累计复测和全新复测分别至少需要 4 组互不共享模型和数据的来源、24 个实测组合、正负例各至少 5 个。首次命中要求至少 4 个拥有完整双组测量的模型，且至少 2 个模型存在收益组合。平衡准确率取正负类召回率的平均数，须达到 65% 且不低于底座。对数损失须优于底座，首次命中须多于敏感度。与上一启用版相比三项均不能下降，分类指标还须有进步。累计和新增复测必须同时通过。
- 支持 RK3588、Toolkit2 2.5.0，2–8 组可提供训练记录，3–8 组才有排序选择。预算不够、策略不适用、单组失败、分组模式不在训练覆盖内或本机推理异常时沿用原搜索。若所有组合的 A/B 分数差都不大于零，也保留原首选。分数只用于排序，不代表真实成功概率。
- 模型在宿主机独立进程内运行，SDK 容器继续使用 `--network none`。容器与宿主机仅交换一次单组前缀和排序答复，模型与权重目录不挂载到容器。SDK 自行检查候选索引、组数和预算，最终仍按实测结果选优，独立留出集和部署验收条件保持不变。

## 数据边界与维护

`catalog.json` 是学习库索引，包含匿名数值摘要和数据指纹。`cache` 保存本地训练特征，`runs/<版本号>` 保存 `adapter.gguf` 与 `report.json`。按模型、整批校准与验证指纹、完全相同的提示防止跨区复用。新搜索在校准和验证去重后合计不超过 8,192 行时，还按逐行张量内容指纹检查交集。更大的集合及旧报告不能检出所有部分重叠，需在源头按样本划分。数据集之间存在近似副本或同源变体时仍有统计相关性。

每个分区最多 512 份实验、2,048 个组合及 20 万条输入指纹。一个目录最多 256 个版本。超限请单独建立学习库。删除 Studio 项目不会自动移除其已学习摘要。备份或移除学习库前先停用版本并关闭工作台，保留需要追溯的记录。学习目录、特征、权重、SDK 与安装器不打进 wheel。不要把私有学习库上传到代码托管服务。

与历史复测数据共享模型、数据指纹或相同提示的记录不会算入新复测。多份记录通过共同来源间接相连时也会排除。复测结果用于验收，不能直接回填训练区。适配器不通过时应保留记录，再采集独立的新实验。

验收文件使用 SHA-256 做本机一致性检查，不提供第三方来源认证。只导入信任的实验和引擎。HTTP 沿用本机工作台的会话校验。`GET /api/studio/learning` 查看状态和 `requirements` 缺口，`GET /api/studio/learning/round/<版本号>` 核对已保存的报告。`GET /api/studio/learning/review/<版本号>/fresh` 查看本轮新增图的逐项对照，`overall` 用于累计复盘。`POST /api/studio/learning/retest` 接收 `{"version":"本机版本号"}` 并在后台重新运行模型，进度和结果位于状态的 `activity` 字段。写操作需带 `X-RKNN-Session`，不能指定可执行文件或本机路径。
