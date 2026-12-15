# 本地模型、RKNN 知识库与结构化接口

## DeepSeek R1 与多底座实编问答

0.11.0 可选择已安装的本机 Ollama 生成模型。`deepseek-r1:1.5b` 已在真实服务上完成结构化工具选择。选择问答模型、学习底座、被量化的语言模型是三个独立操作。见[接入指南](local-models.md)。解释 RKLLM 时会检查标签及已知的 GGUF 元数据，拒绝可识别的同源模型。元数据可能缺失，仍应核对来源。

| 固定题集 | 仅规则 | DeepSeek R1 1.5B | Qwen3 8B |
| --- | --- | --- | --- |
| 工作台任务和调度 39 题 | 见原对照 | [37 题直接选对，2 题修正，39 题复算通过](benchmarks/studio-011-deepseek-r1.json) | [39 题均直接选对并通过复算](benchmarks/studio-011-qwen3-8b.json) |
| 多底座实编 24 题 | [22 题通过](benchmarks/learning-011-rules.json) | [23 题模型选对，1 题回退后通过](benchmarks/learning-011-deepseek-r1.json) | [24 题均选对并复算](benchmarks/learning-011-qwen3-8b.json) |

任务与调度使用不同的提示协议。小型 R1 使用中文分类和规则检索提示，Ask 接口仍从白名单工具取数。实编第二套问题中，12 题是常规问法，另 12 题是改写问法。后者初次试验模型选对 7 题，随后用于改进检索，已并入固定回归。最终 24 题中 22 题有主题提示，另测 4 条缺证据或无关问题，三种方式都拒答。模型独立选中、程序修正和完整系统复算分别计数。测试衡量指定流程，不能据此估算开放问答准确率。

```console
python tests/studio_questions.py --model deepseek-r1:1.5b -o studio-result.json
python -m examples.learning_questions --model deepseek-r1:1.5b -o learning-result.json
rknn-bridge ask "为什么 DeepSeek 继续训练后没有启用第二轮？" --record learning --model deepseek-r1:1.5b
```

`examples.learning_questions` 加 `--require-llm` 会把任何规则回退计为失败。记录中的 `retrieval_hint` 表明给模型提供过的相关主题，`operation` 表示最终计算所用的工具。未测图号和不支持的时间约束会报错。运行 `check-answer` 可离线核验操作、证据和结果。

普通问答由本机 Ollama 选择只读工具，证据由程序复算。0.10.0 增加了独立的[本地输出层训练](learning.md)，只参与首次双分支的搜索排序。问答可以引用实际选择及编译结果，不会用问答内容训练适配器。

查手册时，BM25 检索本地知识库，Qwen 从候选段落选择证据句，后端按编号还原文字和出处。分析精度实验或查看实验库时，Qwen 选择只读操作，Python 从当前记录计算结果。原有实验库和命令行回答使用[原有 JSON 契约](../rknn_bridge/lab_contract.json)。Studio 的任务与调度接口另带可独立核对的 `proof`。

## Studio 任务与调度问答

启动 `rknn-bridge studio --open`，在「运行环境」主动读取模型列表。服务只尝试连接本机 `127.0.0.1` 的 Ollama，默认端口 11434，可用 `RKNN_LAB_OLLAMA_PORT` 修改。模型选择器不下载权重。它在试问前后检查同一模型的名称与指纹，用固定问题测试结构化工具选择。失败时保留原设置。更改对当前服务的所有窗口生效。重启后要继续使用同一模型，可以传 `--model qwen3:8b`。

程序从 [Ollama 本机清单](https://docs.ollama.com/api/tags)过滤候选。在实际提问前先用 `/api/show` 检查文本生成能力和[远端模型标记](https://github.com/ollama/ollama/blob/main/api/types.go)。不能确认时不发送问题，退回本地规则。此检查依赖本机服务如实返回元数据。请只使用可信实例，离线部署时在 Ollama **启动前**设置 `OLLAMA_NO_CLOUD=1`，见[官方离线选项](https://docs.ollama.com/faq)。

打开[双输出实机回放](http://127.0.0.1:8766/#showcase)或[调度对照](http://127.0.0.1:8766/#schedules/case)，问「板端 P95 能控制在 1 ms 内吗？」或「同核与分核的首轮超时有多少次？」。路由模型收到问题和工具约束，不能执行系统命令。Python 从当前任务读取候选、错例、补丁、现场批次、板端计时或调度数据。用户载入的知识库可为回答提供相关段落。

点击「复算回答」时，后台根据原问题、已选操作和当前记录生成新证明，比较规范化摘要。不需要启动模型。数字被改动、任务新增了现场批次或计时日志都可能导致复核不通过。复算通过只能确认计算与证据一致，无法单独确认问题理解正确。参见[可运行的 HTTP 例子](studio.md#本地-http-接口)。

**查候选的实测差异**　问「T02 和 T03 哪个更小？」时，程序核对 `study.json`，按问题中的顺序列出高精度组、模型大小、验证集各输出的 RMSE 与变化量。问「体积不能超过 PTQ，怎么选？」才按新约束试算。没有实测、编号不存在或超过两个候选时，会说明无法比较的原因。

**查现场状态**　在原任务问「这批现场数据还过不过、哪些样本是新的？」，默认查最新批次。指定 `B-` 开头的完整批次编号可查历史测量。工作台会同时说明已有失败是否阻止交付。未回灌的内置案例会显示没有记录。

### 39 题固定回归

```console
python -I -X utf8 tests/studio_questions.py
python -I -X utf8 tests/studio_questions.py --model qwen3:8b -o qa-8b.json
python -I -X utf8 tests/studio_questions.py --model qwen2.5:3b -o qa-3b.json
```

[题集与判定脚本](../tests/studio_questions.py)包括 24 道任务题、8 道调度题、2 道现场数据缺失题和 4 道候选查询题。0.10.0 另加 1 道量化学习题，要求在历史任务没有学习记录时明确回答证据缺失。判定检查实际调用模式、必选工具、关键结果、引用和证据复算。调用模型时退回规则算失败。输出使用新文件名，未全过时脚本返回 1。

| 问题路由 | 校正前完全匹配 | 校正后完全匹配 | 满足判定 | 证据复算 |
| --- | ---: | ---: | ---: | ---: |
| [仅用规则](benchmarks/studio-010-rules.json) | 30/39 | 30/39 | 39/39 | 39/39 |
| [Qwen2.5 3B](benchmarks/studio-010-qwen2.5-3b.json) | 37/39 | 39/39 | 39/39 | 39/39 |
| [Qwen3 8B](benchmarks/studio-010-qwen3-8b.json) | 39/39 | 39/39 | 39/39 | 39/39 |

完全匹配要求工具集合与预期相同，满足判定允许额外工具。两个模型各响应了 39 次。3B 把普通 PTQ 的亮度误差转给分类错例工具，又把 T02 和 T03 的实测体积比较转给假设约束。程序校正了这两次选择。在界面上可看到校正提示，接口的 `proposed_tools` 保存校正前的有效选项，`proof.operations` 给出实际使用的工具。上述问答使用原始聊天模型，输出层适配器只用于编译时的排序。

这些题在开发和修改工具说明时使用过，结果不能估计未知问题的准确率。可用[先前的 32 题记录](https://github.com/sakuraYYC/rknn-bridge/blob/4c9210bed3ad40a04b487d1de0a710446b6642f7/docs/offline-qa.md)追踪改动。下文的实验库问答使用独立界面和判定方式。

![本地知识库回答、引用原文与下载入口](lab-knowledge.png)

## 先跑通，再加入自己的资料

安装 Python 3.10 以上版本。仓库根目录下运行以下命令。普通 Markdown 和 TXT 不需要 PDF 扩展。已经有工作台和 Ollama 的机器可跳过相应的安装和启动步骤。

```console
python -m pip install ".[pdf]"
python -m rknn_bridge knowledge
python -m rknn_bridge knowledge "留出集" --top-k 3
python -m rknn_bridge ask "为什么留出集不能参与选优？"
```

启动本机 [Ollama](https://ollama.com/)，通过 `ollama list` 检查已有权重。演示使用 `qwen3:8b`。尚未准备好时，可在可联网的准备阶段执行 `ollama pull qwen3:8b`。首次获取权重与 Python 依赖可能需要网络。已备齐依赖、Ollama 和本地权重后，问答与复算均可断网使用，无需公有 API 密钥、云端向量库或 SDK 容器。模型权重、厂商 PDF 和编译器镜像均不随本项目分发。

要禁用 Ollama 的云功能，请在 **Ollama 服务进程** 启动前设置 `OLLAMA_NO_CLOUD=1`。下面给出独立启动的 PowerShell 示例。已有实例占用端口时，按该实例的配置启动或重启，避免同时启动两个实例。[Ollama 本地模式说明](https://docs.ollama.com/faq)

```powershell
$env:OLLAMA_NO_CLOUD = "1"
$env:OLLAMA_HOST = "127.0.0.1:11434"
ollama serve
```

另开一个终端，确认实际走了本机模型，再启动页面。

```console
python -m rknn_bridge ask "两个分支都用 FP16 后文件有多大？" --model qwen3:8b --require-llm
python -m rknn_bridge voice-lab --model qwen3:8b
```

默认工作台在 [127.0.0.1:8765](http://127.0.0.1:8765/#sweep)。可用 `--port 0` 自动分配。客户端固定直连 `127.0.0.1`，不读取系统 HTTP 代理，不跟随 HTTP 重定向。它只向本机 Ollama 的 `/api/chat` 发送请求，拒绝明确带 cloud 标记的模型名。请使用自己信任且已禁用云端功能的本机服务。服务名和模型名不构成离线证明。

| 工作台进程的环境变量 | 用途 |
| --- | --- |
| `RKNN_LAB_OLLAMA_PORT` | 默认 11434。若 Ollama 在 11435，用 `$env:RKNN_LAB_OLLAMA_PORT = "11435"` |
| `RKNN_LAB_OLLAMA_MODEL` | 默认空，`--model qwen3:8b` 可覆盖 |
| `RKNN_LAB_KNOWLEDGE_DIR` | 默认只读内置资料，`--knowledge-dir` 可以另选目录 |

## 导入 SDK 文档和踩坑案例

把要用的资料放到专门的 `local-knowledge` 目录。例如从[瑞芯微官方中文文档](https://github.com/airockchip/rknn-toolkit2/tree/master/doc/CN)取得与 SDK 对应的开发指南和 Python API 参考。不要直接选择整个用户目录。内置手册、[量化笔记](../rknn_bridge/knowledge/quantization.md)、[案例](../rknn_bridge/knowledge/cases.md)和[八档对照](../rknn_bridge/knowledge/scale-results.md)始终可用。

```console
python -m rknn_bridge knowledge --knowledge-dir local-knowledge
python -m rknn_bridge ask "quantized_algorithm 支持哪些量化算法？" --knowledge-dir local-knowledge --model qwen3:8b --require-llm -o rknn-answer-api.json
python -m rknn_bridge check-answer rknn-answer-api.json --knowledge-dir local-knowledge --question "quantized_algorithm 支持哪些量化算法？" --require-llm
python -m rknn_bridge voice-lab --knowledge-dir local-knowledge --model qwen3:8b
```

本机验证使用 Toolkit2 2.5.0 两份中文 PDF。与四份内置资料一起共提取 678 个片段。提问 `quantized_algorithm` 时，[API 参考](https://github.com/airockchip/rknn-toolkit2/blob/master/doc/CN/03_RKNN2_Toolkit_Python_API参考_V2.5.0.pdf)第 8 页在检索结果中排第三，Qwen 选择了这页的定义。问 `do_quantization` 时引用了 API 参考第 14 页和[开发指南](https://github.com/airockchip/rknn-toolkit2/blob/master/doc/CN/02_RKNN2_SDK_开发指南_V2.5.0.pdf)第 30 页。文档记载的所有选项未必已在 Bridge 开放。例如当前 Toolkit2 的 `--algorithm` 只接受 `normal`、`mmse` 和 `kl_divergence`，实际以[配置校验](../rknn_bridge/quantization.py)为准。

### 把一次失败保存为可追溯记录

可按[负例流程](precision-search.md#用负例测试验收逻辑)生成 `rejected/study.json`。下列命令会用原始约束重算结论，写入一个新文件。

```console
python -m rknn_bridge case-note rejected/study.json --name Cedar17 -o local-knowledge/Cedar17.case.md
python -m rknn_bridge ask "@{Cedar17} 为什么没有推荐模型？" --knowledge-dir local-knowledge --model qwen3:8b
```

网页中的“保存到本地知识库”下载同样的 Markdown，需自行放入资料目录。案例省去原始路径和层名，用 G01、O01 等编号记录分组和输出，保留目标芯片、版本、样本数、误差、约束和实验指纹。文件仍可能包含敏感的案例名和测量值，分享前请核对。明确指定 `@{案例名}` 时只在该案例中检索，不存在、重名或同时指定多个案例会拒答。两份同名文件需先改名或移走其中一份，案例名来自文件的标题。

### 把量化评估报告变成案例

在“量化报告”中打开 [MNIST-12](mnist-audit.md)，下载“导出量化报告案例”里的文件。也可直接使用原始 `evaluate` 报告。

```console
python -m rknn_bridge case-note build/mnist/test.json --report --name MnistTest12 -o local-knowledge/MnistTest12.case.md
python -m rknn_bridge ask "@{MnistTest12} 类别 5 有哪些新增错误？" --knowledge-dir local-knowledge --model qwen3:8b
```

导出时按真实标签和预测重算各类召回率。案例不保存逐例预测清单、层名、路径和输出名，会保留误差、类别编号、首个退化样本的行号与预测类别。按相对 ONNX 的召回率降幅降序保留前 12 个有样本的类别。带案例名的单类别提问直接定位到对应章节，来源有 `match="class"` 和 `score=null`。请一次查一个类别，超出已记录范围时会拒答。按类别或倍率精确定位时，模型只选择证据句，动作字段固定为 `none`。

### 索引、引用与限制

- 递归读取最多 128 份本地 UTF-8 Markdown、TXT 或含文字层的 PDF。忽略隐藏路径、文件符号链接及越出指定目录的文件。内置资料与外部原文件合计不超过 64 MiB、6,000 个片段。每份 PDF 最多 800 页，暂不支持加密文档或扫描件 OCR。请只加载来源可信的资料。
- 服务启动时构建内存索引，修改资料后重启工作台。命令行每次重新索引。Markdown 按标题分段，PDF 按页提取并尽量合并硬换行，修正常见字形，片段最多 480 个字符。页码从 1 开始，PDF 行号指提取文字的页内行号。引用对应规范化后的文字，排版与原始 PDF 可能有差异。
- 检索使用中文相邻双字、英文标识符和下划线分词，加权标题、术语别名与参数定义。明确提到量化方法时过滤不相关的案例。默认最多送出 3 段，低分或无命中时先拒答。检索分数受资料集合影响，不能用作正确率或置信概率。
- 对内置手写数字实测的定量提问，可同时指定倍率和方法。例如“64 倍时均衡后 PTQ 新增了哪些错例？”会定位到[64 倍实验记录](../rknn_bridge/knowledge/scale-results.md#64-倍--手写数字分类--rk3588-toolkit2-250-pc-模拟器)中的均衡后 PTQ 数据（第 43 行），引用第 65、185、240 例。精确定位时来源带有 `match="scale"`，`score=null`，不套用相关性打分。未测倍率或同时指定两档的这类查询会拒答。自己的案例可使用 `@{名称}` 优先限定范围。分析内置实验时，问题倍率与当前载入档位冲突会提示切换。
- 加入均衡对照后曾出现串例。询问均衡后 PTQ 的新增错误原因，模型选中了 SDK 自动混合量化的实测数字。这条引用来自真实原文，但量化方法不符。现在先筛选方法，再对明确倍率的指标查询定位实测行，并用[回归测试](../tests/test_scale_evidence.py)逐行检查。
- 知识库路径只把问题、候选句及标题发给本机模型。模型用 [Ollama 结构化输出](https://docs.ollama.com/capabilities/structured-outputs) 选择至多 4 个证据句编号及一项建议。后端检查字段、枚举和引用，避免把不同案例的测量拼在一起。搜索分析只发问题和允许的操作说明。实验库问答还会给每个可选工具一段由程序生成的摘要，最多 160 个字符，可能含样本编号、层名和测量值。本机模型只能返回工具名，后端在原始记录中查找指定类别、样本和调度组。
- 原始 SDK 日志、输入图片、音频、模型文件都不会被结构化问答自动上传。回答包含引用片段、文档相对名和实验细节。`local-knowledge/`、`*.case.md` 和 `rknn-answer-*.json` 已加入仓库忽略列表。自行选择的其他文件名和目录需要另行检查。

## 在同一工作台查询实验记录

```console
python -m rknn_bridge library
python -m rknn_bridge voice-lab --library build --model qwen3:8b
python -m rknn_bridge ask "这个样本误差主要来自哪一层？" --record mnist --model qwen3:8b --require-llm -o rknn-answer-96.json
python -m rknn_bridge check-answer rknn-answer-96.json --record mnist --question "这个样本误差主要来自哪一层？" --require-llm --expect-operation attribution
```

`--library` 需要已有的本机目录。命令行查询本机记录时给 `library`、`ask`、`check-answer` 都加上相同的 `--library` 参数。没有额外目录时仍可使用内置记录。目录扫描最多五级、512 个目录、128 条用户记录。单份 JSON 上限 16 MiB。用 `--record` 选一个编号。搜索实验中存在同一指纹的配套记录时，原问答栏也能直接读取。

| 记录编号 | 示例问题 | 来源 |
| --- | --- | --- |
| `mnist` | 类别 5 有哪些新增错误？这个样本误差主要来自哪一层？ | 逐例预测、单样本干预、板端对照 |
| `mnist` | 样本 #620 的模拟器和板端结果一致吗？ | 类别、前两名分数与并列处理，下载的 JSON 含可复算的 `ranking` |
| `stress` | 均衡本身贡献了多少误差？模拟器错例在板上重现了吗？ | 三项漂移、板端分类与端口 |
| `stress` | 样本 #106 板端结果是什么？ | 单行标签、模拟器与实机预测 |
| `mnist` | 5→0 有哪些新增错误？ | 指定浮点类别和量化类别的样本号 |
| `adapt`、`split` | 这次改了哪些节点？这一段为什么留在 CPU？ | 改写证明、切点与最终复核 |
| `adapt` | 为什么 Softsign 在模拟器正常，上板却超限？旧写法在哪个区间误差最大？ | [表达式对照与新留出结果](edge-workflow.md#softsign-板端复核) |
| `B-ac1e374d267a4707` | 这批现场数据还过不过，哪些样本是新的？ | 批次、偏移和额外编译预算 |
| `B-a1ece453d0dae18d` | 这批续搜沿用了哪个前沿？ | 两次回灌的 Pareto 前沿与独立复核状态 |
| `schedule`、`same` | 哪些轮次超时？ | [实机日志与调度计划](edge-workflow.md) |
| `schedule` | 多次复测后，同核和分核分别超时多少次？ | [交替 10 组的逐轮实测](benchmarks/schedule-pairs.csv) |
| `schedule` | 第 8 组分核超时多少次？ | 指定组号的执行顺序和每种安排的实测结果 |
| `qwen` | 为什么没有推荐这个 RKLLM？ | [独立的文本验收记录](rkllm.md) |

回答的 `kind=record` 时，`record_sha256` 绑定当前实验，`sources[].record_tool` 指明取数操作，`sources[].sha256` 校验该操作的结构化事实，`lines=null`。本地文档检索的行号仍为数组。模型提交的 JSON 只允许一个枚举值。后端从证据生成可见文字和表格，缺失证据时会拒答或退回规则。`check-answer` 能重现内容，但不能认证操作者身份，也不能判断所有语义选择都合理。

## JSON 接口与自动化验收

### 保存并离线复核

```console
python -m rknn_bridge knowledge --schema
python -m rknn_bridge ask "与 SDK 自动混合量化相比，准确率和体积怎样？" --digits 32 --model qwen3:8b --require-llm -o rknn-answer-32.json
python -m rknn_bridge check-answer rknn-answer-32.json --digits 32 --question "与 SDK 自动混合量化相比，准确率和体积怎样？" --expect-operation benchmark --require-llm
```

`-o` 原子写入新的 UTF-8 文件，可避免终端重定向时的编码问题。网页“下载回答 JSON”与命令行共用此格式。自己的实验用 `--study run01/study.json` 替换 `--digits 32`。两条命令需要相同的原始问题、实验和知识库内容。

`check-answer` 不调用模型。知识问答会重新检索并核对段落位置、文件 SHA-256、引用句及建议。实验问答会重新计算推荐、消融、测试集指标与策略回放中的相关字段。`question_sha256` 对去除两端空白的提问字符串使用项目的[规范化 JSON 指纹](../rknn_bridge/json_input.py)。`study_sha256` 使用通过校验的实验字段。不同资料集合会改变 BM25 分数和排序，可能需要重新生成回答。

- `ask` 返回 0 表示生成了可读结果。`insufficient_evidence` 优先返回 3。请求了 `--require-llm` 却走规则、纯检索或降级时返回 4。用 `-o` 也会保留这些诊断结果。
- `check-answer` 的 `passed=true` 对应退出码 0。无法复算、缺证据或不满足指定操作时返回 3。无效文件等输入错误可能返回 1。自动化处理应同时检查退出码和 JSON。
- 复核证明随附证据和本地数据一致，无法证明来源真实、模型身份或选句相关性。`--require-llm` 核对记录中的调用状态。已知任务可用 `--expect-operation` 防止模型选择了错误工具。业务门槛请单独用 `review-study --require-confirmed` 和 `check-report` 执行。回答可复算时，实验仍可能是 `rejected` 或 `no_match`。

### 服务端点

仅限本机。POST 使用 `Content-Type: application/json`。不接受请求指定磁盘路径、模型地址、执行命令或自定义工具。`/api/ask` 留给原有录音、报告与手册问答，结构化接口用 `/api/knowledge/ask`。

| 方法 | 路径 | 内容 |
| --- | --- | --- |
| GET | `/api/health` | 已配置模型和音频探针状态。实际调用是否成功以问答返回值为准 |
| GET | `/api/knowledge`、`/api/knowledge/schema` | 内存索引清单及结构化问答契约 |
| GET | `/api/study/demo` | 双输出示例及 `study_id` |
| GET | `/api/study/digits`、`/api/study/digits/16` | 手写数字示例，默认 32×，可指定 1 至 128 的 2 的幂 |
| GET | `/api/study/sweep` | 八档已测方案、测试集对照和策略回放 |
| POST | `/api/study` | 请求体直接放 `study.json`，最大 2 MiB。返回 `study_id` 和复算结果 |
| POST | `/api/study/review` | `{"study_id":"…","limits":{"rmse":{"logits":0.02},"bytes":null,"fp16_groups":1}}`，按完整约束预览 |
| POST | `/api/study/case` | `{"study_id":"…","name":"Cedar17"}`，名称可省略，返回文件名和 Markdown 文本，不写入服务器目录 |
| GET | `/api/study/mnist` | 公开 CNN 的原始候选、独立复核与留出报告摘要 |
| GET | `/api/report/mnist` | 10,000 张测试图的内置汇总，含按召回率降幅排序的类别指标和 `report_id` |
| POST | `/api/report/case` | `{"report_id":"…","name":"MnistTest12"}`，也可使用从 `POST /api/report` 得到的编号 |
| POST | `/api/knowledge/ask` | `{"question":"…"}` 检索本地资料。加 `study_id` 切换到实验分析，可再传入 `limits` |
| GET | `/api/library`、`/api/library/mnist` | 实验编号列表与单条记录的证据面板 |
| POST | `/api/knowledge/ask` | `{"record_id":"mnist","question":"类别 5 有哪些新增错误？"}`，不能同时传入另一份上下文 |
| POST | `/api/library/schedule` | 传 `rounds` 与有序 `jobs` 数组，每项含本机记录 `id`、`mask`、`budget_ms`。服务器复核验收戳并返回可下载的计划 |

问题长度为 1 至 1,000 个字符，提问请求体不超过 16 KiB。服务最多保留 96 份内存记录，30 分钟后或服务重启后过期，超出容量时先淘汰最早的记录。HTTP 410 时重新导入。一次只处理一个问答请求，繁忙时返回 429。

### 用 Python 消费返回值

在另一个终端启动模型工作台后运行以下脚本。需要安装 `jsonschema`，也可在项目中执行 `python -m pip install ".[test]"`。示例从已安装的包加载 Schema，使用本地内置资料复算回答。如果服务额外加载了自己的文档，把 `KnowledgeBase()` 换成 `KnowledgeBase("local-knowledge")`。

```python
import http.client
import json
from importlib.resources import files

import jsonschema
from rknn_bridge.answer_check import check_answer
from rknn_bridge.knowledge_base import KnowledgeBase
from rknn_bridge.lab_sweep import digits
from rknn_bridge.study import validate_study


def call(path, data=None):
    conn = http.client.HTTPConnection("127.0.0.1", 8765, timeout=130)
    try:
        body = json.dumps(data).encode() if data is not None else None
        conn.request("POST" if body else "GET", path, body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        obj = json.load(response)
        if response.status != 200:
            raise RuntimeError(obj)
        return obj
    finally:
        conn.close()


record = call("/api/study/digits/32")
question = "与 SDK 自动混合量化相比，准确率和体积怎样？"
answer = call("/api/knowledge/ask", {"study_id": record["study_id"], "question": question})
schema = files("rknn_bridge").joinpath("lab_contract.json").read_text(encoding="utf-8")
jsonschema.validate(answer, json.loads(schema))
data, test, _ = digits("32")
check = check_answer(KnowledgeBase(), answer, question, study=validate_study(data),
                     benchmark=test, expect_operation="benchmark", require_llm=True)
if not check["passed"] or check["decision_status"] != "confirmed":
    raise RuntimeError(check)
print(answer["comparison"]["methods"]["tune"]["correct"])
```

预期打印 235。无模型时可去掉 `require_llm=True`。结构化问答中，`mode` 可为 `llm`、`extractive` 或 `rules`。`status` 可为 `answered`、`insufficient_evidence` 或 `fallback`。模型不可用、输出字段不符合约束或引用不存在时会保留本地结果及 `fallback_reason`。此时不会执行模型返回的自由文本。

| `kind` | 可供后端读取的字段 |
| --- | --- |
| `knowledge` | `claims[].ref` 连接到 `sources[].id`，每条引用包含原句、出处、页行范围和文件指纹。`action` 仅表示下一步建议 |
| `study` | `operation`、`requested_limits`、`proposed_limits`、`decision` 与 `evidence`。有数据时另附 `ablation`、`comparison` 或 `strategy_replay` |

七种只读工具分别是当前筛选 `selection`、最多保留一组 `one_group`、不超过 PTQ 体积 `ptq_size`、分支消融 `interaction`、独立复核 `holdout`、板端测量边界 `board` 和带标签对照 `benchmark`。新约束只预览，用户导入的实验不会套用内置数字测试成绩。未测过的组合会标为 `unmeasured`，不补造误差。

## 评测与已知误差

[评测脚本](../examples/knowledge_eval.py)使用仓库内置知识库和 32× 实验。省略 `--model` 运行整段摘录和规则对照，即使外部设置了默认模型也不会调用它。脚本不读取外部 PDF。

```console
python examples/knowledge_eval.py
python examples/knowledge_eval.py --model qwen3:8b
python examples/knowledge_eval.py --paraphrases
python examples/knowledge_eval.py --paraphrases --model qwen3:8b
python examples/knowledge_eval.py --transfer
python examples/knowledge_eval.py --transfer --model qwen3:8b --runs 5
python -m examples.knowledge_eval --records --model qwen3:8b
python -m examples.knowledge_eval --record-queries --model qwen3:8b
python -m examples.knowledge_eval --record-transfer --model qwen3:8b
python examples/knowledge_eval.py --controls --model qwen3:8b
python examples/knowledge_eval.py --classes --model qwen3:8b
```

| 题集 | 纯检索 / 规则 | Qwen3 8B | 检查内容 |
| --- | ---: | ---: | --- |
| 标准知识题 | [20/20](benchmarks/rules-canonical.json) | [20/20](benchmarks/qwen-canonical.json) | 引用预定章节且包含预定字面量 |
| 改写知识题 | [10/10](benchmarks/rules-paraphrases.json) | [8/10](benchmarks/qwen-paraphrases.json) | 同上 |
| 标准工具题 | 7/7 | 7/7 | 操作码相同 |
| 口语工具开发题 | 20/21 | 20/21 | 操作码相同 |
| 0.7 追加工具题 | [9/21](benchmarks/rules-transfer.json) | [18/21](benchmarks/qwen-transfer.json) | 操作码相同 |
| 0.8 加入单样本归因 | [10/22](benchmarks/rules-tools-22.json) | [19/22](benchmarks/qwen-tools-22.json) | 原 21 题仍为 18/21，归因题 1/1，连续三轮相同 |
| 工作台内置提示 | 同一工具另有单测 | [30/30](benchmarks/qwen-records.json) | 选中指定操作并成功复算，含 RKLLM 验收、底座实编、版本升级、按图查询和板端证据。示例提示是集成测试，单独计分 |
| 实验记录改写题 | 5/23 | [20/23](benchmarks/record-queries.json) | 另有 3 题由规则接管。缺证据时两种方式均拒答 5/5 |
| 实验记录追加题 | 4/23 | [22/23](benchmarks/record-transfer.json) | 另有 1 题由规则接管。缺证据时两种方式均拒答 5/5 |

实验记录两组问题都检查操作、回放结果和指定事实，单类查询还会排除另一类的错误编号。它们刻意避开按钮原话，对精确关键词规则不利。两组各有 23 个可回答问题和 5 个缺证据的问题。启用规则接管后，各组均答对 23 题，接管题不计入模型独立命中。追加题中「缩放通道后再转 INT8」的问题由规则接管。两组题都已用于开发和回归，不能当作外部盲测。

早期只抽查 4 张 MNIST 时，[改写题对照](https://github.com/sakuraYYC/rknn-bridge/blob/804ca5bcc7abff0e0d82b72442366666c88dc5d5/docs/benchmarks/record-queries.json)从只给工具说明和示例的 16 题，提升到提供实际记录摘要的 20 题。[追加题首测](https://github.com/sakuraYYC/rknn-bridge/blob/804ca5bcc7abff0e0d82b72442366666c88dc5d5/docs/benchmarks/record-transfer.json)的两个错误涉及只查数字 5 时返回了全部类别、把十组交替复测误当作单次调度。完整回放后，MNIST 的板端差异题改为检查 #620。当前结果使用新记录的指纹，历史结果只对应当时的样本范围。

另外用 8 个倍率和 4 种量化方式生成 32 个固定格式的问题，以本机 Qwen 查询答对数量和文件字节数。[32 个结果](benchmarks/qwen-controls.json)都与实测表相符，并可在关闭模型时复核。另用 MNIST 的 10 个类别测试“从报告导出、检索、回答、复核”。[纯检索](benchmarks/rules-classes.json)和 [Qwen](benchmarks/qwen-classes.json)各命中 10/10，均拒绝 3 条无效请求。这些测试检验按条件定位资料和 JSON 解析，不能代表自由提问的准确率。

- **检索和选句分开评。** 30 道知识题的预定段落都排在首位。Qwen 的全部 30 份回答都能在引用段落逐字定位，28 份命中目标字面量。改写题中漏掉“开发板”和“分类”两个期望词。标准题的证据文字中位长度由整段摘录的 154 字符降为 73，改写题从 159 降为 75。更短的回答有可能漏掉限定条件。另有相同的 3 个无关问题，两种方式均拒答。命中目标字面量不能证明语义完整或回答正确。
- **追踪调整历史。** 口语开发题初测为[规则 4/21](benchmarks/tools-initial-rules.json)、[模型 16/21](benchmarks/tools-initial-qwen.json)。同步改进两者后，用另一组追加题首次检查，当时[规则 9/21](benchmarks/tools-frozen-rules.json)、[模型 16/21](benchmarks/tools-frozen-qwen.json)。后续将模型选择的内部枚举改为中文操作名，后端继续收到稳定的英文码。后续复跑的这组题已经用于回归检查，不能当作未见数据。
- **检查稳定性。** 一次[较早运行](benchmarks/qwen-prior-transfer.json)为 18/21，[加入均衡对照前的五轮](benchmarks/qwen-before-equalization.json)每轮为 17/21。加入第四项对照、更新工具说明后[连续五轮](benchmarks/qwen-stability.json)每轮为 18/21，105 次输出都能按本地数据复算。三道稳定错题涉及当前方案筛选与体积上限。只看所选工具能否算出合法结果会漏掉这类错误。保留每次运行数据，不对差异原因作推断。
- **记录测试条件。** 本机使用 Ollama 0.40.21、`qwen3:8b` Q4_K_M、temperature 0、关闭思考。标准知识题模型调用耗时中位数 405.5 ms，P95 为 580 ms。标准工具题分别为 184 ms 和 255 ms。该数字包含本机模型 HTTP 往返，不含建立文档索引与首次安装，不能推算其他设备上的速度。题目由项目开发过程编写，未做外部盲评。

[混合精度排查](showcase.md) · [复现量化与独立验收](precision-search.md) · [录音和原有接口](voice-lab.md)
