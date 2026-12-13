# 用独立浮点参考验收 RKLLM

## DeepSeek R1 与 SmolLM2 实测

被测语言模型与解释模型分开。可在实验库选择 [DeepSeek 两档](http://127.0.0.1:8766/lab#records/deepseek-r1) 或 [SmolLM2 单档](http://127.0.0.1:8766/lab#records/smollm2)。本次用 Qwen3 8B 解读 DeepSeek，用 DeepSeek R1 1.5B 解读 SmolLM2，两份问答均通过独立复算。没有本地模型时也能使用规则查看记录。

使用固定的 [Rockchip RKLLM](https://github.com/airockchip/rknn-llm) 1.3.1、RK3588、W8A8、3 核、最大上下文 512。每个任务有两次预算，困惑度上限 60，逐 token 一致率下限 90%。先在 CPU 计算 Hugging Face FP32 参考，再用 `get_logits()` 比较相同的目标位置。下表记录各自留出问题的实际结果。

| 模型与权重来源 | hybrid_rate | 一致的 token | 量化困惑度 | PC 验收 |
| --- | ---: | ---: | ---: | --- |
| [DeepSeek R1 Distill Qwen 1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/tree/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562) | 0 | 310 / 353，87.82% | 11.1428 | 一致率不足 |
| 同一底座、相同问答 | 0.5 | 328 / 353，92.92% | 11.2660 | 通过 |
| [SmolLM2 135M Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) | 0 | 131 / 141，92.91% | 4.6901 | 通过 |

DeepSeek 使用 12 条校准、24 条留出，浮点困惑度 10.9719。第二档的困惑度略升，一致率提高了 18 个 token，满足两条门槛。不同模型的分词器和样本不同，请在同一任务内比较。数据见 [DeepSeek 输入与计划](../examples/rkllm/deepseek-r1)、[逐题分数](../rknn_bridge/lab_deepseek_r1.json)、[SmolLM2 输入与计划](../examples/rkllm/smollm2) 和[逐题分数](../rknn_bridge/lab_smollm2.json)。

### 按同一计划重跑

先准备下文的独立镜像、对应本地 HF 目录与足够的磁盘。示例问答已经套用模板，可直接使用。临时目录和输出目录均由本机管理，运行中不向公网发送问题。输出目录必须尚不存在。

```console
rknn-bridge rkllm-inspect ./models/DeepSeek-R1-Distill-Qwen-1.5B --hybrid-rate 0 --hybrid-rate 0.5
rknn-bridge rkllm ./models/DeepSeek-R1-Distill-Qwen-1.5B --calibration examples/rkllm/deepseek-r1/calibration.json --holdout examples/rkllm/deepseek-r1/holdout.json --target rk3588 --quantized-dtype w8a8 --num-npu-core 3 --hybrid-rate 0 --hybrid-rate 0.5 --budget 2 --max-context 512 --max-ppl 60 --min-agreement 0.9 -o build/deepseek
rknn-bridge rkllm-ship build/deepseek/rkllm.json --trial L01 --model ./models/DeepSeek-R1-Distill-Qwen-1.5B --calibration examples/rkllm/deepseek-r1/calibration.json --holdout examples/rkllm/deepseek-r1/holdout.json -o build/ship-deepseek
rknn-bridge check-rkllm-package build/ship-deepseek
```

另一个可复现的案例是 SmolLM2 隐藏层宽度 576，在此版 SDK 与芯片组合下，非零混合比例的尝试中途退出，进程返回 0 但没有 `scores.json`。现在会在编译前标出该限制，默认中止。显式指定 `--skip-unsupported` 后只运行原预算内通过预检的档位。`preflight.json` 保留原始次序和被跳过的比例，不会递补预算外的候选。

```console
rknn-bridge rkllm ./models/SmolLM2-135M-Instruct --calibration examples/rkllm/smollm2/calibration.json --holdout examples/rkllm/smollm2/holdout.json --hybrid-rate 0 --hybrid-rate 0.5 --skip-unsupported --min-agreement 0.9 -o build/smollm2
```

使用自有问答时，先为校准与留出各准备一个原始 JSON 数组，每条形如 `{"input":"什么是量化？","target":"用低精度表示数值。" }`。`rkllm-data` 只接收未套模板的原文，预设 `plain`、`chatml`、`deepseek-r1`、`smollm2`，不会运行外部模板代码。对照去重时去掉已知聊天包装，统一全半角、大小写和空白。推理保留所选模板和答案原文。

```console
rknn-bridge rkllm-data --template deepseek-r1 --calibration ./cal.json --holdout ./held.json -o build/my-qa
```

浮点参考不完整、进程失败、缺少二进制或逐题分数无效时，`failure.json` 记录失败档位和已消耗预算。已产生的文件可用于排查，未完成的实验不会生成可验收报告。

### 从验收记录装配到板端

`rkllm-ship` 复核原始计划、模型目录指纹、两份问答、逐题分数及各次编译的二进制。未通过的 L00 不能装配。目录包含被选中的 `model.rkllm`、配方、报告、验收戳、C++ 源文件与 CMake 配置。请使用可信来源的包和运行时，校验和只能检查一致性。

在 Linux 板上准备 C++17、CMake、OpenSSL、JsonCpp、pkg-config 和含 `rkllm.h`、`librkllmrt.so` 的 RKLLM 目录。在包外构建。

```console
cmake -S build/ship-deepseek -B build/text -DRKLLM_ROOT=/opt/rkllm
cmake --build build/text --target bridge-text
build/text/bridge-text check build/ship-deepseek
build/text/bridge-text --check-driver
```

本轮在 Orange Pi 5 Plus 上编译运行器并分别检查了两个实际包。文件校验通过，板端驱动为 0.8.8，运行前检查要求至少 0.9.7，两个包均在模型初始化前停止。也可用 `check-rkllm-package build/ship-deepseek --driver 0.8.8` 重现退出码 3。`--driver` 只比较传入版本，不能代替板上实跑。**尚无有效的语言模型板端速度和内存成绩。** [图 1105 的板端数字](local-models.md)仅属于 RKNN 小图。

## Qwen2.5 基准

本例的被测模型是 [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)，工作台的解释模型是本机 Ollama 上的 Qwen3 8B。解释端只选择读取哪一份记录，指标由 Python 复算。被测对象的 logits 不交给解释模型。若服务返回与被测模型相同的标准化模型名，问答会退回规则。换名部署时仍需操作者核实权重身份。

## 先查看实测结论

```console
python -m rknn_bridge ask "为什么没有推荐这个 RKLLM？" --record qwen
python -m rknn_bridge voice-lab --model qwen3:8b
```

在[实验库](http://127.0.0.1:8765/#records/qwen)中可以看到逐档结果。实际使用 12 条校准问答、8 条独立留出问答、129 个答案 token。目标 RK3588、W8A8、3 个 NPU 核心，预算 2 次，预先设置困惑度上限 60、逐 token 一致率下限 94%。浮点参考困惑度为 49.0405。

| 配方 | hybrid_rate | 困惑度 | 与浮点 top-1 相同 | 结论 |
| --- | --- | --- | --- | --- |
| L00 | 0 | 56.4521 | 108/129，83.72% | 一致率不足 |
| L01 | 0.5 | 51.3741 | 117/129，90.70% | 一致率不足 |

**两档均拒绝推荐**。只在事后把一致率下限调到 90% 时，L01 通过、L00 仍失败。预览不改原始报告，不追加编译，也不签发验收戳。正式改变阈值后需要新的独立留出集。8 条问答只用于检查这条流程，不能据此推断通用对话质量。[查看每条问答的 token 数与负对数似然](../rknn_bridge/lab_records.json)

## 换一批问题重新验收

从 Studio 侧栏打开[语言模型验收](http://127.0.0.1:8766/lab#records/qwen-confirmation)。默认展示正式验收。「逐题移除」用于检查样本影响。「两批合并试算」用于检查数据构成的影响。两种试算都不能生成交付凭证。

第二次实验保留上次的模型、12 条校准问答、两档配方和两次编译预算。在[编译前的计划](../examples/rkllm/confirmation/plan.json)中把一致率下限固定为 90%，困惑度上限仍为 60。改用[24 道新题](../examples/rkllm/confirmation/holdout.json)，内容涉及图像、语音和软件基础。程序核对了归一化后的问题，与校准和首轮验收均无文本重复。相似语义并未完全排除。

| 第二轮正式验收 | 困惑度 | 与浮点 top-1 一致 | 逐题移除后的一致率范围 | 改变判定的次数 |
| --- | ---: | ---: | ---: | ---: |
| L00，比例 0 | 4.7031 | 324/353，91.78% | 91.29% 至 92.79% | 0/24 |
| L01，比例 0.5 | 4.7529 | 330/353，93.48% | 93.01% 至 94.12% | 0/24 |

本轮浮点困惑度为 4.5672。**两档都通过了本轮门槛**。L01 的首选 token 多匹配 6 次，困惑度却略高。前一项只比较两个模型的首选，后一项取决于各个目标 token 的概率。两批问题的浮点困惑度相差很大，不应把跨批差异解释成量化带来的提升。[本轮完整分数](../rknn_bridge/lab_rkllm.json) · [离线复算输入](../rknn_bridge/lab_rkllm_inputs.json)

**合并后只有 L01 满足试算条件。** 两次编译同一档得到的产物 SHA-256 相同。用两批共 482 个答案 token 重新汇总，沿用第二轮门槛。L00 为 432/482（89.63%），困惑度 9.1462。L01 为 447/482（92.74%），困惑度 8.9874。第一批参与过门槛选择，合并值只用于分析，不替代任何一次独立验收。两轮都只报告 PC 结果。

![本地 Qwen 回答跨批试算，左侧保留正式验收与试算的区别](studio-llm.png)

### 无需权重即可核对

在安装本版本的环境里，从仓库根目录运行。以下命令不会调用编译器。最后两条也可以在有本机 Ollama 的环境加 `--model qwen3:8b`。

```console
rknn-bridge check-rkllm rknn_bridge/lab_rkllm.json --plan examples/rkllm/confirmation/plan.json --calibration examples/rkllm/calibration.json --holdout examples/rkllm/confirmation/holdout.json --previous-holdout examples/rkllm/holdout.json
rknn-bridge ask "RKLLM 去掉第 2 题后会怎样？" --record qwen-confirmation
rknn-bridge ask "两批问答合并试算后，RKLLM 哪档达标？" --record qwen-confirmation
```

`check-rkllm` 对照计划、数据指纹、逐题分数与原结论。每次仅移除一条问答，再按剩余 token 数和负对数似然复算，不改写原数据。题号从去重后的第 1 题开始。只有一道题时不做移除。界面最多展示前 16 档、每档前 128 道题，汇总仍覆盖每档的所有题目。这是单题影响检查，不能当成统计置信区间。

不传 `--model` 和 `--artifacts` 时，`model_verified`、`artifacts_verified` 均为 `false`。这表示只查了记录的内部一致性。只有拿到实际文件才能核对二进制内容。结果中的计划和报告指纹使用[规范化 JSON](../rknn_bridge/json_input.py)。本地指纹不能证明文件发布者身份，也不能证明计划的创建时间。

## 准备独立环境

从本机 HF 目录读取 safetensors、配置和分词器。测试模型权重文件的 SHA-256 为 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`。项目 wheel 仅附工具代码、实验摘要与 [Dockerfile](../rknn_bridge/environments/rkllm/Dockerfile)，没有模型、厂商安装包或运行时库。构建镜像需要联网，也可以在另一台机器构建后用 `docker save` 和 `docker load` 转移。后续计算容器禁用网络。

```console
docker build --platform linux/amd64 -t rknn-bridge/rkllm:1.3.1 rknn_bridge/environments/rkllm
python -m rknn_bridge rkllm ./models/Qwen2.5-0.5B-Instruct --calibration examples/rkllm/calibration.json --holdout examples/rkllm/holdout.json --target rk3588 --quantized-dtype w8a8 --num-npu-core 3 --hybrid-rate 0 --hybrid-rate 0.5 --budget 2 --max-context 512 --max-ppl 60 --min-agreement 0.94 -o build/language
```

本例第二条命令预期返回 3。`plan.json` 在调用编译器前保存。每档产生 `recipe.json`、`scores.json` 和 `model.rkllm`。`rkllm.json` 保留 SDK 版本、请求比例、实际尝试次数、跳过次数、两份数据指纹、阈值与每条问答的统计。每个比例最多执行一次，预算不足时按输入顺序截断。构建失败会中止并保留已落盘的计划与中间结果。

输入 GGUF 时，把模型参数替换为本地 `.gguf`，并指定 `--reference ./models/同源浮点目录` 以提供一致的原始分词器和浮点权重。已有 GGUF 入口和参数测试，本轮实测使用 HF。未经核实的词表映射或权重来源不能用于比较。

### 重跑第二轮并核对实际产物

下面使用相同的本地权重及 SDK。第一轮结果目录为 `build/language`。第二轮会单独使用两次编译预算。输出目录必须是新的。

```console
rknn-bridge rkllm ./models/Qwen2.5-0.5B-Instruct --calibration examples/rkllm/calibration.json --holdout examples/rkllm/confirmation/holdout.json --target rk3588 --quantized-dtype w8a8 --num-npu-core 3 --hybrid-rate 0 --hybrid-rate 0.5 --budget 2 --max-context 512 --max-ppl 60 --min-agreement 0.90 -o build/confirmation
rknn-bridge check-rkllm build/confirmation/rkllm.json --calibration examples/rkllm/calibration.json --holdout examples/rkllm/confirmation/holdout.json --previous-holdout examples/rkllm/holdout.json --previous-report build/language/rkllm.json --model ./models/Qwen2.5-0.5B-Instruct --artifacts build/confirmation -o build/confirmation/audit.json
```

`--plan` 默认读取本轮报告同级的 `plan.json`。`--artifacts` 逐档检查 `recipe.json`、`scores.json` 和 `model.rkllm`。如果两轮模型、浮点参考、校准集、同档配方和产物指纹不一致，或两组留出问题重叠，程序会拒绝合并。去掉 `--previous-report` 可以仅检查本轮与历史问题是否重复。`--previous-holdout` 也可省略，此时只检查本轮。退出码 0 表示本轮至少一档通过，3 表示全部被拒绝，1 表示输入或证据校验失败。合并试算不影响退出码。

### 在工作台对比自己的两批记录

默认输出的复核摘要不含问答原文。希望在实验库里随时重算时，在可信的本地实验目录执行以下命令。`--save-comparison` 会在当前 `rkllm.json` 旁生成 `rkllm-comparison.private.json`，**包含校准问答、两批留出问答的原文、上轮分数和本轮计划**。请勿分享此文件或整个目录。仓库已忽略此文件名。它与 `-o` 互斥，单文件上限为 16 MiB，已有同名文件时不会覆盖。

```console
rknn-bridge check-rkllm build/confirmation/rkllm.json --calibration examples/rkllm/calibration.json --holdout examples/rkllm/confirmation/holdout.json --previous-holdout examples/rkllm/holdout.json --previous-report build/language/rkllm.json --save-comparison
rknn-bridge voice-lab --library build
```

进入「实验库」，选择 `confirmation` 的「语言模型验收」，切到「两批合并试算」。每次打开都重新核对两批指纹和输入，按逐题分数复算。页面与本地模型只收到指标和摘要。私有文件内容不匹配时，工作台保留当前正式验收，停用合并并解释原因。若不保留原文，可以随时用上节只生成摘要的命令复核。

## SDK 版本与口径

映射依据 [瑞芯微 RKLLM SDK 1.3.1 指南](https://github.com/airockchip/rknn-llm/blob/f7390530443bf84f0394255a449d7cbe81e69d1c/doc/Rockchip_RKLLM_SDK_CN_1.3.1.pdf) 的量化表。命令行按芯片验证，默认值面向 RK3588。项目只对下表给出的组合开放入口，其他芯片没有逐项实测。

| 芯片 | 最大核心数 | 可选量化类型 |
| --- | --- | --- |
| rk3588 | 3 | w8a8、w8a8_g128、w8a8_g256、w8a8_g512 |
| rk3576 | 2 | w4a16、w4a16_g32、w4a16_g64、w4a16_g128、w8a8 |
| rv1126b | 1 | w4a16、w4a16_g32、w4a16_g64、w4a16_g128、w8a8 |
| rk3562 | 1 | w8a8、w4a16_g32、w4a16_g64、w4a16_g128、w4a8_g32 |

[校准集](../examples/rkllm/calibration.json)与[留出集](../examples/rkllm/holdout.json)均为 `input`、`target` 字符串对象的 JSON 数组。先做 Unicode NFKC、大小写与空白归一化，再按问题内容跨集合去重。相同问题即使答案不同也只保留第一次。去重后没有留出问题会拒绝启动。

1. 单独进程用 Hugging Face float32 CPU 算浮点 logits。对提示和答案分别编码后拼接，保留 token ID、答案起点、浮点 top-1 及负对数似然总和。
2. `build` 只把校准 JSON 传给量化器。编译后调用 `get_logits()`，复用浮点参考的 token ID。取位置 i−1 的 logits 预测第 i 个 token，只计答案部分。上下文超限会报错。
3. 困惑度等于所有答案 token 的负对数似然之和除以 token 总数后取指数。一致率等于量化与浮点模型 top-1 相同的 token 数除以总数。两项分别约束概率分布与首选 token，独立于解释端的回答质量。

```console
rknn-bridge rkllm-preview build/language/rkllm.json --max-ppl 60 --min-agreement 0.9 -o build/language/preview.json
rknn-bridge voice-lab --library build --model qwen3:8b
```

## 实机性能的证据要求

在[原生运行器](edge-workflow.md)的 CMake 配置中加入 `-DRKLLM_ROOT="$RKLLM_ROOT"`，指向有 `rkllm.h` 和匹配的 `librkllmrt.so` 的目录。具备兼容驱动时，可把单个产物同步到板上运行。

```sh
bin/bridge-text model.rkllm runtime.json "请用一句话解释量化。" > runtime.log 2>&1
```

将板端生成的 JSON 和原始日志取回开发机，放到实验同级目录。

```console
rknn-bridge rkllm-board build/language/rkllm.json --trial L01 --result build/language/runtime.json --log build/language/runtime.log -o build/language/board.json
```

本轮设备驱动为 0.8.8。1.3.1 运行日志要求至少 0.9.7，早期试跑尽管返回了统计字段，日志却出现矩阵运算失败。程序丢弃这些统计，并在新版运行器中增加驱动预检。**本次没有有效的 RKLLM 吞吐量或内存成绩**。代码只接受产物与版本匹配且没有运行错误的原始日志。即便可用，`vmhwm_mb` 也代表进程峰值驻留内存，不能据此声称测得了独立显存或 NPU 专用内存。
