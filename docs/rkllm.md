# 用独立浮点参考验收 RKLLM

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

## 准备独立环境

从本机 HF 目录读取 safetensors、配置和分词器。测试模型权重文件的 SHA-256 为 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`。项目 wheel 仅附工具代码、实验摘要与 [Dockerfile](../rknn_bridge/environments/rkllm/Dockerfile)，没有模型、厂商安装包或运行时库。构建镜像需要联网，也可以在另一台机器构建后用 `docker save` 和 `docker load` 转移。后续计算容器禁用网络。

```console
docker build --platform linux/amd64 -t rknn-bridge/rkllm:1.3.1 rknn_bridge/environments/rkllm
python -m rknn_bridge rkllm ./models/Qwen2.5-0.5B-Instruct --calibration examples/rkllm/calibration.json --holdout examples/rkllm/holdout.json --target rk3588 --quantized-dtype w8a8 --num-npu-core 3 --hybrid-rate 0 --hybrid-rate 0.5 --budget 2 --max-context 512 --max-ppl 60 --min-agreement 0.94 -o build/language
```

本例第二条命令预期返回 3。`plan.json` 在调用编译器前保存。每档产生 `recipe.json`、`scores.json` 和 `model.rkllm`。`rkllm.json` 保留 SDK 版本、请求比例、实际尝试次数、跳过次数、两份数据指纹、阈值与每条问答的统计。每个比例最多执行一次，预算不足时按输入顺序截断。构建失败会中止并保留已落盘的计划与中间结果。

输入 GGUF 时，把模型参数替换为本地 `.gguf`，并指定 `--reference ./models/同源浮点目录` 以提供一致的原始分词器和浮点权重。已有 GGUF 入口和参数测试，本轮实测使用 HF。未经核实的词表映射或权重来源不能用于比较。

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
