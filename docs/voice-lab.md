# 用实测结果调试端侧模型

工作台默认打开[精度实验](precision-search.md)，可载入混合精度搜索结果和八档压力实验。**录音对比**检查采集质量，**量化报告**检查模型转换后的输出偏差。上传 WAV 只运行原生音频探针，模型转换与精度评估由命令行单独执行。要查询文档和历史案例，请参考[本地知识库与结构化接口](offline-qa.md)。

## 从两个问题开始

### 保留高精度带来了什么收益？

安装此版本后运行 `rknn-bridge voice-lab`，打开终端显示的本机地址。无需安装编译器、Docker 或 Ollama 就能查看已有的量化报告。

1. 选择“量化报告”，点击“载入双输出示例”。这是对[双输出模型实测报告](audit-0.4.0.md)移除本机路径、配置和原始输入名后的副本。基线使用全模型 PTQ，当前方案将灰度分支保留为 FP16，边缘分支使用 INT8。两者在相同的四组输入上用 Toolkit2 模拟器对照 ONNX Runtime。
2. 选择“全部输出”，问“哪些输出相对基线改善了？”。`luma/result` 的 RMSE 从 0.340989 降至 0.029305，`edges` 维持 4.12074。每个输出与自身的基线比较，不同输出的数值尺度可能不同。
3. 点击 `luma/result`，将 RMSE 上限设为 `0.05`。当前方案在限内，基线超限。上限收紧到 `0.01` 时两者都超限。比较使用报告里的原始精度，界面上的短小数只用于显示。阈值应由实际任务确定。
4. 问“还需要复查哪个样本？”，在分析依据中找到当前方案的第 3 组验证输入。这里按**单组平均绝对误差 MAE** 定位，整组数据的 **RMSE** 用来判断是否超过上限。点“导出记录”保存当前测量、最近一轮问答、依据和复测建议。

![灰度输出的上限核验和复测建议](lab-quantization.png)

### 降低增益能解决什么问题？

运行 `rknn-bridge voice-lab --build`，或将 `--build` 换成 `--probe 路径` 使用已编译的探针。首次构建需要 CMake 和 C++17 编译器。Windows x64 用户也可参考[演示包说明](windows-demo.md)。

1. 选择“录音对比”，点“运行诊断”，观察内置的四秒波形。探针把 PCM16 端点 -32768 和 32767 计为满幅样点，达到整段的 1% 时提示削波风险。首末满幅样点之间可能有间隔，结束时间取最后一个满幅样点的右边界。
2. 点“模拟降低增益并复测”。工作台从同一原始信号以一半增益重新生成音频，并保留原始测量作为基线。在此示例里，满幅占比从 5.18% 降至 0%，整段 RMS 下降约 4.91 dB，活动帧从 76% 降至 74%。调小已削波文件的播放音量无法恢复原有波峰。
3. 问“降低增益是否改善了识别率？”，再追问“怎样检查弱音是否也丢失了？”。合成信号可以验证探针和计算逻辑，识别率需要带标注的真实语音实测。
4. 换成自己的文件时，先运行第一次诊断并点“设为基线”，再导入另一段 WAV 运行诊断。保持内容、声源距离和时长一致。服务只核对采样率和时长，无法验证两段内容和环境相同。

![两次测量的差值、分析依据与验证建议](lab-audio-compare.png)

## 启用本机 Ollama

如果已经安装本地模型，先用 `ollama list` 确认名称。以下示例按需下载权重并启动工作台。使用其他已安装模型时替换名称即可。

```console
ollama pull qwen2.5:3b
rknn-bridge voice-lab --build --model qwen2.5:3b
```

也可用环境变量 `RKNN_LAB_OLLAMA_MODEL` 配置。只做报告分析可以省略 `--build`。回答上方显示实际模型名、耗时或回退原因。纯 CPU 首次生成可能较慢，等待期间仍可测量录音。

### 使用另一套本机模型

如果已有一套 Ollama 在默认端口运行，可以为工作台单独指定另一套实例的端口。以下 PowerShell 示例假设本机第二套实例已启动并监听 11435。若只有默认实例，省略两行环境变量即可。

```powershell
$env:OLLAMA_HOST = "127.0.0.1:11435"
$env:RKNN_LAB_OLLAMA_PORT = "11435"
ollama pull qwen3:8b
rknn-bridge voice-lab --model qwen3:8b
```

第一行决定 Ollama 命令行操作哪套服务，第二行决定工作台将请求发到哪个本机端口。模型名取自所选实例的 `ollama list`。提问后运行 `ollama ps` 可查看实际使用的计算设备。工作台对 Qwen3 和 Qwen3.5 请求关闭思考输出，以便在较短的输出预算内生成完整的结构化结果。

- **上下文问答**。程序先核对样本、输出和阈值，从实测数据提取变化方向、是否超限等观察结果。它把这些观察结果、问题、相关手册要点和允许的复测选项送给本机模型。模型使用[结构化输出](https://docs.ollama.com/capabilities/structured-outputs)选择证据与复测步骤。服务校验返回的引用、动作和格式，按编号填回实测数值。
- **实验设计**。对采样率和时长一致的两段录音，模型选择下一项实验和需要固定的变量，例如用标注语音验证识别率，同时控制背景噪声。程序从预先核对过的实验说明中组合出步骤。追问“还有什么代价？”时会排除上一项实验，避免重复。单段录音和量化报告保留模型生成的解释，仍需对照实测依据检查语义。
- **知识库问答**。将分析对象切换为“本地知识库”。工作台检索[随包手册](../rknn_bridge/lab_guide.md)、量化案例和用户指定的本地文档，用 BM25 排序，取最多三个候选片段。模型选择证据句，程序填回原文。未命中时明确提示资料不足。使用 `/api/knowledge/ask` 可取得结构化响应。
- **数据范围**。工作台只连接本机 `127.0.0.1`，端口默认为 `11434`。原始录音、报告里的配方路径、样本文件名和模型输出名不会自动拼入模型请求。用户自己写在问题中的内容会随请求传给所配置的模型。离线使用时请选择本地权重。
- **追问和回退**。相同输入、基线、输出和阈值下可沿用上一轮问题、回答和建议。切换实验后重新开始。模型未配置、超时或输出无法核验时，工作台展示规则分析或检索段落。助手不会执行模型生成的命令，也不会修改配方。

## HTTP API

| 接口 | 请求 | 主要返回值 |
| --- | --- | --- |
| GET /api/health | 无 | `probe_available` 和已配置的可选模型名，模型是否可用以生成请求为准 |
| POST /api/analyze | 原始 `audio/wav` 字节，最大 8 MiB | `audio_id`、`metrics`、`findings` |
| POST /api/compare | JSON，含 `audio_id`、`baseline_id` | 当前减基线的 dB、百分点变化以及对照条件 |
| GET /api/report/demo | 无 | 内置报告的 `report_id` 和输出摘要 |
| POST /api/report | `evaluate` 生成的 UTF-8 JSON，最大 2 MiB | `report_id`、样本及重叠计数、各输出 RMSE、变化和最差样本 |
| POST /api/ask | JSON，包含 `question` 和可选上下文 | `mode`、`answer`、`sources`。上下文问答还包含 `answer_id`、`evidence` 和 `actions`。模型模式下另有 `verified` 实测核验和可选的 `control` 控制变量 |

上传的报告需符合 `schema_version=1`，包括每个运行的验证样本数、与校准集重叠的整组样本数，以及每个输出的名称、RMSE 和最差样本编号。最多接收 128 个输出，一次问答最多汇总 6 个，更多时请指定 `output`。报告页按名称重算差值，无法独立验证上传报告的实验来源。

以下 Python 示例只用标准库，可直接对默认端口上的工作台运行。

```python
import json
from urllib.request import Request, urlopen

base = "http://127.0.0.1:8765/api/"
with urlopen(base + "report/demo") as response:
    report = json.load(response)

def ask(question, **context):
    data = json.dumps(dict(question=question, **context)).encode()
    req = Request(base + "ask", data, {"Content-Type": "application/json"})
    with urlopen(req, timeout=150) as response:
        return json.load(response)

scope = dict(report_id=report["report_id"], output="luma/result", max_rmse=0.05)
first = ask("当前方案达标了吗？", **scope)
print(first["mode"], first["answer"], first["evidence"])
again = ask("部署前还缺什么验证？", previous_id=first["answer_id"], **scope)
print(again["answer"], again["actions"])
```

录音问答将 `scope` 换成 `dict(audio_id=当前编号, baseline_id=基线编号)`，单段分析省略 `baseline_id`。兼容接口 `/api/ask` 只传 `question` 时查询随包手册，新增的外部资料与证据校验请使用 `/api/knowledge/ask`。`mode=llm` 表示模型回答，`rules` 表示规则分析，`extractive` 表示文档检索。

记录仅存在进程内存中，最多 96 条，30 分钟后失效，服务重启也会清空。编号失效返回 HTTP 410，输入变化后沿用旧回答返回 400。服务仅监听回环地址，同时允许两个探针和一个问答请求，繁忙时返回 429。单次录音存入临时目录，探针结束或超时后清理。C++ 流式读取 RIFF 数据块，按约 20 毫秒分帧，活动门限为 -40 dBFS，静音显示下限为 -120 dBFS。

## 用同一批波形验证 RKNN

在新的输出目录运行下列命令。如果已生成 voice-demo，可从第二条命令开始。后两次编译使用本机 Linux Docker 引擎。

```console
rknn-bridge voice-demo -o voice-demo
rknn-bridge plan voice-demo/energy.onnx --target rk3588 --dataset voice-demo/dataset.txt --save-recipe voice-demo/ptq.json
rknn-bridge replay voice-demo/ptq.json -o voice-demo/energy.rknn
rknn-bridge evaluate voice-demo/ptq.json --validation voice-demo/validation.txt -o voice-demo/report.json
rknn-bridge check-report voice-demo/report.json --max-rmse energy=0.002 --require-disjoint
```

模型将 1 秒的 16 kHz 单声道 PCM16 按 32768 归一化，排成 float32 的 `[1,1,50,320]`，计算每个 20 毫秒帧的均方能量。使用自己的音频时，`rknn-bridge voice-tensor clip.wav -o clip.npy` 读取首秒，`--start-sample 16000` 读取下一秒。采样率必须匹配，选定窗口须有完整的一秒。用这一约定准备的 NPY 可加入对应模型的校准或验证清单。

| 实测环境 | 校准与验证 | energy 的 MAE | energy 的 RMSE |
| --- | --- | ---: | ---: |
| Toolkit2 2.5.0、RK3588 目标、PC 模拟器对照 ONNX Runtime CPU | 6 段校准、2 段独立验证，共 100 个验证输出 | 0.000597 | 0.000900 |

演示使用带静音、不同频率和增益的合成音。误差单位是归一化信号的均方能量。`0.002` 是此演示的回归阈值。人声识别准确率与实板耗时需要各自的数据和测量。

生成报告后可在工作台导入 `voice-demo/report.json`。只有一套配置时，助手会说明尚缺基线。若要比较两套配置，使用 `evaluate` 的 `--against` 参数传入同一模型的基线配方。

## 面试时怎么验证

- **AI 应用**。展示模型输出的证据和复测建议，再用同一报告收紧阈值。说明为什么把数值计算留在程序中、如何防止不同实验的追问串在一起。用 `tests/test_lab_context.py` 展示异常引用和模型回退。
- **嵌入式**。结合一次满幅时间定位，解释 PCM16、流式读取、固定内存和子进程超时。可以用 `tests/voice_smoke.py` 演示原生探针到 HTTP 接口的端到端验证。
- **机器人端侧**。演示增益对弱音和削波的取舍，再解释如何用独立语音集测识别效果。把模拟器张量误差、任务准确率和实板延迟分开报告。
