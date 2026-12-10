# 用一段录音调试端侧模型输入

录音出现爆音时，可以先检查采集是否已经削波，再决定是否需要调查量化。这个工作台把问题拆成两次可复现的测量：C++ 程序测量原始 PCM，RKNN 模拟器测量同一输入经过模型转换后的张量误差。

## 三分钟演示

1. 在已安装 0.5.0、CMake 和 C++17 编译器的环境运行 `rknn-bridge voice-lab --build`。Windows 可用 Visual Studio C++ Build Tools，Linux 可用 GCC/G++。构建后在同一目录运行 `rknn-bridge voice-lab` 即可复用。若已有可执行文件，直接使用 `rknn-bridge voice-lab --probe 路径`。
2. 打开终端显示的本机网址，对页面自带的合成音运行分析。在波形上找出平顶的位置，查看削波比例。PCM16 中采样值到达 -32768 或 32767 就计作一个满幅样点。规则在满幅样点数达到总样点数的 1% 时给出提示。
3. 在问答区输入“削波后把音量调低能恢复吗”，展开回答引用的手册段落。随后运行 `rknn-bridge voice-demo -o voice-demo`，分别上传生成的 `tone-1.wav` 和 `tone-5.wav`，比较正常增益与过载输入的结果。

实测页面内置的 4 秒样例有 5.18% 的样点达到满幅，76% 的帧超过活动阈值。浏览器中部的平台对应较强的一段合成音。[Edge 和 Linux C++ 探针的实测截图](voice-lab.png)

### 从 HTTP 到 C++

| 接口 | 请求 | 返回 |
| --- | --- | --- |
| GET /api/health | 无请求体 | 探针是否就绪 |
| POST /api/analyze | Content-Type 为 audio/wav，原始 WAV 字节，最大 8 MiB | 指标、按阈值生成的诊断 |
| POST /api/ask | UTF-8 JSON 对象，字段 question | 回答、检索或生成模式、来源段落 |

Python 服务监听回环地址。上传音频写入单次请求的临时目录，以子进程启动 C++ 探针，通过标准输出接收 JSON。探针流式读取 RIFF 数据块并累计均方根、峰值、直流偏移、削波比例和每 20 毫秒的活动帧。活动阈值是 -40 dBFS，静音显示下限是 -120 dBFS。服务最多同时运行两个探针，超时或文件错误也会清理临时目录。

```console
curl -H "Content-Type: audio/wav" --data-binary "@voice-demo/tone-5.wav" http://127.0.0.1:8765/api/analyze
```

在 Windows PowerShell 中使用 `curl.exe`。切换到没有 C++ 工具链的电脑时，可只启动 `rknn-bridge voice-lab` 查看文档问答。网页会显示探针状态。

### 本地手册检索与可选大模型

问答按主题拆分[项目手册](../rknn_bridge/lab_guide.md)，使用英文词、中文相邻双字及 BM25 对段落排序。默认显示首个匹配段落，最多列出两项来源。

要启用生成式问答，先启动本机 Ollama。在安装了 Ollama CLI 的机器上，可以这样准备模型和启动工作台：

```console
ollama pull qwen2.5:3b
rknn-bridge voice-lab --model qwen2.5:3b --probe ./rknn-audio-probe.exe
```

将 `--probe` 的值换成现有探针路径，也可以用 `--build` 构建。已有脚本可继续使用环境变量 `RKNN_LAB_OLLAMA_MODEL`。模型名以 `ollama list` 的结果为准。问题和手册摘录发送至本机 127.0.0.1:11434，音频由 C++ 本地处理。[Ollama 聊天接口](https://docs.ollama.com/api/chat)

在“项目文档问答”中提问后，页面会显示 Ollama 实际返回的模型名和生成请求耗时。HTTP 客户端可检查 `POST /api/ask` 响应中的 `mode`、`model`、`elapsed_ms`、`answer` 和 `sources`。未命中手册时直接提示缺少资料；模型服务不可用时返回 `mode=extractive`，并在 `fallback_reason` 中给出原因。展开参考段落可核对回答中的单位和结论。

![本地模型回答削波问题，展开的手册段落给出判断依据](voice-lab-qa.png)

验收时问“16000 Hz 下 20 毫秒的一帧有多少个样点？”，对照原文和计算 `16000 × 0.020 = 320`。在这台机器上，0.5B 曾将每秒帧数 50 当成答案；同一输入经 Qwen2.5 3B Q4_K_M 的本地 CPU 推理返回 320。这个对比说明，接通生成接口后仍要检查回答能否从资料中得到支持。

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

## 面试中可以展示的工程判断

- **AI 应用方向**。展示一次真实请求和检索来源，再停掉模型服务观察回退。解释为何用确定性规则判断削波，给大模型的输入只有问题与项目手册。使用 AI 辅助开发的经历，可用一个自己实际复现过的失败输入和对应回归测试来讲。
- **嵌入式方向**。从采样字节推导幅值和帧数，展示截断 WAV 的错误反馈。说明 C++ 用固定大小缓冲区处理文件，Python 用超时与并发限制隔离慢请求。可以从 CMake 的 `ctest --test-dir build/voice -C Release --output-on-failure` 复现原生测试，配置时需开启 `BUILD_TESTING`。
- **机器人端侧方向**。比较静音、正常音和削波，再解释活动帧检测与实际语音识别的区别。最后用 RKNN 报告区分采集失真和模型量化误差，指出需要开发板才能取得的延迟数据。
