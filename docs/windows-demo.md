# RKNN Bridge 0.8.0 Windows x64 演示包

完整解压 `rknn-voice-lab-0.8.0-windows-x64.zip`，在解压目录打开 PowerShell。需要 Python 3.10 或以上，首次安装时 pip 可能需要联网下载 Python 依赖。包内已有 C++ 探针、压力实验、量化知识库和示例报告。安装后可离线查看。瑞芯微 SDK、厂商 PDF 和模型权重需要另备。

```powershell
python -m pip install ./rknn_bridge-0.8.0-py3-none-any.whl
python -m rknn_bridge voice-lab --probe ./rknn-audio-probe.exe
```

打开终端显示的本机网址。无需开发板或 Docker 即可演示。先点「实验库」，查看 MNIST 的 8 组干预和板端错例，切换到 RK3588 分核调度，拖动滑块逐轮查看排队与超时。Qwen2.5 0.5B 案例保留了两档量化的独立验收结果。

想查看自己的记录，可在启动命令后加上 `--library 目录`。内置案例只读，生成调度计划需要两个同级且带有效验收戳的本机部署包。[部署与回灌](https://github.com/sakuraYYC/rknn-bridge/blob/main/docs/edge-workflow.md)

1. 在“精度实验”中展开“压力曲线”，切换 1、16 和 32 倍。比较 PTQ、SDK 自动混合、预算搜索与均衡后 PTQ。问“哪些分支组合起来才达标？”，查看各组撤销后的误差变化。自行做权重均衡时安装 `python -m pip install "./rknn_bridge-0.8.0-py3-none-any.whl[equalize]"`。
2. 将右侧分析对象换为“本地知识库”，提问“两个分支都使用 FP16 后文件有多大？”，展开引用并下载回答 JSON。可给启动命令加 `--knowledge-dir .\notes`，加载本地 UTF-8 文档。读取文字 PDF 时安装 `python -m pip install "./rknn_bridge-0.8.0-py3-none-any.whl[pdf]"`。
3. 在“量化报告”中点“MNIST · 1 万张”，确认模型的 Top-1 都是 98.90%，查看数字 5 的首个新错，再点“查看 CNN 留出复核”。也可以载入双输出示例，给 `luma/result` 填写 RMSE 上限 `0.05`，改为 `0.01` 后观察结论如何变化。
4. 切换到“录音对比”，点“运行诊断”和“模拟降低增益并复测”。比较满幅样点、RMS 和活动帧。点“导出记录”保存这次实验的 Markdown 文件。

## 让本地模型解释结果

使用已安装并启动的 Ollama，运行 `ollama list` 查看模型名。若缺少示例模型，先用 `ollama pull qwen3:8b` 下载。模型权重单独保存在 Ollama 中。离线使用时，在启动 Ollama 服务前配置 `OLLAMA_NO_CLOUD=1`。用 Ctrl+C 停止原工作台，再运行

```powershell
python -m rknn_bridge voice-lab --probe ./rknn-audio-probe.exe --model qwen3:8b
```

若使用独立实例，请在启动工作台的同一窗口先设置 `$env:RKNN_LAB_OLLAMA_PORT = "11435"`，将端口改成该实例实际监听的值。默认端口为 11434。也可换成已安装的其他本地权重。

下面两条命令先保存实验回答，再在不调用模型的情况下复核工具选择和实验数据。若指定了自己的资料目录，请给两条命令都加上相同的 `--knowledge-dir`。

```powershell
python -m rknn_bridge ask "与 SDK 自动混合量化相比，准确率和体积怎样？" --digits 32 --model qwen3:8b --require-llm -o rknn-answer-32.json
python -m rknn_bridge check-answer rknn-answer-32.json --digits 32 --question "与 SDK 自动混合量化相比，准确率和体积怎样？" --expect-operation benchmark --require-llm
```

录音复测后问“削波有改善吗？能判断识别率提高了吗？”，再追问“降低增益还要检查什么代价？”。模型将选择复测方法和控制变量。导入量化报告后可以问“我应该先复查哪个样本，怎样排除预处理影响？”。同一分析对象保留上一轮上下文。页面会区分模型回答、规则分析和文档检索，显示模型名、耗时或回退原因。切换数据或上限后请重新提问。

原始 WAV 只交给本地探针。工作台只在本机提供服务。导出的文件会包含你输入的问题、选中的输出名及测量结果，分享前请检查内容。
