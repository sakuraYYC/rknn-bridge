# RKNN Bridge 1.0.0 · Windows x64

本页介绍公开引擎的 Windows 构建。如需使用训练工坊、专用助手、设备同步或独立桌面窗口，请看 [Studio 1.0.0 下载与启动](desktop.md)。

## 完整版，解压后双击

1. 从 [Host tests](https://github.com/sakuraYYC/rknn-bridge/actions/workflows/tests.yml) 的 main 成功构建下载 `rknn-bridge-windows-x64`。先解开 GitHub 打包的外层 ZIP。应能看到 `rknn-bridge-1.0.0-windows-x64.zip`、同名的 `.zip.sha256` 和 Python wheel。[Build release wheel](https://github.com/sakuraYYC/rknn-bridge/actions/workflows/release.yml) 工作流生成的 `release-assets` 使用随包的 `SHA256SUMS`。
2. 在 PowerShell 执行 `Get-FileHash .\rknn-bridge-1.0.0-windows-x64.zip -Algorithm SHA256`，对照所下载清单中同名文件的哈希。此版本没有 Windows 代码签名。请检查上传者、构建来源和文件完整性。
3. 将内层 ZIP 全部解压到本机普通目录，保留 `_internal` 文件夹，双击 `rknn-bridge.exe`。使用期间保留控制台窗口。没有自动打开浏览器时访问 [127.0.0.1:8766](http://127.0.0.1:8766/)。结束服务按 Ctrl+C。
4. 点击「创建图像示例」和「先在 CPU 上试跑」。再到「实机回放」看双输出、512 × 512 大张量与同芯调度。已有实测可离线查看，不需要额外安装 Python。

在「量化学习」中可离线复算两轮候选和真实编译对照。安装包不含大模型权重、个人适配器或推理服务。另见[六款底座实测与本地模型接入](local-models.md)。

首次编译时准备本地 Linux Docker 引擎，在解压目录的 PowerShell 中执行以下命令。这里只以 RK3588 为例。镜像构建可能需要联网下载厂商工具包。

```powershell
.\rknn-bridge.exe doctor
.\rknn-bridge.exe doctor --prepare rk3588
.\rknn-bridge.exe doctor --require-sdk rk3588
```

工作区默认位于 `%LOCALAPPDATA%\RKNN Bridge\Studio`。升级前用「运行环境 → 工作区维护」创建[备份](workspaces.md)，再退出旧版，将新版解压到另一个目录。用 `.\rknn-bridge.exe studio --port 0 --open` 可自动分配空闲端口。需要本地 DeepSeek、Qwen 等问答模型时，先启动本机 Ollama，到「运行环境」选择模型并试问。

详见 [Studio 使用指南](https://github.com/sakuraYYC/rknn-bridge/blob/main/docs/studio.md)。完整版附带 C++ 音频探针、ONNX Runtime 和 PDF 文本解析功能。模型权重、Docker、厂商 SDK 及开发板系统由使用者准备。

## 精简包，已有 Python 时使用

上述 `release-assets` 内另有 `rknn-voice-lab-1.0.0-windows-x64.zip`。完整解压后在目录中打开 PowerShell。需要 Python 3.10 或以上，首次安装时 pip 可能需要联网下载 Python 依赖。

```powershell
python -m pip install "./rknn_bridge-1.0.0-py3-none-any.whl[experiment,pdf]"
python -m rknn_bridge studio --probe ./rknn-audio-probe.exe --open
```

只运行旧版实验库与录音界面也可以使用以下命令。

```powershell
python -m rknn_bridge voice-lab --probe ./rknn-audio-probe.exe
```

打开终端显示的本机网址。查看已有记录无需开发板或 Docker。先点「实验库」，查看 MNIST 的 8 组干预和板端错例，切换到 RK3588 分核调度，拖动滑块逐轮查看排队与超时。Qwen2.5 0.5B 案例保留了两档量化的独立验收结果。

想查看自己的记录，可在启动命令后加上 `--library 目录`。内置案例只读，生成调度计划需要两个同级且带有效验收戳的本机部署包。[部署与回灌](https://github.com/sakuraYYC/rknn-bridge/blob/main/docs/edge-workflow.md)

1. 在“精度实验”中展开“压力曲线”，切换 1、16 和 32 倍。比较 PTQ、SDK 自动混合、预算搜索与均衡后 PTQ。问“哪些分支组合起来才达标？”，查看各组撤销后的误差变化。
2. 将右侧分析对象换为“本地知识库”，提问“两个分支都使用 FP16 后文件有多大？”，展开引用并下载回答 JSON。可给启动命令加 `--knowledge-dir .\notes`，加载本地 UTF-8 文档与文字 PDF。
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
