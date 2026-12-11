# RKNN Bridge 0.6.0 Windows x64 演示包

完整解压 `rknn-voice-lab-0.6.0-windows-x64.zip`，在解压目录打开 PowerShell。需要 Python 3.10 或以上，首次安装时 pip 可能需要联网下载 Python 依赖。包内已有 C++ 探针和示例报告。

```powershell
python -m pip install ./rknn_bridge-0.6.0-py3-none-any.whl
python -m rknn_bridge voice-lab --probe ./rknn-audio-probe.exe
```

打开终端显示的本机网址。无需开发板或 Docker 即可演示以下两项功能。

1. 在“量化报告”中点“载入双输出示例”，点击 `luma/result`，先填 RMSE 上限 `0.05`，再改为 `0.01`，观察核验结论。可以换成自己的 `evaluate` JSON 文件。
2. 回到“录音对比”，点“运行诊断”和“模拟降低增益并复测”。比较满幅样点、RMS 和活动帧。点“导出记录”保存这次实验的 Markdown 文件。

## 让本地模型解释结果

使用已安装并启动的 Ollama，运行 `ollama list` 查看模型名。若缺少示例模型，先用 `ollama pull qwen2.5:3b` 下载。模型权重单独保存在 Ollama 中。用 Ctrl+C 停止原工作台，再运行

```powershell
python -m rknn_bridge voice-lab --probe ./rknn-audio-probe.exe --model qwen2.5:3b
```

也支持 `qwen3:8b`。准备好对应权重后，把上面的模型名换成 `qwen3:8b` 即可。若使用独立实例，请在启动工作台的同一窗口先设置 `$env:RKNN_LAB_OLLAMA_PORT = "11435"`，将端口改成该实例实际监听的值。默认端口为 11434。

录音复测后问“削波有改善吗？能判断识别率提高了吗？”，再追问“降低增益还要检查什么代价？”。模型将选择复测方法和控制变量。导入量化报告后可以问“我应该先复查哪个样本，怎样排除预处理影响？”。同一分析对象保留上一轮上下文。页面会区分模型回答、规则分析和文档检索，显示模型名、耗时或回退原因。切换数据或上限后请重新提问。

原始 WAV 只交给本地探针。工作台只在本机提供服务。导出的文件会包含你输入的问题、选中的输出名及测量结果，分享前请检查内容。
