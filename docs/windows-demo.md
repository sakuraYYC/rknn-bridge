# Windows x64 演示包

从 GitHub Release 下载 `rknn-voice-lab-0.5.0-windows-x64.zip`。解压整个文件，在解压目录打开 PowerShell。需要 Python 3.10 或以上，首次安装时由 pip 安装 Python 依赖。包中包含已编译的 Windows C++ 探针。

```powershell
python -m pip install ./rknn_bridge-0.5.0-py3-none-any.whl
python -m rknn_bridge voice-lab --probe ./rknn-audio-probe.exe
```

打开终端显示的本机网址，点击“运行诊断”。页面自带可重放的削波测试音，也可上传单声道 PCM16 WAV。展开“项目文档问答”中的来源可查看手册原文。按 Ctrl+C 结束服务。

如需模型生成回答，先在自己的电脑上安装并启动 Ollama，再执行：

```powershell
ollama pull qwen2.5:3b
python -m rknn_bridge voice-lab --probe ./rknn-audio-probe.exe --model qwen2.5:3b
```

可以问“16 kHz 下 20 毫秒的一帧有多少个样点？”，用 `16000 × 0.020 = 320` 核对。模型生成成功时页面会显示实际模型名、用时和参考段落。模型权重由 Ollama 在本机保存。
