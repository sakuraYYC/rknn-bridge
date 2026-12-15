# RKNN Bridge

在本机将 ONNX 模型转换为 RKNN，比较量化方案，并用独立留出集和开发板记录核对结果。Windows 桌面版还支持图像标注、检测与分类训练，以及本地模型问答。

[下载 Windows x64 桌面版](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.16.1/RKNN-Bridge-Studio-0.16.1-windows-x64.zip) · [安装与自检](docs/desktop.md) · [4B 助手](docs/expert-4b.md) · [开源引擎指南](docs/engine-guide.md)

## Windows 桌面版

从 [Studio 0.16.1 发行页](https://github.com/sakuraYYC/rknn-bridge/releases/tag/studio-v0.16.1) 获取桌面 ZIP。[核对 SHA-256](docs/desktop.md#选择下载内容) 后完整解压，双击 `RKNN Bridge Studio.exe`。程序未做 Windows 代码签名。图像标注、CPU 训练和 ONNX 检查无需 Python、Docker 或语言模型。

| 起点 | 操作 | 结果 |
| --- | --- | --- |
| 已有 ONNX | 在「模型项目」导入单文件模型，确认输入布局、芯片和前处理 | 生成转换配方，或在本机检查浮点输出 |
| 有一批图片 | 在「训练工坊」新建数据集，标注目标或整图类别，按来源划分 | 训练检测器或分类器，导出 ONNX |
| 有量化验证数据 | 在「专用助手」选择一次已完成的搜索和输出张量 | 按文件大小、误差和高精度分支数量筛选候选 |
| 准备上板 | 在「交付检查」核对留出结果、端口与模型指纹 | 查看能否打包，以及还缺哪些目标设备证据 |

实际编译 RKNN 需要 Linux Docker 引擎及对应的 Rockchip 工具链。实机测量需要开发板。[环境准备](docs/environments.md) · [RK3588 部署与回灌](docs/edge-workflow.md)

### 目标标注

按 `R` 画框，`P` 勾轮廓，`V` 选择和编辑。支持 X-AnyLabeling / LabelMe、YOLO、COCO 标注和实例掩码导出。检测训练使用多边形的外接框，分割模型需在外部训练。[标注与检测训练指南](docs/desktop.md#多目标标注与检测训练)

![训练工坊中两个密封环和一个控制芯片的矩形与轮廓标注](docs/desktop-objects.png)

### 本机助手

固定问题和预算筛选可直接复算。使用自由问答时，启动本机 Ollama，打开 **专用助手 → 安装 4B**。下载和导入各需约 2.55 GiB 磁盘空间，支持断点续传和离线安装。完成后点 **切换模型 → 测试并启用**。

| 可选模型 | 获取方式 |
| --- | --- |
| Expert 3 4B · Q4_K_M | [六个分卷与安装工具](docs/expert-4b.md)，基于 Qwen3.5-4B |
| Expert v2 · Q4_K_M | [下载既有版本](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.15.0/RKNN-Bridge-Expert-v2-Q4_K_M.zip) · [导入说明](docs/desktop.md#expert-v2) |

在「方案问答」打开 RK3588 示例记录，询问「最多一组高精度、文件不超过 PTQ，哪个方案的误差最低？」。可以在原表核对 T04 的误差和体积。模型负责选择证据，数值和预算由程序复算，交付结论仍以验收记录为准。[问答自检](docs/desktop.md#问答自检)

## 开源引擎 0.11.0

适用于 Windows 和 Linux。克隆仓库后，在仓库根目录使用 Python 3.10 或以上版本运行。

```console
python -m pip install ".[experiment,pdf]"
python -m rknn_bridge studio --open
```

在[本机工作台](http://127.0.0.1:8766/) 点「创建图像示例」，选择「先在 CPU 上试跑」。工作台会显示输入形状、样本预览和浮点输出。

| 任务 | 文档 |
| --- | --- |
| 转换与校准 | [第一次转换](docs/engine-guide.md#第一次转换) · [量化校准](docs/engine-guide.md#量化校准) · [混合精度搜索](docs/precision-search.md) |
| 验证量化结果 | [量化报告对比](docs/engine-guide.md#比较两套量化方案) · [MNIST 新增错例](docs/mnist-audit.md) · [均衡误差拆分](docs/equalization.md) |
| 分析现场数据 | [板端工作流](docs/edge-workflow.md) · [音频工具](docs/voice-lab.md) · [RKLLM 验收](docs/rkllm.md) |
| 模型与自动化 | [本地模型配置](docs/local-models.md) · [量化学习](docs/learning.md) · [离线问答](docs/offline-qa.md) |
| 开发与构建 | [工作台](docs/studio.md) · [Windows 引擎包](docs/windows-demo.md) · [测试与构建](docs/engine-guide.md#开发和验证) |

## 许可证

公开引擎、浏览器工作台与独立安装工具采用 [MIT 许可证](LICENSE)。Windows 桌面宿主和产品扩展以二进制分发。模型权重、厂商 SDK 和第三方依赖分别适用各自的许可，详见[分发范围](docs/desktop.md#分发范围)。
