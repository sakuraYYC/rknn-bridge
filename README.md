# RKNN Bridge

[Studio 1.0.0](https://github.com/sakuraYYC/rknn-bridge/releases/tag/studio-v1.0.0) · [版本变化](CHANGELOG.md) · [升级和恢复](docs/workspaces.md) · [工作原理](docs/architecture.md)

在本机完成图像标注、模型训练、ONNX 转换和量化评估。面向 RK3588 的设备同步套件支持从板端发起请求，由电脑编译并复核视觉模型或语言模型，再把通过的版本传回设备。

[下载桌面版](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v1.0.0/RKNN-Bridge-Studio-1.0.0-windows-x64.zip) · [下载含桌面版的设备同步套件](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v1.0.0/RKNN-Bridge-Sync-1.0.0-windows-x64.zip) · [安装与自检](docs/desktop.md) · [4B 助手](docs/expert-4b.md) · [开源引擎指南](docs/engine-guide.md)

![Studio 1.0 工作台，左侧为四个常用入口，右侧可导入模型或从图像开始](docs/desktop-workspace.png)

## 用示例检查一次配方

1. 在「模型项目」打开「图像双分支」。示例在电脑上生成 32 张图片，无需下载模型。
2. 在「转换设置」点「运行前检查」。查看预处理后的独立输入和校准、验证、留出数量。缺少 SDK 时，仍可检查数据、生成配方、在 CPU 上试跑。
3. 在「当前配方 → 保存与载入」保存本次设置。更换配置后可对照已保存版本。到「运行环境 → 工作区维护」检查或备份项目。

## Windows 桌面版

从 [Studio 1.0.0 发行页](https://github.com/sakuraYYC/rknn-bridge/releases/tag/studio-v1.0.0) 选择一个 Windows x64 压缩包。[核对 SHA-256](docs/desktop.md#选择下载内容) 后完整解压，双击 `RKNN Bridge Studio.exe`。同步套件中的 EXE 位于 `Desktop-1.0.0` 目录。程序未做 Windows 代码签名。图像标注、CPU 训练和 ONNX 检查无需安装 Python、Docker 或语言模型。

**找工具**　侧栏保留模型项目、训练工坊、任务记录和专用助手。点「工具箱 → 全部」按用途找工具，点击图钉固定最多三项。按 `Ctrl+K` 可以直接搜项目、数据集、实验或工具，试试「配对」或「P95」。[查看工具分组](docs/desktop.md#工作区和工具箱)

| 起点 | 操作 | 结果 |
| --- | --- | --- |
| 已有 ONNX | 在「模型项目」导入单文件模型，确认输入布局、芯片和前处理 | 生成转换配方，或在本机检查浮点输出 |
| 有一批图片 | 在「训练工坊」新建数据集，标注目标或整图类别，按来源划分 | 训练检测器或分类器，导出 ONNX |
| 有量化验证数据 | 在「专用助手」选择一次已完成的搜索和输出张量 | 按文件大小、误差和高精度分支数量筛选候选 |
| 准备上板 | 在「部署与设备 → 交付检查」核对留出结果、端口与模型指纹 | 查看能否打包，以及还缺哪些目标设备证据 |
| 体验设备同步 | 打开「部署与设备 → 设备同步」，创建账号，添加分类或检测示例，启动本机演练 | 核对配对编号、下载模型并查看回执 |
| 评估本地助手 | 在「模型与评测 → 诊断评测」用同一份历史记录比较离线复算、Ollama 或 vLLM | 逐题核对证据、生成内容与回退原因 |

实际编译 RKNN 需要 Linux Docker 引擎及对应的 Rockchip 工具链。实机测量需要开发板。[环境准备](docs/environments.md) · [RK3588 部署与回灌](docs/edge-workflow.md)

### RK3588 设备同步

电脑保存原图、标注、浮点权重和校准问答。配对设备可查看授权的项目摘要与训练指标，请求转换，下载通过复核的 `.rknn` 或 `.rkllm`，并回传自检状态。视觉模型支持分类与目标检测，语言模型使用合并后的 Hugging Face 权重。

没有板子时，可以离线完成两个示例的配对和传输。连接真机前，先用套件中的 `prepare_node.py` 准备官方 ARM64 运行库。套件沿用 0.18.0 的板端核心与示例。1.0.0 的验证在电脑上完成，尚未在物理 RK3588 上复验。

[账号与设备配对](docs/device-sync.md) · [训练后转换](docs/device-sync.md#选择要同步的内容) · [本版验证范围](docs/device-sync.md#本版验证范围)

### 目标标注

按 `R` 画框，`P` 勾轮廓，`V` 选择和编辑。支持 X-AnyLabeling / LabelMe、YOLO、COCO 标注和实例掩码导出。检测训练使用多边形的外接框，分割模型需在外部训练。[标注与检测训练指南](docs/desktop.md#多目标标注与检测训练)

![训练工坊中两个密封环和一个控制芯片的矩形与轮廓标注](docs/desktop-objects.png)

### 本机助手

打开「专用助手」的 RK3588 示例记录，输入「文件不超过 30 KiB，最多 1 组，RMSE 不超过 0.0025，有合适的方案吗？」。追问「那改成 31 KiB 呢？」后可从无解变为选中 T03。点「带入预算筛选」核对每项约束。[仅复算本表](docs/desktop.md#从问题回到筛选表)无需模型。

需要模型解读时，启动本机 Ollama，打开 **专用助手 → 安装 4B**。下载和导入各需约 2.55 GiB 磁盘空间，支持断点续传和离线安装。完成后点 **切换模型 → 测试并启用**。

| 可选模型 | 获取方式 |
| --- | --- |
| Expert 3 4B · Q4_K_M | [六个分卷与安装工具](docs/expert-4b.md)，基于 Qwen3.5-4B |
| Expert v2 · Q4_K_M | [下载既有版本](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.15.0/RKNN-Bridge-Expert-v2-Q4_K_M.zip) · [导入说明](docs/desktop.md#expert-v2) |

在「方案问答」打开 RK3588 示例记录，询问「最多一组高精度、文件不超过 PTQ，哪个方案的误差最低？」。可以在原表核对 T04 的误差和体积。模型负责选择证据，数值和预算由程序复算，交付结论仍以验收记录为准。[问答自检](docs/desktop.md#问答自检) · [独立助手的训练与端侧测试](docs/assistant-studies.md)

## 开源引擎 1.0.0

适用于 Windows 和 Linux。可以从发行页[下载 Python wheel](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v1.0.0/rknn_bridge-1.0.0-py3-none-any.whl)，在下载目录使用 Python 3.10 或以上版本安装。

```console
python -m pip install "./rknn_bridge-1.0.0-py3-none-any.whl[experiment,pdf]"
python -m rknn_bridge studio --open
```

从源码开发时，在仓库根目录安装。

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
| 部署与诊断 | [RK3588 设备同步](docs/device-sync.md) · [Qwen 0.5B 转换复现](examples/rkllm/rk3588/) · [诊断评测](docs/diagnostic-evaluation.md) |
| 模型与自动化 | [本地模型配置](docs/local-models.md) · [量化学习](docs/learning.md) · [离线问答](docs/offline-qa.md) |
| 开发与构建 | [工作台](docs/studio.md) · [Windows 引擎包](docs/windows-demo.md) · [测试与构建](docs/engine-guide.md#开发和验证) |

[架构与接口](docs/architecture.md) · [工作区维护](docs/workspaces.md) · [贡献与验证](CONTRIBUTING.md) · [安全反馈](SECURITY.md)

## 许可证

公开引擎、浏览器工作台与独立安装工具采用 [MIT 许可证](LICENSE)。Windows 桌面宿主和产品扩展以二进制分发。模型权重、厂商 SDK 和第三方依赖分别适用各自的许可，详见[分发范围](docs/desktop.md#分发范围)。
