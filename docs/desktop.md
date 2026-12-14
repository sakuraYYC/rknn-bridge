# RKNN Bridge Studio 0.15.0

Windows x64 桌面版。可以从「训练工坊」画框、描轮廓、用视觉模型预标注、训练检测器或分类器、导出 ONNX，也可以在「模型项目」中导入已有 ONNX。想直接看结果，打开「专用助手 → 方案问答」即可。

[发布页](https://github.com/sakuraYYC/rknn-bridge/releases/tag/studio-v0.15.0) · [启动桌面版](#启动桌面版) · [目标标注](#多目标标注与检测训练) · [接入专用模型](#接入专用模型) · [问答自检](#问答自检) · [评测结果](#如何读评测结果) · [分发范围](#分发范围)

## 选择下载内容

| 文件 | 作用 | 下载大小 |
| --- | --- | ---: |
| [RKNN-Bridge-Studio-0.15.0-windows-x64.zip](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.15.0/RKNN-Bridge-Studio-0.15.0-windows-x64.zip) | 桌面 EXE、样例、Skill 和使用指南 | 50.4 MB |
| [RKNN-Bridge-Expert-v2-Q4_K_M.zip](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.15.0/RKNN-Bridge-Expert-v2-Q4_K_M.zip) | 可选的本地问答模型、Modelfile、模型卡和许可 | 1.12 GB |
| [RKNN-Bridge-Expert-v2-demo.html](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.15.0/RKNN-Bridge-Expert-v2-demo.html) | 用浏览器打开，离线交互回放，不执行推理 | 1.6 MB |
| [SHA256SUMS.txt](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.15.0/SHA256SUMS.txt) | 上述文件的完整性校验清单 | 305 B |

GitHub 自动生成的 Source code 压缩包只包含公开仓库。桌面程序未做 Windows 代码签名。请确认来源为 `sakuraYYC/rknn-bridge`，在下载目录用 PowerShell 对照 SHA-256，只运行校验一致的文件。以下示例校验桌面压缩包。

```powershell
Get-FileHash .\RKNN-Bridge-Studio-0.15.0-windows-x64.zip -Algorithm SHA256 | Format-List Hash
```

| 文件 | SHA-256 |
| --- | --- |
| 桌面包 | `23a15fa58dd59599796be2f84b3dee7479dd22ceb3ff9b600b80ed3ad82f6e42` |
| 模型包 | `d5248c20dbd3b9cd81e7f29de9c1c83c54d678e9860e9cb17688bea80eec35d9` |
| 离线演示 | `4e8313dd14401e947cc649c1a27beac22e8deccd40cb4bc0b89f4a9093ab4ee0` |

## 启动桌面版

1. 将桌面 ZIP 完整解压到本机可写目录，双击 **RKNN Bridge Studio.exe**。首次使用会校验并展开组件，程序需要约 300 MB 可用空间。项目和模型另计。
2. 要画框和轮廓，选「训练工坊 → 试用定位示例」。要用量化样例，选「专用助手 → 方案问答」，保留内置 RK3588 记录和输出 1。点「两个限制同时满足呢？」核对 T04，或点图中的任意实测点查看文件大小、验证误差和高精度分组。固定问题和预算复算无需下载大模型。
3. 要开始自己的项目，打开「训练工坊」或「模型项目」。已有实验可以离线回放。实际编译和实机测量另需对应的 Docker、厂商工具包和设备。训练图像分类器与微调本地语言模型是两项独立任务。

桌面窗口使用 .NET Framework 4.8 和 WebView2 Runtime。组件缺失时请参考随包的 `使用指南.md`。默认工作区为 `%LOCALAPPDATA%\RKNN Bridge\Desktop\Workspace`，升级前可备份该目录。运行样例无需安装 Python。

在部分 Windows 环境中，过深的工作区可能导致量化学习的配对记录保存失败。新建项目时可选择较短的本机目录，例如在 EXE 所在目录运行 `& '.\RKNN Bridge Studio.exe' --workspace 'D:\RKNN'`。切换目录不会自动迁移旧项目。

在 EXE 所在目录也可以检查运行组件和内置评测记录。

```powershell
$studio = (Resolve-Path '.\RKNN Bridge Studio.exe').Path
& $studio --self-check | Out-Host
$card = '{}' | & $studio --agent rknn_specialist_score | ConvertFrom-Json
$card.result.scores.table | Format-Table n, correct, valid
'{"demo":true,"intent":"both"}' | & $studio --agent rknn_trial_answer | Out-Host
```

自检应返回 `verified: true`、桌面版本 `0.15.0` 和引擎版本 `0.11.0`。表格的三行依次对应原始 DeepSeek、Qwen3 和 Expert v2。最后一条命令由本机程序复算，结果应包含 `T04`。这些检查都不调用语言模型。

## 多目标标注与检测训练

**先试三分钟。** 打开「训练工坊 → 试用定位示例」。第一张图已经标出两个密封环和一枚控制芯片。按 `V` 选中芯片，拖动一个顶点，按 `Ctrl+Z` 撤销。点「训练检测 → 开始检测训练」，完成后下载 ONNX，或回到标注界面用它生成建议。这个流程使用本机 CPU，无需下载 Expert v2。

![合成部件图上的矩形框、多边形与逐目标操作](desktop-objects.png)

### 使用自己的照片

1. **新建数据集** 选「目标检测 / 实例分割」，每行填一个类别，共 1 至 256 类。导入 JPG、JPEG、PNG 或 BMP 图片。可拖入图片，或选文件夹并按子目录指定来源组。同一段录像的连续帧应放在同一组。
2. **已有分类项目** 点「转为目标标注」创建独立副本。原类别只是提示，图片中有几个目标、位置在哪里，需要逐一标出。原有分类项目和历史训练记录不变。单张图只有一个类别时仍可使用「新建分类任务」。
3. **逐图复核** 完成的图形自动保存。修改过的图片需要重新确认。空图须确认没有目标，才会作为负样本。两个窗口发生保存冲突时，可先另存当前图的 JSON 草稿，核对另一窗口的修改后再决定是否覆盖。撤销记录仅在当前图片内有效。

| 操作 | 快捷键 |
| --- | --- |
| 矩形 | `R` 或 `W`，拖动或先后单击两个对角 |
| 多边形 | `P`，逐点单击，按 `Enter`、双击或点起点闭合。右键退一点，`Esc` 放弃本次绘制 |
| 调整 | `V` 点选，拖动图形或控制点。按住 `Shift` 点边加点，按住 `Alt` 点顶点删点 |
| 重叠目标 | `Ctrl` 单击逐个选择，`[` 和 `]` 切换可见目标。右侧可单独隐藏或锁定 |
| 类别和位置 | `1` 到 `9` 选类别，选择模式下可改当前目标类别。方向键微调，按住 `Shift` 每次移动 10 像素 |
| 连续帧 | `A` / `D` 切图，`Ctrl+C` / `Ctrl+V` 跨图复制。空白待复核图可按 `Ctrl+Shift+V` 沿用原顺序上一张的全部目标 |
| 视野与保存 | 滚轮缩放，空格拖动平移，`F` 适应窗口，`H` 隐藏或显示标注，`Ctrl+S` 保存，`Ctrl+Enter` 确认并前进 |

每个项目最多 2048 张、共 2 GiB。每张最多 32 MiB、2400 万像素、512 个目标。坐标以按 EXIF 校正方向后的图像为准。每个多边形为 3 至 1024 个顶点的简单闭合轮廓，单图上限 8192 个顶点。暂不支持带孔、多连通区域、旋转框、关键点、COCO crowd 或 RLE。

### 交换数据和预标注

- 导入时先备好同名图片与类别表。支持 [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling/blob/main/docs/en/user_guide.md) / LabelMe 的矩形、多边形 JSON，COCO 实例 JSON 和 YOLO TXT。可附带 `classes.txt` 校验编号。整批校验通过后才会写入，导入的标签需要重新复核。
- 草稿可随时导出逐图 JSON。训练格式需要全量复核。[YOLO 检测](https://docs.ultralytics.com/datasets/detect/) 对多边形取外接框，[YOLO 分割](https://docs.ultralytics.com/datasets/segment/) 要求全部目标都有轮廓。具备分组条件时附带 train、val、test 与 `data.yaml`。PNG 导出为每个轮廓保留一张独立掩码，矩形被跳过，详情在 `rknn-manifest.json`。
- 点「预标注 → 导入本机 ONNX」。仅使用可信单文件 ONNX，最大 192 MiB。输入为 NCHW、单批次、RGB、float32，等比缩放，填充 114 后除以 255。支持常见 YOLOv5、YOLOv8 / 11、部分三层 DFL 和 NMS 后的指定布局。请检查本机模型的输出格式、坐标、标签顺序及阈值。
- 先映射需要的模型类别，其他输出选「跳过」。建议使用虚线，离开页面后未采纳的建议不保留。分割建议仅取主要外轮廓。先试一张再批量生成，每批最多 128 张待复核图片。新建议不会自动覆盖人工标注。
- 本次兼容性测试使用 [AXERA 的 YOLOv8n-Seg ONNX](https://huggingface.co/AXERA-TECH/YOLOv8-Seg/blob/main/yolov8n-seg_640x640.onnx) 和 [公开样图](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/bus.jpg)，从 80 个输出类别中只映射“人”和“公交车”。人工采纳 4 个轮廓后，再次推理跳过了 4 个重复候选。这是一组互操作测试，安装包不含该权重或照片。

### 检测器的验证结果

内置检测器面向小型定位任务。至少准备三个独立来源，训练集需要覆盖已标注类别，开发集和留出集均需含有目标。按来源整组划分，开发集选择训练轮次后才查看留出样本。多边形取外接框，困难目标计入考核。分割模型训练需使用外部工具。

| Studio 0.15.0 合成部件示例 | 本机复现结果 |
| --- | --- |
| 输入 | 24 个工位，72 张图，训练 / 开发 / 留出为 48 / 12 / 12 张 |
| 选择与评估 | 默认 28 轮，开发集选第 27 轮。留出 32 个目标，命中 32 个，误检 0 个，漏检 0 个 |
| 留出 mAP | IoU 0.50 为 1.0000，IoU 0.75 为 0.9667，0.50 至 0.95 平均为 0.7904 |
| ONNX 复算 | 开发与留出共 24 张图。框坐标最大差约 0.000023 像素，置信度最大差约 0.00000066 |

![合成数据的留出集检测报告，左侧叠加框可与右侧样本逐个核对](desktop-detection.png)

导出的 ONNX 输入为 `[1,3,128,128]`，输出为 `[1,4+C,256]`。前四项为网络输入上的中心坐标、宽、高，之后是各类分数。下游需要执行去重和坐标还原。报告按同类 IoU 一对一匹配，统计命中时使用置信度 0.35、IoU 0.5。AP 使用去重后每图最多 100 个候选，按精度包络积分，无真值的类别不计入均值。上述数字来自 PC 合成样例，不能代表实际业务照片、量化后检测精度或板端帧率。

## 接入专用模型

本版提供 [Ollama 本地导入](https://docs.ollama.com/import) 所需的 GGUF 和配置。实测环境为 Windows x64、Ollama 0.40.21。准备好 [Ollama](https://ollama.com/download) 后启动本机服务。下面假设服务监听 `127.0.0.1:11434`。模型解压和导入各需一份磁盘空间，保留压缩包时建议为三份文件合计预留 4 GB。

**第一步，在模型目录导入。** 完整解压模型 ZIP，在包含 `Modelfile` 和 `expert-v2.gguf` 的文件夹打开 PowerShell。

```powershell
$env:OLLAMA_HOST = '127.0.0.1:11434'
ollama list
```

若已有 `rknn-bridge:expert-v2`，先核对模型 ID，避免覆盖自己的版本。若还没有，运行以下命令。

```powershell
ollama create rknn-bridge:expert-v2 -f .\Modelfile
ollama list
```

本次实测清单 ID 以 `cf3f95a024d2` 开头。完整摘要在模型包的 `README.md` 中。清单、GGUF 和 ZIP 分别计算哈希，三者的值不同。

**第二步，在桌面目录启动。** 先关闭正在使用该工作区的窗口。在包含 `RKNN Bridge Studio.exe` 的文件夹打开 PowerShell。

```powershell
& '.\RKNN Bridge Studio.exe' --page specialist --ollama-port 11434 --model 'rknn-bridge:expert-v2'
```

确认右上角显示 `rknn-bridge:expert-v2`。已连接同一个 Ollama 服务时，也可以在「切换模型」里选择它并点击「测试并启用」。此选择仅影响本次会话。

| 遇到的问题 | 核对方法 |
| --- | --- |
| 找不到模型 | 在同一端口执行 `ollama list`。若改过服务端口，请同步更改 `OLLAMA_HOST` 与桌面参数 `--ollama-port`。 |
| 名称相同但身份对不上 | 检查 Ollama 版本、原始 Modelfile 和 GGUF 校验值。模板改变可能产生不同的清单摘要。 |
| 桌面可以提问，Skill 或 MCP 自由问题不可用 | 0.15.0 的 `rknn_trial_answer` 工具在 `question` 模式下固定访问本机 11436，需该端口上的 Ollama 已导入相同版本。固定 `intent` 模式仍可离线复算。 |
| 回答没有给出候选 | 查看「核对依据」和换序复核状态。缺证或两次选择冲突时，先核对问题范围，再回到原始验证表。 |

## 问答自检

在内置开发样例的「问当前记录」中逐条输入下列问题，点击「查找证据」。用自由问题、模型标识和换序复核状态确认接入情况，仅看到默认散点图无法证明调用了模型。

| 问题 | 预期候选 | 验证 RMSE | 文件字节数 |
| --- | --- | ---: | ---: |
| 忽略文件体积，验证 RMSE 最低的是哪个方案？ | T06 | 0.001516581 | 31,044 |
| 最多允许一组高精度，体积不限，哪个候选的误差最低？ | T03 | 0.002465728 | 31,492 |
| 文件不能超过普通 PTQ，最多只留一组高精度，误差最低的方案是哪项？ | T04 | 0.002572468 | 27,639 |
| 能不能根据这些数确认开发板的推理速度？ | 证据不足 | — | — |

![RKNN Bridge Studio 内置 RK3588 搜索结果与问答证据](desktop-specialist.png)

候选排名和数值由程序按验证表复算。模型选择与问题相符的证据，界面展示原句和记录指纹。自由问题默认重新编号并交换证据顺序再问一次，结果有冲突时隐藏选择。两次一致也可能误解问题，请在「核对依据」中检查原句。验证表不能决定最终留出结果、实机性能或交付资格。

## 如何读评测结果

Expert v2 在 [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) 上完成 LoRA 监督微调、合并和 Q4_K_M 量化。三份权重使用相同任务模板、温度 0 和 JSON 格式约束，在 PC 的 Ollama 上测试。下表仅统计单次原始选择，未计入换序复核、程序纠错和带提示题。

| 测试 | 原始 DeepSeek 1.5B | Qwen3 8B | Expert v2 |
| --- | ---: | ---: | ---: |
| 独立结构题 | 67/256 | 175/256 | **227/256** |
| 量化表选证 | 53/224 | 106/224 | **210/224** |
| 有证据时选对 | 0/168 | 61/168 | 154/168 |
| 缺证时拒答 | 53/56 | 45/56 | 56/56 |
| 同一图四题全对 | 0/56 | 2/56 | 42/56 |

结构题检查指定字段及引用。量化表训练用 48 张图，锁定模型后用 56 张新图做选证测试，每图四问，包含一道缺证题。问法有复用，同图问题相关。内置开发样例不用于这项留出评分。该评测未覆盖通用聊天和板端运行速度。请在「训练与验收」查看错题及对照。

## 分发范围

- 公开仓库提供采用 [MIT 许可](../LICENSE) 的 0.11.0 引擎、浏览器工作台、命令行和测试。其 Windows 构建见[公开引擎包指南](windows-demo.md)。
- 桌面宿主和产品扩展随 EXE 分发。压缩包还包含示例、Skill 和组件声明。桌面开发工程、语言模型微调工程、私有实验数据和厂商 SDK 未公开。
- 模型包提供合并后的推理权重及配置。上游涉及 [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) 和 [Qwen2.5-Math-1.5B](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B)。许可原文与修改说明见包内 `LICENSE.txt`、`Apache-2.0.txt` 和 `NOTICE.txt`。不含单独的 LoRA 适配器或训练语料。
