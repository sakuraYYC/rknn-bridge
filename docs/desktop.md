# RKNN Bridge Studio 1.0.0

[发行页](https://github.com/sakuraYYC/rknn-bridge/releases/tag/studio-v1.0.0) · [启动桌面版](#启动桌面版) · [设备同步](device-sync.md) · [目标标注](#多目标标注与检测训练) · [接入专用模型](#接入专用模型) · [问答自检](#问答自检) · [分发范围](#分发范围)

## 选择下载内容

两个 Windows ZIP 任选其一。标注、CPU 训练、ONNX 检查和离线回放均可独立运行。需要配对设备或体验完整演练时，直接选同步套件。

| 文件 | 用途 |
| --- | --- |
| [Studio 1.0.0 · Windows x64](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v1.0.0/RKNN-Bridge-Studio-1.0.0-windows-x64.zip) | EXE、使用指南、示例和 Codex Skill |
| [同步套件 1.0.0 · Windows x64](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v1.0.0/RKNN-Bridge-Sync-1.0.0-windows-x64.zip) | 完整桌面版、连接工具、板端程序装配脚本和两份合成视觉示例。真机首次连接前需[准备运行库](device-sync.md#准备板端程序) |
| [1.0.0 校验清单](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v1.0.0/SHA256SUMS.txt) · [PC 验证摘要](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v1.0.0/PC-verification-1.0.0.json) | 桌面 ZIP、同步 ZIP、Python wheel 与验证摘要的 SHA-256，附本版界面检查和 0.18.0 的转换数据 |
| [Expert 3 4B · 2.55 GiB](expert-4b.md) | 可选的量化记录问答模型。通过桌面版下载，或手动获取六个分卷 |
| [install_expert.py](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.16.1/install_expert.py) | 其他平台使用的独立安装工具，需 Python 3.10 或以上 |
| [4B 模型校验清单](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.16.1/SHA256SUMS.txt) | 4B 权重与独立安装工具沿用 0.16.1 的发布文件 |

GitHub 自动生成的 Source code 压缩包只包含公开仓库。桌面程序未做 Windows 代码签名。请确认来源为 `sakuraYYC/rknn-bridge`，在下载目录用 PowerShell 核对文件。

```powershell
Get-FileHash .\RKNN-Bridge-*-1.0.0-windows-x64.zip -Algorithm SHA256 | Format-List Path, Hash
```

| 文件 | SHA-256 |
| --- | --- |
| 桌面 ZIP | `d0bb965685d6f22147d26dfc988b756789e02e7f648ee6ad11d446011b60dba4` |
| 同步套件 ZIP | `853f8c2f6d7b9e2c2e8bc5e17e88ed0d4fc2b2f7ad8725abfb5349f26744e067` |
| RKNN Bridge Studio.exe | `04b967ec9e858c83544a9a402d5c097f42446e56eaf827354b6a5a82375159bc` |
| 独立安装工具 | `c9cd729908d2d19a8f18433a83f8974c444c465da85a54187437158482e450ed` |

另可下载 [Expert v2 · 1.12 GB](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.15.0/RKNN-Bridge-Expert-v2-Q4_K_M.zip) 或[离线交互回放](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.15.0/RKNN-Bridge-Expert-v2-demo.html)。这两份文件沿用 [0.15.0 的校验清单](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.15.0/SHA256SUMS.txt)。

## 启动桌面版

1. 将 ZIP 完整解压到本机可写目录，双击 **RKNN Bridge Studio.exe**。同步套件中的程序位于 `Desktop-1.0.0`，请保留旁边的 `Node-1.0.0`。首次使用会校验并展开组件，程序需要约 300 MB 可用空间。项目和模型另计。
2. 已有模型时在「模型项目」导入 ONNX。处理图片时打开「训练工坊」。内置记录可在「示例项目」中选择，打开示例不会替换已保存的项目。
3. 「运行环境」显示可用的工具链和工作区位置。编译 RKNN 另需 Linux Docker 引擎与对应工具包，实机复核需要目标开发板。

桌面窗口使用 .NET Framework 4.8 和 WebView2 Runtime。组件缺失时请参考随包的 `使用指南.md`。默认工作区为 `%LOCALAPPDATA%\RKNN Bridge\Desktop\Workspace`，升级前可备份该目录。运行样例无需安装 Python。

工作台和量化学习支持 Windows 长路径。若使用对路径长度有限制的外部工具，可将工作区放在较短路径下。可在 EXE 所在目录执行 `& '.\RKNN Bridge Studio.exe' --workspace 'D:\RKNN'` 使用较短的本机目录。切换目录不会自动迁移旧项目。

在 EXE 所在目录也可以检查运行组件和内置评测记录。

```powershell
$studio = (Resolve-Path '.\RKNN Bridge Studio.exe').Path
& $studio --self-check | Out-Host
'{"panel":"audit"}' | & $studio --agent rknn_specialist_score | Out-Host
'{"demo":true,"intent":"both"}' | & $studio --agent rknn_trial_answer | Out-Host
```

自检应返回 `verified: true`、桌面版本 `1.0.0` 和引擎版本 `1.0.0`。第二条命令读取历史评测，第三条复算示例约束并返回 T04。三项检查都不调用语言模型。

## 升级和维护

从早期版本迁移时，请先退出旧版，完整复制原工作区，再在新目录解压本版。不要把新旧两版的文件混在一起。可先用 `--workspace` 打开副本试用。

- 在「转换设置」运行前检查，先核对实际划分和环境。校准值域、验证值域与重复输入来自实际张量。
- 在「当前配方 → 保存与载入」保存项目配方，可跨重启复用。项目设置变化时，先核对差异再载入。跨项目继续使用「复用设置」。
- 在「运行环境 → 工作区维护」检查项目、创建备份和恢复副本。迁移须保留可信的 SHA-256。账号与设备配对不随项目移动。

[完整步骤、保护范围和命令行示例](workspaces.md)

## 工作区和工具箱

![模型项目首页](desktop-workspace.png)

首次打开时可以拖入 ONNX，或点「从图像开始」去标注。已有项目时，首页优先显示最近结论或待继续的项目。点「新建项目」导入下一个模型，展开下方「示例项目」可以再次进入内置示例。

**常用入口**　「模型项目」管理转换和配置，「训练工坊」按目标标注、整图分类区分数据集，「任务记录」查看进度，「专用助手」按量化记录提问。窄屏上点左上角打开菜单，按 Esc 收起。项目页的配方栏收起时，点芯片和量化方式所在的横条即可编辑。

| 工具组 | 包含的工具 |
| --- | --- |
| 实验与分析 | 实验库、精度实验、量化报告、量化学习、音频对比 |
| 部署与设备 | 交付检查、RK3588 部署、设备同步、实机回放、同芯调度 |
| 模型与评测 | 模型接入、提示词中心、诊断评测、底座对比、语言模型验收 |

点「工具箱 → 全部」打开完整目录。用图钉把最多三项固定到侧栏，再点一次取消。桌面版在本机保留选择，普通浏览器按站点保存。

![按用途搜索工具并固定到侧栏](desktop-tools.png)

按 `Ctrl+K` 可查找项目、任务、训练数据集、实验记录和工具。例如输入「配对」进入设备同步，输入「P95」进入实机回放。用方向键选择，按 Enter 打开。只想看某类结果时切换搜索范围。

## 配对与部署

第一次使用同步套件时，在「设备同步」创建本机账号。从「添加模型 → 已验收包」选择分类或检测示例，再启动「本机演练」。在设备页面登录，回到电脑核对编号并批准连接。下载、校验和回执可以在没有开发板的情况下验证。

连接 RK3588 前，按[板端程序准备步骤](device-sync.md#准备板端程序)装配客户端。训练工坊的分类与检测模型可选 INT8 或 FP16。语言模型需提供合并后的权重和相互独立的校准、留出问答。设备发起转换后，电脑执行工具链和留出复核。详见[训练后转换与共享范围](device-sync.md#选择要同步的内容)。

## 诊断评测

在侧栏「模型与评测 → 诊断评测」选择本机复算、Ollama 或本机 vLLM。把一轮结果设为对照，再切换模型，按问题比较证据、生成回答和耗时。离线复算不需要模型。见[命令行复现与评分规则](diagnostic-evaluation.md)。

## 多目标标注与检测训练

打开「训练工坊 → 创建标注示例」。第一张图包含两个密封环和一枚控制芯片。按 `V` 选中芯片，拖动顶点，按 `Ctrl+Z` 撤销。选择「训练检测 → 开始检测训练」，完成后下载 ONNX，或返回标注界面用检测模型生成建议。

![合成部件图上的矩形框、多边形与逐目标操作](desktop-objects.png)

### 使用自己的照片

1. **新建数据集** 选「目标检测 / 实例轮廓」，每行填一个类别，共 1 至 256 类。导入 JPG、JPEG、PNG 或 BMP 图片。可拖入图片，或选文件夹并按子目录指定来源组。同一段录像的连续帧应放在同一组。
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

| Studio 0.16.1 合成部件示例 | 本机复现结果 |
| --- | --- |
| 输入 | 24 个工位，72 张图，训练 / 开发 / 留出为 48 / 12 / 12 张 |
| 选择与评估 | 默认 28 轮，开发集选第 27 轮。留出 32 个目标，命中 32 个，误检 0 个，漏检 0 个 |
| 留出 mAP | IoU 0.50 为 1.0000，IoU 0.75 为 0.9667，0.50 至 0.95 平均为 0.7904 |
| ONNX 复算 | 开发与留出共 24 张图。框坐标最大差约 0.000023 像素，置信度最大差约 0.00000066 |

![合成数据的留出集检测报告，左侧叠加框可与右侧样本逐个核对](desktop-detection.png)

导出的 ONNX 输入为 `[1,3,128,128]`，输出为 `[1,4+C,256]`。前四项为网络输入上的中心坐标、宽、高，之后是各类分数。下游需要执行去重和坐标还原。报告按同类 IoU 一对一匹配，统计命中时使用置信度 0.35、IoU 0.5。AP 使用去重后每图最多 100 个候选，按精度包络积分，无真值的类别不计入均值。上述数字来自 PC 合成样例，不能代表实际业务照片、量化后检测精度或板端帧率。

## 接入专用模型

在本机启动 [Ollama](https://ollama.com/download)。工作台默认使用 `127.0.0.1:11434`，本版用 Ollama 0.40.21 验证。切换助手不改变图像模型或量化搜索设置。

### Expert 3 4B

从 **专用助手 → 安装 4B** 选择目录，点击 **下载并安装**。已有分卷时取消勾选下载。完成后在 **切换模型** 选择 `rknn-bridge:expert3-lite`，点击 **测试并启用**。下载与导入各需约 2.55 GiB 磁盘空间。[离线安装、分卷校验和命令行](expert-4b.md)

### Expert v2

使用 [Expert v2 ZIP](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.15.0/RKNN-Bridge-Expert-v2-Q4_K_M.zip) 时，解压和导入各需一份磁盘空间。保留压缩包时建议预留 4 GB。[Ollama 本地导入说明](https://docs.ollama.com/import)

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

### 连接排查

| 遇到的问题 | 核对方法 |
| --- | --- |
| 找不到模型 | 在同一端口执行 `ollama list`。若改过服务端口，请同步更改 `OLLAMA_HOST` 与桌面参数 `--ollama-port`。 |
| 名称相同但身份对不上 | 检查 Ollama 版本、原始 Modelfile 和 GGUF 校验值。模板改变可能产生不同的清单摘要。 |
| 桌面能提问，Skill 或 MCP 无法调用 | 使用同一个 Ollama 端口。为工具进程设置 `RKNN_LAB_OLLAMA_PORT`，默认 11434。选择 4B 时，`rknn_trial_answer` 的 `question` 模式要加 `"model":"4b"`，省略时使用 Expert v2。 |
| 回答没有给出候选 | 查看「核对依据」和换序复核状态。缺证或两次选择冲突时，先核对问题范围，再回到原始验证表。 |

## 问答自检

没有自己的量化记录时，进入「专用助手」直接点击「只留一组高精度，选哪个？」。内置示例的结果应为 **T03**。未启用模型时，页面显示「本地复算」。选择其他常用问题或展开「更多可复算问题」，图中会同步标出对应候选。

在「专用助手 → 方案问答」选择 RK3588 示例记录的「输出 1」。没有任务时点「查看示例记录」。启用模型后可逐条输入下列问题并点「查找证据」。未启用时点选相应的常用问题。通过回答的模型标识、证据原句和换序复核状态确认接入。

| 问题 | 预期候选 | 验证 RMSE | 文件字节数 |
| --- | --- | ---: | ---: |
| 忽略文件体积，验证 RMSE 最低的是哪个方案？ | T06 | 0.001516581 | 31,044 |
| 最多允许一组高精度，体积不限，哪个候选的误差最低？ | T03 | 0.002465728 | 31,492 |
| 文件不能超过普通 PTQ，最多只留一组高精度，误差最低的方案是哪项？ | T04 | 0.002572468 | 27,639 |
| 能不能根据这些数确认开发板的推理速度？ | 证据不足 | — | — |

![RKNN Bridge Studio 内置 RK3588 搜索结果与问答证据](desktop-specialist.png)

候选排名和数值由程序按验证表复算。模型选择与问题相符的证据，界面展示原句和记录指纹。自由问题默认重新编号并交换证据顺序再问一次，结果有冲突时隐藏选择。两次一致也可能误解问题，请在「核对依据」中检查原句。验证表不能决定最终留出结果、实机性能或交付资格。

### 从问题回到筛选表

在「专用助手 → 方案问答」选择 RK3588 示例记录。不需要安装模型。若已启用模型，可切换到「仅复算本表」。输入问题后按 Ctrl+Enter。

1. 输入「文件不超过 30 KiB，最多 1 组，RMSE 不超过 0.0025，哪个方案误差最低？」。当前表没有同时满足三项上限的方案。
2. 追问「那改成 31 KiB 呢？」。组数和误差条件保持不变，应选中 T03。它有 31,492 字节，比原来的 30 KiB 多 772 字节。
3. 点「带入预算筛选」。核对 31,744 字节、1 组和 0.0025，再点「复算预算」。可以导出本次计算，检查哪些候选因何被排除。

![从 30 KiB 追问到 31 KiB，保持一组高精度与原误差限制后选中 T03](desktop-budget.png)

文件单位支持整数个字节、KiB 或 MiB。换算不足一个字节的部分向下取整。用「新对话」清空追问条件。启用本机模型后，选择「分析方案」可让模型结合本表证据解释取舍。查看回答上的来源，确认本次使用了模型解读还是本机复算。

## 如何读评测结果

Expert 3 的历史数据见「专用助手 → 评测资料 → 4B 与 27B」。[4B 模型说明](expert-4b.md#模型来源与适用范围)列出了输入分布、误放行和使用边界。27B 仅提供评测记录。

下表只对应 Expert v2。它在 [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) 上完成 LoRA 监督微调、合并和 Q4_K_M 量化。三份权重使用相同任务模板、温度 0 和 JSON 格式约束，在 PC 的 Ollama 上测试。统计单次原始选择，未计入换序复核、程序纠错和带提示题。

| 测试 | 原始 DeepSeek 1.5B | Qwen3 8B | Expert v2 |
| --- | ---: | ---: | ---: |
| 独立结构题 | 67/256 | 175/256 | **227/256** |
| 量化表选证 | 53/224 | 106/224 | **210/224** |
| 有证据时选对 | 0/168 | 61/168 | 154/168 |
| 缺证时拒答 | 53/56 | 45/56 | 56/56 |
| 同一图四题全对 | 0/56 | 2/56 | 42/56 |

结构题检查指定字段及引用。量化表训练用 48 张图，锁定模型后用 56 张新图做选证测试，每图四问，包含一道缺证题。问法有复用，同图问题相关。示例记录不用于这项留出评分。该评测未覆盖通用聊天和板端运行速度。请在「训练与验收」查看错题及对照。

独立的工程研判助手和板端加速试验有各自的版本与测量环境。参见[训练与端侧测试](assistant-studies.md)。

## 分发范围

- 公开仓库提供采用 [MIT 许可](../LICENSE) 的 1.0.0 引擎、浏览器工作台、命令行和测试。其 Windows 构建见[公开引擎包指南](windows-demo.md)。
- 桌面宿主和产品扩展随 EXE 分发。压缩包还包含示例、Skill 和组件声明。桌面开发工程、语言模型微调工程、私有实验数据和厂商 SDK 未公开。
- 同步套件提供客户端组件与[装配工具](../tools/prepare_node.py)。Rockchip ARM64 运行库由使用者按对应许可单独取得。大模型权重、个人工作区、Docker 镜像和板卡驱动均不随此套件分发。
- Expert 3 4B 基于 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)。模型包附带 Apache 2.0 许可原文和修改说明。
- Expert v2 的上游涉及 [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) 和 [Qwen2.5-Math-1.5B](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B)。声明见包内 `LICENSE.txt`、`Apache-2.0.txt` 和 `NOTICE.txt`。两个包均提供合并后的推理权重，不含单独的 LoRA 适配器或训练语料。
