# RKNN Bridge Studio 使用指南

这里介绍开源引擎随附的浏览器工作台。Windows 桌面版的训练工坊、专用助手与设备同步见[桌面版指南](desktop.md)。

1.0.0 将模型导入、编译、复测与设备交付保存在一个本地项目中。没有开发板时，也能检查输入、复现搜索、调阅历史数据。历史记录只读，不能拿来生成新的部署许可。

首次使用可在「模型项目」创建图像示例，打开「转换设置 → 运行前检查」，再试跑 CPU 基线。已有工作区可先[创建备份，检查旧项目和配方](workspaces.md)。

## 从量化实验中学习

左栏进入「量化学习」。展开「六款本地模型实测」可逐图比较首选、误差与板端结果。用「接入本机模型」登记 DeepSeek、Qwen、TinyLlama 等本地权重，详见[本地模型指南](local-models.md)。第一次可以直接复算内置的两轮记录，也可以创建带 48 份合成张量的三分支示例。先选「仅按敏感度搜索（对照）」，再在同一组输入、同一预算下选择「敏感度搜索 · 可用时启用学习排序」。只有本机已经启用通过验收的版本、分组具备训练覆盖且预算足够时，所选底座才参与排序。在任务详情问「Qwen 优先选了哪些分支，实际命中了吗？」可复算本次选择。参见[训练、复测、回滚与显存管理](learning.md)。

## 第一次打开

Windows x64 可用[免安装包](windows-demo.md)。新版导航随当前仓库源码提供。源码版在仓库根目录执行以下命令，使用 Python 3.10 或更高版本。

```console
python -m pip install ".[experiment,pdf]"
python -m rknn_bridge studio --open
```

打开首页后，左侧常驻模型项目、任务记录和量化学习。其余工具分为「实验与分析」和「部署与评测」。点「工具箱 → 全部」可搜索用途并固定最多三项。按 `Ctrl+K` 搜项目或工具，按 Esc 退出。固定项由浏览器按本站地址保存，更换端口时需要重新选择。

只在本机 `127.0.0.1` 提供服务，默认端口 8766。浏览器没有打开时访问[首页](http://127.0.0.1:8766/)。端口冲突可指定 `--port 0`，以终端显示的地址为准。关闭浏览器后任务仍可继续，结束服务用 Ctrl+C。

| 当前条件 | 可以完成的事 |
| --- | --- |
| 只有 Python 基础包 | 读图、做数据集、准备配方、看实测回放、规则问答、核对复现包 |
| 加装 `[experiment]` 或使用 Windows 完整版 | 用 ONNX Runtime 在 CPU 上试跑浮点模型、核对改图误差和设备输出 |
| 本机 Linux Docker 引擎和对应 SDK 镜像 | 转换、量化、搜索、独立模拟器复核与现场回灌 |
| 带运行库和头文件的目标板 | 端口回读、装配、数值回放、实机时延与 RK3588 同芯调度 |
| 本机已有 Ollama 权重 | 用本地模型查询记录、补查证据和解释结论，导出测量依据并独立复算 |

### 三个离线入口

- [双输出实机回放](http://127.0.0.1:8766/#showcase)展示一次从普通 PTQ 超限到混合精度达标的实验。把 P95 预算从 1 改到 2 ms，观察超时次数从 39/768 变为 2/768。
- [大张量复测](http://127.0.0.1:8766/#showcase/spatial)展示一次 C++ 性能定位。可在这里重新生成 512 × 512 模型与 32 张合成图。
- [同核与分核](http://127.0.0.1:8766/#schedules/case)展示 6,400 次实机调用。先看总超时，再单独看每次启动的第一轮。

![双输出模型在 RK3588 的实测回放，含阈值试算与本地问答](studio-rk3588.png)

## 连续追问一份记录

在「运行环境」启用本机模型，打开「实机回放」。把左侧预算设为 1 ms，在右侧「诊断助手」连续提问。

| 提问 | 可以在实测记录中核对什么 |
| --- | --- |
| 实机验证通过了吗？ | 板端精度复核通过 8/8 份。768 次的 P95 为 1.005363 ms，超过试算预算 |
| 那改成 2 毫秒呢？ | 同一批调用的 P95 达标，仍有 2 次超时 |
| 哪两次？ | 第 3 轮的第 21、27 次，在全部调用中编号为 533、539 |
| 为什么还会超时？ | 升序第 730 个耗时决定这批计时的 P95。若要求全部达标，需检查最大值 |

问题里写明的预算只影响试算。点「在图中试算」即可同步图表。继续追问会沿用试算值，调整页面预算或问「按页面当前预算呢」可切回页面值。点「新对话」可重置上下文。工作台在本次进程内保留最近三轮，用于理解指代。闲置 30 分钟、切换任务或记录内容变化后，需开始新对话。

「自动选择本机模型」在当前使用 Expert v2 时优先选已安装的 Qwen3 8B，其次是 Expert 3 Lite，再使用当前模型。纯 CPU 模式保留当前模型。选「仅用」可以固定当前模型，选「仅复算」可跳过模型调用。

模型先选工具，读到结果后可补查，再撰写解释。展开「证据与调用记录」能看到实际采用的工具和数据。「模型解读」显示回答所用模型。「本机复算」表示当前显示的是程序算出的事实，可能是未启用模型、服务离线或解读未通过校验。保存的证据只包含问题和本地复算依据。复算不验证模型的建议，也不会修改验收结论。

### 比较诊断模型

在「诊断评测」上用同一份 RK3588 回放比较本机复算、Ollama 和本机 vLLM。支持按题检查证据、模型解读和回退原因。命令行复验和字段定义见[诊断评测](diagnostic-evaluation.md)。

## 从一个模型开始

1. 选「创建图像示例」。工作台在本机生成一份 32 × 32 的小模型和 32 张 RGB 图。查看输入 `image`、两个输出 `luma/result` 和 `edges`。自己的模型可直接拖入首页，动态维度需在运行前填成确定值。芯片由你选择，编译器族和版本由程序匹配。
2. 打开样本页，检查通道顺序、缩放、缩放补边方式以及均值和标准差。模型图中已有归一化时，应确认输入端没有重复执行。图像预览用于发现 RGB/BGR 颠倒、通道布局和补边问题。
3. 先在 CPU 上试跑。ONNX Runtime 只使用验证集，输出范围、均方根和指纹便于确认输入处理。分类模型可以加标注核对预测。此步骤不会测到 NPU 时延，也不验证 RKNN。
4. 只想迁移到另一台机器时，点「仅生成配方」，再下载复现包。需要编译时，先在「运行环境」检查本机 Docker 引擎和镜像。
5. 开始「搜索与复核」。观察候选表、每个输出的阈值、体积与高精度分组。可以保留失败实验，与修正后的任务对照。

```console
rknn-bridge doctor --json
rknn-bridge doctor --prepare rk3588
rknn-bridge doctor --require-sdk rk3588
```

检查不会拉取镜像。`--prepare` 显式准备所选芯片的镜像，首次构建需要网络和磁盘空间。`--require-sdk` 对应条件不满足时退出码为 3。可用 `rknn-bridge targets` 查 16 个芯片映射。例如 RV1126 对应 Toolkit 1.7.5，RV1126B 与 RK3588 对应 Toolkit2 2.5.0。芯片映射不代表所有算子和量化方式都已实机验证。[环境与镜像](environments.md)

### 样本与标签

网页接收含权重的单文件 ONNX，最大 512 MiB。单个源样本最多 32 MiB，每个项目最多 2,048 份、总计 2 GiB 原始样本。图像为 JPEG、PNG 或 BMP，也可上传数值型 NPY。音频使用 16 kHz、PCM16、单声道 WAV，按固定的一秒窗口准备输入。多输入图可检查和做非量化编译。多输入校准请使用 [CLI 多列清单](engine-guide.md#已有校准清单)。

自动划分按实际送入模型的张量去重。为复现实验，保存种子和划分清单。校准集确定量化参数，验证集用于选候选，独立留出只在最后验收。随机划分不能防止同一录音的不同切片或相邻视频帧泄漏，建议先按说话人、场景或时间分组，再导入固定清单。

固定清单接受 UTF-8 CSV。第一列填唯一文件名或该文件的 SHA-256，行序决定各组内的编号。可省略标签列。对带标注的固定清单，至少标完验证和留出样本。类别用从 0 开始的整数，样本编号从 1 开始。

```csv
source,split,label
train.png,校准,
val.png,验证,3
test.png,留出,5
```

单独导入标注时用 `source,label`。使用「新增错例上限」约束浮点模型原本答对、候选答错的样本。对准确率持平的两组结果，也应查看新增、纠正、混淆对和类别召回。[MNIST 实测](mnist-audit.md)

### 选择量化和验收方式

| 操作 | 得到的结论 |
| --- | --- |
| 生成配方 | 参数与输入可解析，尚未编译 |
| CPU 浮点试跑 | 验证输入可运行原始 ONNX，可先排查数值异常 |
| 直接编译 | SDK 可导出二进制，尚未做精度验收 |
| 编译并评估 | 报告各输出相对 ONNX 的误差。未设置门槛时只显示测量值 |
| 搜索与复核 | 按给定预算选优，再独立重编并检查留出集。只有带验收戳的成功方案才能继续装配 |

转换设置按芯片限制选项。手动混合先读取 SDK 候选层，再选择需要保留高精度的层、检测头或需要量化的层。搜索从 PTQ 开始，支持敏感度与贪心策略，预算 3 至 128 次。可同时约束每个输出的 RMSE、模型字节数和高精度分组数。预算包含确认编译。预算耗尽或留出超限时，查看原因再决定是否另开实验。[搜索细节](precision-search.md)

开启图适配时，只按已实现的算子规则改写。工作台保留原图、补丁、数值对照和后续任务。若 ONNX Runtime 等价性检查失败，搜索不会继续。检测模型仍需按业务单独验证解码、NMS 与 mAP，输出 RMSE 不能代替这些指标。[图适配、切图与前处理](edge-workflow.md#2-改图前处理与切图)

### 比较两个候选

在「搜索与复核」任务或[内置回放](http://127.0.0.1:8766/#showcase)中点「普通 PTQ 和推荐方案的误差、体积差多少？」。内置示例中 T00 到 T03 少了 3,047 字节，同一批 8 份验证输入上的亮度 RMSE 下降 91.40%。搜索表不能代替独立留出或实机结果。

也可以输入「T03 和 T02 对比」。变化量等于后者减前者。起点为零时，相对变化显示为横线。保存证据 JSON 后可点「核对已有回答」再读入，复算包含表格内的每个数字。工作台接受一个或两个已有候选编号，重复编号只取一次。

### 复用和交接

- **转换模板**保存端口和参数，导入新模型时检查兼容性。样本、分类标签和验收结论需要在新项目中单独确认。
- **复现包**包含模型、预处理后的张量和配方，可能含标签。核对文件清单和 SHA-256 后可解压到新目录。下载自他人时，应从独立可信渠道获得整个 ZIP 的摘要。校验和解压都不会执行其中的文件。
- **实验摘要**可下载 HTML 或 JSON。HTML 可离线打开和打印为 PDF，保留测量范围与指纹。对外分享前请检查输入输出名称、标签、报告内容和授权。摘要不能作为部署包使用。

```console
rknn-bridge verify-bundle experiment.zip --extract replay-inputs
rknn-bridge replay replay-inputs/recipe.json -o replay.rknn
```

第二条命令重新执行起始配方。若要核对搜索推荐的产物，以该任务的推荐配方、模型指纹与验收记录为准。

## 从 PC 到开发板

在「搜索与复核」成功的任务中使用「板端复核」。Studio 通过文件交接，不需要记录 SSH 密码。设备端需要 Linux、C++17、CMake 3.16+、pkg-config、jsoncpp、OpenSSL 和匹配的 `rknn_api.h`、`librknnrt.so`。按下载包的 `README.txt` 编译，输出日志使用新文件名。

1. 下载回读工具包。在设备端运行 `build/bridge-audit recommended.rknn runtime.json`。把 JSON 带回原任务，对账端口名称、形状、布局、类型和量化参数。PC 和板端的布局可能不同，应比较编译预期和板端信息。任一项不符时不能装配。
2. 选择从 1 开始的留出编号，装配后将部署包解压到设备的 `package`。运行 `build/bridge-runner run package replay.json`。工作台按同一批输入用 ONNX Runtime 复算每个输出。只测了部分编号时标作抽查。留出误差或新增错例超限会暂停交付。
3. 重新下载含 `board-check.json` 的部署包，解压到 `verified`。保留上一步的可执行文件，运行 `build/bridge-runner bench verified profile-1.json`。新运行器在 Linux 从 `/proc/self/exe` 计算二进制指纹，复核与测速必须一致。旧日志没有该字段时页面会提示。
4. 导入计时 JSON。单任务至多 12 轮，每轮循环全部封装样本，预热至少 32 次，计时至少 256 次，两者均向上取整到完整样本循环。P95 为所有单次耗时升序的第 `ceil(0.95 × N)` 个。单模型时延不含采集、文件加载和媒体前处理。

### 大张量实测

![在 512 像素图像上对比四组改动前后的运行器时延和独立复核](studio-spatial.png)

打开[大张量复测](http://127.0.0.1:8766/#showcase/spatial)，点「创建大图示例」。生成模型的输入为 `[1,3,512,512]`，输出为 512 × 512 亮度和 510 × 510 边缘。用 NumPy 的 `default_rng(813030)` 生成 32 张 RGB 图，划分种子为 2026，校准、验证、留出各 16、8、8 张。阈值分别为 0.1、7，编译预算为 6。搜索用掉 5 次，包含独立复编。普通 PTQ 的亮度验证 RMSE 为 0.345984，推荐 T02 为 0.029187。

过去每检查一个输出值都会为错误提示构造临时字符串。现在先用 `std::all_of` 检查张量的值，再断言一次。对照实验固定设备、SDK、部署包、输入和编译设置，仅改变有限值检查方式。两版运行器按 AB、BA、AB、BA 顺序各跑四轮。使用 Orange Pi 5 Plus、运行库 2.3.2、驱动 0.8.8、G++ 9.4.0、CMake Release。对照期间没有固定系统调度或温度。

| 版本 | 总次数 | P50 / ms | P95 / ms | P99 / ms | 超过 40 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 改动前 | 1,024 | 45.954 | 53.233 | 54.902 | 1,024 |
| 改动后 | 1,024 | 32.280 | 39.339 | 42.431 | 34 |

40 ms 用于事后试算。4 组中每组 P95 都下降，合并后下降 26.10%。[逐次 CSV](../rknn_bridge/studio/case/spatial-replay.csv)与[四组记录](../rknn_bridge/studio/case/spatial-replay.json)可以独立重算。两版在 16 个输出上的字节指纹一致。为控制体积，仓库只保留指纹和计时，未附原始大张量。另一次[独立重编](../rknn_bridge/studio/case/spatial-verified.json)得到 PC 留出 RMSE 0.029193 和 5.213109，实机 0.029213 和 5.213119。新包的 768 次计时得到 P95 39.655 ms，未混入对照。

### 现场回灌

在已通过的搜索任务中选择一批新图片、WAV 或 NPY。每批最多 256 个文件、合计 256 MiB。系统按原配方在模拟器复编，冻结预处理和校准输入，报告批次编号、偏移样本及测量结果。偏移提示来自输入统计量，不能单凭偏移判失败。带分类门禁时须提供相应真值。

失败批次保留拒绝状态，可为续搜单独指定 0 至 8 次编译预算。续搜只使用原校准和验证数据，新批次不回流。前沿已覆盖全部分组时，即使还有预算也可能没有新候选。已导出的离线副本不会被远程收回。

### 同芯调度

在工作台选择 2 至 16 个有效的 RK3588 部署任务，每个都须已有通过的实机复核和相应验收戳。填写顺序、掩码、每次时延预算与轮次，下载整套计划。输入来自各包所选的第一份样本。重叠掩码按顺序排队，互斥掩码可并发。超时按排队加执行时间判定。按包内说明跑单计划，或在互斥掩码计划上用配套脚本与核心 0 做交替对照。导入原始日志后工作台复算，不需要持续连接设备。

![同核与分核的超时、首轮和本地 Qwen 复算](studio-schedules.png)

内置实验以 LayerNorm 适配模型和 32 × 32 双输出图为例。掩码 `1,1` 对 `1,2`，10 组交替，每组每种安排 160 轮。1 ms 预算下同核超时 678/3,200，分核超时 28/3,200。每次启动首轮的合计超时分别为 17/20 和 20/20。分核后的改善主要发生在后续轮次。把预算放宽到 2 ms，两者分别是 15 和 2 次。滑块只重算计数，原计划不变。[逐轮数据](../rknn_bridge/studio/case/paired.csv) · [调度方法](edge-workflow.md#5-同芯调度)

## 本地 HTTP 接口

面向本机单用户程序。不要将服务反向代理到公网。以下示例仅在本机创建示例与配方，请使用实际端口。会话值随服务重启失效，不要把它写入日志或提交到 Git。

```python
import json
import time
from urllib.request import ProxyHandler, Request, build_opener

base = "http://127.0.0.1:8766/api/studio/"
client = build_opener(ProxyHandler({}))
headers = {"Content-Type": "application/json"}

def call(path, data=None):
    body = None if data is None else json.dumps(data).encode()
    with client.open(Request(base + path, body, headers), timeout=120) as response:
        return json.load(response)

headers["X-RKNN-Session"] = call("home")["session"]
project = call("demo", {"kind": "image"})
route = "projects/" + project["id"]
config = {
    "target": "rk3588", "mode": "ptq", "validation": 8, "holdout": 8,
    "media": {"schema_version": 1, "kind": "image", "pad": 114,
              "layout": "NCHW", "color": "RGB", "mode": "letterbox", "scale": 1},
}
job = call(route + "/jobs", {
    "action": "plan", "revision": call(route)["revision"], "config": config,
})
while job["status"] in {"queued", "running", "cancelling"}:
    time.sleep(0.25)
    job = call("jobs/" + job["id"])
print(job["id"], job["status"], job.get("verdict"), job.get("note"))

path = "jobs/showcase/"
prompt = {"question": "板端 P95 能控制在 1 ms 内吗？"}
answer = call(path + "ask", prompt)
print(answer["proof"]["answer"])
print(call(path + "verify-answer", {**prompt, "proof": answer["proof"]}))

conversation = None
for question in ("实机验证通过了吗？", "如果改成 2 毫秒呢？", "哪两次？"):
    assistant = {"mode": "auto", "budget_ms": 1, "conversation": conversation}
    reply = call(path + "ask", {"question": question, "assistant": assistant})
    conversation = reply["conversation"]
    if reply["mode"] == "llm":
        print(reply["model"], reply["analysis"]["text"], reply["analysis"]["citation"])
    else:
        print(reply.get("fallback_reason", "本机复算"), reply["proof"]["answer"])
    print(call(path + "verify-answer", {"question": question, "proof": reply["proof"]}))

reply = call(path + "ask", {"question": "T02 和 T03 哪个更小？"})
table = reply["proof"]["comparison"]
if table["status"] == "measured":
    print(table["split"], table["samples"], table["bytes"]["delta"])  # validation 8 -11738
    for metric in table["rmse"]:
        print(metric["output"], metric["values"], metric["change_pct"])
```

| 请求 | 约定 |
| --- | --- |
| `GET home`、`GET jobs`、`GET jobs/{id}` | 查看项目、任务和当前状态。任务执行结束与精度验收结果分开记录 |
| `POST models`、`POST projects/{id}/samples` | 单文件原始字节，媒体类型 `application/octet-stream`，`X-File-Name` 填 UTF-8 百分号编码后的文件名 |
| `POST projects/{id}/jobs` | 读取当前项目的 `revision` 再提交。动作可用 `plan`、`baseline`、`layers`、`convert`、`evaluate`、`tune` |
| `GET jobs/{id}/files/{file}` | 按任务可用文件下载，例如 `summary.json`、`summary.html`、`bundle.zip` |
| `POST jobs/{id}/ask`、`POST jobs/{id}/verify-answer` | 提问带 `question`，可加 `assistant` 启用追问与解读。模式为 `auto`、`selected` 或 `facts`，省略整个 `assistant` 保留原接口。复算时只带问题和原 `proof`。调度用 `schedules/{id}` 前缀 |

所有 Studio 写入请求使用 `X-RKNN-Session`。遇到 403 时确认本机来源并刷新页面，422 时按错误内容修正输入，429 时等待当前操作结束。模型选择、文件下载、SDK 编译和离线复算不需要公有模型 API。[本地模型与知识库](offline-qa.md)

## 保存与恢复

默认目录为 Windows 的 `%LOCALAPPDATA%\RKNN Bridge\Studio` 或 Linux 的 `$XDG_DATA_HOME/rknn-bridge/studio`，后者未设置时使用 `~/.local/share/rknn-bridge/studio`。用 `--workspace` 指向其他私有目录。不要用两个服务同时打开同一目录。打开「运行环境 → 工作区维护」检查和备份，或在退出工作台后使用[命令行](workspaces.md#命令行)。恢复始终创建新目录。

同一工作台一次执行一个任务，运行和等待合计最多 12 个。取消任务后可保留日志找原因。异常退出后会标记中断，检查记录再重新运行。归档保留模型、样本和历史，永久删除会移除项目文件。只导入可信、授权的模型与数据。此工具没有多用户身份体系或远程撤销机制，SHA-256 用于核对内容，不能证明设备身份。
