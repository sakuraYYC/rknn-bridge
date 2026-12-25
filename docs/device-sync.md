# RKNN Bridge Studio 0.20.0 · RK3588 设备同步

电脑负责保存项目、训练、转换和留出复核。Orange Pi 5 Plus 等 RK3588 设备可以选取已授权的版本、请求电脑转换、下载产物、离线运行和返回回执。无须注册云账号。没有开发板时可以用本机演练。

[下载设备同步套件 · Windows x64](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.20.0/RKNN-Bridge-Sync-0.20.0-windows-x64.zip) · [校验清单](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.20.0/SHA256SUMS.txt) · [上板准备](#准备板端程序) · [训练后转换](#选择要同步的内容) · [验证记录](#本版验证范围)

## 第一次使用

套件包含完整桌面程序、连接工具和两份合成视觉示例。0.20.0 沿用 0.18.0 的板端核心及连接工具，目录名称与桌面版保持一致。已下载此套件时，无需再下载桌面 ZIP。先在下载目录核对压缩包摘要。

```powershell
Get-FileHash .\RKNN-Bridge-Sync-0.20.0-windows-x64.zip -Algorithm SHA256 | Format-List Hash
```

以下步骤可以完全离线完成，无须安装 Python、Docker 或大模型。

1. 解压整个套件，保留 Desktop-0.20.0 和 Node-0.20.0 的相对位置。打开 Desktop-0.20.0 文件夹中的 RKNN Bridge Studio.exe，点击「部署与设备 → 设备同步」，或按 Ctrl+K 搜索「配对」。应用未做发布者签名，请先核对 SHA-256。
2. 点「创建账号」。使用 3 至 32 个字母、汉字、数字、下划线或连字符作为账号。应用密码要求 15 至 128 个字符且至少包含 5 种不同字符。使用独立的长口令，与板端 Linux 账号、SSH 密钥分开。请妥善保存，应用无法找回明文。
3. 点「添加模型 → 已验收包 → 使用分类示例」。还可以加入检测示例。两者用合成图像训练，适合检查流程。已有匹配的本地 Qwen 包时，也可选「使用本机 Qwen 0.5B 验收包」，填写共享名称并加入。这些操作不要求 Docker。
4. 点「本机演练 → 启动演练」。在自动打开的设备页面登录同一同步账号，回到电脑核对 8 位编号，在 3 分钟内点「允许连接」。设备页面会显示共享列表。
5. 点「下载模型」和「运行自检」。本机演练会校验文件、记录演练回执，不执行板端推理。电脑端展开版本记录，可核对下载摘要和自检状态。结束时点「关闭连接」。

![设备同步首次启动时的账号创建页面](desktop-sync.png)

## 准备板端程序

**只做本机演练可跳过本节。** 真机连接前，在电脑准备一次设备程序。公开套件未附带 Rockchip 的两份动态库。先阅读 `Node-0.20.0\licenses` 下的 `Rockchip-RKNN.txt` 和 `Rockchip.txt`。对应版本见 [RKNN](https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/LICENSE) 和 [RKLLM](https://github.com/airockchip/rknn-llm/blob/f7390530443bf84f0394255a449d7cbe81e69d1c/LICENSE)。

在解压后能同时看到 `Desktop-0.20.0` 和 `Node-0.20.0` 的目录打开 PowerShell。使用标准 CPython 3.10 到 3.13，无须 pip 依赖。两种方式任选一种。

**联网准备**　同意相应许可后，在提示时输入 `y`。脚本仅从 Rockchip 官方 GitHub 仓库下载固定版本的 ARM64 运行库，约 16 MB。

```powershell
python -I .\Node-0.20.0\prepare_node.py --download
```

**离线准备**　已有对应版本时，将下表两份文件放在同一目录，例如 `.\runtime`，指定该目录即可。也可在另一台电脑上完成准备后，复制整个套件到离线电脑。

```powershell
python -I .\Node-0.20.0\prepare_node.py --runtime-dir .\runtime
```

| Linux ARM64 文件 | SHA-256 |
| --- | --- |
| [librknnrt.so](https://github.com/airockchip/rknn-toolkit2/tree/2c723177a94fac65cbc036d722907ddbc91980cf/rknpu2/runtime/Linux/librknn_api/aarch64) | `4b6cc575bedf8952b13db4b1190fa3b3d2ac213f00be774ff6ccd19d651970c0` |
| [librkllmrt.so](https://github.com/airockchip/rknn-llm/tree/f7390530443bf84f0394255a449d7cbe81e69d1c/rkllm-runtime/Linux/librkllm_api/aarch64) | `f25e9b099db08aaacd0a3ac62b4697d3951d6ae61ae41ea09f6702cfa89eb32c` |

脚本校验客户端、运行库和生成的 `RKNN-Node.pyz`。文件已存在时只复核，不覆盖。下面两条命令应显示相同的 SHA-256，完整值为 `c1f9e33556e1ddd1960e5fa39329fbe1f8fc442314f87620c82ffdeba1a6112b`。如果出现摘要不匹配，请在新目录重新解压套件，核对两份原始库及 Python 版本。

```powershell
python -I .\Node-0.20.0\prepare_node.py --check
.\Node-0.20.0\RKNN-Connect.exe --check
```

## 连接真机

准备 64 位 ARM Linux、Python 3.9+、glibc 2.34+、可写的用户主目录、可用的 SSH 账号和芯片对应的 NPU 驱动。RKLLM 模式要求可读取 rknpu 版本且至少为 0.9.7。启动大模型前会检查可用内存，低于 1536 MiB 会拦截，较大的模型还需要更多空间。仅检查与下载无需管理员权限。

在板上检查系统，尤其注意驱动读数。

```sh
uname -m
python3 --version
getconf GNU_LIBC_VERSION
cat /sys/module/rknpu/version
grep MemAvailable /proc/meminfo
df -h "$HOME"
```

1. 先在电脑关闭演练，再点「开启设备连接」。若已经开启，点「连接开发板」。填写 SSH 地址，如 `orangepi@orangepi.local`，也可用实际 IPv4。按设备配置填写端口，默认 22。
2. 点击「连接并打开设备页面」。连接工具核验版本，随后启动 Windows OpenSSH。首次连接请对照设备可信渠道提供的主机指纹。只在 SSH 窗口输入系统密码，也可以使用已配置的密钥。不要把密码填在主机名中。
3. 自动工具将约 5 MB 的板端程序安装到该用户的 `~/.local/share/rknn-bridge-node/`。已有相同版本且校验正确时直接复用。工具不修改系统库，不安装服务。
4. 保持 SSH 窗口和 Studio 运行。浏览器打开 `http://127.0.0.1:8772/`，也可在板子本机打开这个地址。任一浏览器登录后均要单独核对编号。审批通过前设备看不到模型。
5. 对「等待请求」的版本点「请求转换」。已经复核通过的模型可直接「下载模型」。断线后重新连接、登录并允许，点「继续下载」。下载完会校验整个文件，校验通过后才会替换设备端当前版本的文件。
6. 点「运行自检」。分类和检测使用合成输入，语言模型可输入短问题。展开「查看版本和文件」记录设备目录。退出设备账号后关闭 SSH 窗口，再在电脑点「关闭连接」。

若只使用普通浏览器打开 Studio，可在电脑启动 `Node-0.20.0\RKNN-Connect.exe`，按提示输入主机和端口。SSH 配置需允许端口转发，并限制反向转发只绑定回环地址。同步服务 8771 和设备页面 8772 都使用本地回环地址，请勿对外开放。

## 选择要同步的内容

| 入口 | 设备可见内容 | 电脑保留 |
| --- | --- | --- |
| 共享项目概览 | 所选项目名、样本数、节点和输入输出数量，或最近 10 次训练的指标 | 项目文件、ONNX、训练集、路径和标注 |
| 训练工坊 | 选定版本、训练汇总、类别名、预处理约定、复核结果和通过的 `.rknn` | 图像、逐图标签、模型原始权重和验证输入 |
| 大模型转换 | 共享名、可用训练指标、两档复核指标和通过的 `.rkllm` | 浮点模型、校准及留出问答、完整日志 |
| 设备回执 | 已下载或自检状态、模型指纹、设备名、芯片、驱动、耗时及错误类别 | 本地图片、设备提问和生成的正文均不随回执发送 |

项目概览是只读快照。用「更新概览」刷新，用「移除」结束展示。更新概览不会自动发布模型。共享模型和项目名、类别名本身也可能含敏感信息，确认后再授权。

### 视觉训练完成后

在训练工坊打开一个已完成的图像分类或目标检测结果，点「同步到 RK3588」。也能从「设备同步 → 添加模型 → 训练工坊」选择训练项目与版本。选 INT8 或 FP16，再点「加入同步」。

- INT8 使用训练样本校准，FP16 不需要校准集。两者在同一批留出样本上用电脑模拟器复算，最多取前 64 张。准确率或 mAP50 下降超过 3 个百分点时禁止下载，分类还要求相对浮点模型没有新错例。
- 勾选「共享后立即在电脑转换」即可在电脑开始。留空可在设备上按需请求。后续版本自动同步只对本次登录中明确勾选的训练项目生效，退出、切换账号或关闭程序后需要重新选择。
- 已有 ONNX 项目可共享概览。自动转换入口针对训练工坊输出的分类与检测合同。任意图结构仍需在「模型项目」里确认输入、输出和前后处理。

### 语言模型训练完成后

在电脑上将微调适配器合并回底座，导出干净的 Hugging Face 模型目录，包含 `config.json`、分词器和 `.safetensors` 权重。可选放入 `trainer_state.json`，只读取允许的训练指标。单独的 LoRA、GGUF、依赖远程代码的模型和任意检查点目录不能直接走此链路。最终支持范围由工具包与模型预检决定。

准备两份不同的 UTF-8 JSON 数组，分别用于校准和留出。每条包含 `input` 和 `target`，请使用被测模型的对话模板。两组问题不得重复。以下仅示意单条结构。

```json
[
  {"input":"<|im_start|>user\n模型量化的作用是什么？<|im_end|>\n<|im_start|>assistant\n","target":"降低模型存储和部分运算开销。"}
]
```

选择「添加模型 → 大模型转换」，填写共享名称、模型目录、校准问答和独立留出问答。电脑运行 RKLLM 1.3.1，面向 RK3588，W8A8、三核、上下文 512，比较 `hybrid_rate=0` 和 `0.5`。留出集 token 一致率至少 90%，困惑度不高于 60，通过后择优。若模型不兼容或两档都未通过，设备不能下载。

已通过验收的包可用「添加模型 → 已验收包」，选择含 `stamp.json`、`recipe.json`、`rkllm.json` 和 `model.rkllm` 的完整目录。电脑重新校验包和配置。大模型权重需单独准备。可参考 [Qwen2.5 0.5B 转换复现](https://github.com/sakuraYYC/rknn-bridge/tree/studio-v0.20.0/examples/rkllm/rk3588) 生成 `rk3588` 目录。该示例的旧版 USB 双引擎包与本版设备程序分开使用。

### 电脑端编译环境

转换使用本机 Docker Linux x86_64 引擎。请按[环境准备](https://github.com/sakuraYYC/rknn-bridge/blob/studio-v0.20.0/docs/environments.md)构建所需镜像。运行前检查本机端点，转换时不拉取镜像，容器使用禁网模式。不要把工作目录设在网络共享盘。

```powershell
docker context show
docker image inspect rknn-bridge/toolkit2:2.5.0 --format '{{.Id}}'
docker image inspect rknn-bridge/rkllm:1.3.1 --format '{{.Id}}'
```

## 在板上离线运行

在板上用设备页面显示的实际目录替换下例的 `MODEL`。连接工具安装的程序文件名带校验前缀，可先列出，再按本版给出的文件名使用。手动拷贝时改用 `APP="$HOME/RKNN-Node.pyz"`。

```sh
BASE="$HOME/.local/share/rknn-bridge-node"
APP="$BASE/RKNN-Node-c1f9e33556e1ddd1.pyz"
MODEL="$BASE/账号编号/模型版本编号"
python3 -I "$APP" check
python3 -I "$APP" run "$MODEL" --verify
python3 -I "$APP" run "$MODEL"
```

运行自己的图片或短问题时，请分别选择对应类型的模型目录。读取本地图片需要系统 Python 可用的 Pillow 9.1+。默认自检和语言模型不需要 Pillow。语言模型单次问题限 240 字符，仍应满足上下文窗口。

```sh
python3 -I "$APP" run "$MODEL" --image "$HOME/test.jpg"
python3 -I "$APP" run "$MODEL" --question "用一句话解释量化校准。"
```

`check` 和 `--verify` 不跑推理。离线推理会写入本地回执，在同一账号重连后补传。退出码 3 表示自检未成功。不要单独取出模型改名替换，程序还要核对 `deployment.json` 与文件摘要。

## 手动传输与排查

确认目标主机指纹和板端 8771、8772 端口环境可信。优先使用自动工具。手动连接前，请确认 SSH 服务端禁用了对外的 GatewayPorts，电脑已在「设备同步」开启连接。以下为电脑 PowerShell 示例，请换成真实用户名、地址和端口。

```powershell
Set-Location '.\Node-0.20.0'
.\RKNN-Connect.exe --check
Get-FileHash .\RKNN-Node.pyz -Algorithm SHA256
$target = 'orangepi@orangepi.local'
scp -P 22 .\RKNN-Node.pyz "$target`:~/RKNN-Node.pyz"
ssh -p 22 $target 'sha256sum ~/RKNN-Node.pyz'
```

核对两端 SHA-256 一致后再启动。

```powershell
ssh -p 22 -T -o ExitOnForwardFailure=yes -R 127.0.0.1:8771:127.0.0.1:8771 -L 127.0.0.1:8772:127.0.0.1:8772 $target 'python3 -I ~/RKNN-Node.pyz serve --tunnel'
```

- **登录失败**　检查电脑的同步账号是否相同、连接是否开启、编号是否超时。连续失败会被暂时限流。修改密码会断开所有设备。
- **端口占用**　关闭本机演练和之前的 SSH 窗口。只对目标板建立一组隧道，不需要改防火墙。
- **下载中断**　确认设备剩余空间、共享状态和网络，再次点击「继续下载」。恢复后程序会重新计算整个模型的摘要。
- **自检受阻**　按 `check` 输出核查架构、glibc、芯片、驱动及内存。如仍为 rknpu 0.8.8，本版不会运行 RKLLM NPU。按板卡系统的官方方案升级驱动并核对版本，或先使用已有的独立 CPU 方案。
- **权限范围**　同步账号用于管理已选择的共享内容，不隔离同一系统用户的本机工作区。请使用可信电脑与板端系统账户。退出、改密、撤销或停止共享会限制后续访问，无法远程抹除已有副本。设备回执由客户端报告，不是硬件签名证明。
- **如何判读**　电脑复核通过说明所测留出数据达标，文件校验说明传输一致，板端自检成功说明一次实际推理执行完成。时延、真实任务精度和长时间稳定性仍需另行实测。

板端运行库仅供对应 Rockchip 设备使用。许可文本见 `Node-0.20.0/licenses` 目录。桌面压缩包和设备同步套件均不包含用户账号、个人数据、Docker 镜像、驱动或大模型权重。

## 本版验证范围

0.20.0 更新了桌面工作台。下面的转换数据来自 0.18.0 的 PC 复核，使用与本版文件哈希一致的视觉示例和单独准备的 Qwen2.5-0.5B-Instruct。可下载 [验证摘要 JSON](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.20.0/PC-verification-0.20.0.json) 核对样本数、文件指纹和两档配方。数据仅说明这些测试集上的结果。

| 项目 | 独立留出 | PC 结果 |
| --- | ---: | --- |
| 图像分类 | 18 张 | 准确率 100% → 100%，新增错例 0 |
| 目标检测 | 12 张 | mAP50 从 100% 降到 97.96%，下降 2.04 个百分点 |
| Qwen，混合比例 0 | 24 条 | 首选 token 一致 324/353，困惑度 4.7031 |
| Qwen，混合比例 0.5 | 同一批 24 条 | 首选 token 一致 330/353，困惑度 4.7529 |

两档语言模型均达到门槛。程序先比较一致率，相同时再比较困惑度，因此选择混合比例 0.5。该结果衡量量化后与浮点模型的一致程度，不能据此判断通用问答质量。

0.18.0 验证过本机演练、Windows 到临时 Linux x86_64 环境的 SSH 传输和架构检查。0.20.0 的检查范围见随包验证摘要。**尚未在物理 RK3588 上复验此版本**，未给出板端精度、吞吐量或延迟。工作台里的历史实机记录与本次验证分开保存。
