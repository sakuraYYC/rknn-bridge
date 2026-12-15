# Expert 3 4B 本机安装指南

[桌面版](desktop.md) · [发行页](https://github.com/sakuraYYC/rknn-bridge/releases/tag/studio-v0.16.1) · [安装工具源码](../tools/install_expert.py) · [发行文件校验清单](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.16.1/SHA256SUMS.txt)

这款中文文本模型用于选择量化记录里的证据、比较候选方案和检查验收条件。它在电脑上的 Ollama 中运行。固定问题和预算筛选可直接由 Studio 复算，无需安装模型。

## 用桌面版安装

1. 运行 [Ollama](https://ollama.com/download)，默认使用 `127.0.0.1:11434`。本版在 Windows x64、Ollama 0.40.21 上验证。下载分卷和导入模型各需约 2.55 GiB 磁盘空间，运行内存另计。
2. 打开 **专用助手 → 安装 4B**，选择本机目录。保持两个选项勾选，点击 **下载并安装**。下载中断后，选择原目录重试即可续传。
3. 安装完成后回到 **专用助手 → 切换模型**，选择 **4B 轻量版**，点 **测试并启用**。工作台按本次会话保存选择。安装工具不会替换已有的其他同名模型。
4. 从已完成的精度搜索中选取记录和输出张量。没有任务时点 **查看示例记录**，按[问答自检](desktop.md#问答自检)核对引用。仅看到固定问题的答案不能说明模型已启用。

**离线安装**　将下列六卷放到同一目录，文件名保持不变。在安装窗口取消勾选下载，选择该目录，再点 **本地安装**。只验证文件时，两个选项都取消勾选。此时不需要运行 Ollama。

## 分卷与校验

分卷是同一份 ZIP64 文件的连续片段。无需逐个解压。工具先比对每卷与整包的 SHA-256，再检查内部文件和权重。它直接读取六卷，不会启动压缩包内的脚本。

| 分卷 | 字节数 | SHA-256 |
| --- | ---: | --- |
| [001](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.16.1/RKNN-Bridge-Expert-3-4B-Q4_K_M.zip.001) | 469,762,048 | `f226ff4b5edf5e2777fe6d06151bba986e41d9f9e6a9b4033b56e0720faedaf8` |
| [002](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.16.1/RKNN-Bridge-Expert-3-4B-Q4_K_M.zip.002) | 469,762,048 | `d16397d45dc577a927ac24dabef07999e4ed1e26218682f877126da6c5c8ef0e` |
| [003](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.16.1/RKNN-Bridge-Expert-3-4B-Q4_K_M.zip.003) | 469,762,048 | `56ab3dd974dd9af65399e3d0ccadb0b7fe34ead80a808e817183893f76163624` |
| [004](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.16.1/RKNN-Bridge-Expert-3-4B-Q4_K_M.zip.004) | 469,762,048 | `3026d2db6d9dfd4b2f054bc6ab3aa3f1bd6399e70c1883f59f84736536d1aecc` |
| [005](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.16.1/RKNN-Bridge-Expert-3-4B-Q4_K_M.zip.005) | 469,762,048 | `7aa520588c38ebd08db73135248e90ca57999e7d283fec3ce9f85f023a1feb6e` |
| [006](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.16.1/RKNN-Bridge-Expert-3-4B-Q4_K_M.zip.006) | 392,448,460 | `111ba667541a91b812f8a70747a5a0d3c4bdd3def8a90ac61c594e758ea524eb` |

| 校验对象 | SHA-256 |
| --- | --- |
| 合并后的 ZIP | `48a61f4516d28c1cd04472dd62e9972fd9ffcceb43583fd8855ad420091268f6` |
| GGUF 权重 | `332e36eb8f362c3d9595e7243aa685827a8ee39821ff59a10de2a71a82599208` |
| Ollama 模型清单 | `8c63d1c0e231a07736529d1c5c02c7a5e36c2d50eb9f00e9bcfbdb092a2ea6e8` |

清单还取决于模板、参数和服务版本。只有权重相同，不能证明运行配置相同。

## 命令行安装

Windows 桌面版内置相同的安装工具。在解压后的桌面目录打开 PowerShell，选择一种方式运行。

```powershell
$studio = '.\RKNN Bridge Studio.exe'
# 仅校验已有分卷
& $studio --expert-setup --directory .\parts | Out-Host
# 补齐分卷并导入
& $studio --expert-setup --directory .\parts --download --install | Out-Host
# 使用已安装的模型启动
& $studio --page specialist --model 'rknn-bridge:expert3-lite'
```

其他平台可下载 [install_expert.py](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.16.1/install_expert.py)，与[校验清单](https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.16.1/SHA256SUMS.txt)比对后使用 Python 3.10 或更高版本。工具只依赖标准库。

```console
python -I install_expert.py --directory parts --download --install
```

| 选项 | 作用 |
| --- | --- |
| 只传 `--directory parts` | 校验本地分卷，不联网，也不写入 Ollama |
| `--download` | 从本次 GitHub Release 下载缺少的分卷。可单独使用，便于带到离线机器 |
| `--install` | 导入本机 Ollama，先检查同名模型和清单指纹 |
| `--port 11434` | 设置本机 Ollama 端口。工具仅连接 IPv4 回环地址 |
| `--join` | 可选，额外生成约 2.55 GiB 的完整 ZIP，以便查阅模型卡、许可和独立自检脚本 |
| `--events` | 每行输出一个包含 `message` 和 `percent` 的 JSON 对象。成功为 100，操作错误为 -1 |

退出码 0 表示所选操作成功，2 表示参数或操作错误。已启用 `--install` 且目标清单完全一致时，工具直接返回已安装。需要重验分卷请单独运行校验命令。

## 常见问题

- **某一卷损坏**　按提示移走该卷，再用同一目录重新下载。工具保留其余正确分卷和未传完的 `.partial` 文件。下载锁会随进程退出释放。
- **同名模型冲突**　用 `ollama list` 确认服务和模型。先备份并整理冲突的别名，再重试。安装时使用临时名称，核对清单后才创建正式别名。
- **清单指纹不一致**　检查 Ollama 版本、模板和参数，保留原模型。自定义版本不能作为这份已登记的权重参加复核。
- **桌面能用，工具找不到**　自定义端口需分别设置安装参数 `--port`、桌面启动参数 `--ollama-port`、Skill 或 MCP 的环境变量 `RKNN_LAB_OLLAMA_PORT`。它们默认均为 11434。工具的自由提问参数需指定 `"model":"4b"`，省略时沿用 Expert v2。
- **内存不足**　先关闭其他模型或使用[较小的 Expert v2](desktop.md#expert-v2)。分卷大小是磁盘用量，实际运行还受上下文、后端和并发影响。

## 模型来源与适用范围

基于 [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 的文本部分，采用 LoRA 监督微调和难例间隔损失，合并增量后转换为 Q4_K_M。当前轻量版未使用另行评估的 27B 蒸馏权重。模型包附有 Apache 2.0 许可、修改说明、`model.json` 和自检样例。

历史评测按选证、预算排序、验收判断三项等权统计。新图组 A 共 1,680 次输入，宏平均 95.67%，其中验收判断出现 1 次误放行。分布变化组 B 共 1,344 次输入，宏平均 94.41%，验收判断无误放行。两种证据顺序来自同一场景，不能当成独立样本。数据包含合成任务，这些结果不能外推为通用问答能力或开发板速度。

模型不能批准部署。应在原始验证表、独立留出集和目标设备记录中复核关键数值。
