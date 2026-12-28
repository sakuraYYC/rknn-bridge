# 架构与接口

从一张图片到部署包，工作台需要回答三个问题。输入有没有变，方案为什么通过，怎样在同一份数据上重做。下图是开源部分的执行路径。

```mermaid
flowchart TD
    Browser[浏览器工作台] --> HTTP[本机 HTTP 服务]
    HTTP --> Space[工作区与项目版本]
    Space --> Config[设置校验与前处理]
    Config --> Check[运行前检查]
    Config --> Queue[项目任务队列]
    Queue --> Worker[独立执行进程]
    Worker --> Host[ONNX Runtime]
    Worker --> SDK[对应芯片的编译工具链]
    CLI[命令行] --> Core[转换、搜索和评估]
    Worker --> Core
    Core --> Reports[报告与样本证据]
    Reports --> Gate[留出验收与设备复核]
    Gate --> Delivery[交付检查]
    Reports --> QA[本机问答与离线复算]
    Space --> Backup[检查、备份和独立恢复]
```

## 到哪里修改

代码路径相对 [rknn_bridge](../rknn_bridge/)。浏览器工作台和 Windows 桌面版共用开源引擎。桌面版另外提供训练工坊、标注编辑器、配对和原生窗口，详见[分发范围](desktop.md#分发范围)。

| 关注点 | 入口 | 要保持的行为 |
| --- | --- | --- |
| 命令与依赖 | [cli.py](../rknn_bridge/cli.py) · [studio/commands.py](../rknn_bridge/studio/commands.py) | 可选工具缺失时仍可查看配置和已有记录 |
| 工作台 | [studio/web](../rknn_bridge/studio/web) · [studio/http.py](../rknn_bridge/studio/http.py) | 前端负责展示与确认。服务端重新验证请求和文件 |
| 项目与文件 | [workspace.py](../rknn_bridge/studio/workspace.py) · [files.py](../rknn_bridge/studio/files.py) | 同一工作区由单个服务持有，按项目版本检查写入 |
| 配方与预检 | [recipe_book.py](../rknn_bridge/studio/recipe_book.py) · [readiness.py](../rknn_bridge/studio/readiness.py) | 保存、载入、检查都不会启动编译。提交时再次检查 |
| 任务与执行 | [jobs.py](../rknn_bridge/studio/jobs.py) · [worker.py](../rknn_bridge/studio/worker.py) · [pipeline.py](../rknn_bridge/studio/pipeline.py) | 任务与输入、前处理和结果关联。异常退出后保留可追溯的状态 |
| 回放与本机助手 | [record_tools.py](../rknn_bridge/record_tools.py) · [learning](../rknn_bridge/learning/) | 内置案例可复算，不能授予新模型部署许可 |
| 设备端 | [native_runner](../rknn_bridge/native_runner/) · [native_audio](../rknn_bridge/native_audio/) | 保存实际设备、运行库、张量和时延证据。主机测试只覆盖对应主机能力 |
| 维护与迁移 | [maintenance.py](../rknn_bridge/studio/maintenance.py) · [integrity.py](../rknn_bridge/studio/integrity.py) · [snapshots.py](../rknn_bridge/studio/snapshots.py) | 分开处理调用入口、记录关系和备份格式。新目录恢复，保留原件 |

## 以一次混合精度搜索为例

1. 导入单文件 ONNX 后，记录模型摘要和输入端口。用户确认布局、通道、数值处理与划分。用同样的样本编号跟踪真实输入。相邻帧或同源切片应按来源整组划分。
2. 运行前检查生成实际前处理缓存，按模型输入去重并报告校准和验证的覆盖情况。它不会调用推理或 SDK，不能判定模型一定可以编译。
3. 提交任务时，队列保存当前配置。校准集用于确定量化参数，验证集用于筛选方案。浮点对照和候选比较使用相同的输入。详见[选择方案](precision-search.md)与[均衡对照](equalization.md)。
4. 按验收合同在留出集复算。检查误差、标签变化和新增错例。[MNIST 审计](mnist-audit.md)给出准确率相同而错例发生变化的例子。不能用留出结果回调参数后再把同一批样本称为未见数据。
5. 实机回执和计时需要另外核验。只有历史数据时，标明来源。板端运行、回灌与交付的操作见[设备工作流](edge-workflow.md)。

## 本机接口的调用约定

第三方脚本优先使用 [CLI](engine-guide.md)。工作台使用随版本一起发布的内部接口，路径以 `/api/studio/` 开头，仅为本机窗口服务。启动端口可通过 `studio --port 0` 自动分配。不要将服务代理到公网。

| 请求 | 作用 |
| --- | --- |
| `GET home` | 获取项目目录、引擎版本和当前会话 |
| `GET projects/{pid}` | 读取项目与当前修订号 |
| `POST projects/{pid}/preflight` | 以当前项目版本、操作和配置检查输入，读取 `ready` 与各项 `checks`，HTTP 成功仍可能有阻止运行的条件 |
| `GET projects/{pid}/recipes` | 获取配方列表、上限和独立的列表修订号 |
| `POST projects/{pid}/recipes` | 保存、载入或移除配方。项目和配方列表都要匹配调用时的版本 |
| `GET workspace` | 查询维护状态、备份回执与最近一次完成的操作 |
| `POST workspace/{action}` | 执行 `check`、`backup`、`verify` 或 `restore`，只按本机回执选择已有备份 |

工作台 POST 请求携带 `X-RKNN-Session`。服务重启后要重新读取会话。请勿在问题报告中粘贴请求头。项目或配方版本发生冲突时，先重新读取并核对变化。导入、提交和删除等写操作超时后，先查现存记录，避免重复操作。

## 独立存储与恢复

项目工作区、量化学习库、模型服务和配对凭据有各自的生命周期。项目配方、任务和分区内的训练数据可随备份迁移。硬件环境、独立数据库与账号连接需要分别核对。完整范围、限制和命令见[工作区维护](workspaces.md)。

遇到异常，先记录版本、操作、阶段和错误，再用独立工作区运行最小示例。可以在[贡献指南](../CONTRIBUTING.md)中找到对应的自动化检查。
