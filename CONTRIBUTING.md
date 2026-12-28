# 参与 RKNN Bridge

公开仓库维护 Python 引擎、浏览器工作台、设备侧接口、独立工具与示例。桌面扩展可以反馈使用问题。开发开源引擎无需安装 Windows 桌面版，也无需提交私有模型。

## 复现问题

在 [Issues](https://github.com/sakuraYYC/rknn-bridge/issues) 说明版本、系统、入口、最少操作步骤、预期与实际结果。遇到编译或设备问题时，写清目标芯片、工具包版本、驱动与结果来源。标明这是 CPU 试跑、工具包模拟器、板端实测还是历史记录。

推荐使用内置图像、音频或三分支示例复现。如涉及未公开数据、凭据或安全问题，请先阅读[安全反馈](SECURITY.md)。

## 安装和测试

使用 Python 3.10 以上版本，在仓库根目录创建虚拟环境。Windows PowerShell 可按下列方式运行。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install ".[test]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -I -X utf8 tests/studio_smoke.py .\.venv\Scripts\rknn-bridge.exe
```

Linux 的解释器路径为 `.venv/bin/python`。`-I` 验证的是虚拟环境中已安装的包。修改代码后先重新安装，再执行安装包验证。运行完整的浏览器测试还需要 Playwright 和 Chromium。

```console
python -m pip install ".[test]" "playwright>=1.48,<2"
python -m playwright install chromium
python -I -X utf8 tests/studio_browser.py
python -I -X utf8 tests/lab_browser.py
```

| 修改范围 | 建议优先复算 |
| --- | --- |
| 项目、配方、输入校验 | `python -m pytest -q tests/test_studio.py tests/test_studio_http.py` |
| 工作区维护和异常恢复 | `python -m pytest -q tests/test_workspace_snapshots.py tests/test_studio_resilience.py` |
| 助手、历史记录和计算结果 | `python -I -X utf8 tests/evidence_smoke.py` 与 `python -I -X utf8 tests/studio_questions.py` |
| 界面 | 浏览器测试，检查窄屏、键盘和取消流程 |
| C++ 与音频 | 查看 [Host tests](.github/workflows/tests.yml) 的 `native-interfaces` 与 `voice` 任务 |

## 提交变更

- 每次解决一个明确问题，附上能体现改动的自动测试或合成示例。修复回归时写明之前如何失败。
- 修改持久化格式时说明旧版本处理方式，验证损坏输入、新版本读取旧记录和失败后保留原件。模型验证逻辑要覆盖通过、拒绝和证据不足。
- 使用[架构说明](docs/architecture.md)定位公共接口。在说明中区分本次运行与引用的历史结果，列出尚未执行的硬件验证。
- 提交前检查 `git diff --check` 和待提交文件清单。不要附加工作区、原始样本、已训练权重、厂商安装包、个人配置或含敏感路径的截图。
