"""Short, read-only local checks. Never fetch images or call a model on startup."""

import importlib.util
import platform
import re
import shutil
import subprocess
import threading
from concurrent.futures import Future

from .. import __version__
from ..profiles import INT8_ONLY, PROFILES
from ..quantization import (
    available_algorithms,
    available_dtypes,
    available_granularities,
    available_modes,
)


class EnvironmentProbe:
    """Join simultaneous local image checks, without caching completed diagnoses."""

    def __init__(self, probe):
        self.probe = probe
        self.lock = threading.Lock()
        self.current = None

    def __call__(self):
        with self.lock:
            owner = self.current is None
            if owner:
                self.current = Future()
            pending = self.current
        if not owner:
            return pending.result(timeout=30)
        try:
            result = self.probe()
            pending.set_result(result)
            return result
        except Exception as exc:
            pending.set_exception(exc)
            raise
        finally:
            with self.lock:
                self.current = None


def targets():
    rows = []
    for chip, profile in PROFILES.items():
        dtypes = available_dtypes(chip)
        rows.append(
            {
                "chip": chip,
                "sdk": profile.family,
                "version": profile.version,
                "requires_data": chip in INT8_ONLY,
                "modes": available_modes(chip),
                "algorithms": {dtype: available_algorithms(chip, dtype) for dtype in dtypes},
                "granularities": available_granularities(chip),
            }
        )
    return rows


def _probe(*options):
    try:
        result = subprocess.run(
            ["docker", *options],
            capture_output=True,
            timeout=6,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout.decode("utf-8", "replace").strip() if result.returncode == 0 else ""


def diagnose():
    docker = bool(shutil.which("docker"))
    engine = _probe("info", "--format", "{{.OSType}}") if docker else ""
    if not docker:
        note = "未发现 Docker。安装 Docker 并启用 Linux 容器后可在本机编译。"
    elif not engine:
        note = "Docker 引擎未响应，请启动 Docker Desktop 或本机 dockerd 后刷新。"
    elif engine != "linux":
        note = "请切换到 Linux 容器后刷新。"
    else:
        note = "Linux 容器引擎已连接。"
    report = {
        "version": __version__,
        "python": platform.python_version(),
        "platform": platform.system(),
        "onnxruntime": importlib.util.find_spec("onnxruntime") is not None,
        "docker": docker,
        "linux_engine": engine == "linux",
        "note": note,
        "images": {},
    }
    for profile in dict.fromkeys(PROFILES.values()):
        value = (
            _probe("image", "inspect", "--format", "{{.Os}}/{{.Architecture}} {{.Id}}", profile.image)
            if engine == "linux"
            else ""
        )
        platform_id, _, image_id = value.partition(" ")
        ok = platform_id == "linux/amd64" and bool(re.fullmatch(r"sha256:[0-9a-f]{64}", image_id))
        report["images"][profile.family] = {
            "name": profile.image,
            "ready": ok,
            "image_id": image_id if ok else None,
            "detail": (
                note
                if engine != "linux"
                else "镜像已就绪"
                if ok
                else "镜像架构不匹配，需要 linux/amd64"
                if value
                else "尚未找到本地镜像"
            ),
        }
    return report


def format_diagnosis(report):
    lines = [
        f"RKNN Bridge {report['version']} · {report['platform']} · Python {report['python']}",
        "本机可用　ONNX 检查、数据准备、配方导出、离线实验库",
        report["note"],
    ]
    for family, status in report["images"].items():
        lines.append(f"{status['name']}　{status['detail']}")
        if report["linux_engine"] and not status["ready"]:
            chip = "rk3588" if family == "toolkit2" else "rk3399pro"
            lines.append(f"  准备方法　rknn-bridge doctor --prepare {chip}")
    if not report["onnxruntime"]:
        lines.append('图适配与浮点对照为可选功能，可安装 python -m pip install "onnxruntime>=1.18,<2"。')
    return "\n".join(lines)
