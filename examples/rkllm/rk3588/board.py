"""Offline RK3588 installer and explicit-engine smoke test for the 0.17.0 dual kit.

This file is also the entry point of rk3588.pyz. No package manager or network
is required. The outer .pyz digest must be verified before executing it.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from uuid import uuid4

FOLDER = "bridge-rk3588-dual-0.17.0"
MANIFEST = "d55ba77791a28298434250e9c4d3512790f6c6a94e9ea5b435fedd78ec8cba5f"
MODELS = {
    "npu": "ae2221faf59e83b4f5f7629f906e6866eac1c971d42f738f1dbc51fb8c2bc198",
    "cpu": "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
}
EXECUTABLES = {"run.sh", "bin/gguf", "bin/rkllm"}
CHIPS = ("rk3588", "rk3588s")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def manifest(raw):
    require(hashlib.sha256(raw).hexdigest() == MANIFEST, "清单与 0.17.0 双引擎包不符。")
    doc = json.loads(raw)
    require(doc["id"] == "dual" and doc["version"] == "0.17.0", "包版本不符。")
    require(doc["files"]["pc/model.rkllm"]["sha256"] == MODELS["npu"]
            and doc["files"]["models/model.gguf"]["sha256"] == MODELS["cpu"],
            "模型指纹与本次发布不符。")
    for name in doc["files"]:
        parts = PurePosixPath(name).parts
        require(parts and "/".join(parts) == name and all(
            re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]*", part) for part in parts
        ), "清单含非法路径。")
    return doc["files"]


def copy_checked(stream, item, out=None):
    total = 0
    sha = hashlib.sha256()
    while True:
        chunk = stream.read(2**20)
        if not chunk:
            break
        total += len(chunk)
        require(total <= item["bytes"], "文件超出清单大小。")
        sha.update(chunk)
        if out is not None:
            out.write(chunk)
    require(total == item["bytes"] and sha.hexdigest() == item["sha256"],
            "内容校验失败，请重新拷贝原文件。")


def payload(bundle, dest=None):
    """Read a pinned manifest, then stream regular files to a fresh private folder."""
    with zipfile.ZipFile(bundle) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)) and "manifest.json" in names, "缺少清单或有重名文件。")
        require(archive.getinfo("manifest.json").file_size <= 65536, "清单过大。")
        raw = archive.read("manifest.json")
        files = manifest(raw)
        require(set(names) == set(files) | {"manifest.json", "__main__.py"}, "单文件包有缺失或多余项。")
        if dest is not None:
            size = sum(i["bytes"] for i in files.values())
            require(shutil.disk_usage(dest).free > size + 128 * 2**20, "主目录空间不足，请至少预留 1.5 GiB。")
            (dest / "manifest.json").write_bytes(raw)
        for name, item in files.items():
            info = archive.getinfo(name)
            require(info.file_size == item["bytes"] and info.compress_type == zipfile.ZIP_STORED,
                    "文件长度或压缩方式不符：" + name)
            if item["bytes"] > 100 * 2**20:
                print("校验", name, flush=True)
            with archive.open(info) as stream:
                if dest is None:
                    copy_checked(stream, item)
                else:
                    path = dest / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as out:
                        copy_checked(stream, item, out)
                    path.chmod(0o700 if name in EXECUTABLES else 0o600)
    print("两份模型、运行器和配套文件校验通过。此步骤未执行推理。", flush=True)


def check_existing(root):
    """Only launch the exact verified entry point. It rechecks every asset on startup."""
    require(root.is_dir() and not root.is_symlink(), "安装目标不是独立目录，请检查路径。")
    meta = root / "manifest.json"
    require(not meta.is_symlink() and meta.is_file() and meta.stat().st_size <= 65536, "安装清单无效。")
    files = manifest(meta.read_bytes())
    for name in ("bridge.py", "run.sh"):
        path = root / name
        require(not path.is_symlink() and path.is_file(), "缺少原始启动文件。")
        with path.open("rb") as stream:
            copy_checked(stream, files[name])


def install(bundle, home):
    root = home / FOLDER
    if root.exists() or root.is_symlink():
        check_existing(root)
        print("复用已有安装，不覆盖文件。", flush=True)
    else:
        with tempfile.TemporaryDirectory(prefix=".rkllm-stage-", dir=home) as tmp:
            stage = Path(tmp) / FOLDER
            stage.mkdir(mode=0o700)
            payload(bundle, stage)
            check_existing(stage)
            require(not root.exists() and not root.is_symlink(), "安装目录刚被创建，请重试。")
            stage.rename(root)
        print("已安装到", root, flush=True)
    return root


def system_info():
    def read(path):
        try:
            return Path(path).read_bytes()[:4096].decode("ascii", "ignore").strip()
        except OSError:
            return ""

    ids = read("/proc/device-tree/compatible").lower().split("\0")
    chip = next((c for c in CHIPS if "rockchip," + c in ids), "unknown")
    return platform.system(), platform.machine().lower(), chip, read("/sys/module/rknpu/version")


def ensure_target(info):
    system, arch, chip, driver = info
    print(f"系统 {system} · {arch} · 芯片 {chip} · RKNPU {driver or '未读到'}", flush=True)
    require(system == "Linux" and arch in ("aarch64", "arm64") and chip in CHIPS,
            "仅在 RK3588 / RK3588S 的 64 位 Linux 安装。电脑端可用 verify 校验。")


def passed(data, engine):
    if not isinstance(data, dict) or not isinstance(data.get("hardware"), dict):
        return False
    hw = data["hardware"]
    if engine == "npu":
        version = hw.get("driver")
        if not isinstance(version, str) or not re.fullmatch(r"[0-9]{1,5}(\.[0-9]{1,5}){2}", version):
            return False
        if tuple(map(int, version.split("."))) < (0, 9, 7):
            return False
    return (data.get("schema") == "rknn.edge.smoke/1" and data.get("kit") == "dual"
            and data.get("manifest_sha256") == MANIFEST and data.get("model_sha256") == MODELS[engine]
            and data.get("requested") == data.get("engine") == engine and data.get("fallback") is None
            and data.get("status") == "passed" and data.get("test") == "sum-v1"
            and data.get("reason") is None and isinstance(data.get("output"), str)
            and data["output"].strip() in ("4", "4.", "4。")
            and hw.get("chip") in CHIPS and hw.get("arch") in ("aarch64", "arm64")
            and hw.get("system") == "Linux" and isinstance(data.get("metrics"), dict)
            and data["metrics"].get("limited") is False)


def start(root, engine, serve, question):
    command = [sys.executable, "-I", "-B", "-X", "utf8", str(root / "bridge.py")]
    receipt = root / ("receipt-dual-" + uuid4().hex + ".json")
    print("自检引擎", engine.upper(), "· 不自动切换", flush=True)
    rc = subprocess.run(command + ["test", "--engine", engine, "--out", str(receipt)],
                        cwd=root, stdout=subprocess.DEVNULL).returncode
    require(receipt.is_file() and not receipt.is_symlink() and receipt.stat().st_size <= 16384,
            "回执未生成，请检查可用空间、原文件校验和系统依赖。")
    data = json.loads(receipt.read_bytes())
    print("回执", receipt, flush=True)
    require(isinstance(data, dict), "无法识别回执。")
    if rc or not passed(data, engine):
        print("自检未通过 ·", data.get("reason") or "回执口径不符", file=sys.stderr)
        if data.get("reason") == "driver":
            print("该包要求 RKNPU ≥ 0.9.7。请核对板卡系统，或显式选择 cpu 试用。", file=sys.stderr)
        return 3
    print(engine.upper(), "固定题生成通过 · 输出", data["output"], flush=True)
    if serve or question:
        args = ["--engine", engine, "--"] + (["serve"] if serve else ["ask", question])
        return subprocess.run(command + args, cwd=root).returncode
    print(f"继续提问：cd ~/{FOLDER} && ./run.sh ask '量化有什么作用？' --engine {engine}")
    print(f"本机网页：cd ~/{FOLDER} && ./run.sh serve --engine {engine}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="RK3588 · Qwen2.5 0.5B 离线安装与单题自检")
    parser.add_argument("action", choices=("verify", "npu", "cpu"), help="核验单文件，或安装并用指定引擎自检")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--serve", action="store_true", help="通过后在 127.0.0.1:8768 提供页面")
    mode.add_argument("--ask", metavar="问题", help="通过后使用同一引擎提问")
    args = parser.parse_args(argv)
    if args.action == "verify" and (args.serve or args.ask is not None):
        parser.error("verify 不启动引擎。请选择 npu 或 cpu。")
    if args.ask is not None and not args.ask.strip():
        parser.error("问题不能为空。")
    require(sys.version_info >= (3, 9), "需要 Python 3.9 或更新版本。")
    bundle = Path(sys.argv[0]).resolve()
    if args.action == "verify":
        payload(bundle)
        return 0
    ensure_target(system_info())
    os.umask(0o077)
    root = install(bundle, Path.home())
    return start(root, args.action, args.serve, args.ask)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        print("停止：", exc, file=sys.stderr)
        sys.exit(2)
