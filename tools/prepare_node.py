"""Build the checksum-pinned Studio 0.20.0 RK3588 node on the user's PC.

Uses only the standard library. The public kit supplies node-core.zip.
Vendor runtimes come from the user's own copies or an explicit download.
"""
from __future__ import annotations

import argparse
import hashlib
from http.client import HTTPException
import io
import os
from pathlib import Path
import sys
import tempfile
import urllib.request
import zipfile


CORE = ("node-core.zip", 68170, "ac0ece3566f3bae001b3dbf4d9b9cd5c4b39931d175db971583bf4a4feedf2b0")
NODE = ("RKNN-Node.pyz", 5025931, "c1f9e33556e1ddd1960e5fa39329fbe1f8fc442314f87620c82ffdeba1a6112b")
RUNTIMES = (
    ("librknnrt.so", 8189368, "4b6cc575bedf8952b13db4b1190fa3b3d2ac213f00be774ff6ccd19d651970c0",
     "https://raw.githubusercontent.com/airockchip/rknn-toolkit2/2c723177a94fac65cbc036d722907ddbc91980cf/"
     "rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so"),
    ("librkllmrt.so", 7674816, "f25e9b099db08aaacd0a3ac62b4697d3951d6ae61ae41ea09f6702cfa89eb32c",
     "https://raw.githubusercontent.com/airockchip/rknn-llm/f7390530443bf84f0394255a449d7cbe81e69d1c/"
     "rkllm-runtime/Linux/librkllm_api/aarch64/librkllmrt.so"),
)


def verified(data, spec):
    name, size, digest = spec[:3]
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{name} 长度或 SHA-256 不匹配。请核对版本及来源。")
    return data


def local(folder, spec):
    path = folder / spec[0]
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"缺少普通文件 {path}。请完整解压同步套件并核对文件位置。")
    with path.open("rb") as stream:
        return verified(stream.read(spec[1] + 1), spec)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("下载地址发生重定向。请核实来源后使用 --runtime-dir。")


def download(spec):
    print(f"下载 {spec[0]} …", flush=True)
    opener = urllib.request.build_opener(NoRedirect)
    with opener.open(spec[3], timeout=90) as response:
        if response.status != 200:
            raise ValueError("运行库下载未完成。")
        return verified(response.read(spec[1] + 1), spec)


def archive(items):
    """Match the byte layout expected by the desktop connector."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as out:
        for name in sorted(items):
            member = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            out.writestr(member, items[name], zipfile.ZIP_DEFLATED, compresslevel=9)
    return buf.getvalue()


def prepare(folder, runtime_dir=None, online=False):
    dest = folder / NODE[0]
    if dest.is_symlink() or dest.exists():
        local(folder, NODE)
        return dest
    if not online and runtime_dir is None:
        raise ValueError("尚未准备板端程序。请使用 --runtime-dir 或 --download。")
    core = local(folder, CORE)
    with zipfile.ZipFile(io.BytesIO(core)) as src:
        items = {name: src.read(name) for name in src.namelist()}
    if online:
        print("请先阅读套件 licenses 目录内的 Rockchip-RKNN.txt 与 Rockchip.txt。")
        print("将从 Rockchip 官方 GitHub 仓库下载两个 ARM64 运行库，约 16 MB。")
        if input("确认已阅读并接受对应许可，继续下载？[y/N] ").strip().lower() != "y":
            raise ValueError("已取消，未下载文件。")
    for spec in RUNTIMES:
        items["bin/" + spec[0]] = download(spec) if online else local(runtime_dir, spec)
    output = verified(archive(items), NODE)
    # Publish only a complete, verified file. Never replace an existing installation.
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=folder) as temp:
        path = Path(temp) / NODE[0]
        path.write_bytes(output)
        local(Path(temp), NODE)
        if os.name == "nt":
            path.rename(dest)  # Windows rejects an existing destination.
        else:
            os.link(path, dest)
    local(folder, NODE)
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description="准备或校验 Studio 0.20.0 的 RK3588 设备程序。")
    parser.add_argument("--node-dir", type=Path, default=Path(__file__).resolve().parent,
                        help="解压的 Node-0.20.0 目录，默认使用脚本所在目录")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="只校验已生成的 RKNN-Node.pyz")
    mode.add_argument("--runtime-dir", type=Path, help="本地两份 Linux ARM64 运行库所在目录")
    mode.add_argument("--download", action="store_true", help="确认许可后从官方仓库按固定版本下载")
    args = parser.parse_args(argv)
    try:
        file = prepare(args.node_dir, args.runtime_dir, args.download)
    except (ValueError, OSError, EOFError, zipfile.BadZipFile, HTTPException) as exc:
        print(f"准备失败 · {exc}", file=sys.stderr)
        return 2
    print(f"板端程序校验通过 · {file}\nSHA-256  {NODE[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
