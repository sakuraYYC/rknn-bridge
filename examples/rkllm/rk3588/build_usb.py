"""Combine the reviewed 0.17.0 runtime with the reproducible RK3588 L01 PC package."""
import argparse
import hashlib
from pathlib import Path
import tarfile
import tempfile
import zipfile

import board


ARCHIVE_SHA = "44cf9f2a6f712cc1dca4ed74ea1cf541bd5e138d13b05f768a9e23c3d2352dbf"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def member(name, size):
    info = zipfile.ZipInfo(name, date_time=(2026, 12, 16, 0, 0, 0))
    info.compress_type = zipfile.ZIP_STORED
    info.create_system = 3
    info.external_attr = 0o100600 << 16
    info.file_size = size
    return info


def build(kit, pc, output):
    board.require(kit.is_file() and not kit.is_symlink() and sha(kit) == ARCHIVE_SHA,
                  "需要已核实的 0.17.0 双引擎原始 TAR。")
    board.require(pc.is_dir() and not pc.is_symlink(), "请指定本次 rkllm-ship 的输出目录。")
    output.mkdir(parents=True, exist_ok=True)
    dest = output / "rk3588.pyz"
    side = output / "rk3588.pyz.sha256"
    board.require(not any(f.exists() or f.is_symlink() for f in (dest, side)), "请使用新的输出目录。")
    code = Path(__file__).with_name("board.py").read_text("utf-8").encode("utf-8")
    compile(code, "__main__.py", "exec")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        temp = Path(tmp) / dest.name
        with tarfile.open(kit, "r:") as tar, zipfile.ZipFile(temp, "x", allowZip64=False) as z:
            prefix = board.FOLDER + "/"
            with tar.extractfile(prefix + "manifest.json") as src:
                raw = src.read(65537)
            files = board.manifest(raw)
            for name, data in (("__main__.py", code), ("manifest.json", raw)):
                z.writestr(member(name, len(data)), data)
            for name, item in sorted(files.items()):
                if name.startswith("pc/"):
                    local = pc / name[3:]
                    board.require(local.is_file() and not local.is_symlink(), "PC 包文件缺失：" + name)
                    source = local.open("rb")
                else:
                    source = tar.extractfile(prefix + name)
                with source, z.open(member(name, item["bytes"]), "w") as out:
                    board.copy_checked(source, item, out)
        board.payload(temp)
        checksum = sha(temp)
        temp.rename(dest)
        with side.open("x", encoding="ascii", newline="\n") as f:
            f.write(checksum + "  " + dest.name + "\n")
    print(dest, dest.stat().st_size, checksum)
    return dest


def main():
    parser = argparse.ArgumentParser(description="为本次已验收的 RK3588 L01 配方装配离线单文件。")
    parser.add_argument("--kit", type=Path, required=True, help="0.17.0 dual 原始 TAR")
    parser.add_argument("--pc", type=Path, required=True, help="使用 rkllm-ship 装配的 L01")
    parser.add_argument("-o", "--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        build(args.kit, args.pc, args.out)
    except (ValueError, OSError, tarfile.TarError, zipfile.BadZipFile) as error:
        parser.exit(2, f"未装配：{error}\n")


if __name__ == "__main__":
    main()
