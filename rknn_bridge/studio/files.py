"""Atomic project records and bounded local uploads. User filenames are display text only."""

import hashlib
import json
import os
import re
import secrets
import shutil
import tempfile
import unicodedata
from pathlib import Path
from time import sleep, time

from ..fingerprints import file_digest
from ..json_input import read_json

MIB = 1024 * 1024
MAX_MODEL = 512 * MIB
MAX_SAMPLE = 32 * MIB
MAX_SOURCES = 2048
MAX_RAW = 2048 * MIB
MAX_TENSORS = 4096 * MIB
MAX_PIXELS = 24_000_000
RESERVE = 256 * MIB
ID = re.compile(r"[a-f0-9]{24}")
SHA = re.compile(r"[a-f0-9]{64}")
EXTENSIONS = {
    ".jpg": "image",
    ".jpeg": "image",
    ".png": "image",
    ".bmp": "image",
    ".npy": "tensor",
    ".wav": "audio",
}


def new_id():
    return secrets.token_hex(12)


def now():
    return round(time(), 3)


def default_workspace():
    home = Path.home()
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA") or home / "AppData/Local") / "RKNN Bridge/Studio"
    return Path(os.environ.get("XDG_DATA_HOME") or home / ".local/share") / "rknn-bridge/studio"


def native_path(directory):
    """Use extended paths for deep Windows receipts without resolving away links."""
    path = Path(directory).absolute()
    raw = str(path)
    if os.name != "nt" or raw.startswith("\\\\?\\") or len(raw) <= 64:
        return path
    # Extended paths do not normalise "..". Reject ambiguous paths before prefixing.
    if ".." in path.parts:
        raise ValueError("请使用不含上级目录标记的完整工作区路径。")
    return Path("\\\\?\\" + ("UNC\\" + raw[2:] if raw.startswith("\\\\") else raw))


def local(root, *segments, exists=True):
    """Only resolve children of a managed directory. Reject links and Windows junctions."""
    path = Path(root)
    for segment in segments:
        if not segment or segment in (".", "..") or re.search(r"[\\/:]", segment):
            raise ValueError("目录项无效。")
        path = path / segment
        if path.is_symlink() or (
            os.name == "nt" and path.exists() and getattr(path.lstat(), "st_file_attributes", 0) & 0x400
        ):
            raise ValueError("项目内不能引用链接或重解析点。")
    if exists and not path.exists():
        raise FileNotFoundError("项目文件已移除。")
    return path


def child(root, value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise ValueError("项目或任务编号不合法。")
    path = local(root, value)
    if not path.is_dir():
        raise FileNotFoundError("找不到对应记录。")
    return path


def display_name(value, max_length=150):
    if not isinstance(value, str):
        raise ValueError("名称须为文本。")
    name = unicodedata.normalize("NFC", value.strip())
    if (
        not name
        or len(name) > max_length
        or "/" in name
        or "\\" in name
        or any(unicodedata.category(v).startswith("C") for v in name)
    ):
        raise ValueError(f"请使用 1 至 {max_length} 个字符的名称，不含目录和控制字符。")
    return name


def atomic(path, data):
    """Keep the last complete state readable across cancellation and power loss."""
    content = (
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()
    descriptor, temporary = tempfile.mkstemp(prefix=".writing-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        # A simultaneous Windows reader can hold the previous file for a few milliseconds.
        for attempt in range(6):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 5:
                    raise
                sleep(0.01 * (2**attempt))
    finally:
        Path(temporary).unlink(missing_ok=True)


def space(path, required):
    if required + RESERVE > shutil.disk_usage(path).free:
        raise ValueError("剩余空间不足。请释放磁盘空间或用 --workspace 指向其他磁盘。")


def receive(stream, size, path, limit):
    if type(size) is not int or not 0 < size <= limit:
        raise ValueError(f"请使用非空且不超过 {limit // MIB} MiB 的文件。")
    space(path.parent, size)
    sha = hashlib.sha256()
    with path.open("xb") as f:
        remaining = size
        while remaining:
            block = stream.read(min(remaining, MIB))
            if not block:
                raise ValueError("文件上传中断，未接收完整数据。")
            remaining -= len(block)
            sha.update(block)
            f.write(block)
    return sha.hexdigest()


def verify_file(path, sha):
    if (
        not isinstance(sha, str)
        or not SHA.fullmatch(sha)
        or not path.is_file()
        or path.is_symlink()
        or file_digest(path) != sha
    ):
        raise ValueError("文件内容与记录的 SHA-256 不一致，请重新生成。")
    return path


def state(folder, key="project"):
    data = read_json(local(folder, key + ".json"))
    if (
        not isinstance(data, dict)
        or data.get("id") != folder.name
        or type(data.get("schema_version")) is not int
        or data["schema_version"] != 1
    ):
        raise ValueError("项目或任务记录无效。")
    return data


class Lease:
    """A process-scoped lock. After a crash the OS releases it, even if the file remains."""

    def __init__(self, directory):
        self.stream = local(directory, ".studio-lock", exists=False).open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close()
            raise ValueError("项目目录已由另一工作台占用，请使用已打开的窗口或选择其他目录。") from exc

    def close(self):
        self.stream.close()
