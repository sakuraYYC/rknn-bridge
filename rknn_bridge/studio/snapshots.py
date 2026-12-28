"""Self-verifying, local-only workspace snapshots.

The ZIP contains opaque numbered members, never paths to extract blindly. The
manifest maps each member to a validated path inside a managed record. We use
stored members so validating a byte count never entails unbounded inflation.
"""

import hashlib
import json
import os
import re
import stat
import tempfile
import unicodedata
from pathlib import Path
from zipfile import ZIP_STORED, BadZipFile, LargeZipFile, ZipFile, ZipInfo

from .. import __version__
from ..deployment import directory
from ..json_input import parse_json
from .files import ID, MIB, SHA, local, native_path, now, space
from .integrity import SCOPES, audit, records

KIND = "rknn-bridge-workspace"
MANIFEST = "workspace.json"
MAX_ENTRIES = 100_000
MAX_MANIFEST = 32 * MIB
MAX_VOLUME = 64 * 1024 * MIB
RESERVED = re.compile(
    r"^(?:CON|AUX|NUL|PRN|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³])(?: *\.|$)",
    re.IGNORECASE,
)


def _require(condition, message="工作区备份格式无效。"):
    if not condition:
        raise ValueError(message)


def _path(name):
    _require(isinstance(name, str) and 0 < len(name) <= 2048)
    parts = name.split("/")
    _require(2 <= len(parts) <= 48)
    for part in parts:
        _require(
            part
            and not part.startswith(".")
            and not part.endswith((" ", "."))
            and not re.search(r'[\\:*?"<>|]', part)
            and not RESERVED.match(part)
            and not any(unicodedata.category(c).startswith("C") for c in part)
            and len(part.encode("utf8")) <= 255,
            "备份包含不可移植的路径或临时文件。",
        )
    offset = 2 if parts[:2] == ["training", "objects"] else 1
    _require(
        "/".join(parts[:offset]) in SCOPES
        and len(parts) > offset
        and ID.fullmatch(parts[offset])
    )
    return parts, offset


def _identity(info):
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
        info.st_mode,
    )


def _inventory(root):
    files = {}
    names = set()

    def visit(path):
        key = path.relative_to(root).as_posix()
        _path(key)
        folded = unicodedata.normalize("NFC", key).casefold()
        _require(folded not in names, "工作区包含大小写或字符归一化后重名的文件。")
        names.add(folded)
        _require(len(names) <= MAX_ENTRIES, "备份超过 10 万个目录和文件。")
        info = path.lstat()
        folder = stat.S_ISDIR(info.st_mode)
        _require(
            (folder or stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
            and not getattr(info, "st_file_attributes", 0) & 0x400,
            "无法备份链接、特殊文件或重解析点。",
        )
        files[key] = _identity(info)
        if folder:
            for item in sorted(path.iterdir()):
                if not item.name.startswith("."):
                    visit(item)

    for scope in SCOPES:
        for pid in records(root, scope):
            visit(local(root, *scope.split("/"), pid))
    return files


def _copy(source, destination, size):
    digest = hashlib.sha256()
    while size:
        chunk = source.read(min(MIB, size))
        _require(chunk, "文件未写完或数据被截断。")
        if destination is not None:
            destination.write(chunk)
        digest.update(chunk)
        size -= len(chunk)
    _require(not source.read(1), "文件长度已变化，请重试。")
    return digest.hexdigest()


def _member(index):
    return f"payload/{index:06d}"


def _info(name, size):
    result = ZipInfo(name)
    result.create_system = 3
    result.external_attr = 0o100600 << 16
    result.file_size = size
    return result


def _check_source(root):
    report = audit(root)
    _require(report["ok"], f"发现 {report['total']} 处异常，请先运行工作区检查。")
    return report


def _write(root, path, idle):
    idle()
    before = _inventory(root)
    size = sum(row[2] for row in before.values() if stat.S_ISREG(row[-1]))
    _require(size <= MAX_VOLUME, "备份数据总量不能超过 64 GiB。")
    space(path.parent, size + MAX_MANIFEST + len(before) * 160)
    _check_source(root)
    entries = []
    with ZipFile(path, "w", allowZip64=True) as output:
        for index, (key, identity) in enumerate(before.items()):
            if stat.S_ISDIR(identity[-1]):
                entries.append([key, -1, ""])
                continue
            length = identity[2]
            with local(root, *key.split("/")).open("rb") as source:
                _require(
                    # Windows handle and path stats can disagree about ctime.
                    # Compare device, file ID, size and mtime across APIs; the
                    # complete path metadata is rechecked after the last write.
                    _identity(os.fstat(source.fileno()))[:4] == identity[:4],
                    "文件已变化，请稍后重试。",
                )
                info = _info(_member(index), length)
                with output.open(info, "w") as dest:
                    sha = _copy(source, dest, length)
            entries.append([key, length, sha])
        doc = {
            "kind": KIND,
            "schema_version": 1,
            "version": __version__,
            "created": now(),
            "entries": entries,
        }
        encoded = json.dumps(
            doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
        _require(len(encoded) <= MAX_MANIFEST, "备份清单超过大小限制。")
        output.writestr(_info(MANIFEST, len(encoded)), encoded)
    idle()
    _require(before == _inventory(root), "备份期间工作区发生变化，请在停止写入后重试。")


def backup(root, output, idle=lambda: None):
    """Caller must hold the workspace lease. Publish only after a complete read-back."""
    output = native_path(output)
    if os.path.lexists(output):
        raise FileExistsError("目标文件已存在，请选择新的备份文件名。")
    _require(output.suffix.lower() == ".zip", "备份文件请使用 .zip 扩展名。")
    for scope in SCOPES:
        parent = root / scope.split("/")[0]
        _require(
            not output.resolve().is_relative_to(parent.resolve()),
            "请在项目分区外保存备份。",
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".snapshot-", dir=output.parent) as folder:
        stage = Path(folder) / "workspace.zip"
        stage.touch(mode=0o600, exist_ok=False)
        _write(root, stage, idle)
        with stage.open("r+b") as stream:
            os.fsync(stream.fileno())
        report = verify(stage)
        if os.name == "nt":
            stage.rename(output)
        else:
            os.link(stage, output)
        return report


def _parse(archive):
    infos = archive.infolist()
    _require(1 <= len(infos) <= MAX_ENTRIES + 1)
    _require(infos[-1].filename == MANIFEST and infos[-1].file_size <= MAX_MANIFEST)
    for info in infos:
        _require(
            info.orig_filename == info.filename
            and info.compress_type == ZIP_STORED
            and info.file_size == info.compress_size
            and not info.flag_bits & 1
            and stat.S_IFMT(info.external_attr >> 16) in (0, stat.S_IFREG)
            and not info.external_attr & 0x410,
            "备份中存在不支持的成员类型。",
        )
    doc = parse_json(archive.read(infos[-1]).decode("utf8"))
    _require(
        isinstance(doc, dict)
        and set(doc) == {"kind", "schema_version", "version", "created", "entries"}
        and doc["kind"] == KIND
        and type(doc["schema_version"]) is int
        and doc["schema_version"] == 1
        and isinstance(doc["version"], str)
        and re.fullmatch(r"\d{1,5}\.\d{1,5}\.\d{1,5}", doc["version"])
        and type(doc["created"]) in (int, float)
        and 0 <= doc["created"] < 10**12
        and isinstance(doc["entries"], list)
        and len(doc["entries"]) <= MAX_ENTRIES,
    )
    names = set()
    directories = set()
    required = set()
    total = count = 0
    for i, entry in enumerate(doc["entries"]):
        _require(isinstance(entry, list) and len(entry) == 3)
        key, size, sha = entry
        parts, offset = _path(key)
        folded = unicodedata.normalize("NFC", key).casefold()
        _require(folded not in names and type(size) is int and -1 <= size <= MAX_VOLUME)
        names.add(folded)
        if len(parts) == offset + 1:
            _require(size == -1)
            required.add(
                key + ("/record.json" if parts[0] == "schedules" else "/project.json")
            )
        else:
            _require("/".join(parts[:-1]) in directories)
        if size == -1:
            _require(sha == "")
            directories.add(key)
        else:
            _require(
                isinstance(sha, str) and SHA.fullmatch(sha) and count < len(infos) - 1
            )
            info = infos[count]
            _require(info.filename == _member(i) and info.file_size == size)
            count += 1
            total += size
            required.discard(key)
    _require(not required and count == len(infos) - 1 and total <= MAX_VOLUME)
    return doc, total, count


def _process(stream, expected, dest):
    amount = os.fstat(stream.fileno()).st_size
    _require(0 < amount <= MAX_VOLUME + 128 * MIB)
    digest = _copy(stream, None, amount)
    if expected is not None:
        _require(
            isinstance(expected, str) and expected.lower() == digest,
            "整个备份的 SHA-256 不一致。",
        )
    stream.seek(0)
    with ZipFile(stream) as archive:
        doc, total, files = _parse(archive)
        if dest is not None:
            space(dest, total + len(doc["entries"]) * 4096)
            for part in ("projects", "archive"):
                (dest / part).mkdir(mode=0o700)
        for index, (key, size, sha) in enumerate(doc["entries"]):
            path = local(dest, *key.split("/"), exists=False) if dest else None
            if size == -1:
                if path is not None:
                    path.mkdir(parents=True, mode=0o700)
                continue
            with archive.open(_member(index)) as src:
                if path is None:
                    actual = _copy(src, None, size)
                else:
                    with path.open("xb") as out:
                        actual = _copy(src, out, size)
            _require(actual == sha, f"第 {index + 1} 项文件的 SHA-256 不一致。")
    result = {
        "schema_version": 1,
        "verified": True,
        "sha256": digest,
        "bytes": amount,
        "data_bytes": total,
        "files": files,
        "created": doc["created"],
        "version": doc["version"],
    }
    if dest is not None:
        result["counts"] = _check_source(dest)["counts"]
    return result


def verify(path, expected=None, *, restore=None):
    """Verify all members and optionally publish a new, independently checked tree."""
    path = native_path(path)
    _require(path.is_file() and not path.is_symlink(), "请选择普通备份文件。")
    try:
        with path.open("rb") as stream:
            initial = _identity(os.fstat(stream.fileno()))
            if restore is None:
                result = _process(stream, expected, None)
                _require(
                    initial == _identity(os.fstat(stream.fileno())),
                    "校验期间备份文件发生变化。",
                )
                return result
            with directory(native_path(restore)) as stage:
                result = _process(stream, expected, stage)
                _require(
                    initial == _identity(os.fstat(stream.fileno())),
                    "恢复期间备份文件发生变化。",
                )
                return result
    except (
        BadZipFile,
        LargeZipFile,
        EOFError,
        NotImplementedError,
        RecursionError,
        OverflowError,
    ) as exc:
        raise ValueError("工作区备份损坏、被截断或格式不支持。") from exc
