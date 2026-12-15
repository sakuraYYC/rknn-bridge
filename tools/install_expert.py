"""Verify and optionally install RKNN Bridge Expert 3 4B. Python 3.10+, stdlib only.

Default mode reads the six local files. Only --download connects to GitHub.
Only --install connects to Ollama, always on IPv4 loopback. No project, token,
runtime extension or executable is loaded from the model package.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import zipfile

# These are immutable release inputs. A downloaded manifest is never trusted.
BASE = "https://github.com/sakuraYYC/rknn-bridge/releases/download/studio-v0.16.1/"
NAME = "RKNN-Bridge-Expert-3-4B-Q4_K_M"
MODEL = "rknn-bridge:expert3-lite"
WEIGHT = "expert3-lite-q4_k_m.gguf"
WEIGHT_SIZE = 2_741_241_696
MANIFEST = "8c63d1c0e231a07736529d1c5c02c7a5e36c2d50eb9f00e9bcfbdb092a2ea6e8"
ARCHIVE = "48a61f4516d28c1cd04472dd62e9972fd9ffcceb43583fd8855ad420091268f6"
PARTS = (
    ("RKNN-Bridge-Expert-3-4B-Q4_K_M.zip.001", 469762048,
     "f226ff4b5edf5e2777fe6d06151bba986e41d9f9e6a9b4033b56e0720faedaf8"),
    ("RKNN-Bridge-Expert-3-4B-Q4_K_M.zip.002", 469762048,
     "d16397d45dc577a927ac24dabef07999e4ed1e26218682f877126da6c5c8ef0e"),
    ("RKNN-Bridge-Expert-3-4B-Q4_K_M.zip.003", 469762048,
     "56ab3dd974dd9af65399e3d0ccadb0b7fe34ead80a808e817183893f76163624"),
    ("RKNN-Bridge-Expert-3-4B-Q4_K_M.zip.004", 469762048,
     "3026d2db6d9dfd4b2f054bc6ab3aa3f1bd6399e70c1883f59f84736536d1aecc"),
    ("RKNN-Bridge-Expert-3-4B-Q4_K_M.zip.005", 469762048,
     "7aa520588c38ebd08db73135248e90ca57999e7d283fec3ce9f85f023a1feb6e"),
    ("RKNN-Bridge-Expert-3-4B-Q4_K_M.zip.006", 392448460,
     "111ba667541a91b812f8a70747a5a0d3c4bdd3def8a90ac61c594e758ea524eb"),
)
MEMBERS = {
    "LICENSE": "50cbab8a892c5f2993b8c7351a99182507472def3b1374558308605d99b86b32",
    "Modelfile": "ff3abfa438b810824753f930453a418f0ffdfc3b046228b789127c74360e5166",
    "README.md": "334856460dbccfae0e56de5a830ade938fed1f8d23c8f42262cb2c036dcd1d19",
    "examples.json": "88fae1df3a2a35134d050438235ea9195fa9dd76e057b03beb6227f4e4fb6b81",
    "model.json": "ee5d60dad1175d27a47b8a59b0aefb5b8eeef4ed0124c2033eb2be83292d8260",
    "rknn_check.py": "9c0c7e9a7432c0df97c9358a3de5b593760db2f2c6e5dc93251ef45938a4d6c6",
    "expert3-lite-q4_k_m.gguf": "332e36eb8f362c3d9595e7243aa685827a8ee39821ff59a10de2a71a82599208",
    "SHA256SUMS": "f8902c01025dd5bf112ce31f46c890df8ecec61820bf5a9d84f6a296d0510e97",
}
CHUNK = 1024 * 1024
MAX_JSON = 8 * 1024 * 1024
HOSTS = {"github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com"}


class SetupError(Exception):
    """An actionable error suitable for the command line and desktop dialog."""


def require(condition, message):
    if not condition:
        raise SetupError(message)


def quiet(message, percent):
    pass


def _regular(info):
    return stat.S_ISREG(info.st_mode) and not (getattr(info, "st_file_attributes", 0) & 1024)


def _inspect(path, *, partial=False):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    require(_regular(info) and (not partial or info.st_nlink == 1),
            f"{path.name} 不是独立的普通文件，请换用本机文件夹。")
    return info.st_size


def _digest(handle):
    sha = hashlib.sha256()
    for data in iter(lambda: handle.read(CHUNK), b""):
        sha.update(data)
    return sha.hexdigest()


def _publish(temp, target):
    """Promote without losing an existing file, including a concurrent download."""
    if os.name == "nt":
        temp.rename(target)  # Windows fails if the destination exists.
    else:
        os.link(temp, target)
        temp.unlink()


class ReleaseRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        require(target.scheme == "https" and target.hostname in HOSTS
                and target.port in (443, None) and target.username is None,
                "下载地址不是 GitHub 官方发布地址，请检查网络或使用离线分卷。")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _receive(open_url, temp, filename, length, tick):
    offset = _inspect(temp, partial=True) or 0
    require(offset <= length, f"临时文件大小异常，请移走 {temp.name} 后重试。")
    if offset == length:
        return
    headers = {"User-Agent": "RKNN-Bridge/0.16.1", "Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    req = Request(BASE + filename, headers=headers)
    with open_url(req, timeout=50) as stream:
        require(stream.headers.get("Content-Encoding", "identity").lower() == "identity",
                "服务器返回了压缩内容，请改用离线分卷。")
        if stream.status == 206:
            require(stream.headers.get("Content-Range") == f"bytes {offset}-{length - 1}/{length}",
                    "断点续传的范围不正确，临时文件已保留。")
        elif stream.status == 200:
            # A server ignoring Range sends the whole file. Restart, never append.
            offset = 0
        else:
            raise SetupError(f"无法下载 {filename}，HTTP {stream.status}。")
        size = stream.headers.get("Content-Length")
        require(size is None or size == str(length - offset), f"服务器返回的 {filename} 大小不匹配。")
        mode = "r+b" if _inspect(temp, partial=True) is not None else "xb"
        with temp.open(mode) as f:
            info = os.fstat(f.fileno())
            require(_regular(info) and info.st_nlink == 1 and (not offset or info.st_size == offset),
                    f"{temp.name} 已被其他程序修改。")
            f.seek(offset)
            f.truncate()
            while offset < length:
                block = stream.read(min(CHUNK, length - offset))
                if not block:
                    raise ConnectionError("truncated")
                f.write(block)
                offset += len(block)
                tick(offset)
            require(not stream.read(1), f"分卷 {filename} 超过预期大小。")
            f.flush()
            os.fsync(f.fileno())


@contextmanager
def _download_lock(folder):
    """Release the lock on process exit, even if a user stops an active transfer."""
    path = folder / ("." + NAME + ".lock")
    _inspect(path, partial=True)
    # The empty lock file stays in place. Removing it during handoff could let a
    # second downloader lock a different inode while the first is still running.
    with path.open("a+b") as lock:
        info = os.fstat(lock.fileno())
        require(_regular(info) and info.st_nlink == 1, "请使用独立的分卷目录。")
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SetupError("分卷目录已锁定，请等待其他下载完成或选择其他目录。") from exc
        yield


def fetch(folder, notify=quiet):
    folder.mkdir(parents=True, exist_ok=True)
    with _download_lock(folder):
        _fetch(folder, notify)


def _fetch(folder, notify):
    todo = []
    for i, (name, length, expected) in enumerate(PARTS, 1):
        target = folder / name
        size = _inspect(target)
        if size is not None:
            notify(f"正在检查已有的第 {i}/{len(PARTS)} 卷", 0)
            require(size == length, f"{name} 大小错误。请先移走该文件，再下载该卷。")
            with target.open("rb") as f:
                require(_digest(f) == expected, f"{name} 校验不通过。请先移走该文件，再下载该卷。")
            continue
        temp = folder / (name + ".partial")
        todo.append((i, target, temp, length, expected))
    need = sum(max(0, length - (_inspect(temp, partial=True) or 0)) for _, _, temp, length, _ in todo)
    require(shutil.disk_usage(folder).free >= need, f"请为剩余分卷预留 {need / 2**30:.2f} GiB 空间。")
    opener = build_opener(ReleaseRedirect())
    for position, (i, target, temp, length, expected) in enumerate(todo):
        def progress(n):
            notify(f"正在下载第 {i}/{len(PARTS)} 卷 · {n // CHUNK} / {length // CHUNK} MiB",
                   int(60 * (position + min(1, n / length)) / len(todo)))

        progress(_inspect(temp, partial=True) or 0)
        for attempt in range(3):
            try:
                _receive(opener.open, temp, target.name, length, progress)
                break
            except HTTPError as exc:
                exc.close()
                if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                    raise SetupError(f"第 {i} 卷下载失败，HTTP {exc.code}。请重试或使用离线分卷。") from None
            except (URLError, TimeoutError, ConnectionError, http.client.HTTPException):
                if attempt == 2:
                    raise SetupError(f"第 {i} 卷下载中断。保留当前目录可继续下载。") from None
            time.sleep(1 + attempt)
        with temp.open("rb") as f:
            require(_digest(f) == expected, f"第 {i} 卷校验失败。请移走 {temp.name} 后重试。")
        _publish(temp, target)


class Volumes(io.RawIOBase):
    """One seekable read-only view of the volumes. No second 2.55 GiB copy."""

    def __init__(self, handles, lengths):
        self.handles = handles
        self.bounds = [0]
        for n in lengths:
            self.bounds.append(self.bounds[-1] + n)
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError("invalid whence")
        target = (0, self.pos, self.bounds[-1])[whence] + offset
        if target < 0:
            raise ValueError("negative offset")
        self.pos = target
        return target

    def readinto(self, buf):
        if self.pos >= self.bounds[-1] or not buf:
            return 0
        i = bisect.bisect_right(self.bounds, self.pos) - 1
        f = self.handles[i]
        f.seek(self.pos - self.bounds[i])
        count = f.readinto(memoryview(buf)[:self.bounds[i + 1] - self.pos])
        require(count, "校验时分卷内容发生变化。")
        self.pos += count
        return count


@contextmanager
def verified(folder, notify=quiet, downloaded=False):
    with ExitStack() as stack:
        handles, lengths = [], []
        for name, size, _ in PARTS:
            path = folder / name
            actual = _inspect(path)
            require(actual is not None, f"缺少 {name}。请补齐分卷或选择下载。")
            require(actual == size, f"{name} 大小错误，请重新下载该卷。")
            handles.append(stack.enter_context(path.open("rb")))
            lengths.append(size)
        combined = hashlib.sha256()
        start = 60 if downloaded else 0
        for i, (f, (name, _, expected)) in enumerate(zip(handles, PARTS), 1):
            notify(f"正在校验第 {i}/{len(PARTS)} 卷", start + int((i - 1) * (75 - start) / len(PARTS)))
            part = hashlib.sha256()
            for chunk in iter(lambda: f.read(CHUNK), b""):
                part.update(chunk)
                combined.update(chunk)
            require(part.hexdigest() == expected, f"{name} 校验不通过。请移走该文件并重新下载这一卷。")
        require(combined.hexdigest() == ARCHIVE, "整包校验不通过，请确认所有分卷来自同一版本。")
        notify("正在核对模型文件与许可", 75)
        data = stack.enter_context(io.BufferedReader(Volumes(handles, lengths), CHUNK))
        archive = stack.enter_context(zipfile.ZipFile(data, "r"))
        expected = {NAME + "/" + fn for fn in MEMBERS}
        require(len(archive.namelist()) == len(expected) and set(archive.namelist()) == expected,
                "压缩包内容与版本清单不一致。")
        for fn, digest in MEMBERS.items():
            info = archive.getinfo(NAME + "/" + fn)
            require(info.file_size == WEIGHT_SIZE if fn == WEIGHT else info.file_size < 131072,
                    "模型包内文件大小异常。")
            with archive.open(info) as stream:
                require(_digest(stream) == digest, f"{fn} 内容校验失败。")
        notify("六个分卷、整包和模型文件校验通过", 82)
        yield archive, data


def join(folder, data, notify=quiet):
    path = folder / (NAME + ".zip")
    if _inspect(path) is not None:
        with path.open("rb") as f:
            require(_digest(f) == ARCHIVE, "已存在不同内容的 ZIP，请更换目录，原文件已保留。")
        return
    require(shutil.disk_usage(folder).free >= sum(n for _, n, _ in PARTS), "合并 ZIP 另需 2.56 GiB 可用空间。")
    notify("正在合并 ZIP", 84)
    data.seek(0)
    with tempfile.TemporaryDirectory(dir=folder, prefix=".rknn-join-") as tmp:
        pending = Path(tmp) / path.name
        with pending.open("xb") as out:
            shutil.copyfileobj(data, out, length=CHUNK)
        with pending.open("rb") as saved:
            require(_digest(saved) == ARCHIVE, "合并后的文件校验失败，请检查磁盘。")
        _publish(pending, path)


class Ollama:
    """Talk directly to an explicitly selected loopback port. No redirects or proxy."""

    def __init__(self, port):
        require(type(port) is int and 1 <= port <= 65535, "Ollama 端口范围为 1 到 65535。")
        self.port = port

    def request(self, method, route, payload=None, *, stream=None, notify=quiet):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=180 if method == "POST" else 12)
        try:
            if stream is not None:
                conn.putrequest("POST", route)
                conn.putheader("Content-Type", "application/octet-stream")
                conn.putheader("Content-Length", str(WEIGHT_SIZE))
                conn.endheaders()
                sent = 0
                for chunk in iter(lambda: stream.read(CHUNK), b""):
                    conn.send(chunk)
                    sent += len(chunk)
                    notify("正在导入本机 Ollama", 85 + int(10 * sent / WEIGHT_SIZE))
                require(sent == WEIGHT_SIZE, "模型文件长度发生变化。")
            else:
                body = None if payload is None else json.dumps(payload).encode("utf-8")
                conn.request(method, route, body=body, headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            if method == "HEAD" and response.status in (200, 404):
                return response.status == 200
            require(response.status in (200, 201, 204),
                    f"Ollama 返回 HTTP {response.status}，请检查服务版本和模型目录空间。")
            content = response.read(MAX_JSON + 1)
            require(len(content) <= MAX_JSON, "Ollama 响应超出大小限制。")
            data = json.loads(content) if content else {}
            require(isinstance(data, dict) and "error" not in data, "Ollama 未能完成操作。")
            return data
        except (OSError, ValueError, http.client.HTTPException):
            raise SetupError(f"无法连接本机 Ollama。请启动服务并确认端口 {self.port}。") from None
        finally:
            conn.close()

    def lookup(self, name):
        models = self.request("GET", "/api/tags").get("models")
        require(isinstance(models, list), "无法读取本机模型列表。")
        found = []
        for item in models:
            require(isinstance(item, dict) and isinstance(item.get("name"), str), "本机模型名称无效。")
            if item["name"].casefold() == name.casefold():
                require(all(item.get(k) in (None, "") for k in ("remote_model", "remote_host")),
                        "同名模型指向远程服务。请先在 Ollama 中整理同名模型。")
                digest = item.get("digest")
                require(isinstance(digest, str) and re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", digest),
                        "本机模型指纹无效。")
                found.append(digest.removeprefix("sha256:"))
        require(len(found) <= 1, "发现多个同名模型，请先确认 Ollama 模型列表。")
        return found[0] if found else None

    def installed(self):
        digest = self.lookup(MODEL)
        require(digest is None or digest == MANIFEST,
                f"已存在其他版本的 {MODEL}，未覆盖。请先在 Ollama 中备份并整理同名模型。")
        return bool(digest)

    def install(self, archive, notify=quiet):
        import uuid

        if self.installed():
            return
        source = archive.read(NAME + "/Modelfile").decode("utf-8")
        _, template, _, license_text, _ = source.split('"""')
        blob = "sha256:" + MEMBERS[WEIGHT]
        address = "/api/blobs/" + blob
        if not self.request("HEAD", address):
            with archive.open(NAME + "/" + WEIGHT) as stream:
                self.request("POST", address, stream=stream, notify=notify)
        require(self.request("HEAD", address), "无法在 Ollama 中确认权重，请检查剩余空间。")
        # Verify the exact runtime template, parameters and weight together before
        # assigning the public name. A different build never displaces the user tag.
        stage = "rknn-bridge:setup-" + uuid.uuid4().hex
        require(self.lookup(stage) is None, "安装任务冲突，请重试。")
        notify("正在核对 Ollama 模型指纹", 96)
        response = self.request("POST", "/api/create", {
            "model": stage, "files": {WEIGHT: blob}, "template": template, "license": license_text,
            "parameters": {"stop": ["<|im_end|>", "<|endoftext|>", "<|im_start|>"],
                           "temperature": 0, "num_ctx": 2048}, "stream": False,
        })
        staged = self.lookup(stage)
        try:
            require(response.get("status") == "success", "Ollama 未完成模型创建。")
            require(staged == MANIFEST, "Ollama 模型指纹与发行版不匹配。请核对 Ollama 版本，已验证版本为 0.40.21。")
            if not self.installed():
                self.request("POST", "/api/copy", {"source": stage, "destination": MODEL})
            require(self.installed(), "导入后未找到目标模型。")
        finally:
            # Only the random tag created by THIS invocation can be retired.
            if staged and self.lookup(stage) == staged:
                self.request("DELETE", "/api/delete", {"model": stage})


def run(directory, *, download=False, install=False, merge=False, port=11434, notify=quiet):
    folder = Path(directory).expanduser().resolve()
    client = Ollama(port) if install else None
    if client and client.installed() and not merge:
        notify("此版本已安装，模型指纹一致。", 100)
        return
    if download:
        fetch(folder, notify)
    with verified(folder, notify, download) as (archive, data):
        if merge:
            join(folder, data, notify)
        if client:
            client.install(archive, notify)
    notify("安装完成。请在 Studio 的「专用助手」中选择 " + MODEL + "。" if client else
           "已合并并校验 " + NAME + ".zip" if merge else "校验通过，未更改本机模型。", 100)


def main(argv=None):
    parser = argparse.ArgumentParser(description="RKNN Bridge Expert 3 4B 分卷安装工具。默认只校验本地分卷。")
    parser.add_argument("--directory", type=Path, default=Path.cwd(), help="分卷目录，默认为当前目录")
    parser.add_argument("--download", action="store_true", help="从 GitHub 下载缺少的分卷并续传未完成文件")
    parser.add_argument("--join", action="store_true", help="额外生成校验过的完整 ZIP")
    parser.add_argument("--install", action="store_true", help="校验后导入本机 Ollama，不覆盖已有的不同版本")
    parser.add_argument("--port", type=int, default=11434, help="本机 Ollama 端口，默认 11434")
    parser.add_argument("--events", action="store_true", help="逐行输出 JSON 进度")
    args = parser.parse_args(argv)
    last = None

    def emit(text, percent):
        nonlocal last
        if last == percent and percent not in (-1, 100):
            return
        last = percent
        if args.events:
            print(json.dumps({"message": text, "percent": percent}), flush=True)
        else:
            print((f"[{percent:3d}%] " if percent >= 0 else "") + text, flush=True)

    try:
        run(args.directory, download=args.download, install=args.install, merge=args.join,
            port=args.port, notify=emit)
    except SetupError as exc:
        emit(str(exc), -1)
        return 2
    except (OSError, zipfile.BadZipFile, EOFError, ValueError, RuntimeError):
        emit("无法读写模型包。请检查文件权限、剩余空间及是否有其他安装正在进行。", -1)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
