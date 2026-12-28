"""Workspace ownership, non-overwriting local snapshots, and CLI/HTTP adapters."""

import json
import os
import threading
from contextlib import closing
from pathlib import Path

from ..deployment import directory
from . import snapshots
from .files import (
    ID,
    SHA,
    Lease,
    atomic,
    child,
    default_workspace,
    local,
    native_path,
    new_id,
    state,
)
from .integrity import ERRORS, audit

BACKUPS = "backups"
COPIES = "recovered"
ARCHIVE = "workspace.zip"


def register(parser):
    commands = parser.add_subparsers(dest="operation", required=True)
    for key, help_text in (
        ("check", "检查模型、样本、任务和训练记录"),
        ("backup", "创建本机工作区备份"),
        ("verify", "逐项校验备份的文件与 SHA-256"),
        ("restore", "核对备份并恢复到不存在的新目录"),
    ):
        cmd = commands.add_parser(key, help=help_text)
        if key in ("check", "backup"):
            cmd.add_argument(
                "--workspace",
                type=Path,
                default=os.environ.get("RKNN_STUDIO_WORKSPACE") or default_workspace(),
                help="已有工作区路径，请先关闭使用此目录的工作台",
            )
        else:
            cmd.add_argument("archive", type=Path, help="可信的工作区备份 ZIP 文件")
            cmd.add_argument("--sha256", help="独立保存的 ZIP 文件 SHA-256")
        if key in ("restore", "backup"):
            cmd.add_argument(
                "--output",
                type=Path,
                required=True,
                help="新建工作区目录" if key == "restore" else "新建 ZIP 文件路径",
            )


def run(args):
    op = args.operation
    if op in ("verify", "restore"):
        report = snapshots.verify(
            args.archive, args.sha256, restore=getattr(args, "output", None)
        )
    else:
        root = native_path(args.workspace.expanduser().resolve(strict=True))
        if not local(root, "projects", exists=False).is_dir():
            raise ValueError("请选择已有的工作区根目录。")
        # Do not construct Workspace here. Opening the UI recovers old jobs,
        # whereas a CLI check must leave every record exactly as found.
        with closing(Lease(root)):
            report = (
                audit(root) if op == "check" else snapshots.backup(root, args.output)
            )
    if hasattr(args, "output"):
        report["output"] = str(args.output.absolute())
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 3 if report.get("ok") is False else 0


def _receipt(root, ident):
    folder = child(local(root, BACKUPS), ident)
    receipt = state(folder, "receipt")
    file = local(folder, ARCHIVE)
    if (
        not SHA.fullmatch(receipt["sha256"])
        or not file.is_file()
        or type(receipt["created"]) not in (int, float)
        or not 0 <= receipt["created"] < 10**12
        or type(receipt["files"]) is not int
        or not isinstance(receipt["version"], str)
        or type(receipt["bytes"]) is not int
        or receipt["bytes"] != file.stat().st_size
    ):
        raise ValueError("备份文件或回执不完整。")
    keys = ("id", "created", "version", "bytes", "files", "sha256")
    return file, {key: receipt[key] for key in keys}


class Maintenance:
    """One operation per workspace. No client-provided paths or shell commands."""

    def __init__(self, server):
        self.server = server
        self.gate = threading.Lock()
        self.closing = False
        self.busy = ""
        self.latest = None

    def close(self):
        self.closing = True
        with self.gate:
            pass  # Wait for a pending write before releasing the workspace lease.

    def idle(self):
        space = self.server.workspace
        with space.lock:
            if space.jobs.active() or any(space.pins.values()):
                raise ValueError("工作区有运行中的任务或下载，请在结束后重试。")
        workshop = getattr(self.server, "workshop", None)
        if workshop is not None and workshop.active:
            raise ValueError("训练工坊有任务正在执行，请等待训练结束。")

    def overview(self):
        space = self.server.workspace
        root = space.root
        folder = local(root, BACKUPS, exists=False)
        items = []
        broken = 0
        if folder.is_dir():
            for entry in folder.iterdir():
                if ID.fullmatch(entry.name):
                    try:
                        file, meta = _receipt(root, entry.name)
                        meta["path"] = str(
                            Path(space.display_path) / file.relative_to(root)
                        )
                        items.append(meta)
                    except ERRORS:
                        broken += 1
        return {
            "busy": self.busy,
            "last": self.latest,
            "broken": broken,
            "backups": sorted(items, key=lambda x: -x["created"]),
        }

    def operate(self, op, data):
        if op not in ("check", "backup", "verify", "restore"):
            raise ValueError("未知工作区操作。")
        if not self.gate.acquire(blocking=False):
            raise ValueError("工作区正在执行另一项维护操作。")
        try:
            if self.closing:
                raise ValueError("工作台正在关闭。")
            self.busy = op
            result = self._execute(op, data)
            self.latest = {"operation": op, "result": result}
            return result
        finally:
            self.busy = ""
            self.gate.release()

    def _execute(self, op, data):
        space = self.server.workspace
        root = space.root
        if op == "check" and not data:
            self.idle()
            return audit(root)
        if op == "backup" and data == {"confirm": "include-project-data"}:
            self.idle()
            parent = local(root, BACKUPS, exists=False)
            parent.mkdir(mode=0o700, exist_ok=True)
            ident = new_id()
            with directory(parent / ident) as stage:
                result = snapshots.backup(root, stage / ARCHIVE, self.idle)
                result["id"] = ident
                atomic(stage / "receipt.json", result)
            return result
        if op not in ("restore", "verify") or set(data) != {"id", "sha256"}:
            raise ValueError("请核对所选备份并确认操作。")
        file, meta = _receipt(root, data["id"])
        if data["sha256"] != meta["sha256"]:
            raise ValueError("所选备份回执已更改，请刷新。")
        if op == "verify":
            return snapshots.verify(file, meta["sha256"])
        copy_id = new_id()
        folder = local(root, COPIES, copy_id, exists=False)
        result = snapshots.verify(file, meta["sha256"], restore=folder)
        return dict(
            result, copy=copy_id, path=str(Path(space.display_path) / COPIES / copy_id)
        )
