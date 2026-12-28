"""One user's workspace, with opaque IDs and a reversible archive."""

import os
import shutil
import threading
from contextlib import contextmanager
from pathlib import Path

from ..dataset import _publish
from ..json_input import canonical_digest
from .files import (
    ID,
    Lease,
    atomic,
    child,
    default_workspace,
    display_name,
    local,
    native_path,
    now,
    state,
)
from .jobs import Jobs
from .projects import add_sample, create_project, distribution, remove_samples, summary


class Workspace:
    def __init__(self, directory=None):
        self.root = Path(directory or default_workspace()).expanduser().resolve()
        self.display_path = str(self.root)
        self.root = native_path(self.root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lease = Lease(self.root)
        self.lock = threading.RLock()
        self.pins = {}
        self.preparing = set()
        try:
            self.projects = local(self.root, "projects", exists=False)
            self.archive = local(self.root, "archive", exists=False)
            for path in (self.projects, self.archive):
                path.mkdir(mode=0o700, exist_ok=True)
            self.jobs = Jobs(self.projects, self.lock)
        except Exception:
            self.lease.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.jobs.close()
        self.lease.close()

    def catalog(self):
        with self.lock:
            result = {
                "projects": [],
                "archive": [],
                "unreadable": 0,
                "workspace": self.display_path,
                "workspace_id": canonical_digest(self.display_path)[:16],
                "free": shutil.disk_usage(self.root).free,
            }
            for label in ("projects", "archive"):
                parent = getattr(self, label)
                for item in parent.iterdir():
                    if not ID.fullmatch(item.name):
                        continue
                    try:
                        data = summary(state(child(parent, item.name)))
                        result[label].append(data)
                        if label == "projects":
                            result["unreadable"] += self.jobs.unreadable.get(item.name, 0)
                    except (OSError, ValueError, KeyError, TypeError, AttributeError):
                        result["unreadable"] += 1
                result[label].sort(key=lambda row: row["changed"], reverse=True)
            result["jobs"] = self.jobs.view()
            return result

    def create(self, *args, **kwargs):
        # Stream to a private staging directory. The project is published in one rename.
        record = create_project(self.projects, *args, **kwargs)
        return summary(record)

    def project(self, pid):
        with self.lock:
            record = state(child(self.projects, pid))
            return {**record, "distribution": distribution(record), "jobs": self.jobs.view(pid)}

    def editable(self, root, revision):
        record = state(root)
        if type(revision) is not int or record["revision"] != revision:
            raise ValueError("此项目在其他窗口中有更新，请刷新后重试。")
        return record

    def idle(self, pid):
        if self.jobs.active(pid) or self.pins.get(pid):
            raise ValueError("项目有待处理的任务或下载，请稍后修改。")

    def upload(self, pid, filename, stream, size):
        with self.lock:
            self.idle(pid)
            folder = child(self.projects, pid)
            record = state(folder)
            row = add_sample(folder, record, filename, stream, size)
            if row:
                try:
                    atomic(folder / "project.json", record)
                except (OSError, ValueError, TypeError):
                    # Only the file created by this import is safe to roll back.
                    local(folder, "sources", row["id"] + row["suffix"]).unlink()
                    raise
            return {"added": bool(row), "sample": row, "revision": record["revision"]}

    def edit(self, pid, data):
        with self.lock:
            self.idle(pid)
            op = data.get("action")
            archived = op in ("restore", "purge")
            parent = self.archive if archived else self.projects
            folder = child(parent, pid)
            record = self.editable(folder, data.get("revision"))
            if op == "remove":
                return summary(remove_samples(folder, data.get("ids")))
            if op == "rename":
                record.update(
                    name=display_name(data.get("name"), 96),
                    changed=now(),
                    revision=record["revision"] + 1,
                )
                atomic(folder / "project.json", record)
            elif op in ("archive", "restore"):
                destination = local(self.projects if archived else self.archive, pid, exists=False)
                if os.path.lexists(destination):
                    raise ValueError("此编号的项目已存在。")
                record.update(changed=now(), revision=record["revision"] + 1)
                # Reserve the destination and retry transient Windows sharing
                # violations. A failed move must not consume the caller's revision.
                if archived and not local(folder, "jobs").is_dir():
                    raise ValueError("任务目录不完整，请先检查工作区。")
                _publish(folder, destination)
                try:
                    atomic(destination / "project.json", record)
                except (OSError, ValueError, TypeError):
                    _publish(destination, folder)
                    raise
                if archived:
                    self.jobs.load(destination)
                else:
                    self.jobs.unreadable.pop(pid, None)
                    self.jobs.index = {k: v for k, v in self.jobs.index.items() if v["project"] != pid}
            elif op == "purge":
                if data.get("confirm") != record["name"] or folder.resolve() != self.archive / pid:
                    raise ValueError("请填写待删除项目的完整名称。")
                shutil.rmtree(folder)
                return {"deleted": pid}
            else:
                raise ValueError("不支持的项目操作。")
            return summary(record)

    def preflight(self, pid, data, probe=None):
        from .readiness import inspect_request

        with self.lock:
            root = child(self.projects, pid)
            project = self.editable(root, data.get("revision"))
            self.idle(pid)
            if self.preparing:
                raise ValueError("正在检查另一个配方，请等待本次检查完成。")
            self.preparing.add(pid)
            self.pins[pid] = self.pins.get(pid, 0) + 1
        try:
            return inspect_request(root, project, data, probe)
        finally:
            with self.lock:
                self.pins[pid] -= 1
                self.preparing.discard(pid)

    def submit(self, pid, data):
        with self.lock:
            if pid in self.preparing:
                raise ValueError("正在检查配方，请等待检查完成。")
            root = child(self.projects, pid)
            project = self.editable(root, data.get("revision"))
            return self.jobs.add(root, project, data.get("action"), data.get("config"))

    def preview(self, pid, data):
        from .data import preview

        with self.lock:
            root = child(self.projects, pid)
            project = self.editable(root, data.get("revision"))
            self.pins[pid] = self.pins.get(pid, 0) + 1
        try:
            return preview(root, project, data)
        finally:
            with self.lock:
                self.pins[pid] -= 1

    @contextmanager
    def download(self, jid):
        with self.lock:
            task, result = self.jobs.result(jid)
            if result["action"] == "ingest":
                raise ValueError("请从原验收任务的现场回灌区下载和复核本批报告。")
            if self.jobs.pending_field(jid):
                raise ValueError("现场回灌正在进行，请等待复核完成后再访问该模型的记录。")
            pid = task.parent.parent.name
            self.pins[pid] = self.pins.get(pid, 0) + 1
        try:
            yield task, result
        finally:
            with self.lock:
                self.pins[pid] -= 1
