"""A single FIFO compiler queue with explicit cancellation and durable receipts."""

import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

from ..dataset import _publish
from ..deployment import directory
from ..fingerprints import file_digest
from ..json_input import canonical_digest, read_json
from .files import ID, SHA, atomic, child, local, new_id, now, state, verify_file
from .projects import source_digest
from .settings import ACTIONS, checked

ACTIVE = {"queued", "running", "cancelling"}
MAX_QUEUE = 12
OS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _recover_engine(jid):
    """After interruption, only remove the container with this exact job's ID label."""
    if not ID.fullmatch(jid):
        return
    try:
        command = [
            "docker",
            "container",
            "inspect",
            "--format",
            '{{.Id}} {{index .Config.Labels "rknn.studio.job"}}',
            "rknn-studio-" + jid,
        ]
        output = subprocess.run(command, capture_output=True, timeout=5, creationflags=OS_FLAGS)
        value = output.stdout.decode("ascii", "replace").strip().split()
        if (
            output.returncode == 0
            and len(value) == 2
            and re.fullmatch("[0-9a-f]{64}", value[0])
            and value[1] == jid
        ):
            subprocess.run(
                ["docker", "rm", "-f", value[0]], capture_output=True, timeout=15, creationflags=OS_FLAGS
            )
    except (OSError, subprocess.TimeoutExpired):
        return


def _command(projects, pid, jid):
    if getattr(sys, "frozen", False):
        return [sys.executable, "--studio-worker", str(projects), pid, jid]
    # The same code must run from source, a venv and an isolated wheel installation.
    return [
        sys.executable,
        "-I",
        "-X",
        "utf8",
        "-c",
        "import sys;sys.path.insert(0,sys.argv[1]);from rknn_bridge.studio.worker import main;"
        "sys.exit(main(sys.argv[2:]))",
        str(Path(__file__).resolve().parents[2]),
        str(projects),
        pid,
        jid,
    ]


def _redact(blocks, project):
    text = b"".join(blocks).decode("utf8", "replace")
    text = re.sub(r"\x1b\[[0-9;]*[mK]", "", text)
    for name in [project, project.parent.parent, Path.home()]:
        text = text.replace(str(name), "[工作区]").replace(name.as_posix(), "[工作区]")
    return text[-32000:]


def _tail(output, destination, project, publish=None):
    blocks = deque(maxlen=32)
    next_update = 0
    with output:
        while data := output.read1(4096):
            blocks.append(data)
            if publish and time.monotonic() >= next_update:
                publish(_redact(blocks, project)[-12000:])
                next_update = time.monotonic() + 0.5
    # A raw SDK trace may include layer names. It stays local and is not bundled.
    destination.write_text(_redact(blocks, project), encoding="utf8")


def _log_tail(path, limit=12000):
    # One UTF-8 code point takes at most four bytes. Old or interrupted workers
    # can leave partial characters or much longer traces than the current cap.
    with path.open("rb") as stream:
        stream.seek(max(0, stream.seek(0, os.SEEK_END) - 4 * limit))
        return stream.read(4 * limit).decode("utf8", "replace")[-limit:]


def _failure(task, code):
    if local(task, "error.json", exists=False).is_file():
        message = read_json(task / "error.json")["error"]
        if not isinstance(message, str):
            raise ValueError("任务错误记录损坏。")
    else:
        message = f"工作进程意外退出（{code}），请检查可用内存和日志。"
    if code == 1 and local(task, "compiler.log", exists=False).is_file():
        trace = _log_tail(task / "compiler.log", 32000).lower()
        for signal, tip in (
            ("no sdk layer matches", "层名与本次编译不匹配。请重新读取 SDK 候选层。"),
            ("no space left", "容器存储空间不足，请检查 Docker 和项目所在磁盘。"),
            ("unsupported op", "编译器报告不支持的算子。请核对模型的算子版本或试用图适配。"),
            ("cannot allocate memory", "内存不足。请减少输入尺寸或增加可用内存。"),
            ("error during connect", "Docker 连接中断，请检查容器引擎。"),
        ):
            if signal in trace:
                return tip + message
    return message


def _snapshot(task, result):
    binary = next((f for f in result["files"] if f["name"] == "candidate.rknn"), None)
    return {
        "result_sha256": file_digest(task / "result.json"),
        "verdict": result["verdict"],
        "binary_bytes": binary["bytes"] if binary else None,
        "rmse": result.get("validation", {}).get("rmse", {}),
    }


def status_record(task, *, archival=False):
    """Validate fields used by the queue and catalog before indexing a receipt."""
    item = state(task, "status")
    json.dumps(item, ensure_ascii=False, allow_nan=False).encode()
    if (
        item["project"] != task.parent.parent.name
        or (item.get("action") not in (*ACTIONS, "ingest")
            and not (archival and item.get("action") == "generation"))
        or type(item.get("created")) not in (int, float)
        or not isinstance(item.get("target"), str)
        or any(not isinstance(item.get(k, ""), str) for k in ("mode", "phase", "note", "verdict"))
        or any(type(item.get(k, 0)) not in (int, float) for k in ("started", "done"))
        or item.get("status") not in ACTIVE | {"finished", "cancelled", "failed", "interrupted"}
        or "parent" in item and not ID.fullmatch(item["parent"])
        or "config_sha256" in item and not SHA.fullmatch(item["config_sha256"])
    ):
        raise ValueError("任务来源无效。")
    return item


class Jobs:
    def __init__(self, projects, lock):
        self.projects = projects
        self.lock = lock
        self.index = {}
        self.pending = queue.Queue()
        self.live = (None, "")
        self.closing = False
        self.learning_events = None
        self.priority_pool = None
        self.priority_store = None
        self.unreadable = {}
        for project in projects.iterdir():
            if not ID.fullmatch(project.name):
                continue
            try:
                self.load(child(projects, project.name))
            except (ValueError, OSError, KeyError, TypeError, AttributeError):
                self.unreadable[project.name] = 1
        self.thread = threading.Thread(target=self._loop, name="rknn-studio-fifo", daemon=True)
        self.thread.start()

    def load(self, project):
        state(project)
        self.unreadable[project.name] = 0
        for folder in local(project, "jobs").iterdir():
            if not ID.fullmatch(folder.name):
                continue
            try:
                task = child(folder.parent, folder.name)
                item = status_record(task)
                if item["id"] in self.index:
                    raise ValueError("任务来源无效。")
                if item["status"] in ACTIVE:
                    if item["status"] != "queued" and item["action"] not in ("plan", "baseline"):
                        _recover_engine(item["id"])
                    item = self._update(
                        task,
                        item,
                        status="interrupted",
                        done=now(),
                        note="上次关闭时任务未结束，未自动重跑。请确认配方后重试。",
                    )
                self.index[item["id"]] = item
            except (ValueError, OSError, KeyError, TypeError, AttributeError):
                self.unreadable[project.name] += 1

    def _update(self, task, item, **changes):
        updated = dict(item, **changes)
        atomic(task / "status.json", updated)
        self.index[item["id"]] = updated
        return updated

    def active(self, pid=None):
        return [
            v for v in self.index.values() if (not pid or v["project"] == pid) and v["status"] in ACTIVE
        ]

    def add(self, root, project, action, config):
        config, _ = checked(project, action, config)
        return self._enqueue(root, project, action, config)

    def pending_field(self, jid):
        return next((v["id"] for v in self.active() if v.get("parent") == jid), None)

    def add_field(self, root, config, inputs):
        if self.pending_field(config["parent"]):
            raise ValueError("该配方已有待处理的回灌任务。")
        return self._enqueue(root, state(root), "ingest", config, inputs)

    def _enqueue(self, root, project, action, config, inputs=None):
        if self.closing or len(self.active()) >= MAX_QUEUE:
            raise ValueError("队列已满或工作台正在关闭，请稍后再试。")
        digest = canonical_digest(config)
        pid = project["id"]
        if any(item["config_sha256"] == digest and item["action"] == action for item in self.active(pid)):
            raise ValueError("相同配置的任务正在处理，请到任务记录查看进度。")
        jid = new_id()
        status = {
            "schema_version": 1,
            "id": jid,
            "project": pid,
            "action": action,
            "created": now(),
            "target": config["target"],
            "mode": config["mode"],
            "config_sha256": digest,
            "status": "queued",
            "phase": "queue",
            "note": "等待前面的任务结束",
        }
        folder = local(root, "jobs", jid, exists=False)
        with directory(folder) as stage:
            if inputs is not None:
                status["parent"] = config["parent"]
                _publish(inputs, stage / "inputs")
            atomic(stage / "job.json", {**status, "sources": source_digest(project), "config": config})
            atomic(stage / "status.json", status)
        self.index[jid] = status
        self.pending.put(jid)
        return dict(status)

    def lookup(self, jid):
        if not isinstance(jid, str) or jid not in self.index:
            raise FileNotFoundError("任务不存在或项目已归档。")
        item = self.index[jid]
        root = child(self.projects, item["project"])
        return child(local(root, "jobs"), jid), item

    def cancel(self, jid):
        task, item = self.lookup(jid)
        if item["status"] == "queued":
            return self._update(task, item, status="cancelled", note="已移出队列", done=now())
        if item["status"] == "running":
            (task / "cancel").touch()
            return self._update(task, item, status="cancelling", note="正在停止本次任务")
        return dict(item)

    def view(self, pid=None):
        values = [dict(s) for s in self.index.values() if pid is None or s["project"] == pid]
        rejected = {s.get("parent") for s in values if s.get("verdict") == "field_rejected"}
        for item in values:
            if item["id"] in rejected:
                item["field_failed"] = True
            if item["status"] == "running":
                try:
                    task, _ = self.lookup(item["id"])
                    progress = read_json(local(task, "progress.json"))
                    if all(isinstance(progress[k], str) for k in ("phase", "note")):
                        progress["note"].encode()
                        progress["phase"].encode()
                        item.update(phase=progress["phase"], note=progress["note"])
                except (OSError, ValueError, KeyError, TypeError):
                    pass
        return sorted(values, key=lambda s: s["created"], reverse=True)

    def result(self, jid):
        task, item = self.lookup(jid)
        if item["status"] != "finished":
            raise ValueError("本次任务没有可用结果。")
        result = read_json(verify_file(local(task, "result.json"), item["result_sha256"]))
        if (
            result["action"] != item["action"]
            or result["config_sha256"] != item["config_sha256"]
            or item["verdict"] != result["verdict"]
            or result["plan"]["target"] != item["target"]
        ):
            raise ValueError("结果与请求不一致。")
        return task, result

    def detail(self, jid):
        task, item = self.lookup(jid)
        job = state(task, "job")
        if canonical_digest(job["config"]) != item["config_sha256"] or any(
            job[k] != item[k] for k in ("project", "action", "target", "mode")
        ):
            raise ValueError("任务参数已更改。")
        answer = {
            **item,
            "config": job["config"],
            "current_data": job["sources"] == source_digest(state(task.parent.parent)),
        }
        if item["status"] == "finished":
            answer["result"] = self.result(jid)[1]
        if item["status"] not in ACTIVE and local(task, "compiler.log", exists=False).is_file():
            answer["log"] = _log_tail(task / "compiler.log")
        return answer

    def tail(self, jid):
        task, item = self.lookup(jid)
        source, text = self.live
        if item["status"] not in ACTIVE:
            log = local(task, "compiler.log", exists=False)
            return _log_tail(log) if log.is_file() else ""
        return text if source == jid else ""

    def _loop(self):
        while (jid := self.pending.get()) is not None:
            try:
                with self.lock:
                    if jid not in self.index or self.index[jid]["status"] != "queued":
                        continue
                    task, old = self.lookup(jid)
                    item = self._update(task, old, status="running", started=now(), note="正在启动任务")
                code = self._run(task, item)
                with self.lock:
                    self.live = (None, "")
                    latest = self.index[jid]
                    if latest["status"] == "cancelling":
                        self._update(task, latest, status="cancelled", note="任务已停止", done=now())
                    elif code:
                        self._update(task, latest, status="failed", note=_failure(task, code), done=now())
                    else:
                        result = read_json(task / "result.json")
                        self._update(
                            task,
                            latest,
                            status="finished",
                            note="任务结束",
                            phase="done",
                            done=now(),
                            **_snapshot(task, result),
                        )
                        events = self.learning_events
                        if events is not None and item["action"] == "tune":
                            events.put_nowait(("collect", jid))
            except Exception as exc:
                # One unreadable run must not starve the remaining queue.
                with self.lock:
                    self.live = (None, "")
                    if jid in self.index:
                        item = self.index[jid]
                        item.update(
                            status="failed",
                            note=f"写入或读取任务结果失败（{type(exc).__name__}）。",
                            done=now(),
                        )
                        try:
                            atomic(self.lookup(jid)[0] / "status.json", item)
                        except (ValueError, OSError):
                            pass

    def _run(self, task, item):
        from ..learning import guide, store

        jid = item["id"]
        learning = None
        if item["action"] == "tune" and state(task, "job")["config"]["strategy"] == "sensitivity":
            learning = self.priority_store if self.priority_store is not None else store.home(self.projects.parent)
        with (tempfile.TemporaryDirectory(dir=task, prefix=".worker-") as temp,
              guide.listen(learning, temp, self.priority_pool) as channel):
            env = dict(
                os.environ,
                RKNN_STUDIO_SUPERVISED=jid,
                TEMP=temp,
                TMP=temp,
                TMPDIR=temp,
                PYTHONUTF8="1",
                PYTHONUNBUFFERED="1",
            )
            env.pop("RKNN_STUDIO_PRIORITY", None)
            if channel:
                env["RKNN_STUDIO_PRIORITY"] = str(channel)
            with subprocess.Popen(
                _command(self.projects, item["project"], jid),
                env=env,
                cwd=temp,
                stdout=subprocess.PIPE,
                stdin=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=OS_FLAGS,
            ) as process:
                # A single compiler runs at a time. Never let an HTTP client stall its stdout drain.
                def publish(text):
                    self.live = (jid, text)

                reader = threading.Thread(
                    target=_tail,
                    args=(process.stdout, task / "compiler.log", task.parent.parent, publish),
                    daemon=True,
                )
                reader.start()
                while process.poll() is None:
                    if self.closing or (task / "cancel").exists():
                        process.kill()
                        if item["action"] not in ("plan", "baseline"):
                            _recover_engine(jid)
                        break
                    time.sleep(0.12)
                code = process.wait()
                if code and item["action"] not in ("plan", "baseline") and not (task / "cancel").exists():
                    _recover_engine(jid)
                reader.join(timeout=8)
        return code

    def close(self):
        with self.lock:
            self.closing = True
            for item in self.active():
                try:
                    self.cancel(item["id"])
                except (OSError, ValueError):
                    # A removed directory must not prevent shutdown or requeue work.
                    item.update(status="cancelled", note="任务目录不可用，已停止。", done=now())
            self.pending.put(None)
        self.thread.join()
