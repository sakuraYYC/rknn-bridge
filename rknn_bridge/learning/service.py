"""Studio's background learning queue. The compiler never waits for automatic training."""

import queue
import threading

from ..json_input import canonical_digest, parse_json
from ..studio.bundle import artifact_path
from ..studio.files import ID, local, now, state
from ..study import validate_study
from . import benchmark, guide, insights, runtime, samples
from .pool import Pool
from .store import Store, _read, home


def _phase(status="idle", **kwargs):
    return {"status": status, "phase": "", "completed": 0, "total": 0, "message": "", "at": now(), **kwargs}


def _note(exc):
    if isinstance(exc, (ValueError, RuntimeError)) and not isinstance(exc, UnicodeError):
        return str(exc)[:320]
    return "无法读取学习资料或本地推理响应，请检查运行环境和学习库。"


class Learning:
    def __init__(self, workspace):
        self.workspace = workspace
        self.store = Store(home(workspace.root))
        self.pool = Pool()
        workspace.jobs.priority_pool = self.pool
        self.lock = threading.RLock()
        self.access = threading.Lock()
        self.queue = queue.Queue()
        self.cancel = threading.Event()
        self.busy = False
        self.closing = False
        self.activity = _phase()
        self.last_import = None
        self.cached = None
        self.thread = threading.Thread(target=self._loop, name="rknn-local-learning", daemon=True)
        self.thread.start()
        # put_nowait does not acquire the workspace lock or touch the learning store.
        workspace.jobs.learning_events = self.queue

    def close(self):
        self.workspace.jobs.learning_events = None
        self.workspace.jobs.priority_pool = None
        with self.lock:
            self.closing = True
            self.cancel.set()
        self.queue.put(None)
        self.thread.join()
        self.pool.release()

    def _stamp(self, active):
        """A changed active weight or report invalidates the view even if the index is unchanged."""

        def stamp(*names):
            try:
                stat = local(self.store.root, *names).stat()
                return stat.st_mtime_ns, stat.st_size, stat.st_ino, stat.st_ctime_ns
            except (OSError, ValueError):
                return None

        return (stamp("catalog.json"),) + tuple(
            stamp("runs", active, name) for name in ("adapter.gguf", "report.json") if active
        )

    def _snapshot(self):
        with self.access:
            active = self.cached[1]["active"] if self.cached else ""
            before = self._stamp(active)
            if self.cached and self.cached[0] == before:
                return self.cached[1]
            summary = self.store.status()
            after = self._stamp(summary["active"])
            # A concurrent import or CLI activation must never pin stale state to a new timestamp.
            self.cached = (
                (after, summary)
                if before[0] == after[0] and (active != summary["active"] or before == after)
                else None
            )
            return summary

    def progress(self):
        """Poll in-memory progress only, without verifying studies or reopening the store."""
        with self.lock:
            return {
                "activity": dict(self.activity),
                "busy": self.busy,
                "last_import": self.last_import,
            }

    def view(self):
        summary = self._snapshot()
        try:
            runtime.Runtime.locate()
            reason = ""
        except (OSError, ValueError) as exc:
            reason = _note(exc)
        return {
            **summary,
            "runtime_error": reason,
            "benchmark": benchmark.history(),
            "live": benchmark.prospective(),
            "recent": self._recent(),
            **self.progress(),
        }

    def _recent(self):
        """Read results without trusting the catalog verdict or guessing unmeasured alternatives."""
        with self.workspace.lock:
            jobs = [
                j["id"]
                for j in self.workspace.jobs.view()
                if j["action"] == "tune" and j["status"] == "finished"
            ][:12]
        rows = []
        controls = {}
        guided = []
        for jid in jobs:
            try:
                with self.workspace.download(jid) as (task, result):
                    job = state(task, "job")
                    if "guidance" not in result and job["config"]["strategy"] != "sensitivity_only":
                        continue
                    study = validate_study(_read(artifact_path(task, result, "study.json")))
                    if "guidance" not in result:
                        key = insights.experiment_key(job, result, study)
                        if key and "guidance" not in study:
                            controls.setdefault(key, (jid, study))
                        continue
                    choice = guide.outcome(study)
                    if canonical_digest(choice) != canonical_digest(result["guidance"]):
                        raise ValueError("分支排序与实测报告不一致。")
                    key = insights.experiment_key(job, result, study)
                    rows.append(
                        {
                            "id": jid,
                            **{k: v for k, v in choice.items() if k not in ("scores", "input_sha256")},
                        }
                    )
                    if key:
                        guided.append((rows[-1], key, study))
            except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, ArithmeticError):
                rows.append({"id": jid, "status": "unknown", "message": "本次实验暂时无法核实。"})
        for row, key, study in guided:
            if key in controls:
                control_id, control = controls[key]
                row["paired"] = {"id": control_id, **insights.experiment_delta(control, study)}
        return rows

    def _from_job(self, jid):
        with self.workspace.download(jid) as (task, result):
            if result["action"] != "tune":
                raise ValueError("仅可导入已完成的搜索与复核任务。")
            study = _read(artifact_path(task, result, "study.json"))
            if study.get("model_sha256") != result["model_sha256"] and not study.get("patch_sha256"):
                raise ValueError("搜索结果与项目模型不一致。")
            return samples.observation(study)

    def _enqueue(self, action, version=None):
        with self.lock:
            if self.closing or self.busy:
                raise ValueError("已有学习任务执行中。")
            if action == "train":
                status = self._snapshot()
                if status["blocked"]:
                    raise ValueError(status["blocked"])
            if action == "retest" and (
                not isinstance(version, str)
                or not ID.fullmatch(version)
                or not any(row["id"] == version for row in self._snapshot()["versions"])
            ):
                raise ValueError("请选择本机已保存且可核实的学习版本。")
            runtime.Runtime.locate()
            self.busy = True
            self.cancel.clear()
            self.activity = _phase("queued", phase=action)
            self.queue.put((action, version))
            return {"queued": True}

    def _added(self, values):
        added = self.store.add(values)
        with self.lock:
            self.last_import = {"added": added, "at": now()}
        if sum(added.values()) and self._snapshot()["automatic"]:
            try:
                self._enqueue("train")
            except (OSError, ValueError) as exc:
                with self.lock:
                    if not self.busy:
                        self.activity = _phase("error", message=_note(exc))
        return {"added": added}

    def post(self, action, data):
        fields = set(data)
        if action == "cancel" and not fields:
            with self.lock:
                if not self.busy or self.activity["phase"] == "publish":
                    raise ValueError("当前没有可以取消的训练或环境检测。")
                self.cancel.set()
                self.activity.update(status="cancelling")
                return {"cancelling": True}
        if action in ("train", "doctor") and not fields:
            return self._enqueue(action)
        if action == "retest" and fields == {"version"}:
            return self._enqueue(action, data["version"])
        with self.lock:
            if self.busy or self.closing:
                raise ValueError("请等待当前学习任务结束。")
        if action == "settings":
            self.store.configure(data)
            return {"saved": True}
        if action == "switch" and fields in ({"version"}, {"version", "protect_history"}):
            self.store.switch(data["version"], protect_history=data.get("protect_history", False))
            self.pool.release()
            return {"active": data["version"]}
        if action == "bootstrap" and fields == {"stage"}:
            return self._added(benchmark.additions(data["stage"]))
        if action == "import" and fields in ({"jobs", "partition"}, {"studies", "partition"}):
            if data["partition"] not in ("auto", "train", "check"):
                raise ValueError("请选择训练、独立复测或自动分区。")
            jobs = "jobs" in data
            raw = data["jobs" if jobs else "studies"]
            if not isinstance(raw, list) or not 1 <= len(raw) <= 64:
                raise ValueError("一次最多导入 64 份本机实验。")
            if jobs and any(not isinstance(x, str) or not ID.fullmatch(x) for x in raw):
                raise ValueError("实验编号无效。")

            def read(x):
                if jobs:
                    return self._from_job(x)
                return samples.observation(parse_json(x) if isinstance(x, str) else x)

            return self._added((data["partition"], read(x)) for x in raw)
        raise ValueError("请检查学习操作及参数。")

    def _progress(self, phase, i, n):
        with self.lock:
            self.activity.update(phase=phase, completed=i, total=n)

    def _run(self, action, subject=None):
        with self.lock:
            self.activity = _phase("running", phase=action)
        try:
            runtime.interrupted(self.cancel)
            self.pool.release()
            if action == "doctor":
                evidence = runtime.diagnose(self.cancel)
                value = _phase(
                    "success",
                    phase="doctor",
                    message="底座、词表、特征和概率验证通过。",
                    engine=evidence["engine_sha256"],
                )
            elif action == "retest":
                result = self.store.retest(subject, progress=self._progress, cancel=self.cancel)
                runtime.interrupted(self.cancel)
                outcome = "通过" if result["evaluation"]["passed"] else "拒绝"
                value = _phase(
                    "success" if result["reproduced"] else "rejected",
                    phase="retest",
                    version=subject,
                    scores=result["scores"],
                    reproduced=result["reproduced"],
                    message=f"版本 {subject[:8]} 原生复测"
                    + (
                        f"一致，重现了原来的{outcome}结论。"
                        if result["reproduced"]
                        else "与原记录不一致，请检查本机环境。"
                    )
                    + "本次操作未更改启用版本。",
                )
            else:
                version = self.store.train(progress=self._progress, cancel=self.cancel)
                passed = self.store.checked(version)["evaluation"]["passed"]
                value = _phase(
                    "success" if passed else "rejected",
                    phase="done",
                    version=version,
                    message="候选通过复测，可手动启用。"
                    if passed
                    else "候选未通过复测，当前策略保持不变。",
                )
        except runtime.Cancelled:
            value = _phase("cancelled", message="操作已取消，当前版本未改变。")
        except Exception as exc:  # noqa: BLE001 - report worker errors without killing future jobs
            value = _phase("error", message=_note(exc))
        with self.lock:
            self.busy = False
            self.activity = value

    def _loop(self):
        while (message := self.queue.get()) is not None:
            if self.closing:
                return
            action, jid = message
            if action != "collect":
                self._run(action, jid)
                continue
            try:
                if self._snapshot()["settings"]["collect"]:
                    self._added([("auto", self._from_job(jid))])
            except Exception as exc:  # noqa: BLE001 - isolate rejected imports from the compiler
                with self.lock:
                    self.last_import = {"skipped": _note(exc), "at": now()}
