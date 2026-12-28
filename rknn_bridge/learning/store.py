"""Private, append-only evidence and opt-in version switches. One writer per local store."""

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from ..deployment import directory
from ..json_input import canonical_digest, read_json
from ..studio.files import (
    ID,
    MIB,
    Lease,
    atomic,
    default_workspace,
    local,
    native_path,
    now,
    space,
)
from . import corpus, evaluation, head, insights, models, rounds, runtime, samples

DEFAULTS = {"collect": False, "auto_train": False, "minimum": 8}
LIMIT = 256


class Busy(ValueError):
    """A writer is already using the private store."""


class HistoryRejected(ValueError):
    """An otherwise eligible upgrade would regress a prior batch."""


def home(workspace=None):
    path = os.environ.get("RKNN_LEARN_HOME")
    return (
        Path(path)
        if path
        else local(
            workspace or os.environ.get("RKNN_STUDIO_WORKSPACE") or default_workspace(),
            "learning",
            exists=False,
        )
    )


def _settings(value):
    if (
        not isinstance(value, dict)
        or set(value) != set(DEFAULTS)
        or type(value["collect"]) is not bool
        or type(value["auto_train"]) is not bool
        or type(value["minimum"]) is not int
        or not 1 <= value["minimum"] <= 512
        or value["auto_train"]
        and not value["collect"]
    ):
        raise ValueError("自动训练要求启用采集，新增组合门槛须为 1 到 512 的整数。")
    return value


def _new():
    return {
        "schema_version": 1,
        "settings": dict(DEFAULTS),
        "active": "",
        "dataset": corpus.empty(),
        "versions": [],
    }


def _valid_id(version):
    return isinstance(version, str) and ID.fullmatch(version)


def _read(file, limit=16 * MIB):
    if not file.is_file() or not 1 <= file.stat().st_size <= limit:
        raise ValueError("学习记录为空或超过容量上限。")
    return read_json(file)


def _check_index(state):
    if (
        not isinstance(state, dict)
        or set(state) != set(_new())
        or state["schema_version"] != 1
        or not isinstance(state["versions"], list)
        or len(state["versions"]) > LIMIT
    ):
        raise ValueError("学习库索引无效。")
    _settings(state["settings"])
    seen = {""}
    for row in state["versions"]:
        if (
            not isinstance(row, dict)
            or set(row) - {"paired"} != {"id", "sha256", "created", "data"}
            or "paired" in row
            and (
                not isinstance(row["paired"], list)
                or not 1 <= len(row["paired"]) <= 16
                or any(not isinstance(d, str) or not samples.SHA.fullmatch(d) for d in row["paired"])
                or len(set(row["paired"])) != len(row["paired"])
            )
            or not _valid_id(row["id"])
            or row["id"] in seen
            or not isinstance(row["sha256"], str)
            or not samples.SHA.fullmatch(row["sha256"])
            or not row["sha256"].startswith(row["id"])
            or type(row["created"]) not in (int, float)
            or not 0 <= row["created"] < 1e12
        ):
            raise ValueError("学习版本编号或指纹无效。")
        rounds._check_manifest(state["dataset"], row["data"])
        seen.add(row["id"])
    if not isinstance(state["active"], str) or state["active"] not in seen:
        raise ValueError("启用的版本不存在。")
    return state


def _last(state):
    return state["versions"][-1]["data"] if state["versions"] else corpus.manifest(corpus.empty())


def _ready(state, train, check):
    old = _last(state)
    oldtrain = corpus.split(corpus.subset(state["dataset"], old))[0]
    pending = len(train.examples.keys() - oldtrain.examples.keys())
    fresh = rounds.fresh_ids(check, old["check"])
    independent = corpus.split({"train": {}, "check": {h: check.records[h] for h in fresh}})[1]
    measured = evaluation._policy(independent, {}, [], samples.coverage(train.records.values()))
    progress = insights.progress(train, independent, pending, measured, state["settings"])
    message = ""
    try:
        corpus.sufficient(train, check)
        if not pending:
            raise ValueError("还没有新的训练组合。重复导入或仅增加复测数据不会重复训练。")
        try:
            corpus.sufficient(train, independent)
        except ValueError as exc:
            raise ValueError("需要新的独立复测数据。" + str(exc)) from exc
        if any(row["missing"] for row in progress["policy"].values()):
            raise ValueError(
                "需要至少 4 张完整测过所有双组的独立复测图，其中至少 2 张有收益，且训练数据覆盖至少 1 张图的分组类型。"
            )
        if len(state["versions"]) >= LIMIT:
            raise ValueError("学习库已满，请另建学习目录。")
    except ValueError as exc:
        message = str(exc)
    return {
        "pending": pending,
        "fresh": independent.counts,
        "complete": measured["models"],
        "requirements": progress,
        "blocked": message,
        "automatic": bool(
            not message and state["settings"]["auto_train"] and pending >= state["settings"]["minimum"]
        ),
    }


def _position(versions, version):
    for i, entry in enumerate(versions):
        if entry["id"] == version:
            return i
    raise ValueError("未找到学习版本。")


def _automatic(dataset, data):
    """A new graph has a stable 1-in-4 chance to enter the test bank. Never use its outcome."""
    scope = samples.scope(data)
    touched = [p for p in corpus.PARTS if any(scope & samples.scope(d) for d in dataset[p].values())]
    if len(touched) > 1:
        raise ValueError("这份实验同时关联了训练与复测数据，不能自动分区。")
    if touched:
        return touched[0]
    return "check" if int(data["model"][:8], 16) % 4 == 0 else "train"


class Store:
    def __init__(self, root, binding=models.LEGACY):
        self.binding = binding
        self.spec = binding.spec
        self.root = native_path(root)
        local(self.root.parent, self.root.name, exists=False)
        self.index = local(self.root, "catalog.json", exists=False)

    def engine(self, supplied=None):
        if supplied is None:
            supplied = (
                runtime.Runtime.locate()
                if self.binding == models.LEGACY
                else runtime.Runtime.locate(self.binding)
            )
        return models.require_match(supplied, self.spec)

    def read(self):
        path = local(self.root, "catalog.json", exists=False)
        if not path.exists():
            return _new()
        state = _read(path, 64 * MIB)
        if not isinstance(state, dict):
            raise ValueError("学习资料格式无效。")  # noqa: TRY004 - invalid file contents
        corpus.split(state.get("dataset"))
        return _check_index(state)

    @contextmanager
    def _writer(self):
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        local(self.root.parent, self.root.name)
        try:
            lock = Lease(self.root)
        except ValueError as exc:
            raise Busy("学习库正在写入或训练中，请稍后再试。") from exc
        try:
            yield self.read()
        finally:
            lock.close()

    def _save(self, state):
        _check_index(state)
        atomic(local(self.root, "catalog.json", exists=False), state)

    def configure(self, value):
        with self._writer() as state:
            state["settings"] = dict(_settings(value))
            self._save(state)

    def add(self, additions):
        with self._writer() as state:
            dataset = state["dataset"]
            before = corpus.split(dataset)
            updated = {p: dict(dataset[p]) for p in corpus.PARTS}
            for part, data in additions:
                samples.validate(data)
                if part == "auto":
                    part = _automatic(updated, data)
                if part not in corpus.PARTS:
                    raise ValueError("请选择 train、check 或 auto 分区。")
                updated[part][canonical_digest(data)] = data
            after = corpus.split(updated)
            if updated != dataset:
                state["dataset"] = updated
                self._save(state)
            return {
                part: len(new.examples) - len(old.examples)
                for part, new, old in zip(corpus.PARTS, after, before, strict=True)
            }

    def _folder(self, version):
        if not _valid_id(version):
            raise ValueError("学习版本编号无效。")
        return local(self.root, "runs", version)

    def _load(self, state, version, *, replay=True):
        versions = state["versions"]
        i = _position(versions, version)
        folder = self._folder(version)
        report = _read(local(folder, "report.json"))
        if canonical_digest(report) != versions[i]["sha256"] or report["data"] != versions[i]["data"]:
            raise ValueError("学习报告内容与索引指纹不符。")
        if models.from_report(report) != self.spec:
            raise ValueError("学习版本来自其他底座。")
        if report["parent"]:
            index = _position(versions, report["parent"])
            if index >= i or (
                "parent_training" in report["training"]
                and versions[index]["data"]["train"] != report["training"]["parent_training"]
            ):
                raise ValueError("学习版本的父子关系无效。")
        if replay:
            rounds.verify(state["dataset"], report, versions[i - 1]["data"]["check"] if i else [])
            head.decode(local(folder, self.spec.artifact), report["adapter_sha256"], self.spec)
        return report

    def checked(self, version):
        return self._load(self.read(), version)

    def _history(self, state, version, report):
        stop = _position(state["versions"], version)

        def batches():
            for item in state["versions"][:stop]:
                yield item["id"], self._load(state, item["id"])["fresh"]
            yield version, report["fresh"]

        return insights.history(state["dataset"], report, batches())

    def review(self, version, scope="overall"):
        if version in ("case-1", "case-2"):
            from .benchmark import replay

            case = replay()
            reports = case["rounds"][: int(version[-1])]
            report = reports[-1]
            if scope == "history":
                groups = ((f"case-{i}", r["fresh"]) for i, r in enumerate(reports, 1))
                return {"version": version, **insights.history(case["observations"], report, groups)}
            return {"version": version, **insights.replay(case["observations"], report, scope)}
        state = self.read()
        report = self._load(state, version)
        if scope == "history":
            return {"version": version, **self._history(state, version, report)}
        return {"version": version, **insights.replay(state["dataset"], report, scope)}

    def retest(self, version, *, engine=None, progress=lambda phase, i, n: None, cancel=None):
        """Re-run every frozen evaluation prompt in the local native engine. Never mutate or activate."""
        with self._writer() as state:
            progress("verify", 0, 1)
            runtime.interrupted(cancel)
            report = self._load(state, version)
            snapshot = corpus.subset(state["dataset"], report["data"])
            _, check = corpus.split(snapshot)
            engine = self.engine(engine)
            if engine.verify(cancel) != report["engine_sha256"]:
                raise ValueError("当前引擎与验收时不同。请保留原引擎或在新学习库中重新训练。")
            arms = {"base": None}
            if report["parent"]:
                self._load(state, report["parent"])
                arms["previous"] = local(self._folder(report["parent"]), self.spec.artifact)
            arms["candidate"] = local(self._folder(version), self.spec.artifact)
            measured = evaluation.measure(engine, check, arms, progress, cancel)
            runtime.interrupted(cancel)
            progress("verify", 0, 1)
            if engine.verify(cancel) != report["engine_sha256"]:
                raise ValueError("复测期间推理引擎已变化。")
            self._load(state, version)
            if report["parent"]:
                self._load(state, report["parent"])
            index = _position(state["versions"], version)
            previous = state["versions"][index - 1]["data"]["check"] if index else []
            repeated = rounds.receipt(
                snapshot,
                spec=self.spec,
                parent=report["parent"],
                measured=measured,
                adapter_sha=report["adapter_sha256"],
                signature=report["engine_sha256"],
                training=report["training"],
                previous_checks=previous,
            )
            error = {}
            for arm in arms:
                pairs = [(r[arm], report["scores"][key][arm]) for key, r in measured.items()]
                reordered = 0
                for k, entries in check.by_graph.items():
                    default = samples.control(check.records[k])
                    if not default or default not in entries:
                        continue
                    order = [
                        evaluation.pick(default, {pair: scores[e][arm] for pair, e in entries.items()})
                        for scores in (report["scores"], measured)
                    ]
                    reordered += int(order[0] != order[1])
                error[arm] = {
                    "flips": sum((a >= 0) != (b >= 0) for a, b in pairs),
                    "first_pair_changes": reordered,
                    "max_logit_error": max(abs(a - b) for a, b in pairs),
                }

            def choices(record):
                return [record["evaluation"][p]["first_pair"] for p in ("overall", "fresh")]

            reproduced = (
                choices(repeated) == choices(report)
                and all(
                    repeated["evaluation"][part]["passed"] == report["evaluation"][part]["passed"]
                    for part in ("overall", "fresh")
                )
                and repeated["evaluation"]["passed"] == report["evaluation"]["passed"]
                and not any(value["flips"] or value["first_pair_changes"] for value in error.values())
            )
            return {
                "version": version,
                "reproduced": reproduced,
                "scores": error,
                "evaluation": repeated["evaluation"],
            }

    def _eligible(self, state, version):
        report = self._load(state, version)
        if not report["evaluation"]["passed"] or not report["evaluation"]["fresh"]:
            raise ValueError("当前适配器未通过独立验收。")
        return report

    def _release(self, state, version):
        from .challenge import registered

        report = self._eligible(state, version)
        row = state["versions"][_position(state["versions"], version)]
        if any(not batch["passed"] for batch in registered(self, row, report)):
            raise HistoryRejected("该候选已登记的配对实编有退步，保留原版本。")
        return report

    def _current(self, state):
        version = state["active"]
        if not version:
            return None
        report = self._release(state, version)
        return version, local(self._folder(version), self.spec.artifact), report["adapter_sha256"]

    def current(self):
        return self._current(self.read())

    def switch(self, version, *, protect_history=False, paired=None):
        if type(protect_history) is not bool or (protect_history and not version):
            raise ValueError("历史保护只能在启用版本时使用布尔值。")
        with self._writer() as state:
            if version != "":
                if not _valid_id(version):
                    raise ValueError("请选择通过验收的版本。")
                report = self._release(state, version)
                if paired is not None:
                    from .challenge import evaluate

                    if not state["active"] or report["parent"] != state["active"]:
                        raise HistoryRejected("配对实编须与当前启用的直接父版本比较。")
                    gate = evaluate(self, version, *paired)
                    if not gate["passed"]:
                        raise HistoryRejected("配对实编未通过。" + "".join(gate["reasons"]))
                if protect_history:
                    if report["parent"] != state["active"] or (
                        not report["parent"] and _position(state["versions"], version)
                    ):
                        raise HistoryRejected("当前版本与候选的上一启用版不匹配，无法保护旧批次。")
                    lost = self._history(state, version, report)["regressed"]
                    if lost:
                        names = "、".join(map(str, lost))
                        raise HistoryRejected(f"第 {names} 批的首次命中数下降，已保留原版本。")
            state["active"] = version
            self._save(state)

    def status(self):
        from .challenge import registered

        state = self.read()
        rows = []
        errors = []
        for i, row in enumerate(reversed(state["versions"])):
            try:
                report = self._load(state, row["id"], replay=state["active"] == row["id"])
                paired = registered(self, row, report)
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                errors.append(row["id"])
                continue
            rows.append(
                {
                    "id": row["id"],
                    "round": len(state["versions"]) - i,
                    "created": row["created"],
                    "parent": report["parent"],
                    "adapter_sha256": report["adapter_sha256"],
                    "evaluation": report["evaluation"],
                    "paired": paired,
                }
            )
        train, check = corpus.split(state["dataset"])
        return {
            "model": self.binding.public(),
            "active": state["active"],
            "settings": state["settings"],
            "versions": rows,
            "unreadable": errors,
            "train": train.counts,
            "check": check.counts,
            **_ready(state, train, check),
        }

    def _publish(self, state, report, path):
        if report["parent"] != state["active"] or report["data"] != corpus.manifest(state["dataset"]):
            raise ValueError("训练期间学习库发生变化。")
        verified = rounds.verify(state["dataset"], report, _last(state)["check"])
        if not verified["fresh"]:
            raise ValueError("缺少足量的新独立复测记录。")
        digest = canonical_digest(report)
        version = digest[:24]
        destination = local(self.root, "runs", version, exists=False)
        if not destination.exists():
            with directory(destination) as stage:
                head.decode(path, report["adapter_sha256"], self.spec)
                artifact = stage / self.spec.artifact
                artifact.write_bytes(path.read_bytes())
                head.decode(artifact, report["adapter_sha256"], self.spec)
                atomic(stage / "report.json", report)
        state["versions"].append(
            {"id": version, "sha256": digest, "created": now(), "data": report["data"]}
        )
        self._load(state, version)
        self._save(state)
        return version

    def train(self, *, engine=None, progress=lambda phase, i, n: None, cancel=None, objective="auto"):
        if objective not in ("auto", "binary"):
            raise ValueError("训练目标仅支持 auto 或 binary。")
        with self._writer() as state:
            eligibility = _ready(state, *corpus.split(state["dataset"]))
            if eligibility["blocked"]:
                raise ValueError(eligibility["blocked"])
            runtime.interrupted(cancel)
            previous = self._current(state)
            parent_training = (
                self._load(state, previous[0], replay=False)["data"]["train"] if previous else None
            )
            engine = self.engine(engine)
            space(self.root, 64 * MIB)
            cache = local(self.root, "cache", exists=False)
            with tempfile.TemporaryDirectory(prefix=".fit-", dir=self.root) as work:
                report = rounds.train_round(
                    state["dataset"],
                    cache,
                    work,
                    engine,
                    progress=progress,
                    cancel=cancel,
                    previous=previous,
                    previous_checks=_last(state)["check"],
                    objective=objective,
                    parent_training=parent_training,
                )
                runtime.interrupted(cancel)
                progress("publish", 0, 1)
                return self._publish(state, report, Path(work) / self.spec.artifact)
