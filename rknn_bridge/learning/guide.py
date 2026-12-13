"""A one-shot, local host advisory for an isolated SDK. Only the first pair can change."""

from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread

from ..json_input import canonical_digest, read_json
from ..search import next_groups
from ..studio.files import ID, MIB, atomic, local
from ..study import _groups, _trials, validate_limits
from . import evaluation, models, runtime, samples
from .pool import Pool
from .store import Busy, Store

FALLBACK = {
    "no_choice": "可尝试的组合或编译预算不足",
    "unsupported": "不支持当前芯片、工具链或策略",
    "incomplete": "缺少有效的 PTQ 或单组测量",
    "unseen": "有分支组合的算子类型或组大小未出现在当前版本的训练记录中",
    "timeout": "未及时收到本机回答",
    "unavailable": "本机推理引擎或适配器不可用",
    "busy": "学习库正在训练或写入",
    "invalid": "请求、模型指纹或返回值校验失败",
}


def _fallback(reason):
    return {"status": "fallback", "reason": reason}


def _inputs(request):
    groups = _groups(request["groups"])
    n = len(groups)
    if not 3 <= n <= samples.MAX_GROUPS:
        return None
    trials = _trials(request["trials"], n, n + 1)
    if [t["groups"] for t in trials] != [[], *([i] for i in range(n))] or any("error" in t for t in trials):
        return None
    limits = request["limits"]
    validate_limits(limits, trials[0]["rmse"])
    default = next_groups(n, trials, limits)
    if not default or len(default) != 2:
        return None
    examples = samples.predict_inputs(groups, trials)
    if len(examples) < 2 or tuple(default) not in {e.pair for e in examples}:
        return None
    digest = canonical_digest([default, [[e.pair, e.key] for e in examples]])
    return tuple(default), examples, digest


def _record(version, digest, default, scores, spec=models.DEFAULT):
    chosen = evaluation.pick(default, scores)
    return {
        "status": "used",
        **({} if spec == models.DEFAULT else {"model": spec.record()}),
        "version": version,
        "input_sha256": digest,
        "default": list(default),
        "chosen": list(chosen),
        "scores": [{"pair": list(pair), "logit": z} for pair, z in sorted(scores.items())],
    }


def suggest(store, request, *, cancel=None, engine=None, pool=None):
    features = _inputs(request)
    if not features:
        return _fallback("incomplete")
    default, examples, digest = features
    try:
        with store._writer() as state:
            current = store._current(state)
            if not current:
                return _fallback("unavailable")
            version, adapter, sha = current
            report = store._load(state, version, replay=False)
            known = samples.coverage(state["dataset"]["train"][h] for h in report["data"]["train"])
            groups = [samples._kind(g) for g in request["groups"]]
            if any(samples.pattern(groups, e.pair) not in known for e in examples):
                return _fallback("unseen")
            signature = report["engine_sha256"]
            engine = store.engine(engine)
            with (pool or Pool(0)).use(engine, adapter, sha, signature, cancel) as client:
                scores = {e.pair: client.logit(e.prompt) for e in examples}
    except Busy:
        return _fallback("busy")
    return _record(version, digest, default, scores, store.spec)


def prefix(study):
    n = len(study["groups"])
    return {"groups": study["groups"], "trials": study["trials"][: n + 1], "limits": study["limits"]}


def checked(study, report):
    """Replay the advice against the prefix. Never trust a claimed choice, success or benefit."""
    if (
        isinstance(report, dict)
        and isinstance(report.get("reason"), str)
        and report["reason"] in FALLBACK
        and report == _fallback(report["reason"])
    ):
        return report
    error = ValueError("学习建议与实验的单组测量、选择或实际编译次序不符。")
    if (
        study["target"] != samples.TARGET
        or study["sdk_version"] != samples.SDK_VERSION
        or study["strategy"] != "sensitivity"
        or not isinstance(report, dict)
        or not isinstance(report.get("version"), str)
        or not ID.fullmatch(report["version"])
        or not isinstance(report.get("scores"), list)
    ):
        raise error
    source = _inputs(prefix(study))
    n = len(study["groups"])
    if not source or len(study["trials"]) < n + 2:
        raise error
    default, examples, digest = source
    scores = {}
    if len(examples) != len(report["scores"]):
        raise error
    for example, item in zip(examples, report["scores"], strict=True):
        if (
            not isinstance(item, dict)
            or type(item.get("logit")) not in (int, float)
            or not -150 <= item["logit"] <= 150
        ):
            raise error
        scores[example.pair] = item["logit"]
    spec = models.Model.parse(report["model"]) if "model" in report else models.DEFAULT
    expected = _record(report["version"], digest, default, scores, spec)
    if (
        canonical_digest(expected) != canonical_digest(report)
        or study["trials"][n + 1]["groups"] != expected["chosen"]
    ):
        raise error
    return expected


def outcome(study):
    """Join the prediction to the next measured trial, not to the final recommendation."""
    report = checked(study, study["guidance"])
    if report["status"] == "fallback":
        return {**report, "message": FALLBACK[report["reason"]]}
    trial = study["trials"][len(study["groups"]) + 1]
    result = {**report, "trial": trial["id"], "gain": None, "benefit": None}
    if "error" not in trial:
        row = next(e for e in samples.pairs(samples.observation(study)) if list(e.pair) == report["chosen"])
        result.update(gain=row.gain, benefit=row.label)
    return result


def _respond(folder, store, cancel, pool):
    request = folder / "in" / "prefix.json"
    while not cancel.wait(0.07):
        if not request.exists():
            continue
        try:
            source = local(folder, "in", "prefix.json")
            if not source.is_file() or source.stat().st_size > MIB:
                raise ValueError()
            reply = suggest(store, read_json(source), cancel=cancel, pool=pool)
        except runtime.Cancelled:
            return
        except (FileNotFoundError, OSError, RuntimeError):
            reply = _fallback("unavailable")
        except Exception:  # noqa: BLE001 - the compiler must still receive a safe fallback
            # The optional host process must not fail a valid compiler job or expose private paths.
            reply = _fallback("invalid")
        if not cancel.is_set():
            try:
                atomic(local(folder, "out", "reply.json", exists=False), reply)
            except (OSError, ValueError):
                # The SDK has a bounded timeout if its host mailbox goes away.
                return
        return


@contextmanager
def listen(root, temp, pool=None):
    """Keep inference in the supervising process, including when a Studio worker is cancelled."""
    if not root:
        yield None
        return
    try:
        from .registry import Registry

        store = root if isinstance(root, Store) else Registry(root).store()
        enabled = store.index.is_file() and bool(store.read()["active"])
    except (OSError, ValueError, KeyError, TypeError):
        enabled = False
    if not enabled:
        yield None
        return
    folder = Path(temp) / "priority"
    folder.mkdir(mode=0o700)
    for name in ("in", "out"):
        (folder / name).mkdir()
    cancel = Event()
    thread = Thread(
        target=_respond, args=(folder, store, cancel, pool), name="rknn-local-priority", daemon=True
    )
    thread.start()
    try:
        yield folder
    finally:
        cancel.set()
        thread.join()


def activated(plan, spec, folder):
    return (
        folder is not None
        and plan["target"] == samples.TARGET
        and plan["version"] == samples.SDK_VERSION
        and spec["strategy"] == "sensitivity"
        and spec["attempts"] >= 5
        and (spec["limits"].get("fp16_groups") is None or spec["limits"]["fp16_groups"] >= 2)
    )


def finish(folder, raw):
    reason = raw.get("priority", "no_choice")
    if reason != "answered":
        return _fallback(reason if reason in FALLBACK else "invalid")
    return read_json(local(folder, "out", "reply.json"))
