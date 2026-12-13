"""Compare first-build choices on identical, unseen SDK prefixes before switching versions."""

import math
from pathlib import Path

from ..json_input import canonical_digest
from ..studio.files import atomic, local
from ..study import validate_study
from . import guide, models, samples
from .store import _position, _read


def extract(path):
    study = validate_study(_read(local(path, "study.json")))
    study.pop("artifact_sha256", None)
    for trial in study["trials"]:
        trial.pop("elapsed_ms")
    final = study["trials"].pop()
    advice = study.pop("guidance", None)
    return study, final, advice


def collect_run(folder, report):
    folder = Path(folder)
    plan = _read(local(folder, "plan.json"))
    result = _read(local(folder, "result.json"))
    version = canonical_digest(report)[:24]
    if (
        plan != result["plan"]
        or plan["version"] != version
        or plan["adapter_sha256"] != report["adapter_sha256"]
        or models.Model.parse(plan["model"]) != models.from_report(report)
        or type(plan["first_seed"]) is not int
        or plan["first_seed"] < 0
        or type(plan["count"]) is not int
        or not 1 <= plan["count"] <= 256
        or not isinstance(result["rows"], list)
        or len(result["rows"]) != plan["count"]
    ):
        raise ValueError("实编计划与适配器、底座或样本数不一致。")
    prefix = []
    rows = []
    for offset, summary in enumerate(result["rows"]):
        seed = plan["first_seed"] + offset
        run = local(folder, f"probe-{seed:04d}")
        control, before, blank = extract(local(run, "search"))
        guided, after, advice = extract(local(run, "guided"))
        if (
            summary != _read(local(run, "comparison.json"))
            or summary["seed"] != seed
            or canonical_digest(control) != canonical_digest(guided)
            or blank is not None
            or not advice
            or advice.get("version") != version
            or advice.get("model", models.DEFAULT.record()) != models.from_report(report).record()
        ):
            raise ValueError(f"第 {seed} 张图的实编前缀、版本或对照不一致。")
        prefix.append({"seed": seed, "prefix": control, "sensitivity": before})
        advice.pop("model", None)
        rows.append({"seed": seed, "scores": advice, "pair": after, "seconds": summary["seconds"]})
    return prefix, rows


def _complete(prefix, trial, advice=None):
    raw = {**prefix, "trials": [dict(t, elapsed_ms=0) for t in [*prefix["trials"], trial]]}
    if advice:
        raw["guidance"] = advice
    study = validate_study(raw)
    if (
        study["strategy"] != "sensitivity"
        or len(study["trials"]) != study["budget"]
        or study["budget"] != len(study["groups"]) + 2
        or study.get("confirmation")
        or any("error" in t for t in study["trials"])
    ):
        raise ValueError("实编对照需要完整的 PTQ、每个单组和恰好一次双组测量。")
    return study


def _score(data, chosen):
    item = next((e for e in samples.pairs(data) if list(e.pair) == chosen), None)
    if not item or item.label is None:
        raise ValueError("缺少选中双组的实际测量。")
    trials = data["trials"]
    best = min(samples._error(trials[0], t) for t in trials)
    return {"pair": chosen, "hit": int(item.label), "best_relative": best, "gain": item.gain}


def replay(shared, rows, report, dataset):
    """No counters from result.json are used for acceptance."""
    spec = models.from_report(report)
    version = canonical_digest(report)[:24]
    if not report["evaluation"]["passed"] or not shared:
        raise ValueError("只能比较已通过独立验收的版本。")
    known = {h for p in dataset.values() for d in p.values() for h in samples.scope(d)}
    prompts = {e.key for p in dataset.values() for d in p.values() for e in samples.pairs(d)}
    seen = set()
    items = []
    for meta, row in zip(shared, rows, strict=True):
        seed = meta["seed"]
        advice = dict(row["scores"])
        if spec != models.DEFAULT:
            advice["model"] = spec.record()
        if seed in seen or row["seed"] != seed or advice.get("version") != version:
            raise ValueError("实编图编号重复、乱序或学习版本不一致。")
        seen.add(seed)
        control = _complete(meta["prefix"], meta["sensitivity"])
        guided = _complete(meta["prefix"], row["pair"], advice)
        before, after = samples.observation(control), samples.observation(guided)
        scope = samples.scope(before)
        if known & scope or any(e.key in prompts for e in samples.pairs(before)):
            raise ValueError("实编图或提示与已知数据重叠，无法作为独立对照。")
        known.update(scope)
        actual = guide.outcome(guided)
        if (
            tuple(actual["default"]) != samples.control(before)
            or actual["default"] != meta["sensitivity"]["groups"]
            or len(row["seconds"]) != 2
            or not all(type(t) in (int, float) and 0 < t < 1e6 for t in row["seconds"])
        ):
            raise ValueError("初始双组、对照顺序或计时不一致。")
        items.append(
            {
                "seed": seed,
                "budget": guided["budget"],
                "model_sha256": guided["model_sha256"],
                "control": _score(before, actual["default"]),
                "guided": _score(after, actual["chosen"]),
                "seconds": row["seconds"],
            }
        )
    return items


def summarize(items, arm):
    return {
        "hits": sum(row[arm]["hit"] for row in items),
        "mean_best_relative": math.fsum(row[arm]["best_relative"] for row in items) / len(items),
        "seconds": round(math.fsum(row["seconds"][int(arm == "guided")] for row in items), 3),
    }


def changes(items):
    improved = lost = better = worse = 0
    for row in items:
        a, b = row["control"], row["guided"]
        improved += int(b["hit"] > a["hit"])
        lost += int(b["hit"] < a["hit"])
        better += int(b["best_relative"] < a["best_relative"])
        worse += int(b["best_relative"] > a["best_relative"])
    return {
        "gained": improved,
        "lost": lost,
        "better": better,
        "worse": worse,
        "equal": len(items) - better - worse,
    }


def compare(before, after):
    if not before or len(before) != len(after):
        raise ValueError("缺少完整的同图双版本对照。")
    merged = []
    for left, right in zip(before, after, strict=True):
        if any(left[k] != right[k] for k in ("seed", "model_sha256", "budget", "control")):
            raise ValueError("不能比较不同图、预算或起点的版本。")
        merged.append(
            {
                **left,
                "control": dict(left["guided"]),
                "guided": dict(right["guided"]),
                "seconds": [left["seconds"][1], right["seconds"][1]],
            }
        )
    return _verdict(merged)


def _verdict(merged):
    old = summarize(merged, "control")
    new = summarize(merged, "guided")
    reasons = []
    if len(merged) < 4:
        reasons.append("至少需要 4 个配对实编图。")
    if new["hits"] < old["hits"]:
        reasons.append("首个双组的命中数低于上一版。")
    if new["mean_best_relative"] > old["mean_best_relative"] + 1e-12:
        reasons.append("预算内最佳相对误差的均值高于上一版。")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "previous": old,
        "candidate": new,
        **changes(merged),
        "rows": merged,
    }


def _bound(doc, report):
    """A compact receipt carries only measurements and digests. Rebuild every aggregate."""
    if (
        not isinstance(doc, dict)
        or doc.get("kind") != "rknn-bridge.paired-upgrade"
        or doc.get("schema_version") != 1
        or doc.get("version") != canonical_digest(report)[:24]
        or not report["parent"]
        or doc.get("parent") != report["parent"]
        or not isinstance(doc.get("prefix_sha256"), str)
        or not samples.SHA.fullmatch(doc["prefix_sha256"])
        or not isinstance(doc.get("rows"), list)
        or not 1 <= len(doc["rows"]) <= 256
    ):
        raise ValueError("实编回执与本机候选不匹配。")
    seen = set()
    for item in doc["rows"]:
        if (
            not isinstance(item, dict)
            or set(item) != {"seed", "model_sha256", "budget", "control", "guided", "seconds"}
            or type(item["seed"]) is not int
            or item["seed"] < 0
            or not isinstance(item["model_sha256"], str)
            or not samples.SHA.fullmatch(item["model_sha256"])
            or item["model_sha256"] in seen
            or type(item["budget"]) is not int
            or item["budget"] < 5
            or not isinstance(item["seconds"], list)
            or len(item["seconds"]) != 2
            or any(type(s) not in (int, float) or not 0 < s < 1e6 for s in item["seconds"])
        ):
            raise ValueError("实编回执中有重复图、无效预算或时长。")
        seen.add(item["model_sha256"])
        for arm in ("control", "guided"):
            row = item[arm]
            if (
                not isinstance(row, dict)
                or set(row) != {"pair", "best_relative", "gain", "hit"}
                or type(row["hit"]) is not int
                or row["hit"] not in (0, 1)
                or not isinstance(row["pair"], list)
                or len(row["pair"]) != 2
                or any(type(i) is not int for i in row["pair"])
                or not 0 <= row["pair"][0] < row["pair"][1] < item["budget"] - 2
                or type(row["best_relative"]) not in (int, float)
                or not 0 <= row["best_relative"] <= 1
                or type(row["gain"]) not in (int, float)
                or not math.isfinite(row["gain"])
                or row["gain"] > 1
                or abs(row["gain"] - samples.GAIN) > 1e-12
                and (row["gain"] >= samples.GAIN) != bool(row["hit"])
            ):
                raise ValueError("实编回执中存在无效的首选或测量。")
    header = {k: doc[k] for k in ("kind", "schema_version", "version", "parent", "prefix_sha256")}
    value = _verdict(doc["rows"])
    if canonical_digest({**header, **value}) != canonical_digest(doc):
        raise ValueError("实编结论与逐图记录不符。")
    return {
        **header,
        **{k: v for k, v in value.items() if k != "rows"},
        "count": len(seen),
        "lost_seeds": [i["seed"] for i in doc["rows"] if i["control"]["hit"] > i["guided"]["hit"]],
    }


def registered(store, row, report):
    batches = []
    seen = set()
    for digest in row.get("paired", []):
        doc = _read(local(store._folder(row["id"]), "paired-" + digest + ".json"))
        if canonical_digest(doc) != digest:
            raise ValueError("实编回执指纹不匹配。")
        batches.append(_bound(doc, report))
        graphs = {i["model_sha256"] for i in doc["rows"]}
        if graphs & seen:
            raise ValueError("多个实编批次有重复的图。")
        seen.update(graphs)
    return batches


def record(store, version, previous_dir, candidate_dir):
    """Opt-in, append-only gate on this candidate. An active deployment is never modified."""
    with store._writer() as state:
        if state["active"] == version:
            raise ValueError("请先回到父版本，再为候选登记配对实编。")
        doc = evaluate(store, version, previous_dir, candidate_dir)
        report = store._eligible(state, version)
        _bound(doc, report)
        row = state["versions"][_position(state["versions"], version)]
        digest = canonical_digest(doc)
        entries = row.setdefault("paired", [])
        if digest not in entries:
            if len(entries) >= 16:
                raise ValueError("每个候选最多保留 16 批独立实编回执。")
            path = local(store._folder(version), "paired-" + digest + ".json", exists=False)
            if not path.exists():
                atomic(path, doc)
            entries.append(digest)
            registered(store, row, report)
            store._save(state)
        else:
            registered(store, row, report)
        return doc


def evaluate(store, version, previous_dir, candidate_dir):
    state = store.read()
    candidate = store._eligible(state, version)
    previous = candidate["parent"]
    if not previous:
        raise ValueError("该候选没有可供实编对比的上一启用版。")
    parent = store._eligible(state, previous)
    first, a = collect_run(previous_dir, parent)
    second, b = collect_run(candidate_dir, candidate)
    if canonical_digest(first) != canonical_digest(second):
        raise ValueError("两个版本必须使用相同的图、输入、前缀、敏感度对照及预算。")
    dataset = state["dataset"]
    return {
        "kind": "rknn-bridge.paired-upgrade",
        "schema_version": 1,
        "version": version,
        "parent": previous,
        "prefix_sha256": canonical_digest(first),
        **compare(replay(first, a, parent, dataset), replay(second, b, candidate, dataset)),
    }
