"""Validate path-free tuning results and replay decisions without Docker."""

import re
import sys
from math import comb

from .search import MAX_BUDGET, MAX_GROUPS, STRATEGIES, next_groups, rank, violations


KIND = "rknn-bridge.tune"
MAX_SAFE_INTEGER = 2**53 - 1


def _require(condition, message="实验记录不完整或字段无效。"):
    if not condition:
        raise ValueError(message)


def _uint(value, low=0, high=MAX_SAFE_INTEGER):
    return type(value) is int and low <= value <= high


def _label(value):
    return isinstance(value, str) and 0 < len(value) <= 512 and value.isprintable() and value.strip()


def _errors(values, outputs=None):
    _require(isinstance(values, dict) and 1 <= len(values) <= 128)
    if outputs is not None:
        _require(values.keys() == outputs.keys(), "各试验的输出名不一致。")
    for name, value in values.items():
        _require(_label(name) and type(value) in (int, float) and 0 <= value <= sys.float_info.max,
                 "请检查输出名和非负、有限的 RMSE。")


def validate_limits(limits, outputs):
    _require(isinstance(limits, dict) and not limits.keys() - {"rmse", "bytes", "fp16_groups"})
    _errors(limits.get("rmse"))
    _require(limits["rmse"].keys() <= outputs.keys(), "RMSE 约束引用了不存在的输出。")
    _require(limits.get("bytes") is None or _uint(limits["bytes"], 1), "模型字节数上限须为正整数。")
    _require(limits.get("fp16_groups") is None or _uint(limits["fp16_groups"], 0, MAX_GROUPS),
             f"FP16 分支数上限须为 0 到 {MAX_GROUPS} 之间的整数。")


def _sha256(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def _groups(data):
    _require(isinstance(data, list) and 1 <= len(data) <= MAX_GROUPS)
    layers, groups = set(), []
    for group in data:
        _require(isinstance(group, dict) and _label(group.get("name")))
        names = group.get("layers")
        _require(isinstance(names, list) and names and all(_label(n) for n in names))
        _require(not layers.intersection(names) and len(names) == len(set(names)), "候选分组存在重复层。")
        layers.update(names)
        groups.append({"name": group["name"], "layers": names})
    return groups


def _trials(data, count, attempts):
    _require(isinstance(data, list) and 1 <= len(data) <= attempts)
    trials, seen = [], set()
    for i, row in enumerate(data):
        _require(isinstance(row, dict) and row.get("id") == f"T{i:02d}")
        indices = row.get("groups")
        _require(isinstance(indices, list) and all(_uint(j, 0, count - 1) for j in indices)
                 and sorted(set(indices)) == indices and bool(i) == bool(indices)
                 and tuple(indices) not in seen, "试验分组重复或越界，第一项须为 PTQ 基线。")
        seen.add(tuple(indices))
        _require(_uint(row.get("elapsed_ms")))
        trial = {"id": row["id"], "groups": indices, "elapsed_ms": row["elapsed_ms"]}
        if "error" in row:
            _require(i and row["error"] in ("ValueError", "RuntimeError") and "rmse" not in row
                     and "bytes" not in row)
            trial["error"] = row["error"]
        else:
            _errors(row.get("rmse"), trials[0]["rmse"] if trials else None)
            _require(_uint(row.get("bytes"), 1))
            trial.update(bytes=row["bytes"], rmse=row["rmse"])
        trials.append(trial)
    return trials


def validate_study(data):
    """Keep only known measurements. Never accept a supplied ranking or verdict."""
    _require(isinstance(data, dict) and data.get("kind") == KIND and _uint(data.get("schema_version"), 1, 1),
             "请导入 tune 生成的 study.json。")
    _require(_uint(data.get("budget"), 2, MAX_BUDGET) and _sha256(data.get("model_sha256")))
    _require(_label(data.get("target")) and _label(data.get("sdk_version")))
    strategy = data.get("strategy", "greedy")
    _require(strategy in STRATEGIES, "不支持的实验搜索策略。")
    _require(data.get("resize") is True or data.get("resize") is False)
    splits = data.get("splits")
    _require(isinstance(splits, dict) and {"calibration", "validation"} <= splits.keys()
             <= {"calibration", "validation", "holdout"})
    clean_splits = {}
    for name, split in splits.items():
        _require(isinstance(split, dict) and _uint(split.get("rows"), 1) and _sha256(split.get("sha256")))
        clean_splits[name] = {"rows": split["rows"], "sha256": split["sha256"]}
    groups = _groups(data.get("groups"))
    trials = _trials(data.get("trials"), len(groups), data["budget"] - int("holdout" in splits))
    outputs = trials[0]["rmse"]
    limits = data.get("limits")
    validate_limits(limits, outputs)
    if limits.get("fp16_groups") is not None:
        _require(all(len(t["groups"]) <= limits["fp16_groups"] for t in trials),
                 "试验中的分组数超过原始搜索约束。")
    original = rank(trials, limits)
    check = data.get("confirmation")
    if "holdout" in splits and original["selected"]:
        _require(isinstance(check, dict) and check.get("id") == original["selected"]
                 and _uint(check.get("bytes"), 1), "未找到入选方案的独立复核记录。")
        for field in ("validation", "holdout"):
            _errors(check.get(field), outputs)
        fields = ("id", "bytes", "validation", "holdout")
        if "classification" in check or "max_new_errors" in data:
            from .classification import summarize
            raw = check.get("classification")
            _require(_uint(data.get("max_new_errors")) and isinstance(raw, dict)
                     and set(raw) == {"output", "classes", "truth", "reference", "candidate"})
            stats = summarize(raw, clean_splits["holdout"]["rows"], False)
            _require(stats["output"] in outputs)
            fields += ("classification",)
        check = {k: check[k] for k in fields}
    else:
        _require(check is None, "独立复核与本次实验不匹配。")
    fields = ("schema_version", "kind", "target", "sdk_version", "resize", "model_sha256", "budget")
    if "max_new_errors" in data:
        _require("holdout" in splits and _uint(data["max_new_errors"]))
        fields += ("max_new_errors",)
    if "artifact_sha256" in data:
        _require(_sha256(data["artifact_sha256"]), "RKNN 文件指纹格式无效。")
        fields += ("artifact_sha256",)
    if "patch_sha256" in data:
        _require(_sha256(data["patch_sha256"]), "补丁指纹格式无效。")
        fields += ("patch_sha256",)
    if "learning_inputs" in data:
        inputs = data["learning_inputs"]
        rows = clean_splits["validation"]["rows"]
        _require(isinstance(inputs, list) and rows < len(inputs) <= min(8192, rows + clean_splits["calibration"]["rows"])
                 and all(_sha256(key) for key in inputs) and inputs == sorted(set(inputs)),
                 "校准及验证输入的逐行指纹无效。")
        fields += ("learning_inputs",)
    result = {**{k: data[k] for k in fields}, "trials": trials, "groups": groups,
              "splits": clean_splits, "limits": limits, "confirmation": check, "strategy": strategy}
    if "guidance" in data:
        from .learning.guide import checked
        result["guidance"] = checked(result, data["guidance"])
    return result


def decide(study, limits=None):
    """Changing constraints is exploratory. A holdout must never pick a new winner."""
    limits = study["limits"] if limits is None else limits
    trials = study["trials"]
    validate_limits(limits, trials[0]["rmse"])
    result = rank(trials, limits)
    selected = result["selected"]
    preview = limits != study["limits"]
    checks = {}
    n = len(study["groups"])
    cap = study["limits"].get("fp16_groups")
    total = sum(comb(n, i) for i in range(min(n, cap if cap is not None else n) + 1))
    successes = sum("error" not in row for row in trials)
    coverage = {"attempted": len(trials), "failed": len(trials) - successes,
                "exhaustive": total == successes, "search_space": str(total)}
    status = "no_match"
    if selected:
        status = "preview" if preview else "validation_only"
        if not preview and study["confirmation"]:
            trial = next(t for t in trials if t["id"] == selected)
            confirm = study["confirmation"]
            for field in ("validation", "holdout"):
                rerun = dict(trial, bytes=confirm["bytes"], rmse=confirm[field])
                checks[field] = violations(rerun, limits)
            if "max_new_errors" in study:
                from .classification import new_errors
                raw = confirm["classification"]
                actual = new_errors(raw)["count"]
                if actual > study["max_new_errors"]:
                    checks["holdout"].append({"metric": "new_errors", "output": raw["output"],
                                               "actual": actual, "limit": study["max_new_errors"]})
            status = "rejected" if any(checks.values()) else "confirmed"
    return {**result, "status": status, "limits": limits, "preview": preview, "recheck": checks,
            "coverage": coverage,
            "recommended": selected if status in ("confirmed", "validation_only") else None}


def verify_model(study, decision, path):
    """Check a caller-supplied artifact. Never open a path from the study JSON."""
    from .fingerprints import file_digest

    if decision["recommended"] is None:
        raise ValueError("仅能校验原条件下生成的推荐模型，预览或复核失败的方案没有可验收产物。")
    if not study.get("artifact_sha256"):
        raise ValueError("缺少推荐模型的 SHA-256。")
    record = study["confirmation"] or next(
        t for t in study["trials"] if t["id"] == decision["recommended"])
    digest, size = file_digest(path), path.stat().st_size
    return {"passed": digest == study["artifact_sha256"] and size == record["bytes"],
            "bytes": size, "expected_bytes": record["bytes"], "sha256": digest,
            "expected_sha256": study["artifact_sha256"]}


def replay_strategy(study, strategy, attempts=None):
    """Replay a policy without letting it see future trials or holdout data.

    Require exhaustive, successful measurements. An unrecorded candidate
    cannot be treated as invalid simply because a policy did not try it.
    Trial IDs in the trace refer to the original measurement table.
    """
    trials = study["trials"]
    n, limits = len(study["groups"]), study["limits"]
    if not decide(study)["coverage"]["exhaustive"]:
        raise ValueError("回放策略需要原始分组范围内全部组合的成功测量，不能用缺失数据推断效果。")
    count = len(trials) if attempts is None else attempts
    if not _uint(count, 1, len(trials)):
        raise ValueError("回放次数超出原始实验范围。")
    by_groups = {tuple(t["groups"]): t for t in trials}
    seen, order = [], []
    for i in range(count):
        groups = next_groups(n, seen, limits, strategy=strategy)
        row = by_groups[tuple(groups)]
        order.append(row["id"])
        # The tie-breaker uses attempt order, which can differ from the
        # original experiment's order. Keep original IDs only for reporting.
        seen.append(dict(row, id=f"T{i:02d}"))
    result = rank(seen, limits)
    selected = result["selected"]
    return {"attempts": order, "selected": order[int(selected[1:])] if selected else None,
            "first_feasible_at": next((i for i, t in enumerate(seen, 1) if t["id"] in result["feasible"]), None)}
