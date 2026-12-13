"""Score a frozen GGUF in the actual runtime. An adapter can order a test, never pass one."""

import math

from ..fingerprints import file_digest
from . import models
from .corpus import sufficient
from .head import decode, statistics
from .samples import control, coverage, pattern

MIN_BALANCED = 0.65
POLICY_REQUIREMENTS = {"models": 4, "possible": 2, "covered": 1}


def pick(default, scores):
    """Stick to the existing first pair unless there is evidence of beneficial interaction."""
    if not scores:
        return default
    best = max(scores, key=lambda p: (scores[p], p == default, tuple(-i for i in p)))
    return best if scores[best] > 0 else default


def decisions(part, scores, arms, support=None, previous_support=None):
    """Single source of truth for the gate, per-graph replay and training progress."""
    models = set()
    for key, entries in part.by_graph.items():
        data = part.records[key]
        n = len(data["groups"])
        if len(entries) != math.comb(n, 2) or n < 3 or data["model"] in models:
            continue
        default = control(data)
        if not default or default not in entries:
            continue
        models.add(data["model"])
        measured = {pair: part.examples[example] for pair, example in entries.items()}
        abstain = support is not None and any(
            pattern(data["groups"], pair) not in support for pair in entries
        )
        picks = {"sensitivity": measured[default]}
        skipped = set()
        for arm in arms:
            skip = abstain
            if arm == "previous" and previous_support is not None:
                skip = any(pattern(data["groups"], pair) not in previous_support for pair in entries)
            chosen = (
                default if skip else pick(default, {pair: scores[e][arm] for pair, e in entries.items()})
            )
            picks[arm] = measured[chosen]
            if skip:
                skipped.add(arm)
        yield key, picks, measured, skipped, abstain


def _policy(part, scores, arms, support=None, previous_support=None):
    first = {"sensitivity": 0, **dict.fromkeys(arms, 0)}
    switched = dict.fromkeys(arms, 0)
    possible = models = uncovered = 0
    for _, picks, measured, _, abstain in decisions(part, scores, arms, support, previous_support):
        models += 1
        possible += int(any(e.label for e in measured.values()))
        uncovered += int(abstain)
        for arm, choice in picks.items():
            first[arm] += choice.label
            if arm in switched:
                switched[arm] += int(choice.pair != picks["sensitivity"].pair)
    return {
        "models": models,
        "possible": possible,
        "hits": first,
        "changed": switched,
        **({"uncovered": uncovered} if uncovered else {}),
    }


def measure(runtime, part, adapters, progress, cancel):
    results = {key: {} for key in part.examples}
    spec = models.of(runtime)
    if spec.external:
        # Re-extract each held-out vector in the real backend. There is no validation cache.
        deltas = {
            arm: decode(path, file_digest(path), spec) if path else None for arm, path in adapters.items()
        }
        keys = list(results)
        progress("candidate", 0, len(keys))
        with runtime.open(embeddings=True, cancel=cancel) as engine:
            for start in range(0, len(keys), 4):
                batch = keys[start : start + 4]
                vectors = engine.features([part.examples[k].prompt for k in batch])
                for key, x in zip(batch, vectors, strict=True):
                    results[key] = {
                        arm: float(x @ d) if d is not None else 0.0 for arm, d in deltas.items()
                    }
                progress("candidate", start + len(batch), len(keys))
        return results
    for name, path in adapters.items():
        progress(name, 0, len(results))
        with runtime.open(adapter=path, cancel=cancel) as engine:
            for i, (key, e) in enumerate(part.examples.items()):
                results[key][name] = engine.logit(e.prompt)
                progress(name, i + 1, len(results))
    return results


def grade(train, check, scores, has_previous, previous_support=None):
    """No model training, selection or threshold fitting occurs here."""
    sufficient(train, check)
    arms = ["base", "candidate"] + (["previous"] if has_previous else [])
    if (
        not isinstance(scores, dict)
        or set(scores) != check.examples.keys()
        or any(
            not isinstance(v, dict)
            or set(v) != set(arms)
            or any(type(z) not in (int, float) or not -150 <= z <= 150 for z in v.values())
            for v in scores.values()
        )
    ):
        raise ValueError("复测必须覆盖所有组合与对照模型，不能遗漏或添加结果。")
    labels = [e.label for e in check.examples.values()]
    summary = {name: statistics(labels, [scores[k][name] for k in check.examples]) for name in arms}
    policy = _policy(check, scores, arms, coverage(train.records.values()), previous_support)
    new = summary["candidate"]
    reasons = []
    if new["balanced_accuracy"] < MIN_BALANCED:
        reasons.append("平衡准确率低于 65%。")
    for arm, label in (("base", "底座"), ("previous", "当前适配器")):
        if arm not in summary:
            continue
        ref = summary[arm]
        if new["balanced_accuracy"] < ref["balanced_accuracy"]:
            reasons.append(f"平衡准确率低于{label}。")
        if new["log_loss"] > ref["log_loss"] or (arm == "base" and new["log_loss"] == ref["log_loss"]):
            reasons.append(f"对数损失未优于{label}。" if arm == "base" else "对数损失比当前适配器更高。")
    if has_previous and all(new[k] == summary["previous"][k] for k in ("log_loss", "balanced_accuracy")):
        reasons.append("复测与当前适配器持平，没有升级依据。")
    # A model that classifies well without ordering useful pairs should not steer compilation.
    if (
        policy["models"] < POLICY_REQUIREMENTS["models"]
        or policy["possible"] < POLICY_REQUIREMENTS["possible"]
    ):
        reasons.append("至少需要 4 个完整对照图，且至少 2 个图存在有收益组合。")
    elif policy["hits"]["candidate"] <= policy["hits"]["sensitivity"]:
        reasons.append("首个双组命中次数没有超过原敏感度策略。")
    if has_previous and policy["hits"]["candidate"] < policy["hits"]["previous"]:
        reasons.append("首个双组命中次数少于当前适配器。")
    return {"passed": not reasons, "reasons": reasons, "metrics": summary, "first_pair": policy}
