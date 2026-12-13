"""Read-only drill-downs. Never feed the retest results back into model fitting."""

import math

from ..json_input import canonical_digest
from . import corpus, evaluation, head, samples


def progress(training, independent, pending, policy, settings):
    """Counters are simultaneous constraints. Missing counts must not be summed."""

    def counters(counts, limits):
        return {
            name: {"count": counts[name], "minimum": limit, "missing": max(0, limit - counts[name])}
            for name, limit in limits.items()
        }

    return {
        "train": counters(training.counts, corpus.REQUIREMENTS),
        "pending": counters(
            {"pairs": pending}, {"pairs": settings["minimum"] if settings["auto_train"] else 1}
        ),
        "fresh": counters(independent.counts, corpus.REQUIREMENTS),
        "policy": counters(
            {**policy, "covered": policy["models"] - policy.get("uncovered", 0)},
            evaluation.POLICY_REQUIREMENTS,
        ),
    }


def _choice(example, fallback=False):
    return {
        "pair": list(example.pair),
        "gain": example.gain,
        "hit": bool(example.label),
        "fallback": fallback,
    }


def replay(dataset, report, scope):
    """Explain the precise selections counted by a verified, immutable version.

    The best measured pair is retrospective context only. It is never a ranking
    input and the gain is relative to each pair's own parents.
    """
    if scope not in ("overall", "fresh"):
        raise ValueError("复盘范围须为 overall 或 fresh。")
    summary = report["evaluation"][scope]
    if not summary:
        raise ValueError("本轮没有完整的新增复测数据。")
    manifest = report["data"]
    if scope == "fresh":
        manifest = {**manifest, "check": report["fresh"]}
    training, check = corpus.split(corpus.subset(dataset, manifest))
    detail = _choices(check, report, *_supports(training.records, report))
    policy = summary["first_pair"]
    models = detail["rows"]
    hits = {arm: sum(row["choices"][arm]["hit"] for row in models) for arm in policy["hits"]}
    if len(models) != policy["models"] or hits != policy["hits"]:
        raise ValueError("逐图选择与验收报告不一致。")
    return {"scope": scope, **detail}


def _supports(records, report):
    parent = report["training"].get("parent_training")
    previous_support = samples.coverage(records[h] for h in parent) if parent else None
    return samples.coverage(records.values()), previous_support


def _choices(check, report, support, previous_support):
    arms = ["base", "candidate"] + (["previous"] if report["parent"] else [])
    counts = {
        ref: {"gained": 0, "lost": 0, "both": 0, "neither": 0}
        for ref in ("sensitivity", "base", "previous")
        if ref != "previous" or report["parent"]
    }
    rows = []
    for key, picks, measured, skipped, _ in evaluation.decisions(
        check, report["scores"], arms, support, previous_support
    ):
        candidate = picks["candidate"]
        for ref, totals in counts.items():
            if candidate.label:
                totals["both" if picks[ref].label else "gained"] += 1
            else:
                totals["lost" if picks[ref].label else "neither"] += 1
        rows.append(
            {
                "model_sha256": check.records[key]["model"],
                "record_sha256": key,
                "choices": {arm: _choice(e, arm in skipped) for arm, e in picks.items()},
                "best_gain": _choice(max(measured.values(), key=lambda e: e.gain)),
            }
        )

    return {"models": len(rows), "comparison": counts, "rows": rows}


def history(dataset, report, batches):
    """Replay the selected round on each original, independent retest cohort.

    Compare both arms from the SAME inference run. Older scores or decisions
    never substitute for a missing measurement in the selected round.
    """
    snapshot = corpus.subset(dataset, report["data"])
    supports = _supports(snapshot["train"], report)
    reference = "previous" if report["parent"] else "base"
    seen = set()
    rows = []
    latest = None
    for number, (version, keys) in enumerate(batches, 1):
        if not keys or seen.intersection(keys) or not set(keys).issubset(snapshot["check"]):
            raise ValueError("各轮新增复测记录重叠或不在所选版本中。")
        seen.update(keys)
        latest = keys
        records = {k: snapshot["check"][k] for k in keys}
        _, check = corpus.split({"train": {}, "check": records})
        detail = _choices(check, report, *supports)
        change = detail["comparison"][reference]
        metrics = {
            arm: head.statistics(
                [e.label for e in check.examples.values()],
                [report["scores"][k][arm] for k in check.examples],
            )
            for arm in (reference, "candidate")
        }
        rows.append(
            {
                "round": number,
                "source": version,
                "metrics": metrics,
                "delta": change["gained"] - change["lost"],
                **detail,
            }
        )
    if not rows or latest != report["fresh"]:
        raise ValueError("复测历史与所选版本不一致。")
    return {
        "scope": "history",
        "reference": reference,
        "parent": report["parent"],
        "regressed": [row["round"] for row in rows[:-1] if row["delta"] < 0],
        "unassigned_records": len(snapshot["check"]) - len(seen),
        "batches": rows,
    }


def experiment_key(job, result, study):
    """Match actual Studio controls without assuming any missing measurement.

    Both the measurement prefix and the execution context must match exactly.
    The key contains no pair result. Pair the newest compatible control first,
    independent of which one scores better.
    """
    config = job["config"]
    if canonical_digest(config) != result["config_sha256"]:
        raise ValueError("分支对照的设置与实验不一致。")
    controlled = "guidance" not in study and config["strategy"] == "sensitivity_only"
    guided = config["strategy"] == "sensitivity" and study.get("guidance", {}).get("status") == "used"
    n = len(study["groups"])
    trials = study["trials"]
    if (
        not (controlled or guided)
        or not 3 <= n <= samples.MAX_GROUPS
        or study["strategy"] != "sensitivity"
        or not result.get("image_id")
        or len(trials) < n + 2
        or any("error" in row for row in trials[: n + 2])
        or [t["groups"] for t in trials[: n + 1]] != [[], *([i] for i in range(n))]
        or len(trials[n + 1]["groups"]) != 2
    ):
        return None
    data = samples.observation(study)
    if controlled and samples.control(data) != tuple(trials[n + 1]["groups"]):
        return None
    prefix = [{k: v for k, v in t.items() if k != "elapsed_ms"} for t in trials[: n + 1]]
    metadata = {
        k: v
        for k, v in study.items()
        if k not in ("trials", "confirmation", "decision", "guidance", "artifact_sha256")
    }
    return canonical_digest(
        [
            job["project"],
            job["sources"],
            result["image_id"],
            result["attempts"],
            len(trials),
            {k: v for k, v in config.items() if k != "strategy"},
            metadata,
            prefix,
        ]
    )


def experiment_delta(control, guided):
    """Paired change in worst output RMSE / PTQ RMSE, excluding the holdout."""

    def scores(study):
        prefix = study["trials"]
        names = sorted(prefix[0]["rmse"])
        base = samples._row(prefix[0], names)
        first = prefix[len(study["groups"]) + 1]
        minimum = min(samples._error(base, samples._row(t, names)) for t in prefix if "error" not in t)
        return {
            "pair": first["groups"],
            "first": samples._error(base, samples._row(first, names)),
            "best": minimum,
        }

    before, after = scores(control), scores(guided)
    differences = {}
    for key in ("first", "best"):
        delta = 1 - after[key] / before[key] if before[key] > 0 else None
        differences[key] = delta if delta is not None and math.isfinite(delta) else None
    return {"control": before, "guided": after, "reduction": differences, "budget": guided["budget"]}
