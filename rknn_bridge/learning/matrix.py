"""Offline, fully paired multi-base examples. Reports carry no model paths, prompts or tensors."""

import json
import math
from copy import deepcopy
from functools import lru_cache

import numpy as np

from .. import profiling
from ..json_input import canonical_digest, read_json
from ..sdk_evaluate import OutputErrors
from ..study import decide, validate_study
from . import benchmark, challenge, guide, models, rounds, samples

DIGEST = "4a7164dd9b33d414800dd9638a136a4bb0563e9a07fe484bf1dce8b0cb30ff0d"
CONFIRMATION = "e42e5ab26693ec2499957d4a977f53804406df05325a201e4abc71823d6e4bc1"


def _edge(example, results):
    """Recompute board errors and percentiles from the published outputs and timing samples."""
    study = validate_study(example["study"])
    decision = decide(study)
    choice = guide.outcome(study)
    run = next(
        (row for row in results[choice["version"]] if row["model_sha256"] == study["model_sha256"]), None
    )
    check = example["check"]
    ports = example["ports"]
    ids = check["samples"]
    if (
        not run
        or decision["status"] != "confirmed"
        or choice["trial"] != decision["recommended"]
        or run["guided"]["pair"] != choice["chosen"]
        or run["control"]["pair"] != choice["default"]
        or check["passed"] is not True
        or check["full_holdout"] is not True
        or study["artifact_sha256"] != check["artifact_sha256"]
        or ports["artifact_sha256"] != check["artifact_sha256"]
        or check["reference_sha256"] != study["model_sha256"]
        or ids != list(range(1, study["splits"]["holdout"]["rows"] + 1))
    ):
        raise ValueError("板端回放与实编版本或留出批次不匹配。")
    metric = OutputErrors("scores")
    for index, (sample, x, y) in zip(ids, example["values"], strict=True):
        if index != sample or len(x) != len(y) or not x:
            raise ValueError("板端输出样本或形状不一致。")
        metric.add(np.array(x, dtype=np.float32), np.array(y, dtype=np.float32), index)
    stats = metric.report()
    if (
        stats["elements"] != check["outputs"]["scores"]["elements"]
        or not math.isclose(stats["rmse"], check["outputs"]["scores"]["rmse"], rel_tol=1e-10)
        or stats["rmse"] > study["limits"]["rmse"]["scores"]
    ):
        raise ValueError("板端复测误差未通过复算。")
    header = {
        "kind": "board_profile",
        "schema_version": 1,
        "board_check_sha256": example["sha256"],
        "mask": 0,
        "warmup": 32,
        "api": ports["api"],
        "driver": ports["driver"],
        **{k: check[k] for k in ("runner_sha256", "artifact_sha256", "stamp_sha256")},
    }
    timings = []
    seen = set()
    for doc in example["logs"]:
        key = canonical_digest(doc["timings"])
        if key in seen:
            raise ValueError("计时记录重复。")
        seen.add(key)
        timings.extend(profiling.checked_times(json.dumps(doc).encode(), header, ids))
    stats_time = profiling.distribution(timings)
    if any(not math.isclose(example["profile"][k], v) for k, v in stats_time.items()):
        raise ValueError("板端计时与汇总不一致。")
    return {
        "version": choice["version"],
        "seed": run["seed"],
        "pair": choice["chosen"],
        "default": choice["default"],
        "trial": choice["trial"],
        "samples": len(ids),
        "board": stats,
        "simulator_rmse": study["confirmation"]["holdout"]["scores"],
        "limit": study["limits"]["rmse"]["scores"],
        "timing": stats_time,
        "ports": ports,
    }


def verify(data):
    """Check immutable training receipts and recompute every first-pair hit from non-training trials."""
    if data["kind"] != "rknn-bridge.paired-search" or data["schema_version"] != 1 or not data["versions"]:
        raise ValueError("实编对照类型或版本不符。")
    dataset = benchmark.replay()["observations"]
    reports = {}
    measured = {}
    rows = []
    for entry in data["versions"]:
        report = entry["report"]
        spec = models.from_report(report)
        version = canonical_digest(report)[:24]
        parent = report["parent"]
        if (
            version in reports
            or parent
            and (parent not in reports or models.from_report(reports[parent]) != spec)
        ):
            raise ValueError("实编版本重复或父子底座不同。")
        assessment = rounds.verify(dataset, report, reports[parent]["data"]["check"] if parent else [])
        reports[version] = report
        items = challenge.replay(data["shared"], entry["rows"], report, dataset)
        measured[version] = items
        row = {
            "name": entry["name"],
            "id": spec.key,
            "method": spec.kind,
            "version": version,
            "parent": parent,
            "training_pairs": assessment["train"]["pairs"],
            "check_pairs": assessment["check"]["pairs"],
            "models": len(items),
            "budget": sum(r["budget"] for r in items),
            "control": challenge.summarize(items, "control"),
            "guided": challenge.summarize(items, "guided"),
            "validation": assessment["overall"]["metrics"]["candidate"],
            "validation_hits": assessment["overall"]["first_pair"]["hits"],
            **challenge.changes(items),
            "rows": items,
        }
        if parent:
            compare = challenge.compare(measured[parent], items)
            row["upgrade"] = {k: v for k, v in compare.items() if k != "rows"}
            row["lost_seeds"] = [
                r["seed"] for r in compare["rows"] if r["control"]["hit"] and not r["guided"]["hit"]
            ]
        rows.append(row)
    result = {
        "sha256": canonical_digest(data),
        "rows": rows,
        "count": len(data["shared"]),
        "first_seed": data["shared"][0]["seed"],
    }
    if data.get("board"):
        result["board"] = _edge(data["board"], measured)
    return result


def _scope(data):
    return set().union(
        *(
            samples.scope(samples.observation(challenge._complete(row["prefix"], row["sensitivity"])))
            for row in data["shared"]
        )
    )


def confirm(primary, extra):
    result = verify(primary)
    other = verify(extra)
    (candidate,) = [r for r in result["rows"] if r["parent"]]
    if [r["version"] for r in other["rows"]] != [candidate["parent"], candidate["version"]] or _scope(
        primary
    ) & _scope(extra):
        raise ValueError("复验需要相同的父子版本，以及没有重叠的图和输入。")
    result["confirmation"] = other
    result["upgrade_passed"] = candidate["upgrade"]["passed"] and other["rows"][-1]["upgrade"]["passed"]
    return result


@lru_cache(maxsize=1)
def _bundled():
    data = read_json(benchmark.CASE.with_name("paired.json"))
    extra = read_json(benchmark.CASE.with_name("recheck.json"))
    if canonical_digest(data) != DIGEST or canonical_digest(extra) != CONFIRMATION:
        raise ValueError("内置多底座对照文件指纹不匹配。")
    return confirm(data, extra)


def bundled():
    return deepcopy(_bundled())


def summary():
    def compact(batch):
        return {**batch, "rows": [{k: v for k, v in row.items() if k != "rows"} for row in batch["rows"]]}

    data = bundled()
    return {**compact(data), "confirmation": compact(data["confirmation"])}
