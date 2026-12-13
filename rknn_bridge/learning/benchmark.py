"""Reproducible public demonstration. No weights, prompts, native executables or user data."""

from functools import lru_cache
from pathlib import Path

from ..json_input import canonical_digest, read_json
from . import corpus, rounds, samples

CASE = Path(__file__).with_name("case") / "benchmark.json"
DIGEST = "f3b75cf23b8274e1ea66e7b3f1c60c8cfc84db8c1ee5421dd31461472884cced"
LIVE_DIGEST = "8f253f99788b170ef4504bbdaa3a759a6b95947e20137385456abb768f57b79d"


@lru_cache(maxsize=1)
def replay():
    case = read_json(CASE)
    if canonical_digest(case) != DIGEST:
        raise ValueError("学习示例的数据指纹不一致。")
    dataset = case["observations"]
    corpus.split(dataset)
    checks = []
    previous = ""
    for report in case["rounds"]:
        if report["parent"] != previous:
            raise ValueError("学习示例的版本链中断。")
        result = rounds.verify(dataset, report, checks)
        checks = report["data"]["check"]
        if result["passed"]:
            previous = canonical_digest(report)[:24]
    return case


def additions(stage):
    if stage == "digits":
        digits = read_json(Path(__file__).parents[1] / "lab_digits.json")
        return [("train", samples.observation(d["space"])) for d in digits["scales"].values()]
    if type(stage) is not int or stage not in (1, 2):
        raise ValueError("请选择示例第 1 批、第 2 批或手写数字实测数据。")
    case = replay()
    keys = case["rounds"][stage - 1]["data"]
    return [(p, case["observations"][p][h]) for p in corpus.PARTS for h in keys[p]]


def history():
    return [report["evaluation"] for report in replay()["rounds"]]


@lru_cache(maxsize=1)
def prospective():
    """Recompute paired outcomes from actual isolated searches, not from exhaustive replay."""
    from ..study import validate_study
    from .guide import outcome

    rows = read_json(CASE.with_name("prospective.json"))
    if canonical_digest(rows) != LIVE_DIGEST:
        raise ValueError("实编对照的摘要不匹配。")
    version = canonical_digest(replay()["rounds"][0])[:24]
    seen = {
        s for bank in replay()["observations"].values() for d in bank.values() for s in samples.scope(d)
    }
    decisions = []
    for i, row in enumerate(rows, 404):
        raw = row["study"]
        # Per-trial wall clocks were omitted from the shared prefixes. The measured
        # total time for each run is kept separately and never affects selection.
        guided = validate_study(dict(raw, trials=[dict(t, elapsed_ms=0) for t in raw["trials"]]))
        data = samples.observation(guided)
        if (
            i != row["seed"]
            or seen & samples.scope(data)
            or guided["budget"] != len(guided["trials"])
            or guided["budget"] != len(guided["groups"]) + 2
            or guided["guidance"].get("version") != version
        ):
            raise ValueError("实编样本、预算或版本不一致。")
        seen.update(samples.scope(data))
        control = dict(guided, trials=[*guided["trials"][:-1], dict(row["control"], elapsed_ms=0)])
        del control["guidance"]
        before = samples.observation(control)
        actual = outcome(guided)
        pair = tuple(actual["default"])
        if samples.control(before) != pair or tuple(row["control"]["groups"]) != pair:
            raise ValueError("敏感度对照前缀不匹配。")
        default = next(e for e in samples.pairs(before) if e.pair == pair)
        best = lambda d: min(t["rmse"][0] for t in d["trials"])
        decisions.append(
            {
                "control": default.label,
                "guided": actual["benefit"],
                "budget": guided["budget"],
                "diff": best(data) - best(before),
                "changed": actual["chosen"] != actual["default"],
            }
        )
    return {
        "models": len(rows),
        "version": version,
        "sha256": LIVE_DIGEST,
        "better": sum(d["diff"] < 0 for d in decisions),
        "worse": sum(d["diff"] > 0 for d in decisions),
        "equal": sum(d["diff"] == 0 for d in decisions),
        **{k: sum(d[k] for d in decisions) for k in ("control", "guided", "budget", "changed")},
        "seconds": {
            k: [round(sum(row[k][j] for row in rows), 3) for j in range(2)] for k in ("cold", "reuse")
        },
    }
