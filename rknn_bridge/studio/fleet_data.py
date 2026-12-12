"""A timing-only projection of paired board logs, safe for the built-in offline replay."""

import csv
import math
import statistics
from io import StringIO
from pathlib import Path

from .. import scheduling
from ..json_input import canonical_digest, read_json
from .files import verify_file

FOLDER = Path(__file__).with_name("case")
PIN = "bc2db860a5da3d65e4927664cccdbb8fbea9f1f6281ade3c4a2f6ebd05b2a832"
HEADER = (
    "pair",
    "position",
    "arm",
    "round",
    "slot",
    "mask",
    "budget_ms",
    "queue_ms",
    "run_ms",
    "total_ms",
    "timeout",
)


def paired_times(groups):
    return [
        [
            [row["total_ms"] for run in runs for row in run["jobs"][i]["timings"]]
            for i in range(len(runs[0]["jobs"]))
        ]
        for runs in groups
    ]


def _sequence(count):
    for i in range(count):
        for pos in range(2):
            yield i, pos, (i + pos) % 2


def paired_csv(groups):
    stream = StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(HEADER)
    for i, pos, arm in _sequence(len(groups[0])):
        run = groups[arm][i]
        for n in range(run["rounds"]):
            for slot, job in enumerate(run["jobs"], 1):
                timing = job["timings"][n]
                writer.writerow(
                    (
                        i + 1,
                        pos + 1,
                        arm,
                        n + 1,
                        slot,
                        job["mask"],
                        job["budget_ms"],
                        timing["queue_ms"],
                        timing["run_ms"],
                        timing["total_ms"],
                        int(timing["total_ms"] > job["budget_ms"]),
                    )
                )
    return stream.getvalue().encode()


def _check(valid):
    if not valid:
        raise ValueError("调度案例与逐轮时延不匹配，请重新安装工作台。")


def _measured(source, report):
    rows = csv.DictReader(StringIO(source))
    _check(rows.fieldnames == list(HEADER))
    groups = [[], []]
    for i, pos, arm in _sequence(report["pairs"]):
        jobs = [
            {"timings": [], "timeout_rounds": [], "mask": j[("same", "disjoint")[arm]]["mask"]}
            for j in report["jobs"]
        ]
        for n in range(1, report["rounds"] + 1):
            for slot, job in enumerate(jobs, 1):
                row = next(rows, None)
                _check(
                    row
                    and [int(row[k]) for k in HEADER[:6]] == [i + 1, pos + 1, arm, n, slot, job["mask"]]
                )
                budget = report["jobs"][slot - 1]["budget_ms"]
                t = {k: float(row[k]) for k in HEADER[7:10]}
                _check(
                    float(row["budget_ms"]) == budget
                    and all(math.isfinite(v) and v >= 0 for v in t.values())
                    and math.isclose(t["queue_ms"] + t["run_ms"], t["total_ms"], abs_tol=1e-6)
                    and row["timeout"] == str(int(t["total_ms"] > budget))
                )
                job["timings"].append(t)
                if t["total_ms"] > budget:
                    job["timeout_rounds"].append(n)
        for job in jobs:
            job["mean_queue_ms"] = statistics.mean(r["queue_ms"] for r in job["timings"])
        groups[arm].append({"jobs": jobs})
    _check(next(rows, None) is None)
    return groups


def replay():
    doc = read_json(verify_file(FOLDER / "fleet.json", PIN))
    raw = verify_file(FOLDER / "paired.csv", doc["csv_sha256"]).read_text(encoding="utf-8")
    recorded = doc["pairs"]
    groups = _measured(raw, recorded)
    evidence = scheduling.comparison_summary(doc["plan"], groups, recorded["index_sha256"], recorded)
    _check(canonical_digest(evidence) == canonical_digest(recorded))
    return dict(
        doc,
        traces=paired_times(groups),
        pairs=evidence,
        id="case",
        summary=None,
        historical=True,
        can_pair=True,
    )


def case_download(name):
    import json

    doc = replay()
    if name == "paired.csv":
        return verify_file(FOLDER / name, doc["csv_sha256"]).read_bytes()
    if name == "comparison.json":
        return (json.dumps(doc["pairs"], indent=2, ensure_ascii=False) + "\n").encode()
    raise FileNotFoundError
