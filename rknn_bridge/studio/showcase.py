"""Replay a measured, read-only example. No package, model or device access."""

import csv
from io import StringIO
from pathlib import Path

from ..json_input import read_json
from ..profiling import distribution
from ..study import decide
from .files import verify_file
from .review import checked_records

CASE = Path(__file__).with_name("case")

# Pin the short evidence chain. The three remaining report hashes and the
# board-check digest are themselves fields of summary.json.
PINNED = {
    "summary.json": "0ddb6135614215fa053b1b6e62ff178b8e287bf532d9b0759713c6d0bd1276da",
    "timings.csv": "f5f4e3694448697580e48e93254724f19ea6af0a30db1d2fc4be260e14b773ae",
    "readback.json": "c4535b2cc037dca539892490fdb1237c4b733f45f7f2601cf42d6c6c88f98e7b",
    "settings.json": "efe0d90a44f3b538b287a51637c098ce1303a773a500dfac0a3fd5eb9fd5de6b",
    "plan.json": "6802ff6106fa4876ba2c472ba17c19172c74c4ec9ed50106ba8960bd56bdd390",
}


def _check(ok):
    if not ok:
        raise ValueError("内置实机案例与原始记录不一致，请重新安装完整的工作台。")


def _times(source, ids, profile):
    rows = csv.DictReader(StringIO(source))
    all_times = []
    for r, batch in enumerate(profile["runs"], 1):
        values = []
        for call in range(batch["calls"]):
            row = next(rows, None)
            _check(
                row
                and int(row["run"]) == r
                and int(row["call"]) == call + 1
                and int(row["sample"]) == ids[call % len(ids)]
            )
            values.append(float(row["run_ms"]))
        _check(all(batch[k] == v for k, v in distribution(values).items()))
        all_times.extend(values)
    _check(not next(rows, None) and all(profile[k] == v for k, v in distribution(all_times).items()))
    return all_times


def read():
    summary = read_json(verify_file(CASE / "summary.json", PINNED["summary.json"]))
    device = summary["device"]
    profile = device["profile"]
    board = read_json(verify_file(CASE / "board-check.json", profile["board_check_sha256"]))
    readback = read_json(verify_file(CASE / "readback.json", PINNED["readback.json"]))
    csv_text = verify_file(CASE / "timings.csv", PINNED["timings.csv"]).read_text(encoding="utf-8")
    times = _times(csv_text, board["samples"], profile)
    ds = summary["data"]
    fields = ("model_sha256", "config_sha256", "verdict", "action", "validation", "holdout")
    result = {k: summary[k] for k in fields}
    result.update(
        version=summary["bridge"],
        plan=read_json(CASE / "exports/plan.json"),
        dataset={**ds, "splits": {k: {"count": ds[k]} for k in ("calibration", "validation", "holdout")}},
        attempts=summary["search"]["attempts"],
    )
    result["files"] = [
        {"name": k, "sha256": v}
        for k, v in {
            **summary["reports"],
            "plan.json": PINNED["plan.json"],
            "settings.json": PINNED["settings.json"],
        }.items()
    ]
    _, study, _ = checked_records(CASE, result)
    decision = decide(study)
    result["decision"] = decision
    _check(
        board["passed"]
        and board["full_holdout"]
        and readback["passed"]
        and board["samples"] == list(range(1, ds["holdout"] + 1))
        and board["stamp_sha256"] == profile["stamp_sha256"] == device["stamp_sha256"]
        and board["artifact_sha256"]
        == readback["artifact_sha256"]
        == profile["artifact_sha256"]
        == study["artifact_sha256"]
        == summary["binary"]["sha256"]
        and {k: v["rmse"] for k, v in board["outputs"].items()} == device["rmse"]
        and decision["recommended"] == summary["search"]["recommended"]
        and study["confirmation"]["holdout"] == summary["holdout"]["rmse"]
        and study["confirmation"]["validation"] == summary["validation"]["rmse"]
    )
    edge = {
        "runtime": readback,
        "blocked": False,
        "holdout": ds["holdout"],
        "package": {"stamp_sha256": board["stamp_sha256"], "check": board},
        "profile": {**profile, "times_ms": times},
    }
    return result, edge, summary
