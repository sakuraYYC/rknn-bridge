"""Recompute a paired hot-path comparison independently of a later rebuild."""

import csv
import math
from pathlib import Path

from ..json_input import read_json
from ..profiling import distribution
from .files import verify_file

CASE = Path(__file__).with_name("case")
FILES = {
    "spatial-replay.csv": "0a89446a22db0f10fc2674ead7b08dbfcf0b73763898b71f328426bec329ae94",
    "spatial-replay.json": "b5dcc6c35406ccd553e34a9e1a0ee073f9938af35d10c21ca55d11b1acc109a9",
    "spatial-verified.json": "6c22b617ed69dba73114b6fd879221be15fde9a1fb274200805eaf9322fcb826",
}


def source(name):
    if name not in FILES:
        raise FileNotFoundError
    return verify_file(CASE / name, FILES[name])


def _check(ok):
    if not ok:
        raise ValueError("大张量复测数据与原始记录不一致。请检查安装包。")


def _validate(doc):
    _check(doc["csv_sha256"] == FILES["spatial-replay.csv"])
    _check(doc["before"] == doc["after"] and [r["sample"] for r in doc["before"]] == list(range(1, 9)))
    for row in doc["before"]:
        _check([e["elements"] for e in row["outputs"]] == [512**2, 510**2])
    count = sum(e["elements"] for row in doc["before"] for e in row["outputs"])
    _check(doc["output_elements"] == count)
    a, b = doc["results"]["before"], doc["results"]["after"]
    for key in (
        "stamp_sha256",
        "artifact_sha256",
        "board_check_sha256",
        "api",
        "driver",
        "warmup",
        "mask",
        "samples",
    ):
        _check(a[key] == b[key])
    _check(a["samples"] == 8 and a["warmup"] == 32 and a["mask"] == 0)


def read():
    pair = read_json(source("spatial-replay.json"))
    _validate(pair)
    # Never pool this independent build with the two arms of the controlled test.
    rebuild = read_json(source("spatial-verified.json"))
    device = rebuild["device"]
    _check(
        device["passed"]
        and device["full_holdout"]
        and device["samples"] == 8
        and device["runner_sha256"] == device["profile"]["runner_sha256"]
        and rebuild["binary"]["sha256"] == device["profile"]["artifact_sha256"]
    )
    times = {"before": [], "after": []}
    with source("spatial-replay.csv").open(encoding="utf8", newline="") as stream:
        rows = csv.DictReader(stream)
        for i in range(4):
            for j, arm in enumerate(("before", "after") if i % 2 == 0 else ("after", "before")):
                values = []
                for k in range(256):
                    row = next(rows, None)
                    _check(
                        row
                        and row["arm"] == arm
                        and int(row["pair"]) == i + 1
                        and int(row["order"]) == j + 1
                        and int(row["call"]) == k + 1
                        and int(row["sample"]) == 1 + k % 8
                    )
                    v = float(row["run_ms"])
                    _check(math.isfinite(v) and v > 0)
                    values.append(v)
                result = pair["results"][arm]["runs"][i]
                _check(all(result[k] == v for k, v in distribution(values).items()))
                times[arm].extend(values)
        _check(next(rows, None) is None)
    for arm, values in times.items():
        result = pair["results"][arm]
        _check(all(result[k] == v for k, v in distribution(values).items()))
    return {"pair": pair, "times": times, "rebuild": rebuild}
