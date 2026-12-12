"""Compute single-context board latency from sealed-package, round-robin logs."""

import hashlib
import math
from pathlib import Path

from . import board, deployment
from .fingerprints import file_digest
from .json_input import parse_json, read_json

MAX_SIZE = 1024 * 1024
MAX_RUNS = 12
SCOPE = "prepared_inputs_to_outputs"


def _count(minimum, n):
    return (minimum + n - 1) // n * n


def binding(package):
    """Require successful device validation in addition to the normal shipping checks."""
    root = Path(package)
    stamp = deployment.verify_package(root)
    check = board.local_check(root, read_json(root / "study.json"))
    if not check or not check["passed"]:
        raise ValueError("测速需要包含已通过的 board-check.json 的部署包。请先完成板端数值复核。")
    runtime = read_json(root / "readback.json")["runtime"]
    ids = check["samples"]
    if not 1 <= len(ids) <= 1024:
        raise ValueError("计时支持 1 至 1024 个已核验样本。")
    binding = {
        "kind": "board_profile",
        "schema_version": 1,
        "stamp_sha256": check["stamp_sha256"],
        "artifact_sha256": stamp["files"]["recommended.rknn"],
        "board_check_sha256": file_digest(root / "board-check.json"),
        "api": runtime["api"],
        "driver": runtime["driver"],
        "mask": 0,
        "warmup": _count(32, len(ids)),
    }
    if "runner_sha256" in check:
        binding["runner_sha256"] = check["runner_sha256"]
    return binding, ids


def _duration(value):
    return type(value) in (float, int) and 0 < value <= 600000


def checked_times(raw, expected, ids):
    if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_SIZE:
        raise ValueError("请导入不超过 1 MiB 的单次板端计时日志。")
    report = parse_json(raw.decode("utf-8-sig"))
    if (
        not isinstance(report, dict)
        or set(report) != set(expected) | {"timings"}
        or any(type(report[k]) is not type(v) or report[k] != v for k, v in expected.items())
    ):
        raise ValueError("计时日志与部署戳、板端复核、运行器、运行库或预热参数不一致。")
    rows = report["timings"]
    if not isinstance(rows, list) or len(rows) != _count(256, len(ids)):
        raise ValueError("计时记录轮次不完整，请使用 bridge-runner bench 的原始日志。")
    values = []
    for index, row in enumerate(rows):
        if (
            not isinstance(row, dict)
            or set(row) != {"sample", "run_ms"}
            or type(row["sample"]) is not int
            or row["sample"] != ids[index % len(ids)]
            or not _duration(row["run_ms"])
        ):
            raise ValueError(f"第 {index + 1} 次计时的样本编号、顺序或耗时无效。")
        values.append(row["run_ms"])
    return values


def distribution(values):
    """Nearest rank, with one observation per call (never average percentiles)."""
    ordered = sorted(values)
    n = len(ordered)
    return {
        "calls": n,
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "mean_ms": math.fsum(ordered) / n,
        **{f"p{p}_ms": ordered[(p * n + 99) // 100 - 1] for p in (50, 95, 99)},
    }


def summarize(package, logs, max_p95_ms=None, *, include_times=False):
    if max_p95_ms is not None and not _duration(max_p95_ms):
        raise ValueError("P95 上限应大于 0 且不超过 600000 毫秒。")
    if not 1 <= len(logs) <= MAX_RUNS:
        raise ValueError(f"请提供 1 至 {MAX_RUNS} 份独立计时记录。")
    expected, ids = binding(package)
    batches, pooled, seen = [], [], set()
    for raw in logs:
        values = checked_times(raw, expected, ids)
        signature = tuple(values)
        if signature in seen:
            raise ValueError("同一份计时序列不能重复统计。")
        seen.add(signature)
        batches.append({"sha256": hashlib.sha256(raw).hexdigest(), **distribution(values)})
        pooled.extend(values)
    report = {
        **expected,
        "kind": "profile_summary",
        "scope": SCOPE,
        "samples": len(ids),
        "runs": batches,
        **distribution(pooled),
    }
    if max_p95_ms is not None:
        report.update(
            max_p95_ms=max_p95_ms,
            passed=report["p95_ms"] <= max_p95_ms,
            over_budget=sum(v > max_p95_ms for v in pooled),
        )
    if include_times:
        report["times_ms"] = pooled
    return report


def read_log(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_SIZE:
        raise ValueError("板端计时日志需要是 1 MiB 以内的单个 JSON 文件。")
    with path.open("rb") as src:
        return src.read(MAX_SIZE + 1)


def board_profile(package, logs, max_p95_ms=None):
    if len(logs) > MAX_RUNS:
        raise ValueError(f"最多同时核对 {MAX_RUNS} 份计时日志。")
    return summarize(package, [read_log(p) for p in logs], max_p95_ms)
