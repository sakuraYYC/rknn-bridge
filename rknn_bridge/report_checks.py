"""Apply per-output limits to an existing evaluate report without rebuilding."""

import json
import math
import sys
from pathlib import Path


def _output_errors(run):
    if not isinstance(run, dict) or type(run.get("samples")) is not int or run["samples"] < 1:
        raise ValueError("评估结果缺少有效的样本数。")
    outputs = run.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        raise ValueError("评估结果缺少输出指标。")
    errors = {}
    for item in outputs:
        if not isinstance(item, dict):
            raise ValueError("报告中的输出指标格式无效。")
        name, rmse = item.get("name"), item.get("rmse")
        if not isinstance(name, str) or not name or name in errors:
            raise ValueError("报告中的输出名称缺失或重复。")
        if type(rmse) not in (float, int) or not 0 <= rmse <= sys.float_info.max:
            raise ValueError(f"{name} 缺少有限、非负的 RMSE。")
        errors[name] = rmse
    return errors


def check_report(path, max_rmse=(), max_delta=(), disjoint=False):
    if not (max_rmse or max_delta or disjoint):
        raise ValueError("请指定 --max-rmse、--max-rmse-delta 或 --require-disjoint。")
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("需要 evaluate 生成的 schema_version=1 报告。")
    candidate = data.get("candidate")
    errors = _output_errors(candidate)
    prior = {}
    if "baseline" in data:
        baseline = data["baseline"]
        prior = _output_errors(baseline)
        if baseline["samples"] != candidate["samples"] or prior.keys() != errors.keys():
            raise ValueError("基线与当前方案的样本数或输出名不一致。")
    elif max_delta:
        raise ValueError("检查 RMSE 变化需要使用 --against 生成的基线报告。")
    checks = []
    for metric, limits in (("rmse", max_rmse), ("rmse_delta", max_delta)):
        seen = set()
        for rule in limits:
            name, sep, value = rule.rpartition("=")
            if not sep or name not in errors:
                raise ValueError(f"规则 {rule!r} 需要使用报告中的输出名：{', '.join(errors)}")
            limit = float(value)
            if not math.isfinite(limit) or (metric == "rmse" and limit < 0):
                raise ValueError(f"无效的 {metric} 上限：{value}")
            if name in seen:
                raise ValueError(f"{name} 的 {metric} 上限重复。")
            seen.add(name)
            actual = errors[name] if metric == "rmse" else errors[name] - prior[name]
            checks.append(dict(output=name, metric=metric, actual=actual, limit=limit, passed=actual <= limit))
    if disjoint:
        for label in ("candidate", "baseline"):
            if label not in data:
                continue
            run = data[label]
            overlap = run.get("validation_rows_matching_calibration_content")
            if type(overlap) is not int or not 0 <= overlap <= candidate["samples"]:
                raise ValueError(f"{label} 缺少有效的校准集重叠计数。")
            checks.append(dict(run=label, metric="overlap_rows", actual=overlap, limit=0, passed=overlap == 0))
    return {"passed": all(item["passed"] for item in checks), "checks": checks}
