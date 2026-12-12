"""Apply per-output limits to an existing evaluate report without rebuilding."""

import math
import sys

from .json_input import read_json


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


def parse_limits(rules, names, metric="rmse"):
    limits = {}
    for rule in rules:
        name, sep, value = rule.rpartition("=")
        if not sep or name not in names:
            if metric in ("recall", "recall_drop"):
                raise ValueError(f"规则 {rule!r} 需要使用测试集中有真实样本的类别编号。")
            raise ValueError(f"规则 {rule!r} 需要使用已有的输出名：{', '.join(names)}")
        limit = float(value)
        if not math.isfinite(limit) or (metric in ("rmse", "max_abs") and limit < 0):
            raise ValueError(f"无效的 {metric} 限值：{value}")
        if name in limits:
            raise ValueError(f"{name} 的 {metric} 限值重复。")
        limits[name] = limit
    return limits


def overlap_count(run, *, require_tensors=False):
    """Use the strongest available check, distinguishing unknown from zero."""
    raw = run.get("validation_rows_matching_calibration_content")
    tensors = run.get("validation_rows_matching_calibration_tensors")
    if type(raw) is not int or not 0 <= raw <= run["samples"]:
        raise ValueError("报告需要有效的校准集与验证集重叠计数。")
    if tensors is None:
        if require_tensors:
            raise ValueError("报告缺少张量重叠计数，请按模型输入约定准备校准集并重新评估。")
        return raw, "files"
    if type(tensors) is not int or not raw <= tensors <= run["samples"]:
        raise ValueError("报告中的张量重叠计数与样本数或文件重叠计数不一致。")
    return tensors, "tensors"


def _check_classes(stats, min_recall, max_recall_drop):
    observed = {str(row["label"]): row for row in stats["per_class"]}
    for metric, rules in (("recall", min_recall), ("recall_drop", max_recall_drop)):
        for label, limit in parse_limits(rules, observed, metric).items():
            if not 0 <= limit <= 1:
                raise ValueError("类别召回率及降幅规则使用 0 到 1 的比例。")
            row = observed[label]
            if metric == "recall":
                actual = row["recall"]["candidate"]
                passed = actual >= limit
            else:
                actual = row["vs_reference"]["recall_drop"]
                passed = actual <= limit
            check = dict(output=stats["output"], label=row["label"], samples=row["samples"],
                         metric=metric, actual=actual, limit=limit, passed=passed,
                         first_regression=row["vs_reference"]["first_regression"])
            if metric == "recall_drop":
                check["against"] = "reference"
            yield check


def check_report(path, max_rmse=(), max_delta=(), disjoint=False, *, min_top1=None, max_top1_drop=None,
                 max_regressions=None, require_tensor_disjoint=False, min_recall=(), max_recall_drop=(), max_abs=(),
                 max_new_errors=None, max_end_to_end_rmse=()):
    classify = min_recall or max_recall_drop or any(
        x is not None for x in (min_top1, max_top1_drop, max_regressions, max_new_errors))
    if not (max_rmse or max_delta or max_abs or max_end_to_end_rmse or disjoint or require_tensor_disjoint or classify):
        raise ValueError("请指定 --max-rmse、--max-end-to-end-rmse、--max-rmse-delta、--max-abs、--min-top1、--max-top1-drop、"
                         "--min-recall、--max-recall-drop、"
                         "--max-regressions、--max-new-errors、--require-disjoint 或 --require-tensor-disjoint。")
    data = read_json(path)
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
    if "drift" in data:
        from .drift import summarize_drift
        drift = summarize_drift(data)
        for pre, actual in zip(drift["preflight"], drift["float"], strict=True):
            peak = max(pre["max_abs"], actual["max_abs"])
            checks.append(dict(output=actual["name"], metric="float_max_abs", actual=peak,
                               limit=drift["limit"], passed=peak <= drift["limit"]))
        end = {v["name"]: v["rmse"] for v in drift["end_to_end"]}
        for name, limit in parse_limits(max_end_to_end_rmse, end).items():
            checks.append(dict(output=name, metric="end_to_end_rmse", actual=end[name],
                               limit=limit, passed=end[name] <= limit))
    elif max_end_to_end_rmse:
        raise ValueError("检查端到端 RMSE 需要 evaluate --original-onnx 的三项漂移报告。")
    for metric, limits in (("rmse", max_rmse), ("rmse_delta", max_delta)):
        for name, limit in parse_limits(limits, errors, metric).items():
            actual = errors[name] if metric == "rmse" else errors[name] - prior[name]
            checks.append(dict(output=name, metric=metric, actual=actual, limit=limit, passed=actual <= limit))
    peaks = {o["name"]: o.get("max_abs") for o in candidate["outputs"]}
    for name, limit in parse_limits(max_abs, errors, "max_abs").items():
        actual = peaks[name]
        if type(actual) not in (float, int) or not 0 <= actual <= sys.float_info.max:
            raise ValueError(f"{name} 缺少有效的最大绝对误差。")
        if actual < errors[name] and not math.isclose(actual, errors[name], rel_tol=1e-12):
            raise ValueError(f"{name} 的最大绝对误差不能小于 RMSE。")
        checks.append(dict(output=name, metric="max_abs", actual=actual, limit=limit, passed=actual <= limit))
    if disjoint or require_tensor_disjoint:
        for label in ("candidate", "baseline"):
            if label not in data:
                continue
            run = data[label]
            overlap, basis = overlap_count(run, require_tensors=require_tensor_disjoint)
            checks.append(dict(run=label, metric="overlap_rows", basis=basis,
                               actual=overlap, limit=0, passed=overlap == 0))
    if classify:
        from .classification import summarize
        result = summarize(data.get("classification"), candidate["samples"], "baseline" in data)
        if result["output"] not in errors:
            raise ValueError("分类输出不在报告中。")
        checks.extend(_check_classes(result, min_recall, max_recall_drop))
        if max_new_errors is not None:
            if type(max_new_errors) is not int or max_new_errors < 0:
                raise ValueError("--max-new-errors 需要非负整数。")
            errors_vs_float = result["new_errors"]
            checks.append(dict(output=result["output"], metric="new_errors", against="reference",
                               actual=errors_vs_float["count"], limit=max_new_errors,
                               passed=errors_vs_float["count"] <= max_new_errors,
                               pairs=errors_vs_float["pairs"], samples=errors_vs_float["samples"]))
        for metric, limit, actual in (("top1", min_top1, result["top1"]["candidate"]),
                                      ("top1_drop", max_top1_drop, -result["vs_reference"]["top1_delta"])):
            if limit is None:
                continue
            if type(limit) not in (int, float) or not 0 <= limit <= 1:
                raise ValueError("Top-1 规则使用 0 到 1 的比例。")
            passed = actual >= limit if metric == "top1" else actual <= limit
            checks.append(dict(output=result["output"], metric=metric, actual=actual, limit=limit, passed=passed))
        if max_regressions is not None:
            if type(max_regressions) is not int or max_regressions < 0:
                raise ValueError("--max-regressions 需要非负整数。")
            against = "baseline" if "baseline" in data else "reference"
            lost = result["vs_" + against]["regressed"]
            checks.append(dict(output=result["output"], metric="regressions", against=against,
                               actual=len(lost), limit=max_regressions, passed=len(lost) <= max_regressions,
                               first_rows=lost[:10]))
    return {"passed": all(item["passed"] for item in checks), "checks": checks}
