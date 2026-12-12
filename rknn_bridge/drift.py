"""Validate a three-way ONNX / transformed ONNX / RKNN error comparison."""

import math
import re
import sys

from .equalize import MAX_FLOAT_DRIFT
from .json_input import canonical_digest

STAGES = ("float", "quantization", "end_to_end")
METRICS = ("mae", "rmse", "max_abs")


def _valid_number(value):
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max


def _metric(row, source, samples):
    if (row["name"] != source["name"] or type(row["elements"]) is not int
            or row["elements"] < samples or row["elements"] != source["elements"]
            or not all(_valid_number(row[key]) for key in METRICS)):
        raise ValueError("漂移输出的元素数、名称或数值无效。")
    mae, rmse, peak = (row[key] for key in METRICS)
    for lo, hi in ((mae, rmse), (rmse, peak), (peak / math.sqrt(row["elements"]), rmse)):
        if lo > hi and not math.isclose(lo, hi, rel_tol=1e-10):
            raise ValueError("漂移记录中的 MAE、RMSE、最大绝对误差相互矛盾。")
    return {key: row[key] for key in ("name", *METRICS)}


def summarize_drift(report):
    """Check model and tensor bindings, the fixed gate and the three norm inequalities.

    PC preflight and the SDK worker can use different ORT versions. Check each
    float comparison against the same absolute limit, without requiring bit equality.
    """
    try:
        run, data = report["candidate"], report["drift"]
        samples, outputs = run["samples"], run["outputs"]
        proof = data["preflight"]
        names = [out["name"] for out in outputs]
        if ("baseline" in report or not outputs or type(samples) is not int or samples < 1
                or type(data["samples"]) is not int or type(proof["rows"]) is not int
                or samples != data["samples"] or samples != proof["rows"] or names != proof["outputs"]
                or len(set(names)) != len(names) or proof["backend"] != "ONNX Runtime CPU"
                or proof["limit"] != MAX_FLOAT_DRIFT
                or not all(re.fullmatch("[0-9a-f]{64}", data[k]) for k in
                           ("original_sha256", "transformed_sha256", "tensors_sha256"))
                or report["model_sha256"] != data["transformed_sha256"]
                or report["validation_tensors_sha256"] != data["tensors_sha256"]
                or proof["tensors_sha256"] != data["tensors_sha256"]):
            raise ValueError("三项漂移与预检的模型、张量、输出、样本数或阈值不符。")
        stages = {key: data[key] for key in STAGES}
        stages["preflight"] = proof["metrics"]
        result = {"samples": samples, "limit": MAX_FLOAT_DRIFT, "binding": canonical_digest(
            [data["original_sha256"], data["transformed_sha256"], data["tensors_sha256"]])}
        for key, rows in stages.items():
            if not isinstance(rows, list) or len(rows) != len(outputs):
                raise ValueError("漂移拆账需要全量输出。")
            result[key] = [_metric(row, source, samples) for row, source in zip(rows, outputs, strict=True)]
        maximum = max(r["max_abs"] for r in result["preflight"])
        if (not _valid_number(proof["max_abs_error"]) or maximum != proof["max_abs_error"]
                or maximum > MAX_FLOAT_DRIFT or any(v["max_abs"] > MAX_FLOAT_DRIFT for v in result["float"])):
            raise ValueError("浮点漂移超限或预检不一致。")
        for i, output in enumerate(outputs):
            if _metric(output, output, samples) != result["quantization"][i]:
                raise ValueError("量化漂移与候选模型的评估指标不一致。")
            for key in METRICS:
                # Each pair of points among the three outputs defines a distance.
                # These distances obey the triangle inequality, not additivity.
                a, b, c = sorted(result[stage][i][key] for stage in STAGES)
                if c > a + b and not math.isclose(c, a + b, rel_tol=1e-10):
                    raise ValueError("浮点、量化和端到端漂移不符合三角不等式。")
        return result
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("请检查漂移记录中的预检与三项对照指标。") from exc
