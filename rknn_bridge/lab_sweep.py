"""Read the bundled scale experiment. Never attach test scores to an uploaded JSON."""

from functools import lru_cache
from pathlib import Path

from .json_input import read_json
from .study import decide, replay_strategy, validate_study


@lru_cache(maxsize=1)
def sweep():
    rows = read_json(Path(__file__).with_name("lab_digits.json"))["scales"]
    shared = None
    for key, record in rows.items():
        study = validate_study(record["study"])
        space = validate_study(record["space"])
        summary = record["comparison"]
        if (str(summary["scale"]) != key or summary["model_sha256"] != study["model_sha256"]
                or space["model_sha256"] != study["model_sha256"]
                or decide(study)["recommended"] != summary["selected"]):
            raise ValueError("内置实验的测试集与试验记录不匹配。")
        eq = summary["equalization"]
        verification = eq["verification"]
        size = sum(part["rows"] for part in study["splits"].values()) + summary["test_rows"]
        balanced = summary["methods"]["cle-ptq"]
        drift = eq["drift"]
        validation = study["splits"]["validation"]
        if (drift["original_sha256"] != study["model_sha256"] or drift["transformed_sha256"] != eq["model_sha256"]
                or drift["tensors_sha256"] != validation["sha256"] or drift["samples"] != validation["rows"]
                or drift["preflight"]["tensors_sha256"] != drift["tensors_sha256"]
                or drift["preflight"]["metrics"] != drift["float"] or drift["float"][0]["max_abs"] != 0
                or drift["quantization"] != drift["end_to_end"]
                or drift["end_to_end"][0]["rmse"] != balanced["validation_rmse"]):
            raise ValueError("三项漂移的模型、验证集或实测误差与对照表不一致。")
        current = (eq["model_sha256"], verification["tensors_sha256"], study["splits"],
                   summary["test_sha256"], {k: v for k, v in balanced.items() if k != "vs_ptq"})
        if (verification["rows"] != size or verification["max_abs_error"] != 0 or not eq["pairs"]
                or shared is not None and shared != current):
            raise ValueError("均衡对照的模型、输入或浮点复核不匹配。")
        shared = current
        ptq = summary["methods"]["ptq"]
        for method in summary["methods"].values():
            paired = method["vs_ptq"]
            if (method["top1"] != method["correct"] / summary["test_rows"]
                    or paired and method["correct"] != ptq["correct"] + paired["rescued"] - paired["regressed"]):
                raise ValueError("分类成绩与新增错误、纠正数量不符。")
        for strategy, replay in record["replay"].items():
            if replay != replay_strategy(space, strategy, study["budget"] - 1):
                raise ValueError("内置策略回放结果不一致。")
    return rows


def digits(scale="32"):
    rows = sweep()
    if scale not in rows:
        raise ValueError("手写数字实验没有该档位。")
    data = rows[scale]
    summary = data["comparison"]
    test = {"scale": summary["scale"], "classification": data["classification"],
            "samples": summary["test_rows"], "validation_tensors_sha256": summary["test_sha256"],
            "ordinary_ptq_correct": rows["1"]["comparison"]["methods"]["ptq"]["correct"],
            "comparison": summary, "replay": data["replay"]}
    # Scale changes only need chart values for the other seven records.
    # Full verification evidence is available from /api/study/sweep.
    chart = [{"scale": r["comparison"]["scale"], "methods": r["comparison"]["methods"]} for r in rows.values()]
    return data["study"], test, chart
