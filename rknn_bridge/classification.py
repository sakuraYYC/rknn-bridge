"""Paired Top-1 measurements for a labelled, single-example classifier output."""

from collections import Counter
from pathlib import Path

from .json_input import read_json


def read_labels(path, manifest, plan):
    spec = read_json(path)
    if (not isinstance(spec, dict) or set(spec) != {"schema_version", "output", "labels"}
            or type(spec["schema_version"]) is not int or spec["schema_version"] != 1):
        raise ValueError("分类标注需要 schema_version=1、output 和 labels。")
    name, labels = spec["output"], spec["labels"]
    port = next((o for o in plan["outputs"] if o["name"] == name), None)
    if not port or not isinstance(labels, dict):
        raise ValueError("标注需指定已有的分类输出，labels 须按验证清单中的样本路径索引。")
    rows = [" ".join(line.split()) for line in Path(manifest).read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]
    if len(rows) != len(labels) or set(rows) != labels.keys():
        raise ValueError("标注键必须与验证清单逐行对应，不可缺失、重复或多出。")
    if any(type(label) is not int or label < 0 for label in labels.values()):
        raise ValueError("分类标签须为从 0 开始的非负整数。")
    shape = port["shape"]
    if shape and all(type(d) is int for d in shape):
        dims = [d for d in shape if d != 1]
        if len(dims) != 1 or dims[0] < 2 or (len(shape) > 1 and shape[0] != 1):
            raise ValueError("分类输出需为单样本类别向量，如 [1,C]。")
        if any(v >= dims[0] for v in labels.values()):
            raise ValueError("分类标签超出输出类别数。")
    return name, [labels[row] for row in rows]


def _comparison(truth, before, after):
    changed, rescued, regressed = [], [], []
    for index, (label, a, b) in enumerate(zip(truth, before, after, strict=True), 1):
        if a != b:
            changed.append(index)
            if a == label:
                regressed.append(index)
            elif b == label:
                rescued.append(index)
    return {"changed": changed, "rescued": rescued, "regressed": regressed,
            "top1_delta": (len(rescued) - len(regressed)) / len(truth)}


def new_errors(data):
    """Identity is the one-based position in the fingerprinted input manifest."""
    groups, samples = {}, []
    for i, (truth, fp, quant) in enumerate(zip(data["truth"], data["reference"], data["candidate"], strict=True), 1):
        if truth == fp and fp != quant:
            groups.setdefault((fp, quant), []).append(i)
            samples.append(i)
    return {"count": len(samples), "samples": samples,
            "pairs": [{"float": fp, "quantized": quant, "samples": ids}
                      for (fp, quant), ids in sorted(groups.items())]}


def prediction_rows(data):
    return [{"sample": i, "truth": y, "float": a, "quantized": b}
            for i, (y, a, b) in enumerate(zip(data["truth"], data["reference"], data["candidate"], strict=True), 1)]


def _recalls(data, keys):
    """Group by true label. Never allocate a dense matrix from an imported class count."""
    truth, reference, candidate = data["truth"], data["reference"], data["candidate"]
    support = Counter(truth)
    hits = {k: Counter(y for y, p in zip(truth, data[k], strict=True) if y == p) for k in keys}
    regressed, first = Counter(), {}
    for row, (y, before, after) in enumerate(zip(truth, reference, candidate, strict=True), 1):
        if before == y and after != y:
            regressed[y] += 1
            first.setdefault(y, {"row": row, "predicted": after})
    rows = []
    for label, count in sorted(support.items()):
        correct = {k: hits[k][label] for k in keys}
        lost = correct["reference"] - correct["candidate"]
        rows.append({"label": label, "samples": count, "correct": correct,
                     "recall": {k: n / count for k, n in correct.items()},
                     "vs_reference": {"recall_drop": lost / count, "regressed": regressed[label],
                                      "rescued": regressed[label] - lost, "first_regression": first.get(label)}})
    return rows


def summarize(data, samples, baseline):
    """Recompute every rate from matched rows, even for an imported report."""
    if (not isinstance(data, dict) or type(data.get("classes")) is not int or data["classes"] < 2
            or not isinstance(data.get("output"), str) or not data["output"]):
        raise ValueError("请检查分类输出名和类别数。")
    keys = ["truth", "reference", "candidate"]
    if baseline:
        keys.append("baseline")
    elif "baseline" in data:
        raise ValueError("分类预测与基线报告不一致。")
    for key in keys:
        values = data.get(key)
        if (not isinstance(values, list) or len(values) != samples or
                any(type(v) is not int or not 0 <= v < data["classes"] for v in values)):
            raise ValueError("分类标签或预测超出类别范围，或样本数不一致。")
    truth = data["truth"]
    correct = {k: sum(a == b for a, b in zip(truth, data[k], strict=True)) for k in keys[1:]}
    return {
        "output": data["output"], "classes": data["classes"], "correct": correct,
        "top1": {k: v / samples for k, v in correct.items()},
        "per_class": _recalls(data, keys[1:]),
        "new_errors": new_errors(data),
        **{"vs_" + k: _comparison(truth, data[k], data["candidate"]) for k in keys if k in ("baseline", "reference")},
    }


def attach(report, name, labels):
    current = report["candidate"].pop("predictions")
    data = {"output": name, "classes": current["classes"], "truth": labels,
            "reference": current["reference"], "candidate": current["observed"]}
    if "baseline" in report:
        prior = report["baseline"].pop("predictions")
        if current["reference"] != prior["reference"] or current["classes"] != prior["classes"]:
            raise ValueError("两次 ONNX 分类结果不一致，请检查输入和随机算子。")
        data["baseline"] = prior["observed"]
    stats = summarize(data, report["candidate"]["samples"], "baseline" in report)
    report["classification"] = {**data, **stats, "predictions": prediction_rows(data)}
    report["classification_gate"] = {"max_new_errors": 0,
                                     "status": "rejected" if stats["new_errors"]["count"] else "passed"}
