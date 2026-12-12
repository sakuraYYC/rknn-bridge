"""Only compute deltas when two runs answer the same measurement question."""

from ..json_input import read_json
from .bundle import artifact_path


def _class_delta(a, b):
    if not a or not b:
        return None
    if any(a[k] != b[k] for k in ("output", "classes", "reference", "truth")):
        return {"reason": "两次评估的分类输出、浮点预测或真实标签不同，未比较错例。"}
    fixed, lost = [], []
    for i, (y, old, new) in enumerate(zip(a["truth"], a["candidate"], b["candidate"], strict=True), 1):
        if old == y != new:
            lost.append(i)
        elif old != y == new:
            fixed.append(i)
    return {"rescued": fixed, "regressed": lost, "delta": (len(fixed) - len(lost)) / len(a["truth"])}


def _report(task, result, part):
    name = "report.json" if result["action"] == "evaluate" else part + ".json"
    return read_json(artifact_path(task, result, name))


def compare(jobs, left, right):
    if left == right:
        raise ValueError("请选择两个不同的任务。")
    folder_a, a = jobs.result(left)
    folder_b, b = jobs.result(right)
    if folder_a.parent != folder_b.parent:
        raise ValueError("仅支持同一项目内的任务对照。")
    result = {"left": left, "right": right, "parts": {}, "reasons": []}
    for key, label in (("model_sha256", "原始模型"), ("image_id", "SDK 镜像")):
        if a.get(key) != b.get(key):
            result["reasons"].append(label + "不同")
    for key, label in (
        ("target", "目标芯片"),
        ("inputs", "输入形状"),
        ("mean_values", "均值"),
        ("std_values", "标准差"),
    ):
        if a["plan"].get(key) != b["plan"].get(key):
            result["reasons"].append(label + "不同")
    if result["reasons"]:
        return result
    for part in ("validation", "holdout"):
        if part not in a or part not in b:
            continue
        x, y = a[part], b[part]
        title = "验证" if part == "validation" else "留出"
        if x["tensor_sha256"] != y["tensor_sha256"] or x["samples"] != y["samples"]:
            result["reasons"].append(title + "张量或顺序不同")
            continue
        ra, rb = _report(folder_a, a, part), _report(folder_b, b, part)
        if ra["model_sha256"] != rb["model_sha256"] or set(x["rmse"]) != set(y["rmse"]):
            result["reasons"].append(title + "的浮点参照图或输出列表不同")
            continue
        result["parts"][part] = {
            "samples": x["samples"],
            "tensor_sha256": x["tensor_sha256"],
            "outputs": [
                {"name": key, "left": value, "right": y["rmse"][key], "delta": y["rmse"][key] - value}
                for key, value in x["rmse"].items()
            ],
            "classification": _class_delta(ra.get("classification"), rb.get("classification")),
        }
    if not result["parts"] and not result["reasons"]:
        result["reasons"].append("两次任务缺少共同的评估集。请先做两次编译评估或分支搜索。")
    return result
