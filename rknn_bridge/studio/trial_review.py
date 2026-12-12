"""Compare at most two rows in a checked study. Never infer missing measurements."""

import math
import re
from decimal import Decimal

from ..study import decide

TRIAL_ID = r"(?<![a-z0-9_])T[0-9]+(?![a-z0-9_])"
_REFERENCE = re.compile(
    TRIAL_ID + r"|(?<![a-z])PTQ(?![a-z])|推荐(?:的)?(?:方案|配方|候选|模型|组合|项|那组)",
    re.I | re.ASCII,
)


def _web_number(value):
    # JSON.stringify sends 0.0 and -100.0 back as 0 and -100. The evidence
    # digest distinguishes floats from ints, so emit that representation here.
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e21:
        return int(Decimal(str(value)))
    return value


def _metric(values):
    row = {"values": [_web_number(v) for v in values]}
    if len(values) == 2:
        before, after = values
        delta = after - before
        relative = (delta / before) * 100 if before else None
        row["delta"] = _web_number(delta)
        row["change_pct"] = (
            _web_number(relative) if relative is not None and math.isfinite(relative) else None
        )
    return row


def _requested(question, recommendation):
    ids = []
    for match in _REFERENCE.finditer(question):
        name = match[0].upper()
        if name == "PTQ":
            name = "T00"
        elif name.startswith("推荐"):
            name = recommendation
        if name not in ids:
            ids.append(name)
    if not ids:
        return ["T00"] + ([recommendation] if recommendation not in (None, "T00") else [])
    return ids


def compare_trials(study, question):
    """Return prose and a JSON table with the same inputs, directions and units."""
    if not study:
        return "当前任务没有已测的混合精度搜索表。需要先运行分支搜索。", {"status": "no_study"}
    decision = decide(study)
    ids = _requested(question, decision["recommended"])
    if len(ids) > 2:
        return "一次最多比较两个不同的候选，请缩小范围。", {"status": "too_many"}
    if None in ids:
        return "本次没有可推荐的方案。请用已测候选编号查询。", {"status": "no_recommendation"}
    available = {t["id"]: t for t in study["trials"]}
    for name in ids:
        if name not in available:
            return "搜索表中没有这个候选编号，无法比较。", {"status": "unknown_trial"}
        if "error" in available[name]:
            return f"{name} 编译或评估失败，没有可比较的测量。", {"status": "failed", "id": name}

    rows = [available[i] for i in ids]
    n = study["splits"]["validation"]["rows"]
    sizes = _metric([r["bytes"] for r in rows])
    outputs = [{"output": key, **_metric([r["rmse"][key] for r in rows])} for key in rows[0]["rmse"]]
    table = {
        "status": "measured",
        "split": "validation",
        "samples": n,
        "trials": [
            {
                "id": r["id"],
                "groups": [study["groups"][i]["name"] for i in r["groups"]],
                "feasible": r["id"] in decision["feasible"],
            }
            for r in rows
        ],
        "bytes": sizes,
        "rmse": outputs,
    }
    labels = [
        t["id"] + ("（普通 PTQ）" if t["id"] == "T00" else " ") + ("达标" if t["feasible"] else "未达标")
        for t in table["trials"]
    ]
    lines = [f"搜索时的验证集共 {n} 份，" + "、".join(labels) + "。"]
    if len(rows) == 2:
        lines.append(
            f"从 {ids[0]} 到 {ids[1]}，模型由 {sizes['values'][0]} 变为 {sizes['values'][1]} 字节（{sizes['delta']:+d}）。"
        )
    else:
        lines.append(f"模型大小 {sizes['values'][0]} 字节。")
    for metric in outputs[:8]:
        text = f"{metric['output']} RMSE " + " → ".join(f"{value:.7g}" for value in metric["values"])
        if "delta" in metric:
            pct = metric["change_pct"]
            change = f"，{pct:+.2f}%" if pct is not None else ""
            text += f"（变化 {metric['delta']:+.7g}{change}）"
        lines.append(text + "。")
    if len(outputs) > 8:
        lines.append("完整输出见证据表。")
    lines.append("以上为选优记录，不代表留出集或实机验收。")
    return "".join(lines), table
