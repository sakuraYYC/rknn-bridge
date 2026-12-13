"""Chinese schema for small local routers. Hints are optional and never become measurements."""

import os
import re

from .. import lab_help
from ..json_input import parse_json

TITLES = {
    "recipe": "目标芯片和输入预处理",
    "decision": "推荐判定与编译预算",
    "splits": "数据去重和数据集划分",
    "errors": "分类错例和样本编号",
    "patch": "图改写和补丁节点",
    "priority": "学习排序与分支命中",
    "holdout": "独立留出复核误差",
    "peaks": "平方误差占比",
    "trials": "候选编号及普通PTQ对比",
    "interaction": "单独保留及撤销分支",
    "one_group": "只留一个头的限制",
    "ptq_size": "体积不能超过PTQ的限制",
    "device": "板端回读精度和交付",
    "field": "现场回灌和新样本",
    "speed": "速度延迟FPS和超时",
    "unknown": "无关问题",
    "schedule": "调度和核心分配",
    "timeouts": "总时延P95和超时次数",
    "queue": "排队和等待",
    "pairs": "同核分核交替对比",
    "startup": "启动首轮",
    "budget": "假设修改毫秒预算",
}


def enabled(name):
    aliases = os.environ.get("RKNN_COMPACT_MODELS", "").split(",")
    return bool(re.search(r"(^|/)deepseek-r1([:.-]|$)", name, re.I) or name in aliases)


def route(question, model, catalog, hints, *, multiple=True):
    if multiple:
        hints = [k for k in hints if k != "decision" or len(hints) == 1 or "编译" in question]
        if "holdout" in hints and "peaks" in hints:
            hints.remove("holdout")
    mapping = {TITLES[k]: k for k in catalog}
    options = "、".join(mapping)
    related = "、".join(TITLES[k] for k in hints)
    element = {"type": "string", "enum": list(mapping)}
    field = {"type": "array", "minItems": 1, "maxItems": 3, "items": element} if multiple else element
    schema = {
        "type": "object",
        "required": ["分类"],
        "additionalProperties": False,
        "properties": {"分类": field},
    }
    order = "一个问题只选一类，只有明确提出多个不同问题时才选择多类。" if multiple else "只选择一个分类。"
    system = f"将用户的提问归入最符合的分类。{order}如果与模型部署实验无关，选择无关问题。只输出JSON格式。分类有：{options}。"
    text = f"问题：{question}\n检索到的相关分类：{related}。\n输出分类："
    reply = lab_help.chat(model, system, text, schema)
    result = parse_json(reply.pop("answer"))
    if not isinstance(result, dict) or set(result) != {"分类"}:
        raise ValueError("未收到有效的分类结果。")
    values = result["分类"] if multiple else [result["分类"]]
    if (
        not isinstance(values, list)
        or not 1 <= len(values) <= 3
        or any(not isinstance(t, str) or t not in mapping for t in values)
    ):
        raise ValueError("分类不在当前任务的工具清单中。")
    selected = list(dict.fromkeys(mapping[t] for t in values))
    if "unknown" in selected and len(selected) > 1:
        raise ValueError("无法判定问题是否与当前实验相关。")
    return {**reply, "tools": selected, "router": "compact", "hints": hints}
