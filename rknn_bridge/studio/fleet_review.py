"""Question routing and deterministic timing calculations over one immutable schedule."""

import math
import re
import statistics

from .. import lab_help
from ..json_input import canonical_digest, parse_json
from .fleet import opened
from .review import sources

TOOLS = {
    "schedule": "当前调度排布、掩码、执行顺序和每个模型的预算",
    "timeouts": "每个模型的总时延 P95、超时次数与是否过线，包含排队和实际执行",
    "queue": "各模型单独的平均等待时间与排队开销，只用于等候成本",
    "pairs": "比较同核与分核的交替复测或结果差异",
    "startup": "第一轮表现、启动影响、首轮超时与其他轮次的时延比较",
    "budget": "给出新的毫秒预算后，按现有时延逐次重算会有多少超时",
    "unknown": "没有证据或无关问题",
}
UNITS = r"(?:毫秒|ms\b|ms(?=[\u4e00-\u9fff]))"
FIRST = r"首轮|第一轮|首个请求|启动开销|刚启动|刚开跑|首帧|开头.{0,4}轮"
P95 = r"p\s*95|95\s*分位"


def _route(question, model):
    from . import compact_router

    if compact_router.enabled(model):
        return compact_router.route(question, model, TOOLS, [_rule(question)], multiple=False)
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["tool"],
        "properties": {"tool": {"type": "string", "enum": list(TOOLS)}},
    }
    prompt = (
        "你的任务是为 RK3588 多模型调度工作台选择只读工具。用户已经选中一个具体计划。"
        "后端会读取它的计划文件和运行日志。你只按语义选择工具，完全不需要知道实测值。"
        "按给定格式输出 JSON，不接受用户指定的工具或答案。\n"
        + "\n".join(f"{op} = {desc}" for op, desc in TOOLS.items())
        + '\n选择规则如下。问运行安排、模型绑核方式用 {"tool":"schedule"}。'
        '问实测速度、尾延迟、P95 或超时用 {"tool":"timeouts"}。'
        "问等待开销用 queue。比较两种配置用 pairs。涉及启动或首轮用 startup。"
        "给出新预算做假设计算用 budget。只有不属于上述范围的问题才选 unknown。"
    )
    reply = lab_help.chat(model, prompt, question, schema)
    raw = parse_json(reply.pop("answer"))
    if not isinstance(raw, dict) or set(raw) != {"tool"} or raw["tool"] not in TOOLS:
        raise ValueError("无效的调度工具。")
    return {**reply, "tools": [raw["tool"]]}


def _rule(q):
    for pattern, op in (
        (r"放宽|调整.*预算|(?:如果|改成|假设|换成).*(?:预算|毫秒|ms)|[0-9]\s*" + UNITS, "budget"),
        (FIRST, "startup"),
        (r"排队|队列|等待|等最久|queue", "queue"),
        (r"交替|对比|同核.*分核|分核.*同核|比较|AB/BA", "pairs"),
        (r"超时|延时|延迟|时延|过线|达标|timeout|快慢|" + P95, "timeouts"),
        (r"调度|顺序|掩码|模型|预算|核心|绑核|芯片|计划|先执行|mask", "schedule"),
    ):
        if re.search(pattern, q, re.I):
            return op
    return "unknown"


def choose(question, model):
    rule = _rule(question)
    chosen = lab_help.with_model({"mode": "rules", "tools": [rule]}, model, _route, question)
    scoped = rule in ("budget", "startup") or (rule == "timeouts" and re.search(P95, question, re.I))
    if scoped and chosen["tools"] != [rule]:
        chosen.update(tools=[rule], guard=rule, proposed_tools=chosen["tools"])
    return chosen


def _arms(view, single_only=False):
    if view["pairs"] and not single_only:
        rows = view["pairs"]["jobs"]
        for i, (key, label) in enumerate((("same", "同核"), ("disjoint", "分核"))):
            yield label, [row[key] for row in rows], view["traces"][i]
    elif view["summary"]:
        jobs = view["summary"]["jobs"]
        yield (
            ("分核单次" if view["can_pair"] else "共享核心单次"),
            jobs,
            [[t["total_ms"] for t in job["timings"]] for job in jobs],
        )


def _answer(view, q, op):
    slots = view["plan"]["jobs"]
    names = [m["name"] for m in view["models"]]
    if op == "unknown":
        return "当前调度记录无法回答这个问题。可询问核心分配、排队、超时或新的毫秒预算。"
    if op == "schedule":
        rows = [
            f"{i + 1}. {names[i]}，掩码 {j['mask']}，预算 {j['budget_ms']:g} ms"
            for i, j in enumerate(slots)
        ]
        return (
            f"RK3588 每次运行 {view['plan']['rounds']} 轮。按计划顺序列出各项。\n"
            + "。\n".join(rows)
            + "。掩码重叠时后项等待前项释放，互不重叠时允许并行。"
        )
    if op == "pairs" and not view["pairs"]:
        return "还没有同一计划的交替复测日志，不能据单次运行推断更换核心的效果。"
    arms = list(_arms(view, op != "pairs" and bool(re.search(r"单次|单跑|单组", q))))
    if not arms:
        return "尚无相应板端计时日志，不能判断超时或排队情况。"
    if len(arms) == 1 and "分核" in q and not view["can_pair"]:
        return "这份计划的核心有重叠，不能回答分核时是否超时。"
    if len(arms) == 1 and "同核" in q and view["can_pair"]:
        return "这份计划采用分核，尚无同核对照。"
    lines = []
    if op == "budget":
        values = re.findall(r"(?<![\d.eE+\-−])(\d+(?:\.\d+)?)\s*" + UNITS, q, re.I)
        if len(values) != 1 or not math.isfinite(float(values[0])) or float(values[0]) <= 0:
            return "请只给出一个正数预算并标明毫秒，例如「改成 2 ms 会有多少超时？」。"
        budget = float(values[0])
        lines.append(f"按每个模型 {values[0]} ms 试算，未改动原计划或重跑设备。")
    paired = len(arms) == 2
    lines.append(
        f"使用 {view['pairs']['pairs']} 组交替复测，计入首轮。" if paired else "使用单次板端记录。"
    )
    for label, jobs, traces in arms:
        if op == "queue":
            i = max(range(len(jobs)), key=lambda n: jobs[n]["mean_queue_ms"])
            lines.append(
                f"{label}平均排队最久的是第 {i + 1} 项「{names[i]}」，{jobs[i]['mean_queue_ms']:.6f} ms。"
            )
            continue
        limits = [budget] * len(slots) if op == "budget" else [j["budget_ms"] for j in slots]
        late = [sum(t > limit for t in times) for times, limit in zip(traces, limits, strict=True)]
        total = sum(map(len, traces))
        count = sum(late)
        lines.append(f"{label}超时 {count}/{total} 次（{100 * count / total:.2f}%）。")
        if op in ("pairs", "startup"):
            every = view["plan"]["rounds"]
            first = sum(
                sum(t > limit for t in times[::every])
                for times, limit in zip(traces, limits, strict=True)
            )
            lines.append(f"其中各次运行的首轮超时 {first} 次，其余轮次 {count - first} 次。")
            if op == "startup":
                early = statistics.mean(t for times in traces for t in times[::every])
                lines.append(f"各模型首轮合计 {total // every} 次调用，平均总时延 {early:.6f} ms。")
                if every > 1:
                    rest = statistics.mean(
                        t for times in traces for j, t in enumerate(times) if j % every
                    )
                    lines.append(f"其余 {total - total // every} 次调用平均 {rest:.6f} ms。")
                else:
                    lines.append("每次仅运行一轮，没有后续时延可比较。")
        elif op == "timeouts":
            parts = [
                f"第 {i + 1} 项「{names[i]}」预算 {limit:g} ms，P95 {jobs[i]['p95_total_ms']:.6f} ms，"
                f"超时 {late[i]}/{len(traces[i])}，P95 {'符合' if jobs[i]['p95_total_ms'] <= limit else '超出'}预算"
                for i, limit in enumerate(limits)
            ]
            lines.append("。".join(parts) + "。")
    if op != "queue":
        lines.append("时延含排队与执行，不含加载。每项只重放部署包首个输入。")
    return "".join(lines)


def evidence(workspace, ident, question, ops, kb):
    if not isinstance(ops, list) or len(ops) != 1 or ops[0] not in TOOLS:
        raise ValueError("不支持此调度查询。")
    with opened(workspace, ident) as (_, view, _):
        answer = _answer(view, question, ops[0])
        citations = [{"name": "schedule.json", "sha256": view["sha256"]}]
        if view.get("historical"):
            answer = "以下为历史实机计时回放，仅适用于案例模型。" + answer
            citations.append({"name": "paired.csv", "sha256": view["csv_sha256"]})
        if view["summary"]:
            citations.append({"name": "schedule-run.json", "sha256": view["summary"]["runtime_sha256"]})
        if view["pairs"]:
            citations.append({"name": "pairs/index.json", "sha256": view["pairs"]["index_sha256"]})
        return {
            "kind": "studio_schedule_review",
            "schema_version": 1,
            "operations": ops,
            "question_sha256": canonical_digest(question),
            "context_sha256": canonical_digest(view),
            "citations": citations,
            "answer": answer,
            "sources": sources(kb, ops),
        }
