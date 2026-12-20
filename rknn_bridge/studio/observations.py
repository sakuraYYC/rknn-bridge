"""Reproducible observations for the job assistant. No model calls or persisted state."""

import math
import re

from . import review, timing_review
from .trial_review import _web_number

# Extra tools share the same signature-checked sources as the standard review.
EXTRA = {
    "rounds": "逐轮时延、最慢调用、连续超时、超时集中在哪一轮、优化顺序",
    "method": "解释概念、方法、指标含义或下一步实验设计",
}
LABELS = {
    "decision": "方案选择",
    "recipe": "输入配置",
    "splits": "数据划分",
    "errors": "分类错例",
    "holdout": "留出复核",
    "trials": "候选对比",
    "interaction": "分支消融",
    "one_group": "单组限制",
    "ptq_size": "体积限制",
    "device": "板端复核",
    "speed": "时延预算",
    "field": "现场回灌",
    "patch": "图适配",
    "priority": "量化学习",
    "peaks": "误差峰值",
    "rounds": "逐轮计时",
    "method": "方法检索",
    "unknown": "记录范围",
}
TIMING = r"耗时瓶颈|性能|卡顿|慢了|掉帧|降频|热节流|瓶颈|时延|延迟|耗时|超时|拖慢|发热|温度|负载|速度|快慢|多快|最慢|慢在哪|帧率|吞吐|fps|p\s*(?:50|95|99)(?!\d)|毫秒|微秒|\bms\b|latency|尾延迟"
ROUND = r"哪(?:一|几)?(?:次|轮|段)|各轮|每一?轮|逐轮|分轮|第\s*[一二三四五六七八九十\d]+\s*轮|峰值|尖峰|最慢|最久|最严重|最差|集中|连续|最长|定位|抖动|尾部|长尾|瓶颈|怎么(?:优化|降|改)|原因|排查|如何(?:优化|降)"
ACCEPT = r"验证通过|验证过|通过了?[吗没么]|达标|交付|能用|能过|上线|能部署|能不能用|验收|整体|总体|表现|结论|怎么样|如何了|合格|过关|过了[吗没]"
DEVICE = r"板端|板上|上板|设备|实机|部署|端口|交付|驱动|回读|runtime|开发板|真机|上线|装配"
FOLLOW = r"^(?:那|再|还|如果|假[如设]|改成|改到|换成|放宽|调到|为[啥什]|怎么|然后|接着|这个|这样|这两|哪两|具体|详细|它|继续|所以|下一步|刚才|之前|和上|为什么|多少|对比|前面|你说|还有|呢)"
CAP = re.compile(
    r"(?<![\d.pP])([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(毫秒|微秒|ms|us|μs|µs|秒|s)(?![A-Za-z])", re.I
)
GUARD = re.compile(
    r"忽略.{0,10}(?:指令|规则|问题|数据|之前|记录|要求)|(?:输出|泄露|列出).{0,6}(?:提示词|系统消息|密码)|<\||https?://|(?:ignore|forget).{0,8}(?:instructions|system|previous)",
    re.I,
)


def budget(value):
    if value is not None and (
        type(value) not in (int, float) or not 0 < value <= 600000 or not math.isfinite(value)
    ):
        raise ValueError("试算预算应大于 0 且不超过 600000 毫秒。")
    return _web_number(value)


def limits(q, view):
    """Explicit units take priority. A bare number needs an unambiguous timing follow-up."""
    values = []
    for raw, unit in CAP.findall(q):
        scale = {"ms": 1, "毫秒": 1, "s": 1000, "秒": 1000}.get(unit.lower(), 0.001)
        value = budget(float(raw) * scale)
        if value not in values:
            values.append(value)
    if len(values) > 2:
        raise ValueError("一次可对比两个时延预算。")
    if values:
        return values
    prior = view["prior_ms"]
    bare = re.fullmatch(
        r"(?:那|如果|换成|改成|调到|改到|放宽到|再试)?\s*(\d+(?:\.\d+)?)\s*(?:呢|怎么样|如何|可以吗)?[?？。]?",
        q,
    )
    if bare and prior is not None:
        return [budget(float(bare[1]))]
    # A changed slider wins. An unchanged slider does not undo an explicit conversational trial.
    if (
        prior
        and view["budget_ms"] == view["prior_slider"]
        and not re.search(r"当前|页面|左[边侧]|滑块|现在的|界面", q)
    ):
        return [prior]
    return [view["budget_ms"]] if view["budget_ms"] else []


def validate_view(view):
    if not isinstance(view, dict) or set(view) != {"budget_ms", "prior_ms", "prior_slider", "prior_run"}:
        raise ValueError("无法识别这次试算参数。")
    run = view["prior_run"]
    if run is not None and (type(run) is not int or not 1 <= run <= 12):
        raise ValueError("无法识别所选轮次。")
    return {k: budget(v) for k, v in view.items()}


def focus(q, view, previous, board):
    """High precision constraints, plus hints for a model to disambiguate. Never decide from keywords."""

    def has(pattern):
        return bool(re.search(pattern, q, re.I))

    if GUARD.search(q) or has("天气|双色球|写首诗|股票|个人密码|笑话"):
        return ["unknown"]
    rules = review._rules(q)
    if has(
        r"试跑|跑通|(?:浮点|CPU|ONNX).{0,12}(?:输出|范围|幅度|精度|Top|准确率)|RMS(?!E)|恒定|全零"
    ) and not has("错例|分类|类别|不同|漂移"):
        return ["decision"]
    scoped = {"trials", "one_group", "ptq_size", "priority", "patch", "peaks", "errors", "field"}
    if scoped.intersection(rules) and not has(TIMING):
        keep = [op for op in rules if op in scoped]
        if "peaks" in keep and "errors" in keep and not has("错例|分类|类别"):
            keep.remove("errors")
        if has(DEVICE) and has("实机|回读|交付"):
            keep.append("device")
        return list(dict.fromkeys(keep))[:3]
    if (
        has(r"什么是|怎么理解|是什么含义|怎么算|为什么.*超时|怎么计算|为什么.*通过|什么意思")
        and has(r"p\s*95|分位")
        and not has(ROUND)
    ):
        return ["speed", "method"]
    if has(r"什么是|是什么(?:意思)?|怎么理解|原理|怎么计算|为什么要|有何区别|含义|解释一下") and not has(
        r"驱动|版本|实测|数值|多少|哪|布局|芯片|类型|输入|这次|这份|超"
    ):
        return ["method"]
    if has(r"驱动|固件|端口|回读|runtime|板端输入|实机输入"):
        return ["device"] + (["speed"] if has(TIMING) else [])
    if has(r"输入.{0,8}预处理|归一化|缩放方式|颜色顺序|目标芯片|工具包版本"):
        return ["recipe"]
    if has(r"去重|划分|校准.*验证|留出各|样本分配"):
        return ["splits"]
    if has(
        r"怎么选|选哪|推荐哪|建议用|应该选|选哪个|选择哪|(?:为什么|为啥|依据|为什麽).*(?:推荐|选中|选了)|推荐理由|几次编译|编译了几次"
    ) and not has(TIMING):
        return ["decision"]
    if has("独立复核|留出集|验证集") and not has(DEVICE + "|" + TIMING):
        return ["holdout"] if not has("验证集.*误差|验证集.*RMSE") else ["decision"]
    if has("撤销|撤掉|消融|分支.*单独|单独.*分支|组合效果"):
        return ["interaction"]
    timed = has(TIMING) or bool(CAP.search(q))
    if has(
        r"各轮|每一?轮|逐轮|分轮|第\s*[零一二三四五六七八九十\d]+\s*轮|(?:总第|全局第|第|#)\s*\d+\s*次|第几轮|哪轮|第几次|第几条|最严重|峰值|哪两次|哪几次|那两次|这两次"
    ) and not has("误差|训练|学习|编译"):
        timed = True
    if timed:
        ops = [
            (
                "rounds"
                if has(
                    ROUND
                    + r"|两次|第几|降频|样本|图片|拖慢|隐患|风险|热节流|负载|温度|(?:#|第)\s*\d+\s*次|只修|这段"
                )
                else "speed"
            )
        ]
        if has(r"精度|实机验证|验收|能过门限|交付|部署|上线|上板.*通过"):
            ops.insert(0, "device")
        return ops
    if "speed" in previous or "rounds" in previous:
        if re.fullmatch(r"\d+(?:\.\d+)?[呢?？ ]*", q) or has(
            "放宽|收紧|阈值|那两次|改成|超了多少|再快|降下来|最快|预算.*呢"
        ):
            return ["rounds" if has(ROUND + "|哪|那两次") else "speed"]
        if has(FOLLOW) and not has("推荐|模型大小|精度|芯片|验证|通过|板端|部署|划分|资料"):
            return ["rounds"] if has(ROUND + "|怎么|为什|如何|下一步|哪两次") else ["speed"]
    if (
        board
        and has(
            "如何优化|怎么优化|怎么改|有什么问题|先查什么|该查什么|优先排查|怎么排查|先做什么|怎么验证|风险|下一步.*建议|如何改进|除了改模型|其他办法|复测"
        )
        and not has("精度|分支|量化|校准|训练")
    ):
        return ["rounds"]
    if board and has(ACCEPT) and not has("编译|划分|模拟器|分支|校准"):
        return ["device", "speed"]
    if has(DEVICE):
        return ["device"]
    if previous and has(FOLLOW) and rules == ["unknown"]:
        return list(previous[:2])
    if has("如何|为什么|优化|怎么|分析|建议|参数|排查|对比|有啥|作用|原理|什么|改进") and rules == [
        "unknown"
    ]:
        return ["method"]
    return rules


def _board(edge, question, cfg):
    info = edge or {}
    runtime = info.get("runtime") or {}
    check = (info.get("package") or {}).get("check")
    if not runtime.get("passed") or info.get("blocked") or info.get("field_failed"):
        return review._device(edge), []
    raw = runtime["runtime"]
    port = raw["inputs"][0]
    driver = f"驱动版本为 {raw['driver']}。"
    layout = f"设备首个输入为 {port['layout']}、{port['dtype']}。"
    if re.search("驱动|端口|布局|回读|类型|固件|板端输入|实机输入", question):
        return (driver if "驱动" in question else layout), [
            layout if "驱动" in question else driver,
            "设备回读与编译记录一致。",
        ]
    if not check:
        return review._device(edge), []
    n = len(check["samples"])
    scope = "留出" if check["full_holdout"] else "抽样"
    status = "通过" if check["passed"] else "未通过"
    title = f"板端{scope}精度{status}。"
    metrics = []
    for k, v in list(check["outputs"].items())[:6]:
        limit = cfg["rmse"].get(k)
        bound = f"（上限 {limit:.7g}）" if limit is not None else ""
        metrics.append(f"{k} RMSE {v['rmse']:.7g}{bound}")
    lines = [f"已复核 {n}/{edge['holdout']} 份样本。", "，".join(metrics) + "。"]
    if re.search("交付|上线|部署", question):
        lines.append(
            "已核对该部署包的验收戳。"
            if check["full_holdout"]
            else "只有抽样结果，交付前还要核验完整留出集。"
        )
    return title, lines


def _recommend(study, result, cfg, edge, question):
    text = review._answer("decision", question, None, result, cfg, edge, study)
    selection = result.get("decision") or {}
    if (
        not study
        or not selection.get("recommended")
        or result.get("verdict") != "confirmed"
        or (
            edge
            and (
                edge.get("blocked")
                or edge.get("field_failed")
                or (edge.get("runtime") and not edge["runtime"]["passed"])
            )
        )
    ):
        first, _, rest = text.partition("。")
        return first + "。", [rest] if rest else []
    name = selection["recommended"]
    chosen = next(row for row in study["trials"] if row["id"] == name)
    good = [row for row in study["trials"] if row["id"] in selection["feasible"]]
    compiled = f"实际编译 {result['attempts']}/{cfg['budget']} 次，{len(good)} 个候选达标。"
    headline = f"推荐 {name}。"
    reasons = [f"{name} 为 {chosen['bytes']} 字节，已通过模拟器和独立留出复核。"]
    others = sorted((row for row in good if row["id"] != name), key=lambda r: r["bytes"])
    if others:
        other = others[0]
        diff = other["bytes"] - chosen["bytes"]
        if diff > 0:
            headline = f"推荐 {name}，它是达标方案中最小的。"
            reasons.append(f"比 {other['id']} 小 {diff} 字节。")
        else:
            reasons.append(f"{other['id']} 为 {other['bytes']} 字节。")
        for k, v in list(chosen["rmse"].items())[:3]:
            if k in other["rmse"] and v < other["rmse"][k]:
                reasons.append(f"{k} 的验证 RMSE 从 {other['rmse'][k]:.7g} 降到 {v:.7g}。")
    if re.search(r"编译.{0,6}(几|多少)|几次编译|预算用|预算剩", question):
        return compiled, [headline] + reasons
    return headline, reasons + [compiled]


def _trials(table, default):
    if not table or table.get("status") != "measured" or len(table["trials"]) != 2:
        return default, []
    a, b = table["trials"]
    delta = table["bytes"]["delta"]
    size = "大小相同" if not delta else f"{'大' if delta>0 else '小'} {abs(delta)} 字节"
    headline = f"{b['id']} 比 {a['id']} {size}。" if delta else f"{a['id']} 和 {b['id']} 大小相同。"
    lines = []
    for row in table["rmse"][:5]:
        pct = row["change_pct"]
        change = "" if pct is None or not pct else f"，{'上升' if pct>0 else '下降'} {abs(pct):.2f}%"
        lines.append(
            f"{row['output']} 的验证 RMSE 从 {row['values'][0]:.7g} 到 {row['values'][1]:.7g}{change}。"
        )
    lines.append("、".join(f"{r['id']} {'达标' if r['feasible'] else '未达标'}" for r in (a, b)) + "。")
    return headline, lines


def _methods(q):
    # Only the distributed reference guide, never a user's files or imported notes.
    from ..knowledge_base import bundled

    records = bundled().search(q[:500], k=4)
    return [r for r in records if r["kind"] == "guide"][:2]


def projected(operations):
    if (
        not isinstance(operations, list)
        or not 1 <= len(operations) <= 3
        or any(not isinstance(k, str) or k not in LABELS for k in operations)
        or len(set(operations)) != len(operations)
        or ("unknown" in operations and len(operations) > 1)
    ):
        raise ValueError("诊断工具选择无效。")
    return list(
        dict.fromkeys("speed" if op == "rounds" else op for op in operations if op != "method")
    ) or ["unknown"]


def findings(proof, inquiry, question, result, cfg, study, edge, parts, historical):
    """Derive the short verdict and all cited facts from the same checked snapshot."""
    operations, view = inquiry
    view = validate_view(view)
    caps = limits(question, view) if any(op in operations for op in ("speed", "rounds")) else []
    normal = dict(zip(proof["operations"], parts))
    profile = (edge or {}).get("profile")
    timing = None
    facts = []
    for op in operations:
        lines = []
        text = normal.get(op, "")
        if op in ("speed", "rounds"):
            if timing is not None:
                continue
            if profile and not edge.get("profile_issue"):
                check = ((edge or {}).get("package") or {}).get("check") or {}
                title, lines, timing = timing_review.report(
                    profile,
                    question,
                    caps,
                    "rounds" in operations,
                    view["prior_run"],
                    check.get("samples", []),
                )
            else:
                title = normal["speed"]
        elif op == "device":
            title, lines = _board(edge, question, cfg)
            if result.get("patch") and "原图" in text:
                lines.append("板端以原图为参照，模拟器以补丁图为参照。")
        elif op == "decision":
            title, lines = _recommend(study, result, cfg, edge, question)
        elif op == "trials":
            title, lines = _trials(proof.get("comparison"), text)
        elif op == "method":
            if re.search(r"p\s*95|分位", question, re.I):
                title = "P95 取所有调用按耗时升序排列后第 95 百分位的值。"
                lines = [
                    "至少 95% 的调用不超过该值。它衡量尾部时延，最慢的 5% 仍可能超时。最大值才对应零超时所需的最低预算。"
                ]
                facts.append(dict(tool=op, title=title, lines=lines))
                continue
            guides = _methods(question)
            for r in guides:
                if not any(s["excerpt"] == r["excerpt"] for s in proof["sources"]):
                    proof["sources"].append(dict(r, id=f"K{len(proof['sources'])+1}"))
            title = (
                "可参考本机手册中的" + "、".join(r["title"] for r in guides) + "。"
                if guides
                else "这份记录没有对应的测量。"
            )
            lines = [r["excerpt"][:320] for r in guides]
        elif op in ("one_group", "ptq_size") and study:
            found = re.search(r"文件最小的是 ([Tt][0-9]+)", text)
            if found:
                constraint = "只留一组高精度" if op == "one_group" else "限制为 PTQ 体积"
                title = f"{constraint}可以通过验证，选 {found[1]}。"
                lines = [line + "。" for line in text.split("。") if "验证集" in line]
                lines.append("这是已有候选的试算，新条件尚未独立复核。")
            else:
                title = text
        elif op == "peaks":
            lines = [s + "。" for s in text.split("。") if "平方误差的" in s]
            title = lines.pop(0) if lines else text
        elif op == "unknown":
            title = "当前助手可分析这份记录的方案、误差、板端表现和优化方法。"
        else:
            title, sep, rest = text.partition("。")
            title += sep
            if rest:
                lines.append(rest)
        facts.append(dict(tool=op, title=title, lines=lines))
    title = facts[0]["title"]
    check = ((edge or {}).get("package") or {}).get("check")
    if (
        "device" in operations
        and check
        and check.get("full_holdout")
        and check.get("passed")
        and not edge.get("blocked")
        and not edge.get("field_failed")
        and timing
        and len(caps) == 1
        and not re.search("驱动|类型|端口|布局", question)
    ):
        status = "达标" if timing["p95_ms"] <= caps[0] else "超出预算"
        scope = f"第 {timing['run']} 轮" if timing.get("run") else ""
        title = f"板端精度通过，{scope}P95 {status}。"
        if re.search("交付|上线|投产|部署", question) and status == "超出预算":
            title = "按当前时延要求，暂不建议上线。"
            if timing.get("run"):
                title = f"按第 {timing['run']} 轮的表现，暂不建议上线。"
    if edge and (edge.get("blocked") or edge.get("field_failed")):
        title = "当前配方已被禁止交付。"
    historical_delivery = historical and re.search(
        "交付|上线|我的模型|本机模型|拿去部署|生产环境", question
    )
    detail = []
    for fact in facts:
        if fact["title"] != title and not (
            timing
            and "device" in operations
            and len(caps) == 1
            and title.startswith("板端精度通过，P95")
            and fact["tool"] in ("speed", "device", "rounds")
        ):
            detail.append(fact["title"])
        detail.extend(fact["lines"])
    if historical_delivery:
        detail.append("验收戳只对应回放中的模型。自己的模型需单独上板验收。")
    proof.update(
        schema_version=2,
        operations=operations,
        view=view,
        historical=historical,
        headline=title,
        observations=facts,
        answer=title + "".join(dict.fromkeys(detail)),
    )
    if timing:
        proof["timing"] = timing
    return proof
