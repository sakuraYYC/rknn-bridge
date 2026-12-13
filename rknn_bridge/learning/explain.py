"""Read-only experiment tools. A router chooses the operation, never the numeric inputs or the verdict."""

import re
import unicodedata

TOOLS = {
    "learn_bases": ("底座实编对比", "六款底座首次命中各有多少？"),
    "learn_upgrade": ("新旧版本与退步案例", "为什么 DeepSeek 继续训练后没有启用第二轮？"),
    "learn_graph": ("按图号查分支", "图 1105 的首选分支换成了哪一组？"),
    "learn_board": ("板端输入与实测性能", "板上测到的 P95 是 DeepSeek 语言模型的速度吗？"),
}
EVIDENCE = {
    "learn_bases": "各首轮底座在相同新图上的首选命中、预算内误差比和整批主机耗时，可按整批秒数上限筛选。",
    "learn_upgrade": "同一模型训练前后或多轮训练的差异、原来命中后来失误的图号、是否退步与升级结论。",
    "learn_graph": "按图号查询两批实编中各版本选择的分支组合、收益、预算和是否命中。",
    "learn_board": "开发板的实机性能、输入张量布局与类型、留出误差，区分主机助手和板上运行的 RKNN 图。",
}


def facts():
    from . import matrix

    data = matrix.bundled()
    rows = data["rows"]
    child = next(row for row in rows if row["parent"])
    return {
        "learn_bases": (
            "paired.json",
            [
                {
                    k: row[k]
                    for k in (
                        "name",
                        "version",
                        "control",
                        "guided",
                        "budget",
                        "models",
                        "better",
                        "equal",
                        "worse",
                    )
                }
                for row in rows
                if not row["parent"]
            ],
        ),
        "learn_upgrade": (
            "paired.json + recheck.json",
            {
                "check": child["validation_hits"],
                "parent": child["parent"],
                "version": child["version"],
                "passed": data["upgrade_passed"],
                "batches": [
                    {k: row[k] for k in ("upgrade", "lost_seeds", "models")}
                    for row in (child, data["confirmation"]["rows"][-1])
                ],
            },
        ),
        "learn_graph": (
            "paired.json + recheck.json",
            [
                {k: r[k] for k in ("name", "version", "parent", "rows")}
                for r in rows + data["confirmation"]["rows"]
            ],
        ),
        "learn_board": ("paired.json", data["board"]),
    }


def intent(question):
    text = unicodedata.normalize("NFKC", question)
    for op, pattern in (
        ("learn_bases", r"整批.*(?:秒|分钟)|(?:秒|分钟).*整批"),
        (
            "learn_board",
            r"板上|上板|板端|开发板|板子|块板|板卡|实机|硬件|真机|NPU|P95|端侧|输入布局|张量排列|生成速度|每秒.{0,10}token|毫秒",
        ),
        ("learn_graph", r"图号|(?:图|种子|#|seed)\s*#?\s*\d|第\s*\d+\s*张图|首选分支"),
        (
            "learn_upgrade",
            r"升级|权重|新增训练|第[2二][轮版]|两轮|两批|丢[失掉]|退步|启用|回滚|复验|(?:继续|增量|追加|接着|多|再|加)(?:训|练|学)|新旧|版本.{0,10}对比|(?:新|旧|前|后|本轮).{0,4}版本",
        ),
        (
            "learn_bases",
            r"底座|首组|首轮|命中|平均误差比|整批|秒以内|谁更|排名|排序器|实编对比|哪款|哪一个模型|横向|敏感度|(?:跨|不同|各个|多个)模型",
        ),
    ):
        if re.search(pattern, text, re.I):
            return op
    return None


def in_scope(question):
    """A small router may always pick the first tool. Abstain before sending unrelated requests."""
    text = unicodedata.normalize("NFKC", question)
    if any(value != "3588" for value in re.findall(r"\bRK(\d{4})", text, re.I)):
        return False
    if re.search(r"显存|功耗|能耗|电量|温度|售价|参数量|训练耗时|内存占用", text):
        return False
    return bool(
        intent(text)
        or re.search(
            r"编译|分支|高精度|量化|挑.{0,5}组合|吞吐|部署包|实测|训练|权重|留出|误差|检验|适配器|RK3588|RMSE|LoRA|PTQ",
            text,
            re.I,
        )
    )


def _bases(rows, q):
    # Numerical arguments are parsed in the user's question, not returned by the LLM.
    limit = None
    matches = re.findall(r"(?<![\d.\-])(\d{1,6}(?:\.\d{1,3})?)\s*(?:秒|s\b)", q, re.I)
    if matches or re.search(r"\d\s*(?:秒|s\b|ms\b|毫秒|分钟|%)", q, re.I):
        if (
            len(matches) != 1
            or not re.search(r"不超过|以内|最多|至多|上限|≤|<=", q)
            or re.search(r"额外|增量|每张|单图|多花|多用|比对照|低于|至少|毫秒|分钟|%", q)
        ):
            raise ValueError("只支持整批主机耗时上限，例如“整批不超过 95 秒，哪款底座命中最多？”")
        limit = float(matches[0])
    leaders = sorted(
        (r for r in rows if limit is None or r["guided"]["seconds"] <= limit),
        key=lambda r: (-r["guided"]["hits"], r["guided"]["mean_best_relative"]),
    )
    ref = rows[0]
    text = f"首轮对照使用相同的 {ref['models']} 张新图，每种策略编译 {ref['budget']} 次。敏感度命中 {ref['control']['hits']} 次。"
    if limit is not None:
        text += f"按这次主机整批用时不超过 {limit:g} 秒筛选。"
    if not leaders:
        return text + "没有满足条件的底座。", [
            ("最短整批用时", f"{min(r['guided']['seconds'] for r in rows):.3f} 秒")
        ]
    top = leaders[0]
    text += f"按命中数降序、平均误差比升序排列，{top['name']} 排在首位，命中 {top['guided']['hits']}/{top['models']}。"
    text += "合成图结果不能推断其他任务的准确率或设备吞吐。"
    items = []
    for row in leaders:
        m = row["guided"]
        items.append(
            (
                row["name"],
                f"{m['hits']}/{row['models']} · 误差比 {m['mean_best_relative']:.4f} · 整批 {m['seconds']:.3f} 秒",
            )
        )
    return text, items


def _upgrade(data):
    test = data["check"]
    text = f"DeepSeek 第二轮离线复测命中从 {test['previous']} 增至 {test['candidate']}。"
    items = [("版本", data["parent"][:8] + " → " + data["version"][:8])]
    for name, batch in zip(("首批实编", "独立复验"), data["batches"], strict=True):
        u = batch["upgrade"]
        a, b = u["previous"], u["candidate"]
        text += (
            f"{name}从 {a['hits']} 降至 {b['hits']} 次。"
            if b["hits"] < a["hits"]
            else f"{name}从 {a['hits']} 变为 {b['hits']} 次。"
        )
        items.extend(
            [
                (name + " · 首组命中", f"{a['hits']} → {b['hits']} / {batch['models']}"),
                (
                    name + " · 预算内平均误差比",
                    f"{a['mean_best_relative']:.4f} → {b['mean_best_relative']:.4f}",
                ),
                (name + " · 丢失命中的图号", "、".join(map(str, batch["lost_seeds"])) or "无"),
            ]
        )
    text += "要求每批命中数不减且平均误差比不升。" + (
        "两批均通过。" if data["passed"] else "第二轮未通过，保留首轮。"
    )
    return text, items


def _pair(row):
    return " + ".join(map(str, row["pair"]))


def _graph(data, q):
    found = re.findall(r"(?:图号?|种子|#|seed)\s*#?\s*(\d+)|第\s*(\d+)\s*张图", q, re.I)
    ids = {int(a or b) for a, b in found}
    if q and (len(ids) != 1 or re.search(r"\b\d+\s*(?:、|至|到|,|和|与|-)\s*\d", q)):
        raise ValueError("请一次指定一张图的完整编号，例如图 1105。")
    seed = next(iter(ids), 1105)
    hits = [(r, row) for r in data for row in r["rows"] if row["seed"] == seed]
    if not hits:
        raise ValueError("两批实编都没有这个图号。请查阅已测图的编号。")
    first = hits[0][1]
    text = f"图 {seed} 的编译预算是 {first['budget']}，敏感度首选 {_pair(first['control'])}。"
    items = [("图 SHA-256", first["model_sha256"])]
    for r, row in hits:
        name = r["name"] + (" 第二轮" if r["parent"] else " 首轮")
        choice = row["guided"]
        decision = "命中" if choice["hit"] else "未命中"
        if r["name"].startswith("DeepSeek"):
            text += f"{name}选择 {_pair(choice)}，{decision}。"
        items.append((name, f"{_pair(choice)} · 首选收益 {choice['gain']:.2%} · {decision}"))
    return text + "编号从 0 开始。未编译的组合没有实测收益。", items


def render(op, data, question):
    q = unicodedata.normalize("NFKC", question)
    if op == "learn_bases":
        return _bases(data, q)
    if op == "learn_upgrade":
        return _upgrade(data)
    if op == "learn_graph":
        return _graph(data, q)
    if op == "learn_board":
        seeds = re.findall(r"(?:图号?|种子|#|seed)\s*#?\s*(\d+)", q, re.I)
        if any(int(i) != data["seed"] for i in seeds):
            raise ValueError("当前板端记录只覆盖图 " + str(data["seed"]) + "。")
        port = data["ports"]["inputs"][0]
        text = (
            f"RK3588 执行的是图 {data['seed']} 的 RKNN 小模型。DeepSeek 在主机上选分支，"
            f"这份记录没有语言模型的板端 token 速度。小图 {data['timing']['calls']} 次推理的 "
            f"P95 为 {data['timing']['p95_ms']:.6f} 毫秒。计时从准备好的输入到取得输出。"
        )
        return text, [
            ("输入", port["layout"] + " · " + port["dtype"]),
            ("输出", data["ports"]["outputs"][0]["dtype"]),
            ("独立留出", str(data["samples"]) + " 条"),
            ("板端 RMSE", f"{data['board']['rmse']:.6f}"),
            ("模拟器 RMSE", f"{data['simulator_rmse']:.6f}"),
            ("验收阈值", str(data["limit"])),
        ]
    raise ValueError("未知的量化学习工具。")
