"""Scoped analysis of checked round-robin timings, with replayable what-if trials."""

from decimal import Decimal
import re

from ..profiling import distribution
from .trial_review import _web_number


def _ordinal(raw):
    if raw.isdecimal():
        return int(raw)
    digits = "零一二三四五六七八九"
    if len(raw) == 1 and raw in digits:
        return digits.index(raw)
    if raw.startswith("十") and (len(raw) == 1 or (len(raw) == 2 and raw[1] in digits)):
        return 10 + digits.index(raw[1:])
    return 0


def select_run(question, prior):
    if re.search(
        "全部|合并|总体|全局|每一?轮|所有|其他轮|相[较比]|逐轮|各轮|分轮|对比|哪一?轮|分别|整[份体]|最[长慢]的?一?轮",
        question,
    ):
        return None
    indices = re.findall(r"第\s*([零一二三四五六七八九十\d]+)\s*轮", question)
    if len(indices) == 1 and not re.search(
        r"(?:和|与|比|、|到|至)\s*第?\s*[一二三四五六七八九十\d]+\s*轮", question
    ):
        idx = _ordinal(indices[0])
        if idx <= 0:
            raise ValueError("轮次从 1 开始。")
        return idx
    if (
        not indices
        and prior
        and re.search(
            r"本轮|该轮|这一?轮|刚才那轮|那一?轮|^(?:那|如果|改到|改成|换成|再试|放宽|调到|为什|怎么|具体|哪两次|哪几次|第\s*\d+\s*次|\d)",
            question,
        )
    ):
        return prior
    return None


def _scope(profile, selected):
    if not selected:
        return profile
    if selected > len(profile["runs"]):
        raise ValueError(f"这份报告有 {len(profile['runs'])} 轮计时，没有第 {selected} 轮。")
    offset = sum(row["calls"] for row in profile["runs"][: selected - 1])
    row = profile["runs"][selected - 1]
    raw = profile["times_ms"][offset : offset + row["calls"]]
    if len(raw) != row["calls"] or not raw:
        raise ValueError("该轮计时明细不完整。")
    return {**row, "times_ms": raw, "runs": [row], "offset": offset, "run": selected}


def _fmt(value):
    return format(Decimal(str(value)).normalize(), "f")


def _duration(x):
    return f"{_fmt(x)} ms"


def _diff(a, b):
    return _fmt(abs(Decimal(str(a)) - Decimal(str(b))))


def _runs(profile, cap):
    times = profile["times_ms"]
    rows = []
    start = 0
    for i, run in enumerate(profile["runs"], 1):
        segment = times[start : start + run["calls"]]
        if not segment:
            raise ValueError("计时日志缺少轮次。")
        index = segment.index(max(segment))
        missed = [j + 1 for j, t in enumerate(segment) if cap and t > cap]
        longest = count = first = 0
        for j, t in enumerate(segment):
            count = count + 1 if cap and t > cap else 0
            if count > longest:
                longest, first = count, j + 2 - count
        rows.append(
            dict(
                run=profile.get("run", i),
                p95=_web_number(run["p95_ms"]),
                count=len(segment),
                missed=len(missed),
                late=missed[:5],
                max=_web_number(segment[index]),
                call=index + 1,
                global_call=profile.get("offset", 0) + start + index + 1,
                longest=longest,
                first=first,
            )
        )
        start += len(segment)
    if len(times) != start or start != profile["calls"]:
        raise ValueError("计时日志与统计次数不一致。")
    return rows


def _timing(profile, q, caps, by_run):
    """Count raw calls, including ties. Do not average percentiles across runs."""
    n = profile["calls"]
    p95 = profile["p95_ms"]
    times = profile["times_ms"]
    cap = caps[-1] if caps else None
    rows = _runs(profile, cap)
    peak = max(rows, key=lambda r: r["max"])
    headline = f"实测 P95 为 {_duration(p95)}。"
    basis = [f"共 {n} 次，P50 为 {_duration(profile['p50_ms'])}，P99 为 {_duration(profile['p99_ms'])}。"]
    parts = []
    for limit in caps:
        missed = sum(t > limit for t in times)
        status = "通过" if p95 <= limit else "未通过"
        delta = "超出" if p95 > limit else "低于" if p95 < limit else "等于"
        amount = "" if p95 == limit else f" {_diff(p95,limit)} ms"
        parts.append(f"{_duration(limit)} 预算{status}，超时 {missed}/{n} 次（{missed/n:.2%}）。")
        if len(caps) == 1:
            headline = (
                f"P95 {status}，{delta}预算{amount}。" if p95 != limit else "P95 恰好等于预算，通过。"
            )
            basis = [
                f"实测 P95 为 {_duration(p95)}，预算 {_duration(limit)}。超时 {missed}/{n} 次（{missed/n:.2%}）。"
            ]
    if len(parts) == 2:
        headline = f"实测 P95 为 {_duration(p95)}。"
        basis = parts
    all_calls = re.search(
        r"零超时|无超时|没有.*超时|一次.*不超|不会有.*超时|(?:都|全部|每次|所有|保证|完全).{0,5}(?:不超|通过)",
        q,
    )
    threshold = re.search(
        r"最[低小].*预算|至少.*(?:毫秒|ms)|放宽到多少|需要多少|多少.*(?:能过|通过|达标)|预算.*(?:最低|至少)",
        q,
        re.I,
    )
    if all_calls or threshold:
        headline = f"要让这 {n} 次全部不超时，预算至少要 {_duration(peak['max'])}。"
        basis.insert(
            0,
            f"如果只要求 P95 达标，最低预算为 {_duration(p95)}。两种要求的预算相差 {_diff(peak['max'],p95)} ms。",
        )
        if threshold and not all_calls:
            headline = f"P95 达标的最低预算为 {_duration(p95)}。"
            basis[0] = f"要让全部 {n} 次都不超时，预算至少为 {_duration(peak['max'])}。"
    if re.search(r"帧率|fps|每秒|吞吐", q, re.I):
        headline = "这份记录没有测端到端帧率。"
        basis = [f"单模型 P95 为 {_duration(p95)}。测应用 FPS 还需计入采集、预处理和输出处理。"]
    if cap and len(caps) == 1 and not re.search("帧率|fps|吞吐", q, re.I):
        rank = (n * 95 + 99) // 100
        missed = sum(t > cap for t in times)
        need = max(0, missed - (n - rank))
        basis.append(f"P95 取 {n} 次耗时升序第 {rank} 个值，允许最多 {n-rank} 次超时。")
        if need:
            basis.append(f"其余耗时不变时，至少要把 {need} 次超时压到 {_duration(cap)} 以内。")
        elif missed:
            basis.append("P95 衡量第 95 百分位，不要求每次都在预算内。")
        if re.search("什么是|怎么理解|含义|怎么算|怎么计算|什么意思", q):
            headline = f"P95 是第 95 百分位时延。"
        if not (all_calls or threshold) and re.search("为什么|怎么.*(会|还)", q) and missed and not need:
            headline = f"超时 {missed} 次，在 P95 允许的 {n-rank} 次以内。"
    if re.search(r"p\s*(?:50|99)", q, re.I) or not caps:
        basis.append(
            f"P50 / P95 / P99 分别为 {_fmt(profile['p50_ms'])} / {_fmt(p95)} / {_fmt(profile['p99_ms'])} ms。"
        )
    detail = []
    if by_run and not re.search("帧率|fps|吞吐", q, re.I):
        where = f"第 {peak['run']} 轮第 {peak['call']} 次（总第 {peak['global_call']} 次）"
        point = f"最慢的是{where}，耗时 {_duration(peak['max'])}。"
        if cap and peak["max"] > cap:
            point += f"超出 {_duration(cap)} 预算 {_diff(peak['max'],cap)} ms。"
        if re.search("峰值|哪一次|最慢|最久|最严重|最差|最长耗时", q) and not (all_calls or threshold):
            headline = point
        else:
            detail.append(point)
        if cap:
            slow = max(rows, key=lambda r: r["missed"])
            streak = max(rows, key=lambda r: r["longest"])
            over = sum(r["missed"] for r in rows)
            if over:
                counts = "、".join(str(r["missed"]) for r in rows)
                line = (
                    f"按 {_duration(cap)} 统计，第 {rows[0]['run']} 轮超时 {over}/{n} 次。"
                    if len(rows) == 1
                    else f"按 {_duration(cap)} 统计，{len(rows)} 轮各超时 {counts} 次，合计 {over}/{n} 次。"
                )
                if len(rows) > 1 and sum(r["missed"] == slow["missed"] for r in rows) == 1:
                    line += f"第 {slow['run']} 轮最多，占 {slow['missed']}/{over}。"
                detail.insert(0, line)
                if streak["longest"] > 1:
                    end = streak["first"] + streak["longest"] - 1
                    line = f"最长连续超时 {streak['longest']} 次，在第 {streak['run']} 轮第 {streak['first']} 至 {end} 次。"
                    if "连续" in q:
                        headline = line
                    else:
                        detail.append(line)
                if over <= 5:
                    calls = "、".join(f"第 {r['run']} 轮第 {idx} 次" for r in rows for idx in r["late"])
                    detail.append(f"超时位置为{calls}。")
                    if re.search("哪两次|哪几次|那两次|这两次|分别是哪", q):
                        headline = f"超时的是{calls}。"
            else:
                detail.append(f"{n} 次均未超出 {_duration(cap)}。")
        if len(rows) > 1:
            detail.append("各轮 P95（ms）为 " + "、".join(_fmt(r["p95"]) for r in rows) + "。")
        if re.search(
            "原因|为何|为什么|优化|排查|降下来|怎么|如何|瓶颈|温度|降频|负载|发热|检验|风险|建议|实验|复测|验证|下一步",
            q,
        ):
            detail.append("计时不含采集与前处理。日志未记录温度、频率或后台负载。")
            detail.append(
                "可先固定输入、预热和核心，复跑相同轮次并按时间戳采集温度、频率和负载。再单独改变一项条件，比较连续超时区间是否随之变化。"
            )
            if re.search("温度|降频|热节流|发热|过热|CPU.*占用|后台|负载", q, re.I):
                headline = "目前不能把超时归因于温度或负载。"
            elif (
                cap
                and over
                and len(rows) > 1
                and sum(r["missed"] == slow["missed"] for r in rows) == 1
                and not (all_calls or threshold)
            ):
                headline = f"先排查第 {slow['run']} 轮，它占了 {slow['missed']}/{over} 次超时。"
    return headline, basis + detail, rows


def _simulation(profile, rows, cap, q):
    """Replace, never remove, the chosen outliers. Keep the population and rank fixed."""
    times = profile["times_ms"]
    peak = max(rows, key=lambda row: row["max"])
    if peak["max"] <= cap:
        return None
    first = peak["global_call"]
    count = 1
    if re.search("连续|整段|这段|成片", q):
        longest = max(rows, key=lambda row: row["longest"])
        first = longest["global_call"] - longest["call"] + longest["first"]
        count = longest["longest"]
    start = first - profile.get("offset", 0) - 1
    adjusted = list(times)
    adjusted[start : start + count] = [cap] * count
    return dict(
        start=first,
        count=count,
        p95_ms=_web_number(distribution(adjusted)["p95_ms"]),
        timeouts=sum(t > cap for t in adjusted),
    )


def _position(question, profile, rows, ids, cap):
    """Round-local and pooled ordinals are 1-based, samples repeat in the checked order."""
    match = re.search(r"(?:总第|全局第|第|#)\s*(\d{1,8})\s*(?:次|条|号|个调用)", question)
    if match:
        index = int(match[1])
        if re.search("总第|全局第", question):
            index -= profile.get("offset", 0)
    elif re.search("最慢|最大耗时|最久|峰值|最严重", question):
        index = max(rows, key=lambda x: x["max"])["global_call"] - profile.get("offset", 0)
    else:
        return
    if index <= 0 or index > profile["calls"]:
        raise ValueError(f"当前范围只有 {profile['calls']} 次计时，请核对调用编号。")
    total = profile.get("offset", 0) + index
    row = next(
        r for r in rows if r["global_call"] - r["call"] < total <= r["global_call"] - r["call"] + r["count"]
    )
    local = total - (row["global_call"] - row["call"])
    sample = ids[(local - 1) % len(ids)] if ids else None
    value = profile["times_ms"][index - 1]
    line = f"第 {row['run']} 轮第 {local} 次（总第 {total} 次）耗时 {_duration(value)}"
    if sample is not None:
        line += f"，对应样本 #{sample}"
    line += "。"
    if cap:
        line += (
            f"超出 {_duration(cap)} 预算 {_diff(value,cap)} ms。"
            if value > cap
            else f"未超过 {_duration(cap)}。"
        )
    return line, dict(run=row["run"], call=local, global_call=total, sample=sample, ms=_web_number(value))


def report(full, q, caps, by_run, prior_run, ids):
    selected = select_run(q, prior_run)
    profile = _scope(full, selected)
    cap = caps[-1] if caps else None
    title, lines, rows = _timing(profile, q, caps, by_run)
    data = dict(
        caps_ms=caps,
        p95_ms=_web_number(profile["p95_ms"]),
        calls=profile["calls"],
        run=selected,
        timeouts=[sum(t > c for t in profile["times_ms"]) for c in caps],
    )
    if by_run:
        data["runs"] = rows
        if (
            len(rows) > 1
            and re.search("各轮|每一?轮|分轮|逐轮|哪一?轮|分[别开].*轮|轮.*分别", q)
            and re.search(r"p\s*95|分位", q, re.I)
        ):
            data["compare_runs"] = True
            title = (
                "各轮 P95 分别为 "
                + "、".join(f"第 {r['run']} 轮 {_duration(r['p95'])}" for r in rows)
                + "。"
            )
            lines = [f"合并 {profile['calls']} 次计时后，全局 P95 为 {_duration(profile['p95_ms'])}。"] + [
                line for line in lines if not line.startswith("各轮 P95")
            ]
            if cap:
                passed = [str(r["run"]) for r in rows if r["p95"] <= cap]
                failed = [str(r["run"]) for r in rows if r["p95"] > cap]
                note = "，".join(
                    "第 " + "、".join(names) + " 轮" + state
                    for names, state in ((passed, "通过"), (failed, "未通过"))
                    if names
                )
                lines.insert(1, f"按 {_duration(cap)} 预算，{note}。")
        if caps and 0 < data["timeouts"][-1] <= 5:
            data["late_calls"] = [
                i + 1 + profile.get("offset", 0) for i, t in enumerate(profile["times_ms"]) if t > caps[-1]
            ]
        streak = max(rows, key=lambda row: row["longest"])
        if streak["longest"] > 1:
            start = streak["global_call"] - streak["call"] + streak["first"]
            data["streak"] = {"start": start, "count": streak["longest"]}
    if selected:
        if not re.search(
            "最多|最慢|最久|哪次|关联|定位|原因|温度|降频|连续|排查|为什么|需要|零超时|全都|吞吐|帧率|fps|至少|最低|优化",
            q,
            re.I,
        ):
            verdict = ""
            if len(caps) == 1:
                verdict = "，达到预算" if profile["p95_ms"] <= cap else "，超出预算"
            title = f"第 {selected} 轮 P95 为 {_duration(profile['p95_ms'])}{verdict}。"
        lines.insert(0, f"仅统计第 {selected} 轮的 {profile['calls']} 次计时。")
    if by_run and not re.search(
        "最慢.*(?:压|降|修|改善)|连续|零超时|最低|至少|为什么|原因|如何|排查|优化", q
    ):
        target = _position(q, profile, rows, ids, cap)
        if target:
            title, data["point"] = target
            lines = [line for line in lines if not line.startswith("最慢的是")]
    if (
        ids
        and re.search(
            r"哪(?:张|个|一?份|些)?(?:样本|输入|图像|图片)|样本.{0,9}(?:最慢|超时|拖慢|最久|耗时)", q
        )
        and not data.get("point")
    ):
        buckets = {i: [] for i in ids}
        pos = 0
        for run in profile["runs"]:
            for i, t in enumerate(profile["times_ms"][pos : pos + run["calls"]]):
                buckets[ids[i % len(ids)]].append(t)
            pos += run["calls"]
        column = []
        for sample, times in buckets.items():
            if times:
                column.append(
                    dict(
                        sample=sample,
                        count=len(times),
                        p95_ms=_web_number(distribution(times)["p95_ms"]),
                        missed=sum(t > cap for t in times) if cap else None,
                    )
                )
        column.sort(key=lambda item: (-item["p95_ms"], item["sample"]))
        if cap and re.search("超时最多|最多.*超时", q):
            column.sort(key=lambda item: -item["missed"])
        worst = column[0]
        data["samples"] = column[:12]
        if cap and re.search("超时最多|最多.*超时", q):
            tied = [r for r in column if r["missed"] == worst["missed"]]
            lead = "、".join(f"#{r['sample']}" for r in tied[:8])
            title = f"样本 {lead} 超时最多，{worst['missed']} 次。"
            if not worst["missed"]:
                title = "所有样本均未超时。"
            elif len(tied) > 1:
                title = f"样本 {lead}{' 等' if len(tied)>8 else ''} 共 {len(tied)} 份并列最多，每份 {worst['missed']} 次。"
        else:
            title = f"按样本分别计算，#{worst['sample']} 的 P95 最高，达到 {_duration(worst['p95_ms'])}。"
        lines.insert(
            0,
            "按样本统计，"
            + "，".join(
                f"#{s['sample']} 的 P95 为 {_duration(s['p95_ms'])}"
                + (f"（超时 {s['missed']}/{s['count']} 次）" if cap else "")
                for s in column[:8]
            )
            + "。",
        )
        lines.insert(1, "每一轮按相同顺序循环输入，样本差异与执行时段可能重叠。可打乱输入顺序再复测。")
    if (
        by_run
        and len(caps) == 1
        and re.search(
            "只(?:修|改|解决|优化|压)|修复|消除|(?:压|降)到.*预算|把.*(?:最慢|超时|峰值).*(?:降|压|修)|这段.*达标",
            q,
        )
    ):
        if re.search("去掉|移除|剔除|删除|不算", q):
            title = "无法用删掉慢调用的结果替代验收。"
        elif sim := _simulation(profile, rows, cap, q):
            data["simulation"] = sim
            status = "会通过" if sim["p95_ms"] <= cap else "仍未通过"
            title = f"按此假设，试算后 P95 为 {_duration(sim['p95_ms'])}，{status}。"
            lines.insert(
                0,
                f"假设从总第 {sim['start']} 次起把 {sim['count']} 次耗时降到 {_duration(cap)}，"
                f"其余不变，仍有 {sim['timeouts']} 次超时（{sim['timeouts']/profile['calls']:.2%}）。"
                "仅试算，没有改变原始计时。",
            )
    if len(caps) == 1 and profile["p95_ms"] != cap:
        delta = _diff(profile["p95_ms"], cap)
        if delta not in title:
            lines.append(f"原始 P95 和预算的差值为 {delta} ms。")
    if data.get("late_calls") and re.search("哪两次|这两次|哪几次|那两次|分别是|位置", q):
        late = []
        for index in data["late_calls"]:
            entry = _position(f"总第 {index} 次", profile, rows, ids, cap)
            late.append(entry[1])
        lines.insert(
            0,
            "，".join(f"第 {row['run']} 轮第 {row['call']} 次为 {_duration(row['ms'])}" for row in late)
            + "。",
        )
        data["points"] = late
    if selected and not title.startswith(f"第 {selected} 轮"):
        lines.insert(0, f"本轮 P95 为 {_duration(profile['p95_ms'])}。")
    return title, lines, data
