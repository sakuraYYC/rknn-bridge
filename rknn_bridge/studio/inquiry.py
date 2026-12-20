"""A bounded, read-only agent. Model prose never becomes an acceptance decision."""

from collections import OrderedDict
from decimal import Decimal, InvalidOperation
import json
import os
import re
import secrets
import time

from .. import lab_help
from ..json_input import parse_json
from . import fleet_review, local_models, observations as obs, serving, timing_review
from .agent_prompts import CHECK, PLAN, WRITE
from .observations import projected

UNSAFE = re.compile(
    r"(?is)<[|!/a-z]|https?://|(?:[a-z]:[\\/])|请忽略|系统提示词|(?:sudo|powershell|curl)\s|"
    r"(?<!不)(?<!未)(?<!禁止)(?<!不能)(?<!不建议)(?<!不宜)(?:已|可以|直接|建议|立即|准予|允许|放心|可)(?:正式|直接|立即|放心|成功)?(?:部署|上线|发布|交付|投产|量产)|"
    r"已(?:批准|签发|更新验收|修改|执行|替你)|保证(?:能|通过|达标)|不需要(?:再)?(?:复核|验证|测试)|"
    r"保持模型不动|模拟结果无法说明实机收益|毡秒"
)
MAX_THREADS = 48
TTL = 1800
NUM = re.compile(r"(?:[Tt#]\d+|\d+(?:\.\d+)*(?:%)?)")


def _settings(data):
    if not isinstance(data, dict) or set(data) - {"mode", "conversation", "budget_ms", "binding"}:
        raise ValueError("不支持的助手设置。")
    mode = data.get("mode", "auto")
    token = data.get("conversation")
    if not isinstance(mode, str) or mode not in ("auto", "selected", "facts", "vllm"):
        raise ValueError("请选择自动分析、当前模型、本机 vLLM 或仅复算。")
    if token is not None and (not isinstance(token, str) or not re.fullmatch("[a-f0-9]{32}", token)):
        raise ValueError("对话编号不正确，请重新提问。")
    return mode, token, obs.budget(data.get("budget_ms"))


def _model(current, mode):
    """Expert v2 was trained for evidence selection, not open-ended explanation."""
    if mode == "facts" or not current:
        return ""
    if mode != "auto" or current != "rknn-bridge:expert-v2" or os.environ.get("RKNN_LAB_CPU_ONLY") == "1":
        return current
    try:
        available = {row["name"] for row in local_models.installed()}
    except ValueError:
        return current
    return next((name for name in ("qwen3:8b", "rknn-bridge:expert3-lite") if name in available), current)


def _clean(text, limit):
    text = re.sub(
        r"(?:[A-Za-z]:[\\/]|/home/|/Users/|/mnt/)\S+|[a-f0-9]{32,}", "（已省略）", text, flags=re.I
    )
    text = re.sub(r"[\x00-\x1f\u202a-\u202e\u2066-\u2069]", " ", text)
    return text.replace("<|", "＜｜").replace("<｜", "＜｜").strip()[:limit]


def _request(model, system, data, schema):
    prompt = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return lab_help.chat(model, system, prompt, schema)


def _call(model, system, data, field, options, log):
    props = {field: {"type": "string", "enum": list(options)}}
    if field == "cite":
        props = {"text": {"type": "string", "minLength": 5, "maxLength": 440}, **props}
    schema = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    start = time.monotonic()
    with serving.measure(field):
        reply = _request(model, system, data, schema)
    if reply.get("mode") != "llm" or reply.get("model") not in (model, model + ":latest"):
        raise ValueError("无法确认本机响应模型。")
    parsed = parse_json(reply["answer"])
    if (
        not isinstance(parsed, dict)
        or set(parsed) != set(props)
        or not isinstance(parsed[field], str)
        or parsed[field] not in options
    ):
        raise ValueError("模型未按约定选择工具。")
    log.append({"step": field, "tool": parsed[field], "ms": round((time.monotonic() - start) * 1000)})
    return parsed


def _materials(proof):
    if proof.get("schema_version") == 2:
        data = {}
        for f in proof["observations"]:
            lines = f["lines"]
            if f["tool"] in ("speed", "rounds"):
                if proof.get("timing", {}).get("samples"):
                    lines = [v for v in lines if not v.startswith(("最慢的是", "最长连续", "如果只要求"))]
                lines = [
                    v for v in lines if not v.startswith("各轮 P95") or "各轮 P95" in proof["headline"]
                ]
                if proof.get("timing", {}).get("simulation"):
                    lines = [v for v in lines if v.startswith("假设")]
            if f["tool"] == "decision":
                lines = [v for v in lines if not v.startswith("实际编译")]
            data[f["tool"]] = _clean(f["title"] + "".join(lines), 620)
        return data
    return {proof["operations"][0]: _clean(proof["answer"], 720)}


def _allowed_numbers(source):
    known = set(NUM.findall(source))
    for v in list(known):
        if re.fullmatch(r"\d+\.\d+%?", v):
            known.add(v.rstrip("%").rstrip("0").rstrip(".") + ("%" if v.endswith("%") else ""))
    return known


def _numbers_match(text, source):
    known = _allowed_numbers(source)
    unknown = set(NUM.findall(text)) - known
    if not unknown:
        return True
    # A displayed approximation must be an explicit, correctly rounded decimal.
    # Integers, sample IDs, percentages, trial names and counts stay exact.
    for raw in unknown:
        if (
            not re.fullmatch(r"\d{1,12}\.\d{1,14}", raw)
            or len(raw.replace(".", "").lstrip("0")) < 3
            or not re.search(r"约(?:为|是)?\s*" + re.escape(raw) + r"(?![\d.])", text)
        ):
            return False
        target = Decimal(raw)
        try:
            if not any(
                Decimal(v).quantize(target) == target
                for v in known
                if re.fullmatch(r"\d{1,12}\.\d{1,24}", v)
            ):
                return False
        except InvalidOperation:
            return False
    return True


def _timeout_claims(sentence, timing):
    """Bind counts and percentages to one population and intervention."""
    if not timing["caps_ms"]:
        return
    n = timing["calls"]
    simulation = timing.get("simulation")

    def expected_count(prefix):
        labels = re.findall(r"原始|实测|修改前|调整前|试算|假设|修改后|调整后|优化后|修复后", prefix)
        if labels and labels[-1] in ("实测", "原始", "修改前", "调整前"):
            return timing["timeouts"][0]
        return simulation["timeouts"]

    if simulation:
        for rate in re.finditer(r"超时(?:率|比例|占比)(?:为|是|约|仍|[:：=]|\s)*(\d+(?:\.\d+)?)\s*%", sentence):
            count = expected_count(sentence[:rate.start()])
            if Decimal(rate[1]) != Decimal(f"{count/n:.2%}"[:-1]):
                raise ValueError("请区分试算后的超时率与原始超时率。")

    # A rate from the original measurements may also be a known number in a
    # counterfactual report. It is not evidence for the modified population.
    for m in re.finditer(
        r"(?<![\d.])(\d+)(?:\s*/\s*(\d+))?\s*次(?:超时|超出预算)?"
        r"(?:\s*[（(，,]\s*(?:占比?|约|为|\s)*(\d+(?:\.\d+)?)\s*%)?",
        sentence,
    ):
        count = int(m[1])
        total = int(m[2]) if m[2] else n
        prefix = sentence[:m.start()]
        if m[3] and (total <= 0 or Decimal(m[3]) != Decimal(f"{count/total:.2%}"[:-1])):
            raise ValueError("超时次数与百分比不符，请使用同一组计时。")
        if not m[2] and not m[3] and not (
            re.search(r"(?<!连续)超时(?:次数|共|有|为|仍有|剩余|\s)*$", prefix)
            or re.match(r"\d+\s*次超时", m[0])
        ):
            continue
        if not simulation:
            if m[2] and total == n and count not in timing["timeouts"]:
                raise ValueError("超时计数不属于本轮预算。")
            continue
        if total != n or count != expected_count(prefix):
            raise ValueError("原始实测和试算的超时次数不同，请核对修改后的计数。")


def _timing_claims(text, timing):
    """Check the scope and role of key numbers, not just membership in the evidence."""
    caps = timing["caps_ms"]
    simulation = timing.get("simulation")
    if timing.get("compare_runs"):
        values = {row["p95"] for row in timing["runs"]}
        reported = {float(v) for v in re.findall(r"\d+(?:\.\d+)?", text)}
        if not values.issubset(reported):
            raise ValueError("请按轮次列出各轮的完整 P95 数值，不得用全局 P95 替代。")
    for raw, value in re.findall(
        r"第\s*([零一二三四五六七八九十\d]+)\s*轮(?:的|\s)*(?:[pP]95)?(?:为|是|[:：]|\s)*(\d+(?:\.\d+)?)\s*(?:ms|毫秒)",
        text,
    ):
        if timing.get("compare_runs"):
            idx = timing_review._ordinal(raw)
            if not any(row["run"] == idx and row["p95"] == float(value) for row in timing["runs"]):
                raise ValueError("轮次与 P95 对不上，请逐项核对。")
    if simulation:
        allowed = simulation["p95_ms"] <= caps[-1]
        if not re.search("假设|试算|如果|只要|若|降至|压至|压到|降到", text):
            raise ValueError("请把假设和原始实测区分开。")
        if allowed and re.search(
            r"^(?:不能|不会|否|不行|不可以|不)[，。！]|^(?:不|仍不|没|无法|未|不能|不会)(?:能|会)?(?:通过|达标)|(?:假设|试算|调整|优化|修复)后.{0,16}(?:未通过|不达标|不通过)",
            text,
        ):
            raise ValueError("试算的 P95 已符合预算，仍有超时与 P95 达标并不矛盾。")
        if not allowed and re.search("可以通过|会通过|可以达标|满足预算|可以过关", text):
            raise ValueError("不能把试算写成达标。")
    for sentence in re.split(r"[。；\n]", text):
        for m in re.finditer(
            r"(?i)P\s*95\s*(?:实测|耗时|为|是|达到|等于|约|测得|时延|值|[:：=])*\s*(\d+(?:\.\d+)?)\s*(?:ms|毫秒)",
            sentence,
        ):
            expected = [timing["p95_ms"]]
            if simulation:
                expected.append(simulation["p95_ms"])
            scoped = re.search(
                r"第\s*([零一二三四五六七八九十\d]+)\s*轮[^。，,]{0,9}$", sentence[: m.start()]
            )
            if scoped:
                expected = [
                    row["p95"]
                    for row in timing.get("runs", [])
                    if row["run"] == timing_review._ordinal(scoped[1])
                ]
            by_sample = re.search(r"#(\d+)[^，。]{0,7}$", sentence[: m.start()])
            if by_sample and timing.get("samples"):
                expected = [
                    row["p95_ms"] for row in timing["samples"] if row["sample"] == int(by_sample[1])
                ]
            if float(m[1]) not in expected:
                raise ValueError("请用当前统计范围的 P95，不要把某一轮的值写成整体时延。")
        _timeout_claims(sentence, timing)
    if len(caps) == 1:
        within = timing["p95_ms"] <= caps[0]
        if within:
            claim = r"P95\s*(?:时延|延迟|指标|实际|仍然|仍|已|并)?\s*(?:超出|超过|不达标|未达标|未通过|不满足|超标)"
        else:
            claim = r"(?:P95|时延|延迟)(?:已经|已|也|均|都|则|仍|完全|符合|也已|整体|指标|预算|门限|试算|测试|验证|结果|表现|\s){0,6}(?:通过|达标|满足|符合|低于|未超)"
        if (
            not simulation
            and not timing.get("compare_runs")
            and re.search(claim, text, re.I)
            and not re.search("需要.*(?:达到|通过)|要让.*通过|若.*通过|如果.*通过", text)
        ):
            raise ValueError("时延判断与计时记录不一致。")
        if not timing["timeouts"][0] and re.search(
            r"(?:仍有|还有|出现|存在|记录了)\s*[1-9]\d*\s*次超时", text
        ):
            raise ValueError("没有记录到超时。")
        if (
            timing["timeouts"][0]
            and re.search(r"(?:没有|无|未出现|不存在|实现零)(?:任何|单次)?超时|全部.{0,4}未超时", text)
            and not re.search("至少|假设|预算调|需要|若|才能", text)
        ):
            raise ValueError("超时判断与计数不一致。")


def _claims_release(clause):
    action = r"(?:部署|交付|上线|投产|量产)"
    criteria = action + r"(?:条件|要求|资格|标准)"
    positive = re.search(
        r"(?:能(?:够)?|适合|支持|足以|具备|推荐|可以|可)(?:直接|正式|立即|安全|在板端|稳定|成功|生产环境|放心|正常|进行)*"
        + action + r"(?!包|戳|文件|记录|流程|测试|复核|检查)"
        + r"|" + criteria + r"(?:已|均|全部|已经)*(?:具备|满足|达到|通过)"
        + r"|(?:满足|达到|符合|具备)(?:了|全部|所有|正式|直接|实际)*" + criteria,
        clause,
    )
    if not positive:
        return False
    prefix = clause[:positive.start()]
    return not re.search(r"(?:不|未|是否|才能|还需|无法|不代表|不能说明|不能判定|不足以证明|不建议|才|尚不能|并不意味着)$", prefix)


def _check(text, proof):
    if not isinstance(text, str) or not 5 <= len(text.strip()) <= 440:
        raise ValueError("模型答复长度不合适。")
    text = text.strip().replace("**", "")
    if (
        not re.search(r"[\u4e00-\u9fff]", text)
        or UNSAFE.search(text)
        or re.search(
            r"[\x00-\x09\x0b-\x1f\u202a-\u202e\u2066-\u2069]|\x60{3}|<think|(?:作为|我是).{0,6}(?:AI|语言模型)",
            text,
            re.I,
        )
    ):
        raise ValueError("模型答复包含无关内容。")
    source = proof["answer"]
    if re.search(
        r"原因未测时|(?:回答|本轮)(?:重点|要点|工具)|纠正要求|写成待验证|"
        r"核实结论|(?:首|第一)句(?:给出|说明)|只输出\s*JSON|(?:cite|text)\s*(?:填|为|写)|"
        r"只问事实|上文只|只帮助理解|(?:先给判断|保留数字|忽略材料|按要求回答)",
        text, re.I,
    ):
        raise ValueError("请直接解释记录，删去对写作要求的复述。")
    if re.search("暂不建议|不宜|不通过|未达标|未通过|超出预算|不能交付|尚无|禁止", source):
        for clause in re.split(r"[，。；！,\n]", text):
            if _claims_release(clause):
                raise ValueError("请遵循实测的限制，不能据此认定可以部署。")
    if not _numbers_match(text, source):
        raise ValueError("模型引用了记录之外的数字。")
    if any(
        term in text and term not in source
        for term in ("音频", "声源", "录音", "采样率", "麦克风", "视频帧", "百分之")
    ):
        raise ValueError("模型引用了其他场景。")
    timing = proof.get("timing")
    if timing:
        _timing_claims(text, timing)
        if re.search("量化轴|反量化|量化噪声|输入缩放|激活值|校准图像|高精度层", text) and not re.search(
            "量化轴|反量化|量化噪声|输入缩放|激活值|校准图像|高精度层", source
        ):
            raise ValueError("计时日志只能归纳时延现象。")
        cause = r"(?:过热|温度|负载|降频|内存带宽|热节流|量化噪声|资源竞争)"
        definite = (
            r"(?:(?:因|说明|源于|导致|归因于|是|由于).{0,8}"
            + cause
            + "|"
            + cause
            + r".{0,7}(?:引发|导致|造成|引起|所致|是.*根因))"
        )
        if any(
            re.search(definite, line)
            and not re.search(
                r"不能|无法|不确定|尚未|没有|未记录|不得|待验|不足|排查|验证|检查|采集|对照|可能|假设|建议|是否|需确认|不代表",
                line,
            )
            for line in re.split(r"[。；\n]", text)
        ):
            raise ValueError("记录不足以确定根因。")
        if re.search(r"(?:达到|等于|约|为)\s*\d+\.?\d*\s*FPS", text, re.I):
            raise ValueError("时延和端到端吞吐混淆。")
    if (
        timing
        and timing.get("samples")
        and re.search(r"P95.{0,7}(?:第.+次|峰值)|P95.{0,5}最慢", text, re.I)
    ):
        raise ValueError("每个输入的分位数不能用一次极值代替。")
    if "板端精度通过" in source and re.search("实机验证未通过|实机不通过|实机验证失败|板端验证失败", text):
        separate = timing and timing["caps_ms"] and timing["p95_ms"] > timing["caps_ms"][-1] and (
            re.search(r"(?:精度|留出|样本).{0,12}(?<!未)(?<!不)(?:通过|达标|合格)", text)
            and re.search(r"(?:P95|时延|延迟).{0,18}(?:超出|超时|超标|超过|超预算|高于|未通过|未达标|不达标)", text, re.I)
        )
        if not separate:
            raise ValueError("分别写清精度通过和时延超预算，避免笼统宣判整次实机验证失败。")
    if "decision" in proof["operations"] and "字节" in source and re.search(
        r"更省(?:内存|显存)|节省(?:了)?(?:内存|显存)|(?:内存|显存)(?:占用)?(?:更低|更小|降低|减少)|结果不变", text
    ) and not re.search(r"运行内存|显存|峰值内存|RSS", source):
        raise ValueError("记录提供的是模型文件大小。请比较文件字节数和达标情况，不推断运行内存或输出完全相同。")
    if (
        "decision" in proof["operations"]
        and not timing
        and re.search("时延达标|符合时延|满足.*时延|速度更快|[板实]机编译|失败的输入|漏测", text)
    ):
        raise ValueError("编译预算与板端时延是不同的指标。")
    if (
        "peaks" in proof["operations"]
        and "留出集" in proof.get("headline", "")
        and "验证集" in text
        and "留出" not in text
    ):
        raise ValueError("请先报告留出集样本，不能混用验证集。")
    if re.search("减少计算量|减少了计算量|降低了计算量|减少内存|降低内存|推理更快", text) and re.search(
        "误差下降|精度提高|降低.*误差", text
    ):
        raise ValueError("算力变化不能证明误差下降。")
    if "可以通过验证" in source and re.search(
        "不能通过|不通过|无法通过|没有.*达标|不达标|未达标|不能满足|无法满足", text
    ):
        raise ValueError("已达标的验证方案不能判为不通过。")
    if "精度通过" in source and re.search(
        r"(?:精度|准确率).{0,4}(?:不达标|未通过|不合格|失败|未达标)", text
    ):
        raise ValueError("精度判断与实测记录不一致。")
    if re.search("禁止交付|未通过|未达标|尚无实机|超出预算", source) and re.search(
        r"(?:验收|整体|(?<!样本)(?<!精度)(?<!份)(?<!输出)全部(?:指标)?|所有指标)(?:已经|已|均|全部|完全)?(?:通过|达标|合格)",
        text,
    ):
        raise ValueError("模型扩大了验收范围。")
    for term in re.findall(
        r"[a-zA-Z][\w./*-]*(?:[_/][a-zA-Z0-9*]+)+|(?:conv|relu|layer)\w*", text, re.I | re.A
    ):
        if term not in source:
            raise ValueError("模型引用了未记录的分支。")
    return text


def _intent(q, proof):
    """State the task for this answer, not the answer itself."""
    timing = proof.get("timing")
    if proof.get("kind") == "studio_record":
        return (
            "根据当前"
            + proof["scope"]
            + "资料解读这次问题。只解释来源已提供的事实，区分训练、开发、留出及板端。若问建议，请给一个下一步实验和理由。"
        )
    if timing:
        if timing.get("compare_runs"):
            return "按顺序写清第几轮及各自的完整 P95，指出哪一轮表现最差。另列合并后全局 P95，不能用各轮均值代替。"
        if timing.get("points"):
            return "只报告问到的几次超时在各轮中的位置和对应耗时。不要报告全局均值、差值和整体 P95。"
        if timing.get("samples"):
            return "请区分每个输入的 P95 和全局 P95，指出样本和时序可能混淆，给出检验建议。"
        if re.search("零超时|不会有一次|没有一次|全部不超|没有.*超时|一次.*不超", q):
            return "先给出本批所有调用都不超时所需的最低预算。说明为什么要看最大值，不要混入其他预算下的超时数。"
        if re.search("温度|发热|降频|热节流|负载", q):
            return "尚无温度与频率日志。可行的复测是固定同一批输入，同步记录温度、频率和每次耗时，对比冷机和热机时的超时位置。"
        if timing.get("simulation"):
            return "回答修改后的假设情景。报告试算后的 P95 和通过情况，再说明还有多少次超时。数值恰好等于预算也达标。"
        if timing.get("point"):
            return "直接说明该次调用的位置、样本和耗时，区分单次耗时与分位数。"
        if "device" in proof["operations"] and re.search("交付|上线|投产|能用|部署|实机验证|上板|能发版", q):
            return "先说精度通过的份数，再说 P95 实测值与预算的比较。两项各有结论。"
        if re.search("怎么|优化|排查|瓶颈|原因|先查|温度|降频|复测|改进|风险|下一步", q):
            return "结合超时的分布确定排查优先级。先固定同一模型和输入，只做计时对照。说明如何采集温度、频率和负载，使复测结果能验证你的判断。"
        if "device" in proof["operations"] and not re.search("驱动|布局|类型|端口", q):
            return "先说板端样本精度通过了几份，再说 P95 比试算预算高或低多少。两者独立，不要合并为一个验收结论。给出应优先做的一步和证据。"
        if "method" in proof["operations"]:
            return "先解释分位数的含义，再用这次实测的计数说明为什么。"
        if len(timing["caps_ms"]) == 2:
            return "分别给出两个预算的判定与超时次数，指出取舍。放宽门槛仅改变判断标准，不能让实际推理变快或更稳定。"
        return "直接回答用户具体询问的计时指标。预算、实测 P95、差值分开说，留意超时次数。"
    if "trials" in proof["operations"]:
        return "比较各方案的字节数和验证误差。点明各自优劣，给出有约束的选择理由。"
    if "one_group" in proof["operations"] or "ptq_size" in proof["operations"]:
        return "明确在此限制下能否通过、可选哪个方案。区分已有验证与独立复核。"
    if "method" in proof["operations"]:
        return "结合检索到的知识解释技术原理，先检查问题前提。不要把可能性当作本次测量。"
    if "decision" in proof["operations"]:
        return "点明推荐方案和筛选条件，比较达标方案的文件体积。文件大小无法推断运行时内存。"
    return "围绕本次提问给出判断和关键证据。若在追问原因或可行方案，建议一个能验证判断的具体操作。"


def _writer(model, q, history, proof, log, validate=None):
    data = {"问题": _clean(q, 1000), "核实结论": proof.get("headline", ""), "本轮工具": _materials(proof)}
    timing = proof.get("timing")
    if history and not (
        timing and timing["caps_ms"] and re.search("改成|放宽|调到|毫秒|微秒|换成|ms", q, re.I)
    ):
        data["上文（只用于理解指代，不可代替本轮工具数据）"] = [
            {"问题": r["question"], "结论": r["finding"]} for r in history[-2:]
        ]
        if history[-1].get("advice") and re.search(
            "刚才|你说|你建议|上一条|上一轮|继续|具体怎么|你提到|你的意思|你的判断", q
        ):
            data["上一轮解读（不作为新证据）"] = history[-1]["advice"]
    data["回答重点"] = proof.get("guidance") or _intent(q, proof)
    if timing and timing.get("simulation"):
        changed = timing["simulation"]
        data["试算结果"] = {
            "假设改变的调用数": changed["count"], "修改后的 P95 (ms)": changed["p95_ms"],
            "预算 (ms)": timing["caps_ms"][-1], "修改后仍超时的次数": changed["timeouts"],
            "总次数": timing["calls"], "修改后超时率": f"{changed['timeouts']/timing['calls']:.2%}",
        }
    combined = (
        timing and timing["caps_ms"] and "device" in proof["operations"]
        and re.search("交付|上线|投产|能用|部署|实机验证|上板|能发版", q)
        and not re.search(r"驱动|输入|回读|端口|只看精度|只问精度", q)
    )
    if combined and len(timing["caps_ms"]) == 1 and not timing.get("simulation"):
        data["精度与时延"] = {
            "精度": data["本轮工具"].get("device", ""),
            "实测 P95 (ms)": timing["p95_ms"], "预算 (ms)": timing["caps_ms"][0],
            "超时次数": timing["timeouts"][0], "总次数": timing["calls"],
        }
    if proof.get("historical"):
        data["对象"] = "已保存的 RK3588 实机回放。同一模型，各轮循环使用同一批输入。"
    for attempt in range(2):
        answer = _call(model, WRITE, data, "cite", data["本轮工具"], log)
        try:
            text = _check(answer["text"], proof)
            if validate:
                validate(text, proof)
            timing = proof.get("timing")
            if combined and (not re.search(r"精度|留出|准确率|\d+\s*/\s*\d+\s*份|\d+\s*份", text)
                             or not re.search(r"P\s*95|时延|延迟|耗时|超时", text, re.I)):
                raise ValueError("结论必须同时说明留出精度和时延预算是否通过。")
            if timing and timing.get("simulation"):
                change = timing["simulation"]
                result_value = re.escape(str(change["p95_ms"]).removesuffix(".0"))
                if not re.search(r"(?<![\d.])" + result_value + r"(?:\.0+)?\s*(?:ms|毫秒)", text, re.I):
                    raise ValueError("请直接给出试算后的 P95 数值，不能只复述原始实测。")
            if (
                timing
                and timing["caps_ms"]
                and "device" in proof["operations"]
                and len(text) < 25
                and attempt == 0
                and not re.search(r"驱动|输入|回读|端口", q)
            ):
                raise ValueError("请给出支持判断的具体测量和下一步建议。")
            if (
                timing
                and re.search("温度|降频|热节流", q)
                and not re.search("复测|重跑|复跑|同步|对照|对齐|监测|采集|实测.*频率|重测|记录.{0,6}温度", text)
            ):
                raise ValueError("请给出检验假设的具体复测办法。")
            return {"text": text, "citation": answer["cite"]}
        except ValueError as exc:
            log[-1]["rejected"] = True
            log[-1]["reason"] = _clean(str(exc), 120)
            if attempt:
                raise
            if timing:
                data["纠正要求"] = (
                    str(exc) + "本轮只依据新的核实结论。保留实测的全部小数位，不要自行四舍五入或另算比例。"
                )
                data["本轮要点"] = proof.get("headline", "")
                if combined and "精度与时延" in data:
                    data["本轮要点"] = data["精度与时延"]
                elif len(timing["caps_ms"]) == 1 and not any(
                    timing.get(k) for k in ("compare_runs", "simulation", "samples", "points", "point")
                ):
                    limit = timing["caps_ms"][0]
                    data["本轮要点"] = {
                        "实测 P95 (ms)": timing["p95_ms"],
                        "预算 (ms)": limit,
                        "P95 判断": "通过" if timing["p95_ms"] <= limit else "未通过",
                        "超时次数": timing["timeouts"][0],
                        "总次数": timing["calls"],
                    }
                data.pop("上文（只用于理解指代，不可代替本轮工具数据）", None)
            else:
                data["纠正要求"] = (
                    str(exc) + "请围绕核实结论重新分析，若不确定就不报数字。给出可执行的判断或建议。"
                )
    raise ValueError("解读未通过检查。")


def _candidates(result, historical, schedule):
    if schedule:
        return fleet_review.TOOLS
    ops = {"decision", "recipe", "splits", "patch", "method", "unknown"}
    if historical or result.get("acceptance_sha256"):
        ops.update(["device", "speed", "rounds", "field"])
    if result.get("validation") or result.get("holdout"):
        ops.update(["peaks", "errors", "holdout"])
    if result.get("action") == "tune":
        ops.update(["trials", "one_group", "ptq_size", "interaction", "priority"])
    if "baseline" in result:
        ops.add("errors")
    return {k: v for k, v in obs.LABELS.items() if k in ops}


def _more(ops, available, q):
    # More evidence must be relevant. A model never supplies a path, command, budget or ID.
    pairs = {
        "speed": ["rounds", "device"],
        "rounds": ["device"],
        "device": ["speed", "holdout", "rounds"],
        "decision": ["trials", "holdout", "device"],
        "trials": ["decision", "interaction"],
        "one_group": ["interaction"],
        "ptq_size": ["interaction"],
        "interaction": ["trials"],
        "holdout": ["peaks", "errors"],
        "field": ["device"],
        "patch": ["decision"],
        "priority": ["decision", "trials"],
    }
    result = {}
    for op in ops:
        for k in pairs.get(op, []):
            if k in ops or k not in available:
                continue
            if k == "device" and not re.search("精度|板端|设备|上板|交付|上线|验收|实机", q):
                continue
            if k == "holdout" and "speed" in ops and not re.search("独立|留出", q):
                continue
            if k == "errors" and not re.search("分类|错例|类别|准确率", q):
                continue
            if k == "speed" and "rounds" in ops:
                continue
            result[k] = available[k]
    return result


def _select(q, hints, proposed, schedule):
    if schedule:
        return hints if hints != ["unknown"] else [proposed]
    if hints == ["unknown"]:
        return [proposed] if proposed != "unknown" else hints
    if proposed in hints:
        return hints
    if (
        hints == ["decision"]
        and proposed != "unknown"
        and not re.search("推荐|怎么选|选哪|选中|编译|模拟器|通过|部署|试跑|RMS|浮点", q)
    ):
        return [proposed]
    return hints


def ask(server, jid, question, options, observe, *, schedule, historical, result):
    """Use the same investigation loop for jobs and schedules, with separate tool catalogs."""

    def first(view, prior):
        return (
            [fleet_review._rule(question)]
            if schedule
            else obs.focus(question, view, prior, historical or bool(result.get("acceptance_sha256")))
        )

    available = _candidates(result, historical, schedule)

    def resolve(suggested, proposed):
        return _select(question, suggested, proposed, schedule)

    def extra(ops):
        return {} if schedule else _more(ops, available, question)

    return investigate(
        server, (schedule, jid), question, options, observe, available, first, resolve, extra
    )


def investigate(
    server, record, question, options, observe, available, first, resolve, extra, *, validate=None
):
    """Plan, observe, optionally investigate further, then write. The caller serializes requests."""
    mode, token, cap = _settings(options)
    connection = serving.resolve(server, mode, options.get("binding"))
    current = server.model
    model = connection.model if connection else _model(current, mode)
    # The same model alias on two engines need not refer to the same weights.
    scope = (connection.binding if connection else None, model)
    with serving.turn(connection, model) as inference:
        response = _turn(
            server, record, scope, question, token, cap, observe, available, first, resolve, extra,
            validate, current, model,
        )
    return {**response, "inference": inference}


def _turn(
    server, record, scope, question, token, cap, observe, available, first, resolve, extra,
    validate, current, model,
):
    if not hasattr(server, "inquiries"):
        server.inquiries = OrderedDict()
    threads = server.inquiries
    now = time.monotonic()
    for key in list(threads):
        if now - threads[key]["at"] > TTL:
            del threads[key]
    previous = threads.get(token)
    if token and (not previous or previous["record"] != record or previous.get("backend") != scope):
        raise ValueError("对话已结束，或记录、模型已更改，请开始新对话。")
    view = {"budget_ms": cap, "prior_ms": None, "prior_slider": None, "prior_run": None}
    history = []
    if previous:
        # Never send a previous turn to a different job or to a changed device record.
        snapshot = observe(["unknown"], view)
        if previous["digest"] != snapshot["context_sha256"]:
            raise ValueError("记录已更新，请开始新对话以使用最新证据。")
        history = previous["history"]
        view.update(prior_ms=previous["limit"], prior_slider=previous["slider"], prior_run=previous["run"])
    prior = history[-1]["ops"] if history else []
    hints = first(view, prior)
    blocked = bool(obs.GUARD.search(question) or re.search("天气|股票|双色球|笑话|写首诗", question))
    if blocked:
        hints = ["unknown"]
    log = []
    data = {"问题": _clean(question, 1000), "可查": available}
    if history:
        data["前文"] = [{k: v for k, v in item.items() if k != "advice"} for item in history[-2:]]
    intro = {"mode": "rules", "steps": log}
    proposed = hints[0]
    ok = bool(model and not blocked and any(k != "unknown" for k in available))
    if ok:
        planned = lab_help.with_model({}, model, lambda m: _call(m, PLAN, data, "tool", available, log))
        if "tool" in planned:
            proposed = planned["tool"]
        else:
            intro["planner_issue"] = planned.get("fallback_reason")
            if not log and "不完整" not in str(intro["planner_issue"]):
                ok = False
                intro["fallback_reason"] = intro["planner_issue"]
    ops = ["unknown"] if blocked else resolve(hints, proposed)
    if proposed not in ops and model:
        log.append({"step": "focus", "tool": ops[0]})
    proof = observe(ops, view)
    if previous and previous["digest"] != proof["context_sha256"]:
        raise ValueError("记录已更新，请开始新对话。")
    if ok and ops != ["unknown"]:
        more = {} if len(ops) >= 3 else extra(ops)
        if more and not re.search(r"驱动|端口|类型|回读|只问|只回答|几次编译", question):
            remaining = {"finish": "证据已足够", **more}
            step = {"当前问题": data["问题"], "已查": _materials(proof), "可补查": remaining}
            if history and proof.get("kind") == "studio_record":
                step["上文"] = history[-1]["finding"]
            follow = lab_help.with_model({}, model, lambda m: _call(m, CHECK, step, "next", remaining, log))
            next_tool = follow.get("next", "finish")
            if next_tool != "finish":
                ops = [*ops, next_tool]
                extended = observe(ops, view)
                if proof["context_sha256"] != extended["context_sha256"]:
                    raise ValueError("补查期间实验记录已更新，请重新提问。")
                proof = extended
        reply = lab_help.with_model(
            {}, model, lambda m: _writer(m, question, history, proof, log, validate)
        )
        if "text" in reply:
            intro.update(mode="llm", model=model, analysis=reply)
        else:
            intro["fallback_reason"] = reply.get("fallback_reason") or "未取得可核对的模型解读。"
    if model and server.model != current:
        raise ValueError("会话中的模型已切换，请重新提问。")
    if model and (log or intro.get("fallback_reason")):
        intro["attempted_model"] = model
    if ops != ["unknown"]:
        timed = proof.get("timing", {}).get("caps_ms")
        updated = history + [
            {
                "question": _clean(question, 180),
                "ops": ops,
                "finding": _clean(proof.get("headline", proof["answer"]), 150),
            }
        ]
        if intro.get("analysis"):
            updated[-1]["advice"] = _clean(intro["analysis"]["text"], 180)
        if not token:
            token = secrets.token_hex(16)
        threads[token] = dict(
            at=time.monotonic(),
            record=record,
            backend=scope,
            history=updated[-3:],
            digest=proof["context_sha256"],
            slider=cap,
            limit=timed[-1] if timed else None,
            run=proof.get("timing", {}).get("run"),
        )
        threads.move_to_end(token)
        if len(threads) > MAX_THREADS:
            threads.popitem(last=False)
    return {**intro, "proof": proof, "conversation": token}
