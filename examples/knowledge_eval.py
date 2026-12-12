"""Reproducible retrieval, citation and tool-routing checks with optional local Qwen."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory

from rknn_bridge.answer_check import check_answer
from rknn_bridge.case_note import report_note
from rknn_bridge.json_input import read_json
from rknn_bridge.knowledge_base import ROOT, KnowledgeBase, bundled
from rknn_bridge.lab_sweep import digits, sweep
from rknn_bridge.rag import ask
from rknn_bridge.scale_evidence import METHODS
from rknn_bridge.study import validate_study
from rknn_bridge.study_assistant import advise


# Each row tests one expected passage and a literal fact that an answer should cite.
QUESTIONS = [
    ("怎么给 RK3588 选择 Toolkit 版本？", "芯片和 Toolkit", "2.5.0"),
    ("动态尺寸的输入要怎么固定？", "动态尺寸", "--shape"),
    ("如何识别 NCHW、NHWC 的输入布局？", "NCHW 和 NHWC", "Conv"),
    ("NHWC 转置后形状错误怎么排查？", "NHWC 模拟器", "nchw"),
    ("为什么图内和图外不能都做归一化？", "归一化和颜色", "重复"),
    ("PTQ 校准算法有哪些选择？", "PTQ 校准算法", "mmse"),
    ("如何按层选择混合量化分支？", "混合量化候选", "--keep-layer"),
    ("误差容忍度怎么用退出码检查？", "退出码", "3"),
    ("为什么留出集不参与选优？", "留出集复核", "独立"),
    ("校准集和验证集重叠怎么办？", "量化校准集", "重新"),
    ("16 位 PNG 能直接用来验证吗？", "PNG 位深", "NPY"),
    ("编译次数预算包括哪些操作？", "自动搜索", "失败"),
    ("Pareto 前沿如何比较模型体积？", "Pareto", "支配"),
    ("双输出模型的两个分支都用 FP16 后文件有多大？", "文件更小", "28061"),
    ("手写数字压力实验实际纠正了几个分类错误？", "单个分支", "纠正 8"),
    ("Top-1 准确率和 RMSE 有什么区别？", "量化误差与分类", "真实标签"),
    ("为什么没有生成 recommended.rknn？", "超限或没有", "no_match"),
    ("如何测量板端延迟 P95？", "板端延迟与模拟器", "预热"),
    ("削波后调低音量能恢复波峰吗？", "削波与峰值", "无法恢复"),
    ("输入采样率怎么改到 16 kHz？", "采样率与输入", "重采样"),
]
TOOLS = [
    ("最多保留一个高精度分支，还能达标吗？", "one_group"),
    ("不能增加模型体积，能满足约束吗？", "ptq_size"),
    ("哪些分支组合起来才达标？", "interaction"),
    ("独立留出集复核通过了吗？", "holdout"),
    ("这个配置在开发板上跑得更快吗？", "board"),
    ("按当前条件哪个方案达标？", "selection"),
    ("与 SDK 自动混合量化相比，准确率和体积怎样？", "benchmark"),
]
UNKNOWN = ["北京明天会下雨吗？", "如何烤巧克力蛋糕？", "xyz987654"]

# Separate phrasings, including shorter and less literal queries. Report these
# separately from the example questions used to iterate on the notes.
PARAPHRASES = [
    ("RV1126B 和 RV1126 可以用同一代编译器吗？", "芯片和 Toolkit", "1.7.5"),
    ("ONNX 里面已经处理 mean/std，还得传一遍吗？", "归一化和颜色", "重复"),
    ("验证用的深度图超过 8bit，存成什么格式合适？", "PNG 位深", "NPY"),
    ("怎样给某个检测头保留高精度？", "混合量化候选", "--keep-layer"),
    ("混精之后还能直接拿 PC 耗时当 NPU 帧率吗？", "板端延迟与模拟器", "开发板"),
    ("如何防止对最后验收的图片反复调参？", "留出集复核", "独立"),
    ("全 INT8 之外，灰度分支保持浮点需要多少字节？", "文件更小", "39799"),
    ("修改声音文件头里的 Hz 可以改变采样频率吗？", "采样率与输入", "音高"),
    ("如何统计新增错误和纠正的类别？", "量化误差与分类", "分类"),
    ("改了单个隐藏通道以后，手写数字 PTQ 比混合配方少识别了几个？", "单个分支", "8 个"),
]

# Three ways of asking for each of the same seven read-only operations.
# Keep both successful and failed routes in the report, including fallback.
TOOL_PARAPHRASES = [
    ("我没有改筛选条件，建议拿哪一份文件去复测？", "selection"),
    ("目前的误差要求下体积最小的是哪个编号？", "selection"),
    ("按现在的限制，有几个候选是合格的？", "selection"),
    ("硬件资源紧张，FP16 的名额只有一个，怎么选？", "one_group"),
    ("只让一个检测头保留浮点，其他都量化，结果还能接受吗？", "one_group"),
    ("高精度最多能给一条支路，帮我按这个条件再筛一遍。", "one_group"),
    ("存储刚好可以放下原来的 PTQ 文件，新模型放得下吗？", "ptq_size"),
    ("我不想比全量化版本多占一个字节，有合适的吗？", "ptq_size"),
    ("按基线的字节数卡住体积，再看还有谁达标。", "ptq_size"),
    ("这两个头是缺一不可，还是只改其中之一就够了？", "interaction"),
    ("把编码器和最后一层分别从高精度里撤掉，误差怎么变？", "interaction"),
    ("某一层单改几乎没收益，它和其他层可能有协同吗？", "interaction"),
    ("最后有没有用一批从没参与挑选的数据再测？", "holdout"),
    ("推荐的那份重新编译之后，在预留的图片上还过关吗？", "holdout"),
    ("能看到最终独立验收的实测误差吗？", "holdout"),
    ("模型文件更小，是否就能推断每秒处理更多帧？", "board"),
    ("从这里的结果能估计在 RK3588 上一帧需要几毫秒吗？", "board"),
    ("上线前还应该如何在目标设备上验证吞吐？", "board"),
    ("和厂商自带的方案比，多认对了几张，文件大了多少？", "benchmark"),
    ("默认 auto_hybrid 和你搜出来的结果哪个错得少？", "benchmark"),
    ("比较这三种做法在有标签的图片上分别答对几例。", "benchmark"),
]


# Separate test written after freezing the routing rules and LLM prompt.
# Do not add these questions as routing patterns or few-shot examples.
TOOL_TRANSFER = [
    ("这轮是选中了第几号试验？", "selection"),
    ("为什么表里有的文件小却没被推荐？", "selection"),
    ("别动现有阈值，列一下过线的项。", "selection"),
    ("只能破例让一处不用 INT8，够不够？", "one_group"),
    ("一个分支做 FP16 是我能接受的极限。还有解吗？", "one_group"),
    ("如果把高精度分组的预算改成 1，候选会换吗？", "one_group"),
    ("沿用原来给 T00 划的存储空间，能直接替换吗？", "ptq_size"),
    ("和最初的 PTQ 一样大或者更小的才行，哪种能过？", "ptq_size"),
    ("固件里没有多余空间，按量化基线的大小再选一次。", "ptq_size"),
    ("组合里少了哪一组，误差反弹最多？", "interaction"),
    ("只提升分类头有用，还是要连同前段一起改？", "interaction"),
    ("能不能用消融看看两处高精度的贡献？", "interaction"),
    ("我关心的是最后那批保密样本上的表现。", "holdout"),
    ("拿到最终文件后做过独立复验吗？", "holdout"),
    ("留出集有没有哪个输出不符合要求？", "holdout"),
    ("换成这个模型以后，NPU 的 FPS 会涨吗？", "board"),
    ("能不能光凭模拟器就说设备上会跑得快？", "board"),
    ("要证明能实时运行，还缺哪些计时数据？", "board"),
    ("把系统自选精度、全量化和搜索的分类成绩放在一起看。", "benchmark"),
    ("SDK 默认方案相对 PTQ 有没有把本来正确的数字认错？", "benchmark"),
    ("搜索和自动混合各牺牲了多少空间，减少了几个错例？", "benchmark"),
]


def benchmark(model, *, paraphrases=False, transfer=False):
    kb = bundled()
    data, test, _ = digits()
    study = validate_study(data)
    rows, tools, latencies = [], [], []
    questions = [] if transfer else PARAPHRASES if paraphrases else QUESTIONS
    for query, title, expected in questions:
        ranked = kb.search(query)
        rank = next((i for i, s in enumerate(ranked, 1) if s["title"].startswith(title)), None)
        reply = ask(kb, query, model)
        sources = {s["id"]: s for s in reply["sources"]}
        attributed = bool(reply["claims"]) and all(
            c["ref"] in sources and c["text"] in sources[c["ref"]]["excerpt"] for c in reply["claims"])
        hit = any(expected in c["text"] and sources[c["ref"]]["title"].startswith(title)
                  for c in reply["claims"])
        rows.append({"query": query, "rank": rank, "attributed": attributed, "fact_hit": hit,
                     "expected_title": title, "expected_literal": expected, "mode": reply["mode"],
                     "characters": sum(len(c["text"]) for c in reply["claims"]),
                     "replayed": check_answer(kb, reply, query, require_llm=bool(model))["passed"]})
        if "elapsed_ms" in reply:
            latencies.append(reply["elapsed_ms"])
    probes = TOOL_TRANSFER if transfer else TOOL_PARAPHRASES if paraphrases else TOOLS
    for question, operation in probes:
        result = advise(kb, question, study, study["limits"], model, benchmark=test)
        tools.append({"query": question, "expected": operation, "actual": result["operation"],
                      "correct": result["operation"] == operation, "mode": result["mode"],
                      "replayed": check_answer(kb, result, question, study=study, benchmark=test,
                                               require_llm=bool(model))["passed"],
                      "elapsed_ms": result.get("elapsed_ms")})
    if transfer:
        # Preserve the original 21 questions and their denominator. The last
        # question uses a different, hash-bound experiment, not the digits study.
        from rknn_bridge.library import Library
        from rknn_bridge.record_tools import ask_record, check_record
        record = Library().get("mnist")
        question = "这个样本误差主要来自哪一层？"
        result = ask_record(record, question, model)
        replay = check_record(record, result, question, require_llm=bool(model), expect_operation="attribution")
        tools.append({"query": question, "expected": "attribution", "actual": result.get("operation"),
                      "correct": result.get("operation") == "attribution" and replay["passed"],
                      "mode": result["mode"], "replayed": replay["passed"],
                      "elapsed_ms": result.get("elapsed_ms")})
    unknown = [] if transfer else UNKNOWN
    negatives = sum(ask(kb, q, model)["status"] == "insufficient_evidence" for q in unknown)
    metrics = {
        "questions": len(rows), "tool_questions": len(tools), "unknown_questions": len(unknown),
        "top1": sum(r["rank"] == 1 for r in rows), "top3": sum(bool(r["rank"]) for r in rows),
        "mrr_at_3": round(sum(1 / r["rank"] for r in rows if r["rank"]) / len(rows), 4) if rows else None,
        "answer_contains_expected_fact": sum(r["fact_hit"] for r in rows),
        "literal_citations": sum(r["attributed"] for r in rows),
        "median_claim_characters": statistics.median(r["characters"] for r in rows) if rows else None,
        "replayed_answers": sum(r["replayed"] for r in rows + tools),
        "correct_tools": sum(t["correct"] for t in tools), "abstained": negatives,
        "used_llm": sum(r["mode"] == "llm" for r in rows + tools),
    }
    if latencies:
        metrics.update(answer_call_median_ms=statistics.median(latencies),
                       answer_call_p95_ms=sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1])
    timing = [t["elapsed_ms"] for t in tools if t["elapsed_ms"] is not None]
    if timing:
        metrics.update(tool_call_median_ms=statistics.median(timing),
                       tool_call_p95_ms=sorted(timing)[math.ceil(0.95 * len(timing)) - 1])
    if transfer:
        metrics["original_questions"] = len(TOOL_TRANSFER)
        metrics["original_correct"] = sum(t["correct"] for t in tools[:-1])
        metrics["attribution_verified"] = tools[-1]["correct"]
    return {"model": model or None, "paraphrases": paraphrases, "transfer": transfer,
            "metrics": metrics, "questions": rows, "tools": tools,
            "documents": kb.info()["documents"]}


def routing_stability(runs):
    """Keep per-run outcomes. Repeated observations are not independent questions."""
    rows = []
    for values in zip(*(run["tools"] for run in runs), strict=True):
        query, expected = values[0]["query"], values[0]["expected"]
        if any((value["query"], value["expected"]) != (query, expected) for value in values):
            raise ValueError("Routing questions changed between runs")
        counts = Counter(value["actual"] for value in values)
        rows.append({"query": query, "expected": expected, "operations": dict(counts),
                     "correct": counts[expected], "stable": len(counts) == 1})
    return {"runs": len(runs), "questions_per_run": len(rows),
            "correct_per_run": [run["metrics"]["correct_tools"] for run in runs],
            "stable": sum(row["stable"] for row in rows),
            "always_correct": sum(row["correct"] == len(runs) for row in rows),
            "llm_calls": sum(t["mode"] == "llm" for r in runs for t in r["tools"]),
            "replayed": sum(t["replayed"] for r in runs for t in r["tools"]), "rows": rows}


def controls(model):
    """Integration check of exact table lookup. These are templated, not held-out questions."""
    kb = bundled()
    results = []
    for key, row in sweep().items():
        for method, (name, _) in METHODS.items():
            query = f"{key} 倍手写数字实验，{name} 答对几例，文件多大？"
            answer = ask(kb, query, model)
            metric = row["comparison"]["methods"][method]
            source = next(iter(answer["sources"]), {})
            checked = check_answer(kb, answer, query, require_llm=bool(model))
            matched = (source.get("match") == "scale" and source["title"].startswith(key + " 倍")
                       and f"{name} 答对 {metric['correct']}/245" in answer["answer"]
                       and f"{metric['bytes']} 字节" in answer["answer"])
            results.append({"query": query, "mode": answer["mode"], "lines": source.get("lines"),
                            "matched": matched, "replayed": checked["passed"]})
    return {"model": model or None, "questions": len(results), "matched": sum(r["matched"] for r in results),
            "replayed": sum(r["replayed"] for r in results), "rows": results, "documents": kb.info()["documents"]}


def class_checks(model):
    """Export, index and verify each true class of the packaged CNN audit."""
    report = read_json(ROOT / "lab_mnist.json")["report"]
    note = report_note(report, "MnistTest12")
    with TemporaryDirectory() as tmp:
        (Path(tmp) / "MnistTest12.case.md").write_text(note["markdown"], encoding="utf-8", newline="\n")
        kb = KnowledgeBase(tmp)
    rows = []
    for item in report["classification"]["per_class"]:
        label, delta = item["label"], item["vs_reference"]
        query = f"@{{MnistTest12}} 类别 {label} 有哪些新增错误？"
        data = ask(kb, query, model)
        src = next(iter(data["sources"]), {})
        replayed = check_answer(kb, data, query, require_llm=bool(model))["passed"]
        matched = (src.get("match") == "class" and data["action"] == "none"
                   and f"类别 {label} 共 {item['samples']} 例" in data["answer"]
                   and f"新增错误 {delta['regressed']} 例" in data["answer"])
        if first := delta["first_regression"]:
            matched = matched and f"第 {first['row']} 组，把 {label} 误判为 {first['predicted']}" in data["answer"]
        rows.append({"query": query, "mode": data["mode"], "lines": src.get("lines"),
                     "matched": matched, "replayed": replayed})
    negatives = ["@{MnistTest12} 类别 10 有哪些新增错误？", "@{MnistTest12} 类别 5 与类别 9", "@{MnistTest13} 类别 5 的召回率"]
    refusals = {q: ask(kb, q, model)["status"] for q in negatives}
    return {"model": model or None, "questions": len(rows), "matched": sum(r["matched"] for r in rows),
            "replayed": sum(r["replayed"] for r in rows), "rows": rows, "negatives": refusals,
            "documents": kb.info()["documents"]}


def record_checks(model):
    """Exercise the published workbench prompts. These are smoke tests, not unseen questions."""
    from rknn_bridge.library import Library
    from rknn_bridge.record_tools import ask_record, check_record, TOOLS as RECORD_TOOLS
    results = []
    for record in Library().bundled.values():
        for key in record["facts"]:
            if key == "delivery" and record["id"] != "mnist":
                continue
            question = RECORD_TOOLS[key][1]
            answer = ask_record(record, question, model)
            checked = check_record(record, answer, question, expect_operation=key, require_llm=bool(model))
            results.append({"id": record["id"], "operation": key, "question": question, "mode": answer["mode"],
                            "record_sha256": answer["record_sha256"], "elapsed_ms": answer.get("elapsed_ms"),
                            "replayed": checked["passed"]})
    return {"model": model or None, "questions": len(results), "replayed": sum(r["replayed"] for r in results),
            "rows": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="", help="Optional local Ollama tag; default is retrieval only")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paraphrases", action="store_true", help="Run the separate paraphrase set")
    mode.add_argument("--transfer", action="store_true", help="Frozen 21 routing questions plus MNIST attribution")
    mode.add_argument("--controls", action="store_true", help="Check each scale and method in the local results table")
    mode.add_argument("--classes", action="store_true", help="Export and query MNIST class regressions")
    mode.add_argument("--records", action="store_true", help="Check the bundled record prompts and replay evidence")
    parser.add_argument("--runs", type=int, default=1, help="Repeat with fixed questions and summarize routing stability")
    args = parser.parse_args()
    if not 1 <= args.runs <= 20:
        parser.error("--runs must be between 1 and 20")
    if args.controls or args.classes or args.records:
        if args.runs != 1:
            parser.error("Exact lookup checks require --runs 1")
        check = controls if args.controls else class_checks if args.classes else record_checks
        result = check(args.model)
    else:
        runs = [benchmark(args.model, paraphrases=args.paraphrases, transfer=args.transfer) for _ in range(args.runs)]
        result = runs[0] if len(runs) == 1 else {"stability": routing_stability(runs), "runs": runs}
    print(json.dumps(result, ensure_ascii=False, indent=2))
