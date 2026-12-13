"""Offline end-to-end review regression using the fixed RK3588 example and the real local HTTP API."""

import argparse
import json
import tempfile
import threading
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from rknn_bridge import __version__
from rknn_bridge.json_input import canonical_digest
from rknn_bridge.studio.fleet_data import PIN as FLEET
from rknn_bridge.studio.http import create_server
from rknn_bridge.studio.showcase import PINNED

# Every expected operation and fact is required. Extra relevant operations are recorded.
CASES = (
    ("为什么推荐这个方案？", ("decision",), ("推荐 T03", "5/6")),
    ("能不能说明这次做了几次编译？", ("decision",), ("实际编译 5/6",)),
    ("这个模型的目标芯片和颜色布局是什么？", ("recipe",), ("RK3588", "RGB", "NCHW")),
    ("输入如何预处理？", ("recipe",), ("letterbox", "114", "32×32")),
    ("校准、验证、留出各多少张？", ("splits",), ("校准 16", "验证 8", "留出 8")),
    ("样本是怎么去重和划分的？", ("splits",), ("按张量去重 0", "2026")),
    ("类别 5 有哪些新增错误？", ("errors",), ("不能推断新增错例",)),
    ("这次改写了哪些节点？", ("patch",), ("没有图适配记录",)),
    ("Qwen 优先选了哪些分支，实际命中了吗？", ("priority",), ("没有量化学习的排序记录",)),
    ("独立复核的误差是多少？", ("holdout",), ("留出集 luma/result RMSE 0.02962129",)),
    ("哪份样本的平方误差占比最高？", ("peaks",), ("#3", "12.94%", "#1", "13.01%")),
    ("留出集谁贡献的平方误差最大？", ("peaks",), ("#3", "12.94%")),
    (
        "每个分支单独保留有什么影响？",
        ("interaction",),
        ("1/2", "单独保留 luma/*", "单独保留 edges_int8", "0.3478187"),
    ),
    ("把两个分支分别撤掉以后会怎样？", ("interaction",), ("+4.276295", "T01")),
    ("只保留一组高精度还能过吗？", ("one_group",), ("T02", "39799", "未对新条件重新做独立复核")),
    ("如果只留一个头，RKNN 有多大？", ("one_group",), ("T02", "39799")),
    ("体积不能超过 PTQ，怎么选？", ("ptq_size",), ("31108", "T03", "28061")),
    ("板端实测的精度如何，能交付吗？", ("device",), ("历史实测回放", "8/8", "实机 luma/result RMSE")),
    ("回读端口的布局和数据类型是什么？", ("device",), ("NHWC", "FP16")),
    ("板端能跑到多少 FPS？", ("speed",), ("不能据此给出应用 FPS",)),
    ("上板之后能过门限吗，延迟有数据吗？", ("device", "speed"), ("8/8", "768", "1.005363")),
    ("实测延迟多少毫秒？", ("speed",), ("0.211456", "1.005363", "1.653147")),
    ("板端 P95 能控制在 1 ms 内吗？", ("speed",), ("超时 39/768", "门限未通过")),
    ("假如给 2 毫秒的时延预算呢？", ("speed",), ("超时 2/768", "门限通过")),
    ("今天的天气怎么样？", ("unknown",), ("没有能用本次任务证据回答",)),
)


PAIRED = (
    ("这次调度的执行顺序和核心掩码是什么？", ("schedule",), ("掩码 1", "掩码 2", "160 轮")),
    ("分核后总时延 P95 分别是多少？", ("timeouts",), ("0.674617", "0.850782")),
    ("哪一个模型排队最久？", ("queue",), ("0.396402", "0.122427")),
    ("同核与分核交替复测有什么差异？", ("pairs",), ("678/3200", "28/3200")),
    (
        "同核与分核的首轮超时有多少次？",
        ("startup",),
        ("首轮超时 17 次", "首轮超时 20 次", "其余 3180 次"),
    ),
    ("如果预算放宽到 2 ms 呢？", ("budget",), ("15/3200", "2/3200", "未改动")),
    ("假设改为 1 毫秒预算，会超时多少次？", ("budget",), ("678/3200", "28/3200", "未改动")),
    ("帮我找天气预报", ("unknown",), ("无法回答",)),
)


FOLLOW_UPS = (
    ("这批现场数据还过不过、哪些样本是新的？", ("field",), ("没有可核对的现场回灌批次",)),
    ("回灌之后原配方还能用吗？", ("field",), ("不能推断新数据是否过线",)),
    ("只跑普通PTQ时的亮度误差有多大？", ("trials",), ("T00", "luma/result RMSE 0.3478187", "31108")),
    (
        "普通 PTQ 和推荐方案的误差、体积差多少？",
        ("trials",),
        ("验证集共 8 份", "从 T00 到 T03", "-3047", "-91.40%", "4.276295 → 0"),
    ),
    ("T02 和 T03 哪个更小？", ("trials",), ("从 T02 到 T03", "39799", "28061", "-11738")),
    ("能看一下 T99 吗？", ("trials",), ("搜索表中没有这个候选编号",)),
)


def run(model):
    rows = []
    with tempfile.TemporaryDirectory() as tmp, create_server(Path(tmp), model=model) as server:
        client = build_opener(ProxyHandler({}))
        base = f"http://127.0.0.1:{server.server_port}/api/studio/"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with client.open(base + "home", timeout=10) as response:
                token = json.load(response)["session"]

            def post(action, **params):
                payload = json.dumps(params, ensure_ascii=False).encode()
                request = Request(
                    base + route + action,
                    data=payload,
                    headers={"X-RKNN-Session": token, "Content-Type": "application/json"},
                )
                with client.open(request, timeout=110) as response:
                    return json.load(response)

            suite = [("jobs/showcase/", case) for case in CASES] + [
                ("schedules/case/", case) for case in PAIRED
            ]
            suite.extend(("jobs/showcase/", case) for case in FOLLOW_UPS)
            for route, (question, required, phrases) in suite:
                reply = post("ask", question=question)
                proof = reply["proof"]
                found = proof["operations"]
                verified = post("verify-answer", question=question, proof=proof)["passed"]
                if not rows:
                    tampered = dict(proof, answer="通过")
                    if post("verify-answer", question=question, proof=tampered)["passed"]:
                        raise RuntimeError("回答内容被改写后仍通过复算。")
                missing = [phrase for phrase in phrases if phrase not in proof["answer"]]
                correct_mode = reply["mode"] == ("llm" if model else "rules")
                matched = set(required).issubset(found)
                proposed = reply.get("proposed_tools", found)
                passed = bool(
                    verified and correct_mode and matched and not missing and proof["citations"]
                )
                row = {
                    "case": route,
                    "question": question,
                    "required": list(required),
                    "before_guard": proposed,
                    "tools": found,
                    "missing": missing,
                    "model": reply.get("model"),
                    "mode": reply["mode"],
                    "guard": reply.get("guard"),
                    "recomputed": verified,
                    "proof_sha256": canonical_digest(proof),
                    "passed": passed,
                }
                rows.append(row)
                print("PASS" if passed else "FAIL", question, found, missing, flush=True)
        finally:
            server.shutdown()
            thread.join()
    return {
        "bridge": __version__,
        "case_sha256": PINNED["summary.json"],
        "fleet_sha256": FLEET,
        "suite_sha256": canonical_digest(suite),
        "model": model or None,
        "count": len(rows),
        "passed": sum(v["passed"] for v in rows),
        "model_calls_answered": sum(v["mode"] == "llm" for v in rows),
        "recomputed": sum(v["recomputed"] for v in rows),
        "guarded": sum(bool(v["guard"]) for v in rows),
        "exact_before_guard": sum(set(v["before_guard"]) == set(v["required"]) for v in rows),
        "exact_after_guard": sum(set(v["tools"]) == set(v["required"]) for v in rows),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="", help="Optional local Ollama model. Falling back to rules fails the test."
    )
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    result = run(args.model)
    print(
        f"{result['passed']}/{result['count']} passed, {result['recomputed']} recomputed, "
        f"{result['model_calls_answered']} via local model, {result['guarded']} with guard"
    )
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
            f.write("\n")
    return int(result["passed"] != result["count"])


if __name__ == "__main__":
    raise SystemExit(main())
