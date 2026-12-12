"""Offline RKLLM evidence checks and leave-one-question-out diagnostics."""

import json
import math
import re
from pathlib import Path

from .fingerprints import file_digest
from .json_input import MAX_LIBRARY_RECORD, canonical_digest, read_json
from .llm_study import datasets, model_hash, summarize, validate_record
from .recipe import write_text_new

COMPARISON = "rkllm-comparison.private.json"


def _check_inputs(record, calibration, holdout):
    cal, test, stats = datasets(calibration, holdout)
    if stats != record["datasets"]:
        raise ValueError("校准或留出问答与编译计划不一致。")
    return cal, test


def _disjoint(cal, test, previous):
    if not isinstance(previous, list) or not previous:
        raise ValueError("历史留出集应是非空问答数组。")
    _, retained, _ = datasets(cal + previous, test)
    if len(retained) != len(test):
        raise ValueError("本次留出问题与历史留出集重复。")


def pooled_preview(previous, record, calibration, prior_holdout, holdout):
    """Only combine disjoint questions for byte-identical builds and the same floating reference."""
    _, old = _check_inputs(previous, calibration, prior_holdout)
    cal, test = _check_inputs(record, calibration, holdout)
    _disjoint(cal, test, old)
    if any(previous[k] != record[k] for k in ("model_sha256", "reference_sha256", "version")):
        raise ValueError("两次实验的模型、浮点参考或 SDK 不同。")
    if len(previous["trials"]) != len(record["trials"]):
        raise ValueError("两次实验的候选数量不相同。")
    limits = record["limits"]
    combined = []
    for a, b in zip(previous["trials"], record["trials"], strict=True):
        if a["artifact_sha256"] != b["artifact_sha256"] or a["recipe"] != b["recipe"]:
            raise ValueError("两批数据的 RKLLM 二进制指纹或配方不同，禁止合并。")
        scores = a["scores"] + b["scores"]
        summary = summarize(scores, limits["max_perplexity"], limits["min_token_agreement"])
        combined.append({"id": b["id"], "artifact_sha256": b["artifact_sha256"], **summary})
    return {
        "preview": True,
        "limits": limits,
        "holdouts": [s["datasets"]["holdout"] for s in (previous, record)],
        "trials": combined,
    }


def confirmation(previous):
    """Build the second tutorial from published QA, summary and the original score rows."""
    inputs = read_json(Path(__file__).with_name("lab_rkllm_inputs.json"))
    record = validate_record(read_json(Path(__file__).with_name("lab_rkllm.json")))
    check_plan(record, inputs["plan"])
    record["pooled_preview"] = pooled_preview(
        validate_record(previous), record, inputs["calibration"], inputs["previous"], inputs["holdout"]
    )
    return record


def replay_comparison(record, payload, report_sha256):
    """Rebuild a local comparison from the private inputs, never from its displayed metrics."""
    if (
        payload["kind"] != "rkllm_comparison"
        or type(payload["schema_version"]) is not int
        or payload["schema_version"] != 1
        or payload["report_sha256"] != report_sha256
    ):
        raise ValueError("两批试算文件与本轮报告不匹配。")
    check_plan(record, payload["plan"])
    return pooled_preview(
        validate_record(payload["previous_report"]),
        record,
        payload["calibration"],
        payload["previous_holdout"],
        payload["holdout"],
    )


def check_plan(record, plan):
    """Bind the score report to the pre-build choices, including the exact data split."""
    spec = dict(record["trials"][0]["recipe"])
    del spec["hybrid_rate"]
    fields = (
        "kind",
        "schema_version",
        "version",
        "model",
        "model_sha256",
        "reference_sha256",
        "datasets",
        "budget",
        "requested_rates",
        "limits",
        "reference",
        "backend",
    )
    expected = {k: record[k] for k in fields}
    expected.update(trials=[], recipe=spec)
    if canonical_digest(plan) != canonical_digest(expected):
        raise ValueError("报告与编译前的 RKLLM 计划不一致，请核对输入、配方、预算和门限。")


def without_one(trial, limits):
    """Linear in held-out questions. Compute changes over tokens, never average per-question rates."""
    scores = trial["scores"]
    total = math.fsum(v["quantized_nll"] for v in scores)
    if len(scores) < 2:
        return
    for i, row in enumerate(scores):
        n = trial["tokens"] - row["tokens"]
        matches = trial["matches"] - row["matches"]
        agreement = matches / n
        nll = total - row["quantized_nll"]
        if nll < total * 1e-9:
            # One question accounts for nearly all loss. Avoid cancellation on removal.
            nll = math.fsum(v["quantized_nll"] for j, v in enumerate(scores) if j != i)
        try:
            ppl = math.exp(nll / n)
        except OverflowError:
            ppl = None
        passed = (
            ppl is not None
            and ppl <= limits["max_perplexity"]
            and agreement >= limits["min_token_agreement"]
        )
        yield {
            "question": i + 1,
            "tokens": n,
            "matches": matches,
            "perplexity": ppl,
            "token_agreement": agreement,
            "passed": passed,
            "changed": passed != trial["passed"],
        }


def sensitivity(record, *, show=0, limit=None):
    """Summaries for all trials, with bounded detail for the browser and no raw question text."""
    result = []
    for trial in record["trials"][:limit]:
        row = {
            "id": trial["id"],
            "hybrid_rate": trial["recipe"]["hybrid_rate"],
            "passed": trial["passed"],
            "matches": trial["matches"],
            "perplexity": trial["perplexity"],
            "token_agreement": trial["token_agreement"],
            "float_perplexity": trial["float_perplexity"],
            "failures": trial["failures"],
            "tokens": trial["tokens"],
            "examined": 0,
            "flips": 0,
            "first_flips": [],
            "agreement_low": None,
            "agreement_high": None,
            "examples": [],
        }
        for deleted in without_one(trial, record["limits"]):
            row["examined"] += 1
            if deleted["changed"]:
                row["flips"] += 1
                if len(row["first_flips"]) < 16:
                    row["first_flips"].append(deleted["question"])
            if len(row["examples"]) < show:
                row["examples"].append(deleted)
            rate = deleted["token_agreement"]
            for name, op in (("agreement_low", min), ("agreement_high", max)):
                row[name] = rate if row[name] is None else op(row[name], rate)
        result.append(row)
    return result


def answer(record, question):
    """Respond only with values derived from this report's per-question scores."""
    if re.search(r"两批|合并|跨批|汇总两|两轮", question):
        if record.get("comparison_invalid"):
            return "本地两批试算资料未通过复核，不能合并。请用 check-rkllm 核对问答和报告。", []
        preview = record.get("pooled_preview")
        if not preview:
            return "本记录没有经过指纹与问答去重核对的两批数据，不能合并。", []
        items = []
        for t in preview["trials"]:
            verdict = "通过" if t["passed"] else "未通过"
            items.append(
                (
                    t["id"],
                    f"困惑度 {t['perplexity']:.4f}，一致率 "
                    f"{t['matches']}/{t['tokens']}（{t['token_agreement']:.2%}），{verdict}",
                )
            )
        text = "、".join(f"{v['samples']} 题" for v in preview["holdouts"])
        limits = preview["limits"]
        return (
            f"两批为 {text}。同档二进制相同，按答案 token 合并试算。"
            f"困惑度上限 {limits['max_perplexity']:g}，一致率下限 {limits['min_token_agreement']:.2%}。"
            + "。".join(f"{k} {v}" for k, v in items)
            + "。事后试算不改变原验收。"
        ), items
    if not re.search(r"逐题|移除|删掉|删去|去掉|排除|剔除|稳不稳|敏感性|稳定性", question):
        return None
    if record["datasets"]["holdout"]["samples"] < 2:
        return "仅有一条留出问答，移除后没有可复算的数据。", []
    numbers = {int(n) for n in re.findall(r"(?:第|#)\s*([0-9]+)", question)}
    if re.search(r"(?:第|#)\s*(?:[+−-]|[0-9]+[.][0-9]|[零一二三四五六七八九十])", question):
        return "请用正整数指定一个留出问题编号。", []
    if len(numbers) > 1 or any(n < 1 or n > record["datasets"]["holdout"]["samples"] for n in numbers):
        return "请指定一个有效的留出问题编号。", []
    items = []
    if numbers:
        number = numbers.pop()
        for trial in record["trials"][:16]:
            row = next(r for r in without_one(trial, record["limits"]) if r["question"] == number)
            ppl = "超出数值范围" if row["perplexity"] is None else f"{row['perplexity']:.4f}"
            verdict = "通过" if row["passed"] else "未通过"
            items.append(
                (
                    f"{trial['id']} 去掉第 {number} 题",
                    f"困惑度 {ppl}，一致率 {row['matches']}/{row['tokens']}（{row['token_agreement']:.2%}），{verdict}",
                )
            )
    else:
        for trial in sensitivity(record, limit=16):
            ids = "、".join(f"#{v}" for v in trial["first_flips"])
            label = "，包括 " + ids if ids else ""
            items.append(
                (
                    trial["id"],
                    f"逐题移除后有 {trial['flips']}/{trial['examined']} 次改变结论{label}，"
                    f"一致率范围 {trial['agreement_low']:.2%} 至 {trial['agreement_high']:.2%}",
                )
            )
    prefix = "仅显示前 16 档。" if len(record["trials"]) > 16 else ""
    return prefix + "。".join(f"{k} {v}" for k, v in items) + "。仅用于敏感性检查，不改变原验收。", items


def _verify_files(trial, root):
    directory = Path(root).resolve(strict=True)
    folder = directory / trial["id"]
    if folder.is_symlink() or folder.resolve(strict=True).parent != directory:
        raise ValueError("RKLLM 产物目录不合法。")
    for name in ("recipe.json", "scores.json", "model.rkllm"):
        file = folder / name
        if file.is_symlink() or file.resolve(strict=True).parent != folder or not file.is_file():
            raise ValueError("RKLLM 产物必须是该配方目录内的普通文件。")
        if name == "model.rkllm":
            if not file.stat().st_size or file_digest(file) != trial["artifact_sha256"]:
                raise ValueError(f"{trial['id']} 产物指纹不一致。")
        elif canonical_digest(read_json(file)) != canonical_digest(trial[file.stem]):
            raise ValueError(f"{trial['id']} 的 {name} 与报告不一致。")


def audit(
    path,
    *,
    calibration,
    holdout,
    plan=None,
    previous_holdout=None,
    previous_report=None,
    artifacts=None,
    model=None,
    reference=None,
    save_comparison=False,
):
    if save_comparison and (
        not previous_report or Path(path).name != "rkllm.json" or Path(path).is_symlink()
    ):
        raise ValueError("保存两批试算需要当前实验目录中的 rkllm.json 与 --previous-report。")
    raw = read_json(path)
    record = validate_record(raw)
    plan = plan or Path(path).with_name("plan.json")
    settings = read_json(plan)
    check_plan(record, settings)
    calibration, holdout = read_json(calibration), read_json(holdout)
    cal, test = _check_inputs(record, calibration, holdout)
    extra = {}
    if previous_report and not previous_holdout:
        raise ValueError("合并试算需要同时提供上一批留出问题。")
    if previous_holdout:
        rows = read_json(previous_holdout)
        _disjoint(cal, test, rows)
        extra["previous_holdout_sha256"] = canonical_digest(rows)
        if previous_report:
            previous = validate_record(read_json(previous_report))
            extra["pooled_preview"] = pooled_preview(previous, record, calibration, rows, holdout)
            extra["previous_report_sha256"] = canonical_digest(previous)
    if reference and not model:
        raise ValueError("请同时提供被测模型。")
    if model:
        source = Path(model).resolve(strict=True)
        gguf = record["trials"][0]["recipe"]["format"] == "gguf"
        if (
            gguf != bool(reference)
            or gguf != source.is_file()
            or gguf
            and (not Path(reference).is_dir() or source.suffix.lower() != ".gguf")
        ):
            raise ValueError("GGUF 必须另给浮点参考目录，HF 直接指定原目录。")
        floating = model_hash(Path(reference).resolve(strict=True) if gguf else source)
        if (
            floating != record["reference_sha256"]
            or (file_digest(source) if gguf else floating) != record["model_sha256"]
        ):
            raise ValueError("被测模型或浮点参考指纹不一致。")
    if artifacts:
        for trial in record["trials"]:
            _verify_files(trial, artifacts)
    result = {
        "kind": "rkllm_audit",
        "schema_version": 1,
        "passed": bool(record["accepted"]),
        "accepted": record["accepted"],
        "limits": record["limits"],
        "datasets": record["datasets"],
        "plan_sha256": canonical_digest(settings),
        "report_sha256": canonical_digest(raw),
        **extra,
        "model_verified": bool(model),
        "artifacts_verified": bool(artifacts),
        "trials": sensitivity(record),
    }
    if save_comparison:
        bundle = {
            "kind": "rkllm_comparison",
            "schema_version": 1,
            "report_sha256": result["report_sha256"],
            "plan": settings,
            "calibration": calibration,
            "holdout": holdout,
            "previous_holdout": rows,
            "previous_report": previous,
        }
        payload = json.dumps(bundle, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        if len(payload.encode("utf-8")) > MAX_LIBRARY_RECORD:
            raise ValueError("本地试算资料超过实验库单文件 16 MiB 限制，请仅导出复核摘要。")
        write_text_new(Path(path).with_name(COMPARISON), payload)
        result["private_file"] = COMPARISON
    return result
