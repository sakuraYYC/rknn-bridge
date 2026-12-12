"""Replay offline answers against local data. No model, network or embedded paths."""

from . import rag
from .json_input import canonical_digest
from .study import decide
from .study_assistant import advise, analyze


def _same(a, b):
    # JSON.stringify may turn 1.0 into 1 in a browser. It must not turn true
    # into an accepted measurement, even though True == 1 in Python.
    if isinstance(b, dict):
        return isinstance(a, dict) and a.keys() == b.keys() and all(_same(a[k], v) for k, v in b.items())
    if isinstance(b, list):
        return isinstance(a, list) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if type(b) in (int, float):
        return type(a) in (int, float) and a == b
    return type(a) is type(b) and a == b


def _verify(kb, data, question, study, benchmark, expect_operation, require_llm):
    if not isinstance(data, dict) or not isinstance(question, str) or not 1 <= len(question.strip()) <= 1000:
        raise ValueError("请提供问答 JSON 和原始问题。")
    question_hash = canonical_digest(question.strip())
    if data.get("question_sha256") != question_hash:
        raise ValueError("原始问题与回答指纹不匹配。")
    if data.get("status") == "insufficient_evidence":
        raise ValueError("本次问答缺少证据，不能作为已验证的答案。")
    mode = data.get("mode")
    if require_llm and mode != "llm":
        raise ValueError("记录没有使用本地模型。")
    metadata = {"question_sha256": question_hash, "mode": mode, "status": "answered"}
    if mode == "llm":
        model, elapsed = data.get("model"), data.get("elapsed_ms")
        if not isinstance(model, str) or not model.strip() or type(elapsed) is not int or elapsed < 0:
            raise ValueError("本地模型调用信息无效。")
        metadata.update(model=model, elapsed_ms=elapsed)
    elif data.get("status") == "fallback":
        reason = data.get("fallback_reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("缺少降级原因。")
        metadata.update(status="fallback", fallback_reason=reason)

    if study is None:
        if expect_operation is not None or data.get("kind") != "knowledge" or mode not in ("llm", "extractive"):
            raise ValueError("核验实验回答需要用 --study 或 --digits 指定原始实验。")
        expected = rag.ask(kb, question, "")
        if expected["status"] != "answered":
            raise ValueError("当前知识库缺少回答原始问题的证据。")
        if mode == "llm":
            expected.update(rag.replay_claims(kb.search(question), data.get("claims"), data.get("action")))
    else:
        if data.get("kind") != "study" or mode not in ("llm", "rules"):
            raise ValueError("指定的记录不是实验回答。")
        if data.get("study_sha256") != canonical_digest(study):
            raise ValueError("实验指纹与指定记录不匹配。")
        op, limits = data.get("operation"), data.get("requested_limits")
        if expect_operation is not None and op != expect_operation:
            raise ValueError("回答选择的分析操作与预期不匹配。")
        if not isinstance(limits, dict):
            raise ValueError("缺少原始实验约束。")
        if mode == "llm":
            expected = analyze(kb, study, decide(study, limits), op, benchmark=benchmark)
        else:
            expected = advise(kb, question, study, limits, "", benchmark=benchmark)
    expected.update(metadata)
    for field, value in expected.items():
        if field not in data or not _same(data[field], value):
            raise ValueError(f"字段 {field} 与本地复算不一致，请核对资料版本、原始实验和约束。")
    if data.keys() - expected.keys():
        raise ValueError("回答含有无法复核的额外字段。")
    return {"kind": expected["kind"], "mode": mode, "sources": len(expected["sources"]),
            "claims": len(expected.get("claims", [])), "operation": expected.get("operation"),
            "decision_status": expected.get("decision", {}).get("status")}


def check_answer(kb, data, question, *, study=None, benchmark=None, expect_operation=None, require_llm=False):
    """Check reproducibility, not the model's identity or the relevance of its choice."""
    try:
        summary = _verify(kb, data, question, study, benchmark, expect_operation, require_llm)
    except ValueError as exc:
        return {"passed": False, "reason": str(exc)}
    except (TypeError, RecursionError, OverflowError):
        return {"passed": False, "reason": "无法复核回答中的字段或嵌套结构。"}
    return {"passed": True, **summary}
