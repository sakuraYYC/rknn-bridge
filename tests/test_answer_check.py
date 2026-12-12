import copy
import json
from unittest.mock import Mock

import pytest

from rknn_bridge import cli, lab_help, rag
from rknn_bridge.answer_check import check_answer
from rknn_bridge.json_input import read_json
from rknn_bridge.knowledge_base import KnowledgeBase, bundled
from rknn_bridge.lab_sweep import digits
from rknn_bridge.study import validate_study
from rknn_bridge.study_assistant import TOOL_LABELS, advise


def mock_response(payload):
    return {"mode": "llm", "model": "qwen3:8b", "elapsed_ms": 15, "answer": json.dumps(payload)}


def test_replay_uses_original_text_and_rejects_stale_notes(monkeypatch, tmp_path):
    path = tmp_path / "local.md"
    question = "QA107 的观测值"
    path.write_text("# QA107 的观测值\n验证结果为 31。复查后为 32。", encoding="utf-8")
    kb = KnowledgeBase(tmp_path)
    chat = Mock(return_value=mock_response({"evidence": ["K1.2"], "action": "evaluate"}))
    monkeypatch.setattr(lab_help, "chat", chat)
    data = rag.ask(kb, question, model="qwen3:8b")
    monkeypatch.setenv("RKNN_LAB_OLLAMA_MODEL", "qwen3:8b")
    chat.side_effect = AssertionError("check-answer must never call Ollama")
    assert check_answer(kb, data, question, require_llm=True)["passed"]
    assert not check_answer(kb, data, question + "？")["passed"]
    assert not check_answer(kb, data, question, expect_operation="holdout")["passed"]
    modified = copy.deepcopy(data)
    modified["answer"] = modified["answer"].replace("32", "82")
    modified["claims"][0]["text"] = modified["claims"][0]["text"].replace("32", "82")
    modified["sources"][0]["excerpt"] = modified["sources"][0]["excerpt"].replace("32", "82")
    assert not check_answer(kb, modified, question)["passed"]
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert not check_answer(KnowledgeBase(tmp_path), data, question)["passed"]
    chat.assert_called_once()


@pytest.mark.parametrize("field,value", [
    ("kind", "study"), ("status", "fallback"), ("sources", []), ("claims", None),
    ("retrieved", True), ("action", "delete"), ("new_field", True), ("schema_version", True),
])
def test_replay_detects_invalid_knowledge_metadata(field, value):
    q = "板端延迟如何测量"
    kb = bundled()
    reply = rag.ask(kb, q, "")
    assert check_answer(kb, reply, q)["passed"]
    assert not check_answer(kb, dict(reply, **{field: value}), q)["passed"]


def test_fallback_is_explicit_and_abstentions_are_not_evidence(monkeypatch):
    kb = bundled()
    monkeypatch.setattr(lab_help, "chat", Mock(side_effect=ConnectionError))
    q = "FP16 的文件大小"
    data = rag.ask(kb, q, "qwen3:8b")
    assert data["status"] == "fallback" and check_answer(kb, data, q)["passed"]
    assert not check_answer(kb, data, q, require_llm=True)["passed"]
    q = "今日菜谱"
    assert not check_answer(kb, rag.ask(kb, q, ""), q)["passed"]


def test_replay_checks_what_if_limits_and_does_not_claim_a_new_holdout(monkeypatch):
    study = validate_study(digits()[0])
    q = "如果只保留一个高精度分支呢？"
    chat = Mock(return_value=mock_response({"operation": TOOL_LABELS["one_group"]}))
    monkeypatch.setattr(lab_help, "chat", chat)
    limits = dict(study["limits"], rmse={"logits": 0.13})
    data = advise(bundled(), q, study, limits, "qwen3:8b")
    result = check_answer(bundled(), data, q, study=study, expect_operation="one_group")
    assert result["passed"] and result["decision_status"] == "preview"
    assert not check_answer(bundled(), data, q, study=study, expect_operation="selection")["passed"]
    assert not check_answer(bundled(), data, q, study=validate_study(digits("16")[0]))["passed"]
    data["decision"]["recommended"] = "T03"
    assert not check_answer(bundled(), data, q, study=study)["passed"]
    chat.assert_called_once()


@pytest.mark.parametrize("payload", [{"operation": None}, {"operation": "benchmark", "answer": "1 ms"},
                                     {"operation": "删除"}, {"operation": []}])
def test_invalid_llm_routes_fall_back_to_a_replayable_rule(monkeypatch, payload):
    chat = Mock(return_value=mock_response(payload))
    monkeypatch.setattr(lab_help, "chat", chat)
    study = validate_study(digits()[0])
    q = "哪些分支组合起来才达标？"
    data = advise(bundled(), q, study, study["limits"], "qwen3:8b")
    assert data["mode"] == "rules" and data["status"] == "fallback"
    assert check_answer(bundled(), data, q, study=study, expect_operation="interaction")["passed"]
    data["ablation"]["removals"][0]["rmse_delta"]["logits"] = 0
    assert not check_answer(bundled(), data, q, study=study)["passed"]


def test_cli_replays_benchmark_or_rejects_modified_comparison(tmp_path, capsys, monkeypatch):
    path = tmp_path / "回答.json"
    monkeypatch.delenv("RKNN_LAB_OLLAMA_MODEL", raising=False)
    q = "与 SDK 自动混合量化相比，准确率和体积怎样？"
    cmd = ["ask", q, "--digits", "32", "-o", str(path)]
    assert cli.main(cmd) == 0
    data = read_json(path)
    assert data == json.loads(capsys.readouterr().out)
    assert cli.main(cmd) == 1
    check = ["check-answer", str(path), "--question", q, "--digits", "32", "--expect-operation", "benchmark"]
    assert cli.main(check) == 0
    assert json.loads(capsys.readouterr().out)["decision_status"] == "confirmed"
    assert cli.main(check + ["--require-llm"]) == 3
    data["comparison"]["methods"]["tune"]["correct"] += 1
    path.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(check) == 3
    assert "comparison" in capsys.readouterr().out
