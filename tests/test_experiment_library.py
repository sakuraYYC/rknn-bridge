import copy
import json
from pathlib import Path

import jsonschema
import pytest

from rknn_bridge import lab_help
from rknn_bridge.attribution import validate_attribution
from rknn_bridge.json_input import read_json
from rknn_bridge.library import CATALOG, Library, describe
from rknn_bridge.record_tools import ask_record, check_record, TOOLS

SCHEMA = jsonschema.Draft202012Validator(read_json(CATALOG.with_name("lab_contract.json")))
QUESTIONS = [(key, op) for key, r in Library().bundled.items() for op in r["facts"]]


@pytest.mark.parametrize(("key", "op"), QUESTIONS)
def test_examples_have_structured_local_evidence_and_replay_without_model(key, op):
    record = Library().get(key)
    panel = next(p for p in describe(record)["panels"] if p["operation"] == op)
    question = panel["prompt"]
    response = ask_record(record, question, "")
    SCHEMA.validate(response)
    assert response["status"] == "answered" and response["mode"] == "rules"
    assert check_record(record, response, question, expect_operation=op)["passed"]
    assert not check_record(record, response, question, require_llm=True)["passed"]
    assert response["sources"][0]["sha256"] == panel["digest"]
    assert response["sources"][0]["record_tool"] == op
    assert response["sources"][0]["lines"] is None
    if op == "delivery":
        assert "不能确认可交付" in response["answer"]
    response["answer"] += " 错误的层名或结论"
    assert not check_record(record, response, question)["passed"]


def test_sample_shares_recompute_and_wrong_layer_is_not_a_valid_intervention():
    record = Library().get("mnist")
    data = record["facts"]["attribution"]
    study = read_json(CATALOG.with_name("lab_mnist.json"))["study"]
    rows = validate_attribution(data, study)
    assert rows == data and rows["share"] == pytest.approx(0.3292327658)
    assert rows["sample"] == 96
    best = max(rows["interventions"], key=lambda r: r["reduction"])
    assert best["name"] == "Plus214_Output_0_int8"
    assert best["fraction_of_total_saved"] == pytest.approx(rows["share"] * best["reduction"])
    assert best["reduction"] == pytest.approx(.002159838, abs=1e-7)
    altered = copy.deepcopy(data)
    altered["interventions"][0]["name"] = "invented"
    with pytest.raises(ValueError, match="层名"):
        validate_attribution(altered, study)
    with pytest.raises(ValueError, match="平方误差贡献"):
        validate_attribution({**data, "share": .99}, study)
    with pytest.raises(ValueError, match="没有这个样本"):
        ask_record(record, "样本 #77 的误差来自哪一层？", "")
    with pytest.raises(ValueError, match="类别"):
        ask_record(record, "类别 999 有哪些新增错误？", "")


def test_local_model_selects_a_tool_only_and_replay_recomputes_values(monkeypatch):
    record = Library().get("mnist")
    op = "attribution"
    question = "哪条路径最值得进一步检查？"

    def result(tool, **extra):
        return {"answer": json.dumps(dict(tool=TOOLS[tool][0], **extra)),
                "mode": "llm", "model": "qwen3:8b", "elapsed_ms": 15}

    monkeypatch.setattr(lab_help, "chat", lambda *a: result(op))
    response = ask_record(record, question, "qwen3:8b")
    SCHEMA.validate(response)
    assert check_record(record, response, question, require_llm=True, expect_operation=op)["passed"]
    assert not check_record(record, response, "这次实验可交付吗？")["passed"]
    assert [e["label"] for e in response["evidence"]] == [
        r["name"] for r in sorted(record["facts"][op]["interventions"], key=lambda r: -r["reduction"])]
    response["evidence"][0]["label"] = "invented"
    assert not check_record(record, response, question)["passed"]
    for malicious in (result(op, layer="invented"), result("delivery")):
        monkeypatch.setattr(lab_help, "chat", lambda *a: malicious)
        fallback = ask_record(record, TOOLS[op][1], "qwen3:8b")
        SCHEMA.validate(fallback)
        assert fallback["status"] == "fallback" and "invented" not in str(fallback)
        assert fallback["operation"] == op and check_record(record, fallback, TOOLS[op][1])["passed"]


def test_router_sees_bounded_local_summaries_and_returns_only_tool_id(monkeypatch):
    from rknn_bridge.record_tools import EVIDENCE
    assert EVIDENCE.keys() == TOOLS.keys()
    record = copy.deepcopy(Library().get("adapt"))
    record["facts"]["patch"]["private_input"] = "raw-input-not-for-routing"

    def choose(model, system, prompt, schema):
        assert "raw-input-not-for-routing" not in prompt
        assert schema["required"] == ["tool"] and not schema["additionalProperties"]
        options = json.loads(prompt)["候选工具"]
        assert all(0 < len(x["摘要"]) <= 160 and x["字段"] for x in options.values())
        assert "0.232475" in options[TOOLS["softsign"][0]]["摘要"]
        return {"model": model, "answer": json.dumps({"tool": TOOLS["softsign"][0]}), "elapsed_ms": 12}

    monkeypatch.setattr(lab_help, "chat", choose)
    q = "哪个区间的误差最大？"
    result = ask_record(record, q, "qwen3:8b")
    assert check_record(record, result, q, require_llm=True)["passed"]
    assert "raw-input-not-for-routing" not in json.dumps(result)


@pytest.mark.parametrize("question", ["量化前还是 5 的错分样本。", "第５类的混淆对？", "类别五有哪些新错例？", "5→0"])
def test_class_queries_filter_the_original_class_and_confusion_pair(question):
    record = Library().get("mnist")
    result = ask_record(record, question, "")
    assert "3559" in result["answer"] and "6561" not in json.dumps(result)
    assert check_record(record, result, question, expect_operation="new_errors")["passed"]
    answer = ask_record(record, "5->3 有新增错误吗？", "")
    assert "新增错误 0 例" in answer["answer"] and not answer["evidence"]
    with pytest.raises(ValueError, match="类别"):
        ask_record(record, "类别 5 和 9 的新增错误", "")


def test_individual_board_samples_and_pairs_cannot_leak_other_rows():
    lib = Library()
    for key, q, required, unwanted in (
            ("stress", "样本 #106 板端结果是什么？", "PTQ 9/1", "样本 4 "),
            ("mnist", "样本 #620 最高分并列吗？", "候选 8/1", "3559"),
            ("mnist", "样本＃６２０板上复现了吗？", "最高分并列", "6561"),
            ("mnist", "样本 #9999 的模拟器和板端结果一致吗？", "板端前两名", "最高分并列"),
            ("schedule", "第 8 组分核超时多少次？", "energy 分核超时 50/50", "339/500"),
            ("schedule", "不同绑核策略交替运行，整体结果怎么样？", "339/500", "第 8 组")):
        record = lib.get(key)
        result = ask_record(record, q, "")
        assert required in result["answer"] and unwanted not in result["answer"]
        assert check_record(record, result, q)["passed"]
    with pytest.raises(ValueError, match="样本编号"):
        ask_record(lib.get("stress"), "样本 #999 的板端结果？", "")
    with pytest.raises(ValueError, match="复测组"):
        ask_record(lib.get("schedule"), "第11组分核超时吗？", "")


def test_public_classification_evidence_requires_a_bound_table():
    from rknn_bridge.board import board_rows, validate_comparison
    record = Library().get("mnist")
    facts = record["facts"]["board_cases"]
    with pytest.raises(ValueError, match="哈希"):
        board_rows(dict(facts, table_sha256="0" * 64))
    with pytest.raises(ValueError, match="不支持"):
        validate_comparison(facts)
    answer = ask_record(record, "板端有多少样本最高分并列？", "")
    assert "7 例" in answer["answer"] and "新增错例超限" in answer["answer"]
    assert "并列超限" in answer["answer"] and "门禁未通过" in answer["answer"]
    question = "模拟器和板端样本 #620 是否一致？"
    direct = ask_record(record, question, "")
    changed = direct["ranking"]["methods"]["candidate"]["board"]
    assert changed[0] == 1 and changed[2] == 8 and changed[1] == changed[3]
    changed[1] += 1
    assert not check_record(record, direct, question)["passed"]


@pytest.mark.parametrize(("key", "question", "expected", "wrong"), [
    ("stress", "本来答对的样本有几个变错？", "new_errors", "board_check"),
    ("B-ac1e374d267a4707", "新录音跟校准分布差多少？", "ingest", "delivery"),
])
def test_explicit_disagreement_uses_the_verifiable_rule(monkeypatch, key, question, expected, wrong):
    monkeypatch.setattr(lab_help, "chat", lambda *args: {
        "model": "qwen3:8b", "answer": json.dumps({"tool": TOOLS[wrong][0]}), "elapsed_ms": 10})
    record = Library().get(key)
    result = ask_record(record, question, "qwen3:8b")
    assert result["mode"] == "rules" and result["status"] == "fallback"
    assert check_record(record, result, question, expect_operation=expected)["passed"]
    assert not check_record(record, result, question, require_llm=True)["passed"]


def test_tested_model_cannot_explain_itself_even_via_an_alias(monkeypatch):
    record = Library().get("qwen")
    op = "rkllm"
    question = TOOLS[op][1]
    monkeypatch.setattr(lab_help, "chat", lambda *a: {
        "answer": json.dumps({"tool": TOOLS[op][0]}), "model": "qwen2.5:0.5b", "elapsed_ms": 10})
    for model in ("qwen2.5:0.5b", "alias"):
        answer = ask_record(record, question, model)
        assert answer["mode"] == "rules" and "被测模型" in answer["fallback_reason"]
        assert "token/s" not in str(answer)
        assert "90.70%" in answer["answer"] and "拒绝推荐" in answer["answer"]


def test_unknown_record_and_missing_evidence_never_load_a_client_path(tmp_path):
    lib = Library(tmp_path)
    assert lib.index() and all(not e["verified"] for e in lib.index())
    for bad in ([], "unknown", str(Path(__file__).absolute()), "../study.json"):
        with pytest.raises(ValueError):
            lib.get(bad)
    answer = ask_record(lib.get("mnist"), "这一段为什么留在 CPU？", "")
    SCHEMA.validate(answer)
    assert answer["status"] == "insufficient_evidence" and not answer["sources"]


def test_softsign_peak_explains_the_bin_in_the_chart():
    record = Library().get("adapt")
    q = "旧写法在哪个区间误差最大？"
    answer = ask_record(record, q, "")
    assert "[-0.5, -0.4)" in answer["answer"] and "0.232475" in answer["answer"]
    assert check_record(record, answer, q, expect_operation="softsign")["passed"]
    fact = next(p for p in describe(record)["panels"] if p["operation"] == "softsign")
    assert sum(r["count"] for r in fact["score_bins"]) == 512
    assert "0.232475" in fact["summary"] and "0.003382" in fact["summary"]
    assert "0.149325" in ask_record(record, TOOLS["softsign"][1], "")["answer"]


def test_timing_view_does_not_lose_queue_or_timeout_rounds():
    for key, expected in (("schedule", 20), ("same", 50)):
        record = Library().get(key)
        response = ask_record(record, "哪些轮次超时？", "")
        assert "超时轮次" in response["answer"]
        schedule = record["facts"]["schedule"]
        assert len(schedule["jobs"]) == 2 and schedule["timeouts"] == expected
        for job in schedule["jobs"]:
            timing = job["timings"]
            assert len(timing) == schedule["rounds"]
            assert job["timeout_rounds"] == [i for i, t in enumerate(timing, 1)
                                             if t["total_ms"] > job["budget_ms"]]
            assert all(t["total_ms"] == pytest.approx(t["queue_ms"] + t["run_ms"], abs=1e-6) for t in timing)
