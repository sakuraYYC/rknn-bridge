"""Public PC measurements, disjoint questions and leave-one-out decisions."""

import json
from pathlib import Path

import pytest

from rknn_bridge.cli import main
from rknn_bridge.json_input import read_json
from rknn_bridge.library import Library, describe
from rknn_bridge.llm_audit import COMPARISON, audit, sensitivity, without_one
from rknn_bridge.llm_study import summarize
from rknn_bridge.record_tools import ask_record, check_record

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "examples" / "rkllm"
PACKAGE = ROOT / "rknn_bridge"
REPORT = PACKAGE / "lab_rkllm.json"
PARAMS = {
    "calibration": QUESTIONS / "calibration.json",
    "holdout": QUESTIONS / "confirmation/holdout.json",
    "plan": QUESTIONS / "confirmation/plan.json",
    "previous_holdout": QUESTIONS / "holdout.json",
}


def test_confirmation_recalculates_both_corpora_and_preserves_the_original_decisions(tmp_path, capsys):
    corpus = read_json(PACKAGE / "lab_rkllm_inputs.json")
    assert corpus == {
        ("previous" if k == "previous_holdout" else k): read_json(path) for k, path in PARAMS.items()
    }
    original = Library().get("qwen")["facts"]["rkllm"]
    assert original["accepted"] == []
    prior = tmp_path / "previous.json"
    prior.write_text(json.dumps(original), encoding="utf-8")
    result = audit(REPORT, previous_report=prior, **PARAMS)
    assert result["accepted"] == ["L00", "L01"]
    assert [(t["matches"], t["tokens"], t["flips"]) for t in result["trials"]] == [
        (324, 353, 0),
        (330, 353, 0),
    ]
    preview = result["pooled_preview"]
    assert preview["preview"]
    assert [(t["matches"], t["tokens"], t["passed"]) for t in preview["trials"]] == [
        (432, 482, False),
        (447, 482, True),
    ]
    record = Library().get("qwen-confirmation")
    assert describe(record)["panels"][0]["language"]["pooled"] == preview
    cmd = ["check-rkllm", str(REPORT), "--previous-report", str(prior)]
    for name, value in PARAMS.items():
        cmd.extend(["--" + name.replace("_", "-"), str(value)])
    assert main(cmd) == 0
    assert json.loads(capsys.readouterr().out) == result
    original["trials"][1]["artifact_sha256"] = "0" * 64
    prior.write_text(json.dumps(original), encoding="utf-8")
    with pytest.raises(ValueError, match="禁止合并"):
        audit(REPORT, previous_report=prior, **PARAMS)
    assert read_json(REPORT)["accepted"] == ["L00", "L01"]


def test_each_removed_question_matches_a_separate_reference_calculation():
    for key in ("qwen", "qwen-confirmation"):
        data = Library().get(key)["facts"]["rkllm"]
        limits = data["limits"]
        for trial in data["trials"]:
            scores = trial["scores"]
            samples = list(without_one(trial, limits))
            assert len(samples) == len(scores)
            for i, sample in enumerate(samples):
                expected = summarize(
                    scores[:i] + scores[i + 1 :], limits["max_perplexity"], limits["min_token_agreement"]
                )
                assert sample["question"] == i + 1
                assert sample["passed"] == expected["passed"]
                assert sample["token_agreement"] == expected["token_agreement"]
                assert sample["perplexity"] == pytest.approx(expected["perplexity"], rel=1e-12)


def test_individual_questions_can_flip_the_verdict_and_huge_loss_stays_serializable():
    scores = [
        dict(tokens=9, matches=9, float_nll=0.0, quantized_nll=0.0),
        dict(tokens=1, matches=0, float_nll=0.0, quantized_nll=0.0),
    ]
    trial = dict(id="L00", recipe={"hybrid_rate": 0.0}, scores=scores, **summarize(scores, 5, 0.9))
    limits = dict(max_perplexity=5.0, min_token_agreement=0.9)
    result = sensitivity(dict(trials=[trial], limits=limits), show=1)[0]
    assert result["flips"] == 1 and result["first_flips"] == [1]
    assert result["examples"][0]["changed"]
    scores[-1]["quantized_nll"] = 1000.0
    trial.update(summarize(scores, 5, 0.9))
    rows = list(without_one(trial, limits))
    assert rows[0]["perplexity"] is None and not rows[0]["passed"]
    assert rows[1]["perplexity"] == 1 and rows[1]["changed"]
    json.dumps(rows, allow_nan=False)


@pytest.mark.parametrize(
    ("question", "fact"),
    [
        ("两批问答合并试算后，RKLLM 哪档达标？", "432/482"),
        ("RKLLM 去掉第 2 题后会怎样？", "313/339"),
        ("逐题移除会改变 RKLLM 验收结论吗？", "0/24"),
        ("RKLLM 去掉第 25 题呢", "有效的留出问题编号"),
        ("RKLLM 去掉第 1.5 题", "正整数"),
    ],
)
def test_rkllm_queries_are_recomputed_from_the_chosen_record(question, fact):
    library = Library()
    record = library.get("qwen-confirmation")
    reply = ask_record(record, question, "")
    assert reply["operation"] == "rkllm" and fact in reply["answer"]
    assert check_record(record, reply, question)["passed"]
    assert not check_record(library.get("qwen"), reply, question)["passed"]
    assert not check_record(record, dict(reply, answer="通过"), question)["passed"]


def test_import_does_not_trust_attached_what_if_results_or_a_mismatched_plan(tmp_path):
    raw = read_json(REPORT)
    raw["pooled_preview"] = {"trials": [{"id": "FAKE"}]}
    (tmp_path / "rkllm.json").write_text(json.dumps(raw), encoding="utf-8")
    records = Library(tmp_path)
    row = next(r for r in records.index() if r["id"].startswith("local-"))
    assert "pooled_preview" not in records.get(row["id"])["facts"]["rkllm"]
    (tmp_path / "plan.json").write_text("{}", encoding="utf-8")
    assert not any(r["id"].startswith("local-") for r in records.index())


def test_only_explicit_local_comparison_keeps_inputs_and_rechecks_before_answering(
    tmp_path, capsys, monkeypatch
):
    report = tmp_path / "rkllm.json"
    report.write_bytes(REPORT.read_bytes())
    old = tmp_path / "old.json"
    old.write_text(json.dumps(Library().get("qwen")["facts"]["rkllm"]), encoding="utf-8")
    args = ["check-rkllm", str(report), "--previous-report", str(old)]
    for name, path in PARAMS.items():
        args.extend(["--" + name.replace("_", "-"), str(path)])
    private = tmp_path / COMPARISON
    assert main(args) == 0
    assert not private.exists()
    public = json.loads(capsys.readouterr().out)
    assert main(args + ["--save-comparison"]) == 0
    assert json.loads(capsys.readouterr().out) == dict(public, private_file=COMPARISON)
    snapshot = private.read_bytes()
    assert main(args + ["--save-comparison"]) == 1
    assert private.read_bytes() == snapshot
    records = Library(tmp_path)
    key = next(r["id"] for r in records.index() if r["id"].startswith("local-"))
    record = records.get(key)
    assert record["facts"]["rkllm"]["pooled_preview"] == public["pooled_preview"]
    question = "两批问答合并试算后，RKLLM 哪档达标？"
    router = []

    def chat(model, system, prompt, schema):
        router.append(prompt)
        return {"model": model, "answer": json.dumps({"tool": "语言模型验收"}), "elapsed_ms": 10}

    monkeypatch.setattr("rknn_bridge.lab_help.chat", chat)
    reply = ask_record(record, question, "qwen3:8b")
    assert reply["mode"] == "llm" and "447/482" in reply["answer"]
    exported = json.dumps([public, describe(record), reply, record], ensure_ascii=False) + router[0]
    bundle = read_json(private)
    for part in ("calibration", "previous_holdout", "holdout"):
        assert bundle[part][0]["input"] not in exported
    for field, value in [
        ("report_sha256", "0" * 64),
        ("previous_holdout", bundle["holdout"]),
        ("plan", {}),
        ("previous_report", {}),
        ("schema_version", True),
    ]:
        private.write_text(json.dumps(dict(bundle, **{field: value})), encoding="utf-8")
        rejected = records.get(key)
        assert describe(rejected)["panels"][0]["language"]["comparison_invalid"]
        assert "pooled_preview" not in rejected["facts"]["rkllm"]
        assert rejected["facts"]["rkllm"]["accepted"] == ["L00", "L01"]
        assert "不能合并" in ask_record(rejected, question, "")["answer"]
        assert not check_record(rejected, reply, question)["passed"]
    assert report.read_bytes() == REPORT.read_bytes()


def test_private_comparison_published_only_after_all_checks(tmp_path, monkeypatch):
    report = tmp_path / "rkllm.json"
    report.write_bytes(REPORT.read_bytes())
    old = tmp_path / "old.json"
    old.write_text(json.dumps(Library().get("qwen")["facts"]["rkllm"]), encoding="utf-8")
    with pytest.raises(ValueError, match="previous-report"):
        audit(report, save_comparison=True, **PARAMS)
    with pytest.raises(FileNotFoundError):
        audit(report, save_comparison=True, previous_report=old, artifacts=tmp_path / "missing", **PARAMS)
    monkeypatch.setattr("rknn_bridge.llm_audit.MAX_LIBRARY_RECORD", 1)
    with pytest.raises(ValueError, match="16 MiB"):
        audit(report, save_comparison=True, previous_report=old, **PARAMS)
    assert not (tmp_path / COMPARISON).exists()
