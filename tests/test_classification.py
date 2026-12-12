import json

import pytest

from rknn_bridge.classification import attach, read_labels, summarize
from rknn_bridge.cli import main
from rknn_bridge.lab_report import summarize_report
from rknn_bridge.lab_review import report_case
from rknn_bridge.report_checks import check_report


def classified():
    def run(predictions):
        return {"samples": 5, "validation_rows_matching_calibration_content": 0,
                "outputs": [{"name": "out", "rmse": 0.01, "worst_sample": 3}],
                "predictions": {"classes": 3, "reference": [0, 1, 0, 2, 0], "observed": predictions}}
    report = {"schema_version": 1, "candidate": run([0, 2, 1, 2, 0]), "baseline": run([1, 1, 2, 0, 0])}
    attach(report, "out", [0, 1, 0, 2, 0])
    return report


def test_regression_rescue_and_changed_but_still_wrong_are_distinct():
    report = classified()
    stats = report["classification"]
    assert stats["top1"] == {"reference": 1.0, "candidate": 0.6, "baseline": 0.4}
    assert stats["vs_baseline"] == {
        "rescued": [1, 4], "regressed": [2], "changed": [1, 2, 3, 4], "top1_delta": 0.2}
    assert stats["vs_reference"]["regressed"] == [2, 3]
    stats["top1"]["candidate"] = 1
    web = summarize_report(report)
    assert web["classification"]["top1"]["candidate"] == 0.6
    assert web["classification"]["vs_baseline"]["first_regressions"] == [2]
    assert "truth" not in web["classification"]
    assert "纠正 2 例，新增错误 1 例" in report_case(web, "out").summary


def test_cli_recomputes_gates_instead_of_trusting_a_claimed_accuracy(tmp_path):
    report = classified()
    report["classification"]["top1"]["candidate"] = 1
    path = tmp_path / "result.json"
    path.write_text(json.dumps(report))
    assert check_report(path, min_top1=0.6, max_top1_drop=0.4)["passed"]
    assert main(["check-report", str(path), "--min-top1", "0.61"]) == 3
    assert main(["check-report", str(path), "--max-top1-drop", "0.39"]) == 3
    assert main(["check-report", str(path), "--max-top1-drop", "NaN"]) == 1
    assert main(["check-report", str(path), "--min-top1", "95"]) == 1


def test_identity_gate_uses_float_even_if_baseline_and_top1_match(tmp_path):
    def run():
        return {"samples": 5, "outputs": [{"name": "out", "rmse": 0.1, "worst_sample": 3}],
                "predictions": {"classes": 10, "reference": [5, 1, 5, 8, 5], "observed": [3, 2, 3, 4, 5]}}
    report = {"schema_version": 1, "candidate": run(), "baseline": run()}
    attach(report, "out", [5, 2, 5, 4, 5])
    c = report["classification"]
    assert len(set(c["top1"].values())) == 1
    assert c["predictions"][0] == {"sample": 1, "truth": 5, "float": 5, "quantized": 3}
    expected = [{"float": 5, "quantized": 3, "samples": [1, 3]}]
    assert c["new_errors"] == {"count": 2, "samples": [1, 3], "pairs": expected}
    assert report["classification_gate"]["status"] == "rejected"
    c["new_errors"] = {"count": 0, "pairs": [], "samples": []}
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    assert main(["check-report", str(path), "--max-regressions", "0"]) == 0
    assert main(["check-report", str(path), "--max-new-errors", "0"]) == 3
    checked = check_report(path, max_new_errors=2)
    assert checked["passed"] and checked["checks"][0]["pairs"] == expected
    assert main(["check-report", str(path), "--max-new-errors", "-1"]) == 1
    c["candidate"] = c["reference"]
    path.write_text(json.dumps(report))
    assert main(["check-report", str(path), "--max-new-errors", "0"]) == 0


def test_top1_can_be_flat_while_paired_errors_regress(tmp_path):
    report = classified()
    data = report["classification"]
    data["baseline"] = [0, 1, 2, 0, 0]
    data["vs_baseline"]["regressed"] = []
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    assert main(["check-report", str(path), "--max-regressions", "0"]) == 3
    check = check_report(path, max_regressions=1)
    assert check["passed"]
    assert check["checks"][0] == dict(output="out", metric="regressions", against="baseline",
                                      actual=1, limit=1, passed=True, first_rows=[2])
    del report["baseline"], data["baseline"]
    path.write_text(json.dumps(report))
    check = check_report(path, max_regressions=1)
    assert not check["passed"]
    assert check["checks"][0]["against"] == "reference"
    assert check["checks"][0]["first_rows"] == [2, 3]
    for bad in (-1, True, 0.2):
        with pytest.raises(ValueError, match="max-regressions"):
            check_report(path, max_regressions=bad)


@pytest.mark.parametrize("bad", [True, -1, 3, "1", None, 0.1])
def test_label_or_prediction_out_of_range(bad):
    data = classified()["classification"]
    data["candidate"][2] = bad
    with pytest.raises(ValueError):
        summarize(data, 5, True)


def test_label_keys_follow_manifest_even_when_json_order_is_different(tmp_path):
    labels = tmp_path / "labels.json"
    manifest = tmp_path / "val.txt"
    manifest.write_text("a.npy   b.npy\n\nc.npy d.npy\n")
    plan = {"outputs": [{"name": "digit", "shape": [1, 10]}]}
    data = {"schema_version": 1, "output": "digit", "labels": {"c.npy d.npy": 1, "a.npy b.npy": 9}}
    labels.write_text(json.dumps(data))
    assert read_labels(labels, manifest, plan) == ("digit", [9, 1])
    for wrong in ({"output": "other"}, {"labels": {"b": 1}}, {"labels": {**data["labels"], "a.npy b.npy": 10}}):
        labels.write_text(json.dumps({**data, **wrong}))
        with pytest.raises(ValueError):
            read_labels(labels, manifest, plan)
    labels.write_text(json.dumps(data))
    plan["outputs"][0]["shape"] = [1, 3, 4, 4]
    with pytest.raises(ValueError):
        read_labels(labels, manifest, plan)


def test_duplicate_keys_and_different_reference_labels_are_rejected(tmp_path):
    path = tmp_path / "forged.json"
    path.write_text('{"schema_version":1,"output":"a","labels":{"x":1,"x":2}}')
    with pytest.raises(ValueError, match="重复键"):
        read_labels(path, tmp_path / "missing", {})
    run = {"predictions": {"classes": 2, "reference": [0], "observed": [1]}}
    other = {"predictions": {"classes": 2, "reference": [1], "observed": [1]}}
    with pytest.raises(ValueError, match="不一致"):
        attach({"candidate": run, "baseline": other}, "digit", [0])


def test_class_recall_uses_true_support_and_onnx_even_with_baseline(tmp_path):
    report = classified()
    stats = report["classification"]
    assert [r["samples"] for r in stats["per_class"]] == [3, 1, 1]
    assert stats["per_class"][0]["vs_reference"] == {
        "recall_drop": 1 / 3, "regressed": 1, "rescued": 0,
        "first_regression": {"row": 3, "predicted": 1}}
    stats["per_class"] = []
    path = tmp_path / "test.json"
    path.write_text(json.dumps(report))
    result = check_report(path, min_recall=["0=0.5", "2=1"], max_recall_drop=["0=0.3"])
    assert not result["passed"]
    assert [c["passed"] for c in result["checks"]] == [True, True, False]
    assert result["checks"][-1]["against"] == "reference"
    assert main(["check-report", str(path), "--min-recall", "0=0.67"]) == 3
    assert main(["check-report", str(path), "--max-recall-drop", "0=0.3333333333333333"]) == 0
    web = summarize_report(report)
    assert web["classification"]["per_class"][0]["label"] == 1
    assert "第 2 组误判为 2" in report_case(web, "out").summary


@pytest.mark.parametrize("rules", [["3=0"], ["0=-1"], ["0=nan"], ["0=1.1"], ["2=0", "2=0.1"], ["1"]])
def test_class_gates_reject_unobserved_labels_and_bad_limits(tmp_path, rules):
    report = classified()
    report["classification"]["classes"] = 1000000000
    path = tmp_path / "test.json"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        check_report(path, min_recall=rules)


def test_browser_limits_per_class_table_and_does_not_trust_peak_metadata():
    report = classified()
    report.pop("baseline")
    report["candidate"]["samples"] = 50
    report["classification"] = {"output": "out", "classes": 50, "truth": list(range(50)),
                                "reference": list(range(50)), "candidate": list(range(49)) + [0]}
    item = report["candidate"]["outputs"][0]
    item["squared_error_peak"] = {"sample": 50, "share": 0.9, "path": "/private/weights"}
    lab = summarize_report(report)
    assert len(lab["classification"]["per_class"]) == 12
    assert lab["classification"]["observed_classes"] == 50
    assert lab["classification"]["per_class"][0]["label"] == 49
    assert lab["outputs"][0]["squared_error_peak"] == {"sample": 50, "share": 0.9}
    for sample, share in [(True, 1), (51, 0.2), (1, -1), (1, float("nan")), (1, True), (1, 1.3)]:
        item["squared_error_peak"] = {"sample": sample, "share": share}
        with pytest.raises(ValueError):
            summarize_report(report)


def test_report_case_export_and_exact_label_retrieval(tmp_path):
    from rknn_bridge.answer_check import check_answer
    from rknn_bridge.knowledge_base import KnowledgeBase
    from rknn_bridge.rag import ask

    report = classified()
    report["classification"]["per_class"] = [{"label": 2, "recall": "FORGED"}]
    report["candidate"]["recipe"] = "/private/file.json"
    path = tmp_path / "input.json"
    path.write_text(json.dumps(report))
    note = tmp_path / "reports" / "note.case.md"
    assert main(["case-note", str(path), "--report", "--name", "Review12", "-o", str(note)]) == 0
    content = note.read_text(encoding="utf-8")
    assert "FORGED" not in content and "private" not in content and "out" not in content
    kb = KnowledgeBase(note.parent)
    for text in ("@{Review12} 类别 1 有哪些错误", "Review12 数字１的召回率", "@{Review12} class 1"):
        answer = ask(kb, text, "")
        assert answer["sources"][0]["match"] == "class" and answer["sources"][0]["score"] is None
        assert "第 2 组，把 1 误判为 2" in answer["answer"]
        assert check_answer(kb, answer, text)["passed"]
    for text in ("类别 11", "类别 1 和 2", "类别 1 与类别 2", "class 45", "类别 -1", "类别 1.8"):
        assert ask(kb, "@{Review12} " + text, "")["status"] == "insufficient_evidence"
