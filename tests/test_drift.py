"""The same three measurements must reach the gate, library, case note and offline verifier."""

import copy
import json

import pytest

from rknn_bridge.case_note import report_note
from rknn_bridge.cli import main
from rknn_bridge.json_input import read_json
from rknn_bridge.lab_report import summarize_report
from rknn_bridge.library import Library, report_record
from rknn_bridge.record_tools import ask_record, check_record
from rknn_bridge.report_checks import check_report


@pytest.fixture
def report():
    d = Library().get("stress")["facts"]["drift"]
    metrics = copy.deepcopy(d["quantization"])
    metrics[0]["worst_sample_inputs"] = ["private/sensitive.bin"]
    return {"schema_version": 1, "drift": d, "model_sha256": d["transformed_sha256"],
            "validation_tensors_sha256": d["tensors_sha256"], "validation_manifest": "private/path",
            "candidate": {"samples": d["samples"], "validation_rows_matching_calibration_content": 0,
                          "outputs": metrics}}


def save(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def test_three_way_gate_note_and_report_answer_share_metrics(report, tmp_path):
    src = save(tmp_path / "report.json", report)
    result = check_report(src, max_rmse=["logits=.01"], max_end_to_end_rmse=["logits=.009"])
    assert not result["passed"]
    checks = {c["metric"]: c for c in result["checks"]}
    assert checks["float_max_abs"]["limit"] == 1e-5 and checks["float_max_abs"]["actual"] == 0
    assert checks["rmse"]["passed"] and not checks["end_to_end_rmse"]["passed"]
    assert main(["check-report", str(src), "--max-end-to-end-rmse", "logits=.009"]) == 3
    summary = summarize_report(report)
    assert "private" not in json.dumps(summary)
    note = report_note(summary)["markdown"]
    assert "浮点漂移" in note and "端到端 RMSE 为 0.0095016" in note and "logits" not in note
    lib = Library(tmp_path)
    key = next(r["id"] for r in lib.index() if r["id"].startswith("local-"))
    assert lib.get(key)["facts"]["drift"] == summary["drift"]
    question = "均衡本身贡献了多少误差？"
    answer = tmp_path / "answer.json"
    assert main(["ask", question, "--report", str(src), "--model", "", "-o", str(answer)]) == 0
    assert len(read_json(answer)["evidence"]) == 3
    args = ["check-answer", str(answer), "--question", question, "--report", str(src)]
    assert main(args) == 0
    report["drift"]["original_sha256"] = "0" * 64
    save(src, report)
    assert main(args) == 3


@pytest.mark.parametrize("fault", ["floating_limit", "preflight", "tensor", "model", "count", "name", "elements",
                                   "nonfinite", "triangle", "quantization", "empty", "missing", "negative", "type"])
def test_inconsistent_ledgers_fail_in_all_report_paths(tmp_path, report, fault):
    d = report["drift"]
    if fault == "floating_limit":
        d["preflight"]["limit"] = .01
    elif fault == "preflight":
        d["preflight"]["max_abs_error"] = 1e-7
    elif fault == "tensor":
        d["preflight"]["tensors_sha256"] = "a" * 64
    elif fault == "model":
        d["transformed_sha256"] = "b" * 64
    elif fault == "count":
        d["samples"] = True
    elif fault == "name":
        d["end_to_end"][0]["name"] = "other"
    elif fault == "elements":
        d["quantization"][0]["elements"] += 1
    elif fault == "nonfinite":
        d["end_to_end"][0]["max_abs"] = float("inf")
    elif fault == "triangle":
        d["end_to_end"][0]["rmse"] *= 1.01
    elif fault == "quantization":
        report["candidate"]["outputs"][0]["rmse"] *= .99
    elif fault == "empty":
        d["float"].clear()
    elif fault == "missing":
        del d["quantization"]
    elif fault == "negative":
        d["end_to_end"][0]["mae"] = -1
    else:
        d["float"][0]["rmse"] = False
    src = save(tmp_path / "report.json", report)
    with pytest.raises(ValueError):
        summarize_report(report)
    with pytest.raises(ValueError):
        check_report(src, max_rmse=["logits=1"])
    assert not any(r["id"].startswith("local-") for r in Library(tmp_path).index())


def test_nonzero_float_drift_is_legal_and_not_assumed_additive(tmp_path, report):
    d = report["drift"]
    for row in (d["preflight"]["metrics"][0], d["float"][0]):
        row.update(mae=1e-6, rmse=2e-6, max_abs=5e-6)
    d["preflight"]["max_abs_error"] = 5e-6
    d["end_to_end"][0]["rmse"] -= 1e-6
    src = save(tmp_path / "report.json", report)
    result = check_report(src, max_rmse=["logits=.009501"], max_end_to_end_rmse=["logits=.009501"])
    statuses = {c["metric"]: c["passed"] for c in result["checks"]}
    assert statuses == {"float_max_abs": True, "rmse": False, "end_to_end_rmse": True}
    del report["drift"]
    with pytest.raises(ValueError, match="original-onnx"):
        check_report(save(src, report), max_end_to_end_rmse=["logits=.01"])


def test_selected_output_is_bound_when_answers_are_replayed(report):
    d = report["drift"]
    d["preflight"]["outputs"].append("another")
    for rows in (d["preflight"]["metrics"], d["float"], d["quantization"], d["end_to_end"],
                 report["candidate"]["outputs"]):
        rows.append(dict(rows[0], name="another"))
    summary = summarize_report(report)
    question = "三项误差是多少？"
    record = report_record(summary, "another")
    answer = ask_record(record, question, "")
    assert check_record(record, answer, question)["passed"]
    assert not check_record(report_record(summary, "logits"), answer, question)["passed"]
    assert len(answer["evidence"]) == 3 and all("another" in e["label"] for e in answer["evidence"])
    with pytest.raises(ValueError):
        report_record(summary, "absent")
