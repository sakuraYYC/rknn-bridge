import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import onnx
from onnx import helper, TensorProto
import pytest

from rknn_bridge import assessment, cli


@pytest.fixture
def experiment(tmp_path):
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 2, 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 1, 1])
    graph = helper.make_graph([helper.make_node("GlobalAveragePool", ["x"], ["y"])], "m", [x], [y])
    onnx.save(helper.make_model(graph), tmp_path / "m.onnx")
    for filename in ["cal.npy", "validation-copy.npy"]:
        np.save(tmp_path / filename, np.zeros([1, 3, 2, 2], dtype=np.float32))
    for filename, row in [("cal.txt", "cal.npy"), ("val.txt", "validation-copy.npy")]:
        (tmp_path / filename).write_text(row)
    plan = {"schema_version": 1, "target": "rk3588", "model": "m.onnx"}
    mixture = dict(plan, dataset="cal.txt", quant_mode="hybrid", keep_layers=["a*"])
    base = dict(plan, quant_mode="none", mean=[[0, 0, 0]], std=[[1, 1, 1]])
    for name, config in [("mixed.json", mixture), ("float.json", base)]:
        (tmp_path / name).write_text(json.dumps(config))
    return tmp_path


def test_compare_same_inputs_and_detect_renamed_calibration_copy(experiment, monkeypatch):
    seen = []

    @contextmanager
    def sdk(plan, samples, parent, filename, validation_dir):
        assert plan["operation"] == "evaluate"
        manifest = (validation_dir / "validation.txt").read_text()
        tensor_path = validation_dir / manifest.strip().removeprefix("/validation/")
        seen.append((tensor_path, tensor_path.read_bytes()))
        rmse = 0.125 if samples else 0.01
        out = {"name": "y", "mae": rmse, "rmse": rmse, "worst_sample": 1}
        artifact = validation_dir / "mock.json"
        artifact.write_text(json.dumps({"samples": 1, "outputs": [out]}))
        yield artifact

    monkeypatch.setattr(assessment, "worker_result", sdk)
    report = assessment.assess(experiment / "mixed.json", experiment / "val.txt", against=experiment / "float.json")
    assert seen[0] == seen[1]
    assert report["candidate"]["validation_rows_matching_calibration_content"] == 1
    assert report["baseline"]["validation_rows_matching_calibration_content"] == 0
    assert report["candidate_minus_baseline"][0]["rmse_delta"] == pytest.approx(0.115)
    assert report["candidate"]["outputs"][0]["worst_sample_inputs"] == ["validation-copy.npy"]


def test_different_preprocessing_fails_before_compilation(experiment, monkeypatch):
    config_path = experiment / "float.json"
    config = json.loads(config_path.read_text())
    config["std"] = [[255, 255, 255]]
    config_path.write_text(json.dumps(config))
    sdk = Mock()
    monkeypatch.setattr(assessment, "worker_result", sdk)
    with pytest.raises(ValueError, match="std_values"):
        assessment.assess(experiment / "mixed.json", experiment / "val.txt", against=config_path)
    sdk.assert_not_called()


def test_board_diagnosis_binds_binary_and_ports_to_same_sdk_evaluation(experiment, monkeypatch):
    from rknn_bridge.board import probe, compare_board
    from rknn_bridge.fingerprints import file_digest
    from rknn_bridge.recipe import write_json_new

    ports = {"inputs": [{"name": "x", "layout": "NHWC", "dtype": "INT8", "shape": [1, 2, 2, 3],
                         "scale": 1 / 255, "zero_point": -128}],
             "outputs": [{"name": "y", "layout": "NCHW", "dtype": "FP16", "shape": [1, 3, 1, 1]}]}

    @contextmanager
    def sdk(plan, samples, parent, filename, validation_dir):
        assert plan["operation"] == "trial" and plan["compiler_ports"]
        path = validation_dir / "report.json"
        path.write_text(json.dumps({"samples": 1, "outputs": [{"name": "y", "worst_sample": 1,
                                                               "mae": .01, "rmse": .01}],
                                    "top2": [[1, 1., 0, 0.]],
                                    "predictions": {"classes": 3, "reference": [0], "observed": [1]},
                                    "compiler_ports": ports}))
        path.with_suffix(".rknn").write_bytes(b"candidate" if samples else b"baseline")
        yield path

    monkeypatch.setattr(assessment, "worker_result", sdk)
    dest = experiment / "artifacts"
    labels = write_json_new(experiment / "labels.json", {"schema_version": 1, "output": "y",
                                                         "labels": {"validation-copy.npy": 0}})
    recipe, manifest = experiment / "mixed.json", experiment / "val.txt"
    report = assessment.assess(recipe, manifest, against=experiment / "float.json",
                               export_artifacts=dest, class_labels=labels)
    report_path = write_json_new(experiment / "result.json", report)
    plan = probe(recipe, manifest, experiment / "probe", [1], report=report_path, fallback_layout="NCHW")
    all_plan = probe(recipe, manifest, experiment / "all", report=report_path, all_samples=True,
                     fallback_layout="NCHW")
    assert file_digest(all_plan) == file_digest(plan)
    with pytest.raises(ValueError, match="全量探针"):
        probe(recipe, manifest, experiment / "invalid", [1], all_samples=True)
    logs = {}
    for name in ("candidate", "baseline"):
        digest = file_digest(dest / f"{name}.rknn")
        assert report[name]["artifact_sha256"] == digest
        log = dict(ports, kind="runtime", api="fixture", driver="fixture", probe_sha256=file_digest(plan),
                   artifact_sha256=digest, samples=[{"sample": 1, "outputs": [
                       {"argmax": 1, "elements": 3, "values": [0., 1., 0.]}]}])
        logs[name] = write_json_new(experiment / f"{name}.json", log)
    verified = compare_board(report_path, plan, **logs)
    assert verified["artifact_verified"] == {"candidate": True, "baseline": True}
    assert verified["all_match"] and verified["simulator_new_errors"] == [1]
    from rknn_bridge.board import validate_comparison
    from rknn_bridge.cli import main
    path = experiment / "board-compare.json"
    assert main(["board-compare", str(report_path), "--probe", str(plan), "--candidate", str(logs["candidate"]),
                 "--baseline", str(logs["baseline"]), "--max-new-errors", "0", "-o", str(path)]) == 3
    record = validate_comparison(json.loads(path.read_bytes()))
    assert record["failures"] == ["new_errors"] and record["metrics"]["full"]
    assert record["metrics"]["candidate"]["board"]["new_errors"]["samples"] == [1]
    assert compare_board(report_path, plan, max_new_errors=1, **logs)["passed"]
    with pytest.raises(ValueError, match="门禁"):
        validate_comparison(dict(record, passed=True))
    record["rows"][0]["candidate"]["board"] = 0
    with pytest.raises(ValueError, match="不一致"):
        validate_comparison(record)
    with pytest.raises(ValueError, match="产物或端口"):
        compare_board(report_path, plan, logs["baseline"], logs["candidate"])

    # A tie can rescue the sample without passing a zero-tie policy.
    tied = json.loads(logs["candidate"].read_bytes())
    output = tied["samples"][0]["outputs"][0]
    output.update(argmax=0, values=[1., 1., 0.])
    tied_path = write_json_new(experiment / "tied.json", tied)
    scored = experiment / "scores.json"
    assert main(["board-compare", str(report_path), "--probe", str(plan), "--candidate", str(tied_path),
                 "--top2-dir", str(dest), "--max-top1-ties", "0", "-o", str(scored)]) == 3
    result = validate_comparison(json.loads(scored.read_bytes()))
    assert result["failures"] == ["top1_ties"] and result["max_new_errors"] is None
    assert result["rows"][0]["candidate"]["scores"] == {
        "board": [0, 1., 1, 1.], "simulator": [1, 1., 0, 0.]}
    assert result["metrics"]["candidate"]["board"]["new_errors"]["count"] == 0
    assert compare_board(report_path, plan, tied_path, max_top1_ties=1, max_new_errors=0)["passed"]
    from rknn_bridge.record_tools import render
    text = render("board_cases", result)[0]
    assert "并列超限" in text and "None" not in text
    output.pop("values")
    tied_path.write_text(json.dumps(tied))
    assert compare_board(report_path, plan, tied_path, max_top1_ties=0)["failures"] == ["missing_scores"]
    assert compare_board(report_path, plan, tied_path, max_new_errors=0)["passed"]
    for values in ([1., True, 0.], [0., 2., 0.], [[1], [0], [0]]):
        output["values"] = values
        tied_path.write_text(json.dumps(tied))
        with pytest.raises(ValueError, match="类别合同"):
            compare_board(report_path, plan, tied_path)
    (dest / "candidate-top2.csv").write_text("sample,forged\n")
    with pytest.raises(ValueError, match="哈希"):
        compare_board(report_path, plan, top2_dir=dest, **logs)
    log["inputs"][0]["zero_point"] = 12
    logs["baseline"].write_text(json.dumps(log))
    with pytest.raises(ValueError, match="产物或端口"):
        compare_board(report_path, plan, **logs)


def test_board_subset_does_not_renumber_errors_or_pass_a_population_gate():
    from rknn_bridge.board import board_metrics, board_gate
    rows = [{"sample": 7, "truth": 2, "float": 2, "candidate": {"simulator": 2, "board": 1, "same": False}},
            {"sample": 3, "truth": 1, "float": 2, "candidate": {"simulator": 2, "board": 1, "same": False}}]
    m = board_metrics(rows, 8, 3, ["candidate"])
    assert not m["full"] and m["total"] == 8 and m["samples"] == 2
    assert m["candidate"]["disagreements"] == [7, 3]
    assert m["candidate"]["board"]["new_errors"]["pairs"] == [{"float": 2, "quantized": 1, "samples": [7]}]
    assert m["candidate"]["board"]["rescued"] == [3]
    assert board_gate(m, {"candidate": True}, 2)["failures"] == ["partial_probe"]
    assert board_gate(m, {"candidate": False}, 0)["failures"] == [
        "partial_probe", "unverified_artifact", "new_errors"]
    with pytest.raises(ValueError, match="非负整数"):
        board_gate(m, {"candidate": True}, -1)


def test_tensor_overlap_and_strict_mode_on_unreadable_calibration(experiment, monkeypatch):
    from PIL import Image
    from rknn_bridge.lab_report import summarize_report
    from rknn_bridge.report_checks import check_report

    @contextmanager
    def sdk(plan, samples, parent, filename, validation_dir):
        artifact = validation_dir / "mock.json"
        artifact.write_text(json.dumps({"samples": 1, "outputs": [
            {"name": "y", "rmse": 0.01, "worst_sample": 1}]}))
        yield artifact

    monkeypatch.setattr(assessment, "worker_result", sdk)
    path = experiment / "report.json"
    (experiment / "cal.txt").write_text("cal.png")
    config = json.loads((experiment / "mixed.json").read_text())
    # Explicit Conv makes the input layout unambiguous for the host.
    m = onnx.load(experiment / "m.onnx")
    m.graph.initializer.append(helper.make_tensor("w", TensorProto.FLOAT, [3, 3, 2, 2], [0.] * 36))
    del m.graph.node[:]
    m.graph.node.append(helper.make_node("Conv", ["x", "w"], ["y"]))
    onnx.save(m, experiment / "cal.onnx")
    recipe = experiment / "image.json"
    recipe.write_text(json.dumps({**config, "model": "cal.onnx"}))
    for size in (2, 4):
        # The SDK accepts this image in the mock. The host can compare it
        # against the NPY validation tensor only at the original resolution.
        Image.new("RGB", (size, size)).save(experiment / "cal.png")
        report = assessment.assess(recipe, experiment / "val.txt")
        path.write_text(json.dumps(report))
        run = report["candidate"]
        assert run["validation_rows_matching_calibration_content"] == 0
        summary = summarize_report(report)
        if size == 2:
            assert run["validation_rows_matching_calibration_tensors"] == 1
            assert summary["overlap_rows"] == 1 and summary["overlap_basis"] == "tensors"
            assert not check_report(path, disjoint=True)["passed"]
            assert cli.main(["check-report", str(path), "--require-tensor-disjoint"]) == 3
        else:
            assert run["validation_rows_matching_calibration_tensors"] is None
            assert summary["overlap_basis"] == "files"
            assert cli.main(["check-report", str(path), "--require-tensor-disjoint"]) == 1
            assert check_report(path, disjoint=True)["passed"]


def test_replay_uses_saved_target_and_selectors(experiment, monkeypatch):
    sdk = Mock(return_value=experiment / "mixed.rknn")
    monkeypatch.setenv("RKNN_TARGET", "rv1126")
    monkeypatch.setattr(cli, "convert", sdk)
    assert cli.main(["replay", str(experiment / "mixed.json")]) == 0
    plan, rows, output = sdk.call_args.args
    assert plan["target"] == "rk3588" and plan["hybrid_layers"] == ["a*"]
    assert len(rows) == 1 and Path(output) == experiment / "mixed.rknn"
