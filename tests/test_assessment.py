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


def test_replay_uses_saved_target_and_selectors(experiment, monkeypatch):
    sdk = Mock(return_value=experiment / "mixed.rknn")
    monkeypatch.setenv("RKNN_TARGET", "rv1126")
    monkeypatch.setattr(cli, "convert", sdk)
    assert cli.main(["replay", str(experiment / "mixed.json")]) == 0
    plan, rows, output = sdk.call_args.args
    assert plan["target"] == "rk3588" and plan["hybrid_layers"] == ["a*"]
    assert len(rows) == 1 and Path(output) == experiment / "mixed.rknn"
