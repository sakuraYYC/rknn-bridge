import json
from pathlib import Path
from unittest.mock import Mock

import onnx
from onnx import helper, TensorProto
from PIL import Image
import pytest

from rknn_bridge import cli, wizard


@pytest.fixture
def inputs(tmp_path):
    model = tmp_path / "demo.onnx"
    image = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 4, 4])
    output = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 1, 1])
    graph = helper.make_graph([helper.make_node("GlobalAveragePool", ["x"], ["y"])],
                              "demo", [image], [output])
    onnx.save(helper.make_model(graph), model)
    source = tmp_path / "source image.png"
    Image.new("RGB", (4, 4), (12, 34, 56)).save(source)
    return model, source


def test_dataset_then_selected_branch_plan(inputs, tmp_path, capsys, monkeypatch):
    model, source = inputs
    dataset = tmp_path / "calibration data"
    monkeypatch.setattr(cli, "choose_images", lambda: [source])
    assert cli.main(["dataset", "-o", str(dataset)]) == 0
    manifest = Path(capsys.readouterr().out.strip())
    args = [str(model), "--target", "rk3588", "--dataset", str(manifest)]
    assert cli.main(["plan", *args, "--quant-mode", "hybrid", "--quantize-layer", "edge",
                     "--algorithm", "normal", "--granularity", "channel"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["quantize_layers"] == ["edge"]
    assert plan["quantized_algorithm"] == "normal"
    assert plan["quantized_method"] == "channel"
    assert plan["calibration_rows"] == 1
    convert = Mock()
    monkeypatch.setattr(cli, "convert", convert)
    assert cli.main(["convert", *args, "--quant-mode", "hybrid"]) == 1
    assert "layers" in capsys.readouterr().err
    convert.assert_not_called()


def test_listing_uses_hybrid_and_same_settings(inputs, tmp_path, capsys, monkeypatch):
    model, source = inputs
    manifest = cli.create_dataset([source], tmp_path / "calib")
    listing = Mock(return_value={"layers": ["edge_out", "gray_out"], "precision": "float16"})
    monkeypatch.setattr(cli, "list_layers", listing)
    assert cli.main(["layers", str(model), "--target", "rk3588", "--dataset", str(manifest),
                     "--algorithm", "mmse"]) == 0
    assert json.loads(capsys.readouterr().out)["layers"] == ["edge_out", "gray_out"]
    plan, rows = listing.call_args.args
    assert plan["quant_mode"] == "hybrid" and plan["quantized_algorithm"] == "mmse"
    assert len(rows) == 1


def test_select_subset_retries_invalid_range_and_accepts_multiple_layers(monkeypatch):
    answers = iter(["2", "2-9", "1-4", "2,4"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    key, names = wizard.choose_layers({"precision": "float16", "layers": ["a", "b", "c", "d"]})
    assert (key, names) == ("quantize_layers", ["b", "d"])


def test_select_detection_head_prefix_in_wizard(monkeypatch):
    answers = iter(["1", "/unknown/*", "/head/cls/*,3"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    layers = ["/head/cls/conv", "/head/cls/sigmoid", "/neck/conv", "/head/box/conv"]
    key, names = wizard.choose_layers({"precision": "float16", "layers": layers})
    assert key == "hybrid_layers" and set(names) == set(layers[:3])
