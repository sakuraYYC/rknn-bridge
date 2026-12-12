import json
import os
from pathlib import Path
import subprocess
import sys

import onnx
from onnx import TensorProto, helper
import pytest

from rknn_bridge.cli import main
from rknn_bridge.plan import make_plan


def test_redirected_cli_json_uses_utf8_on_legacy_codepages(tmp_path):
    answer = tmp_path / "answer.json"
    env = dict(os.environ, PYTHONUTF8="0", PYTHONIOENCODING="cp1252", RKNN_LAB_OLLAMA_MODEL="")
    proc = subprocess.run(
        [sys.executable, "-m", "rknn_bridge", "ask", "SDK auto-hybrid Top-1",
         "--digits", "32", "-o", str(answer)],
        capture_output=True, env=env, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    text = proc.stdout.decode("utf-8")
    assert not text.isascii()
    assert json.loads(text) == json.loads(answer.read_text(encoding="utf-8"))


def write_model(path, shape):
    inputs = [helper.make_tensor_value_info(n, TensorProto.FLOAT, shape) for n in ("image", "skip")]
    output = helper.make_tensor_value_info("sum", TensorProto.FLOAT, shape)
    graph = helper.make_graph([helper.make_node("Add", ["image", "skip"], ["sum"])], "add", inputs, [output])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    onnx.save(model, path)
    return path


def test_chip_alone_selects_generation(tmp_path):
    path = write_model(tmp_path / "demo.onnx", [1, 3, 16, 16])
    old, _ = make_plan(path, "RV1126", [], None)
    new, _ = make_plan(path, "RV1126B", [], None)
    assert (old["family"], new["family"]) == ("toolkit1", "toolkit2")
    assert old["inputs"] == new["inputs"]
    assert old["inputs"][0]["layout"] == "unknown"


def test_target_default_and_explicit_override(tmp_path, monkeypatch, capsys):
    model = str(write_model(tmp_path / "demo.onnx", [1, 3, 8, 8]))
    monkeypatch.setenv("RKNN_TARGET", "rk3588")
    assert main(["plan", model]) == 0
    assert json.loads(capsys.readouterr().out)["target"] == "rk3588"
    assert main(["plan", model, "--target", "rv1126"]) == 0
    assert json.loads(capsys.readouterr().out)["target"] == "rv1126"
    monkeypatch.delenv("RKNN_TARGET")
    assert main(["plan", model]) != 0
    assert "--target" in capsys.readouterr().err


def test_target_alias_and_unsupported_generation(tmp_path):
    path = write_model(tmp_path / "demo.onnx", [1, 3, 8, 8])
    plan, _ = make_plan(path, "RK3588S", [], None)
    assert plan["target"] == "rk3588"
    with pytest.raises(ValueError, match="RKNN3"):
        make_plan(path, "rk1828", [], None)


def test_dynamic_multi_input_and_bindings(tmp_path):
    path = write_model(tmp_path / "dyn.onnx", ["batch", 3, None, 8])
    shape = ["image=1,3,16,8", "skip=1,3,16,8"]
    plan, _ = make_plan(path, "rk3588", shape, None)
    assert [v["shape"] for v in plan["inputs"]] == [[1, 3, 16, 8]] * 2
    assert all(v["specialized"] for v in plan["inputs"])
    for bad in ([], shape[:1], [*shape, "oops=1"], [*shape, shape[0]],
                [shape[0], "skip=2,3,16,8"], [shape[0], "skip=1,4,16,8"]):
        with pytest.raises(ValueError):
            make_plan(path, "rk3588", bad, None)
    with pytest.raises(ValueError, match="Toolkit1"):
        make_plan(path, "rv1126", shape, None)


def test_calibration_rows_follow_input_order(tmp_path):
    model = write_model(tmp_path / "demo.onnx", [1, 3, 16, 16])
    manifest = tmp_path / "samples.txt"
    for filename in ["a.npy", "b.npy"]:
        (tmp_path / filename).touch()
    manifest.write_text("a.npy b.npy\nb.npy a.npy\n", encoding="utf-8")
    plan, rows = make_plan(model, "rv1106", [], manifest)
    assert plan["quantization"] == "calibrated"
    assert plan["calibration_rows"] == 2
    assert [[Path(p).name for p in row] for row in rows] == [["a.npy", "b.npy"], ["b.npy", "a.npy"]]
    with pytest.raises(ValueError, match="dataset"):
        make_plan(model, "rv1106", [], None)
    for bad in ("a.npy", "a.npy missing.npy", ""):
        manifest.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            make_plan(model, "rv1106", [], manifest)


def test_normalization(tmp_path):
    model = write_model(tmp_path / "demo.onnx", [1, 3, 16, 16])
    plan, _ = make_plan(model, "rk3588", [], None, "[[1,2,3],[4,5,6]]")
    assert plan["mean_values"][1] == [4, 5, 6]
    for std in ("[[0],[1]]", "[[2]]", "[[true],[1]]", "[[1],[NaN]]"):
        with pytest.raises(ValueError):
            make_plan(model, "rk3588", [], None, std=std)


def test_nhwc_plan_preserves_axis_order(tmp_path):
    path = tmp_path / "nhwc.onnx"
    image = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 5, 7, 3])
    out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 1, 1])
    nodes = [helper.make_node("Transpose", ["image"], ["x"], perm=[0, 3, 1, 2]),
             helper.make_node("GlobalAveragePool", ["x"], ["y"])]
    graph = helper.make_graph(nodes, "NHWC", [image], [out])
    onnx.save(helper.make_model(graph), path)
    plan, _ = make_plan(path, "rk3588", [], None)
    assert plan["inputs"][0]["shape"] == [1, 5, 7, 3]
    assert "NHWC" in plan["notes"][0]
    with pytest.raises(ValueError, match="NHWC"):
        make_plan(path, "rk3588", [], None, mean="[[1,2,3]]")
