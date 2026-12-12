import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import PureWindowsPath

import onnx
import pytest
from onnx import TensorProto, helper

from rknn_bridge.plan import _collapse_extended_path, make_plan
from rknn_bridge.recipe import read_recipe, save_recipe, write_json_new


@pytest.mark.parametrize("root", [r"\\?\C:\长目录", r"\\?\UNC\server\share\长目录"])
def test_windows_extended_workspace_resolves_recipe_and_dataset_parents(root):
    base = PureWindowsPath(root)
    nested = base / "jobs" / "session"
    assert _collapse_extended_path(nested / "../../model.onnx") == base / "model.onnx"
    assert _collapse_extended_path(nested / "../samples/../data/item.npy") == base / "jobs/data/item.npy"
    assert _collapse_extended_path(nested / "../../../../model.onnx") == PureWindowsPath(base.anchor, "model.onnx")
    ordinary = PureWindowsPath(r"C:\link\..\model.onnx")
    assert _collapse_extended_path(ordinary) == ordinary


def model_in(folder, shape):
    tensors = [helper.make_tensor_value_info(n, TensorProto.FLOAT, shape) for n in ("image", "result")]
    graph = helper.make_graph(
        [helper.make_node("Identity", ["image"], ["result"])], "recipe", tensors[:1], tensors[1:]
    )
    model = folder / "灰度 demo.onnx"
    onnx.save(helper.make_model(graph), model)
    return model


@pytest.mark.parametrize("selection", ["keep_layers", "quantize_layers"])
def test_portable_dynamic_hybrid_recipe(tmp_path, monkeypatch, selection):
    folder = tmp_path / "bundle"
    folder.mkdir()
    model = model_in(folder, ["N", 3, "H", 8])
    (folder / "a.npy").touch()
    dataset = folder / "manifest.txt"
    dataset.write_text("a.npy\n", encoding="utf-8")
    expected, samples = make_plan(
        model, "RK3588S", ["image=1,3,8,8"], dataset, "[[0,0,0]]", "[[255,255,255]]",
        mode="hybrid", dtype="w8a8", granularity="channel", algorithm="mmse",
        **{selection: ["/head/class/*", "score"]},
    )
    path = save_recipe(folder / "recipes/mixed.json", expected, dataset)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {
        "schema_version": 1, "model": "../灰度 demo.onnx", "target": "rk3588",
        "dataset": "../manifest.txt", "quant_mode": "hybrid", "algorithm": "mmse",
        "granularity": "channel", "dtype": "w8a8", "shapes": {"image": [1, 3, 8, 8]},
        "mean": [[0, 0, 0]], "std": [[255, 255, 255]], selection: ["/head/class/*", "score"],
    }
    monkeypatch.chdir(tmp_path)
    assert read_recipe(path, include_dataset=True) == (expected, samples, dataset)
    relocated = tmp_path / "other" / "bundle"
    shutil.copytree(folder, relocated)
    relocated_manifest = relocated / "manifest.txt"
    relocated_manifest.write_text("a.npy\na.npy\n", encoding="utf-8")
    plan, rows, source = read_recipe(relocated / "recipes/mixed.json", include_dataset=True)
    assert plan["model"] == str(relocated / model.name)
    assert source == relocated_manifest
    assert plan["calibration_rows"] == 2 and rows == [[relocated / "a.npy"]] * 2
    (relocated / "a.npy").unlink()
    with pytest.raises(ValueError, match="a.npy"):
        read_recipe(relocated / "recipes/mixed.json")


def test_static_recipe_preserves_defaults_and_reinspects_model(tmp_path):
    model = model_in(tmp_path, [1, 3, 4, 4])
    plan, rows = make_plan(model, "rv1126", [], None)
    path = save_recipe(tmp_path / "config.json", plan)
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "schema_version": 1, "target": "rv1126", "model": model.name, "quant_mode": "none"
    }
    assert read_recipe(path) == (plan, rows)
    model_in(tmp_path, [1, 3, 10, 10])
    assert read_recipe(path)[0]["inputs"][0]["shape"] == [1, 3, 10, 10]


@pytest.mark.parametrize("invalid", [
    {"schema_version": True}, {"schema_version": 2}, {"image": "other/compiler:latest"},
    {"operation": "layers"}, {"shapes": []}, {"shapes": {"image": [1, True]}},
    {"std": [1, 2]}, {"mean": [[True]]}, {"model": []}, {"keep_layers": "head"},
    {"quant_mode": "hybrid"}, {"algorithm": ["mmse"]}, {"dataset": 42}, {"dtype": {}},
])
def test_rejects_invalid_schema_before_opening_model(tmp_path, invalid):
    data = {"schema_version": 1, "model": "missing.onnx", "target": "rk3588", **invalid}
    path = write_json_new(tmp_path / "test.json", data)
    with pytest.raises(ValueError):
        read_recipe(path)


def test_duplicate_json_keys_fail_before_planning(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"target":"rv1126", "target":"rk3588"}', encoding="utf-8")
    with pytest.raises(ValueError, match="target"):
        read_recipe(path)


@pytest.mark.skipif(os.name != "nt", reason="drive-qualified paths are native to Windows")
def test_paths_on_other_drives_are_absolute(tmp_path):
    drive = "R:" if tmp_path.drive.upper() != "R:" else "S:"
    model = PureWindowsPath(drive + "/models/camera.onnx")
    plan = {"target": "rk3588", "model": str(model), "inputs": [],
            "calibration_rows": 0, "quant_mode": "none"}
    path = save_recipe(tmp_path / "config.json", plan)
    assert json.loads(path.read_text(encoding="utf-8"))["model"] == model.as_posix()


def test_concurrent_publish_never_overwrites(tmp_path):
    path = tmp_path / "output/report.json"

    def attempt(number):
        try:
            write_json_new(path, {"run": number})
        except FileExistsError:
            return None
        return number

    with ThreadPoolExecutor(max_workers=4) as executor:
        winners = [n for n in executor.map(attempt, range(8)) if n is not None]
    assert len(winners) == 1
    assert json.loads(path.read_text(encoding="utf-8")) == {"run": winners[0]}
    assert list(path.parent.iterdir()) == [path]
