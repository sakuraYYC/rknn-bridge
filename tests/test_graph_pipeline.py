from pathlib import Path
from unittest.mock import Mock

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest

from rknn_bridge import cli, graph_patch, partition, tuning
from rknn_bridge.fingerprints import file_digest
from rknn_bridge.json_input import read_json
from rknn_bridge.recipe import read_recipe, write_json_new
from rknn_bridge.runner import GraphImportError


def make_graph(tmp_path, version=17, *, softsign=False, residual=False, extra=False):
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])
    first = helper.make_node("LayerNormalization", ["input", "scale", "bias"],
                             ["norm", "aux"] if extra else ["norm"], name="encoder/norm", axis=-1)
    second = helper.make_node("Softsign" if softsign else "Relu", ["norm"], ["hidden"], name="encoder/end")
    tail = helper.make_node("Add", ["hidden", "input" if residual else "bias"], ["out"], name="head/add")
    s = numpy_helper.from_array(np.array([1, .5, .25, 1], np.float32), "scale")
    b = numpy_helper.from_array(np.array([0, 1, 0, .01], np.float32), "bias")
    model = helper.make_model(helper.make_graph([first, second, tail], "test", [x], [y], [s, b]),
                              ir_version=8, opset_imports=[helper.make_opsetid("", version)])
    onnx.checker.check_model(model)
    onnx.save(model, tmp_path / "original.onnx")
    for i, part in enumerate(("cal", "val", "test")):
        np.save(tmp_path / f"{part}.npy", np.array([[1.0, i, 4, 7]], dtype=np.float32))
        (tmp_path / f"{part}.txt").write_text(f"{part}.npy\n", encoding="ascii")
    return write_json_new(tmp_path / "recipe.json", {"schema_version": 1, "model": "original.onnx",
                          "target": "rk3588", "quant_mode": "ptq", "dataset": "cal.txt"})


@pytest.mark.parametrize("version", [17, 18, 20])
def test_graph_rewrite_equivalence_and_tamper_block(tmp_path, version, monkeypatch):
    recipe = make_graph(tmp_path, version, softsign=True)
    raw = file_digest(tmp_path / "original.onnx")
    out = tmp_path / "patched"
    assert cli.main(["adapt", str(recipe), "--validation", str(tmp_path / "val.txt"), "-o", str(out)]) == 0
    doc = read_json(out / "patch.json")
    assert doc["original_sha256"] == raw == file_digest(tmp_path / "original.onnx")
    assert doc["proof"]["max_abs_error"] <= 1e-5
    assert [n["node"] for n in doc["nodes"]] == ["encoder/norm", "encoder/end"]
    assert [r["type"] for r in doc["nodes"][-1]["replacements"]] == ["Abs", "Add", "Div"]
    plan, _ = read_recipe(out / "adapted.json")
    assert plan["model"] == str((out / "adapted.onnx").resolve())
    assert plan["patch_sha256"] == file_digest(out / "patch.json")
    model = onnx.load(out / "adapted.onnx")
    model.graph.node[-1].op_type = "Sub"
    onnx.save(model, out / "adapted.onnx")
    monkeypatch.setattr(tuning, "worker_result", Mock(side_effect=AssertionError("reached SDK")))
    with pytest.raises(ValueError, match="补丁"):
        tuning.tune(out / "adapted.json", tmp_path / "val.txt", tmp_path / "search", max_rmse=["out=.1"])
    assert not (tmp_path / "search").exists()


def test_patch_receipt_verifies_proof_and_study_binding(tmp_path):
    recipe = make_graph(tmp_path, softsign=True)
    out = tmp_path / "patch"
    graph_patch.adapt(recipe, tmp_path / "val.txt", out)
    doc = read_json(out / "patch.json")
    study = dict(patch_sha256=file_digest(out / "patch.json"), sdk_version=doc["version"],
                 target=doc["target"], model_sha256=doc["model_sha256"])
    assert graph_patch.study_patch(out, study) == doc
    with pytest.raises(ValueError, match="指纹"):
        graph_patch.study_patch(out, dict(study, patch_sha256="a" * 64))
    for fields in ({"limit": .01}, {"max_abs_error": -1}, {"rows": True},
                   {"metrics": [{"name": "out", "max_abs": 1e-3}]}, {"tensors_sha256": "invalid"}):
        changed = dict(doc, proof=dict(doc["proof"], **fields))
        with pytest.raises(ValueError, match="补丁"):
            graph_patch.verify_patch_record(changed, doc["target"], doc["version"], doc["model_sha256"])


def test_bad_patch_does_not_publish_or_start_search(tmp_path, monkeypatch):
    recipe = make_graph(tmp_path, softsign=True)
    rewrite = graph_patch.rewrite

    def wrong(model, types):
        candidate, log = rewrite(model, types)
        candidate.graph.node[-1].op_type = "Sub"
        return candidate, log

    monkeypatch.setattr(graph_patch, "rewrite", wrong)
    monkeypatch.setattr(tuning, "worker_result", Mock(side_effect=AssertionError("must not run")))
    with pytest.raises(ValueError, match="浮点漂移"):
        tuning.tune(recipe, tmp_path / "val.txt", tmp_path / "search", max_rmse=["out=.1"])
    assert not (tmp_path / "search.adapt").exists() and not (tmp_path / "search").exists()


def test_import_failure_retries_once_on_a_verified_graph(tmp_path, monkeypatch):
    recipe = make_graph(tmp_path)
    attempts = []

    def stop(plan, *args, **kwargs):
        attempts.append(Path(plan["model"]).name)
        raise GraphImportError("injected pre-search failure")

    monkeypatch.setattr(tuning, "worker_result", stop)
    with pytest.raises(GraphImportError):
        tuning.tune(recipe, tmp_path / "val.txt", tmp_path / "search", max_rmse=["out=.1"])
    assert attempts == ["original.onnx", "adapted.onnx"]
    assert read_json(tmp_path / "search.adapt" / "patch.json")["trigger"] == "sdk_import_failed"
    assert not (tmp_path / "search").exists()


def test_auxiliary_layernorm_output_refused(tmp_path):
    recipe = make_graph(tmp_path, extra=True)
    with pytest.raises(ValueError, match="单输出"):
        graph_patch.adapt(recipe, tmp_path / "val.txt", tmp_path / "patch")
    assert not (tmp_path / "patch").exists()


def test_one_tensor_cut_freezes_full_reference_and_cpu_tail(tmp_path):
    recipe = make_graph(tmp_path)
    target = tmp_path / "parts"
    front = partition.prepare(recipe, "encoder/", tmp_path / "val.txt", target, reason="测试分类头")
    plan, _ = read_recipe(front)
    doc = read_json(target / "partition.json")
    assert doc["float"]["max_abs_error"] <= 1e-5
    assert doc["cut"]["tensor"] == "hidden" and doc["cut"]["cpu_nodes"] == ["head/add"]
    assert plan["outputs"][0]["name"] == "out" and plan["partition"]["prefix_outputs"][0]["name"] == "hidden"
    (target / "tail.onnx").write_bytes(b"wrong model")
    with pytest.raises(ValueError, match="切图文件"):
        read_recipe(front)


@pytest.mark.parametrize("prefix", ["encoder/", "absent", "head", ""])
def test_reject_invalid_or_residual_cut(tmp_path, prefix):
    recipe = make_graph(tmp_path, residual=True)
    with pytest.raises(ValueError):
        partition.prepare(recipe, prefix, tmp_path / "val.txt", tmp_path / "parts")
    assert not (tmp_path / "parts").exists()
