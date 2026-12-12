import json

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest

from rknn_bridge import cli, equalize
from rknn_bridge.fingerprints import file_digest
from rknn_bridge.json_input import read_json


def network(kind="Gemm", transpose=(1, 1)):
    conv = kind == "Conv"
    shape = [1, 2, 2, 2] if conv else [1, 2]
    weights = [np.array([[32, 0], [0, 1/16], [0, 0]], dtype=np.float32),
               np.array([[1/32, 4, 2], [1/32, -4, 0]], dtype=np.float32)]
    params, nodes = [], []
    for n, (w, trans) in enumerate(zip(weights, transpose, strict=True)):
        key = "w" + str(n)
        args = ["act" if n else "x", key]
        if conv:
            w = w[:, :, None, None]
        elif not trans or kind == "MatMul":
            w = w.T
        params.append(numpy_helper.from_array(w, name=key))
        if n == 0 and kind != "MatMul":
            params.append(numpy_helper.from_array(np.array([16, 2, 8], np.float32), name="bias"))
            args.append("bias")
        attrs = {"transB": trans} if kind == "Gemm" else {}
        nodes.append(helper.make_node(kind, args, ["y" if n else "pre"], **attrs))
        if not n:
            nodes.append(helper.make_node("Relu", ["pre"], ["act"]))
    g = helper.make_graph(nodes, "check", [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)], params)
    return helper.make_model(g, ir_version=7, opset_imports=[helper.make_opsetid("", 11)])


def fixture_paths(root, model):
    onnx.save(model, root / "input.onnx")
    size = tuple(x.dim_value for x in model.graph.input[0].type.tensor_type.shape.dim)
    for i in range(2):
        np.save(root / f"{i}.npy", np.arange(np.prod(size), dtype=np.float32).reshape(size) - i)
    (root / "val.txt").write_text("0.npy\n1.npy\n")
    return root / "input.onnx", root / "val.txt", root / "balanced"


@pytest.mark.parametrize("kind,transpose", [("Conv", (1, 1)), ("MatMul", (0, 0)), ("Gemm", (1, 0)),
                                             ("Gemm", (0, 1)), ("Gemm", (1, 1)), ("Gemm", (0, 0))])
def test_equalization_reversible_scale_bias_zero_channels_and_axes(tmp_path, capsys, kind, transpose):
    pytest.importorskip("onnxruntime")
    original, manifest, output = fixture_paths(tmp_path, network(kind, transpose))
    prior = original.read_bytes()
    command = ["equalize", str(original), "--validation", str(manifest), "-o", str(output)]
    assert cli.main(command) == 0
    report = read_json(output / "equalization.json")
    assert report == json.loads(capsys.readouterr().out)
    assert original.read_bytes() == prior and report["source_sha256"] == file_digest(original)
    assert report["equalized_sha256"] == file_digest(output / "equalized.onnx") != file_digest(original)
    assert report["verification"]["max_abs_error"] == 0 and report["verification"]["rows"] == 2
    pair, = report["pairs"]
    assert pair["exponents"] == {"-5": 1, "3": 1, "0": 1}
    assert pair["changed"] == 2 and pair["zero_range"] == 1
    assert pair["max_log2_ratio_before"] == 10 and pair["max_log2_ratio_after"] == 0
    updated = onnx.load(output / "equalized.onnx")
    onnx.checker.check_model(updated)
    arrays = {t.name: numpy_helper.to_array(t) for t in updated.graph.initializer}
    if kind != "MatMul":
        np.testing.assert_array_equal(arrays["bias"], [0.5, 16, 8])
    assert equalize.balance_graph(updated)[1]["skipped"][0]["reason"] == "already_balanced_or_zero"
    assert cli.main(command) == 1


@pytest.mark.parametrize("unsafe", ["shared_weight", "shared_bias", "public", "fanout", "transposed",
                                     "underflow", "overflow", "scalar_bias", "groups", "other_activation"])
def test_skips_unsupported_or_unsafe_graphs_without_partial_edits(tmp_path, unsafe):
    model = network("Conv" if unsafe == "groups" else "Gemm")
    graph = model.graph
    if unsafe.startswith("shared") or unsafe == "fanout":
        value = {"shared_weight": "w1", "shared_bias": "bias", "fanout": "pre"}[unsafe]
        graph.node.append(helper.make_node("Identity", [value], ["unused"]))
    elif unsafe == "public":
        graph.output.append(helper.make_tensor_value_info("act", TensorProto.FLOAT, [1, 3]))
    elif unsafe == "transposed":
        graph.node[-1].attribute.append(helper.make_attribute("transA", 1))
    elif unsafe == "groups":
        graph.node[0].attribute.append(helper.make_attribute("group", 2))
    elif unsafe == "other_activation":
        graph.node[1].op_type = "Sigmoid"
    else:
        bias = np.array([16, 2, 8], np.float32)
        if unsafe == "underflow":
            bias[0] = np.nextafter(np.float32(0), np.float32(1))
        if unsafe == "overflow":
            bias[1] = np.finfo(np.float32).max
        if unsafe == "scalar_bias":
            bias = np.array([1], np.float32)
        graph.initializer[1].CopyFrom(numpy_helper.from_array(bias, name="bias"))
    before = model.SerializeToString()
    new, changes = equalize.balance_graph(model)
    assert not changes["pairs"] and new.SerializeToString() == model.SerializeToString() == before
    original, manifest, destination = fixture_paths(tmp_path, model)
    with pytest.raises(ValueError, match="未找到"):
        equalize.equalize(original, manifest, destination)
    assert not destination.exists()


def test_no_publication_after_a_single_different_output(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    original, manifest, output = fixture_paths(tmp_path, network())
    balance = equalize.balance_graph

    def corrupted(m):
        changed, report = balance(m)
        changed.graph.initializer[1].CopyFrom(numpy_helper.from_array(np.array([0.5, 16, 7], np.float32), name="bias"))
        return changed, report

    monkeypatch.setattr(equalize, "balance_graph", corrupted)
    with pytest.raises(ValueError, match="取消导出"):
        equalize.equalize(original, manifest, output)
    assert not output.exists()


def test_equalization_refuses_external_data_and_custom_domains():
    model = network()
    model.graph.node[0].domain = "custom"
    with pytest.raises(ValueError, match="自定义"):
        equalize.balance_graph(model)
    model = network()
    model.graph.initializer[0].data_location = TensorProto.EXTERNAL
    with pytest.raises(ValueError, match="内置权重"):
        equalize.balance_graph(model)


def test_missing_absorption_in_next_layer_blocks_sdk_before_ptq(tmp_path, monkeypatch, capsys):
    pytest.importorskip("onnxruntime")
    from rknn_bridge import assessment
    from rknn_bridge.recipe import write_json_new

    original = network()
    source, manifest, _ = fixture_paths(tmp_path, original)
    bad, _ = equalize.balance_graph(original)
    # Deliberately restore only the second Gemm weight. The first layer still
    # applies its new scale, so this catches the exact missing-absorption fault.
    original_w = next(t for t in original.graph.initializer if t.name == "w1")
    next(t for t in bad.graph.initializer if t.name == "w1").CopyFrom(original_w)
    onnx.save(bad, tmp_path / "broken.onnx")
    recipe = write_json_new(tmp_path / "bad.json", {
        "schema_version": 1, "model": "broken.onnx", "dataset": "val.txt",
        "target": "rk3588", "quant_mode": "ptq",
    })
    monkeypatch.setattr(assessment, "worker_result", lambda *a, **kw: pytest.fail("compiled bad weights"))
    output = tmp_path / "result.json"
    assert cli.main(["evaluate", str(recipe), "--validation", str(manifest), "--original-onnx", str(source),
                     "-o", str(output)]) == 1
    assert "浮点漂移" in capsys.readouterr().err
    assert not output.exists()


def test_floating_gate_is_absolute_and_uses_every_sample(tmp_path):
    pytest.importorskip("onnxruntime")
    from rknn_bridge.inspect_model import inspect_model

    model = network()
    path, _, _ = fixture_paths(tmp_path, model)
    changed, _ = equalize.balance_graph(model)
    proof = equalize.verify_outputs(model, changed, inspect_model(path)["inputs"],
                                    [[tmp_path / f"{i}.npy"] for i in (0, 1)])
    assert proof["limit"] == 1e-5 and proof["rows"] == 2
    assert proof["max_abs_error"] == 0 and proof["metrics"][0]["rmse"] == 0


def test_changed_equalized_weights_rejected_by_planner(tmp_path):
    from rknn_bridge.plan import make_plan
    path, manifest, _ = fixture_paths(tmp_path, network())
    dest = tmp_path / "balanced"
    equalize.equalize(path, manifest, dest)
    model = dest / "equalized.onnx"
    make_plan(model, "rk3588", [], manifest, mode="ptq")
    model.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="均衡模型"):
        make_plan(model, "rk3588", [], manifest, mode="ptq")
