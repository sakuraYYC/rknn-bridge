import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import onnx
import pytest
from ruamel.yaml import YAML

from rknn_bridge import worker


class WorkerTests(unittest.TestCase):
    def setUp(self):
        staging = tempfile.TemporaryDirectory()
        self.addCleanup(staging.cleanup)
        self.output = Path(staging.name) / "out.rknn"
        self.job = {
            "family": "toolkit2", "version": "2.3.2", "target": "rk3588",
            "model": "/models/input.onnx", "output": str(self.output),
            "inputs": [{"name": "image", "shape": [1, 16, 32, 3], "layout": "NHWC",
                        "specialized": False}],
            "dataset": None,
        }
        self.sdk = Mock()
        self.sdk.config.return_value = None
        self.sdk.load_onnx.return_value = self.sdk.build.return_value = 0
        def export(path):
            Path(path).write_bytes(b"model from mock SDK")
            return 0
        self.sdk.export_rknn.side_effect = export
        self.loader = patch.object(worker, "load_sdk", return_value=Mock(return_value=self.sdk))

    def run_job(self):
        with self.loader:
            worker.convert(self.job)

    def test_static_model_uses_sdk_input_discovery(self):
        self.run_job()
        self.sdk.config.assert_called_once_with(target_platform="rk3588")
        self.sdk.load_onnx.assert_called_once_with(model="/models/input.onnx")
        self.sdk.build.assert_called_once_with(do_quantization=False)
        self.sdk.release.assert_called_once_with()
        self.assertEqual(self.output.read_bytes(), b"model from mock SDK")

    def test_sdk_auto_hybrid_is_an_explicit_build_flag(self):
        self.job.update(quant_mode="auto-hybrid", dataset="/job/dataset.txt")
        self.run_job()
        self.sdk.build.assert_called_once_with(do_quantization=True, dataset="/job/dataset.txt", auto_hybrid=True)
        self.sdk.hybrid_quantization_step1.assert_not_called()

    def test_sdk_auto_hybrid_does_not_accept_manual_selection_or_legacy(self):
        self.job.update(quant_mode="auto-hybrid", dataset="/job/dataset.txt")
        for conflict in ({"family": "toolkit1"}, {"dataset": None}, {"hybrid_layers": ["x"]},
                         {"quantized_dtype": "w4a16"}):
            with self.loader, self.assertRaisesRegex(ValueError, "auto-hybrid"):
                worker.convert(dict(self.job, **conflict))
        self.sdk.build.assert_not_called()

    def test_quantized_specialization_keeps_full_shapes_in_graph_order(self):
        self.job.update(dataset="/job/dataset.txt", mean_values=[[0, 0, 0], [0]],
                        std_values=[[255, 255, 255], [1]])
        self.job["inputs"].append({"name": "vector", "shape": [1, 12], "specialized": True})
        self.run_job()
        self.sdk.load_onnx.assert_called_once_with(model="/models/input.onnx",
            inputs=["image", "vector"], input_size_list=[[1, 16, 32, 3], [1, 12]])
        self.sdk.config.assert_called_once_with(target_platform="rk3588",
            mean_values=[[0, 0, 0], [0]], std_values=[[255, 255, 255], [1]])
        self.sdk.build.assert_called_once_with(do_quantization=True, dataset="/job/dataset.txt")

    def test_legacy_static_target_is_list(self):
        self.job.update(family="toolkit1", version="1.7.5", target="rv1126")
        self.run_job()
        self.sdk.config.assert_called_once_with(target_platform=["rv1126"])
        self.sdk.load_onnx.assert_called_once_with(model="/models/input.onnx")

    def test_legacy_mmse_build_can_rewrite_private_manifest(self):
        manifest = self.output.parent / "user-dataset.txt"
        manifest.write_bytes(b"/job/samples/0.npy\n")
        self.job.update(family="toolkit1", version="1.7.5", target="rv1126",
                        dataset=str(manifest), quantized_algorithm="mmse")
        def build(do_quantization, dataset):
            assert do_quantization
            private = Path(dataset)
            assert private != manifest and private.read_bytes() == manifest.read_bytes()
            private.write_bytes(b"changed by SDK")
            return 0
        self.sdk.build.side_effect = build
        self.run_job()
        self.assertEqual(manifest.read_bytes(), b"/job/samples/0.npy\n")

    def test_legacy_rejects_specialization(self):
        self.job.update(family="toolkit1", version="1.7.5", target="rv1126")
        self.job["inputs"][0]["specialized"] = True
        with self.assertRaisesRegex(ValueError, "statically exported"):
            self.run_job()
        self.sdk.config.assert_not_called()

    def test_export_failure_preserves_existing_model_and_releases_sdk(self):
        self.output.write_bytes(b"previous build")
        self.sdk.export_rknn.side_effect = None
        self.sdk.export_rknn.return_value = -1
        with self.assertRaisesRegex(RuntimeError, "export_rknn returned -1"):
            self.run_job()
        self.sdk.release.assert_called_once_with()
        self.assertEqual(self.output.read_bytes(), b"previous build")

    def test_missing_export_is_a_failure(self):
        self.sdk.export_rknn.side_effect = None
        self.sdk.export_rknn.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "nonempty model"):
            self.run_job()
        self.assertFalse(self.output.exists())

    def test_version_mismatch_stops_before_import(self):
        with patch.object(worker, "installed_version", return_value="2.1.0"):
            with self.assertRaisesRegex(RuntimeError, "rknn-toolkit2==2.3.2"):
                worker.load_sdk("toolkit2", "2.3.2")

    def test_ambiguous_environment_is_rejected(self):
        with patch.object(worker, "installed_version", side_effect=["2.3.2", "1.7.5"]):
            with self.assertRaisesRegex(RuntimeError, "Both SDKs"):
                worker.load_sdk("toolkit2", "2.3.2")


@pytest.fixture(params=["toolkit1", "toolkit2"])
def hybrid_case(request, tmp_path, monkeypatch):
    legacy = request.param == "toolkit1"
    manifest = tmp_path / "samples.txt"
    manifest.write_bytes(b"/job/samples/0.npy\n")
    sdk = Mock()
    sdk.config.return_value = sdk.load_onnx.return_value = 0
    monkeypatch.setattr(worker, "load_sdk", lambda family, version: lambda **kwargs: sdk)
    field = "customized_quantize_layers" if legacy else "custom_quantize_layers"
    def step1(dataset):
        if legacy:
            assert Path(dataset) != manifest and Path(dataset).read_bytes() == manifest.read_bytes()
            Path(dataset).write_bytes(b"changed by SDK")
            ops = {"image": "input", "branch_a": "convolution", "branch_b": "relu", "output": "output"}
            names = {"@{}:out0".format(name): {} for name in ops}
            layers = {name: {"op": op, "outputs": ["out0"]} for name, op in ops.items()}
            Path("net.json").write_text(json.dumps({"Layers": layers}))
        else:
            nodes = [onnx.helper.make_node(op, ["image"], [out]) for op, out in
                     [("exDataConvert", "mapped"), ("Conv", "branch_a"), ("Relu", "branch_b")]]
            names = {node.output[0]: {"dtype": "int8"} for node in nodes}
            graph = onnx.helper.make_graph(nodes, "stage1", [], [])
            onnx.save(onnx.helper.make_model(graph), "net.model")
        Path("net.data").write_bytes(b"SDK intermediate")
        cfg = {field: {"SDK suggestion": "old value"}, "quantize_parameters": names}
        Path("net.quantization.cfg").write_text(json.dumps(cfg))
        return 0
    sdk.hybrid_quantization_step1.side_effect = step1

    written = {}
    def step2(**kwargs):
        with open(kwargs["model_quantization_cfg"], encoding="utf-8") as stream:
            written.update(YAML(typ="safe").load(stream)[field])
        if legacy:
            assert Path(kwargs["dataset"]) != manifest
            assert Path(kwargs["dataset"]).read_bytes() == b"changed by SDK"
            assert manifest.read_bytes() == b"/job/samples/0.npy\n"
        else:
            assert "dataset" not in kwargs
        return 0
    sdk.hybrid_quantization_step2.side_effect = step2
    def export(path):
        Path(path).write_bytes(b"hybrid artifact")
        return 0
    sdk.export_rknn.side_effect = export
    job = {"family": request.param, "target": "rv1126" if legacy else "rk3588",
           "inputs": [], "version": "1.7.5" if legacy else "2.5.0", "model": "/input/model.onnx",
           "output": str(tmp_path / "out"), "dataset": str(manifest),
           "quantized_dtype": "asymmetric_affine-u8" if legacy else "w8a8",
           "quantized_algorithm": "mmse"}
    if not legacy:
        job["quantized_method"] = "channel"
    return job, sdk, written


def test_hybrid_list_reports_sdk_names_without_compiling(hybrid_case):
    job, sdk, _ = hybrid_case
    worker.convert(dict(job, operation="hybrid-list"))
    report = json.loads(Path(job["output"]).read_text())
    assert report == {"layers": ["branch_a", "branch_b"],
                      "precision": "int16" if job["family"] == "toolkit1" else "float16"}
    sdk.hybrid_quantization_step2.assert_not_called()
    sdk.export_rknn.assert_not_called()


@pytest.mark.parametrize("key,selection", [("hybrid_layers", ["branch_a"]),
    ("quantize_layers", ["branch_b"]), ("hybrid_layers", ["branch_a*"]),
    ("quantize_layers", ["branch_b*"])])
def test_hybrid_writes_exact_override_not_sdk_suggestions(hybrid_case, key, selection):
    job, sdk, written = hybrid_case
    worker.convert(dict(job, **{key: selection}))
    legacy = job["family"] == "toolkit1"
    assert written == {"branch_a": "dynamic_fixed_point-i16" if legacy else "float16"}
    config = sdk.config.call_args.kwargs
    assert config["quantized_algorithm"] == "mmse"
    assert config["quantized_dtype"] == job["quantized_dtype"]
    assert config.get("quantized_method") == job.get("quantized_method")
    sdk.build.assert_not_called()
    assert sdk.release.call_count == 2
    assert Path(job["output"]).read_bytes() == b"hybrid artifact"


@pytest.mark.parametrize("selection", [{"hybrid_layers": []}, {"hybrid_layers": ["bad-name"]},
    {"hybrid_layers": ["branch_a", "branch_a"]}, {"quantize_layers": ["branch_a", "branch_b"]},
    {"quantize_layers": ["branch_b"], "hybrid_layers": ["branch_a"]}])
def test_invalid_layer_selection_never_falls_back_to_ptq(hybrid_case, selection):
    job, sdk, _ = hybrid_case
    with pytest.raises(ValueError):
        worker.convert(dict(job, **selection))
    sdk.build.assert_not_called()
    sdk.hybrid_quantization_step2.assert_not_called()
    assert not Path(job["output"]).exists()


def test_head_prefix_selection_is_sorted_and_merges_overlaps():
    candidates = ["neck", "head/p5", "head/p3", "head/p4", "head[0]/odd"]
    assert worker.resolve_layers(["head/*", "head/p3", "head[0]*"], candidates) == [
        "head/p3", "head/p4", "head/p5", "head[0]/odd"]


def test_exact_sdk_name_wins_even_with_metacharacters():
    names = ["head*", "head/box", "head?[]", "head*box*"]
    assert worker.resolve_layers(["head*", "head?[]", "head*box*"], names) == [
        "head*", "head*box*", "head?[]"]


@pytest.mark.parametrize("selector", ["*", "head**", "head*box", "*box", "head?", "missing*", ""])
def test_unmatched_or_ambiguous_wildcards_fail(selector):
    with pytest.raises(ValueError):
        worker.resolve_layers([selector], ["head/box"])


def test_tuning_reuses_calibration_but_replaces_the_full_override_set(hybrid_case, monkeypatch):
    from rknn_bridge import sdk_evaluate
    job, sdk, written = hybrid_case
    spec = {"groups": [], "limits": {"rmse": {"y": 0.1}}, "attempts": 4, "confirm": False}
    output = Path(job["output"]).with_suffix(".json")
    selection = []

    def evaluate(instance, trial):
        assert instance is sdk
        names = trial.get("hybrid_layers", [])
        if names:
            assert list(written) == names
        selection.append(names)
        value = 0.02 if len(names) == 2 else 0.3
        return {"samples": 1, "outputs": [{"name": "y", "rmse": value}]}

    def record_call(**kwargs):
        written.clear()
        with open(kwargs["model_quantization_cfg"], encoding="utf-8") as stream:
            written.update(YAML(typ="safe").load(stream)["custom_quantize_layers"])
        return 0

    sdk.build.return_value = 0
    sdk.hybrid_quantization_step2.side_effect = record_call
    monkeypatch.setattr(sdk_evaluate, "evaluate", evaluate)
    plan = dict(job, operation="tune", search=spec, output=str(output))
    if job["family"] == "toolkit1":
        with pytest.raises(ValueError, match="hardware"):
            worker.convert(plan)
        return
    worker.convert(plan)
    data = json.loads(output.read_bytes())
    assert selection == [[], ["branch_a"], ["branch_b"], ["branch_a", "branch_b"]]
    assert data["selected"] == "T03" and output.with_suffix(".rknn").read_bytes() == b"hybrid artifact"
    assert sdk.hybrid_quantization_step1.call_count == 1
    assert sdk.hybrid_quantization_step2.call_count == 3
    assert sdk.build.call_count == 1 and sdk.export_rknn.call_count == 4
    assert sdk.release.call_count == 5
