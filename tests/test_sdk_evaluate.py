import math
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rknn_bridge.sdk_evaluate import OutputErrors, evaluate, reference_input, simulator_order, top_two


def test_ranking_preserves_original_scores_and_first_index_ties():
    values = np.array([[0., 4., 4.]])
    assert top_two(values) == [1, 4., 2, 4.]
    assert values.tolist() == [[0., 4., 4.]]
    assert top_two([-5., -1., -2.]) == [1, -1., 2, -2.]
    for invalid in ([0], [1., np.nan], [0., -np.inf]):
        with pytest.raises(ValueError):
            top_two(invalid)


def test_metrics_use_all_elements_and_earliest_worst_row():
    acc = OutputErrors("prediction")
    acc.add([0, 2], [1, 1], 1)
    acc.add([3], [4], 2)
    result = acc.report()
    assert result["elements"] == 3 and result["worst_sample"] == 1
    assert result["mae"] == result["rmse"] == result["worst_sample_mae"] == result["max_abs"] == 1
    assert result["cosine"] == pytest.approx(14 / math.sqrt(13 * 18))


@pytest.mark.parametrize("values,cosine", [(([0], [0]), 1), (([0, 0], [1, 1]), 0), (([1], [-5]), -1)])
def test_cosine_zero_and_signed_cases(values, cosine):
    acc = OutputErrors("x")
    acc.add(*values, sample=1)
    assert acc.report()["cosine"] == cosine


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_finite_errors_do_not_become_zero_or_overflow_when_squared(scale):
    acc = OutputErrors("scores")
    acc.add([scale], [-scale], 1)
    acc.add([2 * scale], [-2 * scale], 2)
    result = acc.report()
    # Normalize the assertions too: a default absolute tolerance would allow
    # zero to pass the tiny-value RMSE regression.
    assert result["rmse"] / scale == pytest.approx(math.sqrt(10))
    assert result["mae"] / scale == pytest.approx(3)
    assert result["cosine"] == pytest.approx(-1)
    assert result["worst_sample"] == 2
    assert result["worst_sample_mae"] / scale == pytest.approx(4)


def test_cosine_preserves_direction_across_different_output_magnitudes():
    acc = OutputErrors("scores")
    acc.add([1e-200, -1e-200], [1e200, -1e200], 1)
    assert acc.report()["cosine"] == pytest.approx(1)


def test_error_scale_updates_within_one_sample():
    ref = np.full(65537, 1e-200)
    ref[-1] *= 4
    acc = OutputErrors("scores")
    acc.add(ref, np.zeros_like(ref), 1)
    result = acc.report()
    assert result["rmse"] / 1e-200 == pytest.approx(math.sqrt((65536 + 16) / ref.size))
    assert result["worst_sample_mae"] / 1e-200 == pytest.approx((65536 + 4) / ref.size)


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_peak_squared_error_scales_across_rows_and_chunk_boundaries(scale):
    acc = OutputErrors("x")
    ref = np.zeros(65537, dtype=np.float64)
    first = ref.copy()
    first[:4] = scale
    acc.add(ref, first, 1)
    second = ref.copy()
    second[0], second[-1] = scale, 2.5 * scale
    acc.add(ref, second, 2)
    acc.add(ref, second, 3)
    result = acc.report()
    assert result["worst_sample"] == 1  # Largest MAE differs from largest squared error.
    assert result["squared_error_peak"]["sample"] == 2
    assert result["squared_error_peak"]["share"] == pytest.approx(7.25 / 18.5)


def test_perfect_agreement_has_zero_squared_error_share():
    acc = OutputErrors("x")
    acc.add([0, 0], [0, 0], 1)
    acc.add([1, 2], [1, 2], 2)
    assert acc.report()["squared_error_peak"] == {"sample": 1, "share": 0.0}


@pytest.mark.parametrize("values", [([np.inf], [2.]), ([0.5], [1]), ([100], [[100]]), ([], []),
                                    ([np.uint64(2 ** 53 + 1)], [0])])
def test_metrics_reject_incomparable_outputs(values):
    with pytest.raises(ValueError):
        OutputErrors("x").add(*values, sample=3)


def test_per_channel_preprocessing_matches_rounded_sdk_metadata():
    raw = np.array([[[[0.71]], [[0.89]], [[0.17]]]], dtype=np.float32)
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    info = {"name": "x", "layout": "NCHW", "dtype": "float32", "shape": list(raw.shape)}
    attrs = dict(mean=np.float32(mean).tolist(), std=np.float32(std).tolist(),
                 layout_ori="nchw", shape=list(raw.shape))
    expected = (raw.ravel() - mean) / std
    np.testing.assert_allclose(reference_input(raw, info, attrs, mean, std).ravel(), expected)
    with pytest.raises(ValueError, match="axis"):
        reference_input(raw, dict(info, layout="unknown"), attrs, mean, std)
    with pytest.raises(ValueError, match="differs"):
        reference_input(raw, info, dict(attrs, mean=[0, 0, 0]), mean, std)
    with pytest.raises(ValueError, match="expects"):
        reference_input(raw.astype("float16"), info, attrs, mean, std)


def test_simulator_metadata_disagreement_aborts_even_if_shapes_could_match():
    sim = SimpleNamespace(ir=SimpleNamespace(outputs=["first", "second"]))
    attrs = {"first": {"idx": 1, "is_output": True}, "second": {"idx": 0, "is_output": True}}
    with pytest.raises(ValueError, match="exact ONNX name"):
        simulator_order(sim, attrs, ["first", "second"], True)


def test_maps_each_input_and_output_by_verified_name(tmp_path, monkeypatch):
    in_names, out_names = ["a", "b"], ["one", "two"]
    session = Mock()
    session.get_inputs.return_value = [SimpleNamespace(name=n) for n in in_names]
    session.get_outputs.return_value = [SimpleNamespace(name=n) for n in out_names]
    session.run.side_effect = lambda names, raw: [raw["a"], raw["b"]]
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=lambda *a, **kw: session))
    sdk = Mock()
    sdk.init_runtime.return_value = 0
    sim = sdk.rknn_base.simulator
    sim.ir.inputs = ["b", "a"]
    sim.ir.outputs = ["two", "one"]
    attrs = {}
    for is_output, names in [(False, sim.ir.inputs), (True, sim.ir.outputs)]:
        for i, name in enumerate(names):
            attrs[name] = {"idx": i, "is_output": is_output, "shape": [1], "mean": [0], "std": [1]}
    sim.inputs_meta = {"attrs": attrs}
    sdk.inference.side_effect = lambda inputs, data_format: inputs
    for i, name in enumerate(in_names):
        np.save(tmp_path / (name + ".npy"), np.array([i + 1.25], dtype="float32"))
    # Real host mount paths are portable /validation/... and contain no spaces.
    monkeypatch.chdir(tmp_path)
    manifest = tmp_path / "list"
    manifest.write_text("a.npy b.npy\na.npy b.npy\n", encoding="utf-8")
    job = {"family": "toolkit2", "model": "test.onnx", "validation_dataset": str(manifest),
           "inputs": [{"name": n, "dtype": "float32", "shape": [1]} for n in in_names],
           "outputs": [{"name": n} for n in out_names]}
    report = evaluate(sdk, job)
    assert report["samples"] == 2
    assert [r["name"] for r in report["outputs"]] == out_names
    assert all(r["elements"] == 2 and r["mae"] == 0 for r in report["outputs"])


def test_top1_resets_indices_for_separate_blind_recheck(tmp_path, monkeypatch):
    session = Mock()
    session.get_inputs.return_value = [SimpleNamespace(name="image")]
    session.get_outputs.return_value = [SimpleNamespace(name="class")]
    session.run.side_effect = lambda names, raw: [raw["image"]]
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=lambda *a, **kw: session))
    sdk = Mock()
    sdk.init_runtime.return_value = 0
    sim = sdk.rknn_base.simulator
    sim.ir.inputs, sim.ir.outputs = ["image"], ["class"]
    sim.inputs_meta = {"attrs": {
        "image": {"idx": 0, "is_output": False, "shape": [1, 2], "mean": [0], "std": [1]},
        "class": {"idx": 0, "is_output": True}}}
    sdk.inference.side_effect = lambda inputs, data_format: [inputs[0][:, ::-1]]
    monkeypatch.chdir(tmp_path)
    np.save("a.npy", np.array([[0, 1]], dtype=np.float32))
    np.save("b.npy", np.array([[2, 0]], dtype=np.float32))
    (tmp_path / "select").write_text("a.npy\nb.npy\n")
    (tmp_path / "confirm").write_text("b.npy\n")
    job = {"family": "toolkit2", "model": "test.onnx", "validation_dataset": "select",
           "holdout_dataset": "confirm", "class_output": "class",
           "inputs": [{"name": "image", "dtype": "float32", "shape": [1, 2]}], "outputs": [{"name": "class"}]}
    report = evaluate(sdk, job)
    assert report["predictions"] == {"classes": 2, "reference": [1, 0], "observed": [0, 1]}
    assert report["holdout"]["predictions"]["observed"] == [1]
    assert report["outputs"][0]["worst_sample"] == 2
    assert report["holdout"]["outputs"][0]["worst_sample"] == 1
    sdk.init_runtime.assert_called_once()
