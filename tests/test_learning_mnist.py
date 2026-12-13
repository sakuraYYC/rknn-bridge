"""Checks for the optional labelled transfer experiment. No MNIST archive or SDK needed."""

from copy import deepcopy

import numpy as np
import onnxruntime as ort
import pytest

from examples import learning_mnist as experiment
from rknn_bridge.fingerprints import file_digest
from rknn_bridge.json_input import canonical_digest, read_json
from rknn_bridge.learning import benchmark
from rknn_bridge.recipe import write_json_new


def test_split_excludes_original_audit_and_duplicates_without_using_test_labels(tmp_path, monkeypatch):
    # This small fixture contains no y_test. A byte-identical duplicate can have another row id.
    x = np.arange(60000, dtype="int32")[:, None]
    order = np.random.default_rng(2026).permutation(len(x))
    x[order[644]] = x[order[1]]
    x[order[645]] = x[order[642]]
    path = tmp_path / "toy.npz"
    np.savez(path, x_train=x, y_train=x[:, 0] % 10, x_test=x[order[640:642]])
    with pytest.raises(ValueError, match="Keras"):
        experiment.split(path)
    monkeypatch.setattr(experiment, "DATASET", file_digest(path))
    _, _, ids = experiment.split(path)
    assert ids.shape == (72, 800)
    assert len(np.unique(x[ids])) == ids.size
    assert not set(ids.flatten()) & set(order[:642])
    assert order[644] not in ids and order[645] not in ids
    assert np.array_equal(ids, experiment.split(path)[2])
    for part, seeds in experiment.PARTITIONS.items():
        specs = [experiment.layout(s) for s in seeds]
        assert all(d["partition"] == part for d in specs)
        for family in experiment.FAMILIES:
            family_specs = [d for d in specs if d["family"] == family]
            assert len(family_specs) * 3 == len(seeds)
            assert 2 * sum(d["scale"] == 1 for d in family_specs) == len(family_specs)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_classifier_matches_unscaled_ridge_solution(seed):
    rng = np.random.default_rng(12)
    images = rng.integers(0, 256, (80, 28, 28), dtype=np.uint8)
    labels = rng.integers(0, 10, 80)
    model = experiment.classifier(seed, images[:-1], labels[:-1])
    data = images.reshape(len(images), -1) / 255.0
    weights = np.random.default_rng(56007 + seed)

    def layer(x):
        w = weights.standard_normal((128, x.shape[1])) / np.sqrt(x.shape[1])
        return np.maximum(x @ w.T, 0)

    h = layer(data)
    if seed % 3 == 1:
        h = layer(h)
    elif seed % 3 == 2:
        h += layer(data)
    coef = np.linalg.solve(h[:-1].T @ h[:-1] + np.eye(128) * 0.1, h[:-1].T @ np.eye(10)[labels[:-1]])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(
        model.SerializeToString(), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    y = session.run(None, {"image": images[-1].astype("float32")[None, None] / 255})[0]
    assert y.shape == (1, 10)
    np.testing.assert_allclose(y[0], h[-1] @ coef, rtol=1e-5, atol=1e-5)


def test_pixel_mutation_invalidates_a_replay(tmp_path):
    x = np.arange(96, dtype=np.uint8).reshape(-1, 1, 1)
    args = tmp_path, "blind", np.arange(96), x, x[:, 0, 0] % 10
    experiment.save_inputs(*args)
    first = experiment._source(tmp_path, "blind")
    np.save(tmp_path / "blind-00003.npy", np.ones((1, 1, 1, 1), np.float32))
    assert experiment._source(tmp_path, "blind") != first
    with pytest.raises(ValueError, match="pixels"):
        experiment.save_inputs(*args)
    (tmp_path / "blind.txt").write_text("../bad.npy\n")
    with pytest.raises(ValueError, match="manifest"):
        experiment._source(tmp_path, "blind")


def test_labelled_counts_preserve_regressions_even_when_accuracy_is_unchanged():
    counts = experiment._counts([0, 1, 2, 3], [0, 1, 2, 4], [0, 2, 2, 4], [1, 1, 2, 4])
    assert counts["sensitivity_correct"] == counts["guided_correct"] == 2
    assert counts["sensitivity_new"] == counts["guided_new"] == 1
    assert counts["gained"] == counts["lost"] == 1 and counts["disagreements"] == 2
    with pytest.raises(ValueError):
        experiment._counts([0, 1], [0, 1], [0, 1], [0])
    with pytest.raises(ValueError):
        experiment._counts([1], [10], [0], [1])
    trial = {"rmse": {"sensitivity": 0.8, "guided": 0.9}, "counts": counts}
    row = {
        "budget": 5,
        "advice": "used",
        "blind": {"first": trial, "minimum": trial},
        "validation": {"sensitivity": {"pair": [0, 1], "hit": 0}, "guided": {"pair": [1, 2], "hit": 1}},
    }
    summary = experiment.aggregate([row])
    assert summary["hits"]["guided"] == 1 and summary["first"]["error"]["higher"] == 1
    wrong = deepcopy(row)
    wrong["blind"]["first"]["counts"]["lost"] = 0
    with pytest.raises(ValueError, match="class counts"):
        experiment.aggregate([wrong])
    with pytest.raises(ValueError, match="planned"):
        experiment.summary([])


def test_public_learning_update_and_inference_are_separate_evidence(tmp_path):
    update = experiment.verify_update()
    assert update["overall"]["passed"] and not update["passed"]
    assert update["fresh"]["first_pair"]["hits"] == {
        "base": 5,
        "sensitivity": 2,
        "candidate": 7,
        "previous": 4,
    }
    assert (
        update["fresh"]["metrics"]["candidate"]["balanced_accuracy"]
        < update["fresh"]["metrics"]["previous"]["balanced_accuracy"]
    )
    saved = read_json(experiment.PUBLIC_RECORD)
    assert canonical_digest(saved) == "d32e2fe6b6f0118149f00dc08b08e325dcfb0bc0caeebc6f80e0c7b67a79eb47"
    assert saved["adapter_sha256"] == benchmark.replay()["rounds"][0]["adapter_sha256"]
    outcomes = experiment.verify()
    assert outcomes["all"]["budget_each"] == 108
    assert outcomes["all"]["hits"] == {"sensitivity": 6, "guided": 7}
    counts = outcomes["all"]["first"]["counts"]
    assert (counts["float_correct"], counts["sensitivity_correct"], counts["guided_correct"]) == (
        1287,
        1278,
        1280,
    )
    assert counts["samples"] == 1728 and counts["sensitivity_new"] == 21 and counts["guided_new"] == 22
    assert (
        outcomes["regular"]["first"]["mean_rmse"]["guided"]
        < outcomes["regular"]["first"]["mean_rmse"]["sensitivity"]
    )
    assert (
        outcomes["stress"]["first"]["mean_rmse"]["guided"]
        > outcomes["stress"]["first"]["mean_rmse"]["sensitivity"]
    )
    saved["summary"]["all"]["hits"]["guided"] += 1
    out = tmp_path / "altered.json"
    write_json_new(out, saved)
    with pytest.raises(ValueError, match="totals"):
        experiment.verify(out)
    saved["rows"][0]["validation"]["guided"]["hit"] = 1
    with pytest.raises(ValueError, match="benefit"):
        experiment.summary(saved["rows"])
    with pytest.raises(ValueError, match="training records"):
        experiment.verify_update(out)


def test_no_post_hoc_choices_after_revealing_blind_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "run_design", lambda dataset, root: None)
    monkeypatch.setattr(experiment.Store, "current", lambda db: ("a" * 24, "fake.gguf", "b" * 64))
    folder = tmp_path / "digit-54"
    folder.mkdir()
    (folder / "blind.txt").touch()
    with pytest.raises(ValueError, match="post-hoc"):
        experiment.rank(tmp_path / "toy.npz", tmp_path, tmp_path / "empty")
