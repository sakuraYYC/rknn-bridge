import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from rknn_bridge import cli, tuning
from rknn_bridge.dataset import create_dataset
from rknn_bridge.demo import create_tune_demo
from rknn_bridge.fingerprints import file_digest
from rknn_bridge.recipe import read_recipe


@pytest.fixture
def exp(tmp_path):
    return create_tune_demo(tmp_path / "demo")


def args(exp):
    return exp / "ptq.json", exp / "splits/validation.txt", exp / "out"


def _metrics(value):
    return {"samples": 8, "outputs": [
        {"name": name, "mae": v, "rmse": v, "worst_sample": 1}
        for name, v in (("luma/result", value), ("edges", 1.0))]}


@pytest.fixture
def jobs(monkeypatch, tmp_path):
    requests = []
    options = {"selection": 0.04, "holdout": 0.03, "duplicate": False}

    @contextmanager
    def worker(plan, samples, parent, filename, *, validation_dir):
        requests.append(plan)
        path = tmp_path / filename
        assert len(samples) == 16
        if plan["operation"] == "tune":
            assert len(list(validation_dir.rglob("*.npy"))) == 8
            assert not (validation_dir / "holdout.txt").exists()
            value = options["selection"]
            record = {"selected": "T01" if value <= 0.05 else None,
                      "groups": [{"name": "luma/*", "layers": ["luma/a", "luma/b"]}],
                      "trials": [{"id": f"T{i:02d}", "elapsed_ms": 20, "bytes": 4, "groups": [0] if i else [],
                                  "metrics": _metrics(v), "rmse": {"luma/result": v, "edges": 1.0}}
                                 for i, v in enumerate([0.3, value])]}
            if options["duplicate"]:
                record["trials"][1]["metrics"]["outputs"][0]["rmse"] = 0.06
        else:
            assert plan["operation"] == "trial" and plan["hybrid_layers"] == ["luma/a", "luma/b"]
            assert (validation_dir / "holdout.txt").is_file()
            assert len(list(validation_dir.rglob("*.npy"))) == 16
            record = dict(_metrics(0.03), holdout=_metrics(options["holdout"]))
        path.write_text(json.dumps(record))
        path.with_suffix(".rknn").write_bytes(b"RKNN")
        yield path

    monkeypatch.setattr(tuning, "worker_result", worker)
    return requests, options


@pytest.mark.parametrize("outcome", ["confirmed", "no_match", "rejected"])
def test_search_budget_and_blind_confirmation(exp, jobs, outcome):
    requests, options = jobs
    if outcome == "no_match":
        options["selection"] = 0.4
    if outcome == "rejected":
        options["holdout"] = 0.4
    result = tuning.tune(*args(exp), max_rmse=["luma/result=0.05"], budget=3,
                         holdout=exp / "splits/holdout.txt")
    output = exp / "out"
    assert result["decision"]["status"] == outcome
    assert requests[0]["search"]["attempts"] == 2
    assert len(requests) == (1 if outcome == "no_match" else 2)
    for name in ("recommended.rknn", "recommended.json"):
        assert (output / name).exists() == (outcome == "confirmed")
    assert (output / "holdout.json").exists() == (outcome != "no_match")
    assert (output / "validation.json").is_file()
    assert "demo" not in (output / "study.json").read_text()
    if outcome == "confirmed":
        assert file_digest(output / "recommended.rknn") == result["artifact_sha256"]
        assert read_recipe(output / "recommended.json")[0]["hybrid_layers"] == ["luma/a", "luma/b"]
        assert cli.main(["check-report", str(output / "holdout.json"), "--require-disjoint"]) == 0
        gate = ["review-study", str(output / "study.json"), "--require-confirmed",
                "--verify-model", str(output / "recommended.rknn")]
        assert cli.main(gate) == 0
        (output / "recommended.rknn").write_bytes(b"XKNN")
        assert cli.main(gate) == 3
    with pytest.raises(FileExistsError):
        tuning.tune(*args(exp), max_rmse=["luma/result=0.05"])


def test_selection_only_and_relocated_exact_recipe(exp, jobs):
    cfg, val, output = args(exp)
    assert cli.main(["tune", str(cfg), "--validation", str(val), "--budget", "2",
                     "--max-rmse", "luma/result=0.05", "-o", str(output)]) == 0
    assert json.loads((output / "study.json").read_bytes())["decision"]["status"] == "validation_only"
    assert cli.main(["review-study", str(output / "study.json"), "--require-confirmed"]) == 3
    moved = shutil.copytree(exp, exp.with_name("moved"))
    assert Path(read_recipe(moved / "out/T01.json")[0]["model"]).parent == moved


def test_untrustworthy_result_leaves_no_partial_directory(exp, jobs):
    jobs[1]["duplicate"] = True
    with pytest.raises(RuntimeError, match="误差不一致"):
        tuning.tune(*args(exp), max_rmse=["luma/result=0.05"])
    assert not (exp / "out").exists() and not list(exp.glob(".rknn-*"))


@pytest.mark.parametrize("change", [{"max_rmse": ["x=1"]}, {"max_bytes": 0}, {"budget": 2},
                                     {"max_fp16_groups": -2}, {"budget": True}, {"groups": [""]},
                                     {"strategy": "random"}])
def test_preflight_stops_invalid_experiments(exp, monkeypatch, change):
    sdk = Mock()
    monkeypatch.setattr(tuning, "worker_result", sdk)
    options = dict(max_rmse=["edges=1"], holdout=exp / "splits/holdout.txt")
    with pytest.raises(ValueError):
        tuning.tune(*args(exp), **{**options, **change})
    sdk.assert_not_called()


def test_tensor_overlap_between_png_and_npy_is_rejected_before_sdk(exp, monkeypatch):
    sdk = Mock()
    monkeypatch.setattr(tuning, "worker_result", sdk)
    path = exp / "splits" / (exp / "splits/dataset.txt").read_text().splitlines()[0]
    with Image.open(path) as image:
        array = np.array(image, dtype=np.float32).transpose(2, 0, 1)[None]
    np.save(exp / "copy.npy", array)
    (exp / "leak.txt").write_text("copy.npy\n")
    with pytest.raises(ValueError, match="相同输入张量"):
        tuning.tune(*args(exp), holdout=exp / "leak.txt", max_rmse=["edges=1"])
    sdk.assert_not_called()


def test_three_way_split_deduplicates_pixels_across_encodings(tmp_path):
    source = tmp_path / "photos"
    source.mkdir()
    for i in range(4):
        im = Image.new("RGB", (3, 4), (i, 0, 0))
        im.save(source / f"{i}.bmp")
        im.save(source / f"{i}.png")
    manifest = create_dataset(source, tmp_path / "images", dedup="pixels", validation_count=1, holdout_count=2)
    rows = [p.read_text().splitlines() for p in [manifest, manifest.with_name("validation.txt"),
                                                 manifest.with_name("holdout.txt")]]
    assert list(map(len, rows)) == [1, 1, 2]
    colors = set()
    for row in rows:
        for file in row:
            with Image.open(manifest.parent / file) as image:
                colors.add(image.getpixel((0, 0)))
    assert len(colors) == 4
    with pytest.raises(ValueError, match="至少一张"):
        create_dataset(source, tmp_path / "too-few", dedup="pixels", validation_count=2, holdout_count=2)
