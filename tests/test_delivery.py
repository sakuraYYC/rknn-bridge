from contextlib import contextmanager
import json
from pathlib import Path
import shutil

import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest

from rknn_bridge import board, deployment, field, preprocessing, replay, scheduling, tuning
from rknn_bridge.fingerprints import file_digest
from rknn_bridge.json_input import read_json
from rknn_bridge.library import Library
from rknn_bridge.recipe import write_json_new


def build_experiment(tmp_path, monkeypatch, *, regression=False):
    src = tmp_path / "source"
    src.mkdir()
    output = tmp_path / "search"
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
    model = helper.make_model(helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "g", [x], [y]),
                              ir_version=7, opset_imports=[helper.make_opsetid("", 11)])
    onnx.save(model, src / "model.onnx")
    for i in range(6):
        np.save(src / f"{i}.npy", np.array([[i + 1., 8. - i]], np.float32))
    for i, name in enumerate(("cal", "val", "hold")):
        (src / f"{name}.txt").write_text(f"{2*i}.npy\n{2*i+1}.npy\n")
    write_json_new(src / "labels.json", {"schema_version": 1, "output": "y", "labels": {"4.npy": 0, "5.npy": 1}})
    recipe = write_json_new(src / "base.json", {"schema_version": 1, "model": "model.onnx",
                            "target": "rk3588", "quant_mode": "ptq", "dataset": "cal.txt"})

    def metrics(error):
        return {"samples": 2, "outputs": [{"name": "y", "worst_sample": 1, "mae": error, "rmse": error}]}

    def ports(name):
        return [{"index": 0, "layout": "UNDEFINED", "name": name, "shape": [1, 2], "dtype": "INT8",
                 "quantization": "AFFINE", "scale": 1 / 64, "zero_point": -21}]

    calls = []

    @contextmanager
    def worker(plan, samples, parent, filename, *, validation_dir):
        calls.append(plan["operation"])
        if plan["operation"] == "tune":
            assert not (validation_dir / "holdout.txt").exists()
            assert "class_output" not in plan
            data = {"selected": "T01", "groups": [{"name": "a", "layers": ["a"]},
                                                  {"name": "b", "layers": ["b"]}],
                    "trials": [{"id": f"T0{i}", "elapsed_ms": i, "bytes": 4, "groups": [0] if i else [],
                                "metrics": metrics(e), "rmse": {"y": e}} for i, e in enumerate([.3, .001])]}
        else:
            assert plan["class_output"] == "y"
            assert plan["compiler_ports"]
            predictions = {"reference": [0, 0], "observed": [1, 1] if regression else [0, 0], "classes": 2}
            data = dict(metrics(.001), holdout=dict(metrics(.001), predictions=predictions),
                        compiler_ports={"inputs": ports("x"), "outputs": ports("y")})
        f = write_json_new(tmp_path / filename, data)
        f.with_suffix(".rknn").write_bytes(b"RKNN")
        yield f

    monkeypatch.setattr(tuning, "worker_result", worker)
    study = tuning.tune(recipe, src / "val.txt", output, max_rmse=["y=.01"], holdout=src / "hold.txt",
                        holdout_labels=src / "labels.json", max_new_errors=0, budget=3)
    assert calls == ["tune", "trial"]
    return output, study


@pytest.fixture
def accepted(tmp_path, monkeypatch):
    root, study = build_experiment(tmp_path, monkeypatch)
    assert study["decision"]["status"] == "confirmed"
    compiler = read_json(root / "compiler.json")
    raw = {"kind": "runtime", "api": "fixture", "driver": "fixture", "schema_version": 1,
           "artifact_sha256": study["artifact_sha256"], **compiler["ports"]}
    timestamp = write_json_new(tmp_path / "runtime.json", raw)
    assert deployment.readback(root, timestamp)["passed"]
    return root


def test_gate_rejects_same_accuracy_and_never_promotes_holdout(tmp_path, monkeypatch):
    root, study = build_experiment(tmp_path, monkeypatch, regression=True)
    decision = study["decision"]
    assert decision["status"] == "rejected" and decision["recommended"] is None
    assert decision["recheck"]["holdout"][0]["metric"] == "new_errors"
    stats = read_json(root / "holdout.json")["classification"]
    assert stats["top1"]["candidate"] == stats["top1"]["reference"]
    assert stats["new_errors"]["samples"] == [1]
    for name in ("recommended.rknn", "recommended.json", "acceptance.json"):
        assert not (root / name).exists()


@pytest.mark.parametrize("change", ["artifact", "count", "scale", "zero_point", "dtype", "layout", "shape", "name"])
def test_any_device_mismatch_blocks_ship(accepted, change):
    root = accepted
    raw = read_json(root.parent / "runtime.json")
    if change == "artifact":
        raw["artifact_sha256"] = "0" * 64
    elif change == "count":
        raw["outputs"] = []
    else:
        raw["inputs"][0][change] = {"scale": .11, "zero_point": -20, "shape": [2, 1]}.get(change, "other")
    mismatch = write_json_new(root.parent / "wrong.json", raw)
    result = deployment.readback(root, mismatch)
    assert result["differences"] and not result["passed"]
    assert len(list((root / "readbacks").glob("*.json"))) == 2
    with pytest.raises(ValueError, match="回读"):
        deployment.ship(root, root.parent / "package", holdout=root.parent / "source/hold.txt")
    assert not (root.parent / "package").exists()


@pytest.mark.parametrize("file", ["acceptance.json", "study.json", "validation.json", "holdout.json",
                                   "recommended.json", "recommended.rknn", "readback.json", "field-block.json"])
def test_incomplete_receipt_fails_closed(accepted, file):
    if file in ("acceptance.json", "readback.json"):
        (accepted / file).unlink()
    else:
        (accepted / file).write_bytes(b"{}")
    target = accepted.parent / "pkg"
    with pytest.raises((ValueError, OSError)):
        deployment.ship(accepted, target, holdout=accepted.parent / "source/hold.txt")
    assert not target.exists()


def test_package_is_portable_and_schedule_rechecks_stamp(tmp_path, accepted):
    out = tmp_path / "fleet"
    paths = [out / n for n in ("first", "second")]
    for dst in paths:
        deployment.ship(accepted, dst, holdout=tmp_path / "source/hold.txt", samples=[1, 2])
        assert deployment.verify_package(dst)["selected"] == "T01"
    spec = scheduling.schedule(paths, [1, 2], [1., 1.5], out / "schedule.json", 2)
    jobs = read_json(spec)["jobs"]
    assert [j["order"] for j in jobs] == [0, 1]
    result = {"kind": "schedule_run", "schedule_sha256": file_digest(spec),
              "jobs": [dict(j, load_ms=.5, artifact_sha256=file_digest(out / j["package"] / "recommended.rknn"))
                       for j in jobs], "rounds": [
                  [{"queue_ms": .5, "run_ms": .5, "total_ms": 1, "timeout": False},
                   {"queue_ms": .25, "run_ms": 1.5, "total_ms": 1.75, "timeout": True}]] * 2}
    log = write_json_new(out / "schedule-run.json", result)
    summary = scheduling.summarize_schedule(spec, log)
    assert not summary["overlap"] and summary["timeouts"] == 2 and summary["jobs"][1]["timeout_rounds"] == [1, 2]
    result["rounds"][0][1]["timeout"] = False
    log.write_text(json.dumps(result))
    with pytest.raises(ValueError):
        scheduling.summarize_schedule(spec, log)
    lib = Library(out)
    keys = [i["id"] for i in lib.index() if i["verified"]]
    assert len(keys) == 2
    request = {"jobs": [{"id": key, "mask": 1, "budget_ms": 3} for key in keys], "rounds": 1}
    assert len(lib.schedule(request)["jobs"]) == 2
    (paths[0] / "stamp.json").unlink()
    with pytest.raises((ValueError, OSError)):
        lib.schedule(request)
    assert not lib.get(keys[0])["facts"]["delivery"]["verified"]
    for dst in [paths[1] / "s1-i0.bin", paths[1] / "holdout.json"]:
        dst.write_bytes(b"invalid")
        with pytest.raises(ValueError):
            deployment.verify_package(paths[1])


def test_schedule_pairs_recheck_each_run_and_control_for_budget(tmp_path, accepted, monkeypatch):
    import runpy
    import subprocess
    from rknn_bridge.cli import main
    from rknn_bridge.record_tools import ask_record

    fleet = tmp_path / "fleet"
    packages = [fleet / key for key in ("first", "second")]
    for path in packages:
        deployment.ship(accepted, path, holdout=tmp_path / "source/hold.txt")
    same = scheduling.schedule(packages, [1, 1], [1, 2], fleet / "same.json", rounds=2)
    disjoint = scheduling.schedule(packages, [1, 2], [1, 2], fleet / "schedule.json", rounds=2)
    seen = []

    def run(argv, *, check):
        _, action, path, output = argv
        assert action == "schedule" and check
        seen.append(Path(path))
        jobs = read_json(path)["jobs"]
        jobs = [dict(j, load_ms=len(seen), artifact_sha256=file_digest(fleet / j["package"] / "recommended.rknn"))
                for j in jobs]
        queue = 1.5 if jobs[1]["mask"] == 1 else .25
        rows = [[dict(sample=1, queue_ms=.5, run_ms=.5, total_ms=1, timeout=False),
                 dict(sample=1, queue_ms=queue, run_ms=1, total_ms=queue + 1, timeout=queue + 1 > 2)]] * 2
        write_json_new(output, dict(kind="schedule_run", schema_version=1, jobs=jobs, rounds=rows,
                                    schedule_sha256=file_digest(path)))

    collect = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "schedule_pairs.py"))["collect"]
    monkeypatch.setattr(subprocess, "run", run)
    runs = fleet / "pairs"
    runner = tmp_path / "runner"
    runner.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="even"):
        collect(runner, fleet, runs, 3)
    collect(runner, fleet, runs, 2)
    assert seen == [same, disjoint, disjoint, same]
    out = tmp_path / "stats.json"
    assert main(["compare-schedules", str(fleet), "-o", str(out)]) == 3
    comparison = read_json(out)
    assert comparison["timeouts"] == 4 and comparison["jobs"][0]["same"]["timeouts"] == 0
    job = comparison["jobs"][1]
    assert job["same"]["timeouts_by_pair"] == [2, 2]
    assert job["disjoint"]["p95_total_ms"] == 1.25 and job["disjoint"]["timeouts"] == 0
    lib = Library(fleet)
    selected = next(r["id"] for r in lib.index() if r["id"].startswith("local-") and "schedule_pairs" in r["tools"])
    answer = ask_record(lib.get(selected), "复测时同核和分核差多少？", "")
    assert "同核超时 4/4 次，分核超时 0/4 次" in answer["answer"]
    left = runs / "01-0.json"
    original = left.read_bytes()
    left.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="指纹"):
        scheduling.compare_schedules(fleet)
    forged = json.loads(original)
    forged["rounds"][1][1]["sample"] = 2
    left.write_text(json.dumps(forged))
    with pytest.raises(ValueError, match="样本"):
        scheduling.compare_schedules(fleet)
    left.write_bytes(original)
    idx = runs / "index.json"
    manifest = read_json(idx)
    manifest["runs"][0]["arm"] = 1
    idx.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="次序"):
        scheduling.compare_schedules(fleet)
    manifest["runs"][0]["arm"] = 0
    edited = read_json(same)
    edited["jobs"][0]["budget_ms"] = 3
    same.write_text(json.dumps(edited))
    manifest["plans"][0] = file_digest(same)
    idx.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="预算"):
        scheduling.compare_schedules(fleet)
    with pytest.raises(ValueError, match="core masks"):
        collect(runner, fleet, fleet / "more", 2)


def test_live_inputs_only_need_the_package_and_never_count_as_validation(tmp_path, accepted):
    package = tmp_path / "portable"
    deployment.ship(accepted, package, holdout=tmp_path / "source/hold.txt")
    assert not (package / "source.onnx").exists()
    with pytest.raises(ValueError, match="include-simulator"):
        replay.replay_package(package)
    fresh = tmp_path / "new.npy"
    np.save(fresh, np.array([[1., 1.25]], dtype=np.float32))
    (tmp_path / "source").rename(tmp_path / "unavailable")
    path = preprocessing.prepare_input(package, [fresh], tmp_path / "live")
    batch = read_json(path)
    assert batch["kind"] == "live_inputs" and batch["stamp_sha256"] == file_digest(package / "stamp.json")
    assert batch["samples"][0]["source_sha256"] == file_digest(fresh)
    assert (path.parent / "s1-i0.bin").read_bytes() == np.load(fresh).tobytes()
    with pytest.raises(ValueError):
        board.verify_replay(package, path, tmp_path / "unavailable/model.onnx")


def test_portable_simulator_rebuild_uses_only_packed_inputs(tmp_path, accepted, monkeypatch):
    package = tmp_path / "portable"
    deployment.ship(accepted, package, holdout=tmp_path / "source/hold.txt", samples=[2], include_simulator=True)
    ports = read_json(accepted / "compiler.json")["ports"]
    (tmp_path / "source").rename(tmp_path / "unavailable")

    @contextmanager
    def worker(plan, samples, parent, filename, *, validation_dir):
        assert Path(plan["model"]).parent == package
        assert all(row[0].parent == package for row in samples)
        assert plan["operation"] == "trial" and plan["class_output"] == "y"
        assert np.load(validation_dir / "s0-0.npy").tolist() == [[6., 3.]]
        result = {"samples": 1, "outputs": [{"name": "y", "rmse": .001}],
                  "predictions": {"reference": [0], "observed": [0]}, "compiler_ports": ports}
        path = write_json_new(validation_dir / "rebuilt.json", result)
        path.with_suffix(".rknn").write_bytes(b"recompiled")
        yield path

    monkeypatch.setattr(replay, "worker_result", worker)
    result = replay.replay_package(package)
    assert result["passed"] and result["samples"] == [2] and not result["full_holdout"]
    assert result["rebuilt_sha256"] != result["artifact_sha256"] and result["ran_packaged_binary"] is False
    (package / "cal-1-i0.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="哈希"):
        replay.replay_package(package)


def test_diagnostic_binary_readback_does_not_authorize_a_package(tmp_path, accepted, monkeypatch):
    ports = read_json(accepted / "compiler.json")["ports"]

    @contextmanager
    def worker(plan, samples, parent, filename, *, validation_dir):
        assert plan["operation"] == "evaluate" and plan["compiler_ports"] is True
        yield write_json_new(validation_dir / "ports.json", {"compiler_ports": ports})

    monkeypatch.setattr(replay, "worker_result", worker)
    args = [accepted / "recommended.json", tmp_path / "source/val.txt", tmp_path / "runtime.json"]
    artifact = tmp_path / "other.rknn"
    shutil.copyfile(accepted / "recommended.rknn", artifact)
    data = replay.audit_rknn(artifact, *args)
    assert data["diagnostic_only"] and data["passed"]
    artifact.write_bytes(b"different")
    failed = replay.audit_rknn(artifact, *args)
    assert not failed["passed"] and failed["differences"][0]["field"] == "artifact_sha256"
    assert not (tmp_path / "acceptance.json").exists()


def test_native_output_replay_against_whole_model(tmp_path, accepted):
    package = tmp_path / "shipped"
    deployment.ship(accepted, package, holdout=tmp_path / "source/hold.txt", samples=[2, 1])
    native = {"kind": "board_replay", "artifact_sha256": file_digest(package / "recommended.rknn"),
              "stamp_sha256": file_digest(package / "stamp.json"), "samples": [
                  {"sample": 2, "outputs": [{"values": [6., 3.], "elements": 2}]},
                  {"sample": 1, "outputs": [{"values": [5., 4.], "elements": 2}]}]}
    log = write_json_new(tmp_path / "run.json", native)
    actual = board.verify_replay(package, log, tmp_path / "source/model.onnx")
    assert actual["passed"] and actual["full_holdout"] and actual["outputs"]["y"]["rmse"] == 0.
    write_json_new(package / "board-check.json", actual)
    assert deployment.verify_package(package)["selected"] == "T01"
    native["samples"][0]["outputs"][0]["argmax"] = 1
    log.write_text(json.dumps(native))
    with pytest.raises(ValueError, match="argmax"):
        board.verify_replay(package, log, tmp_path / "source/model.onnx")
    native["samples"][0]["outputs"][0].pop("argmax")
    native["samples"].reverse()
    log.write_text(json.dumps(native))
    with pytest.raises(ValueError, match="顺序"):
        board.verify_replay(package, log, tmp_path / "source/model.onnx")


def test_board_veto_follows_receipt_and_cannot_be_overridden_by_output_name(tmp_path, accepted):
    from rknn_bridge import cli
    from rknn_bridge.record_tools import ask_record

    hold = tmp_path / "source/hold.txt"
    package, other = tmp_path / "shipped", tmp_path / "second"
    for directory in (package, other):
        deployment.ship(accepted, directory, holdout=hold, samples=[2, 1])
    native = {"kind": "board_replay", "artifact_sha256": file_digest(package / "recommended.rknn"),
              "stamp_sha256": file_digest(package / "stamp.json"), "samples": [
                  {"sample": 2, "outputs": [{"values": [6., 3.], "elements": 2}]},
                  {"sample": 1, "outputs": [{"values": [0., 9.], "elements": 2}]}]}
    log = write_json_new(tmp_path / "run.json", native)
    report = tmp_path / "elsewhere.json"
    reference = tmp_path / "source/model.onnx"
    different = tmp_path / "different"
    shutil.copytree(accepted, different)
    receipt = different / "acceptance.json"
    receipt.write_bytes(receipt.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="源实验"):
        board.check_device(package, log, reference, experiment=different, output=report)
    assert not board.board_blocked(package) and not board.board_blocked(different)
    assert cli.main(["board-check", str(package), str(log), "--reference", str(reference),
                     "--experiment", str(accepted), "-o", str(report)]) == 3
    failed = read_json(report)
    assert not failed["passed"] and failed["class_disagreements"] == failed["new_errors"] == [1]
    assert read_json(package / "board-block.json") == read_json(accepted / "board-block.json") == failed
    with pytest.raises(ValueError, match="板端复核"):
        deployment.verify_package(package)
    with pytest.raises(ValueError, match="板端复核"):
        deployment.ship(accepted, tmp_path / "again", holdout=hold)
    with pytest.raises(ValueError, match="板端复核"):
        scheduling.schedule([other, package], [1, 2], [1., 2.], tmp_path / "schedule.json", 5)
    with pytest.raises(ValueError, match="板端复核"):
        field.ingest(accepted, [])
    assert not (tmp_path / "again").exists() and not (tmp_path / "schedule.json").exists()
    lib = Library(tmp_path)
    rows = {r["title"]: r for r in lib.index()}
    assert not rows["shipped"]["verified"] and not rows["search"]["verified"]
    assert not rows["second"]["verified"]
    with pytest.raises(ValueError, match="板端复核"):
        lib.schedule({"rounds": 1, "jobs": [
            {"id": rows[name]["id"], "mask": mask, "budget_ms": 1.}
            for name, mask in (("second", 1), ("shipped", 2))]})
    question = "这次实验可交付吗？"
    record = lib.for_study(question, read_json(accepted / "study.json"))
    assert "禁止交付" in ask_record(record, question, "")["answer"]
    for changes in ({"passed": True}, {"samples": [2, True]}, {"new_errors": [3]}, {"classification": False}):
        (package / "board-block.json").write_text(json.dumps(dict(failed, **changes)))
        with pytest.raises(ValueError, match="板端复核"):
            deployment.verify_package(package)


def test_ingest_excludes_reencoded_or_reused_tensors(tmp_path, accepted, monkeypatch):
    src = tmp_path / "source"
    duplicate = tmp_path / "copy.npy"
    shutil.copyfile(src / "0.npy", duplicate)
    monkeypatch.setattr(field, "assess", lambda *a, **kw: pytest.fail("should not run"))
    for source in (duplicate, src / "2.npy", src / "5.npy"):
        with pytest.raises(ValueError, match="重复"):
            field.ingest(accepted, [source])
    assert not (accepted / "field-batches").exists()


def test_ingest_uses_frozen_winner_and_resumes_only_on_old_validation(tmp_path, accepted, monkeypatch):
    incoming = tmp_path / "new.npy"
    np.save(incoming, np.array([[145., 170.]], np.float32))
    new_labels = write_json_new(tmp_path / "labels.json", {"schema_version": 1, "output": "y",
                                                           "labels": {incoming.name: 1}})
    before = file_digest(accepted / "recommended.json")
    digest = read_json(accepted / "study.json")["splits"]["calibration"]["sha256"]
    builds = []

    def fake_assess(recipe, manifest, **kwargs):
        from rknn_bridge.classification import attach
        assert file_digest(recipe) == before
        assert len(manifest.read_text().splitlines()) == 1
        report = {"backend": "fixture", "model_sha256": file_digest(tmp_path / "source/model.onnx"),
                  "candidate": {"calibration_content_sha256": digest, "samples": 1,
                                "predictions": {"classes": 2, "reference": [1], "observed": [1]},
                                "outputs": [{"name": "y", "rmse": 1.}],
                                "validation_rows_matching_calibration_tensors": 0}}
        attach(report, "y", [1])
        return report

    @contextmanager
    def resume(plan, calibration, parent, filename, *, validation_dir):
        assert [Path(r[0]).name for r in calibration] == ["0.npy", "1.npy"]
        assert {tuple(np.load(f)[0]) for f in validation_dir.rglob("*.npy")} == {(3., 6.), (4., 5.)}
        builds.append(plan["hybrid_layers"])
        path = write_json_new(tmp_path / f"{len(builds)}-{filename}",
                              {"samples": 2, "outputs": [{"name": "y", "rmse": .004}]})
        path.with_suffix(".rknn").write_bytes(b"RKNN")
        yield path

    monkeypatch.setattr(field, "assess", fake_assess)
    monkeypatch.setattr(field, "worker_result", resume)
    batch = field.ingest(accepted, [incoming], labels=new_labels, budget=1)
    item = read_json(batch)
    assert not item["passed"] and item["distribution"]["shifted"][0]["sample"] == 1
    extra = read_json(batch.parent / "continuation.json")
    assert extra["used"] == extra["budget"] == 1
    assert extra["status"] == "needs_new_holdout" and extra["trials"][0]["parent"] == "T01"
    assert file_digest(accepted / "recommended.json") == before
    with pytest.raises(ValueError, match="重复"):
        field.ingest(accepted, [incoming], budget=0)
    assert builds == [["a", "b"]]
    np.save(incoming, np.array([[125., 165.]], np.float32))
    batch2 = field.ingest(accepted, [incoming], labels=new_labels, budget=2)
    more = read_json(batch2.parent / "continuation.json")
    assert more["prior_frontier"] == extra["frontier"]
    assert more["budget"] == 2 and more["used"] == 1  # No untested subsets remain.
    assert more["trials"][0]["id"] == "T03" and builds == [["a", "b"], ["b"]]
    study = deployment.accepted(accepted)[0]
    assert [r["id"] for r in field.recover_trials(accepted, study)] == ["T00", "T01", "T02", "T03"]
    assert file_digest(accepted / "recommended.json") == before
    history = batch2.parent / "continuation.json"
    for key, value in [("prior_sha256", "0" * 64), ("validation_sha256", "0" * 64),
                       ("prior_frontier", ["T99"]), ("frontier", ["T99"]), ("used", True)]:
        history.write_text(json.dumps(dict(more, **{key: value})))
        with pytest.raises(ValueError):
            field.recover_trials(accepted, study)
    forged = dict(more, trials=[dict(more["trials"][0], groups=[0, 1])])
    history.write_text(json.dumps(forged))
    with pytest.raises(ValueError, match="重复组合"):
        field.recover_trials(accepted, study)
    history.write_text(json.dumps(more))
    assert not any("recommended" in p.name for p in batch2.parent.iterdir())
    (accepted / "field-block.json").unlink()
    with pytest.raises(ValueError, match="回灌记录未通过"):
        deployment.ship(accepted, tmp_path / "attempt", holdout=tmp_path / "source/hold.txt")
    assert not (tmp_path / "attempt").exists()
    library = Library(accepted)
    key = next(r["id"] for r in library.index() if r["title"] == item["batch"])
    assert not library.get(key)["facts"]["ingest"]["passed"]
    batch.write_text(json.dumps(dict(item, reasons=[], passed=True)))
    with pytest.raises(ValueError, match="验收结论不一致"):
        library.get(key)
    with pytest.raises(ValueError):
        deployment.ship(accepted, tmp_path / "attempt", holdout=tmp_path / "source/hold.txt")
