"""No SDK, devices, web services or application data are needed for these tests."""

import hashlib
import json
import time
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from rknn_bridge.demo import make_model
from rknn_bridge.recipe import read_recipe
from rknn_bridge.studio import bundle, data, health, jobs, settings
from rknn_bridge.studio.files import atomic, local, state
from rknn_bridge.studio.workspace import Workspace

MEDIA = {
    "schema_version": 1,
    "kind": "image",
    "color": "RGB",
    "layout": "NCHW",
    "scale": 1,
    "mode": "letterbox",
    "pad": 114,
}
CONFIG = {"target": "rk3588", "mode": "ptq", "media": MEDIA, "holdout": 8, "validation": 8}


def imported(workspace, filename="model.onnx"):
    model = make_model(branched=True).SerializeToString()
    return workspace.create(filename, BytesIO(model), len(model))


def upload(workspace, pid, name, content):
    return workspace.upload(pid, name, BytesIO(content), len(content))


def tensor(array):
    io = BytesIO()
    np.save(io, array)
    return io.getvalue()


def picture(color, fmt="PNG"):
    io = BytesIO()
    Image.new("RGB", (32, 16), color).save(io, fmt)
    return io.getvalue()


def wait(space, job):
    end = time.monotonic() + 30
    while time.monotonic() < end:
        with space.lock:
            item = space.jobs.detail(job["id"])
        if item["status"] not in jobs.ACTIVE:
            return item
        time.sleep(0.04)
    pytest.fail("Studio worker did not finish")


@pytest.fixture
def workspace(tmp_path):
    with Workspace(tmp_path / "用户目录 with spaces") as space:
        yield space


def test_lease_and_archiving_are_reversible_and_require_fresh_revision(workspace):
    with pytest.raises(ValueError, match="占用"):
        Workspace(workspace.root)
    row = imported(workspace, "手写测试.onnx")
    pid = row["id"]
    assert row["nodes"] == 3 and row["ports"] == [1, 2]
    assert workspace.project(pid)["info"]["graph"]["histogram"][0] == {"op": "Conv", "count": 2}
    updated = workspace.edit(pid, {"action": "rename", "revision": 1, "name": "项目 A"})
    assert updated["revision"] == 2
    with pytest.raises(ValueError, match="刷新"):
        workspace.edit(pid, {"action": "archive", "revision": 1})
    workspace.edit(pid, {"action": "archive", "revision": 2})
    assert not workspace.catalog()["projects"]
    assert workspace.catalog()["archive"][0]["name"] == "项目 A"
    with pytest.raises(FileNotFoundError):
        workspace.project(pid)
    workspace.edit(pid, {"action": "restore", "revision": 3})
    assert workspace.project(pid)["model_sha256"] == row["model_sha256"]
    workspace.edit(pid, {"action": "archive", "revision": 4})
    with pytest.raises(ValueError, match="完整名称"):
        workspace.edit(pid, {"action": "purge", "revision": 5, "confirm": "wrong"})
    workspace.edit(pid, {"action": "purge", "revision": 5, "confirm": "项目 A"})
    assert not workspace.catalog()["archive"]


def test_import_is_atomic_and_filenames_are_not_paths(workspace):
    for name in ("../a.onnx", "a.exe", "x\nz.onnx", "bad\\file.onnx"):
        with pytest.raises(ValueError):
            imported(workspace, name)
    for raw in (b"", b"no model", b"\x00"):
        with pytest.raises(ValueError):
            workspace.create("bad.onnx", BytesIO(raw), len(raw))
    with pytest.raises(ValueError, match="完整"):
        workspace.create("short.onnx", BytesIO(b"x"), 4)
    assert not list(workspace.projects.iterdir())
    with pytest.raises(ValueError):
        workspace.project("../archive")
    with pytest.raises(ValueError):
        local(workspace.root, "sources/../x", exists=False)


def test_opaque_paths_reject_external_weights(workspace):
    import onnx

    m = make_model(branched=True)
    item = m.graph.initializer[0]
    item.data_location = onnx.TensorProto.EXTERNAL
    item.external_data.add(key="location", value="elsewhere.bin")
    raw = m.SerializeToString()
    with pytest.raises(ValueError, match="外部权重"):
        workspace.create("external.onnx", BytesIO(raw), len(raw))
    assert not workspace.catalog()["projects"]


@pytest.mark.parametrize(
    "name,content",
    [
        ("bad.jpg", b"garbage"),
        ("bad.wav", b"bad"),
        ("not.npy", b"oops"),
        ("data.bin", b"1"),
        ("empty.npy", tensor(np.array([]))),
        ("invalid.npy", tensor(np.array([np.nan]))),
        ("text.npy", tensor(np.array(["a"]))),
        ("object.npy", tensor(np.array([None], dtype=object))),
    ],
)
def test_invalid_sample_cannot_pollute_dataset(workspace, name, content):
    row = imported(workspace)
    with pytest.raises(ValueError):
        upload(workspace, row["id"], name, content)
    assert workspace.project(row["id"])["revision"] == 1
    assert not list((workspace.projects / row["id"] / "sources").iterdir())


def test_prepare_preview_and_tensor_disjointness(workspace):
    p = imported(workspace)
    pid = p["id"]
    a = upload(workspace, pid, "one.png", picture((255, 0, 8)))
    assert not upload(workspace, pid, "renamed.png", picture((255, 0, 8)))["added"]
    b = upload(workspace, pid, "same.bmp", picture((255, 0, 8), "BMP"))
    with pytest.raises(ValueError, match="统一"):
        upload(workspace, pid, "bad.npy", tensor(np.zeros(1)))
    base = workspace.projects / pid
    req = {
        "id": a["sample"]["id"],
        "revision": b["revision"],
        "shapes": {},
        "target": "rk3588",
        "media": dict(MEDIA, color="BGR", scale=1 / 255),
    }
    result = workspace.preview(pid, req)
    assert result["shape"] == [1, 3, 32, 32] and result["dtype"] == "float32"
    assert result["transform"]["padding_ltrb"] == [0, 8, 0, 8]
    assert [c["name"] for c in result["channels"]] == list("BGR")
    assert result["channels"][-1]["max"] == 1
    assert not list((base / "sets").iterdir()) and not workspace.jobs.view()
    p = workspace.project(pid)
    config, ports = settings.checked(p, "plan", dict(CONFIG, media=req["media"], validation=1, holdout=0))
    with pytest.raises(ValueError, match="重复输入"):
        data.prepare(base, p, config, ports, lambda *_: None)
    split = {"calibration": [a["sample"]["sha256"]], "validation": [b["sample"]["sha256"]], "holdout": []}
    locked, _ = settings.checked(p, "plan", {"mode": "ptq", "media": req["media"], "fixed": split})
    with pytest.raises(ValueError, match="固定清单"):
        data.prepare(base, p, locked, ports, lambda *_: None)
    assert not list((base / "sets").iterdir())
    upload(workspace, pid, "other.png", picture((9, 44, 12)))
    p = workspace.project(pid)
    dest, ds = data.prepare(base, p, config, ports, lambda *_: None)
    assert ds["duplicates"] == 1 and ds["unique"] == 2 and not ds["reused"]
    assert len(list(dest.glob("*.npy"))) == 2
    assert data.prepare(base, p, config, ports, lambda *_: None)[1]["reused"]
    (base / "sources" / (a["sample"]["id"] + ".png")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        data.prepare(base, p, config, ports, lambda *_: None)


def test_audio_and_tensor_previews_use_typed_inputs(workspace):
    audio = workspace.create(demo="audio")
    p = workspace.project(audio["id"])
    r = workspace.preview(
        p["id"],
        {"id": p["samples"][0]["id"], "revision": p["revision"], "shapes": {}, "target": "rk3588"},
    )
    assert r["shape"] == [1, 1, 50, 320] and len(r["envelope"]) == 280
    pid = imported(workspace)["id"]
    arr = np.asfortranarray(np.arange(3072, dtype=np.float32).reshape(1, 3, 32, 32))
    item = upload(workspace, pid, "fortran.npy", tensor(arr))
    r = workspace.preview(
        pid, {"id": item["sample"]["id"], "revision": item["revision"], "shapes": {}, "target": "rk3588"}
    )
    assert (
        r["min"] == 0 and r["max"] == 3071 and r["content"] == hashlib.sha256(arr.tobytes()).hexdigest()
    )
    workspace.edit(pid, {"action": "remove", "ids": [item["sample"]["id"]], "revision": item["revision"]})
    assert not workspace.project(pid)["samples"]


@pytest.mark.parametrize(
    "operation,change",
    [
        ("evaluate", {"target": "rk3399pro"}),
        ("tune", {"mode": "none"}),
        ("tune", {"holdout": 0}),
        ("tune", {"budget": 2}),
        ("tune", {"budget": 129}),
        ("evaluate", {"validation": 0}),
        ("tune", {"validation": 26, "holdout": 6}),
        ("plan", {"foo": 1}),
        ("convert", {"target": "invalid"}),
        ("plan", {"shapes": {"image": [2, 3, 32, 32]}}),
        ("plan", {"mean": [[1]]}),
        ("plan", {"std": [[1, -2, 3]]}),
        ("layers", {"mode": "ptq"}),
        ("convert", {"mode": "hybrid"}),
        ("convert", {"mode": "hybrid", "keep_layers": ["one"], "quantize_layers": ["two"]}),
        ("convert", {"seed": True}),
        ("convert", {"media": dict(MEDIA, scale=1.0e-80)}),
        ("convert", {"media": dict(MEDIA, scale=1 / 255), "std": [[255, 255, 255]]}),
        ("convert", {"media": None}),
        ("convert", {"dtype": "unsupported"}),
        ("convert", {"labels": {"output": "edges", "values": {}}}),
        ("convert", {"adapt": True}),
        ("evaluate", {"rmse": {"edges": float("nan")}}),
        ("tune", {"rmse": {}}),
        ("tune", {"rmse": {"fake": 0.1}}),
        ("tune", {"groups": ["x", "x"]}),
    ],
)
def test_invalid_controls_fail_before_worker(workspace, operation, change):
    # Shape and counts only. No need to materialize 32 images for every invalid request.
    item = imported(workspace)
    p = workspace.project(item["id"])
    p["samples"] = [{"kind": "image", "sha256": str(n)} for n in range(32)]
    config = dict(CONFIG)
    if operation == "tune":
        config["rmse"] = {"edges": 1}
    with pytest.raises(ValueError):
        settings.checked(p, operation, dict(config, **change))
    assert not workspace.jobs.view()


def test_api_layer_listing_allows_empty_selection_and_valid_hybrid(workspace):
    item = imported(workspace)
    p = workspace.project(item["id"])
    p["samples"] = [{"kind": "tensor"}]
    settings.checked(p, "layers", {"mode": "hybrid"})
    settings.checked(p, "convert", {"mode": "hybrid", "keep_layers": ["head/*"]})
    settings.checked(p, "convert", {"mode": "hybrid", "quantize_layers": ["conv"]})


def test_docker_probe_never_pulls_and_cli_gate_uses_local_image(monkeypatch, capsys):
    from rknn_bridge.cli import main

    monkeypatch.setattr(health.shutil, "which", lambda _: None)
    assert main(["doctor", "--json", "--require-sdk", "rk3588"]) == 3
    assert not json.loads(capsys.readouterr().out)["linux_engine"]
    monkeypatch.setattr(health.shutil, "which", lambda _: "docker")
    calls = []

    def fake_probe(*options):
        calls.append(options)
        if options[0] == "info":
            return "linux"
        return ("linux/amd64" if "toolkit2" in options[-1] else "linux/arm64") + " sha256:" + "1" * 64

    monkeypatch.setattr(health, "_probe", fake_probe)
    assert main(["doctor", "--require-sdk", "rk3588"]) == 0
    assert main(["doctor", "--require-sdk", "rk3399pro"]) == 3
    assert all(v[0] in ("info", "image") for v in calls)


def test_planning_bundle_is_portable_tamper_evident_and_repeatable(workspace, tmp_path):
    project = workspace.create(demo=True)
    pid = project["id"]
    request = {"revision": project["revision"], "action": "plan", "config": CONFIG}
    j = wait(workspace, workspace.submit(pid, request))
    assert j["verdict"] == "planned" and not j["binary_bytes"]
    out = tmp_path / "packed.zip"
    with workspace.download(j["id"]) as (task, result):
        with pytest.raises(ValueError, match="下载"):
            workspace.edit(pid, {"action": "archive", "revision": project["revision"]})
        with out.open("wb") as stream:
            bundle.build_bundle(task.parent.parent, task, result, stream)
        repeat = BytesIO()
        bundle.build_bundle(task.parent.parent, task, result, repeat)
        assert out.read_bytes() == repeat.getvalue()
    unpacked = tmp_path / "replay folder"
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    assert bundle.verify_bundle(out, digest.upper(), extract=unpacked)["extracted"]
    with pytest.raises(FileExistsError):
        bundle.verify_bundle(out, extract=unpacked)
    with pytest.raises(ValueError, match="整体"):
        bundle.verify_bundle(out, "0" * 64)
    plan, calibration = read_recipe(unpacked / "recipe.json")
    assert len(calibration) == 16 and plan["target"] == "rk3588"
    assert all(Path(item[0]).is_relative_to(unpacked) for item in calibration)
    assert "compiler.log" not in [p.name for p in unpacked.iterdir()]
    source = workspace.project(pid)["samples"][0]
    workspace.edit(pid, {"revision": project["revision"], "action": "remove", "ids": [source["id"]]})
    assert not workspace.jobs.detail(j["id"])["current_data"]
    # Source removal cannot change the historical evidence.
    with workspace.download(j["id"]) as (task, result):
        bundle.build_bundle(task.parent.parent, task, result, BytesIO())
        (task / "exports" / "recipe.json").write_text("changed", encoding="utf8")
        with pytest.raises(ValueError, match="SHA-256"):
            bundle.artifact_path(task, result, "recipe.json")
        bad = state(task, "job")
        bad["config"]["mode"] = "none"
        atomic(task / "job.json", bad)
        with pytest.raises(ValueError, match="参数"):
            workspace.jobs.detail(j["id"])


def test_bundle_rejects_bad_zip_unsafe_names_and_misleading_manifest(tmp_path):
    path = tmp_path / "data.zip"
    path.write_bytes(b"not a zip")
    with pytest.raises(ValueError):
        bundle.verify_bundle(path)
    files = {
        "model.onnx": b"example",
        "recipe.json": b'{"schema_version":1,"target":"rk3588","model":"model.onnx"}',
        "settings.json": b"{}",
        "plan.json": b"{}",
    }

    def write(changes, verdict="planned", corrupt=False):
        values = {**files, **changes}
        items = {n: {"bytes": len(v), "sha256": hashlib.sha256(v).hexdigest()} for n, v in values.items()}
        entry = {
            "schema_version": 1,
            "kind": bundle.KIND,
            "files": items,
            "model_sha256": items["model.onnx"]["sha256"],
            "operation": "plan",
            "verdict": verdict,
        }
        with ZipFile(path, "w") as z:
            for name, value in values.items():
                z.writestr(name, value)
            if corrupt:
                items["settings.json"]["sha256"] = "a" * 64
            z.writestr("bundle.json", json.dumps(entry))
        with pytest.raises(ValueError):
            bundle.verify_bundle(path, extract=tmp_path / "new")
        assert not (tmp_path / "new").exists()

    write({"../escape": b"test"})
    write({"candidate.rknn": b"unverified"})
    write({"recipe.json": files["recipe.json"].replace(b"model.onnx", b"../../other.onnx")})
    write({"data/calibration.txt": b"../unsafe.npy\n"})
    write({}, verdict="confirmed")
    write({}, corrupt=True)


def test_cache_revalidates_every_tensor_and_historical_index(workspace):
    row = workspace.create(demo=True)
    p = workspace.project(row["id"])
    config, ports = settings.checked(p, "plan", CONFIG)
    root = workspace.projects / p["id"]
    folder, ds = data.prepare(root, p, config, ports, lambda *_: None)
    current = next(folder.glob("*.npy"))
    current.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        data.checked_set(root, ds["key"], ds["sha256"])
    with pytest.raises(ValueError, match="SHA-256"):
        data.prepare(root, p, config, ports, lambda *_: None)


def test_cache_pins_manifest_before_the_first_completed_job(workspace):
    p = workspace.project(workspace.create(demo=True)["id"])
    config, ports = settings.checked(p, "plan", CONFIG)
    root = workspace.projects / p["id"]
    folder, first = data.prepare(root, p, config, ports, lambda *_: None)
    manifest = folder / "dataset.json"
    descriptor = json.loads(manifest.read_bytes())
    descriptor["summary"]["max"] = 1000000
    atomic(manifest, descriptor)
    with pytest.raises(ValueError, match="SHA-256"):
        data.prepare(root, p, config, ports, lambda *_: None)
    # Even if a manifest was regenerated, a split cannot reuse another split's tensors.
    names = (folder / "validation.txt").read_bytes()
    (folder / "holdout.txt").write_bytes(names)
    descriptor["files"]["holdout.txt"] = hashlib.sha256(names).hexdigest()
    atomic(manifest, descriptor)
    with pytest.raises(ValueError, match="重复"):
        data.checked_set(root, first["key"], hashlib.sha256(manifest.read_bytes()).hexdigest())


def test_unreadable_project_does_not_break_the_catalog(workspace):
    one = imported(workspace, "valid.onnx")
    bad = imported(workspace, "bad.onnx")
    root = workspace.projects / bad["id"]
    atomic(root / "project.json", dict(state(root), changed="invalid"))
    view = workspace.catalog()
    assert [r["id"] for r in view["projects"]] == [one["id"]]
    assert view["unreadable"] == 1


def test_compiler_stream_is_bounded_and_redacted_before_publication(tmp_path):
    project = tmp_path / "project"
    output = tmp_path / "compiler.log"
    seen = []
    raw = f"\033[33m{project} layer name\033[0m".encode()
    jobs._tail(BytesIO(raw + b"x" * 300000 + raw), output, project, seen.append)
    last = output.read_text(encoding="utf8")
    assert seen and len(last) == 32000 and len(seen[0]) <= 12000
    assert all(str(project) not in s and "\033" not in s and "[工作区]" in s for s in (seen[0], last))


def test_queue_deduplicates_and_cancels_without_starting_extra_work(workspace, monkeypatch):
    import threading

    started, release = threading.Event(), threading.Event()
    ran = []

    def mock_run(task, item):
        ran.append(item["id"])
        started.set()
        release.wait(8)
        return 2

    monkeypatch.setattr(workspace.jobs, "_run", mock_run)
    p = imported(workspace)
    body = {"action": "plan", "config": {}, "revision": p["revision"]}
    first = workspace.submit(p["id"], body)
    assert started.wait(5)
    try:
        with pytest.raises(ValueError, match="相同配置"):
            workspace.submit(p["id"], body)
        second = workspace.submit(p["id"], dict(body, config={"target": "rk3568"}))
        with pytest.raises(ValueError, match="待处理"):
            workspace.edit(p["id"], {"action": "archive", "revision": 1})
        with workspace.lock:
            assert workspace.jobs.cancel(second["id"])["status"] == "cancelled"
            assert workspace.jobs.cancel(first["id"])["status"] == "cancelling"
    finally:
        release.set()
    assert wait(workspace, first)["status"] == "cancelled"
    assert ran == [first["id"]]


def test_restart_does_not_replay_budget_or_expose_partial_artifacts(tmp_path):
    with Workspace(tmp_path) as space:
        item = imported(space)
        folder = space.projects / item["id"] / "jobs" / ("f" * 24)
        folder.mkdir()
        status = {
            "schema_version": 1,
            "id": folder.name,
            "project": item["id"],
            "status": "running",
            "target": "rk3588",
            "created": 100,
            "action": "plan",
        }
        atomic(folder / "status.json", status)
        broken = folder.with_name("1" * 24)
        broken.mkdir()
        atomic(broken / "status.json", {"id": broken.name, "schema_version": 1, "project": item["id"]})
    with Workspace(tmp_path) as restored:
        catalog = restored.catalog()
        assert catalog["unreadable"] == 1
        assert [v["status"] for v in catalog["jobs"]] == ["interrupted"]
        with pytest.raises(ValueError, match="没有可用结果"):
            restored.jobs.result(folder.name)
        assert not restored.jobs.active()


def test_preflight_reuses_verified_tensors_and_never_uses_compiler_budget(workspace, monkeypatch):
    from rknn_bridge.studio import readiness

    p = workspace.create(demo=True)
    request = dict(revision=p["revision"], action="tune", config=dict(CONFIG, rmse={"edges": 4}))
    monkeypatch.setattr(readiness, "diagnose", lambda: {
        "images": {"toolkit2": {"ready": False, "detail": "no image"}}, "onnxruntime": True
    })
    report = workspace.preflight(p["id"], request)
    assert not report["ready"] and report["compilations"] == 0
    assert [v["key"] for v in report["checks"] if not v["ok"]] == ["runtime"]
    assert report["dataset"]["splits"]["calibration"]["count"] == 16
    assert report["dataset"]["unique"] == 32 and not report["dataset"]["reused"]
    assert "holdout" not in report["quality"]
    assert str(workspace.root) not in json.dumps(report)
    assert not workspace.jobs.view() and not workspace.preparing and not any(workspace.pins.values())
    second = workspace.preflight(p["id"], dict(request, action="plan", config=CONFIG))
    assert second["ready"] and second["dataset"]["reused"]
    assert second["dataset"]["sha256"] == report["dataset"]["sha256"]
    job = workspace.submit(p["id"], dict(request, action="plan", config=CONFIG))
    result = wait(workspace, job)
    assert result["status"] == "finished"
    assert result["result"]["dataset"]["sha256"] == report["dataset"]["sha256"]
    assert result["config_sha256"] == second["config_sha256"]


def test_preflight_catches_equal_tensors_and_no_cross_group_reuse(workspace):
    p = imported(workspace)
    pid = p["id"]
    first = upload(workspace, pid, "red.png", picture("red"))
    second = upload(workspace, pid, "red.bmp", picture("red", "BMP"))
    body = dict(revision=second["revision"], action="plan", config=dict(CONFIG, holdout=0, validation=1))
    report = workspace.preflight(pid, body)
    assert not report["ready"] and report["checks"][-1]["key"] == "data"
    assert "重复输入" in report["checks"][-1]["detail"]
    blue = upload(workspace, pid, "blue.png", picture("blue"))
    with pytest.raises(ValueError, match="刷新"):
        workspace.preflight(pid, body)
    body.update(revision=blue["revision"])
    fixed = {
        "calibration": [first["sample"]["sha256"]],
        "validation": [second["sample"]["sha256"]],
        "holdout": [],
    }
    failed = workspace.preflight(pid, dict(body, config={"media": MEDIA, "mode": "ptq", "fixed": fixed}))
    assert not failed["ready"] and "固定清单" in failed["checks"][-1]["detail"]
    passed = workspace.preflight(pid, body)
    assert passed["ready"] and passed["dataset"]["duplicates"] == 1
    dup = passed["quality"]["duplicates"][0]
    assert {dup["id"], dup["same_as"]} == {first["sample"]["id"], second["sample"]["id"]}


def test_preflight_reports_range_gaps_and_isolates_holdout(workspace):
    p = imported(workspace)
    pid = p["id"]
    rows = [upload(workspace, pid, name + ".png", picture(name)) for name in ("black", "white", "red")]
    ids = [r["sample"]["sha256"] for r in rows]
    fixed = {"calibration": [ids[0]], "validation": [ids[1]], "holdout": [ids[2]]}
    config = dict(mode="ptq", media=dict(MEDIA, mode="stretch"), fixed=fixed)
    report = workspace.preflight(pid, dict(revision=rows[-1]["revision"], action="plan", config=config))
    assert report["ready"], report["checks"]
    quality = report["quality"]
    assert quality["calibration"]["constant"] == 1
    assert quality["validation_outside"] == {"count": 1, "examples": [rows[1]["sample"]["id"]]}
    assert rows[2]["sample"]["id"] not in json.dumps(quality)
    assert rows[2]["sample"]["name"] not in json.dumps(report)


def test_failed_preflight_releases_the_pin(workspace):
    project = imported(workspace)
    pid = project["id"]
    request = dict(revision=project["revision"], action="plan", config={"mode": "ptq"})
    first = workspace.preflight(pid, request)
    assert not first["ready"] and first["checks"][0]["key"] == "config"
    (workspace.projects / pid / "model.onnx").write_bytes(b"changed")
    broken = workspace.preflight(pid, dict(request, config={}))
    assert not broken["ready"] and broken["checks"][-1]["key"] == "model"
    assert not workspace.preparing and not any(workspace.pins.values())
