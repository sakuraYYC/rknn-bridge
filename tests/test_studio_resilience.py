"""Faults in a single run must not block the project list, exit or next import."""

import os
from io import BytesIO

import pytest
from PIL import Image

from rknn_bridge.learning.store import Store
from rknn_bridge.studio import workspace
from rknn_bridge.studio.files import atomic, native_path, state
from rknn_bridge.studio.recipe_book import recipes
from rknn_bridge.studio.workspace import Workspace


def test_import_rolls_back_only_the_new_file(tmp_path, monkeypatch):
    with Workspace(tmp_path) as app:
        project = app.create(demo=True)
        folder = app.projects / project["id"]
        before = set((folder / "sources").iterdir())
        payload = BytesIO()
        Image.new("RGB", (5, 8)).save(payload, "PNG")

        def no_space(*_):
            raise OSError("full disk")

        monkeypatch.setattr(workspace, "atomic", no_space)
        with pytest.raises(OSError, match="full disk"):
            app.upload(
                project["id"],
                "extra.png",
                BytesIO(payload.getvalue()),
                len(payload.getvalue()),
            )
        assert set((folder / "sources").iterdir()) == before
        assert state(folder)["revision"] == project["revision"]


def test_one_corrupt_project_and_bad_parent_do_not_break_catalog(tmp_path):
    with Workspace(tmp_path) as app:
        project = app.create(demo=True)
        damaged = app.create(demo=True)
        atomic(app.projects / damaged["id"] / "project.json", [])
        job = app.projects / project["id"] / "jobs" / ("a" * 24)
        job.mkdir()
        atomic(
            job / "status.json",
            {
                "schema_version": 1,
                "id": job.name,
                "project": project["id"],
                "action": "plan",
                "target": "rk3588",
                "created": 1,
                "verdict": "field_rejected",
                "status": "finished",
                "parent": [],
            },
        )
    with Workspace(tmp_path) as app:
        view = app.catalog()
        assert view["unreadable"] == 2
        assert view["jobs"] == []
        assert [p["id"] for p in view["projects"]] == [project["id"]]
        app.edit(project["id"], {"action": "archive", "revision": project["revision"]})
        assert app.catalog()["unreadable"] == 1
        app.edit(
            project["id"], {"action": "restore", "revision": project["revision"] + 1}
        )
        assert app.catalog()["unreadable"] == 2


def test_malformed_progress_and_removed_active_run_can_close(tmp_path):
    with Workspace(tmp_path) as app:
        pid = app.create(demo=True)["id"]
        job = app.projects / pid / "jobs" / ("a" * 24)
        job.mkdir()
        current = {
            "project": pid,
            "status": "running",
            "created": 1,
            "id": job.name,
            "note": "working",
        }
        app.jobs.index[job.name] = current
        for progress in [[], None, {"phase": {}, "note": "bad"}]:
            atomic(job / "progress.json", progress)
            assert app.catalog()["jobs"][0]["note"] == "working"
        (job / "progress.json").unlink()
        job.rmdir()
        assert app.catalog()["jobs"][0]["note"] == "working"
    assert not app.jobs.thread.is_alive()
    with Workspace(tmp_path) as reopened:
        assert not reopened.catalog()["jobs"]


def test_log_tail_preserves_multibyte_content_and_handles_invalid_utf8(tmp_path):
    with Workspace(tmp_path) as app:
        pid = app.create(demo=True)["id"]
        job = app.projects / pid / "jobs" / ("a" * 24)
        job.mkdir()
        app.jobs.index[job.name] = {"project": pid, "status": "failed", "id": job.name}
        log = job / "compiler.log"
        log.write_bytes(("🧪" * 100000).encode() + b"\xffok")
        assert app.jobs.tail(job.name) == "🧪" * 11997 + "�ok"


def test_learning_receipts_support_deep_paths(tmp_path):
    base = tmp_path / ("study-" + "x" * 60) / "bank"
    db = Store(base)
    assert native_path(db.root) == db.root
    path = (
        db.root
        / "bases"
        / ("a" * 24)
        / "runs"
        / ("b" * 24)
        / ("paired-" + "0" * 64 + ".json")
    )
    try:
        path.parent.mkdir(parents=True)
        atomic(path, {"example": True})
        assert path.is_file()
    finally:
        path.unlink(missing_ok=True)
        if os.name == "nt":
            for folder in path.parents:
                if folder == db.root:
                    break
                folder.rmdir()


def test_book_survives_restart_retains_splits_and_refuses_changed_data(tmp_path):
    with Workspace(tmp_path) as app:
        p = app.create(demo=True)
        pid = p["id"]
        ids = [s["sha256"] for s in app.project(pid)["samples"]]
        split = {"calibration": ids[:20], "validation": ids[20:26], "holdout": ids[26:]}
        config = {
            "mode": "ptq",
            "media": {
                "schema_version": 1,
                "kind": "image",
                "layout": "NCHW",
                "color": "RGB",
                "mode": "letterbox",
                "pad": 114,
                "scale": 1,
            },
            "fixed": split,
            "rmse": {"edges": 7},
            "budget": 4,
        }
        request = {
            "op": "save",
            "revision": p["revision"],
            "book": 0,
            "name": "生产",
            "action": "tune",
            "config": config,
        }
        meta = recipes(app, pid, request)
        assert meta["revision"] == 1
        row = meta["entries"][0]
        assert "config" not in row and row["fixed"] and row["compatible"]
        with pytest.raises(ValueError, match="列表"):
            recipes(app, pid, request)
        with pytest.raises(ValueError, match="相同"):
            recipes(app, pid, dict(request, book=1))
        assert not app.jobs.active()
    with Workspace(tmp_path) as app:
        load = {"op": "load", "id": row["id"], "revision": p["revision"], "book": 1}
        assert recipes(app, pid, load)["config"]["fixed"] == split
        change = app.edit(
            pid, {"revision": p["revision"], "action": "rename", "name": "新名称"}
        )
        with pytest.raises(ValueError, match="其他窗口"):
            recipes(app, pid, load)
        assert recipes(app, pid)["entries"][0]["compatible"]
        changed = app.edit(
            pid,
            {
                "revision": change["revision"],
                "action": "remove",
                "ids": [app.project(pid)["samples"][0]["id"]],
            },
        )
        assert not recipes(app, pid)["entries"][0]["compatible"]
        with pytest.raises(ValueError, match="已变化"):
            recipes(app, pid, dict(load, revision=changed["revision"]))
        delete = dict(load, revision=changed["revision"], op="delete")
        with pytest.raises(ValueError, match="不一致"):
            recipes(app, pid, delete)
        assert not recipes(app, pid, dict(delete, confirm=row["config_sha256"]))[
            "entries"
        ]


def test_recipe_book_never_overwrites_corrupt_or_invalid_input(tmp_path):
    with Workspace(tmp_path) as app:
        p = app.create(demo=True)
        pid = p["id"]
        request = {
            "revision": p["revision"],
            "op": "save",
            "action": "plan",
            "book": 0,
            "name": "正常",
            "config": {},
        }
        path = app.projects / pid / "recipes.json"
        for changes in [
            {"name": "../name"},
            {"config": {"target": "fake"}},
            {"config": {"unknown": 1}},
        ]:
            with pytest.raises(ValueError):
                recipes(app, pid, dict(request, **changes))
        assert not path.exists()
        recipes(app, pid, request)
        path.write_bytes(path.read_bytes().replace(b"rk3588", b"rk3568"))
        previous = path.read_bytes()
        with pytest.raises(ValueError, match="损坏"):
            recipes(app, pid, dict(request, book=1))
        assert path.read_bytes() == previous
        assert len(app.catalog()["projects"]) == 1


@pytest.mark.parametrize("stage", ["move", "metadata"])
def test_archive_failure_does_not_lose_project_or_consume_revision(
    tmp_path, monkeypatch, stage
):
    with Workspace(tmp_path) as app:
        p = app.create(demo=True)
        folder = app.projects / p["id"]
        original = (folder / "project.json").read_bytes()

        def blocked(*_):
            raise PermissionError("blocked")

        with monkeypatch.context() as patch:
            patch.setattr(
                workspace, "_publish" if stage == "move" else "atomic", blocked
            )
            with pytest.raises(PermissionError, match="blocked"):
                app.edit(p["id"], {"action": "archive", "revision": p["revision"]})
        assert (folder / "project.json").read_bytes() == original
        assert not (app.archive / p["id"]).exists()
        archived = app.edit(p["id"], {"action": "archive", "revision": p["revision"]})
        assert archived["revision"] == p["revision"] + 1
