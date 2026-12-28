"""Real workspace data, integrity failures, isolated restore and CLI exit codes."""

import hashlib
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest

from rknn_bridge.studio import snapshots
from rknn_bridge.studio.files import atomic, native_path, state
from rknn_bridge.studio.integrity import audit
from rknn_bridge.studio.recipe_book import recipes
from rknn_bridge.studio.workspace import Workspace


@pytest.fixture
def example(tmp_path):
    root = tmp_path / "本机 工作区"
    with Workspace(root) as app:
        p = app.create(demo=True)
        recipes(
            app,
            p["id"],
            {
                "revision": p["revision"],
                "name": "可复核版本",
                "book": 0,
                "op": "save",
                "action": "plan",
                "config": {},
            },
        )
        app.edit(p["id"], {"action": "archive", "revision": p["revision"]})
        live = app.create(demo=True)
        for source in ("device-sync", "learning", "backups", "recovered", "settings"):
            extra = app.root / source
            extra.mkdir()
            (extra / "private.json").write_text("excluded marker", encoding="utf8")
        (app.projects / live["id"] / ".writing-interrupted").write_text(
            "excluded marker"
        )
    return native_path(root)


def test_roundtrip_atomic_archive_and_no_credential_export(example, tmp_path):
    before = audit(example)
    assert before["ok"] and before["counts"]["samples"] == 64
    file = tmp_path / "备份.zip"
    summary = snapshots.backup(example, file)
    assert b"excluded marker" not in file.read_bytes()
    assert summary["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
    assert summary == snapshots.verify(file, summary["sha256"].upper())
    target = tmp_path / "独立副本"
    restored = snapshots.verify(file, summary["sha256"], restore=target)
    assert restored["counts"] == before["counts"]
    assert {p.name for p in target.iterdir()} == {"projects", "archive"}
    with Workspace(target) as app:
        view = app.catalog()
        assert not view["unreadable"] and len(view["projects"]) == 1
        p = view["archive"][0]
        app.edit(p["id"], {"action": "restore", "revision": p["revision"]})
        assert recipes(app, p["id"])["entries"][0]["compatible"]
    assert audit(example) == before
    with pytest.raises(FileExistsError):
        snapshots.backup(example, file)
    with pytest.raises(FileExistsError):
        snapshots.verify(file, restore=target)
    with pytest.raises(ValueError, match="SHA-256"):
        snapshots.verify(file, "0" * 64, restore=tmp_path / "unverified")
    assert not (tmp_path / "unverified").exists()


def test_orphan_and_corruption_are_named_without_exposing_user_data(example, tmp_path):
    folder = next((example / "projects").iterdir())
    row = state(folder)["samples"][0]
    (folder / "sources" / (row["id"] + row["suffix"])).write_bytes(b"bad")
    (folder / "model.onnx").unlink()
    atomic(folder / "recipes.json", {"private-label": "must stay local"})
    report = audit(example)
    assert not report["ok"] and report["problems"] == {
        "sample": 1,
        "model": 1,
        "recipe": 1,
    }
    assert all(item["project"] == folder.name for item in report["examples"])
    assert report["examples"][0]["record"] == row["id"]
    assert "must stay local" not in json.dumps(report)
    out = tmp_path / "untrusted.zip"
    with pytest.raises(ValueError, match="检查"):
        snapshots.backup(example, out)
    assert not out.exists()


def test_changed_while_saving_and_mid_write_errors_publish_nothing(
    example, tmp_path, monkeypatch
):
    target = tmp_path / "a.zip"
    calls = 0

    def mutate():
        nonlocal calls
        calls += 1
        if calls == 2:
            next((example / "archive").iterdir()).joinpath("new.json").write_bytes(
                b"new"
            )

    with pytest.raises(ValueError, match="变化"):
        snapshots.backup(example, target, mutate)
    assert not target.exists()

    def fail(*_):
        raise OSError("out of space")

    monkeypatch.setattr(snapshots, "_copy", fail)
    with pytest.raises(OSError, match="out of space"):
        snapshots.backup(example, target)
    assert not target.exists() and not list(tmp_path.glob(".snapshot-*"))


def test_empty_workspace_and_empty_destination_are_distinct(tmp_path):
    with Workspace(tmp_path / "new") as app:
        file = tmp_path / "empty.zip"
        assert snapshots.backup(app.root, file)["files"] == 0
        with pytest.raises(ValueError, match="分区"):
            snapshots.backup(app.root, app.projects / "archive.zip")
    taken = tmp_path / "existing"
    taken.mkdir()
    with pytest.raises(FileExistsError):
        snapshots.verify(file, restore=taken)
    assert taken.is_dir() and not list(taken.iterdir())
    target = tmp_path / "copy"
    snapshots.verify(file, restore=target)
    assert {x.name for x in target.iterdir()} == {"archive", "projects"}


def _change(source, destination, edit):
    with ZipFile(source) as src, ZipFile(destination, "w") as out:
        doc = json.loads(src.read(snapshots.MANIFEST))
        edit(doc)
        for name in src.namelist()[:-1]:
            out.writestr(name, src.read(name))
        out.writestr(snapshots.MANIFEST, json.dumps(doc))


@pytest.mark.parametrize(
    "bad",
    [
        "../x",
        "C:/x",
        "/home/file",
        "a\\b",
        "a/b",
        "NUL.txt",
        "Lpt1",
        "file. ",
        "AUX",
        "archive.zip:meta",
        ".studio-lock",
        "hidden\x00value",
        "bad\nname",
        "conin$",
        "COM².bin",
    ],
)
def test_member_path_must_be_inside_a_portable_record(bad):
    with pytest.raises(ValueError):
        snapshots._path("projects/" + "a" * 24 + "/" + bad if "/" not in bad else bad)


@pytest.mark.parametrize(
    "op",
    [
        "path",
        "scope",
        "digest",
        "case",
        "missing",
        "length",
        "duplicate",
        "link",
        "deflate",
    ],
)
def test_archive_fails_closed_without_committing_any_files(tmp_path, example, op):
    source = tmp_path / "good.zip"
    altered = tmp_path / "bad.zip"
    out = tmp_path / "copy"
    snapshots.backup(example, source)

    def edit(doc):
        entries = doc["entries"]
        row = next(item for item in entries if item[1] > 0)
        if op == "path":
            row[0] = "projects/../../private"
        elif op == "scope":
            entries[0][0] = "device-sync/" + "a" * 24
        elif op == "case":
            entries.append([row[0].upper(), -1, ""])
        elif op == "digest":
            row[2] = "a" * 64
        elif op == "missing":
            entries.pop()
        elif op == "length":
            row[1] = snapshots.MAX_VOLUME + 1

    _change(source, altered, edit)
    if op in ("duplicate", "link", "deflate"):
        with warnings.catch_warnings(), ZipFile(altered, "a") as z:
            warnings.filterwarnings("ignore", message="Duplicate name")
            member = ZipInfo(snapshots.MANIFEST)
            if op == "link":
                member.external_attr = 0o120777 << 16
            if op == "deflate":
                member.compress_type = ZIP_DEFLATED
            z.writestr(member, z.read(snapshots.MANIFEST))
    with pytest.raises(ValueError):
        snapshots.verify(altered, restore=out)
    assert not out.exists() and not (tmp_path / "private").exists()
    assert not list(tmp_path.glob(".rknn-stage-*"))


def test_reference_to_external_file_is_refused(example, tmp_path):
    secret = tmp_path / "external"
    secret.write_bytes(b"excluded")
    link = next((example / "projects").iterdir()) / "outside"
    try:
        os.link(secret, link)
    except OSError:
        pytest.skip("filesystem does not support hard links")
    with pytest.raises(ValueError, match="链接"):
        snapshots.backup(example, tmp_path / "unsafe.zip")
    assert secret.read_bytes() == b"excluded"


def test_workspace_cli_does_not_steal_lease_or_mutate_crash_status(example, tmp_path):
    def command(*args):
        return subprocess.run(
            [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                "-m",
                "rknn_bridge",
                "workspace",
                *args,
            ],
            cwd=Path(__file__).resolve().parents[1],
            check=False,
            capture_output=True,
            timeout=45,
        )

    args = ("check", "--workspace", str(example))
    with Workspace(example):
        held = command(*args)
        assert held.returncode == 1 and "占用" in held.stderr.decode()
    assert command(*args).returncode == 0
    file = tmp_path / "check.zip"
    saved = command("backup", "--workspace", example, "--output", file)
    assert saved.returncode == 0, saved.stderr
    sha = json.loads(saved.stdout)["sha256"]
    assert command("verify", file, "--sha256", sha).returncode == 0
    target = tmp_path / "new-dir"
    result = command("restore", file, "--sha256", sha, "--output", target)
    assert (
        result.returncode == 0 and json.loads(result.stdout)["counts"]["recipes"] == 1
    )
    project = next((example / "projects").iterdir())
    task = project / "jobs" / ("a" * 24)
    task.mkdir()
    atomic(
        task / "status.json",
        {
            "project": project.name,
            "id": task.name,
            "schema_version": 1,
            "action": "plan",
            "status": "running",
            "created": 1,
            "target": "rk3588",
        },
    )
    check = command(*args)
    assert check.returncode == 3 and json.loads(check.stdout)["problems"]["busy"] == 1
    assert state(task, "status")["status"] == "running"
