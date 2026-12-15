"""Offline checks for the standalone installer. No weights, daemon or Internet."""
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import types
from urllib.error import HTTPError
from urllib.request import Request
import zipfile

import pytest


_spec = importlib.util.spec_from_file_location(
    "install_expert", Path(__file__).resolve().parents[1] / "tools" / "install_expert.py"
)
setup = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(setup)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def test_release_constants():
    assert len(setup.PARTS) == 6
    assert sum(length for _, length, _ in setup.PARTS) == 2_741_258_700
    assert setup.WEIGHT_SIZE == 2_741_241_696
    assert [name for name, _, _ in setup.PARTS] == [
        setup.NAME + f".zip.{n:03d}" for n in range(1, 7)
    ]
    assert "LICENSE" in setup.MEMBERS
    assert len({digest for _, _, digest in setup.PARTS}) == 6
    for digest in (setup.ARCHIVE, setup.MANIFEST, *setup.MEMBERS.values()):
        assert bytes.fromhex(digest).hex() == digest and len(digest) == 64


@pytest.fixture
def kit(tmp_path, monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("unexpected network request")

    monkeypatch.setattr(setup, "build_opener", blocked)
    monkeypatch.setattr(setup.http.client, "HTTPConnection", blocked)
    monkeypatch.setattr(setup.time, "sleep", lambda *_: None)
    content = {
        "LICENSE": b"notice",
        "Modelfile": b'FROM example.gguf\nTEMPLATE """template"""\nLICENSE """notice"""\n',
        setup.WEIGHT: bytes(range(256)) * 3,
    }
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as z:
        for name, data in content.items():
            z.writestr(setup.NAME + "/" + name, data)
    entire = raw.getvalue()
    # Break the initial signature, payload, central directory and end record.
    cuts = (0, 1, 97, 525, len(entire) - 88, len(entire) - 5, len(entire))
    parts = []
    for i, (start, end) in enumerate(zip(cuts, cuts[1:]), 1):
        path = tmp_path / (setup.NAME + f".zip.{i:03d}")
        data = entire[start:end]
        path.write_bytes(data)
        parts.append((path.name, len(data), sha(data)))
    monkeypatch.setattr(setup, "CHUNK", 47)
    monkeypatch.setattr(setup, "WEIGHT_SIZE", len(content[setup.WEIGHT]))
    monkeypatch.setattr(setup, "MEMBERS", {k: sha(v) for k, v in content.items()})
    monkeypatch.setattr(setup, "ARCHIVE", sha(entire))
    monkeypatch.setattr(setup, "PARTS", parts)
    return types.SimpleNamespace(folder=tmp_path, encoded=entire, weight=content[setup.WEIGHT],
                                 files=[tmp_path / name for name, _, _ in parts])


def test_offline_only_and_join_no_clobber(kit):
    before = sorted(kit.folder.iterdir())
    setup.run(kit.folder)
    assert sorted(kit.folder.iterdir()) == before
    with setup.verified(kit.folder) as (archive, data):
        assert archive.read(setup.NAME + "/" + setup.WEIGHT) == kit.weight
        data.seek(-10, 2)
        assert data.read() == kit.encoded[-10:]
        data.seek(0)
        assert data.read(107) == kit.encoded[:107]
        with pytest.raises(ValueError):
            data.seek(-1)
    target = kit.folder / (setup.NAME + ".zip")
    setup.run(kit.folder, merge=True)
    setup.run(kit.folder, merge=True)
    assert target.read_bytes() == kit.encoded
    target.write_bytes(b"mine")
    with pytest.raises(setup.SetupError, match="已存在"):
        setup.run(kit.folder, merge=True)
    assert target.read_bytes() == b"mine"


@pytest.mark.parametrize("failure", ["missing", "short", "changed", "whole", "inside", "extra"])
def test_integrity_precedes_any_import(kit, monkeypatch, failure):
    f = kit.files[2]
    if failure == "missing":
        f.unlink()
    elif failure == "short":
        f.write_bytes(f.read_bytes()[:-1])
    elif failure == "changed":
        f.write_bytes(bytes(f.stat().st_size))
    elif failure == "whole":
        monkeypatch.setattr(setup, "ARCHIVE", "0" * 64)
    elif failure == "inside":
        monkeypatch.setitem(setup.MEMBERS, "LICENSE", "0" * 64)
    else:
        monkeypatch.delitem(setup.MEMBERS, "LICENSE")
    monkeypatch.setattr(setup.Ollama, "installed", lambda _: False)
    monkeypatch.setattr(setup.Ollama, "install", lambda *_: pytest.fail("unverified data"))
    with pytest.raises(setup.SetupError):
        setup.run(kit.folder, install=True, merge=True)
    assert not (kit.folder / (setup.NAME + ".zip")).exists()


def test_events_and_bad_port(kit, capsys):
    args = ["--directory", str(kit.folder), "--events"]
    assert setup.main(args) == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [e["percent"] for e in events] == sorted(e["percent"] for e in events)
    assert events[-1]["percent"] == 100
    assert setup.main(args + ["--install", "--port", "65536"]) == 2
    assert json.loads(capsys.readouterr().out)["percent"] == -1


class Response(io.BytesIO):
    def __init__(self, data, status=200, **headers):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Length": str(len(data)), **headers}


@pytest.mark.parametrize("honors_range", [False, True])
def test_retry_keeps_partial_or_restarts(kit, monkeypatch, honors_range):
    file = kit.files[3]
    part = file.read_bytes()
    file.unlink()
    partial = file.with_name(file.name + ".partial")
    requests = []

    def open_url(req, timeout):
        assert req.full_url == setup.BASE + file.name and timeout > 0
        requests.append(req.get_header("Range"))
        if len(requests) == 1:
            return Response(part[:80], **{"Content-Length": str(len(part))})
        assert partial.read_bytes() == part[:80]
        if honors_range:
            return Response(part[80:], 206, **{"Content-Range": f"bytes 80-{len(part)-1}/{len(part)}"})
        return Response(part)

    monkeypatch.setattr(setup, "build_opener", lambda handler: types.SimpleNamespace(open=open_url))
    events = []
    setup.run(kit.folder, download=True, notify=lambda text, n: events.append(n))
    assert requests == [None, "bytes=80-"]
    assert not partial.exists() and file.read_bytes() == part
    assert events[-1] == 100


def test_download_lock_released_on_failure(kit):
    with setup._download_lock(kit.folder):
        with pytest.raises(setup.SetupError, match="锁定"):
            setup.fetch(kit.folder)
    with setup._download_lock(kit.folder):
        pass


@pytest.mark.parametrize("mode", ["range", "encoding", "size", "http", "bad-bytes", "existing"])
def test_no_publish_on_download_error(kit, monkeypatch, mode):
    file = kit.files[1]
    part = file.read_bytes()
    file.unlink()
    temp = file.with_name(file.name + ".partial")
    temp.write_bytes(part[:1])
    if mode == "existing":
        file.write_bytes(bytes(len(part)))

    def open_url(req, timeout):
        if mode == "range":
            return Response(part, 206, **{"Content-Range": "bytes 0-4/5"})
        if mode == "encoding":
            return Response(part, **{"Content-Encoding": "gzip"})
        if mode == "size":
            return Response(part[:-1])
        if mode == "http":
            raise HTTPError(req.full_url, 404, "Missing", {}, io.BytesIO())
        if mode == "existing":
            pytest.fail("Never rewrite an existing volume")
        return Response(bytes(len(part)))

    monkeypatch.setattr(setup, "build_opener", lambda handler: types.SimpleNamespace(open=open_url))
    with pytest.raises(setup.SetupError):
        setup.run(kit.folder, download=True)
    if mode == "existing":
        assert file.read_bytes() == bytes(len(part))
    else:
        assert not file.exists()
    if mode != "bad-bytes":
        assert temp.read_bytes() == part[:1]


def test_partial_hardlink_is_never_truncated(kit):
    partial = kit.folder / "part.partial"
    try:
        os.link(kit.files[1], partial)
    except OSError:
        pytest.skip("hard links unavailable")
    before = kit.files[1].read_bytes()
    with pytest.raises(setup.SetupError):
        setup._receive(None, partial, "part", len(before), lambda _: None)
    assert kit.files[1].read_bytes() == before


@pytest.mark.parametrize("url", [
    "http://github.com/file", "https://example.org/file", "https://github.com.example.org/",
    "https://me@github.com/file", "https://github.com:9123/file",
])
def test_untrusted_download_redirect(url):
    with pytest.raises(setup.SetupError):
        setup.ReleaseRedirect().redirect_request(Request(setup.BASE), None, 302, "", {}, url)


def test_github_redirect_preserves_range():
    req = Request(setup.BASE, headers={"Range": "bytes=23-"})
    nxt = setup.ReleaseRedirect().redirect_request(
        req, None, 302, "", {}, "https://release-assets.githubusercontent.com/file"
    )
    assert nxt.get_header("Range") == "bytes=23-"


@pytest.mark.parametrize("entry", [
    {"name": setup.MODEL, "digest": "0" * 64},
    {"name": setup.MODEL.upper(), "digest": "Z" * 64},
    {"name": setup.MODEL, "digest": setup.MANIFEST, "remote_host": "example.org"},
    {"name": setup.MODEL, "digest": setup.MANIFEST, "remote_model": "remote"},
    {"name": setup.MODEL}, None, {},
])
def test_conflicts_stop_before_download_or_writes(kit, monkeypatch, entry):
    def only_list(self, method, route):
        assert (method, route) == ("GET", "/api/tags")
        return {"models": [entry]}

    monkeypatch.setattr(setup.Ollama, "request", only_list)
    with pytest.raises(setup.SetupError):
        setup.run(kit.folder, install=True, download=True)
    assert sorted(kit.folder.iterdir()) == kit.files


@pytest.mark.parametrize("scenario", ["normal", "mismatch", "race", "duplicate", "already", "changed-stage"])
def test_stage_and_copy_only_verified_model(kit, monkeypatch, scenario):
    registry = {}
    deleted = []
    copies = []
    blobs = []
    created = []
    if scenario in ("already", "duplicate"):
        registry[setup.MODEL] = "sha256:" + setup.MANIFEST

    def request(self, method, route, payload=None, *, stream=None, notify=None):
        if method == "GET":
            assert route == "/api/tags"
            result = [dict(name=k, digest=v) for k, v in registry.items()]
            return {"models": result * (2 if scenario == "duplicate" else 1)}
        if method == "HEAD":
            assert route == "/api/blobs/sha256:" + sha(kit.weight)
            return bool(blobs)
        if stream is not None:
            assert method == "POST"
            blobs.append(stream.read())
            return {}
        if route == "/api/create":
            assert payload["template"] == "template" and payload["license"] == "notice"
            assert payload["files"] == {setup.WEIGHT: "sha256:" + sha(kit.weight)}
            key = payload["model"]
            assert key.startswith("rknn-bridge:setup-") and key not in registry
            created.append(key)
            registry[key] = "7" * 64 if scenario == "mismatch" else setup.MANIFEST
            if scenario == "race":
                registry[setup.MODEL] = "0" * 64
            return {"status": "success"}
        if route == "/api/copy":
            assert registry[payload["source"]] == setup.MANIFEST
            assert payload["destination"] == setup.MODEL and setup.MODEL not in registry
            copies.append(payload["source"])
            registry[setup.MODEL] = setup.MANIFEST
            if scenario == "changed-stage":
                registry[payload["source"]] = "1" * 64
            return {}
        assert (method, route) == ("DELETE", "/api/delete")
        assert payload["model"] in created and payload["model"] != setup.MODEL
        deleted.append(payload["model"])
        del registry[payload["model"]]
        return {}

    monkeypatch.setattr(setup.Ollama, "request", request)
    if scenario in ("mismatch", "race", "duplicate"):
        with pytest.raises(setup.SetupError):
            setup.run(kit.folder, install=True)
        assert not copies
        if scenario == "race":
            assert registry[setup.MODEL] == "0" * 64
        elif scenario == "mismatch":
            assert setup.MODEL not in registry
    else:
        setup.run(kit.folder, install=True)
        setup.run(kit.folder, install=True)
        assert registry[setup.MODEL].removeprefix("sha256:") == setup.MANIFEST
        assert copies == created
    assert blobs == ([] if scenario in ("already", "duplicate") else [kit.weight])
    assert deleted == ([] if scenario == "changed-stage" else created)
