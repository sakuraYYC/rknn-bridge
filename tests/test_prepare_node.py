"""Rebuild a tiny device client with fake runtimes. No network or vendor files."""
import hashlib
import importlib.util
import io
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "prepare_node", Path(__file__).resolve().parents[1] / "tools" / "prepare_node.py"
)
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


def pin(name, raw):
    return name, len(raw), hashlib.sha256(raw).hexdigest()


@pytest.fixture
def kit(tmp_path, monkeypatch):
    items = {"__main__.py": b"# synthetic client"}
    raw = setup.archive(items)
    monkeypatch.setattr(setup, "CORE", pin("node-core.zip", raw))
    (tmp_path / "node-core.zip").write_bytes(raw)
    runtimes = []
    for name, value in [("librknnrt.so", b"vision"), ("librkllmrt.so", b"language")]:
        items["bin/" + name] = value
        (tmp_path / name).write_bytes(value)
        runtimes.append((*pin(name, value), "https://example.invalid/" + name))
    monkeypatch.setattr(setup, "RUNTIMES", runtimes)
    monkeypatch.setattr(setup, "NODE", pin("RKNN-Node.pyz", setup.archive(items)))
    monkeypatch.setattr(setup.urllib.request, "build_opener", lambda *_: pytest.fail("unexpected network"))
    return tmp_path


def test_offline_rebuild_and_check(kit):
    args = ["--node-dir", str(kit)]
    assert setup.main([*args, "--check"]) == 2
    assert setup.main([*args, "--runtime-dir", str(kit)]) == 0
    installed = kit / setup.NODE[0]
    before = installed.stat().st_mtime_ns
    assert setup.main([*args, "--check"]) == 0
    assert setup.main([*args, "--download"]) == 0
    assert installed.stat().st_mtime_ns == before
    assert not list(kit.glob(".prepare-*"))


@pytest.mark.parametrize("filename", ["librknnrt.so", "librkllmrt.so", "node-core.zip", "RKNN-Node.pyz"])
def test_never_replaces_modified_files(kit, filename):
    (kit / filename).write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        setup.prepare(kit, kit)
    assert (kit / filename).read_bytes() == b"changed"
    assert (kit / setup.NODE[0]).exists() == (filename == setup.NODE[0])


def test_unexpected_final_hash_leaves_no_output(kit, monkeypatch):
    monkeypatch.setattr(setup, "NODE", (*setup.NODE[:2], "0" * 64))
    with pytest.raises(ValueError, match="SHA-256"):
        setup.prepare(kit, kit)
    assert not (kit / setup.NODE[0]).exists()


def test_download_requires_explicit_confirmation(kit, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "")
    assert setup.main(["--node-dir", str(kit), "--download"]) == 2
    assert not (kit / setup.NODE[0]).exists()


@pytest.mark.parametrize("tamper", [True, False])
def test_download_checks_both_runtimes(kit, monkeypatch, tamper):
    calls = []

    class MockOpener:
        def open(self, url, timeout):
            calls.append(url)
            value = (kit / url.split("/")[-1]).read_bytes()
            stream = io.BytesIO(value[::-1] if tamper and len(calls) == 2 else value)
            stream.status = 200
            return stream

    monkeypatch.setattr("builtins.input", lambda _: "y")
    monkeypatch.setattr(setup.urllib.request, "build_opener", lambda *_: MockOpener())
    assert setup.main(["--node-dir", str(kit), "--download"]) == (2 if tamper else 0)
    assert calls == [item[3] for item in setup.RUNTIMES]
    assert (kit / setup.NODE[0]).exists() == (not tamper)


def test_refuse_redirect():
    with pytest.raises(ValueError, match="重定向"):
        setup.NoRedirect().redirect_request(None, None, 302, "", {}, "https://example.invalid/")
