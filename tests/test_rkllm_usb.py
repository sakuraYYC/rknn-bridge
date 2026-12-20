"""Small fixtures for the standalone installer. No model, network, or device required."""
import copy
import hashlib
import json
import os
from pathlib import Path
import zipfile

import pytest

from examples.rkllm.rk3588 import board


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def home(tmp_path):
    # Sandboxed Windows temp roots can already occupy most of MAX_PATH.
    if os.name == "nt" and tmp_path.drive.endswith(":") and len(str(tmp_path)) > 150:
        return Path("\\\\?\\" + str(tmp_path))
    return tmp_path


@pytest.fixture
def bundle(home, monkeypatch):
    source = {"pc/model.rkllm": b"test npu", "models/model.gguf": b"test cpu",
              "bridge.py": b"# fixture", "run.sh": b"# fixture"}
    files = {k: {"sha256": sha(v), "bytes": len(v)} for k, v in source.items()}
    raw = json.dumps({"version": "0.17.0", "id": "dual", "files": files}).encode()
    monkeypatch.setattr(board, "MANIFEST", sha(raw))
    monkeypatch.setattr(board, "MODELS", {"npu": sha(source["pc/model.rkllm"]),
                                         "cpu": sha(source["models/model.gguf"])})
    data = {"__main__.py": b"# test", "manifest.json": raw, **source}
    path = home / "test.pyz"

    def write(**changes):
        with zipfile.ZipFile(path, "w") as target:
            for key, value in {**data, **changes}.items():
                target.writestr(key, value)
        return path

    return write


def test_install_verify_and_reuse(bundle, home):
    file = bundle()
    board.payload(file)
    root = home / board.FOLDER
    assert not root.exists()
    assert board.install(file, home) == root
    keep = root / "saved"
    keep.write_bytes(b"user")
    assert board.install(file, home) == root
    assert keep.read_bytes() == b"user"
    (root / "bridge.py").write_bytes(b"# changed")
    with pytest.raises(ValueError):
        board.install(file, home)
    assert keep.read_bytes() == b"user"


@pytest.mark.parametrize("name,value", [
    ("pc/model.rkllm", b"bad data"), ("models/model.gguf", b"cut"),
    ("manifest.json", b"{}"), ("../outside", b"bad"), ("extra", b"bad"),
])
def test_mismatched_pack_is_never_published(bundle, home, name, value):
    with pytest.raises(ValueError):
        board.install(bundle(**{name: value}), home)
    assert [f.name for f in home.iterdir()] == ["test.pyz"]


def test_reject_wrong_device_before_write(monkeypatch):
    monkeypatch.setattr(board, "system_info", lambda: ("Linux", "x86_64", "unknown", ""))
    monkeypatch.setattr(board, "install", lambda *_: pytest.fail("not a board"))
    with pytest.raises(ValueError):
        board.main(["npu"])


def sample():
    return {"status": "passed", "requested": "npu", "engine": "npu", "kit": "dual", "test": "sum-v1",
            "manifest_sha256": board.MANIFEST, "model_sha256": board.MODELS["npu"],
            "schema": "rknn.edge.smoke/1", "output": "4", "fallback": None, "reason": None,
            "metrics": {"limited": False}, "hardware": {"system": "Linux", "arch": "aarch64",
                                                       "chip": "rk3588", "driver": "0.9.7"}}


@pytest.mark.parametrize("field,invalid", [
    ("output", "5"), ("output", None), ("hardware.driver", "0.8.8"), ("hardware.driver", None),
    ("hardware.chip", "unknown"), ("engine", "cpu"), ("requested", "auto"), ("fallback", "driver"),
    ("metrics.limited", True), ("manifest_sha256", "unknown"), ("model_sha256", board.MODELS["cpu"]),
    ("status", "blocked"), ("reason", "driver"),
])
def test_receipt_cannot_substitute_cpu_for_npu(field, invalid):
    actual = sample()
    assert board.passed(actual, "npu")
    bad = copy.deepcopy(actual)
    if "." in field:
        key, sub = field.split(".")
        bad[key][sub] = invalid
    else:
        bad[field] = invalid
    assert not board.passed(bad, "npu")


def test_cpu_requires_separate_model_identity():
    row = sample()
    row.update(requested="cpu", engine="cpu")
    row["hardware"]["driver"] = None
    assert not board.passed(row, "cpu")
    row["model_sha256"] = board.MODELS["cpu"]
    assert board.passed(row, "cpu")
    assert not board.passed(row, "npu")
