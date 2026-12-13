"""Offline multi-base contract tests. No pretrained weights or network required."""

import json
import struct
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pytest

from rknn_bridge import cli, lab_help
from rknn_bridge.fingerprints import file_digest
from rknn_bridge.json_input import canonical_digest, read_json
from rknn_bridge.learning import (
    corpus,
    features,
    gguf,
    guide,
    head,
    models,
    ollama,
    portable,
    registry,
    runtime,
)
from rknn_bridge.learning.pool import Pool
from rknn_bridge.studio.files import atomic


def _str(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def fake_gguf(path, *, arch="qwen2", width=48, untied=True, duplicate=False, markers=False):
    vocab = ["start", "A", "X", "B"] + [str(i) for i in range(29)]
    if markers:
        vocab.extend([s.decode() for s in sorted(gguf.R1_MARKERS)])
    if duplicate:
        vocab.append("A")
    payload = struct.pack("<4sIQQ", b"GGUF", 3, 1 + int(untied), 3)
    payload += _str("general.architecture") + struct.pack("<I", 8) + _str(arch)
    payload += _str(arch + ".embedding_length") + struct.pack("<II", 4, width)
    payload += (
        _str("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(vocab)) + b"".join(map(_str, vocab))
    )
    for name in ["token_embd.weight", "output.weight"] if untied else ["token_embd.weight"]:
        payload += _str(name) + struct.pack("<IQQIQ", 2, width, len(vocab), 1, 0)
    path.write_bytes(payload + b"\0" * 4096)
    return path


@pytest.mark.parametrize(
    "arch,untied,duplicate,markers,mode,style",
    [
        ("qwen2", True, False, False, "lora", "chatml"),
        ("qwen2", True, False, True, "lora", "deepseek-r1"),
        ("llama", True, False, False, "lora", "plain"),
        ("llama", False, False, False, "head", "plain"),
        ("qwen2", True, True, False, "head", "plain"),
        ("unknown", True, False, False, "head", "plain"),
    ],
)
def test_metadata_drives_head_and_prompt(tmp_path, arch, untied, duplicate, markers, mode, style):
    from rknn_bridge.learning.samples import _prompt

    f = fake_gguf(tmp_path / "test", arch=arch, untied=untied, duplicate=duplicate, markers=markers)
    b = registry.file_binding(f)
    m = b.spec
    assert (m.kind, m.style, m.width, m.sha256) == (mode, style, 48, file_digest(f))
    assert models.Model.parse(m.record()) == m and m.key != "default"
    prompt = _prompt(3, {"rmse": [0.01]}, ["x", "y"])
    assert models.render(prompt, models.DEFAULT) == prompt
    text = models.render(prompt, m)
    assert "RK3588" in text and ("<｜User｜>" in text) == markers
    assert ("<|im_start|>" in text) == (style == "chatml")
    if mode == "lora":
        assert (m.yes, m.no) == (1, 3)
        assert registry.file_binding(f, mode="head").spec.key != m.key
    else:
        with pytest.raises(ValueError, match="输出层"):
            registry.file_binding(f, mode="lora")
    weights = np.linspace(-1, 1, m.width)
    adapter = tmp_path / m.artifact
    adapter.write_bytes(head.encode(weights, m))
    assert np.array_equal(head.decode(adapter, file_digest(adapter), m), weights.astype("<f2"))
    with pytest.raises(ValueError, match="不匹配"):
        head.decode(adapter, file_digest(adapter), replace(m, sha256="1" * 64))
    with pytest.raises(ValueError):
        head.encode(np.zeros(m.width + 1), m)
    with pytest.raises(ValueError):
        registry.file_binding(adapter)


@pytest.mark.parametrize(
    "bad",
    [
        b"nope",
        b"GGUF" + struct.pack("<IQQ", 5, 1, 3),
        b"GGUF" + struct.pack("<IQQ", 3, 0, 1),
        b"GGUF" + struct.pack("<IQQQ", 3, 1, 1, 2**55),
    ],
)
def test_malformed_directory_is_bounded(tmp_path, bad):
    p = tmp_path / "bad.gguf"
    p.write_bytes(bad)
    with pytest.raises(ValueError):
        registry.file_binding(p)


def test_models_cli_identity_paths_selection_and_original_layout(tmp_path, capsys):
    bank = tmp_path / "private"
    path = fake_gguf(tmp_path / "secret-base.gguf", markers=True)

    def run(*args):
        assert cli.main(["learn", "--store", str(bank), *args]) == 0
        data = capsys.readouterr().out
        assert str(tmp_path) not in data and "secret-base" not in data
        return json.loads(data)

    assert run("models")["selected"] == "default"
    assert not bank.exists()
    m = run("register", "--gguf", str(path), "--name", "DeepSeek")
    assert run("models")["selected"] == "default"
    assert run("use", m["id"]) == m
    assert run("status")["model"] == m
    assert run("--base", "default", "status")["model"]["id"] == "default"
    assert run("models")["selected"] == m["id"]
    assert run("bootstrap", "1")["added"] == {"train": 175, "check": 175}
    assert not (bank / "catalog.json").exists()
    assert (bank / "bases" / m["id"] / "catalog.json").is_file()
    assert run("--base", "default", "copy-data", m["id"])["added"] == {"train": 175, "check": 175}
    catalog = registry.Registry(bank)
    assert catalog.store().read() == catalog.store("default").read()
    assert not catalog.store().current()
    with pytest.raises(ValueError):
        catalog.use("../x")
    with pytest.raises(ValueError):
        catalog.use("default", current="outdated")
    with pytest.raises(ValueError):
        catalog.copy_data("default", "default")
    assert catalog.available()["selected"] == m["id"]
    old = read_json(catalog.file)
    old["bindings"][m["id"]]["model"]["width"] = 50
    atomic(catalog.file, old)
    with pytest.raises(ValueError, match="编号"):
        catalog.store()


class Small:
    def __init__(self, binding):
        self.spec = binding.spec
        self.model = binding.path
        self.opens = 0
        self.reverse = False

    def signature(self):
        return canonical_digest(self.spec.record())

    def verify(self, cancel=None):
        runtime.interrupted(cancel)
        return self.signature()

    @contextmanager
    def open(self, *, embeddings=False, adapter=None, cancel=None):
        self.opens += 1
        self.delta = head.decode(adapter, file_digest(adapter), self.spec) if adapter else None
        try:
            yield self
        finally:
            self.delta = None

    def features(self, prompts):
        x = np.zeros((len(prompts), self.spec.width), np.float32)
        x[:, 0] = 10
        x[:, 1] = [
            (3 if "mm，" in p and "int，" in p else -3) * (-1 if self.reverse else 1) for p in prompts
        ]
        return x

    def logit(self, prompt):
        return (-1 if not self.spec.external else 0) + (
            float(self.features([prompt])[0] @ self.delta) if self.delta is not None else 0
        )


def _trained(tmp_path, untied):
    from test_learning import batch

    b = registry.file_binding(fake_gguf(tmp_path / "private.gguf", untied=untied), "本机测试")
    reg = registry.Registry(tmp_path / "bank")
    reg.register(b)
    s = reg.use(b.spec.key)
    s.add(batch())
    engine = Small(b)
    version = s.train(engine=engine)
    s.switch(version)
    return reg, s, engine, version


@pytest.mark.parametrize("untied", [True, False])
def test_full_train_guide_replay_and_portable_gate(tmp_path, untied):
    from test_learning import batch, study

    reg, s, eng, version = _trained(tmp_path, untied)
    report = s.checked(version)
    assert report["schema_version"] == 2 and models.from_report(report) == s.spec
    assert "private.gguf" not in json.dumps(report)
    assert s.current()[1].name == s.spec.artifact
    assert s.retest(version, engine=eng)["reproduced"]
    assert reg.compare()["groups"][0]["rows"][0]["hits"] == 10
    assert not reg.store("default").current()
    advice = guide.suggest(s, guide.prefix(study(99)), engine=eng)
    assert advice["model"] == s.spec.record() and advice["chosen"] == [1, 2]
    with pytest.raises(ValueError, match="底座"):
        guide.suggest(s, guide.prefix(study(99)), engine=object())
    s.configure({"auto_train": True, "collect": True, "minimum": 8})
    s.add(batch(200))
    before = s.read()
    package = tmp_path / "portable"
    stamp = portable.export(s, package)
    assert stamp == portable.inspect(package)
    assert set(p.name for p in package.iterdir()) == {"catalog.json", "runs", "learning-bundle.json"}
    assert str(tmp_path) not in json.dumps(stamp)
    assert read_json(package / "catalog.json")["settings"]["collect"] is False
    assert s.read() == before
    dest = tmp_path / "deployment"
    with pytest.raises(ValueError, match="不同"):
        portable.deploy(package, models.LEGACY, dest, progress=lambda *_: None)
    assert not dest.exists()
    eng.reverse = True
    with pytest.raises(ValueError, match="复测"):
        portable.deploy(package, s.binding, dest, engine=eng, progress=lambda *_: None)
    assert not dest.exists()
    eng.reverse = False
    proof = portable.deploy(package, s.binding, dest, engine=eng, progress=lambda *_: None)
    assert proof["retest"]["reproduced"]
    deployed = registry.Registry(dest).store()
    assert deployed.current()[0] == version
    assert corpus.manifest(deployed.read()["dataset"]) == report["data"]
    assert not deployed.read()["settings"]["auto_train"]
    bad = package / "runs" / version / s.spec.artifact
    bad.write_bytes(bad.read_bytes()[:-1] + b"x")
    with pytest.raises(ValueError):
        portable.inspect(package)


def test_feature_cache_separates_modes_and_repairs_damage(tmp_path):
    from test_learning import example

    b = registry.file_binding(fake_gguf(tmp_path / "base"))
    a = Small(b)
    c = Small(registry.file_binding(b.path, mode="head"))
    batch = list(
        corpus.split({"train": {canonical_digest(example(5)): example(5)}, "check": {}})[
            0
        ].examples.values()
    )
    cache = tmp_path / "cache"

    def collect(engine):
        return features.training_inputs(cache, engine, "a" * 64, batch, lambda *_: None, None)

    assert (collect(a)[1] == -1).all()
    assert (collect(c)[1] == 0).all()
    assert len(list(cache.iterdir())) == len(batch) * 2
    assert (a.opens, c.opens) == (2, 1)
    collect(c)
    assert c.opens == 1
    for f in cache.iterdir():
        f.write_bytes(b"broken")
    collect(c)
    assert c.opens == 2


def test_physical_gate_and_prompt_fingerprints(tmp_path, monkeypatch):
    b = registry.file_binding(fake_gguf(tmp_path / "base"))
    engine = Small(b)
    monkeypatch.setattr(runtime.Runtime, "locate", lambda _: engine)
    assert runtime.diagnose(binding=b)["actual_shift"] == pytest.approx(0.75, abs=0.01)
    monkeypatch.setattr(engine, "logit", lambda prompt: 0)
    with pytest.raises(ValueError, match="联测"):
        runtime.diagnose(binding=b)


def test_ollama_embedding_identity_and_single_session(tmp_path, monkeypatch):
    entry = {"name": "local/vector:1", "bytes": 111, "digest": "1" * 64}
    monkeypatch.setattr(ollama, "installed", lambda **_: [entry.copy()])
    monkeypatch.setattr(ollama.handoff, "_call", lambda *args: {"version": "1"})
    monkeypatch.setattr(ollama.handoff, "shared", lambda: False)
    meta = {"capabilities": ["embedding"], "details": {"family": "qwen3"}}
    monkeypatch.setattr(lab_help, "model_info", lambda _: meta)
    observed = []

    def embed(name, texts):
        observed.extend(texts)
        return np.ones((len(texts), 32), np.float32)

    monkeypatch.setattr(ollama, "_embed", embed)
    binding = ollama.binding(entry["name"], entry["digest"], "embed")
    r = registry.Registry(tmp_path / "models")
    r.register(binding)
    engine = r.store(binding.spec.key).engine()
    assert engine.spec.kind == "ollama" and engine.spec.width == 32
    adapter = tmp_path / "ranker.bin"
    adapter.write_bytes(head.encode(np.full(32, 0.5), binding.spec))
    pool = Pool(10)
    with pool.use(engine, adapter, file_digest(adapter), engine.signature(), None) as client:
        assert client.logit("abc") == 16
        entry["digest"] = "2" * 64
        with pytest.raises(ValueError, match="标签"):
            client.logit("must never send")
        entry["digest"] = "1" * 64
    assert not pool.session and observed[-1] == "abc"
    meta["remote_host"] = "cloud"
    with pytest.raises(ValueError, match="本机"):
        engine.verify()
    for bad in ("other:cloud", "../secrets", "http://test", 42):
        with pytest.raises(ValueError):
            ollama.binding(bad, None, "embed")
    assert "must never send" not in observed


def test_ollama_cannot_supply_arbitrary_file(tmp_path, monkeypatch):
    outside = fake_gguf(tmp_path / "outside.gguf")
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "safe"))
    entry = {"name": "deepseek-r1:1.5b", "bytes": outside.stat().st_size, "digest": "f" * 64}
    monkeypatch.setattr(ollama, "installed", lambda **_: [entry])
    meta = {"capabilities": ["completion"], "modelfile": "FROM " + str(outside)}
    monkeypatch.setattr(lab_help, "model_info", lambda _: meta)
    with pytest.raises(ValueError):
        ollama.binding(entry["name"])
    meta.update(modelfile="FROM /tmp/sha256-" + file_digest(outside))
    with pytest.raises(ValueError, match="OLLAMA_MODELS"):
        ollama.binding(entry["name"])
    blob = tmp_path / "safe" / "blobs" / ("sha256-" + file_digest(outside))
    blob.parent.mkdir(parents=True)
    blob.write_bytes(outside.read_bytes())
    assert ollama.binding(entry["name"]).path == blob
    blob.write_bytes(blob.read_bytes() + b"mismatch")
    with pytest.raises(ValueError, match="指纹"):
        ollama.binding(entry["name"])
