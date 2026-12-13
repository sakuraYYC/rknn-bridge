"""Portable, evidence-backed ranking releases. A recipient must supply and retest the same base."""

import shutil
from pathlib import Path

from ..deployment import directory
from ..json_input import canonical_digest
from ..studio.files import MIB, atomic, local
from . import corpus, models
from .registry import Registry
from .store import DEFAULTS, Store, _position, _read

STAMP = "learning-bundle.json"


def _copy(source, destination, state):
    """Copy only allowlisted files. Never include paths from the registry or arbitrary user files."""
    for row in state["versions"]:
        version = row["id"]
        target = local(destination.root, "runs", version, exists=False)
        target.mkdir(mode=0o700, parents=True, exist_ok=False)
        receipts = ["paired-" + digest + ".json" for digest in row.get("paired", [])]
        for name in ("report.json", source.spec.artifact, *receipts):
            src = local(source.root, "runs", version, name)
            if not src.is_file() or not 1 <= src.stat().st_size <= 16 * MIB:
                raise ValueError("学习迁移包中的报告或权重大小无效。")
            shutil.copyfile(src, target / name)
    destination._save(state)


def _stamp(bank, state):
    from .challenge import registered

    if (
        not state["versions"]
        or state["settings"] != DEFAULTS
        or state["active"] != state["versions"][-1]["id"]
    ):
        raise ValueError("迁移包必须冻结已通过的版本，并且关闭自动采集。")
    if corpus.manifest(state["dataset"]) != state["versions"][-1]["data"]:
        raise ValueError("迁移包只能包含冻结版本使用的样本。")
    for row in state["versions"]:
        registered(bank, row, bank._load(state, row["id"]))
    version, _, digest = bank._current(state)
    return {
        "kind": "rknn-bridge.learning-bundle",
        "schema_version": 1,
        "model": bank.spec.record(),
        "version": version,
        "adapter_sha256": digest,
        "catalog_sha256": canonical_digest(state),
    }


def export(store, output, version=None):
    """Freeze the selected verified history prefix, excluding every unpublished observation."""
    with store._writer() as state:
        chosen = state["active"] if version is None else version
        if not chosen:
            raise ValueError("请先启用通过验收的版本或显式指定 --version。")
        report = store._release(state, chosen)
        stop = _position(state["versions"], chosen)
        frozen = {
            **state,
            "active": chosen,
            "versions": state["versions"][: stop + 1],
            "settings": dict(DEFAULTS),
            "dataset": corpus.subset(state["dataset"], report["data"]),
        }
        with directory(output) as stage:
            destination = Store(stage, store.binding)
            _copy(store, destination, frozen)
            stamp = _stamp(destination, destination.read())
            atomic(stage / STAMP, stamp)
    return stamp


def _open(path):
    path = Path(path).absolute()
    doc = _read(local(path, STAMP), MIB)
    if not isinstance(doc, dict):
        raise ValueError("学习迁移包缺少有效的验收清单。")
    source = Store(path, models.Binding(models.Model.parse(doc["model"]), "offline"))
    data = source.read()
    if canonical_digest(_stamp(source, data)) != canonical_digest(doc):
        raise ValueError("迁移包指纹与训练记录不符。")
    return source, data, doc


def inspect(path):
    return _open(path)[2]


def deploy(path, binding, output, *, progress, engine=None):
    """Retest on the destination machine. No partial, unverified or auto-collecting bank is exposed."""
    source, state, stamp = _open(path)
    if source.spec != binding.spec:
        raise ValueError("待部署版本与本机选择的底座不同，请先登记相同权重。")
    with directory(output) as stage:
        registry = Registry(stage)
        if binding != models.LEGACY:
            registry.register(binding)
        destination = registry.store(binding.spec.key)
        _copy(source, destination, state)
        if _stamp(destination, destination.read()) != stamp:
            raise ValueError("复制过程中学习证据发生变化。")
        replay = destination.retest(stamp["version"], progress=progress, engine=engine)
        if not replay["reproduced"] or not replay["evaluation"]["passed"]:
            raise ValueError("目标机复测发生翻转、首选改变或未通过验收，已取消部署。")
        registry.use(binding.spec.key)
        evidence = {
            "kind": "rknn-bridge.learning-deployment",
            "schema_version": 1,
            "bundle_sha256": canonical_digest(stamp),
            "base": binding.spec.key,
            "retest": replay,
        }
        atomic(stage / "deployment.json", evidence)
    return evidence
