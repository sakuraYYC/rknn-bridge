"""Local model bindings. Each contract owns its evidence, checkpoints, settings and activation."""

import os
from contextlib import contextmanager
from pathlib import Path

from ..fingerprints import file_digest
from ..json_input import canonical_digest
from ..studio.files import MIB, Lease, atomic, display_name, local
from . import corpus, gguf, models
from .store import Store, _read

LIMIT = 32


def file_binding(path, name=None, mode="auto", expected=None):
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file() or path.stat().st_size < 32:
        raise ValueError("请选择已下载的本机单文件 GGUF。")
    label = display_name(name if name is not None else path.stem, 100)
    meta = gguf.inspect_file(path)
    digest = file_digest(path)
    if expected is not None and digest != expected:
        raise ValueError("本机 GGUF 与 Ollama 声明的权重指纹不一致。")
    return models.Binding(models.from_gguf(meta, path.stat().st_size, digest, mode), label, path)


def _decode(row):
    if (
        not isinstance(row, dict)
        or set(row) != {"model", "name", "path"}
        or not isinstance(row["path"], str)
    ):
        raise ValueError("本机模型登记格式无效。")
    spec = models.Model.parse(row["model"])
    path = Path(row["path"]) if row["path"] else None
    if (spec.kind == "ollama") != (path is None) or path and not path.is_absolute():
        raise ValueError("本机模型路径与训练方式不匹配。")
    if spec.kind == "ollama":
        from .ollama import checked_name

        name = checked_name(row["name"])
    else:
        name = display_name(row["name"], 100)
    return models.Binding(spec, name, path)


class Registry:
    def __init__(self, root):
        self.root = Path(root).absolute()
        local(self.root.parent, self.root.name, exists=False)
        self.file = local(self.root, "registry.json", exists=False)

    def read(self):
        selected = "default"
        bindings = {selected: models.LEGACY}
        if local(self.root, "registry.json", exists=False).exists():
            doc = _read(self.file, MIB)
            if (
                not isinstance(doc, dict)
                or set(doc) != {"schema_version", "selected", "bindings"}
                or doc["schema_version"] != 1
                or not isinstance(doc["bindings"], dict)
                or len(doc["bindings"]) > LIMIT
            ):
                raise ValueError("学习底座清单无效。")
            selected = doc["selected"]
            for key, row in doc["bindings"].items():
                b = _decode(row)
                if key != b.spec.key:
                    raise ValueError("模型编号与登记的底座声明不匹配。")
                bindings[key] = b
            if not isinstance(selected, str) or selected not in bindings or len(bindings) > LIMIT:
                raise ValueError("未找到当前学习底座。")
        return selected, bindings

    @contextmanager
    def _edit(self):
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Separate metadata lock: a fit never reads a changing binding mid-run.
        locks = local(self.root, "bases", exists=False)
        locks.mkdir(exist_ok=True, mode=0o700)
        lock = Lease(locks)
        try:
            yield self.read()
        finally:
            lock.close()

    def _save(self, selected, bindings):
        if len(bindings) > LIMIT:
            raise ValueError(f"本机学习库最多登记 {LIMIT} 个底座。")
        rows = {}
        for key, b in bindings.items():
            if b == models.LEGACY:
                continue
            row = {"model": b.spec.record(), "name": b.name, "path": os.fspath(b.path) if b.path else ""}
            if _decode(row) != b or b.spec.key != key:
                raise ValueError("不能保存无效的模型登记。")
            rows[key] = row
        atomic(
            local(self.root, "registry.json", exists=False),
            {"schema_version": 1, "selected": selected, "bindings": rows},
        )

    def register(self, binding):
        with self._edit() as (selected, bindings):
            key = binding.spec.key
            if key in bindings and bindings[key].spec != binding.spec:
                raise ValueError("底座编号冲突。")
            bindings[key] = binding
            self._save(selected, bindings)
        return binding.public()

    def _store(self, key, bindings):
        if not isinstance(key, str) or key not in bindings:
            raise ValueError("请使用 learn models 列出的完整底座编号。")
        folder = self.root if key == "default" else local(self.root, "bases", key, exists=False)
        return Store(folder, bindings[key])

    def store(self, key=None):
        selected, bindings = self.read()
        return self._store(selected if key is None else key, bindings)

    def use(self, key, *, current=None):
        with self._edit() as (selected, bindings):
            if current is not None and selected != current:
                raise ValueError("另一个窗口已更换学习底座，请刷新。")
            store = self._store(key, bindings)
            store.current()  # verify the complete active receipt before changing the pointer
            self._save(key, bindings)
        return store

    def available(self):
        selected, bindings = self.read()
        rows = []
        for key, b in bindings.items():
            row = b.public()
            try:
                store = self._store(key, bindings)
                state = store.read()
                row.update(
                    versions=len(state["versions"]),
                    active=state["active"],
                    records={p: len(v) for p, v in state["dataset"].items()},
                )
            except (ValueError, TypeError, OSError, KeyError, IndexError):
                row["unreadable"] = True
            rows.append(row)
        return {"selected": selected, "models": rows}

    def copy_data(self, source, destination):
        """Preserve the exact split. No weights, scores, caches, or settings are transferred."""
        if source == destination:
            raise ValueError("请选择另一个已登记的源底座。")
        _, bindings = self.read()
        src = self._store(source, bindings).read()["dataset"]
        if not any(src.values()):
            raise ValueError("源学习库还没有实测记录。")
        added = self._store(destination, bindings).add(
            (p, d) for p in corpus.PARTS for d in src[p].values()
        )
        return {
            "source": source,
            "destination": destination,
            "added": added,
            "snapshot": canonical_digest(corpus.manifest(src)),
        }

    def compare(self):
        """Show the latest attempt, including failures. Never pool different train/test snapshots."""
        from .challenge import registered

        selected, bindings = self.read()
        groups = {}
        unavailable = []
        for key, b in bindings.items():
            try:
                store = self._store(key, bindings)
                state = store.read()
                if not state["versions"]:
                    continue
                version = state["versions"][-1]["id"]
                report = store._load(state, version)
                paired = registered(store, state["versions"][-1], report)
                summary = report["evaluation"]
                scores = summary["overall"]
                split = canonical_digest(report["data"])
                policy = scores["first_pair"]
                group = groups.setdefault(
                    split,
                    {
                        "snapshot": split,
                        "train": summary["train"],
                        "check": summary["check"],
                        "graphs": policy["models"],
                        "control": policy["hits"]["sensitivity"],
                        "rows": [],
                    },
                )
                group["rows"].append(
                    {
                        "id": key,
                        "name": b.name,
                        "kind": b.spec.kind,
                        "version": version,
                        "active": version == state["active"],
                        "passed": summary["passed"] and all(b["passed"] for b in paired),
                        "paired": len(paired),
                        "offline_passed": summary["passed"],
                        "balanced_accuracy": scores["metrics"]["candidate"]["balanced_accuracy"],
                        "log_loss": scores["metrics"]["candidate"]["log_loss"],
                        "hits": policy["hits"]["candidate"],
                        "base_hits": policy["hits"]["base"],
                        "fresh": len(report["fresh"]),
                        "parent": report["parent"],
                        "bytes": local(store._folder(version), b.spec.artifact).stat().st_size,
                    }
                )
            except (ValueError, TypeError, OSError, KeyError, IndexError):
                unavailable.append(key)
        return {"selected": selected, "groups": list(groups.values()), "unreadable": unavailable}
