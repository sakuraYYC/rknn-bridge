"""Immutable, project-local versions of validated Studio settings.

A book is a single atomically replaced document. Its revision is independent of
the project revision: saving a recipe cannot invalidate an in-flight conversion.
"""

import json

from ..json_input import canonical_digest, read_json
from .files import ID, MIB, SHA, atomic, child, display_name, local, new_id, now, state
from .projects import source_digest
from .settings import ACTIONS, checked

LIMIT = 32
MAX_BYTES = 12 * MIB
FILE = "recipes.json"


def binding(project):
    # Re-importing the same bytes may assign different sample IDs. Labels and
    # split contracts must stay pinned to the IDs that were actually reviewed.
    return canonical_digest(
        [
            source_digest(project),
            [[s["id"], s["sha256"], s.get("group", "")] for s in project["samples"]],
            project.get("training_contract"),
        ]
    )


def read_book(folder):
    path = local(folder, FILE, exists=False)
    if not path.exists():
        return {
            "schema_version": 1,
            "project": folder.name,
            "revision": 0,
            "entries": [],
        }
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("配方记录超出大小限制。请检查备份。")
    doc = read_json(path)
    try:
        digest = doc.pop("sha256")
        if (
            digest != canonical_digest(doc)
            or set(doc) != {"schema_version", "project", "revision", "entries"}
            or type(doc["schema_version"]) is not int
            or doc["schema_version"] != 1
            or doc["project"] != folder.name
            or type(doc["revision"]) is not int
            or doc["revision"] < 0
            or not isinstance(doc["entries"], list)
            or len(doc["entries"]) > LIMIT
        ):
            raise ValueError
        ids = set()
        previous = doc["revision"] + 1
        for row in doc["entries"]:
            if (
                not ID.fullmatch(row["id"])
                or row["id"] in ids
                or row["action"] not in ACTIONS
                or row["action"] == "layers"
                or type(row["version"]) is not int
                or not 0 < row["version"] < previous
                or display_name(row["name"], 48) != row["name"]
                or type(row["created"]) not in (float, int)
                or not 0 <= row["created"] < 10**12
                or not SHA.fullmatch(row["binding"])
                or not isinstance(row["config"], dict)
                or not isinstance(row["config"]["target"], str)
                or not isinstance(row["config"]["mode"], str)
                or row["config_sha256"] != canonical_digest(row["config"])
            ):
                raise ValueError
            ids.add(row["id"])
            previous = row["version"]
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        raise ValueError("配方记录损坏。已保留原文件，请检查工作区备份。") from exc
    return doc


def _summary(book, current):
    entries = []
    for row in book["entries"]:
        c = row["config"]
        meta = {
            k: row[k]
            for k in ("id", "name", "action", "created", "version", "config_sha256")
        }
        entries.append(
            dict(
                meta,
                compatible=row["binding"] == current,
                target=c["target"],
                mode=c["mode"],
                labels=bool(c.get("labels")),
                fixed=bool(c.get("fixed")),
                validation=c.get("validation"),
                holdout=c.get("holdout"),
            )
        )
    return {"entries": entries, "revision": book["revision"], "limit": LIMIT}


def _validated(project, action, config):
    if action == "layers":
        raise ValueError("请在选择候选层后再保存转换配方。")
    return checked(project, action, config)[0]


def recipes(space, pid, data=None):
    """List metadata, save, retrieve or delete. No action starts an SDK or a job."""
    with space.lock:
        folder = child(space.projects, pid)
        project = (
            state(folder)
            if data is None
            else space.editable(folder, data.get("revision"))
        )
        book = read_book(folder)
        current = binding(project)
        if data is None:
            return _summary(book, current)
        op = data.get("op")
        if type(data.get("book")) is not int or book["revision"] != data["book"]:
            raise ValueError("配方列表已更新。请重新打开项目配方。")
        entries = book["entries"]
        if op == "save":
            if len(entries) >= LIMIT:
                raise ValueError(
                    f"每个项目最多保存 {LIMIT} 份配方。请先移除不再使用的版本。"
                )
            name = display_name(data.get("name"), 48)
            action = data.get("action")
            config = _validated(project, action, data.get("config"))
            digest = canonical_digest(config)
            if any(
                (row["config_sha256"], row["action"], row["binding"])
                == (digest, action, current)
                for row in entries
            ):
                raise ValueError("相同的任务、样本和设置已保存。请从列表载入。")
            entries.insert(
                0,
                {
                    "id": new_id(),
                    "name": name,
                    "action": action,
                    "created": now(),
                    "version": book["revision"] + 1,
                    "binding": current,
                    "config": config,
                    "config_sha256": digest,
                },
            )
        elif op in ("load", "delete"):
            entry = next((r for r in entries if r["id"] == data.get("id")), None)
            if entry is None:
                raise ValueError("项目配方不存在。请刷新列表。")
            if op == "load":
                if entry["binding"] != current:
                    raise ValueError("模型、样本或冻结合同已变化，不能直接载入此版本。")
                config = _validated(project, entry["action"], entry["config"])
                if canonical_digest(config) != entry["config_sha256"]:
                    raise ValueError("当前版本解析后的参数有变化，请重新核对设置。")
                return {"project": pid, "action": entry["action"], "config": config}
            if data.get("confirm") != entry["config_sha256"]:
                raise ValueError("待移除配方与所选版本不一致。")
            entries.remove(entry)
        else:
            raise ValueError("未知的配方操作。")
        book["revision"] += 1
        sealed = dict(book, sha256=canonical_digest(book))
        if (
            len(json.dumps(sealed, ensure_ascii=False, separators=(",", ":")).encode())
            >= MAX_BYTES
        ):
            raise ValueError("配方文件已超出容量，请先移除不再使用的版本。")
        atomic(folder / FILE, sealed)
        return _summary(book, current)
