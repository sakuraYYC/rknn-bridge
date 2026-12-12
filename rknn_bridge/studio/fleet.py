"""Schedule already verified Studio deployments. A plan stores references, never a second copy of a model."""

import csv
import hashlib
import json
import re
import shutil
import stat
import tempfile
import zlib
from contextlib import ExitStack, contextmanager
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

from .. import board, deployment, scheduling
from ..fingerprints import file_digest
from ..json_input import canonical_digest, read_json
from ..recipe import write_json_new
from . import edge
from .bundle import _entry
from .files import ID, MIB, child, local, new_id, now, space, state, verify_file

MAX_KIT = 2 * 1024 * MIB
FILES = (
    "schedule.json",
    "schedule-run.json",
    "summary.json",
    "timings.csv",
    "kit.zip",
    "pairs.zip",
    "comparison.json",
    "paired.csv",
)
README = """RKNN Bridge · RK3588 多模型调度

本包包含已验收的模型和留出张量，请勿公开转发。仅在已授权的开发板上使用。
将整个 ZIP 解压到同一个空目录。准备对应的 rknn_api.h 与 librknnrt.so，
以及 CMake、C++17、pkg-config、OpenSSL 与 jsoncpp 开发包。

cmake -S native -B build -DCMAKE_BUILD_TYPE=Release -DRKNN_INCLUDE_DIR="$RKNN_INCLUDE_DIR" -DRKNN_LIBRARY="$RKNN_LIBRARY"
cmake --build build --target bridge-runner -j 2
build/bridge-runner schedule schedule.json schedule-run.json

按同一目录内的 schedule.json 加载。保留原始 JSON，不要修改时延、顺序或掩码。
将 schedule-run.json 导入原计划。已存在同名日志时请使用新的输出文件名。
每轮只执行每个包的第一份输入，超时按排队加执行时间判断，不含模型加载。
"""
PAIRED = """
本计划各模型核心掩码无重叠，可选用以下命令做 10 组交替复测（Python 3.8 及以上）。

python3 schedule_pairs.py build/bridge-runner . --pairs 10 -o pairs --archive pairs.zip

同核对照 same.json 固定到核心 0。交替复测与单次运行可分别独立导入。
将 pairs.zip 原样导入工作台，保留原始日志，不要把部署包作为日志上传。
"""


def _home(workspace):
    directory = local(workspace.root, "schedules", exists=False)
    directory.mkdir(exist_ok=True)
    return directory


def _load_model(lock, workspace, jid):
    task, result = lock.enter_context(workspace.download(jid))
    root, study, compiler = edge.experiment(task, result)
    if study["target"] != "rk3588" or edge.blocked(root):
        raise ValueError("调度只接受未被暂停交付的 RK3588 部署包。")
    if not local(task, "package", exists=False).is_dir():
        raise ValueError("请先完成端口回读，并在任务详情中生成部署包。")
    package, stamp = edge._package(task, root, study, compiler)
    check = board.local_check(package, study)
    if not check or not check["passed"]:
        raise ValueError("请先完成目标板留出复核，再安排多模型调度。")
    runtime = read_json(local(package, "readback.json"))["runtime"]
    info = {
        "id": jid,
        "name": state(task.parent.parent)["name"],
        "artifact": study["artifact_sha256"],
        "sample": check["samples"][0],
        "checked": len(check["samples"]),
        "full": check["full_holdout"],
        "stamp": file_digest(local(package, "stamp.json")),
        "api": runtime["api"],
        "driver": runtime["driver"],
    }
    return info, package, stamp


def _log_state(root, doc):
    flags = {
        key: local(root, name, exists=False).is_dir()
        for key, name in (("measured", "measured"), ("paired", "pairs"))
    }
    return {**flags, "revision": canonical_digest([doc, flags])}


def purge(workspace, ident, data):
    home = _home(workspace)
    root = child(home, ident)
    record = state(root, "record")
    if (
        root.resolve() != home.resolve() / ident
        or data.get("confirm") != ident[:8]
        or data.get("revision") != _log_state(root, record)["revision"]
    ):
        raise ValueError("计划有变化或编号不匹配。请刷新后核对将删除的调度记录。")
    # Packages belong to projects. Removing a plan must never follow its references.
    shutil.rmtree(root)
    return {"deleted": ident}


def catalog(workspace):
    with workspace.lock:
        jobs = [
            v
            for v in workspace.jobs.view()
            if v.get("verdict") == "confirmed" and v["target"] == "rk3588"
        ]
    candidates, records, unavailable = [], [], 0
    for job in jobs:
        try:
            with ExitStack() as pin:
                info, _, _ = _load_model(pin, workspace, job["id"])
            candidates.append(info)
        except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError):
            unavailable += 1
    ids = {m["id"] for m in candidates}
    for path in _home(workspace).iterdir():
        if not ID.fullmatch(path.name):
            continue
        try:
            root = child(path.parent, path.name)
            doc = state(root, "record")
            members = [v["id"] for v in doc["jobs"]]
            if type(doc["created"]) not in (float, int) or not 0 < doc["created"] < 1e12:
                raise ValueError
            records.append(
                {
                    "id": doc["id"],
                    "created": doc["created"],
                    "jobs": members,
                    "rounds": doc["rounds"],
                    "available": set(members) <= ids,
                    **_log_state(root, doc),
                    "masks": [v["mask"] for v in doc["jobs"]],
                }
            )
        except (ValueError, OSError, KeyError, TypeError, AttributeError):
            unavailable += 1
    return {
        "candidates": candidates,
        "records": sorted(records, key=lambda v: v["created"], reverse=True),
        "unavailable": unavailable,
    }


def _resolve(workspace, pin, ident, data):
    jobs = data["jobs"]
    if (
        not isinstance(jobs, list)
        or not 2 <= len(jobs) <= 16
        or any(
            not isinstance(j, dict)
            or set(j) != {"id", "mask", "budget_ms"}
            or not isinstance(j["id"], str)
            or not ID.fullmatch(j["id"])
            for j in jobs
        )
        or len({j["id"] for j in jobs}) != len(jobs)
    ):
        raise ValueError("请选择 2 至 16 个不同的部署包。")
    loaded = [_load_model(pin, workspace, j["id"]) for j in jobs]
    models = [item[0] for item in loaded]
    if len({m["stamp"] for m in models}) != len(models):
        raise ValueError("调度不能重复引用同一份部署戳。")
    if len({(m["api"], m["driver"]) for m in models}) != 1:
        raise ValueError("各部署包使用不同的运行库或驱动。请先在同一环境完成板端复核。")
    names = [f"slot-{i:02d}-{ident[:8]}" for i in range(1, len(jobs) + 1)]
    plan = scheduling.packaged_schedule(
        [v[1] for v in loaded],
        names,
        [j["mask"] for j in jobs],
        [j["budget_ms"] for j in jobs],
        data["rounds"],
    )
    return plan, loaded


def create(workspace, data):
    if not isinstance(data, dict) or set(data) != {"jobs", "rounds"}:
        raise ValueError("需要调度顺序、掩码、预算和轮数。")
    ident = new_id()
    with ExitStack() as pin:
        plan, _ = _resolve(workspace, pin, ident, data)
        with deployment.directory(_home(workspace) / ident) as stage:
            path = write_json_new(stage / "schedule.json", plan)
            write_json_new(
                stage / "record.json",
                {
                    **data,
                    "id": ident,
                    "created": now(),
                    "schema_version": 1,
                    "plan_sha256": file_digest(path),
                },
            )
    return {"id": ident}


def _disjoint(plan):
    masks = [j["mask"] for j in plan["jobs"]]
    return not any(a & b for i, a in enumerate(masks) for b in masks[:i])


def _same(view):
    plan = view["plan"]
    same = dict(plan, jobs=[dict(j, mask=1) for j in plan["jobs"]])
    return (json.dumps(same, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def _paired(view, folder):
    if not view["can_pair"]:
        raise ValueError("交替复测需要核心互不重叠的计划。")
    raw = _same(view)
    artifacts = [m["artifact"] for m in view["models"]]
    samples = [m["sample"] for m in view["models"]]
    plans = [
        (json.loads(raw), hashlib.sha256(raw).hexdigest(), artifacts, samples),
        (view["plan"], view["sha256"], artifacts, samples),
    ]
    groups = []
    summary = scheduling.compare_verified(plans, folder, capture=groups)
    expected = _log_names(summary["pairs"])
    if {file.name for file in folder.iterdir() if file.name != "comparison.json"} != expected:
        raise ValueError("交替复测包只能包含索引和对应的原始日志。")
    from .fleet_data import paired_times

    view["traces"] = paired_times(groups)
    return summary, groups


def _log_names(count):
    return {"index.json"} | {f"{n:02}-{arm}.json" for n in range(1, count + 1) for arm in (0, 1)}


@contextmanager
def opened(workspace, ident, *, csv_stream=None):
    if ident == "case":
        from .fleet_data import replay

        yield None, replay(), []
        return
    root = child(_home(workspace), ident)
    doc = state(root, "record")
    with ExitStack() as pin:
        plan, loaded = _resolve(workspace, pin, ident, doc)
        schedule = verify_file(local(root, "schedule.json"), doc["plan_sha256"])
        if canonical_digest(plan) != canonical_digest(read_json(schedule)):
            raise ValueError("模型或验收戳有变化，请生成新计划。")
        models = [v[0] for v in loaded]
        view = {
            "id": ident,
            "created": doc["created"],
            "models": models,
            "plan": plan,
            "sha256": doc["plan_sha256"],
            "summary": None,
            "can_pair": _disjoint(plan),
            "pairs": None,
        }
        if local(root, "measured", exists=False).exists():
            src = local(root, "measured", "schedule-run.json")
            view["summary"] = _summary(view, src)
            if canonical_digest(view["summary"]) != canonical_digest(
                read_json(local(root, "measured", "summary.json"))
            ):
                raise ValueError("调度摘要与原始日志复算不一致。")
        folder = local(root, "pairs", exists=False)
        if folder.exists():
            view["pairs"], groups = _paired(view, folder)
            if canonical_digest(view["pairs"]) != canonical_digest(
                read_json(local(folder, "comparison.json"))
            ):
                raise ValueError("交替复测摘要与原始日志复算不一致。")
            if csv_stream is not None:
                from .fleet_data import paired_csv

                csv_stream.write(paired_csv(groups))
        yield root, view, loaded


def _summary(view, path):
    models = view["models"]
    return scheduling._summarize(
        view["plan"],
        view["sha256"],
        [m["artifact"] for m in models],
        [m["sample"] for m in models],
        path,
        require_sample=True,
    )


def observe(workspace, ident, raw):
    if ident == "case":
        raise ValueError("内置案例只读。")
    with opened(workspace, ident) as (root, view, _):
        if view["summary"]:
            raise ValueError("本计划已有实测日志，请创建新计划进行复测。")
        with deployment.directory(root / "measured") as stage:
            path = stage / "schedule-run.json"
            path.write_bytes(raw)
            view["summary"] = _summary(view, path)
            write_json_new(stage / "summary.json", view["summary"])
        return view


def _unpack_logs(raw, stage):
    """Import only a bounded flat set of numbered JSON files, never archive paths."""
    try:
        with ZipFile(BytesIO(raw)) as archive:
            entries = archive.infolist()
            total = sum(v.file_size for v in entries)
            if (
                not 5 <= len(entries) <= 65
                or total > 64 * MIB
                or {v.filename for v in entries} != _log_names((len(entries) - 1) // 2)
                or len({v.filename for v in entries}) != len(entries)
            ):
                raise ValueError("需要完整的交替复测 ZIP，解压后不超过 64 MiB。")
            space(stage, total + MIB)
            for item in entries:
                name = item.filename
                if (
                    item.orig_filename != name
                    or not re.fullmatch(r"(?:index|[0-9]{2}-[01])\.json", name)
                    or stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFREG)
                    or item.flag_bits & 1
                    or item.compress_type not in (ZIP_DEFLATED, ZIP_STORED)
                    or not 0 < item.file_size <= (65536 if name == "index.json" else 32 * MIB)
                ):
                    raise ValueError("日志条目格式或大小不符合要求。")
                with archive.open(item) as src, (stage / name).open("xb") as dst:
                    shutil.copyfileobj(src, dst, MIB)
                    if dst.tell() != item.file_size:
                        raise ValueError("交替复测日志长度不符。")
    except (BadZipFile, NotImplementedError, EOFError, zlib.error) as exc:
        raise ValueError("ZIP 格式不支持或文件不完整，请重新导出。") from exc


def observe_pairs(workspace, ident, raw):
    if ident == "case":
        raise ValueError("内置案例只读。")
    with opened(workspace, ident) as (root, view, _):
        if not view["can_pair"] or view["pairs"]:
            raise ValueError("请使用尚未导入交替日志、核心互不重叠的计划。")
        with deployment.directory(root / "pairs") as stage:
            _unpack_logs(raw, stage)
            view["pairs"], _ = _paired(view, stage)
            write_json_new(stage / "comparison.json", view["pairs"])
        return view


def _csv(summary):
    result = StringIO(newline="")
    writer = csv.writer(result, lineterminator="\n")
    writer.writerow(("round", "slot", "mask", "budget_ms", "queue_ms", "run_ms", "total_ms", "timeout"))
    for n in range(summary["rounds"]):
        for i, j in enumerate(summary["jobs"], 1):
            t = j["timings"][n]
            writer.writerow(
                (
                    n + 1,
                    i,
                    j["mask"],
                    j["budget_ms"],
                    t["queue_ms"],
                    t["run_ms"],
                    t["total_ms"],
                    int(t["total_ms"] > j["budget_ms"]),
                )
            )
    return result.getvalue().encode("utf8")


def _kit(root, view, loaded, stream):
    paths = {"schedule.json": (root / "schedule.json", view["sha256"])}
    for name in (*deployment.SOURCES, "audit.cpp"):
        paths["native/" + name] = (deployment.NATIVE / name, None)
    if view["can_pair"]:
        paths["schedule_pairs.py"] = (Path(__file__).resolve().parents[1] / "schedule_pairs.py", None)
    for spec, (_, package, stamp) in zip(view["plan"]["jobs"], loaded, strict=True):
        for name, digest in {
            **stamp["files"],
            "stamp.json": spec["stamp_sha256"],
            "board-check.json": None,
        }.items():
            paths[spec["package"] + "/" + name] = (local(package, name), digest)
    size = sum(p.stat().st_size for p, _ in paths.values())
    if size > MAX_KIT:
        raise ValueError("调度包大于 2 GiB，请减少模型或使用命令行。")
    space(root, size + 8 * MIB)
    with ZipFile(stream, "w") as archive:
        archive.writestr(_entry("README.txt"), (README + (PAIRED if view["can_pair"] else "")).encode())
        if view["can_pair"]:
            archive.writestr(_entry("same.json"), _same(view))
        for name, (path, digest) in sorted(paths.items()):
            if digest:
                verify_file(path, digest)
            with archive.open(_entry(name), "w") as dst, path.open("rb") as src:
                shutil.copyfileobj(src, dst, MIB)


def transfer(workspace, ident, name, send):
    if name not in FILES:
        raise FileNotFoundError
    if ident == "case":
        from .fleet_data import case_download

        return send(BytesIO(case_download(name)), name)
    with (
        tempfile.TemporaryFile(dir=workspace.root) as stream,
        opened(workspace, ident, csv_stream=stream if name == "paired.csv" else None) as (
            root,
            view,
            loaded,
        ),
    ):
        if name == "kit.zip":
            _kit(root, view, loaded, stream)
        elif name == "schedule.json":
            stream.write((root / name).read_bytes())
        elif name in ("pairs.zip", "comparison.json", "paired.csv"):
            if not view["pairs"]:
                raise ValueError("尚未导入交替复测日志。")
            if name == "comparison.json":
                stream.write(local(root, "pairs", name).read_bytes())
            elif name == "pairs.zip":
                with ZipFile(stream, "w") as archive:
                    for filename in sorted(_log_names(view["pairs"]["pairs"])):
                        archive.writestr(_entry(filename), local(root, "pairs", filename).read_bytes())
        elif not view["summary"]:
            raise ValueError("当前计划还没有板端日志。")
        elif name == "timings.csv":
            stream.write(_csv(view["summary"]))
        else:
            stream.write(local(root, "measured", name).read_bytes())
        send(stream, name if name != "kit.zip" else f"rk3588-{ident[:8]}.zip")
