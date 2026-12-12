"""Run field holdouts through the existing frozen experiment, isolated from project samples."""

import re
from pathlib import Path

from .. import __version__, board, field, runner
from ..fingerprints import file_digest
from ..json_input import canonical_digest, parse_json, read_json
from ..recipe import write_json_new
from .data import _check_size, checked_set
from .edge import experiment
from .files import (
    EXTENSIONS,
    MAX_SAMPLE,
    MIB,
    child,
    display_name,
    local,
    receive,
    space,
    state,
    verify_file,
)
from .health import diagnose
from .projects import _properties

MAX_COUNT = 256
MAX_BYTES = 256 * MIB
MAX_HEADER = 256 * 1024
MAX_EXTRA = min(8, field.MAX_BUDGET)
BATCH = re.compile(r"B-[0-9a-f]{16}")


def _manifest(stream, length, study, compiler):
    # One UTF-8 JSON line followed by concatenated File bodies. This keeps the browser
    # and server streaming, with no multipart parser, filenames on disk or archive extraction.
    line = stream.readline(min(length, MAX_HEADER + 1))
    if len(line) > MAX_HEADER or not line.endswith(b"\n"):
        raise ValueError("现场批次需要一行完整的 JSON 清单。")
    data = parse_json(line.decode("utf8"))
    if (
        not isinstance(data, dict)
        or set(data) != {"files", "budget", "threshold"}
        or not isinstance(data["files"], list)
        or not 1 <= len(data["files"]) <= MAX_COUNT
        or type(data["budget"]) is not int
        or not 0 <= data["budget"] <= MAX_EXTRA
        or type(data["threshold"]) not in (int, float)
        or not 0 < data["threshold"] <= 1000000
    ):
        raise ValueError("请检查现场样本数量、偏移阈值和额外编译预算。")
    media = compiler.get("media")
    kind = {"image": "image", "pcm16": "audio"}[media["kind"]] if media else "tensor"
    classification = study["confirmation"].get("classification")
    total = 0
    for i, row in enumerate(data["files"], 1):
        if (
            not isinstance(row, dict)
            or set(row) != ({"name", "bytes", "label"} if classification else {"name", "bytes"})
            or type(row["bytes"]) is not int
            or not 0 < row["bytes"] <= MAX_SAMPLE
        ):
            raise ValueError(f"第 {i} 份文件的大小或标签字段不合法。")
        row["name"] = display_name(row["name"])
        if EXTENSIONS.get(Path(row["name"]).suffix.lower()) != kind:
            raise ValueError(f"第 {i} 份输入与已验收配方的数据类型不同。")
        if classification and (
            type(row["label"]) is not int or not 0 <= row["label"] < classification["classes"]
        ):
            raise ValueError(f"第 {i} 份输入的分类标签超出范围。")
        total += row["bytes"]
    if length != len(line) + total or total > MAX_BYTES:
        raise ValueError("现场文件长度不匹配或超过 256 MiB。")
    return data, kind, total


def stage(parent, result, stream, size, dest):
    root, study, compiler = experiment(parent, result)
    if board.board_blocked(root):
        raise ValueError("板端复核失败，无法用本配方继续回灌。")
    data, kind, total = _manifest(stream, size, study, compiler)
    count = len(data["files"])
    capacity = _check_size(compiler["inputs"][0], compiler.get("media"), count)
    space(dest, total + capacity * count + result["dataset"]["bytes"])
    seen = set()
    for i, row in enumerate(data["files"], 1):
        row["file"] = f"{i:06d}" + Path(row["name"]).suffix.lower()
        path = dest / row["file"]
        row["sha256"] = receive(stream, row["bytes"], path, MAX_SAMPLE)
        if row["sha256"] in seen:
            raise ValueError(f"第 {i} 个输入与本批其他文件重复。")
        seen.add(row["sha256"])
        _properties(path, kind)
    return {
        **data,
        "parent": parent.name,
        "parent_sha256": file_digest(parent / "result.json"),
        "mode": result["plan"]["quant_mode"],
        "target": result["plan"]["target"],
    }


def execute(project, task, job, progress):
    cfg = job["config"]
    if canonical_digest(cfg) != job["config_sha256"]:
        raise ValueError("回灌清单已变化。")
    parent = child(local(project, "jobs"), cfg["parent"])
    receipt = state(parent, "status")
    if (
        receipt["status"] != "finished"
        or receipt["project"] != project.name
        or receipt["result_sha256"] != cfg["parent_sha256"]
    ):
        raise ValueError("原任务的状态或指纹已变化。")
    result = read_json(verify_file(local(parent, "result.json"), cfg["parent_sha256"]))
    root, study, compiler = experiment(parent, result)
    ds = result["dataset"]
    progress("samples", "核对原始校准、选优和留出集，现场样本不加入校准")
    checked_set(project, ds["key"], ds["sha256"])
    sources = [verify_file(local(task, "inputs", row["file"]), row["sha256"]) for row in cfg["files"]]
    labels = None
    if cls := study["confirmation"].get("classification"):
        labels = write_json_new(
            task / "labels.json",
            {
                "schema_version": 1,
                "output": cls["output"],
                "labels": {v["file"]: v["label"] for v in cfg["files"]},
            },
        )
    progress("engine", "检查原实验使用的编译镜像")
    plan = result["plan"]
    image = diagnose()["images"][plan["family"]]
    if not image["ready"] or image["image_id"] != result["image_id"]:
        raise ValueError("当前镜像与原任务不同。请恢复相同的 SDK 镜像再回灌。")
    progress("ingest", f"按冻结配方重放 {len(sources)} 个样本，最多另编译 {cfg['budget']} 次")
    with runner.managed_sdk(job["id"], plan["image"], image["image_id"]):
        path = field.ingest(
            root, sources, labels=labels, threshold=cfg["threshold"], budget=cfg["budget"]
        )
    progress("publish", "根据冻结门限复核现场报告")
    latest = next(row for row in history(root, study) if row["batch"] == path.parent.name)
    return {
        "schema_version": 1,
        "version": __version__,
        "action": "ingest",
        "plan": plan,
        "model_sha256": result["model_sha256"],
        "config_sha256": job["config_sha256"],
        "verdict": "field_passed" if latest["passed"] else "field_rejected",
        "files": [],
        "parent": parent.name,
        "field": latest,
    }


def history(root, study):
    """Only expose verified, path-free measurements. Do not trust a cached 'passed' flag."""
    records = []
    if not local(root, "field-batches", exists=False).exists():
        return records
    field.recover_trials(root, study)
    for folder, doc in field.past_batches(root, study):
        record = {
            k: doc[k]
            for k in (
                "batch",
                "passed",
                "reasons",
                "rmse",
                "new_samples",
                "new_errors",
                "max_new_errors",
                "limits",
                "report_sha256",
                "calibration_sha256",
            )
        }
        record["sha256"] = file_digest(folder / "batch.json")
        record["threshold"] = doc["distribution"]["threshold"]
        record["shifted"] = doc["distribution"]["shifted"]
        record["samples"] = len(doc["sample_hashes"])
        continuation = local(folder, "continuation.json", exists=False)
        if continuation.is_file():
            extra = read_json(continuation)
            record["continuation"] = {
                k: extra[k] for k in ("budget", "used", "prior_frontier", "frontier", "status")
            }
            record["continuation_sha256"] = file_digest(continuation)
        records.append((local(folder, "batch.json").stat().st_mtime_ns, record))
    return [row for _, row in sorted(records, key=lambda v: (v[0], v[1]["batch"]), reverse=True)]


def download(parent, result, batch, filename):
    keys = {
        "batch.json": "sha256",
        "report.json": "report_sha256",
        "continuation.json": "continuation_sha256",
    }
    if not BATCH.fullmatch(batch) or filename not in keys:
        raise FileNotFoundError
    root, study, _ = experiment(parent, result)
    for row in history(root, study):
        if row["batch"] == batch and keys[filename] in row:
            return verify_file(local(root, "field-batches", batch, filename), row[keys[filename]])
    raise FileNotFoundError
