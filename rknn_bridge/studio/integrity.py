"""Read-only checks for portable Studio records. Never start a worker or SDK."""

from ..fingerprints import file_digest
from ..json_input import canonical_digest, read_json
from .data import checked_set
from .files import EXTENSIONS, ID, SHA, child, local, state, verify_file
from .jobs import ACTIVE, status_record
from .projects import summary
from .recipe_book import read_book

# This is deliberately a positive list. In particular the device pairing store,
# local assistant settings, downloads, credentials and learning bank are private.
SCOPES = ("projects", "archive", "training", "training/objects", "schedules")
PROBLEMS = {
    "scope": "无法读取工作区分区。请检查目录权限和链接。",
    "record": "索引不完整。请对照备份检查对应记录。",
    "model": "ONNX 文件与导入记录不符。请重新导入原始模型。",
    "sample": "样本缺失或内容变化。请根据样本编号找回原文件。",
    "split": "数据集或张量与清单不符。请用原始样本重新构建。",
    "recipe": "已保存的配方未通过校验。请从备份找回配方文件。",
    "job": "任务、配方或产物与回执不符。请勿使用该次任务交付。",
    "busy": "任务尚未结束。请等待完成，或重启工作台确认中断状态。",
    "training": "训练报告、快照或导出模型与记录不符。请从备份恢复该轮训练。",
    "schedule": "调度计划与登记的指纹不符。请重新创建计划。",
}
ERRORS = (
    OSError,
    ValueError,
    TypeError,
    IndexError,
    KeyError,
    AttributeError,
    OverflowError,
    RecursionError,
)


def records(root, scope):
    base = local(root, *scope.split("/"), exists=False)
    if base.exists():
        yield from sorted(p.name for p in base.iterdir() if ID.fullmatch(p.name))


def _check_sample(root, row):
    if not ID.fullmatch(row["id"]) or row["suffix"] not in EXTENSIONS:
        raise ValueError
    path = verify_file(local(root, "sources", row["id"] + row["suffix"]), row["sha256"])
    if "bytes" in row and path.stat().st_size != row["bytes"]:
        raise ValueError


def _check_job(task):
    # Desktop generation receipts can be verified offline even by the public CLI.
    status = status_record(task, archival=True)
    if status["status"] in ACTIVE:
        return "busy"
    job = state(task, "job")
    if (
        any(
            job[k] != status[k]
            for k in ("project", "action", "target", "mode", "config_sha256")
        )
        or canonical_digest(job["config"]) != status["config_sha256"]
    ):
        raise ValueError
    if status["status"] != "finished":
        return None
    result = read_json(verify_file(local(task, "result.json"), status["result_sha256"]))
    if (
        any(result[k] != status[k] for k in ("action", "verdict", "config_sha256"))
        or result["plan"]["target"] != status["target"]
        or not isinstance(result["files"], list)
    ):
        raise ValueError
    # A valid set in isolation must also be the exact one recorded by this job.
    dataset = result.get("dataset")
    if dataset is not None:
        key = dataset["key"]
        if not SHA.fullmatch(key):
            raise ValueError
        manifest = local(task.parent.parent, "sets", key, "dataset.json")
        verify_file(manifest, dataset["sha256"])
    seen = set()
    for row in result["files"]:
        if row["name"] in seen:
            raise ValueError
        seen.add(row["name"])
        path = verify_file(local(task, "exports", row["name"]), row["sha256"])
        if path.stat().st_size != row["bytes"]:
            raise ValueError
    return None


def _check_run(folder, run, detection):
    root = child(local(folder, "runs"), run["id"])
    report = read_json(local(root, "report.json"))
    snapshot = read_json(local(root, "dataset.json"))
    if (
        report["id"] != root.name
        or report["dataset"] != folder.name
        or canonical_digest(report) != run["sha256"]
        or canonical_digest(snapshot)
        != report["dataset_sha256" if detection else "snapshot_sha256"]
    ):
        raise ValueError
    verify_file(
        local(root, "detector.onnx" if detection else "model.onnx"),
        report["onnx"]["sha256"],
    )


def audit(root):
    """Report all counters, but bound the number of examples returned over HTTP."""
    counts = dict.fromkeys((*SCOPES, "jobs", "recipes", "samples", "sets", "runs"), 0)
    problems = {}
    examples = []

    def problem(code, record=""):
        problems[code] = problems.get(code, 0) + 1
        if len(examples) < 50:
            examples.append(
                {
                    "scope": scope,
                    "project": pid,
                    "code": code,
                    "message": PROBLEMS[code],
                    "record": record
                    if isinstance(record, str)
                    and (ID.fullmatch(record) or SHA.fullmatch(record))
                    else "",
                }
            )

    for scope in SCOPES:
        pid = ""
        try:
            ids = list(records(root, scope))
        except ERRORS:
            problem("scope")
            continue
        counts[scope] = len(ids)
        for pid in ids:
            try:
                folder = child(local(root, *scope.split("/")), pid)
                if scope == "schedules":
                    doc = state(folder, "record")
                    if (
                        file_digest(local(folder, "schedule.json"))
                        != doc["plan_sha256"]
                    ):
                        problem("schedule")
                    continue
                project = state(folder)
                if scope in ("projects", "archive"):
                    summary(project)
                    for name in ("sources", "sets", "jobs"):
                        if not local(folder, name).is_dir():
                            raise ValueError
                rows = project["samples"]
                if not isinstance(rows, list) or len({s["id"] for s in rows}) != len(
                    rows
                ):
                    raise ValueError
                counts["samples"] += len(rows)
                for row in rows:
                    try:
                        _check_sample(folder, row)
                    except ERRORS:
                        problem("sample", row["id"])
                if scope.startswith("training"):
                    for run in project["runs"]:
                        counts["runs"] += 1
                        try:
                            _check_run(folder, run, scope == "training/objects")
                        except ERRORS:
                            problem(
                                "training",
                                run.get("id") if isinstance(run, dict) else "",
                            )
                    continue
                try:
                    verify_file(local(folder, "model.onnx"), project["model_sha256"])
                except ERRORS:
                    problem("model")
                try:
                    counts["recipes"] += len(read_book(folder)["entries"])
                except ERRORS:
                    problem("recipe")
                for dataset in sorted(local(folder, "sets").iterdir()):
                    if SHA.fullmatch(dataset.name):
                        counts["sets"] += 1
                        try:
                            checked_set(folder, dataset.name)
                        except ERRORS:
                            problem("split", dataset.name)
                for job in sorted(local(folder, "jobs").iterdir()):
                    if ID.fullmatch(job.name):
                        counts["jobs"] += 1
                        try:
                            code = _check_job(child(job.parent, job.name))
                            if code:
                                problem(code, job.name)
                        except ERRORS:
                            problem("job", job.name)
            except ERRORS:
                problem("record")
    return {
        "schema_version": 1,
        "ok": not problems,
        "counts": counts,
        "problems": problems,
        "total": sum(problems.values()),
        "examples": examples,
    }
