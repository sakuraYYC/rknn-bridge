"""One native dispatch per round. Arrival time includes all software queueing."""

import math
from pathlib import Path
import statistics

from .deployment import verify_package
from .fingerprints import file_digest
from .json_input import read_json
from .recipe import write_json_new


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def schedule_payload(packages, masks, budgets, output, rounds=20):
    path = Path(output).absolute()
    if not 2 <= len(packages) <= 16 or type(rounds) is not int or not 1 <= rounds <= 1000:
        raise ValueError("需要 2–16 个部署目录和 1–1000 轮调度。")
    if not len(packages) == len(masks) == len(budgets):
        raise ValueError("每个模型必须对应一个核心掩码和一个毫秒预算。")
    jobs, seen = [], set()
    for i, (package, mask, budget) in enumerate(zip(packages, masks, budgets, strict=True)):
        root = Path(package).absolute()
        if (root.parent.resolve() != path.parent.resolve() or root.is_symlink()
                or root.name in seen or root.name in (".", "..")):
            raise ValueError("部署目录必须互不重复，且位于计划文件的同级目录。")
        if type(mask) is not int or mask not in (1, 2, 3, 4, 7) or not _finite(budget) or budget <= 0:
            raise ValueError("RK3588 可用掩码为 1、2、3、4、7，预算必须大于零。")
        manifest = verify_package(root)
        if manifest["target"] != "rk3588" or (root / "field-block.json").exists():
            raise ValueError("同芯调度只接受已验收的 RK3588 部署包。")
        seen.add(root.name)
        jobs.append({"package": root.name, "mask": mask, "budget_ms": budget, "order": i,
                     "stamp_sha256": file_digest(root / "stamp.json")})
    return {"schema_version": 1, "kind": "schedule", "target": "rk3588", "rounds": rounds, "jobs": jobs}


def schedule(packages, masks, budgets, output, rounds=20):
    return write_json_new(output, schedule_payload(packages, masks, budgets, output, rounds))


def summarize_schedule(path, result):
    plan, log = read_json(path), read_json(result)
    jobs = plan["jobs"]
    if (not isinstance(jobs, list) or not 2 <= len(jobs) <= 16
            or any(not isinstance(j["package"], str) or not j["package"] or j["package"] in (".", "..")
                   or any(c in j["package"] for c in "/\\:\x00") for j in jobs)):
        raise ValueError("调度计划需要同级的本地部署目录。")
    packages = [Path(path).parent / j["package"] for j in jobs]
    actual = schedule_payload(packages, [j["mask"] for j in jobs], [j["budget_ms"] for j in jobs],
                              path, plan["rounds"])
    if actual != plan:
        raise ValueError("调度计划与当前验收戳、执行顺序或芯片不一致。")
    if (log.get("kind") != "schedule_run" or log.get("schedule_sha256") != file_digest(path)
            or len(log["rounds"]) != plan["rounds"] or len(log["jobs"]) != len(plan["jobs"])
            or not log["rounds"] or any(len(r) != len(plan["jobs"]) for r in log["rounds"])):
        raise ValueError("板端日志与调度计划不一致。")
    summary = []
    for i, spec in enumerate(plan["jobs"]):
        played = log["jobs"][i]
        if (any(played.get(k) != spec[k] for k in ("package", "stamp_sha256", "mask", "budget_ms"))
                or played.get("artifact_sha256") != file_digest(packages[i] / "recommended.rknn")
                or not _finite(played["load_ms"])):
            raise ValueError("板端任务与模型顺序、预算或核心掩码不一致。")
        rows = [r[i] for r in log["rounds"]]
        late = []
        for j, row in enumerate(rows, 1):
            if (not all(_finite(row[k]) for k in ("queue_ms", "run_ms", "total_ms"))
                    or not math.isclose(row["queue_ms"] + row["run_ms"], row["total_ms"], abs_tol=1e-6)
                    or row["timeout"] is not (row["total_ms"] > spec["budget_ms"])):
                raise ValueError("板端调度时延记录无效。")
            if row["timeout"]:
                late.append(j)
        ordered = sorted(r["total_ms"] for r in rows)
        summary.append({**spec, "load_ms": played["load_ms"], "timeout_rounds": late,
                        "timings": [{k: r[k] for k in ("queue_ms", "run_ms", "total_ms")} for r in rows],
                        "mean_queue_ms": statistics.mean(r["queue_ms"] for r in rows),
                        "p95_total_ms": ordered[math.ceil(0.95 * len(rows)) - 1],
                        "max_total_ms": ordered[-1]})
    return {"kind": "schedule_summary", "schema_version": 1, "schedule_sha256": file_digest(path),
            "runtime_sha256": file_digest(result), "rounds": plan["rounds"], "jobs": summary,
            "overlap": any(a["mask"] & b["mask"] for i, a in enumerate(summary) for b in summary[:i]),
            "timeouts": sum(len(row["timeout_rounds"]) for row in summary)}
